//! Curated Hindsight mental-model seeding, bounded rendering, and history diffing.
//!
//! Mental models are persisted, named server-side summaries rendered into a bounded
//! `<mental_models>` block submitted as a [`oms_contracts::PromptContribution`] in
//! [`oms_contracts::PromptRegion::SessionStartMemory`].

use oms_sdk::sanitize_terminal_text;
use serde::{Deserialize, Serialize};

use crate::{
    error::MemoryExtError,
    hindsight::{
        bank::{BankScope, PROJECT_TAG_PREFIX, ResolvedBankTarget, sanitize_segment},
        client::{
            CreateMentalModelOptions, HindsightClient, MentalModelDetail, MentalModelHistoryEntry,
            MentalModelMode, MentalModelSummary, MentalModelTrigger, OperationResponse,
        },
        content::{neutralize_memory_tag_delimiters, sanitize_inline_metadata},
    },
    placement::truncate_chars,
    redaction::MemoryRedactor,
};

/// Default character ceiling for the rendered `<mental_models>` block.
pub const MENTAL_MODEL_RENDER_BUDGET_CHARS_DEFAULT: usize = 16_000;

/// Minimum content room required beyond the `<mental_models>` wrapper tags.
const MIN_CONTENT_ROOM_CHARS: usize = 64;

/// Truncation notice appended inside `<mental_models>` whenever models exceed the render budget.
const TRUNCATION_MARKER: &str = "\n\n…[mental-model snapshot truncated at render budget]";

/// Separator placed between rendered mental-model sections.
const SECTION_SEPARATOR: &str = "\n\n";

/// Hard upper bound on lines per side before computing an LCS diff.
pub const MAX_LCS_LINES: usize = 1_000;

/// Declarative definition of a seed mental model created idempotently per bank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MentalModelSeed {
    /// Stable base identifier for this mental model (e.g. `"user-preferences"`).
    pub id: String,
    /// Human-readable section heading rendered inside `<mental_models>`.
    pub name: String,
    /// Source query guiding server-side reflect generation.
    pub source_query: String,
    /// Scoping modes in which this seed applies.
    pub scopes: Vec<BankScope>,
    /// Whether this seed inherits the active project's retain tags and gets a project-suffixed ID
    /// in [`BankScope::PerProjectTagged`] mode.
    pub project_tagged: bool,
    /// Optional server-side completion token budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Optional static extra tags attached alongside project tags.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_tags: Vec<String>,
    /// Optional server-side refresh trigger configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<MentalModelTrigger>,
}

/// Concrete mental-model seed resolved for a specific [`ResolvedBankTarget`] and [`BankScope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedMentalModelSeed {
    /// Concrete mental-model ID created on the server.
    pub id: String,
    /// Human-readable display title.
    pub name: String,
    /// Source query sent to Hindsight.
    pub source_query: String,
    /// Concrete tags attached to the mental model.
    pub tags: Vec<String>,
    /// Effective completion token budget.
    pub max_tokens: Option<u32>,
    /// Legacy bare IDs treated as already present when their tags match.
    pub legacy_ids: Vec<String>,
    /// Refresh trigger configuration.
    pub trigger: Option<MentalModelTrigger>,
}

/// Summary of an idempotent [`MentalModelManager::ensure_seeded`] run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SeedReport {
    /// Seed IDs newly created on the Hindsight server.
    pub created_ids: Vec<String>,
    /// Seed IDs already present on the server (left untouched).
    pub skipped_ids: Vec<String>,
}

/// Return the built-in curated Hindsight mental-model seeds (`user-preferences`,
/// `project-conventions`, and `project-decisions`).
pub fn builtin_mental_model_seeds() -> Vec<MentalModelSeed> {
    let default_trigger = MentalModelTrigger {
        mode: Some(MentalModelMode::Delta),
        refresh_after_consolidation: Some(true),
        full_refresh_cron: Some("0 3 * * 0".to_owned()),
    };
    vec![
        MentalModelSeed {
            id: "user-preferences".to_owned(),
            name: "User Preferences".to_owned(),
            source_query: "What does the user prefer in coding style, tooling, communication, and review? Capture only durable preferences expressed across sessions, not one-off requests.".to_owned(),
            scopes: vec![
                BankScope::Global,
                BankScope::PerProject,
                BankScope::PerProjectTagged,
            ],
            project_tagged: false,
            max_tokens: Some(4_096),
            extra_tags: Vec::new(),
            trigger: Some(default_trigger.clone()),
        },
        MentalModelSeed {
            id: "project-conventions".to_owned(),
            name: "Project Conventions".to_owned(),
            source_query: "What are this project's conventions for code style, build, testing, release, and pull-request review? Only include conventions that are explicit in the project (settings, scripts, contributor docs, repeatedly enforced in review).".to_owned(),
            scopes: vec![BankScope::PerProject, BankScope::PerProjectTagged],
            project_tagged: true,
            max_tokens: Some(4_096),
            extra_tags: Vec::new(),
            trigger: Some(default_trigger.clone()),
        },
        MentalModelSeed {
            id: "project-decisions".to_owned(),
            name: "Project Decisions".to_owned(),
            source_query: "What durable architectural or product decisions have been made for this project, and what rationale or trade-offs were recorded? Include only decisions that are stable across sessions; exclude transient plans, unresolved ideas, and active task state.".to_owned(),
            scopes: vec![BankScope::PerProject, BankScope::PerProjectTagged],
            project_tagged: true,
            max_tokens: Some(4_096),
            extra_tags: Vec::new(),
            trigger: Some(default_trigger),
        },
    ]
}

/// Coordinator for Hindsight mental-model seeding, tag-filtered loading, bounded rendering,
/// refresh/deletion, and bounded change diffing.
#[derive(Debug, Clone)]
pub struct MentalModelManager {
    seeds: Vec<MentalModelSeed>,
    default_render_budget_chars: usize,
    max_tokens_override: Option<u32>,
}

impl Default for MentalModelManager {
    fn default() -> Self {
        Self::new(builtin_mental_model_seeds())
    }
}

impl MentalModelManager {
    /// Construct a [`MentalModelManager`] with the supplied seed list and default render budget.
    pub const fn new(seeds: Vec<MentalModelSeed>) -> Self {
        Self {
            seeds,
            default_render_budget_chars: MENTAL_MODEL_RENDER_BUDGET_CHARS_DEFAULT,
            max_tokens_override: None,
        }
    }

    /// Override the default character budget used by [`Self::load_rendered_block`].
    pub const fn with_render_budget_chars(mut self, budget_chars: usize) -> Self {
        self.default_render_budget_chars = budget_chars;
        self
    }

    /// Override `max_tokens` for every newly seeded mental model.
    pub const fn with_max_tokens_override(mut self, max_tokens: Option<u32>) -> Self {
        self.max_tokens_override = max_tokens;
        self
    }

    /// Borrow the configured seed definitions.
    pub fn seeds(&self) -> &[MentalModelSeed] {
        &self.seeds
    }

    /// Resolve the concrete seed list applicable to `target` under `scope_mode`.
    pub fn resolve_seeds(
        &self,
        target: &ResolvedBankTarget,
        scope_mode: BankScope,
    ) -> Vec<ResolvedMentalModelSeed> {
        let mut resolved = Vec::new();
        for seed in &self.seeds {
            if !seed.scopes.contains(&scope_mode) {
                continue;
            }
            let tags = collect_seed_tags(seed, target);
            let concrete_id = resolve_seed_id(seed, &tags, scope_mode);
            let legacy_ids = if concrete_id == seed.id {
                Vec::new()
            } else {
                vec![seed.id.clone()]
            };
            resolved.push(ResolvedMentalModelSeed {
                id: concrete_id,
                name: seed.name.clone(),
                source_query: seed.source_query.clone(),
                tags,
                max_tokens: self.max_tokens_override.or(seed.max_tokens),
                legacy_ids,
                trigger: seed.trigger.clone(),
            });
        }
        resolved
    }

    /// Idempotently create any missing seed mental models on `target.bank_id`.
    ///
    /// Existing models (matched by exact ID or legacy ID with identical tag set) are NEVER
    /// modified.
    pub async fn ensure_seeded(
        &self,
        client: &HindsightClient,
        target: &ResolvedBankTarget,
        scope_mode: BankScope,
    ) -> Result<SeedReport, MemoryExtError> {
        let seeds = self.resolve_seeds(target, scope_mode);
        if seeds.is_empty() {
            return Ok(SeedReport::default());
        }

        let existing = client
            .list_mental_models(&target.bank_id, MentalModelDetail::Metadata)
            .await?
            .items;

        let mut report = SeedReport::default();
        for seed in seeds {
            if seed_already_exists(&seed, &existing) {
                report.skipped_ids.push(seed.id);
                continue;
            }
            let options = CreateMentalModelOptions {
                id: Some(seed.id.clone()),
                tags: (!seed.tags.is_empty()).then_some(seed.tags),
                max_tokens: seed.max_tokens,
                trigger: seed.trigger,
            };
            let _created = client
                .create_mental_model(&target.bank_id, &seed.name, &seed.source_query, &options)
                .await?;
            report.created_ids.push(seed.id);
        }
        Ok(report)
    }

    /// Fetch mental models for `target`, filter to visible tags, redact content via `redactor`,
    /// and render a bounded `<mental_models>` block.
    pub async fn load_rendered_block(
        &self,
        client: &HindsightClient,
        target: &ResolvedBankTarget,
        budget_chars: Option<usize>,
        redactor: &MemoryRedactor,
    ) -> Result<Option<String>, MemoryExtError> {
        let response = client
            .list_mental_models(&target.bank_id, MentalModelDetail::Content)
            .await?;

        let mut visible: Vec<MentalModelSummary> = response
            .items
            .into_iter()
            .filter(|model| model_visible_for_tags(model, &target.recall_tags))
            .filter_map(|mut model| {
                let raw = model.content.take()?;
                let (clean_body, _) = redactor.redact_and_sanitize(&raw);
                let safe_body = neutralize_memory_tag_delimiters(&clean_body);
                let trimmed = safe_body.trim().to_owned();
                if trimmed.is_empty() {
                    return None;
                }
                let (clean_name, _) = redactor.redact_and_sanitize(&model.name);
                let safe_name = sanitize_inline_metadata(&clean_name);
                model.name = if safe_name.is_empty() {
                    "Untitled Mental Model".to_owned()
                } else {
                    safe_name
                };
                model.content = Some(trimmed);
                Some(model)
            })
            .collect();

        if visible.is_empty() {
            return Ok(None);
        }

        visible.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then_with(|| left.id.cmp(&right.id))
        });

        let effective_budget = budget_chars.unwrap_or(self.default_render_budget_chars);
        let rendered = Self::render_block(&visible, effective_budget);
        Ok((!rendered.is_empty()).then_some(rendered))
    }

    /// Trigger an out-of-band server refresh for a specific mental model.
    pub async fn refresh(
        &self,
        client: &HindsightClient,
        bank_id: &str,
        mental_model_id: &str,
    ) -> Result<OperationResponse, MemoryExtError> {
        client.refresh_mental_model(bank_id, mental_model_id).await
    }

    /// Delete a specific mental model from `bank_id`.
    pub async fn delete(
        &self,
        client: &HindsightClient,
        bank_id: &str,
        mental_model_id: &str,
    ) -> Result<bool, MemoryExtError> {
        client.delete_mental_model(bank_id, mental_model_id).await
    }

    /// Fetch change history snapshots for `mental_model_id`.
    pub async fn history(
        &self,
        client: &HindsightClient,
        bank_id: &str,
        mental_model_id: &str,
    ) -> Result<Vec<MentalModelHistoryEntry>, MemoryExtError> {
        client
            .get_mental_model_history(bank_id, mental_model_id)
            .await
    }

    /// Format a sorted slice of mental models into a `<mental_models>` block strictly bounded to
    /// `budget_chars` Unicode characters.
    pub fn render_block(models: &[MentalModelSummary], budget_chars: usize) -> String {
        if models.is_empty() || budget_chars < min_render_budget_chars() {
            return String::new();
        }

        let sanitized: Vec<(String, String)> = models
            .iter()
            .filter_map(|model| {
                let raw_body = model.content.as_deref()?;
                let safe_body = neutralize_memory_tag_delimiters(&sanitize_terminal_text(raw_body));
                let trimmed_body = safe_body.trim().to_owned();
                if trimmed_body.is_empty() {
                    return None;
                }
                let safe_name = sanitize_inline_metadata(&sanitize_terminal_text(&model.name));
                let heading = if safe_name.is_empty() {
                    "Untitled Mental Model".to_owned()
                } else {
                    safe_name
                };
                Some((format!("# {heading}\n"), trimmed_body))
            })
            .collect();
        if sanitized.is_empty() {
            return String::new();
        }
        let headers: Vec<&str> = sanitized.iter().map(|(hdr, _)| hdr.as_str()).collect();
        let bodies: Vec<&str> = sanitized.iter().map(|(_, body)| body.as_str()).collect();

        let full_sections: Vec<String> = headers
            .iter()
            .zip(&bodies)
            .map(|(header, body)| format!("{header}{body}"))
            .collect();
        let complete = format!(
            "<mental_models>\n{}\n</mental_models>",
            full_sections.join(SECTION_SEPARATOR)
        );
        if complete.chars().count() <= budget_chars {
            return complete;
        }

        let truncated_overhead = format!("<mental_models>\n{TRUNCATION_MARKER}\n</mental_models>")
            .chars()
            .count();
        let inner_budget = budget_chars.saturating_sub(truncated_overhead);
        let header_cost: usize = headers.iter().map(|hdr| hdr.chars().count()).sum();
        let sep_cost = SECTION_SEPARATOR
            .chars()
            .count()
            .saturating_mul(sanitized.len().saturating_sub(1));

        // Water-fill proportional body budget: shorter models keep their full text and donate
        // unused room to longer models.
        let mut body_budgets = vec![0usize; sanitized.len()];
        let mut remaining = inner_budget
            .saturating_sub(header_cost)
            .saturating_sub(sep_cost);
        let mut order: Vec<usize> = (0..sanitized.len()).collect();
        order.sort_by_key(|&idx| bodies.get(idx).map_or(0, |body| body.chars().count()));

        for (pos, &model_idx) in order.iter().enumerate() {
            let slots_left = order.len().saturating_sub(pos).max(1);
            let even_share = remaining.checked_div(slots_left).unwrap_or(0).max(120);
            let body_chars = bodies.get(model_idx).map_or(0, |body| body.chars().count());
            let allocated = body_chars.min(even_share);
            if let Some(slot) = body_budgets.get_mut(model_idx) {
                *slot = allocated;
            }
            remaining = remaining.saturating_sub(allocated);
        }

        let mut sections = Vec::new();
        let mut consumed = 0usize;
        let mut truncated = false;
        for (idx, header) in headers.iter().enumerate() {
            let body = bodies.get(idx).copied().unwrap_or_default();
            let limit = body_budgets.get(idx).copied().unwrap_or(0);
            let trimmed_body = truncate_with_ellipsis(body, limit);
            if trimmed_body.chars().count() < body.chars().count() {
                truncated = true;
            }
            let section = format!("{header}{trimmed_body}");
            let sep_chars = if sections.is_empty() {
                0
            } else {
                SECTION_SEPARATOR.chars().count()
            };
            let section_cost = section.chars().count().saturating_add(sep_chars);
            if consumed.saturating_add(section_cost) > inner_budget && !sections.is_empty() {
                truncated = true;
                break;
            }
            sections.push(section);
            consumed = consumed.saturating_add(section_cost);
        }

        let tail = if truncated { TRUNCATION_MARKER } else { "" };
        let assembled = format!(
            "<mental_models>\n{}{tail}\n</mental_models>",
            sections.join(SECTION_SEPARATOR)
        );
        if assembled.chars().count() <= budget_chars {
            return assembled;
        }

        let room = budget_chars.saturating_sub(truncated_overhead);
        let joined = sections.join(SECTION_SEPARATOR);
        let clipped = truncate_chars(&joined, room).trim_end();
        format!("<mental_models>\n{clipped}{TRUNCATION_MARKER}\n</mental_models>")
    }

    /// Render a single sanitized inventory line for a mental model.
    pub fn summarize(model: &MentalModelSummary) -> String {
        let safe_id = sanitize_inline_metadata(&sanitize_terminal_text(&model.id));
        let safe_name = sanitize_inline_metadata(&sanitize_terminal_text(&model.name));
        let clean_tags: Vec<String> = model
            .tags
            .iter()
            .map(|tag| sanitize_inline_metadata(&sanitize_terminal_text(tag)))
            .filter(|tag| !tag.is_empty())
            .collect();
        let tags = if clean_tags.is_empty() {
            String::new()
        } else {
            format!(" [{}]", clean_tags.join(", "))
        };
        let refreshed = match model
            .last_refreshed_at
            .as_deref()
            .map(|ts| sanitize_inline_metadata(&sanitize_terminal_text(ts)))
        {
            Some(ts) if !ts.is_empty() => format!(" (refreshed {ts})"),
            _ => " (never refreshed)".to_owned(),
        };
        format!("- {safe_id}: {safe_name}{tags}{refreshed}")
    }

    /// Compute a bounded line-level diff between `previous` and `current` snapshots.
    pub fn diff_content(previous: Option<&str>, current: &str, max_lines: usize) -> String {
        let prev_raw: Vec<&str> = previous.map_or_else(Vec::new, |text| text.split('\n').collect());
        let curr_raw: Vec<&str> = if current.is_empty() {
            Vec::new()
        } else {
            current.split('\n').collect()
        };
        let prev_capped = prev_raw.len() > MAX_LCS_LINES;
        let curr_capped = curr_raw.len() > MAX_LCS_LINES;
        let prev = prev_raw.get(..MAX_LCS_LINES).unwrap_or(&prev_raw);
        let curr = curr_raw.get(..MAX_LCS_LINES).unwrap_or(&curr_raw);

        let common = longest_common_subsequence(prev, curr);
        let mut out = Vec::new();
        let mut prev_idx = 0usize;
        let mut curr_idx = 0usize;
        let mut lcs_idx = 0usize;

        while prev_idx < prev.len() && curr_idx < curr.len() && lcs_idx < common.len() {
            let prev_line = prev.get(prev_idx).copied().unwrap_or_default();
            let curr_line = curr.get(curr_idx).copied().unwrap_or_default();
            let lcs_line = common.get(lcs_idx).copied().unwrap_or_default();
            if prev_line == lcs_line && curr_line == lcs_line {
                out.push(format!("  {prev_line}"));
                prev_idx = prev_idx.saturating_add(1);
                curr_idx = curr_idx.saturating_add(1);
                lcs_idx = lcs_idx.saturating_add(1);
            } else if prev_line != lcs_line {
                out.push(format!("- {prev_line}"));
                prev_idx = prev_idx.saturating_add(1);
            } else {
                out.push(format!("+ {curr_line}"));
                curr_idx = curr_idx.saturating_add(1);
            }
        }
        for &line in prev.get(prev_idx..).unwrap_or_default() {
            out.push(format!("- {line}"));
        }
        for &line in curr.get(curr_idx..).unwrap_or_default() {
            out.push(format!("+ {line}"));
        }
        if prev_capped || curr_capped {
            out.push(format!(
                "… input capped at {MAX_LCS_LINES} lines per side before diff"
            ));
        }

        if max_lines > 0 && out.len() > max_lines {
            let dropped = out.len().saturating_sub(max_lines);
            let head = out.get(..max_lines).unwrap_or(&out);
            return format!("{}\n[…{dropped}ln elided…]", head.join("\n"));
        }
        out.join("\n")
    }
}

/// Check whether a resolved seed is already represented by existing server mental-model metadata.
pub fn seed_already_exists(seed: &ResolvedMentalModelSeed, models: &[MentalModelSummary]) -> bool {
    for model in models {
        if model.id == seed.id {
            return true;
        }
        if seed.legacy_ids.iter().any(|legacy| legacy == &model.id)
            && same_string_set(&model.tags, &seed.tags)
        {
            return true;
        }
    }
    false
}

fn collect_seed_tags(seed: &MentalModelSeed, target: &ResolvedBankTarget) -> Vec<String> {
    let mut tags = Vec::new();
    if seed.project_tagged {
        for tag in &target.retain_tags {
            if !tags.contains(tag) {
                tags.push(tag.clone());
            }
        }
    }
    for extra in &seed.extra_tags {
        if !tags.contains(extra) {
            tags.push(extra.clone());
        }
    }
    tags
}

fn resolve_seed_id(seed: &MentalModelSeed, tags: &[String], scope_mode: BankScope) -> String {
    if scope_mode != BankScope::PerProjectTagged || !seed.project_tagged {
        return seed.id.clone();
    }
    let Some(first_tag) = tags.first() else {
        return seed.id.clone();
    };
    let raw = first_tag
        .strip_prefix(PROJECT_TAG_PREFIX)
        .unwrap_or(first_tag);
    let sanitized = sanitize_segment(raw);
    let suffix = if sanitized.is_empty() {
        "project"
    } else {
        &sanitized
    };
    format!("{}-{suffix}", seed.id)
}

fn same_string_set(left: &[String], right: &[String]) -> bool {
    left.len() == right.len() && left.iter().all(|item| right.contains(item))
}

fn model_visible_for_tags(model: &MentalModelSummary, visible_tags: &[String]) -> bool {
    if visible_tags.is_empty() || model.tags.is_empty() {
        return true;
    }
    model.tags.iter().any(|tag| visible_tags.contains(tag))
}

fn min_render_budget_chars() -> usize {
    "<mental_models>\n\n</mental_models>"
        .chars()
        .count()
        .saturating_add(MIN_CONTENT_ROOM_CHARS)
}

fn truncate_with_ellipsis(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    if max_chars <= 1 {
        return "…".to_owned();
    }
    let prefix = truncate_chars(text, max_chars.saturating_sub(1));
    format!("{prefix}…")
}

fn longest_common_subsequence<'line>(left: &[&'line str], right: &[&'line str]) -> Vec<&'line str> {
    let rows = left.len();
    let cols = right.len();
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let stride = cols.saturating_add(1);
    let mut table = vec![0usize; rows.saturating_add(1).saturating_mul(stride)];

    for (row_idx, &left_line) in left.iter().enumerate() {
        for (col_idx, &right_line) in right.iter().enumerate() {
            let next_val = if left_line == right_line {
                table
                    .get(row_idx.saturating_mul(stride).saturating_add(col_idx))
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(1)
            } else {
                let up = table
                    .get(
                        row_idx
                            .saturating_mul(stride)
                            .saturating_add(col_idx.saturating_add(1)),
                    )
                    .copied()
                    .unwrap_or(0);
                let prev_col = table
                    .get(
                        row_idx
                            .saturating_add(1)
                            .saturating_mul(stride)
                            .saturating_add(col_idx),
                    )
                    .copied()
                    .unwrap_or(0);
                up.max(prev_col)
            };
            let dest = row_idx
                .saturating_add(1)
                .saturating_mul(stride)
                .saturating_add(col_idx.saturating_add(1));
            if let Some(cell) = table.get_mut(dest) {
                *cell = next_val;
            }
        }
    }

    let mut out = Vec::new();
    let mut row_pos = rows;
    let mut col_pos = cols;
    while row_pos > 0 && col_pos > 0 {
        let left_line = left
            .get(row_pos.saturating_sub(1))
            .copied()
            .unwrap_or_default();
        let right_line = right
            .get(col_pos.saturating_sub(1))
            .copied()
            .unwrap_or_default();
        if left_line == right_line {
            out.push(left_line);
            row_pos = row_pos.saturating_sub(1);
            col_pos = col_pos.saturating_sub(1);
        } else {
            let up = table
                .get(
                    row_pos
                        .saturating_sub(1)
                        .saturating_mul(stride)
                        .saturating_add(col_pos),
                )
                .copied()
                .unwrap_or(0);
            let prev_col = table
                .get(
                    row_pos
                        .saturating_mul(stride)
                        .saturating_add(col_pos.saturating_sub(1)),
                )
                .copied()
                .unwrap_or(0);
            if up >= prev_col {
                row_pos = row_pos.saturating_sub(1);
            } else {
                col_pos = col_pos.saturating_sub(1);
            }
        }
    }
    out.reverse();
    out
}
