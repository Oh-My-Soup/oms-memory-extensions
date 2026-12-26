//! Friction-gated decision consolidator writing `architecture.md`, `product.md`, and `style.md`
//! atomically through confined private storage (`ConfinedRoot` + `private::replace_file`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use async_trait::async_trait;
use oms_contracts::ExecutionContextScope;

use crate::{
    error::MemoryExtError,
    placement::scope_dir_key,
    redaction::MemoryRedactor,
    sharpshooter::{
        queue::{DecisionDeltaQueue, QueuedDeltaToken, SessionDeltaGroup},
        types::{
            ConsolidationFailure, ConsolidationSummary, DecisionMemoryFile,
            SHARPSHOOTER_MAX_FILE_BYTES, SHARPSHOOTER_MAX_FILE_LINES, SharpshooterState,
        },
    },
    storage::ConfinedMemoryStore,
};

/// Minimum retry backoff delay after a failed consolidation pass (1 minute).
const MIN_RETRY_BACKOFF_MS: u64 = 60_000;

/// Maximum retry backoff delay after consecutive failed consolidation passes (6 hours).
const MAX_RETRY_BACKOFF_MS: u64 = 6 * 60 * 60_000;

/// Maximum serialized size of `state.json`.
const MAX_STATE_FILE_BYTES: usize = 8 * 1024;

/// Input supplied to a [`ConsolidationModelPort`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsolidationInput {
    /// Current contents of `architecture.md`, `product.md`, and `style.md`.
    pub current_files: BTreeMap<DecisionMemoryFile, String>,
    /// Chronologically ordered session delta groups waiting to be consolidated.
    pub session_groups: Vec<SessionDeltaGroup>,
    /// Hard line ceiling enforced on every replacement file.
    pub max_file_lines: usize,
}

/// Complete replacement content for one Sharpshooter decision memory file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplacementFile {
    /// Target decision file.
    pub file: DecisionMemoryFile,
    /// Full replacement markdown content.
    pub content: String,
}

/// Output returned by a [`ConsolidationModelPort`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsolidationModelOutput {
    /// Identifier of the model or consolidator that produced `files`.
    pub model_id: String,
    /// Complete replacement files to validate and commit atomically.
    pub files: Vec<ReplacementFile>,
}

/// Pluggable async port synthesizing consolidated decision files from queued deltas.
#[async_trait]
pub trait ConsolidationModelPort: Send + Sync {
    /// Produce replacement contents for the decision files affected by `input.session_groups`.
    async fn consolidate(
        &self,
        input: &ConsolidationInput,
    ) -> Result<ConsolidationModelOutput, MemoryExtError>;
}

/// Deterministic offline [`ConsolidationModelPort`] enforcing friction gating (`corrective ||
/// regression || subtle`), category-to-file routing, newest-wins deduplication, and the hard
/// 120-line ceiling without requiring an external LLM.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicConsolidationModel;

#[async_trait]
impl ConsolidationModelPort for DeterministicConsolidationModel {
    async fn consolidate(
        &self,
        input: &ConsolidationInput,
    ) -> Result<ConsolidationModelOutput, MemoryExtError> {
        let mut lines_by_file: BTreeMap<DecisionMemoryFile, Vec<String>> = BTreeMap::new();
        for file in DecisionMemoryFile::ALL {
            let existing = input
                .current_files
                .get(&file)
                .map_or("", String::as_str)
                .lines()
                .map(str::trim_end)
                .filter(|line| !line.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            lines_by_file.insert(file, existing);
        }

        for group in &input.session_groups {
            for queued in &group.deltas {
                let delta = &queued.delta;
                if !delta.friction.has_friction() {
                    continue;
                }
                let target_file = delta.kind.default_target_file();
                let formatted = format_deterministic_bullet(delta);
                if let Some(lines) = lines_by_file.get_mut(&target_file) {
                    // Newest wins: remove identical prior line if present before appending.
                    lines.retain(|existing| existing != &formatted);
                    lines.push(formatted);
                }
            }
        }

        let max_lines = input.max_file_lines.clamp(1, SHARPSHOOTER_MAX_FILE_LINES);
        let mut files = Vec::with_capacity(DecisionMemoryFile::ALL.len());
        for file in DecisionMemoryFile::ALL {
            let mut lines = lines_by_file.remove(&file).unwrap_or_default();
            if lines.len() > max_lines {
                let drop_count = lines.len().saturating_sub(max_lines);
                lines.drain(0..drop_count);
            }
            let content = if lines.is_empty() {
                String::new()
            } else {
                format!("{}\n", lines.join("\n"))
            };
            files.push(ReplacementFile { file, content });
        }

        Ok(ConsolidationModelOutput {
            model_id: "deterministic-local".to_owned(),
            files,
        })
    }
}

/// Reason why a non-forced consolidation pass did not apply updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConsolidationSkipReason {
    /// Scheduled interval or retry backoff window has not elapsed yet.
    NotDue,
    /// Delta queue contained no pending deltas (state timestamp advanced).
    EmptyQueue,
}

/// Result returned by [`DecisionConsolidator::consolidate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsolidationOutcome {
    /// Consolidation committed updated decision files and consumed queued deltas.
    Applied {
        /// Number of sessions processed.
        sessions: usize,
        /// Number of deltas consumed.
        deltas: usize,
        /// Model identifier recorded in `state.json`.
        model_id: String,
    },
    /// Consolidation skipped cleanly.
    Skipped(ConsolidationSkipReason),
}

/// Friction-gated decision consolidator backed by [`ConfinedMemoryStore`].
pub struct DecisionConsolidator {
    store: Arc<ConfinedMemoryStore>,
    model: Arc<dyn ConsolidationModelPort>,
    redactor: MemoryRedactor,
    interval_minutes: u64,
}

impl std::fmt::Debug for DecisionConsolidator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DecisionConsolidator")
            .field("interval_minutes", &self.interval_minutes)
            .finish_non_exhaustive()
    }
}

impl DecisionConsolidator {
    /// Create a [`DecisionConsolidator`] over `store` using `model` and `redactor`.
    pub fn new(
        store: Arc<ConfinedMemoryStore>,
        model: Arc<dyn ConsolidationModelPort>,
        redactor: MemoryRedactor,
        interval_minutes: u64,
    ) -> Self {
        Self {
            store,
            model,
            redactor,
            interval_minutes,
        }
    }

    /// Compute the earliest wall-clock timestamp (ms) when the next non-forced pass may run.
    ///
    /// After consecutive failures, applies exponential backoff `interval * 2^(failures - 1)`
    /// clamped to `[1 min, 6 hours]` past the last failure timestamp.
    pub fn next_consolidation_at_ms(state: &SharpshooterState, interval_minutes: u64) -> u64 {
        let interval_ms = interval_minutes.saturating_mul(60_000);
        let next_regular = state.last_consolidated_at_ms.saturating_add(interval_ms);
        let failures = consecutive_failures(state);
        if failures == 0 {
            return next_regular;
        }
        let Some(last_err) = &state.last_error else {
            return next_regular;
        };
        let shift = failures.saturating_sub(1).min(16);
        let multiplier = 1_u64.checked_shl(shift).unwrap_or(u64::MAX);
        let base_ms = interval_ms.max(MIN_RETRY_BACKOFF_MS);
        let backoff_ms = base_ms.saturating_mul(multiplier).min(MAX_RETRY_BACKOFF_MS);
        next_regular.max(last_err.at_unix_ms.saturating_add(backoff_ms))
    }

    /// Render grouped session deltas as deterministic markdown for consolidation prompts or
    /// queue previews.
    pub fn render_sessions_markdown(groups: &[SessionDeltaGroup]) -> String {
        let mut blocks = Vec::with_capacity(groups.len());
        for group in groups {
            let mut lines = Vec::with_capacity(group.deltas.len().saturating_add(1));
            lines.push(format!("### session {}", group.session_id));
            for queued in &group.deltas {
                let delta = &queued.delta;
                let mut fields = vec![
                    format!("kind={}", delta.kind.as_str()),
                    format!("statement={:?}", delta.statement),
                    format!("evidence={:?}", delta.evidence),
                    format!("source={}", delta.source.as_str()),
                    format!(
                        "friction(corrective={}, regression={}, subtle={})",
                        delta.friction.corrective, delta.friction.regression, delta.friction.subtle
                    ),
                ];
                if let Some(rejected) = &delta.rejected_alternative {
                    fields.push(format!("rejected_alternative={rejected:?}"));
                }
                if let Some(rationale) = &delta.rationale {
                    fields.push(format!("rationale={rationale:?}"));
                }
                lines.push(format!("- {}", fields.join("; ")));
            }
            blocks.push(lines.join("\n"));
        }
        blocks.join("\n\n")
    }

    /// Read consolidation state for `scope`; missing or corrupt state yields epoch defaults.
    pub fn read_state(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<SharpshooterState, MemoryExtError> {
        let rel = scope_state_path(scope);
        let Some(bytes) = self.store.read_bounded(&rel, MAX_STATE_FILE_BYTES)? else {
            return Ok(SharpshooterState::default());
        };
        let parsed = serde_json::from_slice::<SharpshooterState>(&bytes).ok();
        Ok(match parsed {
            Some(state) if state.version == 1 => state,
            _ => SharpshooterState::default(),
        })
    }

    /// Atomically persist consolidation state for `scope`.
    pub fn write_state(
        &self,
        scope: &ExecutionContextScope,
        state: &SharpshooterState,
    ) -> Result<(), MemoryExtError> {
        let encoded = serde_json::to_vec_pretty(state)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        self.store
            .write_private_atomic(&scope_state_path(scope), &encoded)
    }

    /// Read the current contents of all three decision memory files for `scope`.
    pub fn read_decision_files(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<BTreeMap<DecisionMemoryFile, String>, MemoryExtError> {
        let mut files = BTreeMap::new();
        for file in DecisionMemoryFile::ALL {
            let rel = scope_memory_file_path(scope, file);
            let content = match self.store.read_bounded(&rel, SHARPSHOOTER_MAX_FILE_BYTES)? {
                Some(bytes) => String::from_utf8(bytes).map_err(|err| {
                    MemoryExtError::Serialization(format!(
                        "decision file `{}` is not valid UTF-8: {err}",
                        file.file_name()
                    ))
                })?,
                None => String::new(),
            };
            files.insert(file, content);
        }
        Ok(files)
    }

    /// Execute one consolidation pass for `scope`.
    ///
    /// Enforces schedule/backoff gating (unless `force` is `true`), secret redaction via
    /// `oms-redaction-kernel`, 120-line and byte caps, anti-wipe validation, atomic private file
    /// replacement, and post-commit delta consumption.
    pub async fn consolidate(
        &self,
        scope: &ExecutionContextScope,
        queue: &DecisionDeltaQueue,
        force: bool,
        now_unix_ms: u64,
    ) -> Result<ConsolidationOutcome, MemoryExtError> {
        let state = self.read_state(scope)?;
        if !force && now_unix_ms < Self::next_consolidation_at_ms(&state, self.interval_minutes) {
            return Ok(ConsolidationOutcome::Skipped(
                ConsolidationSkipReason::NotDue,
            ));
        }

        let groups = queue.list_grouped(scope)?;
        if groups.is_empty() {
            let updated = SharpshooterState {
                last_consolidated_at_ms: now_unix_ms,
                ..state
            };
            self.write_state(scope, &updated)?;
            return Ok(ConsolidationOutcome::Skipped(
                ConsolidationSkipReason::EmptyQueue,
            ));
        }

        let current_files = self.read_decision_files(scope)?;
        let input = ConsolidationInput {
            current_files: current_files.clone(),
            session_groups: groups.clone(),
            max_file_lines: SHARPSHOOTER_MAX_FILE_LINES,
        };

        let model_output = match self.model.consolidate(&input).await {
            Ok(output) => output,
            Err(err) => {
                self.record_failure(scope, &state, now_unix_ms, &err.to_string())?;
                return Err(err);
            }
        };

        let validated = match validate_and_redact_replacements(
            &model_output.files,
            &current_files,
            &self.redactor,
        ) {
            Ok(files) => files,
            Err(err) => {
                self.record_failure(scope, &state, now_unix_ms, &err.to_string())?;
                return Err(err);
            }
        };

        for replacement in &validated {
            let rel = scope_memory_file_path(scope, replacement.file);
            self.store
                .write_private_atomic(&rel, replacement.content.as_bytes())?;
        }

        let tokens: Vec<QueuedDeltaToken> = groups
            .iter()
            .flat_map(|group| group.deltas.iter().map(|queued| queued.token.clone()))
            .collect();
        let delta_count = tokens.len();
        let _consumed = queue.consume(scope, &tokens)?;

        let clean_model = self.redactor.redact_and_sanitize(&model_output.model_id).0;
        let next_state = SharpshooterState {
            version: 1,
            last_consolidated_at_ms: now_unix_ms,
            last_result: Some(ConsolidationSummary {
                at_unix_ms: now_unix_ms,
                sessions: groups.len(),
                deltas: delta_count,
                model: clean_model.clone(),
            }),
            last_error: None,
        };
        self.write_state(scope, &next_state)?;

        Ok(ConsolidationOutcome::Applied {
            sessions: groups.len(),
            deltas: delta_count,
            model_id: clean_model,
        })
    }

    fn record_failure(
        &self,
        scope: &ExecutionContextScope,
        prior_state: &SharpshooterState,
        now_unix_ms: u64,
        raw_message: &str,
    ) -> Result<(), MemoryExtError> {
        let (clean_msg, _) = self.redactor.redact_and_sanitize(raw_message);
        let failures = consecutive_failures(prior_state).saturating_add(1);
        let updated = SharpshooterState {
            last_error: Some(ConsolidationFailure {
                at_unix_ms: now_unix_ms,
                message: clean_msg,
                failures,
            }),
            ..prior_state.clone()
        };
        self.write_state(scope, &updated)
    }
}

/// Validate and redact replacement files returned by a [`ConsolidationModelPort`].
///
/// Enforces:
/// - No duplicate filenames in the replacement set.
/// - Mandatory redaction via `oms-redaction-kernel` on every byte written.
/// - Hard [`SHARPSHOOTER_MAX_FILE_LINES`] (120) line ceiling and [`SHARPSHOOTER_MAX_FILE_BYTES`]
///   byte ceiling per file.
/// - Anti-wipe protection refusing all-empty output when existing decision files are non-empty.
pub fn validate_and_redact_replacements(
    files: &[ReplacementFile],
    current_files: &BTreeMap<DecisionMemoryFile, String>,
    redactor: &MemoryRedactor,
) -> Result<Vec<ReplacementFile>, MemoryExtError> {
    let mut seen = BTreeSet::new();
    let mut validated = Vec::with_capacity(files.len());

    for item in files {
        if !seen.insert(item.file) {
            return Err(MemoryExtError::InvalidArgument(format!(
                "consolidation output contains duplicate `{}`",
                item.file.file_name()
            )));
        }
        let (redacted, _) = redactor.redact_and_sanitize(&item.content);
        if redacted.len() > SHARPSHOOTER_MAX_FILE_BYTES {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "`{}` exceeds maximum {SHARPSHOOTER_MAX_FILE_BYTES} bytes",
                item.file.file_name()
            )));
        }
        let line_count = count_markdown_lines(&redacted);
        if line_count > SHARPSHOOTER_MAX_FILE_LINES {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "`{}` has {line_count} lines, exceeding the {SHARPSHOOTER_MAX_FILE_LINES}-line limit",
                item.file.file_name()
            )));
        }
        validated.push(ReplacementFile {
            file: item.file,
            content: redacted,
        });
    }

    let had_existing_content = current_files
        .values()
        .any(|content| !content.trim().is_empty());
    let mut projected = current_files.clone();
    for item in &validated {
        projected.insert(item.file, item.content.clone());
    }
    let projected_empty = projected.values().all(|content| content.trim().is_empty());
    if had_existing_content && projected_empty {
        return Err(MemoryExtError::InvalidArgument(
            "consolidation returned all-empty content; refusing to wipe existing memory files"
                .to_owned(),
        ));
    }

    Ok(validated)
}

fn consecutive_failures(state: &SharpshooterState) -> u32 {
    let Some(err) = &state.last_error else {
        return 0;
    };
    if err.at_unix_ms < state.last_consolidated_at_ms {
        return 0;
    }
    err.failures.max(1)
}

fn count_markdown_lines(content: &str) -> usize {
    let trimmed = content.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return 0;
    }
    trimmed.lines().count()
}

fn format_deterministic_bullet(delta: &crate::sharpshooter::types::DecisionDelta) -> String {
    let mut line = format!("- {}", delta.statement.trim());
    if let Some(rejected) = delta.rejected_alternative.as_deref() {
        line.push_str(" (avoid: ");
        line.push_str(rejected.trim());
        line.push(')');
    }
    if let Some(rationale) = delta.rationale.as_deref() {
        line.push_str(" — ");
        line.push_str(rationale.trim());
    }
    line
}

pub(super) fn scope_memory_file_path(
    scope: &ExecutionContextScope,
    file: DecisionMemoryFile,
) -> String {
    format!("scopes/{}/{}", scope_dir_key(scope), file.file_name())
}

fn scope_state_path(scope: &ExecutionContextScope) -> String {
    format!("scopes/{}/state.json", scope_dir_key(scope))
}
