//! Bank scope routing and project-tag derivation for Hindsight remote memory.

use oms_contracts::ExecutionContextScope;
use serde::{Deserialize, Serialize};

use crate::error::MemoryExtError;

/// Default Hindsight base bank identifier when no custom bank ID is configured.
pub const DEFAULT_BANK_NAME: &str = "oms";

/// Tag prefix attached to project-scoped memories in [`BankScope::PerProjectTagged`] mode.
pub const PROJECT_TAG_PREFIX: &str = "project:";

/// Maximum length in bytes of a sanitized bank identifier or tag segment.
pub const MAX_BANK_SEGMENT_BYTES: usize = 96;

/// Tag matching strategy sent to Hindsight recall and reflect endpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallTagsMatch {
    /// Match any provided tag while still surfacing untagged global memories.
    #[default]
    Any,
    /// Require all provided tags while still surfacing untagged global memories.
    All,
    /// Match any provided tag strictly, excluding untagged memories.
    AnyStrict,
    /// Require all provided tags strictly, excluding untagged memories.
    AllStrict,
}

impl RecallTagsMatch {
    /// Wire string representation expected by the Hindsight HTTP API.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::All => "all",
            Self::AnyStrict => "any_strict",
            Self::AllStrict => "all_strict",
        }
    }
}

/// Bank scoping strategy controlling how OMS execution contexts map to Hindsight banks and tags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BankScope {
    /// Single shared bank with no per-project tag filter.
    Global,
    /// Dedicated bank per project scope (`<base>-<project_slug>`) for hard bank-level isolation.
    PerProject,
    /// Single shared bank where project retains carry a `project:<slug>` tag and recall filters on it.
    #[default]
    PerProjectTagged,
}

impl BankScope {
    /// Canonical lowercase configuration label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::PerProject => "per-project",
            Self::PerProjectTagged => "per-project-tagged",
        }
    }

    /// Resolve an [`ExecutionContextScope`] into a concrete Hindsight [`ResolvedBankTarget`].
    pub fn resolve(
        self,
        base_bank_id: Option<&str>,
        bank_id_prefix: Option<&str>,
        scope: &ExecutionContextScope,
        recall_tags_match: RecallTagsMatch,
    ) -> Result<ResolvedBankTarget, MemoryExtError> {
        let base = compose_base_bank_id(base_bank_id, bank_id_prefix)?;
        let slug = project_slug_for_scope(scope);

        match self {
            Self::Global => Ok(ResolvedBankTarget {
                bank_id: base,
                retain_tags: Vec::new(),
                recall_tags: Vec::new(),
                recall_tags_match: None,
                project_slug: slug,
            }),
            Self::PerProject => {
                let bank_id = match &slug {
                    Some(project_slug) => format!("{base}-{project_slug}"),
                    None => base,
                };
                Ok(ResolvedBankTarget {
                    bank_id,
                    retain_tags: Vec::new(),
                    recall_tags: Vec::new(),
                    recall_tags_match: None,
                    project_slug: slug,
                })
            }
            Self::PerProjectTagged => {
                let tags = match &slug {
                    Some(project_slug) => vec![format!("{PROJECT_TAG_PREFIX}{project_slug}")],
                    None => Vec::new(),
                };
                let match_mode = (!tags.is_empty()).then_some(recall_tags_match);
                Ok(ResolvedBankTarget {
                    bank_id: base,
                    retain_tags: tags.clone(),
                    recall_tags: tags,
                    recall_tags_match: match_mode,
                    project_slug: slug,
                })
            }
        }
    }

    /// Resolve an explicit project display name into a [`ResolvedBankTarget`].
    pub fn resolve_for_project_name(
        self,
        base_bank_id: Option<&str>,
        bank_id_prefix: Option<&str>,
        project_name: &str,
        recall_tags_match: RecallTagsMatch,
    ) -> Result<ResolvedBankTarget, MemoryExtError> {
        let base = compose_base_bank_id(base_bank_id, bank_id_prefix)?;
        let sanitized = sanitize_segment(project_name);
        let slug = if sanitized.is_empty() {
            "unknown".to_owned()
        } else {
            sanitized
        };

        match self {
            Self::Global => Ok(ResolvedBankTarget {
                bank_id: base,
                retain_tags: Vec::new(),
                recall_tags: Vec::new(),
                recall_tags_match: None,
                project_slug: Some(slug),
            }),
            Self::PerProject => Ok(ResolvedBankTarget {
                bank_id: format!("{base}-{slug}"),
                retain_tags: Vec::new(),
                recall_tags: Vec::new(),
                recall_tags_match: None,
                project_slug: Some(slug),
            }),
            Self::PerProjectTagged => {
                let tag = format!("{PROJECT_TAG_PREFIX}{slug}");
                Ok(ResolvedBankTarget {
                    bank_id: base,
                    retain_tags: vec![tag.clone()],
                    recall_tags: vec![tag],
                    recall_tags_match: Some(recall_tags_match),
                    project_slug: Some(slug),
                })
            }
        }
    }
}

/// Concrete resolved Hindsight bank identifier and tag routing filters for one scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedBankTarget {
    /// Target Hindsight bank ID.
    pub bank_id: String,
    /// Tags applied to project-scoped retain operations (empty when untagged).
    pub retain_tags: Vec<String>,
    /// Tags applied to recall and reflect queries (empty when unfiltered).
    pub recall_tags: Vec<String>,
    /// Tag match strategy sent alongside `recall_tags`.
    pub recall_tags_match: Option<RecallTagsMatch>,
    /// Deterministic sanitized project/context slug when non-global.
    pub project_slug: Option<String>,
}

fn compose_base_bank_id(
    base_bank_id: Option<&str>,
    bank_id_prefix: Option<&str>,
) -> Result<String, MemoryExtError> {
    let raw_base = base_bank_id.map_or(DEFAULT_BANK_NAME, str::trim);
    let effective_base = if raw_base.is_empty() {
        DEFAULT_BANK_NAME
    } else {
        raw_base
    };
    let clean_base = sanitize_segment(effective_base);
    if clean_base.is_empty() {
        return Err(MemoryExtError::InvalidArgument(
            "Hindsight base bank_id must contain at least one alphanumeric character".to_owned(),
        ));
    }

    let clean_prefix = bank_id_prefix
        .map(str::trim)
        .filter(|prefix| !prefix.is_empty())
        .map(sanitize_segment)
        .filter(|prefix| !prefix.is_empty());

    let combined = match clean_prefix {
        Some(prefix) => format!("{prefix}-{clean_base}"),
        None => clean_base,
    };
    Ok(combined)
}

/// Derive a deterministic, collision-resistant lowercase slug for an [`ExecutionContextScope`].
///
/// Project scopes embed the leading 12 hex characters of `project_fingerprint` so two distinct
/// repositories sharing the same directory basename never collide in shared or per-project banks.
pub fn project_slug_for_scope(scope: &ExecutionContextScope) -> Option<String> {
    match scope {
        ExecutionContextScope::UserGlobal => None,
        ExecutionContextScope::Profile { profile_id } => {
            let clean = sanitize_segment(profile_id);
            let suffix = if clean.is_empty() { "default" } else { &clean };
            Some(format!("profile-{suffix}"))
        }
        ExecutionContextScope::Project {
            project_fingerprint,
            label,
        } => {
            let fp_prefix = project_fingerprint
                .as_hex()
                .get(..12)
                .unwrap_or_else(|| project_fingerprint.as_hex());
            let base_label = label
                .as_deref()
                .and_then(extract_path_basename)
                .map(sanitize_segment)
                .filter(|seg| !seg.is_empty());
            match base_label {
                Some(name) => {
                    let trimmed = name.get(..48).unwrap_or(&name);
                    Some(format!("{trimmed}-{fp_prefix}"))
                }
                None => Some(format!("proj-{fp_prefix}")),
            }
        }
        ExecutionContextScope::Session {
            session_id,
            branch_id,
        } => Some(format!(
            "session-{}-b{}",
            session_id.as_u64(),
            branch_id.as_u64()
        )),
    }
}

fn extract_path_basename(raw: &str) -> Option<&str> {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return None;
    }
    trimmed
        .rsplit(['/', '\\'])
        .next()
        .filter(|seg| !seg.is_empty())
}

/// Sanitize a bank ID or tag segment to lowercase ASCII `[a-z0-9._-]`, bounded to
/// [`MAX_BANK_SEGMENT_BYTES`].
pub fn sanitize_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_BANK_SEGMENT_BYTES));
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        let mapped = if lower.is_ascii_alphanumeric() || matches!(lower, '.' | '_' | '-') {
            prev_dash = lower == '-';
            Some(lower)
        } else if !prev_dash && !out.is_empty() {
            prev_dash = true;
            Some('-')
        } else {
            None
        };
        if let Some(accepted) = mapped {
            if out.len() >= MAX_BANK_SEGMENT_BYTES {
                break;
            }
            out.push(accepted);
        }
    }
    out.trim_matches('-').to_owned()
}
