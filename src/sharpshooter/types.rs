//! Core domain types and bounded configuration constants for Sharpshooter friction-gated
//! project decision memory.

use serde::{Deserialize, Serialize};

/// Hard per-file line ceiling enforced on consolidated decision memory files.
pub const SHARPSHOOTER_MAX_FILE_LINES: usize = 120;

/// Hard per-file byte ceiling enforced on consolidated decision memory files (32 KiB).
pub const SHARPSHOOTER_MAX_FILE_BYTES: usize = 32 * 1024;

/// Hard cap on queued decision deltas per scope.
pub const SHARPSHOOTER_MAX_QUEUE_DELTAS_PER_SCOPE: usize = 512;

/// Hard cap on queued decision deltas per session directory within a scope.
pub const SHARPSHOOTER_MAX_DELTAS_PER_SESSION: usize = 128;

/// Hard cap on a single serialized decision delta file (8 KiB).
pub const SHARPSHOOTER_MAX_DELTA_BYTES: usize = 8 * 1024;

/// Hard cap on deltas admitted from a single extraction call.
pub const SHARPSHOOTER_MAX_DELTAS_PER_EXTRACTION: usize = 16;

/// Smallest allowed minimum prompt length floor (drops one-character acknowledgments).
pub const SHARPSHOOTER_MIN_PROMPT_CHARS_FLOOR: usize = 2;

/// Default prompt contribution injection budget in bytes (16 KiB).
pub const SHARPSHOOTER_DEFAULT_INJECTION_MAX_BYTES: usize = 16 * 1024;

/// Hard upper bound on prompt contribution injection budget in bytes (64 KiB).
pub const SHARPSHOOTER_HARD_MAX_INJECTION_BYTES: usize = 64 * 1024;

/// Default consolidation interval in minutes.
pub const SHARPSHOOTER_DEFAULT_INTERVAL_MINUTES: u64 = 5;

/// Hard cap on retained idempotency keys tracked per scope.
pub const SHARPSHOOTER_MAX_RETAINED_KEYS_PER_SCOPE: usize = 4_096;

/// Decision categories a delta may claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionDeltaKind {
    /// Durable architectural structure or boundary decision.
    ArchitectureDecision,
    /// Durable product requirement or behavior decision.
    ProductDecision,
    /// Durable code/UI/workflow style preference.
    StyleDecision,
    /// Hard invariant or operational constraint.
    Constraint,
    /// Explicitly rejected alternative approach.
    RejectedApproach,
    /// User correction to previously drifted or broken behavior.
    Correction,
}

impl DecisionDeltaKind {
    /// Canonical `snake_case` wire label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArchitectureDecision => "architecture_decision",
            Self::ProductDecision => "product_decision",
            Self::StyleDecision => "style_decision",
            Self::Constraint => "constraint",
            Self::RejectedApproach => "rejected_approach",
            Self::Correction => "correction",
        }
    }

    /// Default target [`DecisionMemoryFile`] for deterministic consolidation routing.
    pub const fn default_target_file(self) -> DecisionMemoryFile {
        match self {
            Self::ArchitectureDecision | Self::Constraint | Self::RejectedApproach => {
                DecisionMemoryFile::Architecture
            }
            Self::ProductDecision => DecisionMemoryFile::Product,
            Self::StyleDecision | Self::Correction => DecisionMemoryFile::Style,
        }
    }
}

/// Provenance of a decision delta relative to the triggering user prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionDeltaSource {
    /// Stated outright in the user prompt.
    ExplicitUser,
    /// Resolved from a short user reply against the preceding assistant question/options.
    ContextualResolution,
}

impl DecisionDeltaSource {
    /// Canonical `snake_case` wire label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExplicitUser => "explicit_user",
            Self::ContextualResolution => "contextual_resolution",
        }
    }
}

/// Friction indicators tagged per delta.
///
/// Consolidation admits a decision only when it demonstrates real friction: a correction,
/// a regression, or a subtle invariant that a fresh agent would plausibly get wrong from code alone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrictionSignals {
    /// User is correcting or re-stating something previously settled.
    pub corrective: bool,
    /// User reports previously working behavior broke or drifted.
    pub regression: bool,
    /// Non-obvious invariant a fresh agent would plausibly miss from code alone.
    pub subtle: bool,
}

impl FrictionSignals {
    /// Return `true` when at least one friction signal is set.
    pub const fn has_friction(self) -> bool {
        self.corrective || self.regression || self.subtle
    }
}

/// One admitted, redacted project-decision delta queued per session until consolidation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionDelta {
    /// Schema version (always `1`).
    pub version: u8,
    /// Decision category.
    pub kind: DecisionDeltaKind,
    /// Timeless normative decision statement.
    pub statement: String,
    /// Alternative explicitly rejected by the user, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_alternative: Option<String>,
    /// Short rationale clause supplied by the user, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
    /// Provenance of the delta.
    pub source: DecisionDeltaSource,
    /// Verbatim substring of the triggering user prompt verified at admission time.
    pub evidence: String,
    /// Friction indicators gating consolidation admission.
    pub friction: FrictionSignals,
    /// Session identifier that produced this delta.
    pub session_id: String,
    /// Wall-clock extraction timestamp (ms since Unix epoch).
    pub timestamp_ms: u64,
}

/// The three canonical project decision memory files, in deterministic prompt-injection order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DecisionMemoryFile {
    /// `architecture.md` — architecture decisions, constraints, and rejected approaches.
    #[serde(rename = "architecture.md")]
    Architecture,
    /// `product.md` — product behavior and scope decisions.
    #[serde(rename = "product.md")]
    Product,
    /// `style.md` — style conventions and recurring corrections.
    #[serde(rename = "style.md")]
    Style,
}

impl DecisionMemoryFile {
    /// All three decision memory files in deterministic prompt-injection order.
    pub const ALL: [Self; 3] = [Self::Architecture, Self::Product, Self::Style];

    /// Exact relative filename inside a scope directory.
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::Architecture => "architecture.md",
            Self::Product => "product.md",
            Self::Style => "style.md",
        }
    }

    /// Markdown heading stem rendered inside prompt contributions.
    pub const fn section_title(self) -> &'static str {
        match self {
            Self::Architecture => "architecture",
            Self::Product => "product",
            Self::Style => "style",
        }
    }

    /// Parse a filename into a [`DecisionMemoryFile`], rejecting unknown names fail-closed.
    pub fn from_file_name(name: &str) -> Option<Self> {
        match name {
            "architecture.md" => Some(Self::Architecture),
            "product.md" => Some(Self::Product),
            "style.md" => Some(Self::Style),
            _ => None,
        }
    }
}

/// Summary of the last successful consolidation pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationSummary {
    /// Timestamp (ms since Unix epoch) when consolidation committed.
    pub at_unix_ms: u64,
    /// Number of session groups processed.
    pub sessions: usize,
    /// Number of queued deltas consumed.
    pub deltas: usize,
    /// Identifier of the consolidation model or engine used.
    pub model: String,
}

/// Last consolidation error recorded for diagnostics and exponential backoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationFailure {
    /// Timestamp (ms since Unix epoch) of the failure.
    pub at_unix_ms: u64,
    /// Redacted failure message.
    pub message: String,
    /// Consecutive failures since the last completed pass.
    pub failures: u32,
}

/// Consolidation bookkeeping persisted in `state.json` per scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharpshooterState {
    /// Schema version (always `1`).
    pub version: u8,
    /// Wall-clock ms of the last completed (or empty-queue) consolidation pass.
    pub last_consolidated_at_ms: u64,
    /// Summary of the last successful consolidation pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_result: Option<ConsolidationSummary>,
    /// Most recent consolidation error, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<ConsolidationFailure>,
}

impl Default for SharpshooterState {
    fn default() -> Self {
        Self {
            version: 1,
            last_consolidated_at_ms: 0,
            last_result: None,
            last_error: None,
        }
    }
}

/// Consolidation trigger policy for [`super::SharpshooterMemorySystem`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ConsolidationTrigger {
    /// Queue deltas only; caller invokes consolidation explicitly or on a schedule.
    #[default]
    Deferred,
    /// Attempt due consolidation after each retained user exchange that admits deltas.
    OnRetainWhenDue,
    /// Force immediate consolidation after each retained user exchange that admits deltas.
    OnRetainImmediate,
}

/// Bounded configuration for [`super::SharpshooterMemorySystem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharpshooterConfig {
    /// Minimum user prompt character count required to run extraction (floor: 2).
    pub min_prompt_chars: usize,
    /// Interval between scheduled consolidation passes in minutes.
    pub interval_minutes: u64,
    /// Maximum rendered byte budget for prompt contributions.
    pub injection_max_bytes: usize,
    /// Maximum queued deltas per scope (clamped to [`SHARPSHOOTER_MAX_QUEUE_DELTAS_PER_SCOPE`]).
    pub max_queue_deltas_per_scope: usize,
    /// Maximum queued deltas per session (clamped to [`SHARPSHOOTER_MAX_DELTAS_PER_SESSION`]).
    pub max_deltas_per_session: usize,
    /// Consolidation trigger behavior on [`oms_sdk::MemorySystem::retain_exchange`].
    pub consolidation_trigger: ConsolidationTrigger,
}

impl Default for SharpshooterConfig {
    fn default() -> Self {
        Self {
            min_prompt_chars: 12,
            interval_minutes: SHARPSHOOTER_DEFAULT_INTERVAL_MINUTES,
            injection_max_bytes: SHARPSHOOTER_DEFAULT_INJECTION_MAX_BYTES,
            max_queue_deltas_per_scope: SHARPSHOOTER_MAX_QUEUE_DELTAS_PER_SCOPE,
            max_deltas_per_session: SHARPSHOOTER_MAX_DELTAS_PER_SESSION,
            consolidation_trigger: ConsolidationTrigger::Deferred,
        }
    }
}

impl SharpshooterConfig {
    /// Return a copy with all capacities clamped to hard crate ceilings.
    pub fn normalized(self) -> Self {
        Self {
            min_prompt_chars: self
                .min_prompt_chars
                .max(SHARPSHOOTER_MIN_PROMPT_CHARS_FLOOR),
            interval_minutes: self.interval_minutes,
            injection_max_bytes: self
                .injection_max_bytes
                .clamp(256, SHARPSHOOTER_HARD_MAX_INJECTION_BYTES),
            max_queue_deltas_per_scope: self
                .max_queue_deltas_per_scope
                .clamp(1, SHARPSHOOTER_MAX_QUEUE_DELTAS_PER_SCOPE),
            max_deltas_per_session: self
                .max_deltas_per_session
                .clamp(1, SHARPSHOOTER_MAX_DELTAS_PER_SESSION),
            consolidation_trigger: self.consolidation_trigger,
        }
    }
}
