//! Sharpshooter friction-gated project decision memory backend with host-enforced verbatim
//! evidence admission, confined atomic delta queue, consolidated decision files, and hard
//! scope erasure.

pub mod consolidator;
pub mod extractor;
pub mod queue;
pub mod system;
pub mod types;

pub use consolidator::{
    ConsolidationInput, ConsolidationModelOutput, ConsolidationModelPort, ConsolidationOutcome,
    ConsolidationSkipReason, DecisionConsolidator, DeterministicConsolidationModel,
    ReplacementFile, validate_and_redact_replacements,
};
pub use extractor::{
    ExtractionCandidate, ExtractionEnvelope, FrictionExtractorPort, NoopFrictionExtractor,
    admit_delta, build_extraction_envelope,
};
pub use queue::{
    DecisionDeltaQueue, QueuedDelta, QueuedDeltaToken, SessionDeltaGroup, sanitize_session_id,
};
pub use system::{
    SHARPSHOOTER_MODULE_ID, SharpshooterFileSnapshot, SharpshooterMemorySystem,
    SharpshooterSearchHit, SharpshooterStatus,
};
pub use types::{
    ConsolidationFailure, ConsolidationSummary, ConsolidationTrigger, DecisionDelta,
    DecisionDeltaKind, DecisionDeltaSource, DecisionMemoryFile, FrictionSignals,
    SHARPSHOOTER_DEFAULT_INJECTION_MAX_BYTES, SHARPSHOOTER_DEFAULT_INTERVAL_MINUTES,
    SHARPSHOOTER_HARD_MAX_INJECTION_BYTES, SHARPSHOOTER_MAX_DELTA_BYTES,
    SHARPSHOOTER_MAX_DELTAS_PER_EXTRACTION, SHARPSHOOTER_MAX_DELTAS_PER_SESSION,
    SHARPSHOOTER_MAX_FILE_BYTES, SHARPSHOOTER_MAX_FILE_LINES,
    SHARPSHOOTER_MAX_QUEUE_DELTAS_PER_SCOPE, SHARPSHOOTER_MAX_RETAINED_KEYS_PER_SCOPE,
    SHARPSHOOTER_MIN_PROMPT_CHARS_FLOOR, SharpshooterConfig, SharpshooterState,
};
