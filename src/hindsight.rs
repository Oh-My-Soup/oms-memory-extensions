//! Hindsight remote memory backend with DNS-pinned brokered HTTP transport, bank scoping,
//! curated mental models, durable idempotent outbox, and hard scope erasure.

pub mod bank;
pub mod client;
pub mod content;
pub mod mental_models;
pub mod outbox;
pub mod ssrf;
pub mod system;

pub use bank::{
    BankScope, DEFAULT_BANK_NAME, MAX_BANK_SEGMENT_BYTES, PROJECT_TAG_PREFIX, RecallTagsMatch,
    ResolvedBankTarget, project_slug_for_scope, sanitize_segment,
};
pub use client::{
    BankProfileResponse, CreateBankOptions, CreateMentalModelOptions, DEFAULT_MAX_REQUEST_BYTES,
    DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_RECALL_TIMEOUT_MS, DEFAULT_REFLECT_TIMEOUT_MS,
    DEFAULT_REQUEST_TIMEOUT_MS, DEFAULT_RETAIN_TIMEOUT_MS, HindsightClient, HindsightClientConfig,
    HindsightTimeouts, MAX_MENTAL_MODEL_PAGES, MAX_TIMEOUT_MS, MIN_TIMEOUT_MS, MemoryItemInput,
    MentalModelDetail, MentalModelHistoryEntry, MentalModelListResponse, MentalModelMode,
    MentalModelSummary, MentalModelTrigger, OperationResponse, PinnedHttpStreamBroker,
    RecallBudget, RecallOptions, RecallResponse, RecallResult, ReflectOptions, ReflectResponse,
    RetainBatchOptions, RetainResponse, UpdateMode,
};
pub use content::{
    DEFAULT_RECALL_MAX_QUERY_CHARS, DEFAULT_RECALL_PREAMBLE, ExtractedExchange, HindsightMessage,
    MAX_RETAINED_EXCHANGE_BYTES, compose_recall_query, extract_exchange_payload, format_memories,
    format_retention_transcript, has_substantive_content, neutralize_memory_tag_delimiters,
    render_memories_block, sanitize_inline_metadata, strip_memory_tags,
};
pub use mental_models::{
    MAX_LCS_LINES, MENTAL_MODEL_RENDER_BUDGET_CHARS_DEFAULT, MentalModelManager, MentalModelSeed,
    ResolvedMentalModelSeed, SeedReport, builtin_mental_model_seeds, seed_already_exists,
};
pub use outbox::{
    DEFAULT_EVENT_TTL_MS, DrainReport, ERASURE_MANIFEST_SHARD_ENTRIES, EnqueueOutcome,
    HindsightOutbox, MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE, MAX_ERASURE_MANIFEST_ENTRIES_PER_SCOPE,
    MAX_ERASURE_MANIFEST_SHARDS, MAX_OUTBOX_BATCH_SIZE, MAX_OUTBOX_EVENT_BYTES,
    MAX_OUTBOX_EVENTS_PER_SCOPE, MAX_QUARANTINE_EVENTS_PER_SCOPE, OutboxConfig, OutboxEnqueueInput,
    OutboxEvent, TrackedRemoteDocument, format_unix_ms_rfc3339_utc,
};
pub use ssrf::{
    DEFAULT_DNS_TIMEOUT, DnsResolver, HARD_MAX_DNS_TIMEOUT, MAX_RESOLVED_ADDRS, SsrfGuard,
    SsrfPolicy, StaticDnsResolver, TokioDnsResolver, ValidatedEndpoint, validate_hostname,
    validate_ip,
};
pub use system::{
    HINDSIGHT_MODULE_ID, HindsightMemoryConfig, HindsightMemorySystem, MentalModelsPolicy,
    RecallMode, RetainDeliveryMode,
};
