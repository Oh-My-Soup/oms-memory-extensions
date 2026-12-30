//! Configuration and wire DTOs for [`super::HindsightClient`].

use std::{collections::BTreeMap, fmt};

use oms_contracts::{CredentialScope, SecretHandleId};
use serde::{Deserialize, Serialize};

use crate::hindsight::{bank::RecallTagsMatch, ssrf::SsrfPolicy};

/// Default per-request client deadline in milliseconds.
pub const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 30_000;

/// Default recall request deadline in milliseconds.
pub const DEFAULT_RECALL_TIMEOUT_MS: u64 = 30_000;

/// Default retain request deadline in milliseconds.
pub const DEFAULT_RETAIN_TIMEOUT_MS: u64 = 60_000;

/// Default reflect request deadline in milliseconds.
pub const DEFAULT_REFLECT_TIMEOUT_MS: u64 = 120_000;

/// Minimum allowed HTTP timeout in milliseconds.
pub const MIN_TIMEOUT_MS: u64 = 500;

/// Maximum allowed HTTP timeout in milliseconds.
pub const MAX_TIMEOUT_MS: u64 = 300_000;

/// Default maximum outbound JSON request body size in bytes (2 MiB).
pub const DEFAULT_MAX_REQUEST_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum inbound HTTP response body size in bytes (4 MiB).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Hard cap on pagination loops when listing mental models to prevent hostile infinite loops.
pub const MAX_MENTAL_MODEL_PAGES: usize = 32;

/// Default `User-Agent` header sent to Hindsight endpoints.
const DEFAULT_USER_AGENT: &str = "oms-memory-extensions/0.1.0";

/// Per-operation HTTP deadline configuration (clamped to `[MIN_TIMEOUT_MS, MAX_TIMEOUT_MS]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HindsightTimeouts {
    /// Default timeout for metadata/document/mental-model operations.
    pub request_ms: u64,
    /// Timeout for recall operations.
    pub recall_ms: u64,
    /// Timeout for retain / retain-batch operations.
    pub retain_ms: u64,
    /// Timeout for reflect synthesis operations.
    pub reflect_ms: u64,
}

impl Default for HindsightTimeouts {
    fn default() -> Self {
        Self {
            request_ms: DEFAULT_REQUEST_TIMEOUT_MS,
            recall_ms: DEFAULT_RECALL_TIMEOUT_MS,
            retain_ms: DEFAULT_RETAIN_TIMEOUT_MS,
            reflect_ms: DEFAULT_REFLECT_TIMEOUT_MS,
        }
    }
}

impl HindsightTimeouts {
    pub(super) const fn clamped(self) -> Self {
        Self {
            request_ms: clamp_timeout(self.request_ms),
            recall_ms: clamp_timeout(self.recall_ms),
            retain_ms: clamp_timeout(self.retain_ms),
            reflect_ms: clamp_timeout(self.reflect_ms),
        }
    }
}

const fn clamp_timeout(ms: u64) -> u64 {
    if ms < MIN_TIMEOUT_MS {
        MIN_TIMEOUT_MS
    } else if ms > MAX_TIMEOUT_MS {
        MAX_TIMEOUT_MS
    } else {
        ms
    }
}

/// Configuration for [`super::HindsightClient`].
///
/// Never carries raw credentials: authentication uses an opaque [`SecretHandleId`] injected
/// strictly by the host [`oms_sdk::HttpCredentialBroker`].
#[derive(Clone)]
pub struct HindsightClientConfig {
    /// Base URL of the Hindsight server (e.g. `https://hindsight.example.com`).
    pub base_url: String,
    /// Optional opaque secret handle injected at the HTTP broker boundary.
    pub secret_handle: Option<SecretHandleId>,
    /// Credential header name injected by the broker (defaults to `"authorization"`).
    pub credential_header: Option<String>,
    /// Optional prefix prepended to the injected secret (defaults to `"Bearer "`).
    pub credential_prefix: Option<String>,
    /// Optional provider/account scope binding the credential.
    pub credential_scope: Option<CredentialScope>,
    /// Per-operation request timeouts.
    pub timeouts: HindsightTimeouts,
    /// Fail-closed SSRF validation policy (defaults to [`SsrfPolicy::strict`]).
    pub ssrf_policy: SsrfPolicy,
    /// Maximum outbound request body size in bytes.
    pub max_request_bytes: usize,
    /// Maximum accepted response body size in bytes.
    pub max_response_bytes: usize,
    /// HTTP `User-Agent` header value.
    pub user_agent: String,
}

impl fmt::Debug for HindsightClientConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HindsightClientConfig")
            .field("base_url", &self.base_url)
            .field("has_secret_handle", &self.secret_handle.is_some())
            .field("credential_header", &self.credential_header)
            .field("credential_scope", &self.credential_scope)
            .field("timeouts", &self.timeouts)
            .field("ssrf_policy", &self.ssrf_policy)
            .field("max_request_bytes", &self.max_request_bytes)
            .field("max_response_bytes", &self.max_response_bytes)
            .finish_non_exhaustive()
    }
}

impl HindsightClientConfig {
    /// Create a strict default configuration targeting `base_url`.
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            timeouts: HindsightTimeouts::default(),
            ssrf_policy: SsrfPolicy::strict(),
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            user_agent: DEFAULT_USER_AGENT.to_owned(),
        }
    }

    /// Attach an opaque [`SecretHandleId`] injected as `Authorization: Bearer <secret>` by default.
    pub fn with_secret_handle(mut self, handle: SecretHandleId) -> Self {
        self.secret_handle = Some(handle);
        if self.credential_header.is_none() {
            self.credential_header = Some("authorization".to_owned());
        }
        if self.credential_prefix.is_none() {
            self.credential_prefix = Some("Bearer ".to_owned());
        }
        self
    }

    /// Override the SSRF validation policy.
    pub const fn with_ssrf_policy(mut self, policy: SsrfPolicy) -> Self {
        self.ssrf_policy = policy;
        self
    }

    /// Override per-operation timeouts.
    pub const fn with_timeouts(mut self, timeouts: HindsightTimeouts) -> Self {
        self.timeouts = timeouts;
        self
    }
}

/// Recall/reflect server compute budget.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallBudget {
    /// Low compute budget.
    Low,
    /// Balanced compute budget.
    #[default]
    Mid,
    /// Deep compute budget.
    High,
}

/// Document update mode for Hindsight retain calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateMode {
    /// Replace any existing document with the same `document_id`.
    #[default]
    Replace,
    /// Append to an existing document.
    Append,
}

/// Single memory item submitted to `POST /v1/default/banks/{bank_id}/memories`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryItemInput {
    /// Redacted memory text to retain.
    pub content: String,
    /// Optional ISO-8601 timestamp for the memory item.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// Optional context summary label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    /// Optional key/value string metadata.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
    /// Optional server document identifier for idempotent replacement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_id: Option<String>,
    /// Optional item-level scoping tags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    /// Update mode (`replace` or `append`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update_mode: Option<UpdateMode>,
}

/// Options for [`super::HindsightClient::retain_batch`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetainBatchOptions {
    /// Fallback `document_id` applied to items without one.
    pub document_id: Option<String>,
    /// Optional document-level tags.
    pub document_tags: Option<Vec<String>>,
    /// Request asynchronous server-side ingestion.
    pub async_ingest: Option<bool>,
}

/// Options for [`super::HindsightClient::recall`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecallOptions {
    /// Optional Hindsight memory types filter.
    pub types: Option<Vec<String>>,
    /// Maximum recall token budget requested from the server.
    pub max_tokens: Option<u32>,
    /// Server compute budget.
    pub budget: RecallBudget,
    /// Optional tag filter.
    pub tags: Option<Vec<String>>,
    /// Tag matching mode when `tags` is non-empty.
    pub tags_match: Option<RecallTagsMatch>,
}

/// Options for [`super::HindsightClient::reflect`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReflectOptions {
    /// Optional surrounding context hint.
    pub context: Option<String>,
    /// Server compute budget.
    pub budget: RecallBudget,
    /// Optional tag filter.
    pub tags: Option<Vec<String>>,
    /// Tag matching mode.
    pub tags_match: Option<RecallTagsMatch>,
}

/// Options for [`super::HindsightClient::create_bank`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreateBankOptions {
    /// Optional reflect mission prompt.
    pub reflect_mission: Option<String>,
    /// Optional retain mission prompt.
    pub retain_mission: Option<String>,
}

/// Single recalled memory item returned by Hindsight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallResult {
    /// Optional server memory identifier.
    #[serde(default)]
    pub id: Option<String>,
    /// Recalled memory text.
    pub text: String,
    /// Optional memory type label.
    #[serde(default, rename = "type")]
    pub memory_type: Option<String>,
    /// Optional timestamp when this memory was mentioned.
    #[serde(default)]
    pub mentioned_at: Option<String>,
}

/// Response from `POST /v1/default/banks/{bank_id}/memories/recall`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallResponse {
    /// Ordered recalled memories.
    #[serde(default)]
    pub results: Vec<RecallResult>,
}

/// Response from `POST /v1/default/banks/{bank_id}/reflect`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflectResponse {
    /// Synthesized reflection text.
    #[serde(default)]
    pub text: Option<String>,
}

/// Response from `POST /v1/default/banks/{bank_id}/memories`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainResponse {
    /// Optional asynchronous server operation ID.
    #[serde(default)]
    pub operation_id: Option<String>,
    /// Optional accepted item count.
    #[serde(default)]
    pub accepted: Option<usize>,
}

/// Response from `PUT /v1/default/banks/{bank_id}`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankProfileResponse {
    /// Server bank identifier.
    #[serde(default)]
    pub bank_id: Option<String>,
}

/// Detail level requested from Hindsight mental-model endpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MentalModelDetail {
    /// Metadata only (inventory and seed checks).
    Metadata,
    /// Metadata plus rendered content without heavyweight provenance chains.
    #[default]
    Content,
    /// Full payload including server provenance.
    Full,
}

impl MentalModelDetail {
    /// Query parameter string sent to the Hindsight server.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Content => "content",
            Self::Full => "full",
        }
    }
}

/// Refresh mode for a Hindsight mental model trigger.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MentalModelMode {
    /// Rewrite model content from scratch on refresh.
    Full,
    /// Apply incremental delta edits on consolidation.
    #[default]
    Delta,
}

/// Server-side refresh trigger attached to a Hindsight mental model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MentalModelTrigger {
    /// Refresh edit mode (`delta` or `full`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<MentalModelMode>,
    /// Whether the server refreshes this model after consolidation runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_after_consolidation: Option<bool>,
    /// Optional UTC cron schedule forcing a full rewrite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_refresh_cron: Option<String>,
}

/// Mental-model summary returned by list and get endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MentalModelSummary {
    /// Stable mental model identifier within the bank.
    pub id: String,
    /// Owning bank identifier.
    #[serde(default)]
    pub bank_id: String,
    /// Display name rendered as a section header.
    pub name: String,
    /// Tags scoping this mental model's source memories.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional last refresh ISO-8601 timestamp.
    #[serde(default)]
    pub last_refreshed_at: Option<String>,
    /// Optional creation ISO-8601 timestamp.
    #[serde(default)]
    pub created_at: Option<String>,
    /// Source query guiding server-side reflect synthesis.
    #[serde(default)]
    pub source_query: Option<String>,
    /// Rendered markdown summary body.
    #[serde(default)]
    pub content: Option<String>,
    /// Server-side completion token budget.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Refresh trigger configuration.
    #[serde(default)]
    pub trigger: Option<MentalModelTrigger>,
}

/// Response from `GET /v1/default/banks/{bank_id}/mental-models`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MentalModelListResponse {
    /// Mental models returned across one or all pages.
    #[serde(default)]
    pub items: Vec<MentalModelSummary>,
    /// Optional server-reported total count.
    #[serde(default)]
    pub total: Option<usize>,
}

/// Historical content snapshot returned by `GET .../mental-models/{id}/history`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MentalModelHistoryEntry {
    /// Snapshot content prior to the recorded change.
    #[serde(default)]
    pub previous_content: Option<String>,
    /// Timestamp of the recorded change.
    pub changed_at: String,
}

/// Options for [`super::HindsightClient::create_mental_model`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreateMentalModelOptions {
    /// Explicit identifier for idempotent seed creation.
    pub id: Option<String>,
    /// Tags attached to this mental model.
    pub tags: Option<Vec<String>>,
    /// Server completion token limit.
    pub max_tokens: Option<u32>,
    /// Refresh trigger schedule.
    pub trigger: Option<MentalModelTrigger>,
}

/// Response from create or refresh mental-model endpoints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationResponse {
    /// Optional asynchronous server operation ID.
    #[serde(default)]
    pub operation_id: Option<String>,
}
