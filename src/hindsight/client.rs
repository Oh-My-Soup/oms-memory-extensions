//! Strictly DNS-pinned HTTP client for the Hindsight remote memory API.
//!
//! Security invariants:
//! - Every outbound HTTP request resolves and validates DNS via [`SsrfGuard`] and dispatches
//!   exclusively through [`HttpCredentialBroker::execute_http_pinned`] with
//!   [`RedirectPolicy::DenyAll`].
//! - Never falls back to unpinned [`HttpCredentialBroker::execute_http`]; fails closed with
//!   [`MemoryExtError::PinningDenied`] if the attached broker does not support socket-address
//!   pinning.
//! - Credentials are referenced strictly by opaque [`oms_contracts::SecretHandleId`] (never raw
//!   API tokens).
//! - Outbound text fields and diagnostic error excerpts are redacted via [`MemoryRedactor`]
//!   (`oms-redaction-kernel`) prior to egress or error surfacing.

mod transport;
mod types;

use std::{collections::BTreeMap, fmt, sync::Arc};

use oms_contracts::{HttpBrokerRequest, RedirectPolicy};
use oms_sdk::{EpochProvider, HttpCredentialBroker, StaticEpochProvider};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use url::Url;

use self::transport::PinnedTransport;
pub use self::{
    transport::PinnedHttpStreamBroker,
    types::{
        BankProfileResponse, CreateBankOptions, CreateMentalModelOptions,
        DEFAULT_MAX_REQUEST_BYTES, DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_RECALL_TIMEOUT_MS,
        DEFAULT_REFLECT_TIMEOUT_MS, DEFAULT_REQUEST_TIMEOUT_MS, DEFAULT_RETAIN_TIMEOUT_MS,
        HindsightClientConfig, HindsightTimeouts, MAX_MENTAL_MODEL_PAGES, MAX_TIMEOUT_MS,
        MIN_TIMEOUT_MS, MemoryItemInput, MentalModelDetail, MentalModelHistoryEntry,
        MentalModelListResponse, MentalModelMode, MentalModelSummary, MentalModelTrigger,
        OperationResponse, RecallBudget, RecallOptions, RecallResponse, RecallResult,
        ReflectOptions, ReflectResponse, RetainBatchOptions, RetainResponse, UpdateMode,
    },
};
use crate::{
    error::MemoryExtError,
    hindsight::{
        bank::RecallTagsMatch,
        ssrf::{DnsResolver, SsrfGuard},
    },
    placement::truncate_utf8_bytes,
    redaction::MemoryRedactor,
};

/// Maximum bytes copied from an upstream error body into [`MemoryExtError::HttpStatus`].
const MAX_ERROR_DETAIL_BYTES: usize = 1_024;

/// Server page size used when listing mental models.
const MENTAL_MODEL_PAGE_SIZE: usize = 1_000;

struct PinnedRequestSpec<'req> {
    method: &'req str,
    api_path: &'req str,
    query: &'req [(&'req str, &'req str)],
    operation: &'req str,
    timeout_ms: u64,
    allow_404: bool,
}

/// Strictly DNS-pinned HTTP client for the Hindsight remote memory API.
#[derive(Clone)]
pub struct HindsightClient {
    config: HindsightClientConfig,
    base_url: Url,
    transport: PinnedTransport,
    ssrf_guard: SsrfGuard,
    epochs: Arc<dyn EpochProvider>,
    redactor: MemoryRedactor,
}

impl fmt::Debug for HindsightClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HindsightClient")
            .field("config", &self.config)
            .field("base_url", &self.base_url.as_str())
            .finish_non_exhaustive()
    }
}

impl HindsightClient {
    /// Construct a validated [`HindsightClient`] backed by `broker` and the production DNS resolver.
    pub fn new(
        config: HindsightClientConfig,
        broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, MemoryExtError> {
        let guard = SsrfGuard::new(config.ssrf_policy);
        Self::with_guard(
            config,
            broker,
            guard,
            Arc::new(StaticEpochProvider::default()),
            MemoryRedactor::default(),
        )
    }

    /// Construct a validated [`HindsightClient`] with an explicit [`DnsResolver`].
    pub fn with_dns_resolver(
        config: HindsightClientConfig,
        broker: Arc<dyn HttpCredentialBroker>,
        resolver: Arc<dyn DnsResolver>,
    ) -> Result<Self, MemoryExtError> {
        let guard = SsrfGuard::with_resolver(config.ssrf_policy, resolver);
        Self::with_guard(
            config,
            broker,
            guard,
            Arc::new(StaticEpochProvider::default()),
            MemoryRedactor::default(),
        )
    }

    /// Construct a validated [`HindsightClient`] with explicit SSRF guard, epoch provider, and
    /// pre-egress [`MemoryRedactor`].
    pub fn with_guard(
        config: HindsightClientConfig,
        broker: Arc<dyn HttpCredentialBroker>,
        ssrf_guard: SsrfGuard,
        epochs: Arc<dyn EpochProvider>,
        redactor: MemoryRedactor,
    ) -> Result<Self, MemoryExtError> {
        Self::build_with_transport(
            config,
            PinnedTransport::Buffered(broker),
            ssrf_guard,
            epochs,
            redactor,
        )
    }

    /// Construct a validated [`HindsightClient`] backed by a streaming DNS-pinned broker that
    /// enforces `max_response_bytes` while reading chunks BEFORE buffering upstream bodies.
    pub fn new_streaming(
        config: HindsightClientConfig,
        broker: Arc<dyn PinnedHttpStreamBroker>,
    ) -> Result<Self, MemoryExtError> {
        let guard = SsrfGuard::new(config.ssrf_policy);
        Self::with_streaming_guard(
            config,
            broker,
            guard,
            Arc::new(StaticEpochProvider::default()),
            MemoryRedactor::default(),
        )
    }

    /// Construct a validated streaming [`HindsightClient`] with an explicit [`DnsResolver`].
    pub fn with_streaming_dns_resolver(
        config: HindsightClientConfig,
        broker: Arc<dyn PinnedHttpStreamBroker>,
        resolver: Arc<dyn DnsResolver>,
    ) -> Result<Self, MemoryExtError> {
        let guard = SsrfGuard::with_resolver(config.ssrf_policy, resolver);
        Self::with_streaming_guard(
            config,
            broker,
            guard,
            Arc::new(StaticEpochProvider::default()),
            MemoryRedactor::default(),
        )
    }

    /// Construct a validated streaming [`HindsightClient`] with explicit SSRF guard, epoch
    /// provider, and pre-egress [`MemoryRedactor`].
    pub fn with_streaming_guard(
        config: HindsightClientConfig,
        broker: Arc<dyn PinnedHttpStreamBroker>,
        ssrf_guard: SsrfGuard,
        epochs: Arc<dyn EpochProvider>,
        redactor: MemoryRedactor,
    ) -> Result<Self, MemoryExtError> {
        Self::build_with_transport(
            config,
            PinnedTransport::Streaming(broker),
            ssrf_guard,
            epochs,
            redactor,
        )
    }

    fn build_with_transport(
        mut config: HindsightClientConfig,
        transport: PinnedTransport,
        ssrf_guard: SsrfGuard,
        epochs: Arc<dyn EpochProvider>,
        redactor: MemoryRedactor,
    ) -> Result<Self, MemoryExtError> {
        if config.max_request_bytes == 0 || config.max_response_bytes == 0 {
            return Err(MemoryExtError::InvalidArgument(
                "Hindsight max_request_bytes and max_response_bytes must be non-zero".to_owned(),
            ));
        }
        let mut parsed = ssrf_guard.validate_url_syntax(&config.base_url)?;
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return Err(MemoryExtError::InvalidArgument(
                "Hindsight base_url must not contain query parameters or fragments".to_owned(),
            ));
        }
        let trimmed_path = parsed.path().trim_end_matches('/').to_owned();
        parsed.set_path(&trimmed_path);

        config.timeouts = config.timeouts.clamped();
        if config.secret_handle.is_some()
            && config.credential_header.is_none()
            && config.credential_prefix.is_none()
        {
            config.credential_header = Some("authorization".to_owned());
            config.credential_prefix = Some("Bearer ".to_owned());
        }

        Ok(Self {
            config,
            base_url: parsed,
            transport,
            ssrf_guard,
            epochs,
            redactor,
        })
    }

    /// Attach a custom [`EpochProvider`] supplying live fencing epochs to brokered HTTP calls.
    pub fn with_epochs(mut self, epochs: Arc<dyn EpochProvider>) -> Self {
        self.epochs = epochs;
        self
    }

    /// Attach a custom [`MemoryRedactor`] applied prior to egress and diagnostic error surfacing.
    pub fn with_redactor(mut self, redactor: MemoryRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Normalized Hindsight base URL.
    pub fn base_url(&self) -> &str {
        self.base_url.as_str()
    }

    /// Immutable reference to the client configuration.
    pub const fn config(&self) -> &HindsightClientConfig {
        &self.config
    }

    /// Borrow the pre-egress [`MemoryRedactor`].
    pub const fn redactor(&self) -> &MemoryRedactor {
        &self.redactor
    }

    /// Idempotently ensure a bank exists and configure its reflect/retain missions.
    pub async fn create_bank(
        &self,
        bank_id: &str,
        options: &CreateBankOptions,
    ) -> Result<BankProfileResponse, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let payload = CreateBankBody {
            reflect_mission: options
                .reflect_mission
                .as_deref()
                .map(|text| self.redactor.redact_text(text)),
            retain_mission: options
                .retain_mission
                .as_deref()
                .map(|text| self.redactor.redact_text(text)),
        };
        let path = format!("/v1/default/banks/{encoded_bank}");
        self.request_json(
            "PUT",
            &path,
            &[],
            Some(&payload),
            "create_bank",
            self.config.timeouts.request_ms,
        )
        .await
    }

    /// Retain a single memory item into `bank_id`.
    pub async fn retain(
        &self,
        bank_id: &str,
        item: MemoryItemInput,
        async_ingest: Option<bool>,
    ) -> Result<RetainResponse, MemoryExtError> {
        self.retain_batch(
            bank_id,
            &[item],
            &RetainBatchOptions {
                document_id: None,
                document_tags: None,
                async_ingest,
            },
        )
        .await
    }

    /// Retain a batch of memory items into `bank_id`, scrubbing all outbound text through
    /// `oms-redaction-kernel` before JSON serialization.
    pub async fn retain_batch(
        &self,
        bank_id: &str,
        items: &[MemoryItemInput],
        options: &RetainBatchOptions,
    ) -> Result<RetainResponse, MemoryExtError> {
        if items.is_empty() {
            return Err(MemoryExtError::InvalidArgument(
                "retain_batch requires at least one memory item".to_owned(),
            ));
        }
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let mut scrubbed_items = Vec::with_capacity(items.len());
        for item in items {
            let mut metadata = BTreeMap::new();
            for (meta_key, meta_val) in &item.metadata {
                metadata.insert(
                    self.redactor.redact_text(meta_key),
                    self.redactor.redact_text(meta_val),
                );
            }
            let tags = item.tags.as_ref().map(|tag_list| {
                tag_list
                    .iter()
                    .map(|tag| self.redactor.redact_text(tag))
                    .collect()
            });
            scrubbed_items.push(MemoryItemInput {
                content: self.redactor.redact_text(&item.content),
                timestamp: item.timestamp.clone(),
                context: item
                    .context
                    .as_deref()
                    .map(|ctx| self.redactor.redact_text(ctx)),
                metadata,
                document_id: item
                    .document_id
                    .clone()
                    .or_else(|| options.document_id.clone()),
                tags,
                update_mode: item.update_mode,
            });
        }

        let document_tags = options.document_tags.as_ref().map(|tag_list| {
            tag_list
                .iter()
                .map(|tag| self.redactor.redact_text(tag))
                .collect()
        });
        let payload = RetainBatchBody {
            items: scrubbed_items,
            document_tags,
            async_ingest: options.async_ingest,
        };
        let path = format!("/v1/default/banks/{encoded_bank}/memories");
        self.request_json(
            "POST",
            &path,
            &[],
            Some(&payload),
            "retain_batch",
            self.config.timeouts.retain_ms,
        )
        .await
    }

    /// Recall relevant memories for `query` from `bank_id` (redacting `query` prior to egress).
    pub async fn recall(
        &self,
        bank_id: &str,
        query: &str,
        options: &RecallOptions,
    ) -> Result<RecallResponse, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let clean_query = self.redactor.redact_text(query);
        let payload = RecallBody {
            query: clean_query,
            types: options.types.clone(),
            max_tokens: options.max_tokens,
            budget: options.budget,
            tags: options.tags.clone(),
            tags_match: options.tags_match.map(RecallTagsMatch::as_str),
        };
        let path = format!("/v1/default/banks/{encoded_bank}/memories/recall");
        self.request_json(
            "POST",
            &path,
            &[],
            Some(&payload),
            "recall",
            self.config.timeouts.recall_ms,
        )
        .await
    }

    /// Run agentic synthesis (`reflect`) over memories in `bank_id`.
    pub async fn reflect(
        &self,
        bank_id: &str,
        query: &str,
        options: &ReflectOptions,
    ) -> Result<ReflectResponse, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let payload = ReflectBody {
            query: self.redactor.redact_text(query),
            context: options
                .context
                .as_deref()
                .map(|ctx| self.redactor.redact_text(ctx)),
            budget: options.budget,
            tags: options.tags.clone(),
            tags_match: options.tags_match.map(RecallTagsMatch::as_str),
        };
        let path = format!("/v1/default/banks/{encoded_bank}/reflect");
        self.request_json(
            "POST",
            &path,
            &[],
            Some(&payload),
            "reflect",
            self.config.timeouts.reflect_ms,
        )
        .await
    }

    /// Delete a document and all memories derived from it. Returns `Ok(false)` on HTTP 404.
    pub async fn delete_document(
        &self,
        bank_id: &str,
        document_id: &str,
    ) -> Result<bool, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let encoded_doc = encode_path_segment(document_id, "document_id")?;
        let path = format!("/v1/default/banks/{encoded_bank}/documents/{encoded_doc}");
        let result: Option<serde_json::Value> = self
            .request_json_allow_404(
                "DELETE",
                &path,
                &[],
                None::<&()>,
                "delete_document",
                self.config.timeouts.request_ms,
            )
            .await?;
        Ok(result.is_some())
    }

    /// Delete a bank (used for hard erasure of dedicated per-project banks). Returns `Ok(false)` on 404.
    pub async fn delete_bank(&self, bank_id: &str) -> Result<bool, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let path = format!("/v1/default/banks/{encoded_bank}");
        let result: Option<serde_json::Value> = self
            .request_json_allow_404(
                "DELETE",
                &path,
                &[],
                None::<&()>,
                "delete_bank",
                self.config.timeouts.request_ms,
            )
            .await?;
        Ok(result.is_some())
    }

    /// List every mental model in `bank_id` across paginated responses (bounded to
    /// [`MAX_MENTAL_MODEL_PAGES`] pages).
    pub async fn list_mental_models(
        &self,
        bank_id: &str,
        detail: MentalModelDetail,
    ) -> Result<MentalModelListResponse, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let path = format!("/v1/default/banks/{encoded_bank}/mental-models");
        let mut items = Vec::new();
        for _page in 0..MAX_MENTAL_MODEL_PAGES {
            let limit_str = MENTAL_MODEL_PAGE_SIZE.to_string();
            let offset_str = items.len().to_string();
            let query = [
                ("detail", detail.as_str()),
                ("limit", limit_str.as_str()),
                ("offset", offset_str.as_str()),
            ];
            let page: MentalModelListResponse = self
                .request_json(
                    "GET",
                    &path,
                    &query,
                    None::<&()>,
                    "list_mental_models",
                    self.config.timeouts.request_ms,
                )
                .await?;
            let page_count = page.items.len();
            items.extend(page.items);
            if page_count < MENTAL_MODEL_PAGE_SIZE {
                break;
            }
            if page.total.is_some_and(|total| items.len() >= total) {
                break;
            }
        }
        let total = Some(items.len());
        Ok(MentalModelListResponse { items, total })
    }

    /// Fetch a single mental model by ID. Returns `Ok(None)` on HTTP 404.
    pub async fn get_mental_model(
        &self,
        bank_id: &str,
        mental_model_id: &str,
        detail: MentalModelDetail,
    ) -> Result<Option<MentalModelSummary>, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let encoded_id = encode_path_segment(mental_model_id, "mental_model_id")?;
        let path = format!("/v1/default/banks/{encoded_bank}/mental-models/{encoded_id}");
        self.request_json_allow_404(
            "GET",
            &path,
            &[("detail", detail.as_str())],
            None::<&()>,
            "get_mental_model",
            self.config.timeouts.request_ms,
        )
        .await
    }

    /// Create a mental model on `bank_id`.
    pub async fn create_mental_model(
        &self,
        bank_id: &str,
        name: &str,
        source_query: &str,
        options: &CreateMentalModelOptions,
    ) -> Result<OperationResponse, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let payload = CreateMentalModelBody {
            id: options.id.clone(),
            name: self.redactor.redact_text(name),
            source_query: self.redactor.redact_text(source_query),
            tags: options.tags.clone(),
            max_tokens: options.max_tokens,
            trigger: options.trigger.clone(),
        };
        let path = format!("/v1/default/banks/{encoded_bank}/mental-models");
        self.request_json(
            "POST",
            &path,
            &[],
            Some(&payload),
            "create_mental_model",
            self.config.timeouts.request_ms,
        )
        .await
    }

    /// Trigger an out-of-band refresh for `mental_model_id`.
    pub async fn refresh_mental_model(
        &self,
        bank_id: &str,
        mental_model_id: &str,
    ) -> Result<OperationResponse, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let encoded_id = encode_path_segment(mental_model_id, "mental_model_id")?;
        let path = format!("/v1/default/banks/{encoded_bank}/mental-models/{encoded_id}/refresh");
        self.request_json(
            "POST",
            &path,
            &[],
            None::<&()>,
            "refresh_mental_model",
            self.config.timeouts.request_ms,
        )
        .await
    }

    /// Delete a mental model. Returns `Ok(false)` on HTTP 404.
    pub async fn delete_mental_model(
        &self,
        bank_id: &str,
        mental_model_id: &str,
    ) -> Result<bool, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let encoded_id = encode_path_segment(mental_model_id, "mental_model_id")?;
        let path = format!("/v1/default/banks/{encoded_bank}/mental-models/{encoded_id}");
        let result: Option<serde_json::Value> = self
            .request_json_allow_404(
                "DELETE",
                &path,
                &[],
                None::<&()>,
                "delete_mental_model",
                self.config.timeouts.request_ms,
            )
            .await?;
        Ok(result.is_some())
    }

    /// Fetch change history snapshots for `mental_model_id`.
    pub async fn get_mental_model_history(
        &self,
        bank_id: &str,
        mental_model_id: &str,
    ) -> Result<Vec<MentalModelHistoryEntry>, MemoryExtError> {
        let encoded_bank = encode_path_segment(bank_id, "bank_id")?;
        let encoded_id = encode_path_segment(mental_model_id, "mental_model_id")?;
        let path = format!("/v1/default/banks/{encoded_bank}/mental-models/{encoded_id}/history");
        let parsed: MentalModelHistoryWire = self
            .request_json(
                "GET",
                &path,
                &[],
                None::<&()>,
                "get_mental_model_history",
                self.config.timeouts.request_ms,
            )
            .await?;
        Ok(match parsed {
            MentalModelHistoryWire::List(entries) => entries,
            MentalModelHistoryWire::Wrapped { items } => items,
        })
    }

    async fn request_json<B, T>(
        &self,
        method: &str,
        api_path: &str,
        query: &[(&str, &str)],
        body: Option<&B>,
        operation: &str,
        timeout_ms: u64,
    ) -> Result<T, MemoryExtError>
    where
        B: Serialize + Sync,
        T: DeserializeOwned,
    {
        let spec = PinnedRequestSpec {
            method,
            api_path,
            query,
            operation,
            timeout_ms,
            allow_404: false,
        };
        let raw = self.send_pinned(&spec, body).await?;
        let bytes = raw.ok_or_else(|| {
            MemoryExtError::Internal(format!("unexpected empty response for `{operation}`"))
        })?;
        parse_json_or_empty(&bytes, operation, &self.redactor)
    }

    async fn request_json_allow_404<B, T>(
        &self,
        method: &str,
        api_path: &str,
        query: &[(&str, &str)],
        body: Option<&B>,
        operation: &str,
        timeout_ms: u64,
    ) -> Result<Option<T>, MemoryExtError>
    where
        B: Serialize + Sync,
        T: DeserializeOwned,
    {
        let spec = PinnedRequestSpec {
            method,
            api_path,
            query,
            operation,
            timeout_ms,
            allow_404: true,
        };
        let Some(bytes) = self.send_pinned(&spec, body).await? else {
            return Ok(None);
        };
        parse_json_or_empty(&bytes, operation, &self.redactor).map(Some)
    }

    /// Core DNS-pinned HTTP dispatch.
    ///
    /// Strictly invokes [`HttpCredentialBroker::execute_http_pinned`] with
    /// [`RedirectPolicy::DenyAll`] and NEVER falls back to [`HttpCredentialBroker::execute_http`].
    async fn send_pinned<B: Serialize + Sync>(
        &self,
        spec: &PinnedRequestSpec<'_>,
        body: Option<&B>,
    ) -> Result<Option<Vec<u8>>, MemoryExtError> {
        let mut target_url = self.base_url.clone();
        let base_path = target_url.path().trim_end_matches('/').to_owned();
        target_url.set_path(&format!("{base_path}{}", spec.api_path));
        if !spec.query.is_empty() {
            let mut pairs = target_url.query_pairs_mut();
            for &(qkey, qval) in spec.query {
                pairs.append_pair(qkey, qval);
            }
        }

        // Re-validate URL + resolve DNS fresh for every request and verify EVERY returned IP
        // fail-closed before invoking the broker (defends against DNS rebinding and dual-record
        // smuggling).
        let validated = self.ssrf_guard.validate_and_resolve(&target_url).await?;
        if validated.pinned_addrs.is_empty() {
            return Err(MemoryExtError::PinningDenied(format!(
                "refusing unpinned HTTP request for `{}`: zero pinned addresses",
                spec.operation
            )));
        }

        let body_bytes = match body {
            Some(payload) => serde_json::to_vec(payload)
                .map_err(|err| MemoryExtError::Serialization(err.to_string()))?,
            None => Vec::new(),
        };
        if body_bytes.len() > self.config.max_request_bytes {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "Hindsight request body for `{}` ({} bytes) exceeds max {} bytes",
                spec.operation,
                body_bytes.len(),
                self.config.max_request_bytes
            )));
        }

        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        headers.insert("user-agent".to_owned(), self.config.user_agent.clone());
        if body.is_some() {
            headers.insert("content-type".to_owned(), "application/json".to_owned());
        }

        let epochs = self.epochs.current_epochs();
        let broker_request = HttpBrokerRequest {
            method: spec.method.to_owned(),
            url: validated.url.to_string(),
            headers,
            body: body_bytes,
            secret_handle: self.config.secret_handle.clone(),
            credential_header: self.config.credential_header.clone(),
            credential_prefix: self.config.credential_prefix.clone(),
            credential_scope: self.config.credential_scope.clone(),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: spec.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        };

        let response = self
            .transport
            .execute_pinned(
                broker_request,
                &validated.pinned_addrs,
                self.config.max_response_bytes,
                spec.timeout_ms,
                spec.operation,
                &self.redactor,
            )
            .await?;

        // Retain post-hoc byte-ceiling check as defense in depth after transport execution.
        if response.body.len() > self.config.max_response_bytes {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "Hindsight response for `{}` ({} bytes) exceeds max {} bytes",
                spec.operation,
                response.body.len(),
                self.config.max_response_bytes
            )));
        }

        if spec.allow_404 && response.status == 404 {
            return Ok(None);
        }

        if !(200..=299).contains(&response.status) {
            let detail = extract_redacted_error_detail(&response.body, &self.redactor);
            return Err(MemoryExtError::HttpStatus {
                operation: spec.operation.to_owned(),
                status: response.status,
                detail,
            });
        }

        Ok(Some(response.body))
    }
}

fn parse_json_or_empty<T: DeserializeOwned>(
    bytes: &[u8],
    operation: &str,
    redactor: &MemoryRedactor,
) -> Result<T, MemoryExtError> {
    let payload = if bytes.iter().all(u8::is_ascii_whitespace) {
        b"{}".as_slice()
    } else {
        bytes
    };
    serde_json::from_slice(payload).map_err(|err| {
        let (scrubbed, _) = redactor.redact_and_sanitize(&err.to_string());
        MemoryExtError::Serialization(format!("failed parsing `{operation}` JSON: {scrubbed}"))
    })
}

fn extract_redacted_error_detail(body: &[u8], redactor: &MemoryRedactor) -> String {
    if body.is_empty() {
        return "empty response body".to_owned();
    }
    let raw_text = String::from_utf8_lossy(body);
    let extracted = serde_json::from_str::<serde_json::Value>(&raw_text)
        .ok()
        .and_then(|val| {
            val.get("detail")
                .or_else(|| val.get("message"))
                .map(|field| match field {
                    serde_json::Value::String(text) => text.clone(),
                    other => other.to_string(),
                })
        })
        .unwrap_or_else(|| raw_text.into_owned());
    let (scrubbed, _) = redactor.redact_and_sanitize(&extracted);
    truncate_utf8_bytes(&scrubbed, MAX_ERROR_DETAIL_BYTES).to_owned()
}

/// Strictly percent-encode a single URL path segment so arbitrary IDs cannot inject `/`, `..`,
/// `?`, or `#` into request paths.
fn encode_path_segment(value: &str, field: &str) -> Result<String, MemoryExtError> {
    if value.is_empty() || value == "." || value == ".." {
        return Err(MemoryExtError::InvalidArgument(format!(
            "`{field}` must be a non-empty non-dot path segment"
        )));
    }
    if value.bytes().any(|byte| byte == 0) {
        return Err(MemoryExtError::InvalidArgument(format!(
            "`{field}` must not contain NUL bytes"
        )));
    }
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(upper_hex_nibble(byte >> 4));
            encoded.push(upper_hex_nibble(byte & 0x0f));
        }
    }
    Ok(encoded)
}

const fn upper_hex_nibble(nibble: u8) -> char {
    match nibble {
        0 => '0',
        1 => '1',
        2 => '2',
        3 => '3',
        4 => '4',
        5 => '5',
        6 => '6',
        7 => '7',
        8 => '8',
        9 => '9',
        10 => 'A',
        11 => 'B',
        12 => 'C',
        13 => 'D',
        14 => 'E',
        _ => 'F',
    }
}

#[derive(Serialize)]
struct CreateBankBody {
    #[serde(skip_serializing_if = "Option::is_none")]
    reflect_mission: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    retain_mission: Option<String>,
}

#[derive(Serialize)]
struct RetainBatchBody {
    items: Vec<MemoryItemInput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    document_tags: Option<Vec<String>>,
    #[serde(rename = "async", skip_serializing_if = "Option::is_none")]
    async_ingest: Option<bool>,
}

#[derive(Serialize)]
struct RecallBody {
    query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    types: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    budget: RecallBudget,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags_match: Option<&'static str>,
}

#[derive(Serialize)]
struct ReflectBody {
    query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<String>,
    budget: RecallBudget,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags_match: Option<&'static str>,
}

#[derive(Serialize)]
struct CreateMentalModelBody {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    name: String,
    source_query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    trigger: Option<MentalModelTrigger>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MentalModelHistoryWire {
    List(Vec<MentalModelHistoryEntry>),
    Wrapped { items: Vec<MentalModelHistoryEntry> },
}
