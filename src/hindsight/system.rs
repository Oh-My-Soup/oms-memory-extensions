//! [`HindsightMemorySystem`] implementing [`oms_sdk::MemorySystem`] and
//! [`oms_sdk::ContributionResolver`].
//!
//! Enforces strict retrieval-memory invariants:
//! - Emits typed [`PromptContribution`]s exclusively in [`PromptRegion::SessionStartMemory`]
//!   (curated mental models) and [`PromptRegion::TurnLocalRecall`] (per-turn recall), NEVER
//!   targeting [`PromptRegion::SystemInstructions`] or [`PromptRegion::ToolDefs`].
//! - Redacts secrets via `oms-redaction-kernel` before outbox persistence and HTTP egress.
//! - Uses strictly DNS-pinned [`HindsightClient`] (`execute_http_pinned` + `RedirectPolicy::DenyAll`).
//! - Enforces idempotent outbox retention and hard `delete_scope` erasure (local + remote).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::Path,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ExecutionContextScope, InjectionReceipt, ModuleIdentity, PromptContribution,
    PromptRegion, RetentionRecord, SessionId, TrustClass,
};
use oms_sdk::{Clock, ContributionResolver, MemorySystem, SdkError, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    error::MemoryExtError,
    hindsight::{
        bank::{BankScope, RecallTagsMatch, ResolvedBankTarget},
        client::{CreateBankOptions, HindsightClient, RecallBudget, RecallOptions, RecallResult},
        content::{
            DEFAULT_RECALL_MAX_QUERY_CHARS, DEFAULT_RECALL_PREAMBLE, MAX_RETAINED_EXCHANGE_BYTES,
            extract_exchange_payload, has_substantive_content, neutralize_memory_tag_delimiters,
            render_memories_block, sanitize_inline_metadata, strip_memory_tags,
        },
        mental_models::{MENTAL_MODEL_RENDER_BUDGET_CHARS_DEFAULT, MentalModelManager, SeedReport},
        outbox::{
            DrainReport, EnqueueOutcome, HindsightOutbox, OutboxConfig, OutboxEnqueueInput,
            TrackedRemoteDocument,
        },
    },
    placement::{
        build_static_module_identity, sanitize_memory_placement, scope_dir_key, scope_key,
        truncate_chars, truncate_utf8_bytes,
    },
    redaction::MemoryRedactor,
    storage::ConfinedMemoryStore,
};

/// Default module identifier for [`HindsightMemorySystem`].
pub const HINDSIGHT_MODULE_ID: &str = "oms/memory-hindsight";

/// Hard upper bound on ensured bank IDs cached in memory per instance.
const MAX_ENSURED_BANKS_CACHE: usize = 512;

/// Hard upper bound on cached mental-model blocks held in memory per instance.
const MAX_MENTAL_MODEL_CACHE_SCOPES: usize = 128;

/// Maximum serialized size of a durable pending-remote-erasure journal (1 MiB).
const MAX_PENDING_REMOTE_ERASURE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct PendingMentalModelDeletion {
    bank_id: String,
    mental_model_id: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PendingRemoteErasure {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    delete_bank: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    documents: Vec<TrackedRemoteDocument>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mental_models: Vec<PendingMentalModelDeletion>,
}

impl PendingRemoteErasure {
    fn is_empty(&self) -> bool {
        self.delete_bank.is_none() && self.documents.is_empty() && self.mental_models.is_empty()
    }
}

/// Delivery mode for [`MemorySystem::retain_exchange`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RetainDeliveryMode {
    /// Persist into the durable idempotent outbox and return; caller drains via
    /// [`HindsightMemorySystem::flush_outbox`].
    EnqueueOnly,
    /// Persist into the durable idempotent outbox and immediately attempt a DNS-pinned drain.
    #[default]
    EnqueueAndDrain,
}

/// Per-turn recall mode for [`MemorySystem::retrieve_contributions`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RecallMode {
    /// Query Hindsight on every substantive turn and emit `TurnLocalRecall` contributions.
    #[default]
    Auto,
    /// Skip per-turn recall HTTP requests (mental models can still contribute if enabled).
    Disabled,
}

/// Curated mental-model lifecycle policy for [`HindsightMemorySystem`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MentalModelsPolicy {
    /// Do not seed or load mental models.
    Disabled,
    /// Load existing mental models from the server without creating new seeds.
    LoadOnly,
    /// Idempotently create built-in/configured seeds and load mental models into
    /// `SessionStartMemory`.
    #[default]
    SeedAndLoad,
}

/// Configuration for [`HindsightMemorySystem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HindsightMemoryConfig {
    /// Bank scoping mode (`Global`, `PerProject`, or `PerProjectTagged`).
    pub bank_scope: BankScope,
    /// Optional base bank ID (defaults to `"oms"`).
    pub base_bank_id: Option<String>,
    /// Optional bank ID prefix prepended with `-`.
    pub bank_id_prefix: Option<String>,
    /// Tag match strategy used in [`BankScope::PerProjectTagged`] mode.
    pub recall_tags_match: RecallTagsMatch,
    /// Optional reflect mission sent when creating banks.
    pub bank_mission: Option<String>,
    /// Optional retain mission sent when creating banks.
    pub retain_mission: Option<String>,
    /// Recall server compute budget.
    pub recall_budget: RecallBudget,
    /// Optional recall max tokens requested from Hindsight.
    pub recall_max_tokens: Option<u32>,
    /// Optional memory types passed to recall.
    pub recall_types: Vec<String>,
    /// Character ceiling on outbound recall queries.
    pub recall_max_query_chars: usize,
    /// Preamble included inside `<memories>` contributions.
    pub recall_preamble: String,
    /// Default retain context label attached to outbox events.
    pub retain_context: String,
    /// Whether `retain_exchange` drains immediately or queues durably only.
    pub delivery_mode: RetainDeliveryMode,
    /// Whether `retrieve_contributions` runs remote recall.
    pub recall_mode: RecallMode,
    /// Mental-model seeding/loading policy.
    pub mental_models_policy: MentalModelsPolicy,
    /// Character ceiling on rendered `<mental_models>` contributions.
    pub mental_model_render_budget_chars: usize,
    /// Optional completion token override for newly seeded mental models.
    pub mental_model_max_tokens: Option<u32>,
    /// Durable outbox bounds and TTL configuration.
    pub outbox: OutboxConfig,
    /// Whether [`MemorySystem::delete_scope`] also invokes `DELETE /banks/{bank_id}` when
    /// `bank_scope == BankScope::PerProject`.
    pub delete_per_project_bank_on_erase: bool,
}

impl Default for HindsightMemoryConfig {
    fn default() -> Self {
        Self {
            bank_scope: BankScope::PerProjectTagged,
            base_bank_id: None,
            bank_id_prefix: None,
            recall_tags_match: RecallTagsMatch::Any,
            bank_mission: None,
            retain_mission: None,
            recall_budget: RecallBudget::Mid,
            recall_max_tokens: Some(1_024),
            recall_types: Vec::new(),
            recall_max_query_chars: DEFAULT_RECALL_MAX_QUERY_CHARS,
            recall_preamble: DEFAULT_RECALL_PREAMBLE.to_owned(),
            retain_context: "coding-session".to_owned(),
            delivery_mode: RetainDeliveryMode::EnqueueAndDrain,
            recall_mode: RecallMode::Auto,
            mental_models_policy: MentalModelsPolicy::SeedAndLoad,
            mental_model_render_budget_chars: MENTAL_MODEL_RENDER_BUDGET_CHARS_DEFAULT,
            mental_model_max_tokens: None,
            outbox: OutboxConfig::default(),
            delete_per_project_bank_on_erase: true,
        }
    }
}

/// Remote Hindsight memory system implementing [`oms_sdk::MemorySystem`].
#[derive(Clone)]
pub struct HindsightMemorySystem {
    config: HindsightMemoryConfig,
    client: HindsightClient,
    mental_models: MentalModelManager,
    store: Arc<ConfinedMemoryStore>,
    redactor: MemoryRedactor,
    clock: Arc<dyn Clock>,
    identity: ModuleIdentity,
    trust_class: TrustClass,
    ensured_banks: Arc<Mutex<BTreeSet<String>>>,
    mental_model_cache: Arc<Mutex<BTreeMap<String, String>>>,
}

impl fmt::Debug for HindsightMemorySystem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HindsightMemorySystem")
            .field("module_id", &self.identity.module_id)
            .field("bank_scope", &self.config.bank_scope)
            .field("base_url", &self.client.base_url())
            .finish_non_exhaustive()
    }
}

impl HindsightMemorySystem {
    /// Construct the deterministic static [`ModuleIdentity`] for Hindsight memory.
    pub fn default_module_identity() -> Result<ModuleIdentity, MemoryExtError> {
        build_static_module_identity(HINDSIGHT_MODULE_ID, b"oms/memory-hindsight:0.1.0")
    }

    /// Open a [`HindsightMemorySystem`] backed by confined local storage at `state_dir` and a
    /// strictly DNS-pinned [`HindsightClient`].
    pub fn open(
        state_dir: impl AsRef<Path>,
        config: HindsightMemoryConfig,
        client: HindsightClient,
    ) -> Result<Self, MemoryExtError> {
        let identity = Self::default_module_identity()?;
        Self::open_with_identity(
            state_dir,
            config,
            client,
            identity,
            TrustClass::TrustedStatic,
        )
    }

    /// Open a [`HindsightMemorySystem`] with an explicit [`ModuleIdentity`] and [`TrustClass`].
    pub fn open_with_identity(
        state_dir: impl AsRef<Path>,
        config: HindsightMemoryConfig,
        client: HindsightClient,
        identity: ModuleIdentity,
        trust_class: TrustClass,
    ) -> Result<Self, MemoryExtError> {
        let store = Arc::new(ConfinedMemoryStore::open(state_dir)?);
        let redactor = client.redactor().clone();
        let mental_models = MentalModelManager::default()
            .with_render_budget_chars(config.mental_model_render_budget_chars)
            .with_max_tokens_override(config.mental_model_max_tokens);

        Ok(Self {
            config,
            client,
            mental_models,
            store,
            redactor,
            clock: Arc::new(SystemClock),
            identity,
            trust_class,
            ensured_banks: Arc::new(Mutex::new(BTreeSet::new())),
            mental_model_cache: Arc::new(Mutex::new(BTreeMap::new())),
        })
    }

    /// Attach a custom [`Clock`] for deterministic timestamps, TTLs, and erasure tombstones.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Attach a custom [`MentalModelManager`] with tailored seeds or budgets.
    pub fn with_mental_model_manager(mut self, manager: MentalModelManager) -> Self {
        self.mental_models = manager;
        self
    }

    /// Attach a custom [`MemoryRedactor`] applied consistently to both local outbox persistence
    /// and outbound HTTP traffic.
    pub fn with_redactor(mut self, redactor: MemoryRedactor) -> Self {
        self.client = self.client.with_redactor(redactor.clone());
        self.redactor = redactor;
        self
    }

    /// Borrow the underlying DNS-pinned [`HindsightClient`].
    pub const fn client(&self) -> &HindsightClient {
        &self.client
    }

    /// Borrow the [`MentalModelManager`].
    pub const fn mental_model_manager(&self) -> &MentalModelManager {
        &self.mental_models
    }

    /// Borrow the active [`HindsightMemoryConfig`].
    pub const fn config(&self) -> &HindsightMemoryConfig {
        &self.config
    }

    /// Resolve `scope` into its concrete [`ResolvedBankTarget`].
    pub fn resolve_bank_target(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<ResolvedBankTarget, MemoryExtError> {
        self.config.bank_scope.resolve(
            self.config.base_bank_id.as_deref(),
            self.config.bank_id_prefix.as_deref(),
            scope,
            self.config.recall_tags_match,
        )
    }

    /// Idempotently ensure the Hindsight bank for `scope` exists on the server.
    pub async fn ensure_bank_for_scope(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<ResolvedBankTarget, MemoryExtError> {
        let target = self.resolve_bank_target(scope)?;
        let already_ensured = {
            let guard = self
                .ensured_banks
                .lock()
                .map_err(|_| MemoryExtError::Internal("ensured_banks mutex poisoned".to_owned()))?;
            guard.contains(&target.bank_id)
        };
        if already_ensured {
            return Ok(target);
        }

        let options = CreateBankOptions {
            reflect_mission: self.config.bank_mission.clone(),
            retain_mission: self.config.retain_mission.clone(),
        };
        let _profile = self.client.create_bank(&target.bank_id, &options).await?;

        let mut guard = self
            .ensured_banks
            .lock()
            .map_err(|_| MemoryExtError::Internal("ensured_banks mutex poisoned".to_owned()))?;
        if guard.len() >= MAX_ENSURED_BANKS_CACHE {
            guard.clear();
        }
        guard.insert(target.bank_id.clone());
        Ok(target)
    }

    /// Seed built-in/configured mental models for `scope` idempotently.
    pub async fn seed_mental_models(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<SeedReport, MemoryExtError> {
        let target = self.ensure_bank_for_scope(scope).await?;
        self.mental_models
            .ensure_seeded(&self.client, &target, self.config.bank_scope)
            .await
    }

    /// Reload and cache the rendered `<mental_models>` block for `scope`.
    pub async fn reload_mental_models(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Option<String>, MemoryExtError> {
        let target = self.resolve_bank_target(scope)?;
        let block = self
            .mental_models
            .load_rendered_block(
                &self.client,
                &target,
                Some(self.config.mental_model_render_budget_chars),
                &self.redactor,
            )
            .await?;
        self.store_cached_mental_model(scope, block.as_deref())?;
        Ok(block)
    }

    /// Enqueue a redacted memory item directly into the durable idempotent outbox for `scope`.
    pub fn enqueue_outbox_item(
        &self,
        scope: &ExecutionContextScope,
        idempotency_key: impl Into<String>,
        session_id: impl Into<String>,
        content: impl Into<String>,
        context_label: impl Into<String>,
    ) -> Result<EnqueueOutcome, MemoryExtError> {
        let target = self.resolve_bank_target(scope)?;
        let outbox = self.outbox();
        outbox.enqueue_idempotent(
            scope,
            OutboxEnqueueInput {
                idempotency_key: idempotency_key.into(),
                bank_id: target.bank_id,
                document_id: None,
                tags: target.retain_tags,
                content: strip_memory_tags(&content.into()),
                context: context_label.into(),
                session_id: session_id.into(),
                created_at_unix_ms: self.clock.now_unix_ms(),
            },
        )
    }

    /// Drain pending durable outbox items for `scope` through the DNS-pinned [`HindsightClient`].
    pub async fn flush_outbox(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<DrainReport, MemoryExtError> {
        let target = self.ensure_bank_for_scope(scope).await?;
        let outbox = self.outbox();
        outbox
            .drain_scope(scope, &target, &self.client, self.clock.now_unix_ms())
            .await
    }

    /// Count pending undelivered outbox events for `scope`.
    pub fn pending_outbox_count(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<usize, MemoryExtError> {
        self.outbox().pending_count(scope)
    }

    /// Count quarantined outbox events for `scope`.
    pub fn quarantined_outbox_count(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<usize, MemoryExtError> {
        self.outbox().quarantined_count(scope)
    }

    /// Check whether `idempotency_key` has been retained (pending or acknowledged) for `scope`.
    pub fn is_retained(
        &self,
        scope: &ExecutionContextScope,
        idempotency_key: &str,
    ) -> Result<bool, MemoryExtError> {
        self.outbox().is_known(scope, idempotency_key)
    }

    /// Load and cryptographically verify contribution bytes strictly within `scope`.
    pub fn load_contribution_bytes_scoped(
        &self,
        scope: &ExecutionContextScope,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MemoryExtError> {
        self.store.load_contribution_blob(scope, blob_ref)
    }

    /// Return the monotonic erasure timestamp for `scope` if hard-deleted via `delete_scope`.
    pub fn scope_erased_at_ms(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Option<u64>, MemoryExtError> {
        self.store.scope_erased_at_ms(scope)
    }

    fn outbox(&self) -> HindsightOutbox<'_> {
        HindsightOutbox::new(&self.store, self.config.outbox, self.redactor.clone())
    }

    fn load_cached_mental_model(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Option<String>, MemoryExtError> {
        let key = scope_key(scope);
        let guard = self.mental_model_cache.lock().map_err(|_| {
            MemoryExtError::Internal("mental_model_cache mutex poisoned".to_owned())
        })?;
        Ok(guard.get(&key).cloned())
    }

    fn store_cached_mental_model(
        &self,
        scope: &ExecutionContextScope,
        block: Option<&str>,
    ) -> Result<(), MemoryExtError> {
        let key = scope_key(scope);
        let mut guard = self.mental_model_cache.lock().map_err(|_| {
            MemoryExtError::Internal("mental_model_cache mutex poisoned".to_owned())
        })?;
        match block {
            Some(text) if !text.is_empty() => {
                if guard.len() >= MAX_MENTAL_MODEL_CACHE_SCOPES && !guard.contains_key(&key) {
                    if let Some(first_key) = guard.keys().next().cloned() {
                        guard.remove(&first_key);
                    }
                }
                guard.insert(key, text.to_owned());
            }
            _ => {
                guard.remove(&key);
            }
        }
        Ok(())
    }

    fn clear_caches_for_scope(
        &self,
        scope: &ExecutionContextScope,
        bank_id: &str,
    ) -> Result<(), MemoryExtError> {
        let skey = scope_key(scope);
        {
            let mut cache = self.mental_model_cache.lock().map_err(|_| {
                MemoryExtError::Internal("mental_model_cache mutex poisoned".to_owned())
            })?;
            cache.remove(&skey);
        }
        if self.config.bank_scope == BankScope::PerProject {
            let mut banks = self
                .ensured_banks
                .lock()
                .map_err(|_| MemoryExtError::Internal("ensured_banks mutex poisoned".to_owned()))?;
            banks.remove(bank_id);
        }
        Ok(())
    }

    fn validate_retention_module(&self, record: &RetentionRecord) -> Result<(), SdkError> {
        if record.module_id != self.identity.module_id {
            return Err(SdkError::InvalidArgument(format!(
                "retention record module_id `{}` does not match `{}`",
                record.module_id, self.identity.module_id
            )));
        }
        Ok(())
    }

    fn load_pending_remote_erasure(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<PendingRemoteErasure, MemoryExtError> {
        let rel = pending_remote_erasure_path(scope);
        let Some(bytes) = self
            .store
            .read_bounded(&rel, MAX_PENDING_REMOTE_ERASURE_BYTES)?
        else {
            return Ok(PendingRemoteErasure::default());
        };
        serde_json::from_slice(&bytes).map_err(|err| MemoryExtError::Serialization(err.to_string()))
    }

    fn save_or_clear_pending_remote_erasure(
        &self,
        scope: &ExecutionContextScope,
        pending: &PendingRemoteErasure,
    ) -> Result<(), MemoryExtError> {
        let rel = pending_remote_erasure_path(scope);
        if pending.is_empty() {
            let _removed = self.store.overwrite_and_remove_file(&rel)?;
            return Ok(());
        }
        let encoded = serde_json::to_vec(pending)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        self.store.write_private_atomic(&rel, &encoded)
    }

    fn prepare_pending_remote_erasure(
        &self,
        scope: &ExecutionContextScope,
        target: &ResolvedBankTarget,
    ) -> Result<PendingRemoteErasure, MemoryExtError> {
        let mut pending = self.load_pending_remote_erasure(scope)?;
        let had_pending = !pending.is_empty();
        let has_local_scope_data = self
            .store
            .stat_entry(&format!("scopes/{}", scope_dir_key(scope)))?
            .is_some();
        let delete_whole_bank = self.config.bank_scope == BankScope::PerProject
            && self.config.delete_per_project_bank_on_erase
            && target.project_slug.is_some();

        if delete_whole_bank {
            if !had_pending || has_local_scope_data {
                pending.delete_bank = Some(target.bank_id.clone());
            }
        } else {
            let tracked_docs = self.outbox().tracked_remote_documents(scope)?;
            let mut merged_docs: BTreeSet<TrackedRemoteDocument> =
                pending.documents.into_iter().collect();
            merged_docs.extend(tracked_docs);
            pending.documents = merged_docs.into_iter().collect();

            if (!had_pending || has_local_scope_data)
                && self.config.bank_scope == BankScope::PerProjectTagged
                && !target.retain_tags.is_empty()
            {
                let mut merged_models: BTreeSet<PendingMentalModelDeletion> =
                    pending.mental_models.into_iter().collect();
                for seed in self
                    .mental_models
                    .resolve_seeds(target, self.config.bank_scope)
                {
                    if !seed.tags.is_empty() {
                        merged_models.insert(PendingMentalModelDeletion {
                            bank_id: target.bank_id.clone(),
                            mental_model_id: seed.id,
                        });
                    }
                }
                pending.mental_models = merged_models.into_iter().collect();
            }
        }

        // Persist the pending remote erasure manifest BEFORE wiping local outbox state so any
        // transient HTTP/network failure can be retried cleanly without orphaning remote docs.
        if !pending.is_empty() {
            self.save_or_clear_pending_remote_erasure(scope, &pending)?;
        }
        Ok(pending)
    }
}

impl ContributionResolver for HindsightMemorySystem {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String> {
        let bytes = self
            .store
            .load_contribution_blob(&receipt.visibility_scope, &receipt.rendered_content_ref)
            .ok()?;
        String::from_utf8(bytes).ok()
    }
}

#[async_trait]
impl MemorySystem for HindsightMemorySystem {
    fn module_identity(&self) -> &ModuleIdentity {
        &self.identity
    }

    async fn retrieve_contributions(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        query: &str,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let target = self.resolve_bank_target(scope).map_err(SdkError::from)?;
        let mut contributions = Vec::new();

        // 1. Curated mental models -> SessionStartMemory (never SystemInstructions).
        if self.config.mental_models_policy != MentalModelsPolicy::Disabled {
            let cached = self
                .load_cached_mental_model(scope)
                .map_err(SdkError::from)?;
            let mental_block = if let Some(existing) = cached {
                Some(existing)
            } else {
                if self.config.mental_models_policy == MentalModelsPolicy::SeedAndLoad {
                    let _report = self
                        .mental_models
                        .ensure_seeded(&self.client, &target, self.config.bank_scope)
                        .await
                        .map_err(SdkError::from)?;
                }
                let loaded = self
                    .mental_models
                    .load_rendered_block(
                        &self.client,
                        &target,
                        Some(self.config.mental_model_render_budget_chars),
                        &self.redactor,
                    )
                    .await
                    .map_err(SdkError::from)?;
                self.store_cached_mental_model(scope, loaded.as_deref())
                    .map_err(SdkError::from)?;
                loaded
            };

            if let Some(rendered_mm) = mental_block {
                let blob_ref = self
                    .store
                    .store_contribution_blob(scope, rendered_mm.as_bytes())
                    .map_err(SdkError::from)?;
                let placement = sanitize_memory_placement(PromptRegion::SessionStartMemory);
                contributions.push(PromptContribution {
                    module_identity: self.identity.clone(),
                    contribution_id: format!("hindsight:mental-models:{}", target.bank_id),
                    placement,
                    trust_class: self.trust_class,
                    priority: 5_000,
                    scope: scope.clone(),
                    content_ref: blob_ref,
                    estimated_cost: u64::try_from(rendered_mm.len()).unwrap_or(u64::MAX),
                    provenance: format!("hindsight:mental_models:{}", target.bank_id),
                });
            }
        }

        // 2. Per-turn recall -> TurnLocalRecall (never SystemInstructions).
        if self.config.recall_mode == RecallMode::Auto {
            let stripped_query = strip_memory_tags(query);
            let trimmed_query = stripped_query.trim();
            if has_substantive_content(trimmed_query) {
                let bounded_query =
                    truncate_chars(trimmed_query, self.config.recall_max_query_chars);
                let recall_opts = RecallOptions {
                    types: (!self.config.recall_types.is_empty())
                        .then_some(self.config.recall_types.clone()),
                    max_tokens: self.config.recall_max_tokens,
                    budget: self.config.recall_budget,
                    tags: (!target.recall_tags.is_empty()).then_some(target.recall_tags.clone()),
                    tags_match: target.recall_tags_match,
                };
                let response = self
                    .client
                    .recall(&target.bank_id, bounded_query, &recall_opts)
                    .await
                    .map_err(SdkError::from)?;
                let cleaned_results: Vec<RecallResult> = response
                    .results
                    .into_iter()
                    .filter_map(|mut item| {
                        let (clean_text, _) = self.redactor.redact_and_sanitize(&item.text);
                        let safe_text = neutralize_memory_tag_delimiters(&clean_text);
                        let trimmed = safe_text.trim().to_owned();
                        if trimmed.is_empty() {
                            return None;
                        }
                        item.text = trimmed;
                        item.memory_type = item.memory_type.take().and_then(|raw_kind| {
                            let (clean_kind, _) = self.redactor.redact_and_sanitize(&raw_kind);
                            let safe_kind = sanitize_inline_metadata(&clean_kind);
                            (!safe_kind.is_empty()).then_some(safe_kind)
                        });
                        item.mentioned_at = item.mentioned_at.take().and_then(|raw_ts| {
                            let (clean_ts, _) = self.redactor.redact_and_sanitize(&raw_ts);
                            let safe_ts = sanitize_inline_metadata(&clean_ts);
                            (!safe_ts.is_empty()).then_some(safe_ts)
                        });
                        Some(item)
                    })
                    .collect();

                if let Some(rendered_recall) =
                    render_memories_block(&self.config.recall_preamble, &cleaned_results)
                {
                    let blob_ref = self
                        .store
                        .store_contribution_blob(scope, rendered_recall.as_bytes())
                        .map_err(SdkError::from)?;
                    let placement = sanitize_memory_placement(PromptRegion::TurnLocalRecall);
                    contributions.push(PromptContribution {
                        module_identity: self.identity.clone(),
                        contribution_id: format!("hindsight:recall:{}", target.bank_id),
                        placement,
                        trust_class: self.trust_class,
                        priority: 3_000,
                        scope: scope.clone(),
                        content_ref: blob_ref,
                        estimated_cost: u64::try_from(rendered_recall.len()).unwrap_or(u64::MAX),
                        provenance: format!(
                            "hindsight:recall:{}:items={}",
                            target.bank_id,
                            cleaned_results.len()
                        ),
                    });
                }
            }
        }

        Ok(contributions)
    }

    async fn retain_exchange(
        &self,
        record: RetentionRecord,
        payload: &[u8],
        scope: &ExecutionContextScope,
    ) -> Result<(), SdkError> {
        self.validate_retention_module(&record)?;
        record
            .payload_ref
            .verify_sha256_bytes(payload)
            .map_err(|err| {
                SdkError::InvalidArgument(format!("retention payload digest mismatch: {err}"))
            })?;

        let session_scope = ExecutionContextScope::Session {
            session_id: record.session_id,
            branch_id: record.branch_id,
        };
        for check_scope in [scope, &session_scope] {
            if let Some(erased_at_ms) = self
                .store
                .scope_erased_at_ms(check_scope)
                .map_err(SdkError::from)?
            {
                if record.created_at_unix_ms <= erased_at_ms {
                    return Err(SdkError::MemoryDeleted(format!(
                        "retention record `{}` predates hard erasure of scope `{}`",
                        record.idempotency_key,
                        scope_key(check_scope)
                    )));
                }
            }
        }

        let Some(extracted) = extract_exchange_payload(payload) else {
            return Ok(());
        };
        let bounded_text = truncate_utf8_bytes(&extracted.text, MAX_RETAINED_EXCHANGE_BYTES);
        let framed = match extracted.role.as_deref() {
            Some(role) => format!("[role: {role}]\n{bounded_text}\n[{role}:end]"),
            None => bounded_text.to_owned(),
        };

        let target = self.resolve_bank_target(scope).map_err(SdkError::from)?;
        let outbox = self.outbox();
        let outcome = outbox
            .enqueue_idempotent(
                scope,
                OutboxEnqueueInput {
                    idempotency_key: record.idempotency_key.as_str().to_owned(),
                    bank_id: target.bank_id.clone(),
                    document_id: None,
                    tags: target.retain_tags.clone(),
                    content: framed,
                    context: self.config.retain_context.clone(),
                    session_id: format!(
                        "session:{}:branch:{}",
                        record.session_id.as_u64(),
                        record.branch_id.as_u64()
                    ),
                    created_at_unix_ms: record.created_at_unix_ms,
                },
            )
            .map_err(SdkError::from)?;

        let needs_drain = matches!(
            outcome,
            EnqueueOutcome::Enqueued { .. }
                | EnqueueOutcome::Duplicate {
                    already_acknowledged: false,
                    ..
                }
        );
        if needs_drain && self.config.delivery_mode == RetainDeliveryMode::EnqueueAndDrain {
            let _ensured = self
                .ensure_bank_for_scope(scope)
                .await
                .map_err(SdkError::from)?;
            let report = outbox
                .drain_scope(scope, &target, &self.client, self.clock.now_unix_ms())
                .await
                .map_err(SdkError::from)?;
            if let Some(err_msg) = report.last_error {
                return Err(SdkError::Internal(format!(
                    "Hindsight outbox drain deferred ({} kept): {err_msg}",
                    report.kept
                )));
            }
        }

        Ok(())
    }

    async fn delete_scope(&self, scope: &ExecutionContextScope) -> Result<(), SdkError> {
        let now_ms = self.clock.now_unix_ms();
        let target = self.resolve_bank_target(scope).map_err(SdkError::from)?;

        // 1. Record monotonic erasure tombstone FIRST so late retains cannot resurrect data.
        self.store
            .record_scope_erasure(scope, now_ms)
            .map_err(SdkError::from)?;

        // 2. Durably snapshot all pending remote deletions (merged with any prior unfinished
        //    remote erasure attempt) BEFORE wiping local outbox state so transient remote
        //    failures remain 100% retryable without orphaning remote documents.
        let mut pending = self
            .prepare_pending_remote_erasure(scope, &target)
            .map_err(SdkError::from)?;

        // 3. Wipe in-memory caches and ALL local scope plaintext (outbox + contribution blobs).
        self.clear_caches_for_scope(scope, &target.bank_id)
            .map_err(SdkError::from)?;
        let _erased_outbox = self.outbox().erase_scope(scope).map_err(SdkError::from)?;
        let scope_dir = format!("scopes/{}", scope_dir_key(scope));
        let _erased_files = self
            .store
            .erase_directory_tree(&scope_dir, 2_048)
            .map_err(SdkError::from)?;

        // 4. Execute remote DELETE calls via strictly DNS-pinned HindsightClient, checkpointing
        //    remaining identifiers after every successful call until the manifest is empty.
        if let Some(bank_id) = pending.delete_bank.clone() {
            let _deleted = self
                .client
                .delete_bank(&bank_id)
                .await
                .map_err(SdkError::from)?;
            pending.delete_bank = None;
            pending.documents.retain(|doc| doc.bank_id != bank_id);
            pending.mental_models.retain(|mm| mm.bank_id != bank_id);
            self.save_or_clear_pending_remote_erasure(scope, &pending)
                .map_err(SdkError::from)?;
        }

        while let Some(doc) = pending.documents.first().cloned() {
            let _deleted = self
                .client
                .delete_document(&doc.bank_id, &doc.document_id)
                .await
                .map_err(SdkError::from)?;
            pending.documents.remove(0);
            self.save_or_clear_pending_remote_erasure(scope, &pending)
                .map_err(SdkError::from)?;
        }

        while let Some(mm) = pending.mental_models.first().cloned() {
            let _deleted = self
                .client
                .delete_mental_model(&mm.bank_id, &mm.mental_model_id)
                .await
                .map_err(SdkError::from)?;
            pending.mental_models.remove(0);
            self.save_or_clear_pending_remote_erasure(scope, &pending)
                .map_err(SdkError::from)?;
        }

        self.save_or_clear_pending_remote_erasure(scope, &pending)
            .map_err(SdkError::from)?;
        Ok(())
    }
}

fn pending_remote_erasure_path(scope: &ExecutionContextScope) -> String {
    format!("tombstones/{}.pending_erasure.json", scope_dir_key(scope))
}
