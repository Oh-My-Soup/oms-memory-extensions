//! [`SharpshooterMemorySystem`] implementing [`oms_sdk::MemorySystem`] and
//! [`oms_sdk::ContributionResolver`].
//!
//! Enforces strict retrieval-memory invariants:
//! - Emits typed [`PromptContribution`]s exclusively in [`PromptRegion::SessionStartMemory`]
//!   (never mutating system prompt authority or targeting `SystemInstructions` / `ToolDefs`).
//! - Redacts secrets via `oms-redaction-kernel` before delta queue persistence and consolidated
//!   decision-file writes.
//! - Uses directory-handle-confined private atomic storage (`ConfinedRoot` +
//!   `oms_platform_user::private::replace_file`).
//! - Honors idempotent `retain_exchange` and hard `delete_scope` erasure with durable tombstones.

use std::{fmt, path::Path, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, CanonicalMessage, ContentBlock, ExecutionContextScope, InjectionReceipt,
    MessageRole, ModuleIdentity, PromptContribution, PromptRegion, RetentionRecord, SessionId,
    TrustClass,
};
use oms_sdk::{Clock, ContributionResolver, MemorySystem, SdkError, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    error::MemoryExtError,
    placement::{
        build_static_module_identity, sanitize_memory_placement, scope_dir_key, scope_key,
        truncate_utf8_bytes,
    },
    redaction::MemoryRedactor,
    sharpshooter::{
        consolidator::{
            ConsolidationModelPort, ConsolidationOutcome, DecisionConsolidator,
            DeterministicConsolidationModel,
        },
        extractor::{FrictionExtractorPort, admit_delta, build_extraction_envelope},
        queue::{DecisionDeltaQueue, QueuedDeltaToken},
        types::{
            ConsolidationTrigger, DecisionDelta, DecisionMemoryFile,
            SHARPSHOOTER_MAX_DELTAS_PER_EXTRACTION, SHARPSHOOTER_MAX_RETAINED_KEYS_PER_SCOPE,
            SharpshooterConfig, SharpshooterState,
        },
    },
    storage::ConfinedMemoryStore,
};

/// Default module identifier for [`SharpshooterMemorySystem`].
pub const SHARPSHOOTER_MODULE_ID: &str = "oms/memory-sharpshooter";

/// Maximum serialized size of `retained_keys.json` (512 KiB).
const MAX_RETAINED_KEYS_BYTES: usize = 512 * 1024;

/// Maximum lines returned by [`SharpshooterMemorySystem::search`] when no smaller limit is given.
const MAX_SEARCH_HITS: usize = 256;

/// Prompt preamble attached to rendered Sharpshooter decision memory contributions.
const SHARPSHOOTER_INJECTION_PREAMBLE: &str = "Project decision memory (sharpshooter). These are friction-earned decisions; follow them unless the user overrides.";

/// Snapshot of a single Sharpshooter decision memory file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharpshooterFileSnapshot {
    /// Logical decision file identity.
    pub file: DecisionMemoryFile,
    /// Full UTF-8 markdown content.
    pub content: String,
    /// Non-empty line count.
    pub lines: usize,
    /// File length in bytes.
    pub bytes: usize,
}

/// Single line match returned by [`SharpshooterMemorySystem::search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharpshooterSearchHit {
    /// Decision file containing the match.
    pub file: DecisionMemoryFile,
    /// Matching line text.
    pub line: String,
}

/// Status snapshot for one scope in [`SharpshooterMemorySystem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharpshooterStatus {
    /// Canonical scope key string.
    pub scope_key: String,
    /// Snapshots of `architecture.md`, `product.md`, and `style.md`.
    pub files: Vec<SharpshooterFileSnapshot>,
    /// Current queued delta count.
    pub queue_depth: usize,
    /// Persisted consolidation state.
    pub state: SharpshooterState,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RetainedKeysIndex {
    keys: Vec<String>,
}

/// Local friction-gated project decision memory system implementing [`oms_sdk::MemorySystem`].
#[derive(Clone)]
pub struct SharpshooterMemorySystem {
    config: SharpshooterConfig,
    store: Arc<ConfinedMemoryStore>,
    queue: DecisionDeltaQueue,
    extractor: Arc<dyn FrictionExtractorPort>,
    consolidator: Arc<DecisionConsolidator>,
    redactor: MemoryRedactor,
    clock: Arc<dyn Clock>,
    identity: ModuleIdentity,
    trust_class: TrustClass,
}

impl fmt::Debug for SharpshooterMemorySystem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SharpshooterMemorySystem")
            .field("module_id", &self.identity.module_id)
            .field("interval_minutes", &self.config.interval_minutes)
            .field("injection_max_bytes", &self.config.injection_max_bytes)
            .finish_non_exhaustive()
    }
}

impl SharpshooterMemorySystem {
    /// Construct the deterministic static [`ModuleIdentity`] for Sharpshooter memory.
    pub fn default_module_identity() -> Result<ModuleIdentity, MemoryExtError> {
        build_static_module_identity(SHARPSHOOTER_MODULE_ID, b"oms/memory-sharpshooter:0.1.0")
    }

    /// Open a [`SharpshooterMemorySystem`] with the built-in deterministic friction-gated
    /// consolidator model.
    pub fn open_deterministic(
        state_dir: impl AsRef<Path>,
        config: SharpshooterConfig,
        extractor: Arc<dyn FrictionExtractorPort>,
    ) -> Result<Self, MemoryExtError> {
        Self::open(
            state_dir,
            config,
            extractor,
            Arc::new(DeterministicConsolidationModel),
        )
    }

    /// Open a [`SharpshooterMemorySystem`] with explicit extractor and consolidation model ports.
    pub fn open(
        state_dir: impl AsRef<Path>,
        config: SharpshooterConfig,
        extractor: Arc<dyn FrictionExtractorPort>,
        consolidation_model: Arc<dyn ConsolidationModelPort>,
    ) -> Result<Self, MemoryExtError> {
        let identity = Self::default_module_identity()?;
        Self::open_with_identity(
            state_dir,
            config,
            extractor,
            consolidation_model,
            MemoryRedactor::default(),
            identity,
            TrustClass::TrustedStatic,
        )
    }

    /// Open a [`SharpshooterMemorySystem`] with explicit redactor, [`ModuleIdentity`], and
    /// [`TrustClass`].
    pub fn open_with_identity(
        state_dir: impl AsRef<Path>,
        config: SharpshooterConfig,
        extractor: Arc<dyn FrictionExtractorPort>,
        consolidation_model: Arc<dyn ConsolidationModelPort>,
        redactor: MemoryRedactor,
        identity: ModuleIdentity,
        trust_class: TrustClass,
    ) -> Result<Self, MemoryExtError> {
        let normalized = config.normalized();
        let store = Arc::new(ConfinedMemoryStore::open(state_dir)?);
        let queue = DecisionDeltaQueue::from_store(
            Arc::clone(&store),
            normalized.max_queue_deltas_per_scope,
            normalized.max_deltas_per_session,
        );
        let consolidator = Arc::new(DecisionConsolidator::new(
            Arc::clone(&store),
            consolidation_model,
            redactor.clone(),
            normalized.interval_minutes,
        ));

        Ok(Self {
            config: normalized,
            store,
            queue,
            extractor,
            consolidator,
            redactor,
            clock: Arc::new(SystemClock),
            identity,
            trust_class,
        })
    }

    /// Attach a custom [`Clock`] for deterministic timestamps, consolidation schedules, and
    /// hard-erasure tombstones.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Borrow the underlying [`DecisionDeltaQueue`].
    pub const fn queue(&self) -> &DecisionDeltaQueue {
        &self.queue
    }

    /// Borrow the underlying [`DecisionConsolidator`].
    pub fn consolidator(&self) -> &DecisionConsolidator {
        &self.consolidator
    }

    /// Borrow the normalized [`SharpshooterConfig`].
    pub const fn config(&self) -> &SharpshooterConfig {
        &self.config
    }

    /// Run friction-gated extraction on a user prompt and enqueue admitted deltas into `scope`.
    pub async fn extract_and_enqueue(
        &self,
        scope: &ExecutionContextScope,
        session_id: &str,
        current_prompt: &str,
        previous_human: Option<&str>,
        assistant_context: Option<&str>,
    ) -> Result<Vec<QueuedDeltaToken>, MemoryExtError> {
        let Some(envelope) = build_extraction_envelope(
            current_prompt,
            previous_human,
            assistant_context,
            self.config.min_prompt_chars,
        ) else {
            return Ok(Vec::new());
        };

        let candidates = self.extractor.extract(&envelope).await?;
        let now_ms = self.clock.now_unix_ms();
        let mut admitted = Vec::new();
        for candidate in candidates
            .iter()
            .take(SHARPSHOOTER_MAX_DELTAS_PER_EXTRACTION)
        {
            if let Some(delta) = admit_delta(
                candidate,
                &envelope.prompt,
                session_id,
                now_ms,
                &self.redactor,
            ) {
                admitted.push(delta);
            }
        }
        let mut tokens = Vec::with_capacity(admitted.len());
        for delta in &admitted {
            match self.queue.enqueue(scope, delta) {
                Ok(token) => tokens.push(token),
                Err(err) => {
                    // Roll back deltas enqueued earlier in this extraction so a subsequent retry
                    // cannot leave partial duplicate deltas behind.
                    if !tokens.is_empty() {
                        let _rolled_back = self.queue.consume(scope, &tokens);
                    }
                    return Err(err);
                }
            }
        }
        Ok(tokens)
    }

    /// Enqueue a pre-validated [`DecisionDelta`] directly after re-scrubbing with `oms-redaction-kernel`.
    pub fn enqueue_delta(
        &self,
        scope: &ExecutionContextScope,
        mut delta: DecisionDelta,
    ) -> Result<QueuedDeltaToken, MemoryExtError> {
        delta.statement = self.redactor.redact_and_sanitize(&delta.statement).0;
        delta.evidence = self.redactor.redact_and_sanitize(&delta.evidence).0;
        delta.rejected_alternative = delta
            .rejected_alternative
            .map(|text| self.redactor.redact_and_sanitize(&text).0);
        delta.rationale = delta
            .rationale
            .map(|text| self.redactor.redact_and_sanitize(&text).0);
        self.queue.enqueue(scope, &delta)
    }

    /// Execute a consolidation pass for `scope` (pass `force = true` to bypass interval/backoff).
    pub async fn consolidate_scope(
        &self,
        scope: &ExecutionContextScope,
        force: bool,
    ) -> Result<ConsolidationOutcome, MemoryExtError> {
        self.consolidator
            .consolidate(scope, &self.queue, force, self.clock.now_unix_ms())
            .await
    }

    /// Inspect current snapshots of `architecture.md`, `product.md`, and `style.md` for `scope`.
    pub fn read_file_snapshots(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<SharpshooterFileSnapshot>, MemoryExtError> {
        let map = self.consolidator.read_decision_files(scope)?;
        let mut snapshots = Vec::with_capacity(DecisionMemoryFile::ALL.len());
        for file in DecisionMemoryFile::ALL {
            let content = map.get(&file).cloned().unwrap_or_default();
            let trimmed = content.trim_end_matches(['\r', '\n']);
            let lines = if trimmed.is_empty() {
                0
            } else {
                trimmed.lines().count()
            };
            let bytes = content.len();
            snapshots.push(SharpshooterFileSnapshot {
                file,
                content,
                lines,
                bytes,
            });
        }
        Ok(snapshots)
    }

    /// Return structured status metrics for `scope`.
    pub fn status(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<SharpshooterStatus, MemoryExtError> {
        Ok(SharpshooterStatus {
            scope_key: scope_key(scope),
            files: self.read_file_snapshots(scope)?,
            queue_depth: self.queue.depth(scope)?,
            state: self.consolidator.read_state(scope)?,
        })
    }

    /// Bounded case-insensitive substring search across the three decision memory files in `scope`.
    pub fn search(
        &self,
        scope: &ExecutionContextScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SharpshooterSearchHit>, MemoryExtError> {
        let needle = query.trim().to_ascii_lowercase();
        if needle.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let effective_limit = limit.min(MAX_SEARCH_HITS);
        let snapshots = self.read_file_snapshots(scope)?;
        let mut hits = Vec::new();
        for snap in snapshots {
            for line in snap.content.lines() {
                if line.to_ascii_lowercase().contains(&needle) {
                    hits.push(SharpshooterSearchHit {
                        file: snap.file,
                        line: line.to_owned(),
                    });
                    if hits.len() >= effective_limit {
                        return Ok(hits);
                    }
                }
            }
        }
        Ok(hits)
    }

    /// Load and cryptographically verify contribution payload bytes strictly within `scope`.
    pub fn load_contribution_bytes_scoped(
        &self,
        scope: &ExecutionContextScope,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MemoryExtError> {
        self.store.load_contribution_blob(scope, blob_ref)
    }

    /// Check whether `idempotency_key` has already been processed for `scope`.
    pub fn is_retained(
        &self,
        scope: &ExecutionContextScope,
        idempotency_key: &str,
    ) -> Result<bool, MemoryExtError> {
        let index = self.load_retained_keys(scope)?;
        Ok(index
            .keys
            .iter()
            .any(|existing| existing == idempotency_key))
    }

    /// Return the monotonic hard-erasure timestamp for `scope`, if erased.
    pub fn scope_erased_at_ms(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Option<u64>, MemoryExtError> {
        self.store.scope_erased_at_ms(scope)
    }

    fn load_retained_keys(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<RetainedKeysIndex, MemoryExtError> {
        let rel = scope_retained_keys_path(scope);
        let Some(bytes) = self.store.read_bounded(&rel, MAX_RETAINED_KEYS_BYTES)? else {
            return Ok(RetainedKeysIndex::default());
        };
        serde_json::from_slice(&bytes).map_err(|err| MemoryExtError::Serialization(err.to_string()))
    }

    fn record_retained_key(
        &self,
        scope: &ExecutionContextScope,
        idempotency_key: &str,
    ) -> Result<bool, MemoryExtError> {
        let mut index = self.load_retained_keys(scope)?;
        if index
            .keys
            .iter()
            .any(|existing| existing == idempotency_key)
        {
            return Ok(false);
        }
        index.keys.push(idempotency_key.to_owned());
        if index.keys.len() > SHARPSHOOTER_MAX_RETAINED_KEYS_PER_SCOPE {
            let excess = index
                .keys
                .len()
                .saturating_sub(SHARPSHOOTER_MAX_RETAINED_KEYS_PER_SCOPE);
            index.keys.drain(0..excess);
        }
        let encoded = serde_json::to_vec(&index)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        self.store
            .write_private_atomic(&scope_retained_keys_path(scope), &encoded)?;
        Ok(true)
    }

    fn render_decision_contribution(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Option<String>, MemoryExtError> {
        let snapshots = self.read_file_snapshots(scope)?;
        let mut sections = Vec::new();
        for snap in snapshots {
            let trimmed = snap.content.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (clean, _) = self.redactor.redact_and_sanitize(trimmed);
            let clean_trimmed = clean.trim();
            if !clean_trimmed.is_empty() {
                sections.push(format!(
                    "## {}\n\n{clean_trimmed}",
                    snap.file.section_title()
                ));
            }
        }
        if sections.is_empty() {
            return Ok(None);
        }
        let combined = format!(
            "{SHARPSHOOTER_INJECTION_PREAMBLE}\n\n{}",
            sections.join("\n\n")
        );
        let bounded = truncate_utf8_bytes(&combined, self.config.injection_max_bytes);
        Ok((!bounded.trim().is_empty()).then(|| bounded.to_owned()))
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
}

impl ContributionResolver for SharpshooterMemorySystem {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String> {
        let bytes = self
            .store
            .load_contribution_blob(&receipt.visibility_scope, &receipt.rendered_content_ref)
            .ok()?;
        String::from_utf8(bytes).ok()
    }
}

#[async_trait]
impl MemorySystem for SharpshooterMemorySystem {
    fn module_identity(&self) -> &ModuleIdentity {
        &self.identity
    }

    async fn retrieve_contributions(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        _query: &str,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let Some(rendered) = self
            .render_decision_contribution(scope)
            .map_err(SdkError::from)?
        else {
            return Ok(Vec::new());
        };

        let blob_ref = self
            .store
            .store_contribution_blob(scope, rendered.as_bytes())
            .map_err(SdkError::from)?;
        let placement = sanitize_memory_placement(PromptRegion::SessionStartMemory);

        Ok(vec![PromptContribution {
            module_identity: self.identity.clone(),
            contribution_id: format!("sharpshooter:decisions:{}", scope_dir_key(scope)),
            placement,
            trust_class: self.trust_class,
            priority: 4_500,
            scope: scope.clone(),
            content_ref: blob_ref,
            estimated_cost: u64::try_from(rendered.len()).unwrap_or(u64::MAX),
            provenance: format!("sharpshooter:decisions:{}", scope_key(scope)),
        }])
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

        if self
            .is_retained(scope, record.idempotency_key.as_str())
            .map_err(SdkError::from)?
        {
            return Ok(());
        }

        let Some(user_prompt) = extract_user_prompt_for_sharpshooter(payload) else {
            let _recorded = self
                .record_retained_key(scope, record.idempotency_key.as_str())
                .map_err(SdkError::from)?;
            return Ok(());
        };
        let session_label = format!(
            "session-{}-branch-{}",
            record.session_id.as_u64(),
            record.branch_id.as_u64()
        );
        let tokens = self
            .extract_and_enqueue(scope, &session_label, &user_prompt, None, None)
            .await
            .map_err(SdkError::from)?;

        // Persist the idempotency key only AFTER extraction and durable delta enqueue succeed,
        // so transient extractor failures or queue capacity errors remain safely retryable.
        let _recorded = self
            .record_retained_key(scope, record.idempotency_key.as_str())
            .map_err(SdkError::from)?;

        if !tokens.is_empty() {
            match self.config.consolidation_trigger {
                ConsolidationTrigger::Deferred => {}
                ConsolidationTrigger::OnRetainWhenDue => {
                    let _outcome = self
                        .consolidate_scope(scope, false)
                        .await
                        .map_err(SdkError::from)?;
                }
                ConsolidationTrigger::OnRetainImmediate => {
                    let _outcome = self
                        .consolidate_scope(scope, true)
                        .await
                        .map_err(SdkError::from)?;
                }
            }
        }

        Ok(())
    }

    async fn delete_scope(&self, scope: &ExecutionContextScope) -> Result<(), SdkError> {
        let now_ms = self.clock.now_unix_ms();
        // 1. Persist monotonic erasure tombstone FIRST so late retains cannot resurrect data.
        self.store
            .record_scope_erasure(scope, now_ms)
            .map_err(SdkError::from)?;

        // 2. Hard-erase queued deltas, decision files, state, retained keys, and contribution blobs.
        let _erased_queue = self.queue.erase_scope(scope).map_err(SdkError::from)?;
        let scope_dir = format!("scopes/{}", scope_dir_key(scope));
        let _erased_all = self
            .store
            .erase_directory_tree(&scope_dir, 2_048)
            .map_err(SdkError::from)?;
        Ok(())
    }
}

/// Extract user-authored prompt text from a canonical exchange payload.
///
/// Sharpshooter extracts decisions strictly from committed user prompts (ignoring tool outputs,
/// system messages, and assistant messages).
fn extract_user_prompt_for_sharpshooter(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    if let Ok(canonical) = serde_json::from_slice::<CanonicalMessage>(bytes) {
        if canonical.role != MessageRole::User {
            return None;
        }
        let mut parts = Vec::new();
        for block in &canonical.content {
            if let ContentBlock::Text { text } = block {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed.to_owned());
                }
            }
        }
        return (!parts.is_empty()).then(|| parts.join("\n"));
    }

    let utf8 = std::str::from_utf8(bytes).ok()?;
    let trimmed = utf8.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let obj = value.as_object()?;
        if let Some(role) = obj.get("role").and_then(serde_json::Value::as_str) {
            if !role.eq_ignore_ascii_case("user") {
                return None;
            }
        }
        for field in ["prompt", "content", "text"] {
            if let Some(raw) = obj.get(field).and_then(serde_json::Value::as_str) {
                let clean = raw.trim();
                if !clean.is_empty() {
                    return Some(clean.to_owned());
                }
            }
        }
        return None;
    }
    Some(trimmed.to_owned())
}

fn scope_retained_keys_path(scope: &ExecutionContextScope) -> String {
    format!("scopes/{}/retained_keys.json", scope_dir_key(scope))
}
