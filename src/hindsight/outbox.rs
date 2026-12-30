//! Bounded, idempotent durable retention outbox for Hindsight remote memory.
//!
//! All state is stored strictly inside a [`ConfinedMemoryStore`] using directory-FD confinement
//! (`ConfinedRoot`) and private atomic writes (`oms_platform_user::private::replace_file`).
//!
//! Guarantees:
//! - Deterministic idempotency keys deduplicate retried retains across crashes and restarts.
//! - Every payload is redacted via [`MemoryRedactor`] (`oms-redaction-kernel`) BEFORE writing
//!   to disk and again before HTTP egress.
//! - Monotonic sequence numbers preserve publication order within each tag set; untagged global
//!   memories are never batched with project-tagged memories.
//! - Payload rejections (`400`, `413`, `422`) isolate and quarantine only the offending event;
//!   transient errors stop draining and preserve remaining events for retry.
//! - Hard scope erasure returns every tracked remote `(bank_id, document_id)` pair from an
//!   append-only sharded remote-document erasure manifest (never evicted when the bounded
//!   idempotency dedup cache rolls over) and wipes local outbox plaintext while preserving
//!   unconfirmed erasure provenance until remote deletion succeeds.

mod erasure_manifest;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use oms_contracts::ExecutionContextScope;
use oms_platform_fs_safe::EntryKind;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use self::erasure_manifest::{
    ERASURE_MANIFEST_SHARD_ENTRIES, MAX_ERASURE_MANIFEST_ENTRIES_PER_SCOPE,
    MAX_ERASURE_MANIFEST_SHARDS,
};
pub(crate) use self::erasure_manifest::{ErasureManifestLimits, RemoteErasureManifest};
use crate::{
    error::MemoryExtError,
    hindsight::{
        bank::ResolvedBankTarget,
        client::{HindsightClient, MemoryItemInput, RetainBatchOptions, UpdateMode},
    },
    placement::scope_dir_key,
    redaction::MemoryRedactor,
    storage::ConfinedMemoryStore,
};

/// Hard cap on undelivered outbox events per scope.
pub const MAX_OUTBOX_EVENTS_PER_SCOPE: usize = 1_000;

/// Hard cap on a single serialized outbox event file (64 KiB).
pub const MAX_OUTBOX_EVENT_BYTES: usize = 64 * 1024;

/// Maximum items dispatched per `retain_batch` HTTP call.
pub const MAX_OUTBOX_BATCH_SIZE: usize = 16;

/// Hard cap on quarantined event files retained per scope.
pub const MAX_QUARANTINE_EVENTS_PER_SCOPE: usize = 256;

/// Hard cap on acknowledged idempotency records tracked per scope.
pub const MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE: usize = 4_096;

/// Default undelivered event TTL (7 days in milliseconds).
pub const DEFAULT_EVENT_TTL_MS: u64 = 7 * 24 * 60 * 60 * 1_000;

/// Maximum serialized size of `sequence.json`.
const MAX_SEQUENCE_FILE_BYTES: usize = 4_096;

/// Maximum serialized size of `acknowledged.json` (4,096 records × ~256 bytes = 1 MiB).
const MAX_ACKNOWLEDGED_FILE_BYTES: usize = 1024 * 1024;

type PendingBatchKey = (String, Vec<String>);
type PendingOutboxEntry = (String, OutboxEvent);
type PendingBatchGroups = BTreeMap<PendingBatchKey, Vec<PendingOutboxEntry>>;

/// Bounded configuration for [`HindsightOutbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutboxConfig {
    /// Maximum pending events per scope (clamped to `1..=MAX_OUTBOX_EVENTS_PER_SCOPE`).
    pub max_events_per_scope: usize,
    /// Maximum serialized bytes per event file (clamped to `1024..=MAX_OUTBOX_EVENT_BYTES`).
    pub max_event_bytes: usize,
    /// Items sent per `retain_batch` HTTP request (clamped to `1..=MAX_OUTBOX_BATCH_SIZE`).
    pub batch_size: usize,
    /// Maximum age in ms before an undelivered event is quarantined.
    pub event_ttl_ms: u64,
}

impl Default for OutboxConfig {
    fn default() -> Self {
        Self {
            max_events_per_scope: MAX_OUTBOX_EVENTS_PER_SCOPE,
            max_event_bytes: MAX_OUTBOX_EVENT_BYTES,
            batch_size: MAX_OUTBOX_BATCH_SIZE,
            event_ttl_ms: DEFAULT_EVENT_TTL_MS,
        }
    }
}

impl OutboxConfig {
    fn normalized(self) -> Self {
        Self {
            max_events_per_scope: self
                .max_events_per_scope
                .clamp(1, MAX_OUTBOX_EVENTS_PER_SCOPE),
            max_event_bytes: self.max_event_bytes.clamp(1_024, MAX_OUTBOX_EVENT_BYTES),
            batch_size: self.batch_size.clamp(1, MAX_OUTBOX_BATCH_SIZE),
            event_ttl_ms: self.event_ttl_ms.max(1_000),
        }
    }
}

/// Input payload accepted by [`HindsightOutbox::enqueue_idempotent`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboxEnqueueInput {
    /// Deterministic idempotency key (e.g. from [`oms_contracts::RetentionRecord`]).
    pub idempotency_key: String,
    /// Target Hindsight bank ID at enqueue time.
    pub bank_id: String,
    /// Optional explicit server document ID override; defaults to derived event ID.
    pub document_id: Option<String>,
    /// Tags attached to this event (empty for global/untagged memories).
    pub tags: Vec<String>,
    /// Plaintext content (redacted via `oms-redaction-kernel` before persisting).
    pub content: String,
    /// Context label (redacted via `oms-redaction-kernel` before persisting).
    pub context: String,
    /// Originating session identifier label.
    pub session_id: String,
    /// Creation timestamp (ms since Unix epoch).
    pub created_at_unix_ms: u64,
}

/// Durable persisted outbox event file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboxEvent {
    /// Schema version (always `1`).
    pub version: u8,
    /// Deterministic event identifier (`oms-retain-<32 hex>`).
    pub id: String,
    /// Original deterministic idempotency key.
    pub idempotency_key: String,
    /// Target bank identifier.
    pub bank_id: String,
    /// Server `document_id` used for idempotent replace semantics.
    pub document_id: String,
    /// Monotonic publication sequence within the scope.
    pub sequence: u64,
    /// Redacted tags attached to this memory item.
    pub tags: Vec<String>,
    /// Enqueue timestamp (ms since Unix epoch).
    pub created_at_unix_ms: u64,
    /// Redacted memory text.
    pub content: String,
    /// Redacted context label.
    pub context: String,
    /// Redacted session label.
    pub session_id: String,
}

/// Outcome of [`HindsightOutbox::enqueue_idempotent`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnqueueOutcome {
    /// Event was newly persisted in the durable outbox.
    Enqueued {
        /// Deterministic event identifier.
        event_id: String,
        /// Assigned monotonic sequence number.
        sequence: u64,
    },
    /// Event was already pending or previously acknowledged; skipped idempotently.
    Duplicate {
        /// Existing deterministic event identifier.
        event_id: String,
        /// `true` if already delivered and acknowledged by Hindsight; `false` if still pending.
        already_acknowledged: bool,
    },
}

/// Result summary returned by [`HindsightOutbox::drain_scope`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrainReport {
    /// Number of events accepted by Hindsight and removed from the pending queue.
    pub delivered: usize,
    /// Number of expired, corrupt, or server-rejected (`400`/`413`/`422`) events quarantined.
    pub quarantined: usize,
    /// Number of events remaining on disk awaiting retry.
    pub kept: usize,
    /// Redacted retryable error message if draining stopped early.
    pub last_error: Option<String>,
}

/// Tracked remote Hindsight document associated with a delivered outbox event.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TrackedRemoteDocument {
    /// Bank where the document was retained.
    pub bank_id: String,
    /// Server `document_id` used when retaining.
    pub document_id: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SequenceRecord {
    next: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AcknowledgedRecord {
    idempotency_key: String,
    event_id: String,
    bank_id: String,
    document_id: String,
    acknowledged_at_unix_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AcknowledgedIndex {
    entries: Vec<AcknowledgedRecord>,
}

/// Confined, bounded, idempotent durable outbox for Hindsight retention events.
#[derive(Debug)]
pub struct HindsightOutbox<'store> {
    store: &'store ConfinedMemoryStore,
    config: OutboxConfig,
    redactor: MemoryRedactor,
    erasure_limits: ErasureManifestLimits,
}

impl<'store> HindsightOutbox<'store> {
    /// Create a [`HindsightOutbox`] view over a [`ConfinedMemoryStore`].
    pub fn new(
        store: &'store ConfinedMemoryStore,
        config: OutboxConfig,
        redactor: MemoryRedactor,
    ) -> Self {
        Self {
            store,
            config: config.normalized(),
            redactor,
            erasure_limits: ErasureManifestLimits::default(),
        }
    }

    /// Override the sharded remote-document erasure manifest limits (clamped strictly to
    /// `1..=ERASURE_MANIFEST_SHARD_ENTRIES` and `1..=MAX_ERASURE_MANIFEST_SHARDS`).
    pub fn with_erasure_manifest_limits(mut self, shard_entries: usize, max_shards: usize) -> Self {
        self.erasure_limits = ErasureManifestLimits::normalized(shard_entries, max_shards);
        self
    }

    pub(crate) const fn erasure_manifest(&self) -> RemoteErasureManifest<'store> {
        RemoteErasureManifest::with_limits(self.store, self.erasure_limits)
    }

    /// Derive the deterministic `oms-retain-<32 hex>` event ID for `idempotency_key`.
    pub fn event_id_for_key(idempotency_key: &str) -> String {
        let digest = Sha256::digest(idempotency_key.as_bytes());
        let full_hex = hex::encode(digest);
        let prefix = full_hex.get(..32).unwrap_or(&full_hex);
        format!("oms-retain-{prefix}")
    }

    /// Idempotently enqueue a redacted retention event for `scope`.
    pub fn enqueue_idempotent(
        &self,
        scope: &ExecutionContextScope,
        input: OutboxEnqueueInput,
    ) -> Result<EnqueueOutcome, MemoryExtError> {
        if input.idempotency_key.trim().is_empty() {
            return Err(MemoryExtError::InvalidArgument(
                "outbox idempotency_key must not be empty".to_owned(),
            ));
        }
        if input.bank_id.trim().is_empty() {
            return Err(MemoryExtError::InvalidArgument(
                "outbox bank_id must not be empty".to_owned(),
            ));
        }

        let event_id = Self::event_id_for_key(&input.idempotency_key);
        let ack_index = self.load_acknowledged_index(scope)?;
        if ack_index.entries.iter().any(|entry| {
            entry.idempotency_key == input.idempotency_key || entry.event_id == event_id
        }) {
            return Ok(EnqueueOutcome::Duplicate {
                event_id,
                already_acknowledged: true,
            });
        }

        let events_dir = outbox_events_dir(scope);
        let file_name = format!("{event_id}.json");
        let existing_entries = self.store.list_dir_bounded(
            &events_dir,
            self.config.max_events_per_scope.saturating_add(1),
        )?;
        let pending_count = existing_entries
            .iter()
            .filter(|entry| entry.kind == EntryKind::File && has_json_extension(&entry.name))
            .count();

        if existing_entries.iter().any(|entry| entry.name == file_name) {
            return Ok(EnqueueOutcome::Duplicate {
                event_id,
                already_acknowledged: false,
            });
        }
        if pending_count >= self.config.max_events_per_scope {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "Hindsight outbox full ({pending_count} >= {} undelivered events)",
                self.config.max_events_per_scope
            )));
        }
        // Fail closed BEFORE accepting an event whose remote document could not fit in the
        // non-evicting remote-document erasure manifest once delivered.
        self.erasure_manifest()
            .ensure_entry_capacity(scope, pending_count.saturating_add(1))?;

        let sequence = self.reserve_next_sequence(scope)?;
        let (clean_content, _) = self.redactor.redact_and_sanitize(&input.content);
        let (clean_ctx, _) = self.redactor.redact_and_sanitize(&input.context);
        let (clean_session, _) = self.redactor.redact_and_sanitize(&input.session_id);
        let mut clean_tags: Vec<String> = input
            .tags
            .iter()
            .map(|tag| self.redactor.redact_and_sanitize(tag).0)
            .filter(|tag| !tag.trim().is_empty())
            .collect();
        clean_tags.sort();
        clean_tags.dedup();

        let document_id = input.document_id.unwrap_or_else(|| event_id.clone());
        let event = OutboxEvent {
            version: 1,
            id: event_id.clone(),
            idempotency_key: input.idempotency_key,
            bank_id: input.bank_id,
            document_id,
            sequence,
            tags: clean_tags,
            created_at_unix_ms: input.created_at_unix_ms,
            content: clean_content,
            context: clean_ctx,
            session_id: clean_session,
        };

        let encoded = serde_json::to_vec(&event)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        if encoded.len() > self.config.max_event_bytes {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "outbox event size {} exceeds maximum {} bytes",
                encoded.len(),
                self.config.max_event_bytes
            )));
        }

        let event_rel = format!("{events_dir}/{file_name}");
        self.store.write_private_atomic(&event_rel, &encoded)?;
        Ok(EnqueueOutcome::Enqueued { event_id, sequence })
    }

    /// Count currently pending outbox event files for `scope`.
    pub fn pending_count(&self, scope: &ExecutionContextScope) -> Result<usize, MemoryExtError> {
        let entries = self.store.list_dir_bounded(
            &outbox_events_dir(scope),
            self.config.max_events_per_scope.saturating_add(1),
        )?;
        Ok(entries
            .iter()
            .filter(|entry| entry.kind == EntryKind::File && has_json_extension(&entry.name))
            .count())
    }

    /// Count quarantined event files for `scope`.
    pub fn quarantined_count(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<usize, MemoryExtError> {
        let entries = self.store.list_dir_bounded(
            &outbox_quarantine_dir(scope),
            MAX_QUARANTINE_EVENTS_PER_SCOPE.saturating_add(1),
        )?;
        Ok(entries
            .iter()
            .filter(|entry| entry.kind == EntryKind::File && has_json_extension(&entry.name))
            .count())
    }

    /// Return `true` if `idempotency_key` is currently pending or already acknowledged in `scope`.
    pub fn is_known(
        &self,
        scope: &ExecutionContextScope,
        idempotency_key: &str,
    ) -> Result<bool, MemoryExtError> {
        let event_id = Self::event_id_for_key(idempotency_key);
        let event_rel = format!("{}/{event_id}.json", outbox_events_dir(scope));
        if self.store.stat_entry(&event_rel)?.is_some() {
            return Ok(true);
        }
        let ack = self.load_acknowledged_index(scope)?;
        Ok(ack
            .entries
            .iter()
            .any(|entry| entry.idempotency_key == idempotency_key || entry.event_id == event_id))
    }

    /// Return all tracked remote documents (durable erasure manifest + acknowledged + pending)
    /// for `scope`.
    pub fn tracked_remote_documents(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<TrackedRemoteDocument>, MemoryExtError> {
        let mut docs: BTreeSet<TrackedRemoteDocument> = self
            .erasure_manifest()
            .list_all_documents(scope)?
            .into_iter()
            .collect();
        docs.extend(self.local_outbox_remote_documents(scope)?);
        Ok(docs.into_iter().collect())
    }

    /// Return remote documents referenced strictly inside local outbox files (`acknowledged.json`
    /// and pending `events/*.json`) without re-scanning `erasure_manifests/`.
    pub(crate) fn local_outbox_remote_documents(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<TrackedRemoteDocument>, MemoryExtError> {
        let mut docs = BTreeSet::new();
        let ack = self.load_acknowledged_index(scope)?;
        for entry in ack.entries {
            docs.insert(TrackedRemoteDocument {
                bank_id: entry.bank_id,
                document_id: entry.document_id,
            });
        }
        for (_, event) in self.load_valid_pending_events(scope)? {
            docs.insert(TrackedRemoteDocument {
                bank_id: event.bank_id,
                document_id: event.document_id,
            });
        }
        Ok(docs.into_iter().collect())
    }

    /// Drain pending outbox events for `scope` through `client`, grouping by tag set and
    /// preserving monotonic sequence order.
    pub async fn drain_scope(
        &self,
        scope: &ExecutionContextScope,
        target: &ResolvedBankTarget,
        client: &HindsightClient,
        now_unix_ms: u64,
    ) -> Result<DrainReport, MemoryExtError> {
        let mut report = DrainReport::default();
        let events_dir = outbox_events_dir(scope);
        let entries = self.store.list_dir_bounded(
            &events_dir,
            self.config.max_events_per_scope.saturating_add(1),
        )?;

        let mut pending: Vec<(String, OutboxEvent)> = Vec::new();
        let mut bad_files: Vec<(String, Vec<u8>)> = Vec::new();
        let cutoff_ms = now_unix_ms.saturating_sub(self.config.event_ttl_ms);

        for entry in entries {
            if entry.kind != EntryKind::File || !has_json_extension(&entry.name) {
                continue;
            }
            let rel = format!("{events_dir}/{}", entry.name);
            match self.store.read_bounded(&rel, self.config.max_event_bytes) {
                Ok(Some(bytes)) => match parse_valid_event(&bytes, &entry.name) {
                    Some(event) if event.created_at_unix_ms >= cutoff_ms => {
                        pending.push((rel, event));
                    }
                    _ => {
                        bad_files.push((rel, bytes));
                    }
                },
                Ok(None) => {}
                Err(MemoryExtError::CapacityExceeded(_)) => {
                    bad_files.push((rel, b"{\"error\":\"oversized_outbox_event\"}".to_vec()));
                }
                Err(err) => return Err(err),
            }
        }

        for (bad_rel, raw_bytes) in bad_files {
            self.quarantine_file(scope, &bad_rel, &raw_bytes)?;
            report.quarantined = report.quarantined.saturating_add(1);
        }

        if pending.is_empty() {
            return Ok(report);
        }

        pending.sort_by(|left, right| {
            left.1
                .sequence
                .cmp(&right.1.sequence)
                .then_with(|| left.1.id.cmp(&right.1.id))
        });

        // Group by `(bank_id, sorted_tags)` so untagged global memories never share a batch
        // with project-tagged memories.
        let mut groups: PendingBatchGroups = BTreeMap::new();
        for item in pending {
            let mut sorted_tags = item.1.tags.clone();
            sorted_tags.sort();
            let bank = if item.1.bank_id.is_empty() {
                target.bank_id.clone()
            } else {
                item.1.bank_id.clone()
            };
            groups.entry((bank, sorted_tags)).or_default().push(item);
        }

        for ((bank_id, _tags), items) in groups {
            for chunk in items.chunks(self.config.batch_size) {
                let outcome = self
                    .deliver_chunk(scope, &bank_id, chunk, client, now_unix_ms, &mut report)
                    .await?;
                if !outcome {
                    report.kept = self.pending_count(scope)?;
                    return Ok(report);
                }
            }
        }

        report.kept = self.pending_count(scope)?;
        Ok(report)
    }

    /// Hard-erase all local outbox state (`scopes/<scope>/outbox`) for `scope`, returning every
    /// tracked remote document so the caller can also delete them upstream.
    ///
    /// Durable remote-document erasure provenance in `erasure_manifests/<scope>/` is preserved
    /// untouched until remote deletion is explicitly confirmed.
    pub fn erase_scope(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<TrackedRemoteDocument>, MemoryExtError> {
        let tracked = self.tracked_remote_documents(scope)?;
        let outbox_root = scope_outbox_dir(scope);
        let _erased = self.store.erase_directory_tree(
            &outbox_root,
            self.config.max_events_per_scope.saturating_add(64),
        )?;
        Ok(tracked)
    }

    async fn deliver_chunk(
        &self,
        scope: &ExecutionContextScope,
        bank_id: &str,
        chunk: &[(String, OutboxEvent)],
        client: &HindsightClient,
        now_unix_ms: u64,
        report: &mut DrainReport,
    ) -> Result<bool, MemoryExtError> {
        if chunk.is_empty() {
            return Ok(true);
        }

        let planned_docs: Vec<TrackedRemoteDocument> = chunk
            .iter()
            .map(|(_, event)| TrackedRemoteDocument {
                bank_id: bank_id.to_owned(),
                document_id: event.document_id.clone(),
            })
            .collect();
        // Fail closed BEFORE transmitting any HTTP retain request if the non-evicting erasure
        // manifest cannot durably record every document in this chunk.
        self.erasure_manifest()
            .ensure_capacity_for_docs(scope, &planned_docs)?;

        let wire_items: Vec<MemoryItemInput> = chunk
            .iter()
            .map(|(_, event)| {
                let mut metadata = BTreeMap::new();
                metadata.insert("session_id".to_owned(), event.session_id.clone());
                metadata.insert("idempotency_key".to_owned(), event.idempotency_key.clone());
                MemoryItemInput {
                    content: event.content.clone(),
                    timestamp: Some(format_unix_ms_rfc3339_utc(event.created_at_unix_ms)),
                    context: (!event.context.is_empty()).then_some(event.context.clone()),
                    metadata,
                    document_id: Some(event.document_id.clone()),
                    tags: (!event.tags.is_empty()).then_some(event.tags.clone()),
                    update_mode: Some(UpdateMode::Replace),
                }
            })
            .collect();

        let send_result = client
            .retain_batch(
                bank_id,
                &wire_items,
                &RetainBatchOptions {
                    document_id: None,
                    document_tags: None,
                    async_ingest: Some(true),
                },
            )
            .await;

        match send_result {
            Ok(_) => {
                self.acknowledge_delivered(scope, bank_id, chunk, now_unix_ms)?;
                report.delivered = report.delivered.saturating_add(chunk.len());
                Ok(true)
            }
            Err(err) if is_rejected_payload_status(err.http_status_code()) => {
                if chunk.len() == 1 {
                    if let Some((rel, event)) = chunk.first() {
                        let bytes = serde_json::to_vec(event)
                            .map_err(|ser| MemoryExtError::Serialization(ser.to_string()))?;
                        self.quarantine_file(scope, rel, &bytes)?;
                        report.quarantined = report.quarantined.saturating_add(1);
                    }
                    return Ok(true);
                }
                // One rejected item fails the batch; resend singly so only bad items quarantine.
                for single in chunk {
                    let single_slice = std::slice::from_ref(single);
                    let continued = Box::pin(self.deliver_chunk(
                        scope,
                        bank_id,
                        single_slice,
                        client,
                        now_unix_ms,
                        report,
                    ))
                    .await?;
                    if !continued {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Err(err) => {
                report.last_error = Some(self.redactor.redact_and_sanitize(&err.to_string()).0);
                Ok(false)
            }
        }
    }

    fn acknowledge_delivered(
        &self,
        scope: &ExecutionContextScope,
        bank_id: &str,
        chunk: &[(String, OutboxEvent)],
        now_unix_ms: u64,
    ) -> Result<(), MemoryExtError> {
        // 1. Durably append every delivered `(bank_id, document_id)` to the non-evicting sharded
        //    remote-document erasure manifest FIRST before trimming the bounded dedup cache or
        //    removing pending event files.
        let delivered_docs: Vec<TrackedRemoteDocument> = chunk
            .iter()
            .map(|(_, event)| TrackedRemoteDocument {
                bank_id: bank_id.to_owned(),
                document_id: event.document_id.clone(),
            })
            .collect();
        self.erasure_manifest()
            .append_documents(scope, &delivered_docs)?;

        // 2. Update the bounded recent-idempotency deduplication cache (evicting only old dedup
        //    keys, NEVER evicting remote erasure provenance).
        let mut index = self.load_acknowledged_index(scope)?;
        for (_, event) in chunk {
            let exists = index
                .entries
                .iter()
                .any(|entry| entry.idempotency_key == event.idempotency_key);
            if !exists {
                index.entries.push(AcknowledgedRecord {
                    idempotency_key: event.idempotency_key.clone(),
                    event_id: event.id.clone(),
                    bank_id: bank_id.to_owned(),
                    document_id: event.document_id.clone(),
                    acknowledged_at_unix_ms: now_unix_ms,
                });
            }
        }
        if index.entries.len() > MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE {
            let excess = index
                .entries
                .len()
                .saturating_sub(MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE);
            index.entries.drain(0..excess);
        }
        self.save_acknowledged_index(scope, &mut index)?;

        for (rel, _) in chunk {
            let _removed = self.store.remove_file(rel)?;
        }
        Ok(())
    }

    fn quarantine_file(
        &self,
        scope: &ExecutionContextScope,
        pending_rel: &str,
        raw_bytes: &[u8],
    ) -> Result<(), MemoryExtError> {
        let quarantine_dir = outbox_quarantine_dir(scope);
        let existing = self.store.list_dir_bounded(
            &quarantine_dir,
            MAX_QUARANTINE_EVENTS_PER_SCOPE.saturating_add(1),
        )?;
        if existing.len() >= MAX_QUARANTINE_EVENTS_PER_SCOPE {
            if let Some(oldest) = existing.first() {
                let oldest_rel = format!("{quarantine_dir}/{}", oldest.name);
                let _removed = self.store.overwrite_and_remove_file(&oldest_rel)?;
            }
        }
        let file_name = pending_rel.rsplit('/').next().unwrap_or("quarantined.json");
        let dest_rel = format!("{quarantine_dir}/{file_name}");
        let scrubbed = self.redactor.redact_bytes(raw_bytes);
        self.store.write_private_atomic(&dest_rel, &scrubbed)?;
        let _removed = self.store.overwrite_and_remove_file(pending_rel)?;
        Ok(())
    }

    fn load_valid_pending_events(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<(String, OutboxEvent)>, MemoryExtError> {
        let events_dir = outbox_events_dir(scope);
        let entries = self.store.list_dir_bounded(
            &events_dir,
            self.config.max_events_per_scope.saturating_add(1),
        )?;
        let mut out = Vec::new();
        for entry in entries {
            if entry.kind != EntryKind::File || !has_json_extension(&entry.name) {
                continue;
            }
            let rel = format!("{events_dir}/{}", entry.name);
            if let Ok(Some(bytes)) = self.store.read_bounded(&rel, self.config.max_event_bytes) {
                if let Some(event) = parse_valid_event(&bytes, &entry.name) {
                    out.push((rel, event));
                }
            }
        }
        Ok(out)
    }

    fn reserve_next_sequence(&self, scope: &ExecutionContextScope) -> Result<u64, MemoryExtError> {
        let rel = outbox_sequence_path(scope);
        let current = match self.store.read_bounded(&rel, MAX_SEQUENCE_FILE_BYTES)? {
            Some(bytes) => {
                serde_json::from_slice::<SequenceRecord>(&bytes).map_or(0, |record| record.next)
            }
            None => 0,
        };
        let next = current.checked_add(1).ok_or_else(|| {
            MemoryExtError::CapacityExceeded("outbox sequence counter overflow".to_owned())
        })?;
        let encoded = serde_json::to_vec(&SequenceRecord { next })
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        self.store.write_private_atomic(&rel, &encoded)?;
        Ok(current)
    }

    fn load_acknowledged_index(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<AcknowledgedIndex, MemoryExtError> {
        let rel = outbox_acknowledged_path(scope);
        let Some(bytes) = self.store.read_bounded(&rel, MAX_ACKNOWLEDGED_FILE_BYTES)? else {
            return Ok(AcknowledgedIndex::default());
        };
        serde_json::from_slice(&bytes).map_err(|err| MemoryExtError::Serialization(err.to_string()))
    }

    fn save_acknowledged_index(
        &self,
        scope: &ExecutionContextScope,
        index: &mut AcknowledgedIndex,
    ) -> Result<(), MemoryExtError> {
        loop {
            let encoded = serde_json::to_vec(index)
                .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
            if encoded.len() <= MAX_ACKNOWLEDGED_FILE_BYTES {
                return self
                    .store
                    .write_private_atomic(&outbox_acknowledged_path(scope), &encoded);
            }
            if index.entries.is_empty() {
                return Err(MemoryExtError::CapacityExceeded(format!(
                    "acknowledged index exceeds max {MAX_ACKNOWLEDGED_FILE_BYTES} bytes"
                )));
            }
            // Safe to trim oldest dedup cache entries because remote erasure provenance is
            // persisted independently in the non-evicting sharded erasure manifest.
            let drop_count = (index.entries.len() / 4).max(1);
            index.entries.drain(0..drop_count);
        }
    }
}

fn has_json_extension(file_name: &str) -> bool {
    Path::new(file_name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

const fn is_rejected_payload_status(status: Option<u16>) -> bool {
    matches!(status, Some(400 | 413 | 422))
}

fn parse_valid_event(bytes: &[u8], file_name: &str) -> Option<OutboxEvent> {
    let event: OutboxEvent = serde_json::from_slice(bytes).ok()?;
    if event.version != 1 {
        return None;
    }
    if format!("{}.json", event.id) != file_name {
        return None;
    }
    if event.idempotency_key.trim().is_empty() || event.document_id.trim().is_empty() {
        return None;
    }
    Some(event)
}

fn scope_outbox_dir(scope: &ExecutionContextScope) -> String {
    format!("scopes/{}/outbox", scope_dir_key(scope))
}

fn outbox_events_dir(scope: &ExecutionContextScope) -> String {
    format!("{}/events", scope_outbox_dir(scope))
}

fn outbox_quarantine_dir(scope: &ExecutionContextScope) -> String {
    format!("{}/quarantine", scope_outbox_dir(scope))
}

fn outbox_sequence_path(scope: &ExecutionContextScope) -> String {
    format!("{}/sequence.json", scope_outbox_dir(scope))
}

fn outbox_acknowledged_path(scope: &ExecutionContextScope) -> String {
    format!("{}/acknowledged.json", scope_outbox_dir(scope))
}

/// Format milliseconds since Unix epoch as a UTC RFC-3339 timestamp without external chrono deps.
pub fn format_unix_ms_rfc3339_utc(unix_ms: u64) -> String {
    let total_secs = unix_ms / 1_000;
    let millis = unix_ms % 1_000;
    let days = total_secs / 86_400;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Howard Hinnant's civil-from-days algorithm for non-negative Unix day counts (`1970-01-01+`).
fn civil_from_days(unix_days: u64) -> (u64, u64, u64) {
    let shifted = unix_days.saturating_add(719_468);
    let era = shifted / 146_097;
    let day_of_era = shifted % 146_097;
    let year_of_era = (day_of_era
        .saturating_sub(day_of_era / 1_460)
        .saturating_add(day_of_era / 36_524)
        .saturating_sub(day_of_era / 146_096))
        / 365;
    let year = year_of_era.saturating_add(era.saturating_mul(400));
    let day_of_year = day_of_era.saturating_sub(
        year_of_era
            .saturating_mul(365)
            .saturating_add(year_of_era / 4)
            .saturating_sub(year_of_era / 100),
    );
    let month_prime = day_of_year.saturating_mul(5).saturating_add(2) / 153;
    let day = day_of_year
        .saturating_sub(month_prime.saturating_mul(153).saturating_add(2) / 5)
        .saturating_add(1);
    let month = if month_prime < 10 {
        month_prime.saturating_add(3)
    } else {
        month_prime.saturating_sub(9)
    };
    let adjusted_year = if month <= 2 {
        year.saturating_add(1)
    } else {
        year
    };
    (adjusted_year, month, day)
}
