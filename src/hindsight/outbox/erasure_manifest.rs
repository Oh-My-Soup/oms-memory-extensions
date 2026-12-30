//! Sharded, append-only durable remote-document erasure manifest for Hindsight outbox.
//!
//! Security and durability invariants:
//! - Stored strictly outside `scopes/<scope>/` (under `erasure_manifests/<scope>/`) so wiping
//!   local plaintext during `delete_scope` NEVER deletes unconfirmed remote deletion provenance.
//! - Contains ONLY opaque `(bank_id, document_id)` identifiers, never user plaintext or secrets.
//! - NEVER evicts entries: reaching the configured shard ceiling fails closed with
//!   [`MemoryExtError::CapacityExceeded`] BEFORE any remote delivery occurs.
//! - Entries and shard files are pruned ONLY after confirmed remote deletion (`delete_document`
//!   or `delete_bank`).

use std::collections::BTreeSet;

use oms_contracts::ExecutionContextScope;
use oms_platform_fs_safe::EntryKind;
use serde::{Deserialize, Serialize};

use super::TrackedRemoteDocument;
use crate::{error::MemoryExtError, placement::scope_dir_key, storage::ConfinedMemoryStore};

/// Maximum remote document records persisted in a single erasure-manifest shard file.
pub const ERASURE_MANIFEST_SHARD_ENTRIES: usize = 512;

/// Maximum number of erasure-manifest shard files permitted per scope during normal retention.
///
/// At 512 entries per shard this tracks up to 131,072 delivered remote documents per scope without
/// ever evicting erasure provenance; reaching the ceiling fails closed before delivery.
pub const MAX_ERASURE_MANIFEST_SHARDS: usize = 256;

/// Hard maximum remote document entries permitted per scope under default manifest bounds.
pub const MAX_ERASURE_MANIFEST_ENTRIES_PER_SCOPE: usize =
    ERASURE_MANIFEST_SHARD_ENTRIES.saturating_mul(MAX_ERASURE_MANIFEST_SHARDS);

/// Hard serialized byte cap for a single erasure-manifest shard file (512 KiB).
const MAX_ERASURE_SHARD_BYTES: usize = 512 * 1024;

/// Additional overflow shards permitted exclusively while `delete_scope` absorbs any remaining
/// pending/legacy outbox records right at the normal retention ceiling.
const ERASURE_MIGRATION_EXTRA_SHARDS: usize = 4;

/// Base byte overhead of `{"version":1,"entries":[]}`.
const SHARD_JSON_BASE_BYTES: usize = 32;

const SHARD_PREFIX: &str = "shard-";
const SHARD_SUFFIX: &str = ".json";

/// Bounded shard configuration for [`RemoteErasureManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ErasureManifestLimits {
    pub(crate) shard_entries: usize,
    pub(crate) max_shards: usize,
}

impl Default for ErasureManifestLimits {
    fn default() -> Self {
        Self {
            shard_entries: ERASURE_MANIFEST_SHARD_ENTRIES,
            max_shards: MAX_ERASURE_MANIFEST_SHARDS,
        }
    }
}

impl ErasureManifestLimits {
    pub(crate) fn normalized(shard_entries: usize, max_shards: usize) -> Self {
        Self {
            shard_entries: shard_entries.clamp(1, ERASURE_MANIFEST_SHARD_ENTRIES),
            max_shards: max_shards.clamp(1, MAX_ERASURE_MANIFEST_SHARDS),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ErasureManifestShard {
    version: u8,
    entries: Vec<TrackedRemoteDocument>,
}

impl ErasureManifestShard {
    const fn empty() -> Self {
        Self {
            version: 1,
            entries: Vec::new(),
        }
    }
}

/// Sharded append-only durable inventory of remote `(bank_id, document_id)` pairs awaiting
/// eventual confirmed deletion on `delete_scope`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RemoteErasureManifest<'store> {
    store: &'store ConfinedMemoryStore,
    limits: ErasureManifestLimits,
}

impl<'store> RemoteErasureManifest<'store> {
    pub(crate) const fn with_limits(
        store: &'store ConfinedMemoryStore,
        limits: ErasureManifestLimits,
    ) -> Self {
        Self { store, limits }
    }

    /// Fail closed BEFORE enqueueing if adding `additional_entries` would exceed remaining shard
    /// entry slots in `scope`.
    pub(crate) fn ensure_entry_capacity(
        &self,
        scope: &ExecutionContextScope,
        additional_entries: usize,
    ) -> Result<(), MemoryExtError> {
        if additional_entries == 0 {
            return Ok(());
        }
        let shards = self.list_indexed_shards(scope, self.limits.max_shards)?;
        if shards.len() > self.limits.max_shards {
            return Err(capacity_exceeded_error(
                self.limits.max_shards,
                self.limits.shard_entries,
            ));
        }

        let tail_free = match shards.last() {
            Some((_, tail_name)) => {
                let tail = self.load_shard_file(scope, tail_name)?;
                self.limits.shard_entries.saturating_sub(tail.entries.len())
            }
            None => 0,
        };
        let empty_shards = self.limits.max_shards.saturating_sub(shards.len());
        let total_remaining =
            tail_free.saturating_add(empty_shards.saturating_mul(self.limits.shard_entries));
        if additional_entries > total_remaining {
            return Err(capacity_exceeded_error(
                self.limits.max_shards,
                self.limits.shard_entries,
            ));
        }
        Ok(())
    }

    /// Fail closed BEFORE sending `retain_batch` if `docs` cannot fit inside the remaining
    /// erasure-manifest shards (accounting for both entry count and per-shard byte caps).
    pub(crate) fn ensure_capacity_for_docs(
        &self,
        scope: &ExecutionContextScope,
        docs: &[TrackedRemoteDocument],
    ) -> Result<(), MemoryExtError> {
        let _plan = self.plan_append(scope, docs, self.limits.max_shards)?;
        Ok(())
    }

    /// Append `docs` to the durable erasure manifest for `scope`, never evicting prior entries
    /// and failing closed before writing if capacity would be exceeded.
    pub(crate) fn append_documents(
        &self,
        scope: &ExecutionContextScope,
        docs: &[TrackedRemoteDocument],
    ) -> Result<(), MemoryExtError> {
        let planned = self.plan_append(scope, docs, self.limits.max_shards)?;
        self.commit_planned_shards(scope, &planned)
    }

    /// Absorb any remote documents from local outbox / legacy manifests that are not already
    /// tracked in the sharded erasure manifest, using a small migration headroom so `delete_scope`
    /// can always persist pending outbox entries even when retention reached capacity.
    pub(crate) fn absorb_missing_for_erasure(
        &self,
        scope: &ExecutionContextScope,
        candidates: &[TrackedRemoteDocument],
    ) -> Result<(), MemoryExtError> {
        if candidates.is_empty() {
            return Ok(());
        }
        let existing: BTreeSet<TrackedRemoteDocument> =
            self.list_all_documents(scope)?.into_iter().collect();
        let missing: Vec<TrackedRemoteDocument> = candidates
            .iter()
            .filter(|doc| !existing.contains(*doc))
            .cloned()
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let max_shards = self
            .limits
            .max_shards
            .saturating_add(ERASURE_MIGRATION_EXTRA_SHARDS);
        let planned = self.plan_append(scope, &missing, max_shards)?;
        self.commit_planned_shards(scope, &planned)
    }

    /// Return all deduplicated remote documents tracked across every shard in `scope`.
    pub(crate) fn list_all_documents(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<TrackedRemoteDocument>, MemoryExtError> {
        let mut docs = BTreeSet::new();
        for shard_name in self.list_shard_names(scope)? {
            for doc in self.read_shard(scope, &shard_name)? {
                docs.insert(doc);
            }
        }
        Ok(docs.into_iter().collect())
    }

    /// Return shard file names for `scope` sorted in ascending shard-index order.
    pub(crate) fn list_shard_names(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<String>, MemoryExtError> {
        let max_allowed = self
            .limits
            .max_shards
            .saturating_add(ERASURE_MIGRATION_EXTRA_SHARDS);
        let indexed = self.list_indexed_shards(scope, max_allowed)?;
        Ok(indexed.into_iter().map(|(_, name)| name).collect())
    }

    /// Read and validate all entries in `shard_name` for `scope`.
    pub(crate) fn read_shard(
        &self,
        scope: &ExecutionContextScope,
        shard_name: &str,
    ) -> Result<Vec<TrackedRemoteDocument>, MemoryExtError> {
        Ok(self.load_shard_file(scope, shard_name)?.entries)
    }

    /// Persist `remaining` entries back into `shard_name`, or zero-overwrite and remove the shard
    /// file once `remaining` is empty (i.e. all entries in the shard are confirmed deleted).
    pub(crate) fn rewrite_or_remove_shard(
        &self,
        scope: &ExecutionContextScope,
        shard_name: &str,
        remaining: &[TrackedRemoteDocument],
    ) -> Result<(), MemoryExtError> {
        let rel = shard_rel_path(scope, shard_name);
        if remaining.is_empty() {
            let _removed = self.store.overwrite_and_remove_file(&rel)?;
            return Ok(());
        }
        let shard = ErasureManifestShard {
            version: 1,
            entries: remaining.to_vec(),
        };
        let encoded = encode_bounded_shard(&shard, shard_name)?;
        self.store.write_private_atomic(&rel, &encoded)
    }

    /// Prune entries belonging to `deleted_bank_id` across every shard AFTER `delete_bank` has
    /// succeeded remotely, leaving entries from any other bank intact.
    pub(crate) fn remove_bank_entries_after_confirmed_bank_delete(
        &self,
        scope: &ExecutionContextScope,
        deleted_bank_id: &str,
    ) -> Result<(), MemoryExtError> {
        for shard_name in self.list_shard_names(scope)? {
            let entries = self.read_shard(scope, &shard_name)?;
            let remaining: Vec<TrackedRemoteDocument> = entries
                .into_iter()
                .filter(|doc| doc.bank_id != deleted_bank_id)
                .collect();
            self.rewrite_or_remove_shard(scope, &shard_name, &remaining)?;
        }
        self.cleanup_empty_dir(scope)
    }

    /// Remove the empty scope erasure-manifest directory once every shard has been confirmed and
    /// removed.
    pub(crate) fn cleanup_empty_dir(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<(), MemoryExtError> {
        let dir = scope_erasure_manifest_dir(scope);
        let entries = self.store.list_dir_bounded(&dir, 2)?;
        if entries.is_empty() {
            let _removed = self.store.remove_empty_dir(&dir)?;
        }
        Ok(())
    }

    fn plan_append(
        &self,
        scope: &ExecutionContextScope,
        docs: &[TrackedRemoteDocument],
        max_shards: usize,
    ) -> Result<Vec<(String, ErasureManifestShard)>, MemoryExtError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let mut deduped = Vec::with_capacity(docs.len());
        let mut batch_seen = BTreeSet::new();
        for doc in docs {
            if doc.bank_id.trim().is_empty() || doc.document_id.trim().is_empty() {
                return Err(MemoryExtError::InvalidArgument(
                    "erasure manifest entries require non-empty bank_id and document_id".to_owned(),
                ));
            }
            if batch_seen.insert(doc.clone()) {
                deduped.push(doc.clone());
            }
        }

        let existing_shards = self.list_indexed_shards(scope, max_shards)?;
        if existing_shards.len() > max_shards {
            return Err(capacity_exceeded_error(
                max_shards,
                self.limits.shard_entries,
            ));
        }

        let mut shards_used = existing_shards.len();
        let (mut current_index, mut current_shard, mut current_bytes) =
            if let Some((tail_index, tail_name)) = existing_shards.last() {
                let shard = self.load_shard_file(scope, tail_name)?;
                let byte_len = encode_bounded_shard(&shard, tail_name)?.len();
                (*tail_index, shard, byte_len)
            } else {
                shards_used = 1;
                (0_u64, ErasureManifestShard::empty(), SHARD_JSON_BASE_BYTES)
            };

        let mut current_dirty = false;
        let mut dirty_shards: Vec<(String, ErasureManifestShard)> = Vec::new();

        for doc in deduped {
            if current_shard.entries.contains(&doc) {
                continue;
            }
            let doc_bytes = serde_json::to_vec(&doc)
                .map_err(|err| MemoryExtError::Serialization(err.to_string()))?
                .len()
                .saturating_add(1);
            if SHARD_JSON_BASE_BYTES.saturating_add(doc_bytes) > MAX_ERASURE_SHARD_BYTES {
                return Err(MemoryExtError::CapacityExceeded(format!(
                    "single erasure manifest entry exceeds max shard size {MAX_ERASURE_SHARD_BYTES} bytes"
                )));
            }

            let exceeds_entries = current_shard.entries.len() >= self.limits.shard_entries;
            let exceeds_bytes = current_bytes.saturating_add(doc_bytes) > MAX_ERASURE_SHARD_BYTES;
            if exceeds_entries || exceeds_bytes {
                if current_dirty {
                    dirty_shards.push((shard_file_name(current_index), current_shard));
                }
                if shards_used >= max_shards {
                    return Err(capacity_exceeded_error(
                        max_shards,
                        self.limits.shard_entries,
                    ));
                }
                current_index = current_index.checked_add(1).ok_or_else(|| {
                    MemoryExtError::CapacityExceeded("erasure manifest shard index overflow".into())
                })?;
                shards_used = shards_used.saturating_add(1);
                current_shard = ErasureManifestShard::empty();
                current_bytes = SHARD_JSON_BASE_BYTES;
            }

            current_shard.entries.push(doc);
            current_bytes = current_bytes.saturating_add(doc_bytes);
            current_dirty = true;
        }

        if current_dirty {
            dirty_shards.push((shard_file_name(current_index), current_shard));
        }

        // Verify exact serialized bounds BEFORE writing any shard to disk.
        for (name, shard) in &dirty_shards {
            let _encoded = encode_bounded_shard(shard, name)?;
        }
        Ok(dirty_shards)
    }

    fn commit_planned_shards(
        &self,
        scope: &ExecutionContextScope,
        planned: &[(String, ErasureManifestShard)],
    ) -> Result<(), MemoryExtError> {
        for (name, shard) in planned {
            let encoded = encode_bounded_shard(shard, name)?;
            let rel = shard_rel_path(scope, name);
            self.store.write_private_atomic(&rel, &encoded)?;
        }
        Ok(())
    }

    fn list_indexed_shards(
        &self,
        scope: &ExecutionContextScope,
        max_shards: usize,
    ) -> Result<Vec<(u64, String)>, MemoryExtError> {
        let dir = scope_erasure_manifest_dir(scope);
        let limit = max_shards.saturating_add(8);
        let entries = self.store.list_dir_bounded(&dir, limit)?;
        if entries.len() >= limit {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "erasure manifest directory `{dir}` exceeded bounded entry scan limit ({limit})"
            )));
        }
        let mut shards = Vec::new();
        for entry in entries {
            match entry.kind {
                EntryKind::Symlink => {
                    return Err(MemoryExtError::SymlinkBlocked {
                        path: format!("{dir}/{}", entry.name),
                    });
                }
                EntryKind::File => {
                    if let Some(index) = parse_shard_index(&entry.name) {
                        shards.push((index, entry.name));
                    }
                }
                EntryKind::Directory | EntryKind::Other => {}
            }
        }
        shards.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
        Ok(shards)
    }

    fn load_shard_file(
        &self,
        scope: &ExecutionContextScope,
        shard_name: &str,
    ) -> Result<ErasureManifestShard, MemoryExtError> {
        let rel = shard_rel_path(scope, shard_name);
        let Some(bytes) = self.store.read_bounded(&rel, MAX_ERASURE_SHARD_BYTES)? else {
            return Err(MemoryExtError::NotFound(format!(
                "erasure manifest shard `{shard_name}` not found"
            )));
        };
        let shard: ErasureManifestShard = serde_json::from_slice(&bytes)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        if shard.version != 1 {
            return Err(MemoryExtError::Serialization(format!(
                "unsupported erasure manifest shard `{shard_name}` version {}",
                shard.version
            )));
        }
        Ok(shard)
    }
}

fn encode_bounded_shard(
    shard: &ErasureManifestShard,
    shard_name: &str,
) -> Result<Vec<u8>, MemoryExtError> {
    let encoded =
        serde_json::to_vec(shard).map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
    if encoded.len() > MAX_ERASURE_SHARD_BYTES {
        return Err(MemoryExtError::CapacityExceeded(format!(
            "erasure manifest shard `{shard_name}` ({} bytes) exceeds max {MAX_ERASURE_SHARD_BYTES} bytes",
            encoded.len()
        )));
    }
    Ok(encoded)
}

fn capacity_exceeded_error(max_shards: usize, shard_entries: usize) -> MemoryExtError {
    MemoryExtError::CapacityExceeded(format!(
        "remote erasure manifest capacity reached ({max_shards} shards x {shard_entries} entries); run delete_scope before retaining additional documents"
    ))
}

fn scope_erasure_manifest_dir(scope: &ExecutionContextScope) -> String {
    format!("erasure_manifests/{}", scope_dir_key(scope))
}

fn shard_rel_path(scope: &ExecutionContextScope, shard_name: &str) -> String {
    format!("{}/{shard_name}", scope_erasure_manifest_dir(scope))
}

fn shard_file_name(index: u64) -> String {
    format!("{SHARD_PREFIX}{index:08}{SHARD_SUFFIX}")
}

fn parse_shard_index(file_name: &str) -> Option<u64> {
    let middle = file_name
        .strip_prefix(SHARD_PREFIX)?
        .strip_suffix(SHARD_SUFFIX)?;
    if middle.is_empty() || !middle.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    middle.parse::<u64>().ok()
}
