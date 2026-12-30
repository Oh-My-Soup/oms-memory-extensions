//! Durable remote hard-erasure orchestration for [`super::HindsightMemorySystem`].
//!
//! Coordinates monotonic erasure tombstones, sharded append-only remote-document manifests
//! (`erasure_manifests/<scope>/`), local plaintext wiping (`scopes/<scope>/`), and checkpointed
//! remote `DELETE` execution so transient upstream errors or large (`> 4,096`) document histories
//! never orphan remote documents or project mental models.

use std::collections::BTreeSet;

use oms_contracts::ExecutionContextScope;
use oms_sdk::SdkError;
use serde::{Deserialize, Serialize};

use super::HindsightMemorySystem;
use crate::{
    error::MemoryExtError,
    hindsight::{
        bank::{BankScope, ResolvedBankTarget},
        outbox::TrackedRemoteDocument,
    },
    placement::scope_dir_key,
};

/// Maximum serialized size of a durable pending-remote-erasure metadata file (1 MiB).
const MAX_PENDING_REMOTE_ERASURE_BYTES: usize = 1024 * 1024;

/// Checkpoint remaining entries within a shard after every `N` confirmed remote document deletes
/// (in addition to always checkpointing immediately on error and removing completed shards).
const SHARD_DELETE_CHECKPOINT_INTERVAL: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct PendingMentalModelDeletion {
    bank_id: String,
    mental_model_id: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PendingRemoteErasure {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    delete_bank: Option<String>,
    /// Legacy inline document queue migrated into sharded `erasure_manifests/` on load.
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

impl HindsightMemorySystem {
    pub(super) async fn execute_delete_scope(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<(), SdkError> {
        let now_ms = self.clock.now_unix_ms();
        let target = self.resolve_bank_target(scope).map_err(SdkError::from)?;

        // 1. Record monotonic erasure tombstone FIRST so late retains cannot resurrect data.
        self.store
            .record_scope_erasure(scope, now_ms)
            .map_err(SdkError::from)?;

        // 2. Durably absorb all pending/acknowledged/legacy remote document IDs into the sharded
        //    erasure manifest (outside `scopes/<scope>/`) and persist bank/mental-model deletions
        //    BEFORE wiping local scope state.
        let mut pending = self
            .prepare_pending_remote_erasure(scope, &target)
            .map_err(SdkError::from)?;

        // 3. Wipe in-memory caches and ALL local scope plaintext (`scopes/<scope>/`: outbox +
        //    contribution blobs). Unconfirmed remote provenance in `erasure_manifests/<scope>/`
        //    is deliberately preserved until remote DELETE succeeds.
        self.clear_caches_for_scope(scope, &target.bank_id)
            .map_err(SdkError::from)?;
        let _erased_outbox = self.outbox().erase_scope(scope).map_err(SdkError::from)?;
        let scope_dir = format!("scopes/{}", scope_dir_key(scope));
        let _erased_files = self
            .store
            .erase_directory_tree(&scope_dir, 2_048)
            .map_err(SdkError::from)?;

        let outbox = self.outbox();
        let manifest = outbox.erasure_manifest();

        // 4. Execute remote DELETE calls via strictly DNS-pinned HindsightClient, pruning each
        //    confirmed bank, document shard, and mental model only after upstream confirms.
        if let Some(bank_id) = pending.delete_bank.clone() {
            let _deleted = self
                .client
                .delete_bank(&bank_id)
                .await
                .map_err(SdkError::from)?;
            pending.delete_bank = None;
            pending.mental_models.retain(|mm| mm.bank_id != bank_id);
            manifest
                .remove_bank_entries_after_confirmed_bank_delete(scope, &bank_id)
                .map_err(SdkError::from)?;
            self.save_or_clear_pending_remote_erasure(scope, &pending)
                .map_err(SdkError::from)?;
        }

        let mut confirmed_deleted: BTreeSet<TrackedRemoteDocument> = BTreeSet::new();
        for shard_name in manifest.list_shard_names(scope).map_err(SdkError::from)? {
            let docs = manifest
                .read_shard(scope, &shard_name)
                .map_err(SdkError::from)?;
            let mut since_checkpoint = 0usize;

            for (idx, doc) in docs.iter().enumerate() {
                if confirmed_deleted.contains(doc) {
                    continue;
                }
                match self
                    .client
                    .delete_document(&doc.bank_id, &doc.document_id)
                    .await
                {
                    Ok(_deleted) => {
                        confirmed_deleted.insert(doc.clone());
                        since_checkpoint = since_checkpoint.saturating_add(1);
                        if since_checkpoint >= SHARD_DELETE_CHECKPOINT_INTERVAL {
                            let remaining: Vec<TrackedRemoteDocument> = docs
                                .get(idx.saturating_add(1)..)
                                .unwrap_or_default()
                                .iter()
                                .filter(|entry| !confirmed_deleted.contains(*entry))
                                .cloned()
                                .collect();
                            manifest
                                .rewrite_or_remove_shard(scope, &shard_name, &remaining)
                                .map_err(SdkError::from)?;
                            since_checkpoint = 0;
                        }
                    }
                    Err(err) => {
                        // Checkpoint immediately before surfacing transient failure so retry
                        // resumes at this exact unconfirmed document without re-deleting prior ones.
                        let remaining: Vec<TrackedRemoteDocument> = docs
                            .get(idx..)
                            .unwrap_or_default()
                            .iter()
                            .filter(|entry| !confirmed_deleted.contains(*entry))
                            .cloned()
                            .collect();
                        manifest
                            .rewrite_or_remove_shard(scope, &shard_name, &remaining)
                            .map_err(SdkError::from)?;
                        return Err(SdkError::from(err));
                    }
                }
            }

            manifest
                .rewrite_or_remove_shard(scope, &shard_name, &[])
                .map_err(SdkError::from)?;
        }
        manifest.cleanup_empty_dir(scope).map_err(SdkError::from)?;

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
        let outbox = self.outbox();
        let manifest = outbox.erasure_manifest();
        let had_pending = !pending.is_empty() || !manifest.list_shard_names(scope)?.is_empty();
        let has_local_scope_data = self
            .store
            .stat_entry(&format!("scopes/{}", scope_dir_key(scope)))?
            .is_some();
        let delete_whole_bank = self.config.bank_scope == BankScope::PerProject
            && self.config.delete_per_project_bank_on_erase
            && target.project_slug.is_some();

        // Migrate any local outbox (pending + acknowledged) and legacy inline documents into the
        // durable sharded erasure manifest BEFORE wiping `scopes/<scope>/`.
        let mut candidate_docs = outbox.local_outbox_remote_documents(scope)?;
        candidate_docs.extend(std::mem::take(&mut pending.documents));

        if delete_whole_bank {
            if !had_pending || has_local_scope_data {
                pending.delete_bank = Some(target.bank_id.clone());
            }
            // Preserve any cross-bank documents in the sharded manifest so deleting the per-project
            // bank still cleans up any earlier documents retained in a different bank.
            let other_bank_docs: Vec<TrackedRemoteDocument> = candidate_docs
                .into_iter()
                .filter(|doc| doc.bank_id != target.bank_id)
                .collect();
            manifest.absorb_missing_for_erasure(scope, &other_bank_docs)?;
        } else {
            manifest.absorb_missing_for_erasure(scope, &candidate_docs)?;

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

        // Persist bank/mental-model deletion metadata (or clear legacy inline docs file if empty)
        // BEFORE wiping local outbox state.
        self.save_or_clear_pending_remote_erasure(scope, &pending)?;
        Ok(pending)
    }
}

fn pending_remote_erasure_path(scope: &ExecutionContextScope) -> String {
    format!("tombstones/{}.pending_erasure.json", scope_dir_key(scope))
}
