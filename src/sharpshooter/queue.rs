//! Confined, atomic, bounded per-session delta queue for Sharpshooter memory.
//!
//! Each admitted [`DecisionDelta`] is persisted as an individual private JSON file under
//! `scopes/<scope_dir>/queue/<sanitized_session_id>/<ts_padded>-<seq>.json` using
//! [`ConfinedMemoryStore`] (`ConfinedRoot` + `oms_platform_user::private::replace_file`).

use std::{
    collections::BTreeSet,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use oms_contracts::ExecutionContextScope;
use oms_platform_fs_safe::EntryKind;

use crate::{
    error::MemoryExtError,
    placement::scope_dir_key,
    sharpshooter::types::{
        DecisionDelta, SHARPSHOOTER_MAX_DELTA_BYTES, SHARPSHOOTER_MAX_DELTAS_PER_SESSION,
        SHARPSHOOTER_MAX_QUEUE_DELTAS_PER_SCOPE,
    },
    storage::ConfinedMemoryStore,
};

/// Maximum length in bytes for a sanitized session directory name.
const MAX_SESSION_DIR_BYTES: usize = 96;

/// Opaque consume handle referencing one queued delta file inside a scope's queue.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueuedDeltaToken {
    /// Sanitized session subdirectory name.
    pub session_dir: String,
    /// Delta JSON filename within `session_dir`.
    pub file_name: String,
}

/// One queued [`DecisionDelta`] paired with its consume token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedDelta {
    /// Parsed decision delta payload.
    pub delta: DecisionDelta,
    /// Consume handle used to remove this delta once consolidation commits.
    pub token: QueuedDeltaToken,
}

/// All queued deltas for a single session, ordered oldest-first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionDeltaGroup {
    /// Sanitized session directory identifier.
    pub session_id: String,
    /// Chronologically ordered deltas for this session.
    pub deltas: Vec<QueuedDelta>,
}

/// Bounded file-per-delta queue backed by [`ConfinedMemoryStore`] (`ConfinedRoot` +
/// `oms_platform_user::private::replace_file`).
#[derive(Debug, Clone)]
pub struct DecisionDeltaQueue {
    store: Arc<ConfinedMemoryStore>,
    max_deltas_per_scope: usize,
    max_deltas_per_session: usize,
    sequence: Arc<AtomicU64>,
}

impl DecisionDeltaQueue {
    /// Open a standalone [`DecisionDeltaQueue`] rooted at `root_dir`.
    pub fn open(
        root_dir: impl AsRef<Path>,
        max_deltas_per_scope: usize,
        max_deltas_per_session: usize,
    ) -> Result<Self, MemoryExtError> {
        let store = Arc::new(ConfinedMemoryStore::open(root_dir)?);
        Ok(Self::from_store(
            store,
            max_deltas_per_scope,
            max_deltas_per_session,
        ))
    }

    /// Construct a [`DecisionDeltaQueue`] sharing an existing [`ConfinedMemoryStore`].
    pub fn from_store(
        store: Arc<ConfinedMemoryStore>,
        max_deltas_per_scope: usize,
        max_deltas_per_session: usize,
    ) -> Self {
        Self {
            store,
            max_deltas_per_scope: max_deltas_per_scope
                .clamp(1, SHARPSHOOTER_MAX_QUEUE_DELTAS_PER_SCOPE),
            max_deltas_per_session: max_deltas_per_session
                .clamp(1, SHARPSHOOTER_MAX_DELTAS_PER_SESSION),
            sequence: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Persist `delta` atomically into `scope`'s confined queue, enforcing per-scope,
    /// per-session, and per-file byte limits fail-closed.
    pub fn enqueue(
        &self,
        scope: &ExecutionContextScope,
        delta: &DecisionDelta,
    ) -> Result<QueuedDeltaToken, MemoryExtError> {
        if delta.version != 1 {
            return Err(MemoryExtError::InvalidArgument(format!(
                "unsupported decision delta version {}",
                delta.version
            )));
        }
        if delta.statement.trim().is_empty() {
            return Err(MemoryExtError::InvalidArgument(
                "decision delta statement must not be empty".to_owned(),
            ));
        }

        let encoded = serde_json::to_vec(delta)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        if encoded.len() > SHARPSHOOTER_MAX_DELTA_BYTES {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "decision delta size {} exceeds maximum {SHARPSHOOTER_MAX_DELTA_BYTES} bytes",
                encoded.len()
            )));
        }

        let current_depth = self.depth(scope)?;
        if current_depth >= self.max_deltas_per_scope {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "sharpshooter delta queue full ({current_depth} >= {} deltas)",
                self.max_deltas_per_scope
            )));
        }

        let session_dir = sanitize_session_id(&delta.session_id);
        let session_rel_dir = format!("{}/{session_dir}", scope_queue_dir(scope));
        let existing_in_session = self.store.list_dir_bounded(
            &session_rel_dir,
            self.max_deltas_per_session.saturating_add(1),
        )?;
        let session_file_count = existing_in_session
            .iter()
            .filter(|entry| entry.kind == EntryKind::File && has_json_extension(&entry.name))
            .count();
        if session_file_count >= self.max_deltas_per_session {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "session `{session_dir}` delta queue full ({session_file_count} >= {} deltas)",
                self.max_deltas_per_session
            )));
        }

        let seq = self.sequence.fetch_add(1, Ordering::Relaxed);
        let file_name = format!("{:016x}-{seq:08x}.json", delta.timestamp_ms);
        let rel = format!("{session_rel_dir}/{file_name}");
        self.store.write_private_atomic(&rel, &encoded)?;

        Ok(QueuedDeltaToken {
            session_dir,
            file_name,
        })
    }

    /// List all valid queued deltas for `scope` grouped by session.
    ///
    /// Sessions are ordered by their oldest queued delta and deltas are ordered oldest-first
    /// within each session. Corrupt or torn entries are skipped safely without wedging the queue.
    pub fn list_grouped(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<SessionDeltaGroup>, MemoryExtError> {
        let queue_dir = scope_queue_dir(scope);
        let session_entries = self
            .store
            .list_dir_bounded(&queue_dir, self.max_deltas_per_scope.saturating_add(1))?;

        let mut groups = Vec::new();
        for session_entry in session_entries {
            if session_entry.kind != EntryKind::Directory
                || !is_valid_session_dir_name(&session_entry.name)
            {
                continue;
            }
            let session_rel_dir = format!("{queue_dir}/{}", session_entry.name);
            let files = self.store.list_dir_bounded(
                &session_rel_dir,
                self.max_deltas_per_session.saturating_add(1),
            )?;

            let mut deltas = Vec::new();
            for file_entry in files {
                if file_entry.kind != EntryKind::File || !has_json_extension(&file_entry.name) {
                    continue;
                }
                let rel = format!("{session_rel_dir}/{}", file_entry.name);
                if let Ok(Some(bytes)) = self.store.read_bounded(&rel, SHARPSHOOTER_MAX_DELTA_BYTES)
                {
                    if let Ok(parsed) = serde_json::from_slice::<DecisionDelta>(&bytes) {
                        if parsed.version == 1 && !parsed.statement.trim().is_empty() {
                            deltas.push(QueuedDelta {
                                delta: parsed,
                                token: QueuedDeltaToken {
                                    session_dir: session_entry.name.clone(),
                                    file_name: file_entry.name,
                                },
                            });
                        }
                    }
                }
            }

            if !deltas.is_empty() {
                deltas.sort_by(|left, right| {
                    left.delta
                        .timestamp_ms
                        .cmp(&right.delta.timestamp_ms)
                        .then_with(|| left.token.file_name.cmp(&right.token.file_name))
                });
                groups.push(SessionDeltaGroup {
                    session_id: session_entry.name,
                    deltas,
                });
            }
        }

        groups.sort_by(|left, right| {
            let left_ts = left
                .deltas
                .first()
                .map_or(u64::MAX, |item| item.delta.timestamp_ms);
            let right_ts = right
                .deltas
                .first()
                .map_or(u64::MAX, |item| item.delta.timestamp_ms);
            left_ts
                .cmp(&right_ts)
                .then_with(|| left.session_id.cmp(&right.session_id))
        });
        Ok(groups)
    }

    /// Count total valid queued deltas across all sessions for `scope`.
    pub fn depth(&self, scope: &ExecutionContextScope) -> Result<usize, MemoryExtError> {
        let queue_dir = scope_queue_dir(scope);
        let session_entries = self
            .store
            .list_dir_bounded(&queue_dir, self.max_deltas_per_scope.saturating_add(1))?;
        let mut total = 0usize;
        for session_entry in session_entries {
            if session_entry.kind != EntryKind::Directory
                || !is_valid_session_dir_name(&session_entry.name)
            {
                continue;
            }
            let session_rel_dir = format!("{queue_dir}/{}", session_entry.name);
            let files = self.store.list_dir_bounded(
                &session_rel_dir,
                self.max_deltas_per_session.saturating_add(1),
            )?;
            let count = files
                .iter()
                .filter(|entry| entry.kind == EntryKind::File && has_json_extension(&entry.name))
                .count();
            total = total.saturating_add(count);
        }
        Ok(total)
    }

    /// Remove consumed delta files and prune any session directories that become empty.
    pub fn consume(
        &self,
        scope: &ExecutionContextScope,
        tokens: &[QueuedDeltaToken],
    ) -> Result<usize, MemoryExtError> {
        let queue_dir = scope_queue_dir(scope);
        let mut touched_sessions = BTreeSet::new();
        let mut removed = 0usize;

        for token in tokens {
            if !is_valid_session_dir_name(&token.session_dir)
                || !has_json_extension(&token.file_name)
            {
                continue;
            }
            let rel = format!("{queue_dir}/{}/{}", token.session_dir, token.file_name);
            if self.store.remove_file(&rel)? {
                removed = removed.saturating_add(1);
            }
            touched_sessions.insert(token.session_dir.clone());
        }

        for session_dir in touched_sessions {
            let session_rel_dir = format!("{queue_dir}/{session_dir}");
            let remaining = self.store.list_dir_bounded(&session_rel_dir, 1)?;
            if remaining.is_empty() {
                let _pruned = self.store.remove_empty_dir(&session_rel_dir)?;
            }
        }
        Ok(removed)
    }

    /// Hard-erase every queued delta file and session directory for `scope`.
    pub fn erase_scope(&self, scope: &ExecutionContextScope) -> Result<usize, MemoryExtError> {
        self.store.erase_directory_tree(
            &scope_queue_dir(scope),
            self.max_deltas_per_scope.saturating_add(64),
        )
    }
}

/// Sanitize a session identifier into a safe directory component (`[A-Za-z0-9_-]`).
pub fn sanitize_session_id(session_id: &str) -> String {
    let mut out = String::with_capacity(session_id.len().min(MAX_SESSION_DIR_BYTES));
    let mut prev_dash = false;
    for ch in session_id.trim().chars() {
        let mapped = if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            prev_dash = ch == '-';
            Some(ch)
        } else if !prev_dash && !out.is_empty() {
            prev_dash = true;
            Some('-')
        } else {
            None
        };
        if let Some(accepted) = mapped {
            if out.len() >= MAX_SESSION_DIR_BYTES {
                break;
            }
            out.push(accepted);
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "session".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn has_json_extension(file_name: &str) -> bool {
    Path::new(file_name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

fn is_valid_session_dir_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SESSION_DIR_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

fn scope_queue_dir(scope: &ExecutionContextScope) -> String {
    format!("scopes/{}/queue", scope_dir_key(scope))
}
