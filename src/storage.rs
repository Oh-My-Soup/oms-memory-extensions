//! Confined, private, atomic filesystem storage primitives shared by memory backends.
//!
//! Every read, stat, directory listing, and file removal traverses an open
//! [`oms_platform_fs_safe::ConfinedRoot`] without following symlinks. Every write verifies
//! ancestor and leaf containment through [`ConfinedRoot`], creates missing directories via
//! [`oms_platform_user::private::create_trusted_dir`], and commits bytes atomically via
//! [`oms_platform_user::private::replace_file`].

use std::{
    fs,
    path::{Path, PathBuf},
};

use oms_contracts::{BlobRef, ExecutionContextScope};
use oms_platform_fs_safe::{
    ConfinedRoot, DirEntryInfo, EntryKind, FsSafeError, is_reserved_metadata_component,
    validate_relative_path,
};
use oms_platform_user::private;
use serde::{Deserialize, Serialize};

use crate::{
    error::MemoryExtError,
    placement::{content_blob_ref, scope_dir_key, scope_key},
};

/// Maximum directory recursion depth permitted during confined scope erasure.
const MAX_ERASE_DEPTH: usize = 8;

/// Maximum byte size permitted for a single erasure tombstone JSON file.
const MAX_TOMBSTONE_BYTES: usize = 4_096;

/// Maximum bytes zero-overwritten before unlinking a file during hard erasure.
const MAX_OVERWRITE_ZERO_BYTES: usize = 256 * 1024;

/// Maximum contribution blob byte size accepted by the confined blob store.
pub const MAX_CONTRIBUTION_BLOB_BYTES: usize = 256 * 1024;

/// Maximum number of contribution blobs retained per scope.
pub const MAX_CONTRIBUTION_BLOBS_PER_SCOPE: usize = 256;

/// Persisted hard-erasure marker for an [`ExecutionContextScope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeErasureTombstone {
    /// Canonical scope key string.
    pub scope_key: String,
    /// Wall-clock timestamp (ms since Unix epoch) at which hard erasure occurred.
    pub erased_at_unix_ms: u64,
}

/// Directory-handle-confined storage root with private atomic writes and hard scope erasure.
#[derive(Debug)]
pub struct ConfinedMemoryStore {
    root_path: PathBuf,
    root: ConfinedRoot,
}

impl ConfinedMemoryStore {
    /// Open (or create) a private confined storage directory at `root_dir`.
    ///
    /// Fails closed if `root_dir` is a symlink, not a directory, or cannot be trusted as
    /// owner-only.
    pub fn open(root_dir: impl AsRef<Path>) -> Result<Self, MemoryExtError> {
        let root_path = root_dir.as_ref().to_path_buf();
        private::create_trusted_dir(&root_path).map_err(|err| {
            MemoryExtError::storage(
                format!("create trusted root `{}`", root_path.display()),
                err.to_string(),
            )
        })?;
        let root = ConfinedRoot::open(&root_path)?;
        Ok(Self { root_path, root })
    }

    /// Borrow the underlying [`ConfinedRoot`].
    pub const fn confined_root(&self) -> &ConfinedRoot {
        &self.root
    }

    /// Borrow the root directory path.
    pub fn root_path(&self) -> &Path {
        &self.root_path
    }

    /// Read a regular file at `rel` strictly beneath the root, failing closed if the file
    /// exceeds `max_bytes` or traverses a symlink.
    ///
    /// Returns `Ok(None)` when the file or an ancestor directory does not exist.
    pub fn read_bounded(
        &self,
        rel: &str,
        max_bytes: usize,
    ) -> Result<Option<Vec<u8>>, MemoryExtError> {
        match self.root.read_file_bounded(rel, max_bytes) {
            Ok(bounded) => {
                if bounded.truncated {
                    return Err(MemoryExtError::CapacityExceeded(format!(
                        "file `{rel}` exceeds maximum size of {max_bytes} bytes"
                    )));
                }
                Ok(Some(bounded.bytes))
            }
            Err(FsSafeError::NotFound { .. }) => Ok(None),
            Err(FsSafeError::SymlinkBlocked { path }) => {
                Err(MemoryExtError::SymlinkBlocked { path })
            }
            Err(other) => Err(MemoryExtError::FsSafe(other)),
        }
    }

    /// Inspect metadata for `rel` without following symlinks. Returns `Ok(None)` when absent.
    pub fn stat_entry(&self, rel: &str) -> Result<Option<DirEntryInfo>, MemoryExtError> {
        match self.root.stat_entry(rel) {
            Ok(info) => Ok(Some(info)),
            Err(FsSafeError::NotFound { .. }) => Ok(None),
            Err(FsSafeError::SymlinkBlocked { path }) => {
                Err(MemoryExtError::SymlinkBlocked { path })
            }
            Err(other) => Err(MemoryExtError::FsSafe(other)),
        }
    }

    /// List up to `max_entries` entries of directory `rel`. Returns empty `Vec` when absent.
    pub fn list_dir_bounded(
        &self,
        rel: &str,
        max_entries: usize,
    ) -> Result<Vec<DirEntryInfo>, MemoryExtError> {
        match self.root.list_dir_page_bounded(rel, max_entries) {
            Ok(page) => Ok(page.entries),
            Err(FsSafeError::NotFound { .. }) => Ok(Vec::new()),
            Err(FsSafeError::SymlinkBlocked { path }) => {
                Err(MemoryExtError::SymlinkBlocked { path })
            }
            Err(other) => Err(MemoryExtError::FsSafe(other)),
        }
    }

    /// Atomically write `content` to a private (`0600` / owner-only) regular file at `rel`.
    ///
    /// Validates `rel` lexically, rejects reserved metadata segments, checks every ancestor
    /// directory and leaf through [`ConfinedRoot`] against symlinks, creates missing parent
    /// directories with [`private::create_trusted_dir`], and commits via [`private::replace_file`].
    pub fn write_private_atomic(&self, rel: &str, content: &[u8]) -> Result<(), MemoryExtError> {
        let components = validate_writable_components(rel)?;
        let (parents, leaf) = split_parent_and_leaf(&components, rel)?;

        let mut cur_rel = String::new();
        let mut cur_abs = self.root_path.clone();
        for dir_name in parents {
            if !cur_rel.is_empty() {
                cur_rel.push('/');
            }
            cur_rel.push_str(dir_name);
            cur_abs.push(dir_name);

            match self.stat_entry(&cur_rel)? {
                Some(info) if info.kind == EntryKind::Directory => {}
                Some(info) if info.kind == EntryKind::Symlink => {
                    return Err(MemoryExtError::SymlinkBlocked { path: cur_rel });
                }
                Some(_) => {
                    return Err(MemoryExtError::storage(
                        format!("verify parent directory `{cur_rel}`"),
                        "path component exists and is not a directory",
                    ));
                }
                None => {
                    private::create_trusted_dir(&cur_abs).map_err(|err| {
                        MemoryExtError::storage(
                            format!("create private directory `{cur_rel}`"),
                            err.to_string(),
                        )
                    })?;
                    let verified = self.stat_entry(&cur_rel)?;
                    if !matches!(
                        verified,
                        Some(DirEntryInfo {
                            kind: EntryKind::Directory,
                            ..
                        })
                    ) {
                        return Err(MemoryExtError::storage(
                            format!("verify created directory `{cur_rel}`"),
                            "created entry is not a regular directory",
                        ));
                    }
                }
            }
        }

        if let Some(existing) = self.stat_entry(rel)? {
            match existing.kind {
                EntryKind::File => {}
                EntryKind::Symlink => {
                    return Err(MemoryExtError::SymlinkBlocked {
                        path: rel.to_owned(),
                    });
                }
                EntryKind::Directory | EntryKind::Other => {
                    return Err(MemoryExtError::storage(
                        format!("verify target file `{rel}`"),
                        "target exists and is not a regular file",
                    ));
                }
            }
        }

        cur_abs.push(leaf);
        private::replace_file(&cur_abs, content).map_err(|err| {
            MemoryExtError::storage(format!("atomic write `{rel}`"), err.to_string())
        })
    }

    /// Remove a regular file at `rel` via [`ConfinedRoot`]. Returns `Ok(false)` if absent.
    pub fn remove_file(&self, rel: &str) -> Result<bool, MemoryExtError> {
        match self.root.remove_file(rel) {
            Ok(()) => Ok(true),
            Err(FsSafeError::NotFound { .. }) => Ok(false),
            Err(FsSafeError::SymlinkBlocked { path }) => {
                Err(MemoryExtError::SymlinkBlocked { path })
            }
            Err(other) => Err(MemoryExtError::FsSafe(other)),
        }
    }

    /// Overwrite a regular file's bytes with zeros and unlink it via [`ConfinedRoot`].
    pub fn overwrite_and_remove_file(&self, rel: &str) -> Result<bool, MemoryExtError> {
        let Some(info) = self.stat_entry(rel)? else {
            return Ok(false);
        };
        match info.kind {
            EntryKind::File => {
                let wipe_len = usize::try_from(info.size_bytes.unwrap_or(0))
                    .unwrap_or(MAX_OVERWRITE_ZERO_BYTES)
                    .min(MAX_OVERWRITE_ZERO_BYTES);
                if wipe_len > 0 {
                    let zeros = vec![0_u8; wipe_len];
                    self.write_private_atomic(rel, &zeros)?;
                }
                self.remove_file(rel)
            }
            EntryKind::Symlink => Err(MemoryExtError::SymlinkBlocked {
                path: rel.to_owned(),
            }),
            EntryKind::Directory | EntryKind::Other => Err(MemoryExtError::storage(
                format!("erase file `{rel}`"),
                "entry is not a regular file",
            )),
        }
    }

    /// Remove an empty regular directory at `rel` after verifying it is not a symlink.
    pub fn remove_empty_dir(&self, rel: &str) -> Result<bool, MemoryExtError> {
        let components = validate_writable_components(rel)?;
        let Some(info) = self.stat_entry(rel)? else {
            return Ok(false);
        };
        match info.kind {
            EntryKind::Directory => {
                let mut abs = self.root_path.clone();
                for segment in &components {
                    abs.push(segment);
                }
                match fs::remove_dir(&abs) {
                    Ok(()) => Ok(true),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
                    Err(err) => Err(MemoryExtError::storage(
                        format!("remove empty directory `{rel}`"),
                        err.to_string(),
                    )),
                }
            }
            EntryKind::Symlink => Err(MemoryExtError::SymlinkBlocked {
                path: rel.to_owned(),
            }),
            EntryKind::File | EntryKind::Other => Err(MemoryExtError::storage(
                format!("remove empty directory `{rel}`"),
                "entry is not a directory",
            )),
        }
    }

    /// Hard-erase every regular file inside `rel_dir` (overwriting bytes before removal) and
    /// remove all emptied subdirectories, returning the number of files erased.
    pub fn erase_directory_tree(
        &self,
        rel_dir: &str,
        max_entries_per_dir: usize,
    ) -> Result<usize, MemoryExtError> {
        self.erase_directory_tree_inner(rel_dir, max_entries_per_dir, 0)
    }

    fn erase_directory_tree_inner(
        &self,
        rel_dir: &str,
        max_entries_per_dir: usize,
        depth: usize,
    ) -> Result<usize, MemoryExtError> {
        if depth > MAX_ERASE_DEPTH {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "directory tree `{rel_dir}` exceeds max erasure depth {MAX_ERASE_DEPTH}"
            )));
        }
        let Some(info) = self.stat_entry(rel_dir)? else {
            return Ok(0);
        };
        match info.kind {
            EntryKind::Directory => {}
            EntryKind::Symlink => {
                return Err(MemoryExtError::SymlinkBlocked {
                    path: rel_dir.to_owned(),
                });
            }
            EntryKind::File | EntryKind::Other => {
                return Err(MemoryExtError::storage(
                    format!("erase directory tree `{rel_dir}`"),
                    "entry is not a directory",
                ));
            }
        }

        let entries = self.list_dir_bounded(rel_dir, max_entries_per_dir)?;
        let mut files_erased = 0usize;
        for entry in entries {
            let child_rel = format!("{rel_dir}/{}", entry.name);
            match entry.kind {
                EntryKind::File => {
                    if self.overwrite_and_remove_file(&child_rel)? {
                        files_erased = files_erased.saturating_add(1);
                    }
                }
                EntryKind::Directory => {
                    let sub_erased = self.erase_directory_tree_inner(
                        &child_rel,
                        max_entries_per_dir,
                        depth.saturating_add(1),
                    )?;
                    files_erased = files_erased.saturating_add(sub_erased);
                }
                EntryKind::Symlink => {
                    return Err(MemoryExtError::SymlinkBlocked { path: child_rel });
                }
                EntryKind::Other => {
                    return Err(MemoryExtError::storage(
                        format!("erase entry `{child_rel}`"),
                        "unexpected special file inside confined memory store",
                    ));
                }
            }
        }

        let _removed = self.remove_empty_dir(rel_dir)?;
        Ok(files_erased)
    }

    /// Persist a SHA-256 content-addressed contribution blob scoped strictly to `scope`.
    pub fn store_contribution_blob(
        &self,
        scope: &ExecutionContextScope,
        bytes: &[u8],
    ) -> Result<BlobRef, MemoryExtError> {
        if bytes.len() > MAX_CONTRIBUTION_BLOB_BYTES {
            return Err(MemoryExtError::CapacityExceeded(format!(
                "contribution blob size {} exceeds maximum {MAX_CONTRIBUTION_BLOB_BYTES} bytes",
                bytes.len()
            )));
        }
        let (digest, blob_ref) = content_blob_ref(bytes);
        let blobs_dir = scope_blobs_dir(scope);
        let existing = self.list_dir_bounded(
            &blobs_dir,
            MAX_CONTRIBUTION_BLOBS_PER_SCOPE.saturating_add(1),
        )?;
        let target_name = format!("{}.blob", digest.as_hex());
        let already_present = existing.iter().any(|entry| entry.name == target_name);
        if !already_present && existing.len() >= MAX_CONTRIBUTION_BLOBS_PER_SCOPE {
            // Evict the oldest lexical entry beyond the cap so blobs remain strictly bounded.
            if let Some(evict) = existing.first() {
                let evict_rel = format!("{blobs_dir}/{}", evict.name);
                let _evicted = self.overwrite_and_remove_file(&evict_rel)?;
            }
        }
        let rel = format!("{blobs_dir}/{target_name}");
        self.write_private_atomic(&rel, bytes)?;
        Ok(blob_ref)
    }

    /// Load and cryptographically verify a contribution blob strictly within `scope`.
    pub fn load_contribution_blob(
        &self,
        scope: &ExecutionContextScope,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MemoryExtError> {
        let Some(digest) = blob_ref.sha256_digest()? else {
            return Err(MemoryExtError::InvalidArgument(format!(
                "contribution blob_ref `{blob_ref}` must use `blob:sha256:` addressing"
            )));
        };
        let rel = format!("{}/{}.blob", scope_blobs_dir(scope), digest.as_hex());
        let Some(bytes) = self.read_bounded(&rel, MAX_CONTRIBUTION_BLOB_BYTES)? else {
            return Err(MemoryExtError::NotFound(format!(
                "contribution blob `{blob_ref}` not found in scope `{}`",
                scope_key(scope)
            )));
        };
        blob_ref.verify_sha256_bytes(&bytes).map_err(|err| {
            MemoryExtError::Internal(format!(
                "contribution blob integrity verification failed: {err}"
            ))
        })?;
        Ok(bytes)
    }

    /// Record a durable hard-erasure tombstone for `scope` at `erased_at_unix_ms`.
    pub fn record_scope_erasure(
        &self,
        scope: &ExecutionContextScope,
        erased_at_unix_ms: u64,
    ) -> Result<(), MemoryExtError> {
        let existing_ms = self.scope_erased_at_ms(scope)?.unwrap_or(0);
        let monotonic_ms = existing_ms.max(erased_at_unix_ms);
        let tombstone = ScopeErasureTombstone {
            scope_key: scope_key(scope),
            erased_at_unix_ms: monotonic_ms,
        };
        let encoded = serde_json::to_vec(&tombstone)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        self.write_private_atomic(&tombstone_rel_path(scope), &encoded)
    }

    /// Return the monotonic erasure timestamp (ms since Unix epoch) for `scope`, if erased.
    pub fn scope_erased_at_ms(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<Option<u64>, MemoryExtError> {
        let Some(bytes) = self.read_bounded(&tombstone_rel_path(scope), MAX_TOMBSTONE_BYTES)?
        else {
            return Ok(None);
        };
        let parsed: ScopeErasureTombstone = serde_json::from_slice(&bytes)
            .map_err(|err| MemoryExtError::Serialization(err.to_string()))?;
        Ok(Some(parsed.erased_at_unix_ms))
    }
}

fn scope_blobs_dir(scope: &ExecutionContextScope) -> String {
    format!("scopes/{}/blobs", scope_dir_key(scope))
}

fn tombstone_rel_path(scope: &ExecutionContextScope) -> String {
    format!("tombstones/{}.json", scope_dir_key(scope))
}

fn validate_writable_components(rel: &str) -> Result<Vec<String>, MemoryExtError> {
    let components = validate_relative_path(rel)?;
    if components.is_empty() {
        return Err(MemoryExtError::InvalidArgument(
            "relative storage path must not be empty".to_owned(),
        ));
    }
    if components
        .iter()
        .any(|segment| is_reserved_metadata_component(segment))
    {
        return Err(MemoryExtError::InvalidArgument(format!(
            "storage path `{rel}` contains a reserved metadata component"
        )));
    }
    Ok(components)
}

fn split_parent_and_leaf<'path>(
    components: &'path [String],
    rel: &str,
) -> Result<(&'path [String], &'path str), MemoryExtError> {
    let Some((leaf, parents)) = components.split_last() else {
        return Err(MemoryExtError::InvalidArgument(format!(
            "storage path `{rel}` is empty"
        )));
    };
    Ok((parents, leaf.as_str()))
}
