//! Prompt placement guards, module identity builders, and canonical scope key derivation.
//!
//! Enforces the retrieval-memory placement boundary: memory backends submit typed
//! [`oms_contracts::PromptContribution`]s strictly to `SessionStartMemory` or `TurnLocalRecall`
//! and NEVER mutate or target `SystemInstructions` or `ToolDefs`.

use oms_contracts::{
    ArtifactDigest, BlobRef, ContentDigest, ExecutionContextScope, ModuleId, ModuleIdentity,
    ModuleTransport, PromptRegion, PublisherId, StoreTrustRootId, TargetTriple,
};
use semver::Version;
use sha2::{Digest, Sha256};

use crate::error::MemoryExtError;

/// Enforce the retrieval-memory prompt placement invariant: memory contributions may ONLY
/// target [`PromptRegion::SessionStartMemory`] or [`PromptRegion::TurnLocalRecall`], never
/// [`PromptRegion::SystemInstructions`] or [`PromptRegion::ToolDefs`].
pub const fn sanitize_memory_placement(region: PromptRegion) -> PromptRegion {
    match region {
        PromptRegion::SessionStartMemory => PromptRegion::SessionStartMemory,
        PromptRegion::TurnLocalRecall
        | PromptRegion::SystemInstructions
        | PromptRegion::ToolDefs
        | PromptRegion::HistoricalExchanges
        | PromptRegion::VolatileTail
        | PromptRegion::CompactionEpoch => PromptRegion::TurnLocalRecall,
    }
}

/// Canonical deterministic scope key string for [`ExecutionContextScope`].
pub fn scope_key(scope: &ExecutionContextScope) -> String {
    scope.scope_key()
}

/// Deterministic, path-safe lowercase hex directory name derived from `scope` via SHA-256.
///
/// Using a 32-hex-char SHA-256 digest guarantees that arbitrary project labels, profile IDs,
/// or scope keys can never introduce path separators, reserved names, or case-folding
/// collisions across Linux, macOS, and Windows.
pub fn scope_dir_key(scope: &ExecutionContextScope) -> String {
    let key = scope_key(scope);
    let digest = Sha256::digest(key.as_bytes());
    let full_hex = hex::encode(digest);
    full_hex.get(..32).map_or(full_hex.clone(), str::to_owned)
}

/// Compute a content-addressed `blob:sha256:<hex>` reference and its digest for `bytes`.
pub fn content_blob_ref(bytes: &[u8]) -> (ContentDigest, BlobRef) {
    let digest = ContentDigest::sha256_of(bytes);
    let blob_ref = BlobRef::from_sha256_digest(&digest);
    (digest, blob_ref)
}

/// Host target triple for the active compilation target without needing a build script.
pub fn host_target_triple() -> String {
    let system = if cfg!(target_os = "macos") {
        "apple-darwin"
    } else if cfg!(all(windows, target_env = "gnu")) {
        "pc-windows-gnu"
    } else if cfg!(windows) {
        "pc-windows-msvc"
    } else if cfg!(target_env = "musl") {
        "unknown-linux-musl"
    } else {
        "unknown-linux-gnu"
    };
    format!("{}-{system}", std::env::consts::ARCH)
}

/// Build a deterministic static [`ModuleIdentity`] for a memory backend in this crate.
pub fn build_static_module_identity(
    module_id: &str,
    artifact_tag: &[u8],
) -> Result<ModuleIdentity, MemoryExtError> {
    Ok(ModuleIdentity {
        store_trust_root_id: StoreTrustRootId::new("local-builtin")?,
        publisher_id: PublisherId::new("oms-dev")?,
        module_id: ModuleId::new(module_id)?,
        version: Version::new(0, 1, 0),
        target_triple: TargetTriple::new(host_target_triple())?,
        transport: ModuleTransport::StaticRust,
        artifact_digest: ArtifactDigest::sha256_of(artifact_tag),
    })
}

/// Truncate UTF-8 text to at most `max_bytes` bytes on a valid character boundary.
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let boundary = text.floor_char_boundary(max_bytes);
    text.get(..boundary).unwrap_or_default()
}

/// Truncate UTF-8 text to at most `max_chars` Unicode scalar values.
pub fn truncate_chars(text: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => text.get(..byte_idx).unwrap_or(text),
        None => text,
    }
}
