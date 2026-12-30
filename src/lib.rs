//! `oms-memory-extensions` — Opt-in Hindsight remote memory and Sharpshooter friction-gated
//! project decision memory backends for OMS (`oms_sdk::MemorySystem`).
//!
//! # Features
//! - `hindsight`: Remote Hindsight memory system (`hindsight::HindsightMemorySystem`),
//!   strictly DNS-pinned HTTP client (`hindsight::HindsightClient`), `hindsight::BankScope`,
//!   curated `hindsight::MentalModelManager` / `hindsight::MentalModelSeed`, durable
//!   idempotent outbox with append-only remote-document erasure manifest, and hard
//!   `delete_scope` erasure.
//! - `sharpshooter`: Local friction-gated project decision memory system
//!   (`sharpshooter::SharpshooterMemorySystem`), `sharpshooter::FrictionExtractorPort`,
//!   confined atomic `sharpshooter::DecisionDeltaQueue`, `sharpshooter::DecisionConsolidator`,
//!   and hard `delete_scope` erasure.
//!
//! # Security Invariants
//! - `#![forbid(unsafe_code)]` across every module.
//! - All prompt contributions target strictly [`oms_contracts::PromptRegion::SessionStartMemory`]
//!   or [`oms_contracts::PromptRegion::TurnLocalRecall`], never `SystemInstructions` or `ToolDefs`.
//! - Secret redaction via `oms-redaction-kernel` is enforced before local persistence and HTTP
//!   egress.
//! - Every outbound Hindsight HTTP request pins validated DNS socket addresses through
//!   source-bounded [`oms_sdk::HttpCredentialBroker::execute_http_pinned_stream`] with
//!   [`oms_contracts::RedirectPolicy::DenyAll`] and fails closed during construction if unavailable.

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

pub mod error;
#[cfg(feature = "hindsight")]
pub mod hindsight;
pub mod placement;
pub mod redaction;
#[cfg(feature = "sharpshooter")]
pub mod sharpshooter;
pub mod storage;

pub use error::{MemoryExtError, SsrfViolationKind};
pub use placement::{
    build_static_module_identity, content_blob_ref, host_target_triple, sanitize_memory_placement,
    scope_dir_key, scope_key, truncate_chars, truncate_utf8_bytes,
};
pub use redaction::{
    MAX_LITERAL_SECRET_BYTES, MAX_REDACTED_LITERALS, MIN_REDACTED_LITERAL_BYTES, MemoryRedactor,
    REDACTION_SENTINEL,
};
pub use storage::{
    ConfinedMemoryStore, MAX_CONTRIBUTION_BLOB_BYTES, MAX_CONTRIBUTION_BLOBS_PER_SCOPE,
    ScopeErasureTombstone,
};
