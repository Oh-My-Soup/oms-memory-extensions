//! Typed error definitions for `oms-memory-extensions`.

use oms_contracts::ContractError;
use oms_platform_fs_safe::FsSafeError;
use oms_sdk::SdkError;
use thiserror::Error;

/// Classification of an SSRF or DNS-pinning policy violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SsrfViolationKind {
    /// Scheme is not permitted (e.g. `file://`, `ftp://`, or disallowed plaintext `http://`).
    DisallowedScheme,
    /// Embedded URL credentials (`user:pass@host`) are forbidden.
    EmbeddedUserinfo,
    /// Missing host, forbidden port, or invalid authority characters.
    InvalidAuthority,
    /// Hostname targets loopback, local, or cloud-metadata infrastructure.
    BlockedHostname,
    /// Resolved IP targets an unspecified range (`0.0.0.0/8` or `::`).
    UnspecifiedAddress,
    /// Resolved IP targets loopback (`127.0.0.0/8` or `::1`).
    LoopbackAddress,
    /// Resolved IP targets RFC 1918 private or IPv6 unique-local/site-local ranges.
    PrivateAddress,
    /// Resolved IP targets link-local or cloud metadata (`169.254.0.0/16` or `fe80::/10`).
    LinkLocalOrMetadata,
    /// Resolved IP targets CGNAT (`100.64.0.0/10`).
    CgnatAddress,
    /// Resolved IP targets multicast (`224.0.0.0/4` or `ff00::/8`).
    MulticastAddress,
    /// Resolved IP targets reserved, documentation, or non-global ranges.
    ReservedAddress,
    /// Resolved IPv6 address embeds a blocked IPv4 address (mapped, translated, NAT64, 6to4, Teredo).
    Ipv4MappedIpv6Bypass,
    /// DNS resolution failed or yielded zero usable addresses.
    DnsResolutionFailed,
}

/// Unified typed error surface for `oms-memory-extensions`.
#[derive(Debug, Error)]
pub enum MemoryExtError {
    /// Caller supplied malformed or out-of-range configuration or arguments.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Requested resource, contribution blob, document, or mental model was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Operation rejected because a configured hard capacity or size limit was exceeded.
    #[error("capacity exceeded: {0}")]
    CapacityExceeded(String),

    /// Scope or session memory was previously hard-deleted.
    #[error("memory scope was deleted: {0}")]
    MemoryDeleted(String),

    /// Outbound URL or resolved DNS address violated fail-closed SSRF policy.
    #[error("SSRF policy blocked request ({kind:?}): {message}")]
    SsrfBlocked {
        /// Specific SSRF rule triggered.
        kind: SsrfViolationKind,
        /// Redacted diagnostic explanation.
        message: String,
    },

    /// Transport refused or could not guarantee DNS socket-address pinning.
    #[error("DNS-pinned HTTP transport unavailable or denied: {0}")]
    PinningDenied(String),

    /// Upstream server attempted an HTTP redirect forbidden by `RedirectPolicy::DenyAll`.
    #[error("HTTP redirect denied: {0}")]
    RedirectDenied(String),

    /// Upstream HTTP endpoint returned a non-2xx status code.
    #[error("HTTP request failed for `{operation}` (status {status}): {detail}")]
    HttpStatus {
        /// Logical Hindsight API operation name.
        operation: String,
        /// HTTP status code returned by the server.
        status: u16,
        /// Bounded, secret-scrubbed response detail excerpt.
        detail: String,
    },

    /// Operation exceeded its configured timeout deadline.
    #[error("operation timed out: {0}")]
    TimedOut(String),

    /// Symlink traversal or symlink replacement attempt blocked by confined storage.
    #[error("symlink blocked at `{path}`")]
    SymlinkBlocked {
        /// Relative path where the symlink was detected.
        path: String,
    },

    /// Confined filesystem or private atomic storage failure.
    #[error("storage error ({context}): {message}")]
    Storage {
        /// High-level storage operation context.
        context: String,
        /// Sanitized error details.
        message: String,
    },

    /// Confined filesystem safety layer error.
    #[error("confined filesystem error: {0}")]
    FsSafe(#[from] FsSafeError),

    /// Domain contract validation error.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// JSON serialization or deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Underlying OMS SDK error propagated from a broker or host boundary.
    #[error("SDK error: {0}")]
    Sdk(#[from] SdkError),

    /// Unexpected internal error or invariant failure.
    #[error("internal error: {0}")]
    Internal(String),
}

impl MemoryExtError {
    /// Construct an [`Self::SsrfBlocked`] error with explicit violation classification.
    pub fn ssrf(kind: SsrfViolationKind, message: impl Into<String>) -> Self {
        Self::SsrfBlocked {
            kind,
            message: message.into(),
        }
    }

    /// Construct a [`Self::Storage`] error with explicit operation context.
    pub fn storage(context: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Storage {
            context: context.into(),
            message: message.into(),
        }
    }

    /// Return the upstream HTTP status code if this error represents an [`Self::HttpStatus`].
    pub const fn http_status_code(&self) -> Option<u16> {
        match self {
            Self::HttpStatus { status, .. } => Some(*status),
            _ => None,
        }
    }
}

impl From<MemoryExtError> for SdkError {
    fn from(error: MemoryExtError) -> Self {
        match error {
            MemoryExtError::InvalidArgument(msg) | MemoryExtError::CapacityExceeded(msg) => {
                Self::InvalidArgument(msg)
            }
            MemoryExtError::NotFound(msg) => Self::NotFound(msg),
            MemoryExtError::MemoryDeleted(msg) => Self::MemoryDeleted(msg),
            MemoryExtError::SsrfBlocked { kind, message } => {
                Self::CapabilityDenied(format!("SSRF blocked ({kind:?}): {message}"))
            }
            MemoryExtError::PinningDenied(msg) | MemoryExtError::RedirectDenied(msg) => {
                Self::CapabilityDenied(msg)
            }
            MemoryExtError::SymlinkBlocked { path } => {
                Self::CapabilityDenied(format!("symlink blocked at `{path}`"))
            }
            MemoryExtError::TimedOut(msg) => Self::TimedOut(msg),
            MemoryExtError::Contract(contract_err) => Self::Contract(contract_err),
            MemoryExtError::Sdk(sdk_err) => sdk_err,
            MemoryExtError::HttpStatus {
                operation,
                status,
                detail,
            } => Self::Internal(format!(
                "HTTP request failed for `{operation}` (status {status}): {detail}"
            )),
            MemoryExtError::Storage { context, message } => {
                Self::Internal(format!("storage error ({context}): {message}"))
            }
            MemoryExtError::FsSafe(fs_err) => Self::Internal(fs_err.to_string()),
            MemoryExtError::Serialization(msg) | MemoryExtError::Internal(msg) => {
                Self::Internal(msg)
            }
        }
    }
}
