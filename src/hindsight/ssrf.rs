//! Fail-closed URL and DNS SSRF guard with socket-address pinning for [`super::HindsightClient`].
//!
//! Validates scheme, authority, hostname, and every resolved IP address BEFORE dispatching any
//! outbound HTTP request through [`oms_sdk::HttpCredentialBroker::execute_http_pinned_stream`].
//! Blocks loopback, RFC 1918 private networks, link-local / cloud metadata (`169.254.0.0/16`,
//! `fe80::/10`), CGNAT (`100.64.0.0/10`), unspecified, multicast, documentation/reserved ranges,
//! and IPv4-mapped / IPv4-translated / NAT64 / 6to4 / Teredo IPv6 bypass encodings.

use std::{
    collections::HashMap,
    fmt,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use url::{Host, Url};

use crate::error::{MemoryExtError, SsrfViolationKind};

/// Hard upper bound on resolved socket addresses accepted per DNS lookup.
pub const MAX_RESOLVED_ADDRS: usize = 32;

/// Default DNS lookup timeout for [`TokioDnsResolver`].
pub const DEFAULT_DNS_TIMEOUT: Duration = Duration::from_secs(10);

/// Hard upper bound on DNS lookup timeout.
pub const HARD_MAX_DNS_TIMEOUT: Duration = Duration::from_secs(30);

/// Fail-closed SSRF validation policy for Hindsight outbound endpoints.
///
/// By default ([`SsrfPolicy::strict`]), only `https://` is permitted and all loopback,
/// private, link-local, metadata, CGNAT, multicast, unspecified, reserved, and IPv4-mapped
/// IPv6 addresses are unconditionally blocked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsrfPolicy {
    allow_insecure_http: bool,
    allow_loopback_for_tests: bool,
}

impl Default for SsrfPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

impl SsrfPolicy {
    /// Strict production policy: requires `https://` and blocks all non-global addresses.
    pub const fn strict() -> Self {
        Self {
            allow_insecure_http: false,
            allow_loopback_for_tests: false,
        }
    }

    /// Explicitly opt into plaintext `http://` endpoints (for example, local or trusted proxies).
    pub const fn with_allow_insecure_http(mut self, allowed: bool) -> Self {
        self.allow_insecure_http = allowed;
        self
    }

    /// Test-only override permitting direct loopback (`127.0.0.0/8`, `::1`, `localhost`) while
    /// still blocking private RFC 1918, cloud metadata, CGNAT, multicast, unspecified, and
    /// IPv4-mapped IPv6 bypasses.
    pub const fn with_loopback_allowed_for_tests(mut self, allowed: bool) -> Self {
        self.allow_loopback_for_tests = allowed;
        self
    }

    /// Whether plaintext `http://` endpoints are permitted.
    pub const fn allows_insecure_http(&self) -> bool {
        self.allow_insecure_http
    }

    /// Whether direct loopback addresses are permitted for offline testing.
    pub const fn allows_loopback_for_tests(&self) -> bool {
        self.allow_loopback_for_tests
    }
}

/// Async DNS resolver seam enabling deterministic offline DNS-rebinding and pinning tests.
#[async_trait]
pub trait DnsResolver: Send + Sync + fmt::Debug {
    /// Resolve `host:port` to a non-empty bounded list of socket addresses.
    async fn resolve(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, MemoryExtError>;
}

/// Production DNS resolver backed by [`tokio::net::lookup_host`] with a strict deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokioDnsResolver {
    timeout: Duration,
}

impl Default for TokioDnsResolver {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_DNS_TIMEOUT,
        }
    }
}

impl TokioDnsResolver {
    /// Create a [`TokioDnsResolver`] with a bounded timeout clamped to [`HARD_MAX_DNS_TIMEOUT`].
    pub fn with_timeout(timeout: Duration) -> Self {
        let clamped = if timeout.is_zero() {
            DEFAULT_DNS_TIMEOUT
        } else {
            timeout.min(HARD_MAX_DNS_TIMEOUT)
        };
        Self { timeout: clamped }
    }

    /// Configured DNS lookup timeout.
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }
}

#[async_trait]
impl DnsResolver for TokioDnsResolver {
    async fn resolve(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, MemoryExtError> {
        let lookup = tokio::time::timeout(self.timeout, tokio::net::lookup_host((host, port)))
            .await
            .map_err(|_| {
                MemoryExtError::TimedOut(format!(
                    "DNS lookup timed out for `{host}` after {}ms",
                    self.timeout.as_millis()
                ))
            })?
            .map_err(|err| {
                MemoryExtError::ssrf(
                    SsrfViolationKind::DnsResolutionFailed,
                    format!("DNS resolution failed for `{host}`: {err}"),
                )
            })?;
        let addrs: Vec<SocketAddr> = lookup.take(MAX_RESOLVED_ADDRS).collect();
        if addrs.is_empty() {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::DnsResolutionFailed,
                format!("DNS resolution returned no addresses for `{host}`"),
            ));
        }
        Ok(addrs)
    }
}

/// Deterministic static DNS table for offline testing and static host pinning.
#[derive(Debug, Default, Clone)]
pub struct StaticDnsResolver {
    records: HashMap<String, Vec<IpAddr>>,
}

impl StaticDnsResolver {
    /// Construct an empty static DNS table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Map a hostname (lowercased, trailing dot stripped) to one or more IP addresses.
    pub fn with_record(mut self, host: impl AsRef<str>, addrs: Vec<IpAddr>) -> Self {
        self.records
            .insert(normalize_hostname(host.as_ref()), addrs);
        self
    }
}

#[async_trait]
impl DnsResolver for StaticDnsResolver {
    async fn resolve(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, MemoryExtError> {
        let key = normalize_hostname(host);
        let Some(ips) = self.records.get(&key) else {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::DnsResolutionFailed,
                format!("static DNS resolver has no record for `{host}`"),
            ));
        };
        let addrs: Vec<SocketAddr> = ips
            .iter()
            .take(MAX_RESOLVED_ADDRS)
            .map(|ip| SocketAddr::new(*ip, port))
            .collect();
        if addrs.is_empty() {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::DnsResolutionFailed,
                format!("static DNS record for `{host}` is empty"),
            ));
        }
        Ok(addrs)
    }
}

/// Endpoint validated against [`SsrfPolicy`] with non-empty pinned socket addresses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedEndpoint {
    /// Validated destination URL.
    pub url: Url,
    /// Normalized host name or IP text.
    pub host: String,
    /// Effective TCP port.
    pub port: u16,
    /// Non-empty bounded list of validated socket addresses pinned for transport dispatch.
    pub pinned_addrs: Vec<SocketAddr>,
}

/// Fail-closed SSRF guard validating URLs and resolving DNS into pinned socket addresses.
#[derive(Debug, Clone)]
pub struct SsrfGuard {
    policy: SsrfPolicy,
    resolver: Arc<dyn DnsResolver>,
}

impl Default for SsrfGuard {
    fn default() -> Self {
        Self::new(SsrfPolicy::strict())
    }
}

impl SsrfGuard {
    /// Create an [`SsrfGuard`] backed by [`TokioDnsResolver`].
    pub fn new(policy: SsrfPolicy) -> Self {
        Self {
            policy,
            resolver: Arc::new(TokioDnsResolver::default()),
        }
    }

    /// Create an [`SsrfGuard`] backed by an explicit [`DnsResolver`].
    pub fn with_resolver(policy: SsrfPolicy, resolver: Arc<dyn DnsResolver>) -> Self {
        Self { policy, resolver }
    }

    /// Borrow the active [`SsrfPolicy`].
    pub const fn policy(&self) -> &SsrfPolicy {
        &self.policy
    }

    /// Parse and validate a raw URL without performing DNS lookup.
    pub fn validate_url_syntax(&self, raw: &str) -> Result<Url, MemoryExtError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(MemoryExtError::InvalidArgument(
                "Hindsight URL must not be empty".to_owned(),
            ));
        }
        let parsed = Url::parse(trimmed).map_err(|err| {
            MemoryExtError::InvalidArgument(format!("invalid Hindsight URL: {err}"))
        })?;
        self.validate_parsed_url(&parsed)?;
        Ok(parsed)
    }

    /// Validate a parsed [`Url`] against scheme, userinfo, port, hostname, and literal-IP rules.
    pub fn validate_parsed_url(&self, url: &Url) -> Result<(), MemoryExtError> {
        match url.scheme() {
            "https" => {}
            "http" if self.policy.allow_insecure_http => {}
            "http" => {
                return Err(MemoryExtError::ssrf(
                    SsrfViolationKind::DisallowedScheme,
                    "plaintext `http://` URLs are disabled by SSRF policy",
                ));
            }
            other => {
                return Err(MemoryExtError::ssrf(
                    SsrfViolationKind::DisallowedScheme,
                    format!("URL scheme `{other}` is forbidden"),
                ));
            }
        }

        if !url.username().is_empty() || url.password().is_some() {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::EmbeddedUserinfo,
                "embedded URL userinfo (`user:pass@host`) is forbidden",
            ));
        }

        let Some(host) = url.host() else {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::InvalidAuthority,
                "URL is missing a host",
            ));
        };

        let Some(port) = url.port_or_known_default() else {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::InvalidAuthority,
                "URL is missing a resolvable port",
            ));
        };
        if port == 0 {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::InvalidAuthority,
                "URL port 0 is forbidden",
            ));
        }

        match host {
            Host::Ipv4(addr) => validate_ip(IpAddr::V4(addr), &self.policy),
            Host::Ipv6(addr) => validate_ip(IpAddr::V6(addr), &self.policy),
            Host::Domain(domain) => validate_hostname(domain, &self.policy),
        }
    }

    /// Validate `url`, resolve DNS if needed, and verify EVERY returned IP fail-closed.
    pub async fn validate_and_resolve(
        &self,
        url: &Url,
    ) -> Result<ValidatedEndpoint, MemoryExtError> {
        self.validate_parsed_url(url)?;

        let port = url.port_or_known_default().ok_or_else(|| {
            MemoryExtError::ssrf(
                SsrfViolationKind::InvalidAuthority,
                "URL is missing a valid port",
            )
        })?;
        let Some(host) = url.host() else {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::InvalidAuthority,
                "URL is missing a host",
            ));
        };

        match host {
            Host::Ipv4(addr) => {
                let ip = IpAddr::V4(addr);
                validate_ip(ip, &self.policy)?;
                Ok(ValidatedEndpoint {
                    url: url.clone(),
                    host: addr.to_string(),
                    port,
                    pinned_addrs: vec![SocketAddr::new(ip, port)],
                })
            }
            Host::Ipv6(addr) => {
                let ip = IpAddr::V6(addr);
                validate_ip(ip, &self.policy)?;
                Ok(ValidatedEndpoint {
                    url: url.clone(),
                    host: addr.to_string(),
                    port,
                    pinned_addrs: vec![SocketAddr::new(ip, port)],
                })
            }
            Host::Domain(domain) => {
                validate_hostname(domain, &self.policy)?;
                let resolved = self.resolver.resolve(domain, port).await?;
                if resolved.is_empty() {
                    return Err(MemoryExtError::ssrf(
                        SsrfViolationKind::DnsResolutionFailed,
                        format!("DNS resolution returned zero addresses for `{domain}`"),
                    ));
                }
                let normalized_domain = normalize_hostname(domain);
                let resolved_ip_policy = if normalized_domain == "localhost" {
                    self.policy
                } else {
                    self.policy.with_loopback_allowed_for_tests(false)
                };
                let bounded: Vec<SocketAddr> =
                    resolved.into_iter().take(MAX_RESOLVED_ADDRS).collect();
                for addr in &bounded {
                    if addr.port() != port {
                        return Err(MemoryExtError::ssrf(
                            SsrfViolationKind::InvalidAuthority,
                            format!(
                                "DNS resolver returned mismatched port {} (expected {port})",
                                addr.port()
                            ),
                        ));
                    }
                    validate_ip(addr.ip(), &resolved_ip_policy)?;
                }
                Ok(ValidatedEndpoint {
                    url: url.clone(),
                    host: normalized_domain,
                    port,
                    pinned_addrs: bounded,
                })
            }
        }
    }
}

fn normalize_hostname(host: &str) -> String {
    host.trim().trim_end_matches('.').to_ascii_lowercase()
}

/// Validate a DNS hostname before resolution.
pub fn validate_hostname(domain: &str, policy: &SsrfPolicy) -> Result<(), MemoryExtError> {
    let normalized = normalize_hostname(domain);
    if normalized.is_empty() {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::InvalidAuthority,
            "hostname must not be empty",
        ));
    }
    if normalized
        .bytes()
        .any(|byte| byte <= 0x20 || byte == 0x7f || matches!(byte, b'/' | b'\\' | b'@' | b':'))
    {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::InvalidAuthority,
            format!("hostname `{normalized}` contains forbidden characters"),
        ));
    }

    if let Ok(ip) = normalized.parse::<IpAddr>() {
        return validate_ip(ip, policy);
    }

    if normalized == "localhost" || normalized.ends_with(".localhost") {
        if policy.allow_loopback_for_tests && normalized == "localhost" {
            return Ok(());
        }
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::BlockedHostname,
            format!("loopback hostname `{normalized}` is blocked"),
        ));
    }

    if matches!(
        normalized.as_str(),
        "localhost.localdomain"
            | "metadata"
            | "metadata.google.internal"
            | "metadata.goog"
            | "metadata.azure.internal"
            | "instance-data"
            | "instance-data.ec2.internal"
    ) || normalized.strip_suffix(".internal").is_some()
        || normalized.strip_suffix(".local").is_some()
        || normalized.strip_suffix(".localhost.localdomain").is_some()
    {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::BlockedHostname,
            format!("internal or metadata hostname `{normalized}` is blocked"),
        ));
    }

    Ok(())
}

/// Validate an [`IpAddr`] against [`SsrfPolicy`].
pub fn validate_ip(ip: IpAddr, policy: &SsrfPolicy) -> Result<(), MemoryExtError> {
    match ip {
        IpAddr::V4(v4) => validate_ipv4(v4, policy.allow_loopback_for_tests),
        IpAddr::V6(v6) => validate_ipv6(v6, policy.allow_loopback_for_tests),
    }
}

fn validate_ipv4(addr: Ipv4Addr, allow_loopback: bool) -> Result<(), MemoryExtError> {
    let [oct0, oct1, oct2, _oct3] = addr.octets();

    if oct0 == 0 {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::UnspecifiedAddress,
            format!("unspecified IPv4 address `{addr}` is blocked"),
        ));
    }
    if addr.is_loopback() {
        if allow_loopback {
            return Ok(());
        }
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::LoopbackAddress,
            format!("loopback IPv4 address `{addr}` is blocked"),
        ));
    }
    if addr.is_private() {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::PrivateAddress,
            format!("RFC 1918 private IPv4 address `{addr}` is blocked"),
        ));
    }
    if addr.is_link_local() {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::LinkLocalOrMetadata,
            format!("link-local / metadata IPv4 address `{addr}` is blocked"),
        ));
    }
    if oct0 == 100 && (oct1 & 0b1100_0000) == 64 {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::CgnatAddress,
            format!("CGNAT IPv4 address `{addr}` is blocked"),
        ));
    }
    if addr.is_multicast() {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::MulticastAddress,
            format!("multicast IPv4 address `{addr}` is blocked"),
        ));
    }
    let is_ietf_protocol = oct0 == 192 && oct1 == 0 && oct2 == 0;
    let is_benchmarking = oct0 == 198 && (oct1 == 18 || oct1 == 19);
    let is_future_reserved = oct0 >= 240;
    if addr.is_broadcast()
        || addr.is_documentation()
        || is_ietf_protocol
        || is_benchmarking
        || is_future_reserved
    {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::ReservedAddress,
            format!("reserved or non-global IPv4 address `{addr}` is blocked"),
        ));
    }
    Ok(())
}

fn validate_ipv6(addr: Ipv6Addr, allow_loopback: bool) -> Result<(), MemoryExtError> {
    let [
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        b6,
        b7,
        b8,
        b9,
        b10,
        b11,
        b12,
        b13,
        b14,
        b15,
    ] = addr.octets();
    let [seg0, seg1, seg2, _seg3, _seg4, _seg5, _seg6, _seg7] = addr.segments();

    if addr.is_unspecified() {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::UnspecifiedAddress,
            "unspecified IPv6 address `::` is blocked",
        ));
    }
    if addr.is_loopback() {
        if allow_loopback {
            return Ok(());
        }
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::LoopbackAddress,
            "loopback IPv6 address `::1` is blocked",
        ));
    }

    // IPv4-mapped IPv6 (`::ffff:0:0/96`): never allow loopback or private bypass.
    if let Some(mapped) = addr.to_ipv4_mapped() {
        if let Err(inner) = validate_ipv4(mapped, false) {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::Ipv4MappedIpv6Bypass,
                format!("IPv4-mapped IPv6 `{addr}` wraps blocked IPv4 `{mapped}`: {inner}"),
            ));
        }
    }

    // IPv4-translated (`::ffff:0:0:0/96`) and deprecated IPv4-compatible (`::a.b.c.d`).
    let is_v4_translated = b0 == 0
        && b1 == 0
        && b2 == 0
        && b3 == 0
        && b4 == 0
        && b5 == 0
        && b6 == 0
        && b7 == 0
        && b8 == 0xff
        && b9 == 0xff
        && b10 == 0
        && b11 == 0;
    let is_v4_compatible = b0 == 0
        && b1 == 0
        && b2 == 0
        && b3 == 0
        && b4 == 0
        && b5 == 0
        && b6 == 0
        && b7 == 0
        && b8 == 0
        && b9 == 0
        && b10 == 0
        && b11 == 0;
    if is_v4_translated || is_v4_compatible {
        let embedded = Ipv4Addr::new(b12, b13, b14, b15);
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::Ipv4MappedIpv6Bypass,
            format!("IPv4-embedded IPv6 `{addr}` (embedded `{embedded}`) is blocked"),
        ));
    }

    // NAT64 (`64:ff9b::/96` and `64:ff9b:1::/48`).
    if seg0 == 0x0064 && seg1 == 0xff9b {
        let embedded = Ipv4Addr::new(b12, b13, b14, b15);
        if seg2 == 1 || validate_ipv4(embedded, false).is_err() {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::Ipv4MappedIpv6Bypass,
                format!("NAT64 IPv6 `{addr}` targeting `{embedded}` is blocked"),
            ));
        }
    }

    // 6to4 (`2002::/16`).
    if seg0 == 0x2002 {
        let embedded = Ipv4Addr::new(b2, b3, b4, b5);
        if validate_ipv4(embedded, false).is_err() {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::Ipv4MappedIpv6Bypass,
                format!("6to4 IPv6 `{addr}` embeds blocked IPv4 `{embedded}`"),
            ));
        }
    }

    // Teredo (`2001:0000::/32`).
    if seg0 == 0x2001 && seg1 == 0x0000 {
        let embedded = Ipv4Addr::new(!b12, !b13, !b14, !b15);
        if validate_ipv4(embedded, false).is_err() {
            return Err(MemoryExtError::ssrf(
                SsrfViolationKind::Ipv4MappedIpv6Bypass,
                format!("Teredo IPv6 `{addr}` embeds blocked IPv4 `{embedded}`"),
            ));
        }
    }

    if addr.is_multicast() {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::MulticastAddress,
            format!("multicast IPv6 address `{addr}` is blocked"),
        ));
    }
    if (seg0 & 0xfe00) == 0xfc00 {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::PrivateAddress,
            format!("unique-local IPv6 address `{addr}` is blocked"),
        ));
    }
    if (seg0 & 0xffc0) == 0xfe80 {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::LinkLocalOrMetadata,
            format!("link-local IPv6 address `{addr}` is blocked"),
        ));
    }
    if (seg0 & 0xffc0) == 0xfec0 {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::PrivateAddress,
            format!("site-local IPv6 address `{addr}` is blocked"),
        ));
    }
    if (seg0 & 0xe000) != 0x2000 {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::ReservedAddress,
            format!("non-global IPv6 address `{addr}` outside 2000::/3 is blocked"),
        ));
    }
    let is_ietf_protocol = seg0 == 0x2001 && (seg1 & 0xfe00) == 0x0000;
    let is_doc_rfc3849 = seg0 == 0x2001 && seg1 == 0x0db8;
    let is_doc_rfc9637 = seg0 == 0x3fff && (seg1 & 0xf000) == 0x0000;
    if is_ietf_protocol || is_doc_rfc3849 || is_doc_rfc9637 {
        return Err(MemoryExtError::ssrf(
            SsrfViolationKind::ReservedAddress,
            format!("reserved IPv6 address `{addr}` is blocked"),
        ));
    }
    Ok(())
}
