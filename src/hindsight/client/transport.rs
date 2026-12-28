//! DNS-pinned transport dispatch and streaming response byte-ceiling enforcement (`CS-34`, `CS-37`).

use std::{collections::BTreeMap, net::SocketAddr, sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{HttpBrokerRequest, HttpBrokerResponse};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use tokio::time::{Instant, timeout_at};

use crate::{error::MemoryExtError, redaction::MemoryRedactor};

/// DNS-pinned streaming HTTP credential broker boundary (`CS-34`, `CS-37`).
///
/// Implementations MUST connect strictly to `pinned_addrs` without performing unguarded OS DNS
/// lookups and yield response body chunks incrementally over [`HttpBrokerStreamResponse::chunks`]
/// so [`super::HindsightClient`] can enforce `max_response_bytes` while reading BEFORE buffering
/// unbounded upstream bodies.
///
/// This signature mirrors the planned `oms_sdk::HttpCredentialBroker::execute_http_pinned_stream`
/// method so callers can enforce streaming response byte ceilings immediately and transition to
/// the SDK trait method directly once available.
#[async_trait]
pub trait PinnedHttpStreamBroker: Send + Sync {
    /// Execute an authorized HTTP request pinned strictly to `pinned_addrs`, streaming body
    /// chunks incrementally rather than buffering the entire upstream response into memory.
    async fn execute_http_pinned_stream(
        &self,
        req: HttpBrokerRequest,
        pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerStreamResponse, SdkError>;
}

#[derive(Clone)]
pub(super) enum PinnedTransport {
    /// Standard [`HttpCredentialBroker::execute_http_pinned`] path (retained for compatibility
    /// with `oms-sdk` until `execute_http_pinned_stream` is added to the SDK trait).
    Buffered(Arc<dyn HttpCredentialBroker>),
    /// Streaming DNS-pinned path enforcing `max_response_bytes` on every chunk before growing
    /// the response buffer.
    Streaming(Arc<dyn PinnedHttpStreamBroker>),
}

impl PinnedTransport {
    pub(super) async fn execute_pinned(
        &self,
        broker_request: HttpBrokerRequest,
        pinned_addrs: &[SocketAddr],
        max_response_bytes: usize,
        timeout_ms: u64,
        operation: &str,
        redactor: &MemoryRedactor,
    ) -> Result<HttpBrokerResponse, MemoryExtError> {
        match self {
            Self::Buffered(broker) => {
                let response = broker
                    .execute_http_pinned(broker_request, pinned_addrs)
                    .await
                    .map_err(|sdk_err| map_broker_sdk_error(sdk_err, redactor))?;
                reject_forbidden_redirect(response.status, response.redirect_count, operation)?;
                check_content_length_ceiling(&response.headers, max_response_bytes, operation)?;
                Ok(response)
            }
            Self::Streaming(stream_broker) => {
                let stream = stream_broker
                    .execute_http_pinned_stream(broker_request, pinned_addrs)
                    .await
                    .map_err(|sdk_err| map_broker_sdk_error(sdk_err, redactor))?;
                consume_pinned_stream_response(
                    stream,
                    max_response_bytes,
                    timeout_ms,
                    operation,
                    redactor,
                )
                .await
            }
        }
    }
}

/// Fail closed if upstream reported a forbidden 3xx redirect or followed any redirect hop.
pub(super) fn reject_forbidden_redirect(
    status: u16,
    redirect_count: u8,
    operation: &str,
) -> Result<(), MemoryExtError> {
    if redirect_count > 0 || (300..=399).contains(&status) {
        return Err(MemoryExtError::RedirectDenied(format!(
            "Hindsight `{operation}` received forbidden redirect (status {status}, hops {redirect_count})"
        )));
    }
    Ok(())
}

/// Reject responses declaring a `Content-Length` above `max_response_bytes` before reading chunks.
pub(super) fn check_content_length_ceiling(
    headers: &BTreeMap<String, String>,
    max_response_bytes: usize,
    operation: &str,
) -> Result<(), MemoryExtError> {
    let max_u128 = u128::try_from(max_response_bytes).unwrap_or(u128::MAX);
    for (name, value) in headers {
        if !name.eq_ignore_ascii_case("content-length") {
            continue;
        }
        for raw_part in value.split(',') {
            let trimmed = raw_part.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(declared) = trimmed.parse::<u128>() {
                if declared > max_u128 {
                    return Err(MemoryExtError::CapacityExceeded(format!(
                        "Hindsight response for `{operation}` declares Content-Length {declared} exceeding max {max_response_bytes} bytes"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Read chunks from a pinned [`HttpBrokerStreamResponse`] while enforcing `max_response_bytes`
/// and a single absolute read deadline BEFORE extending the response buffer.
///
/// Drops the receiver channel immediately upon redirect detection, oversized `Content-Length`,
/// byte-ceiling breach, or deadline expiration so the broker aborts upstream reads at once.
pub(super) async fn consume_pinned_stream_response(
    mut stream: HttpBrokerStreamResponse,
    max_response_bytes: usize,
    timeout_ms: u64,
    operation: &str,
    redactor: &MemoryRedactor,
) -> Result<HttpBrokerResponse, MemoryExtError> {
    if let Err(err) = reject_forbidden_redirect(stream.status, stream.redirect_count, operation) {
        drop(stream.chunks);
        return Err(err);
    }
    if let Err(err) = check_content_length_ceiling(&stream.headers, max_response_bytes, operation) {
        drop(stream.chunks);
        return Err(err);
    }

    let deadline = Instant::now()
        .checked_add(Duration::from_millis(timeout_ms))
        .unwrap_or_else(Instant::now);
    let mut body = Vec::new();

    loop {
        let next = timeout_at(deadline, stream.chunks.recv()).await;
        match next {
            Ok(Some(Ok(chunk))) => {
                let next_len = body.len().checked_add(chunk.len());
                if next_len.is_none_or(|total| total > max_response_bytes) {
                    drop(stream.chunks);
                    return Err(MemoryExtError::CapacityExceeded(format!(
                        "Hindsight streaming response for `{operation}` exceeded max {max_response_bytes} bytes while reading"
                    )));
                }
                body.extend_from_slice(&chunk);
            }
            Ok(Some(Err(sdk_err))) => {
                drop(stream.chunks);
                return Err(map_broker_sdk_error(sdk_err, redactor));
            }
            Ok(None) => break,
            Err(_) => {
                drop(stream.chunks);
                return Err(MemoryExtError::TimedOut(format!(
                    "Hindsight streaming response for `{operation}` timed out after {timeout_ms}ms"
                )));
            }
        }
    }

    Ok(HttpBrokerResponse {
        status: stream.status,
        headers: stream.headers,
        body,
        final_url: stream.final_url,
        redirect_count: stream.redirect_count,
    })
}

pub(super) fn map_broker_sdk_error(sdk_err: SdkError, redactor: &MemoryRedactor) -> MemoryExtError {
    match sdk_err {
        SdkError::CapabilityDenied(reason) => {
            MemoryExtError::PinningDenied(redactor.redact_and_sanitize(&reason).0)
        }
        SdkError::TimedOut(reason) => {
            MemoryExtError::TimedOut(redactor.redact_and_sanitize(&reason).0)
        }
        other => MemoryExtError::Sdk(other),
    }
}
