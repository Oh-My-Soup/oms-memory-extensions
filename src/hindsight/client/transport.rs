//! DNS-pinned transport dispatch and source-enforced response byte ceilings (`CS-34`, `CS-37`).

use std::{net::SocketAddr, sync::Arc, time::Duration};

use oms_contracts::{HttpBrokerRequest, HttpBrokerResponse};
use oms_sdk::{HttpCredentialBroker, PinnedHttpResponseStream, PinnedHttpStreamError, SdkError};

use crate::{error::MemoryExtError, redaction::MemoryRedactor};

/// Production Hindsight transport. Construction fails unless the broker advertises pinned,
/// source-bounded streaming support; request dispatch never falls back to a buffered broker call.
#[derive(Clone)]
pub(super) struct PinnedTransport {
    broker: Arc<dyn HttpCredentialBroker>,
}

impl PinnedTransport {
    pub(super) fn new(
        broker: Arc<dyn HttpCredentialBroker>,
        redactor: &MemoryRedactor,
    ) -> Result<Self, MemoryExtError> {
        if !broker.supports_pinned_http_stream() {
            return Err(MemoryExtError::PinningDenied(
                redactor
                    .redact_and_sanitize(
                        "Hindsight requires source-bounded execute_http_pinned_stream support",
                    )
                    .0,
            ));
        }
        Ok(Self { broker })
    }

    pub(super) async fn execute_pinned(
        &self,
        broker_request: HttpBrokerRequest,
        pinned_addrs: &[SocketAddr],
        max_response_bytes: usize,
        timeout_ms: u64,
        operation: &str,
        redactor: &MemoryRedactor,
    ) -> Result<HttpBrokerResponse, MemoryExtError> {
        let mut stream = self
            .broker
            .execute_http_pinned_stream(broker_request, pinned_addrs, max_response_bytes)
            .await
            .map_err(|sdk_err| map_broker_sdk_error(sdk_err, redactor))?;
        if let Err(error) = reject_forbidden_redirect(
            stream.head().status,
            stream.head().redirect_count,
            operation,
        ) {
            stream.close();
            return Err(error);
        }
        consume_pinned_stream_response(stream, max_response_bytes, timeout_ms, operation, redactor)
            .await
    }
}

/// Fail closed if upstream reported a forbidden 3xx redirect or followed any redirect hop.
fn reject_forbidden_redirect(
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

/// Collect a source-bounded pinned response under a single absolute body deadline. The SDK stream
/// enforces the same ceiling before growing this consumer's response buffer and requires explicit
/// producer End framing.
async fn consume_pinned_stream_response(
    stream: PinnedHttpResponseStream,
    max_response_bytes: usize,
    timeout_ms: u64,
    operation: &str,
    redactor: &MemoryRedactor,
) -> Result<HttpBrokerResponse, MemoryExtError> {
    stream
        .collect_bounded(max_response_bytes, Duration::from_millis(timeout_ms))
        .await
        .map_err(|error| map_broker_stream_error(error, operation, redactor))
}

fn map_broker_stream_error(
    error: PinnedHttpStreamError,
    operation: &str,
    redactor: &MemoryRedactor,
) -> MemoryExtError {
    match error {
        PinnedHttpStreamError::ResponseTooLarge { limit_bytes, .. } => {
            MemoryExtError::CapacityExceeded(format!(
                "Hindsight streaming response for `{operation}` exceeded max {limit_bytes} bytes"
            ))
        }
        PinnedHttpStreamError::TimedOut(reason) => {
            MemoryExtError::TimedOut(redactor.redact_and_sanitize(&reason).0)
        }
        PinnedHttpStreamError::Sdk(sdk_error) => map_broker_sdk_error(sdk_error, redactor),
    }
}

fn map_broker_sdk_error(sdk_err: SdkError, redactor: &MemoryRedactor) -> MemoryExtError {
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
