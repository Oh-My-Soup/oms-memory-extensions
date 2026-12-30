//! Friction-gated decision extractor port and host-enforced verbatim evidence admission gate.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    error::MemoryExtError,
    placement::truncate_chars,
    redaction::MemoryRedactor,
    sharpshooter::types::{
        DecisionDelta, DecisionDeltaKind, DecisionDeltaSource, FrictionSignals,
        SHARPSHOOTER_MAX_DELTA_BYTES, SHARPSHOOTER_MIN_PROMPT_CHARS_FLOOR,
    },
};

/// Maximum characters preserved from the preceding human turn for referent disambiguation.
const MAX_PREVIOUS_HUMAN_CHARS: usize = 400;

/// Maximum characters preserved from the preceding assistant turn for option disambiguation.
const MAX_ASSISTANT_CONTEXT_CHARS: usize = 800;

/// Bounded prompt envelope supplied to a [`FrictionExtractorPort`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionEnvelope {
    /// Trimmed triggering user prompt.
    pub prompt: String,
    /// Optional bounded preceding user prompt (code fences stripped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_human: Option<String>,
    /// Optional bounded preceding assistant context (code fences stripped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_context: Option<String>,
}

/// Untrusted candidate decision delta returned by a [`FrictionExtractorPort`] before host
/// admission validation and secret redaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionCandidate {
    /// Proposed decision category.
    pub kind: DecisionDeltaKind,
    /// Proposed timeless normative statement.
    pub statement: String,
    /// Optional rejected alternative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_alternative: Option<String>,
    /// Optional short rationale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
    /// Provenance of the proposed decision.
    pub source: DecisionDeltaSource,
    /// Verbatim substring of the triggering user prompt required by the host admission gate.
    pub evidence: String,
    /// Friction hints assessed by the extractor.
    pub friction: FrictionSignals,
}

/// Pluggable async port extracting candidate project-decision deltas from a user prompt envelope.
///
/// Decouples Sharpshooter from any specific LLM provider crate so the runtime can inject a
/// lightweight model or deterministic offline extractor without module-to-module dependencies.
#[async_trait]
pub trait FrictionExtractorPort: Send + Sync {
    /// Inspect `envelope` and propose zero or more candidate decision deltas.
    async fn extract(
        &self,
        envelope: &ExtractionEnvelope,
    ) -> Result<Vec<ExtractionCandidate>, MemoryExtError>;
}

/// No-op [`FrictionExtractorPort`] that emits zero deltas (safe default for offline/read-only setups).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopFrictionExtractor;

#[async_trait]
impl FrictionExtractorPort for NoopFrictionExtractor {
    async fn extract(
        &self,
        _envelope: &ExtractionEnvelope,
    ) -> Result<Vec<ExtractionCandidate>, MemoryExtError> {
        Ok(Vec::new())
    }
}

/// Build a bounded [`ExtractionEnvelope`] if `current_prompt` passes slash-command and minimum
/// character-length gates.
pub fn build_extraction_envelope(
    current_prompt: &str,
    previous_human: Option<&str>,
    assistant_context: Option<&str>,
    min_prompt_chars: usize,
) -> Option<ExtractionEnvelope> {
    let trimmed = current_prompt.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') {
        return None;
    }
    let floor = min_prompt_chars.max(SHARPSHOOTER_MIN_PROMPT_CHARS_FLOOR);
    if trimmed.chars().count() < floor {
        return None;
    }

    let prev =
        previous_human.and_then(|text| clean_envelope_context(text, MAX_PREVIOUS_HUMAN_CHARS));
    let assistant = assistant_context
        .and_then(|text| clean_envelope_context(text, MAX_ASSISTANT_CONTEXT_CHARS));
    Some(ExtractionEnvelope {
        prompt: trimmed.to_owned(),
        previous_human: prev,
        assistant_context: assistant,
    })
}

/// Host-enforced admission gate for an untrusted [`ExtractionCandidate`].
///
/// Enforces:
/// 1. Non-empty trimmed `statement`.
/// 2. Non-empty `evidence` that MUST appear verbatim as an exact substring of `triggering_prompt`.
/// 3. Secret redaction via `oms-redaction-kernel` and terminal control sanitization across all
///    fields before persisting to the delta queue.
/// 4. Serialized byte size strictly within [`SHARPSHOOTER_MAX_DELTA_BYTES`].
pub fn admit_delta(
    candidate: &ExtractionCandidate,
    triggering_prompt: &str,
    session_id: &str,
    timestamp_ms: u64,
    redactor: &MemoryRedactor,
) -> Option<DecisionDelta> {
    let raw_statement = candidate.statement.trim();
    if raw_statement.is_empty() {
        return None;
    }
    if candidate.evidence.is_empty() || !triggering_prompt.contains(&candidate.evidence) {
        return None;
    }

    let (clean_statement, _) = redactor.redact_and_sanitize(raw_statement);
    let statement = clean_statement.trim().to_owned();
    if statement.is_empty() {
        return None;
    }

    let (clean_evidence, _) = redactor.redact_and_sanitize(&candidate.evidence);
    if clean_evidence.is_empty() {
        return None;
    }

    let rejected_alternative = candidate
        .rejected_alternative
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(|text| redactor.redact_and_sanitize(text).0.trim().to_owned())
        .filter(|text| !text.is_empty());

    let rationale = candidate
        .rationale
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(|text| redactor.redact_and_sanitize(text).0.trim().to_owned())
        .filter(|text| !text.is_empty());

    let (clean_session, _) = redactor.redact_and_sanitize(session_id.trim());
    let final_session = if clean_session.is_empty() {
        "session".to_owned()
    } else {
        clean_session
    };

    let delta = DecisionDelta {
        version: 1,
        kind: candidate.kind,
        statement,
        rejected_alternative,
        rationale,
        source: candidate.source,
        evidence: clean_evidence,
        friction: candidate.friction,
        session_id: final_session,
        timestamp_ms,
    };

    let encoded_len = serde_json::to_vec(&delta).ok()?.len();
    if encoded_len > SHARPSHOOTER_MAX_DELTA_BYTES {
        return None;
    }
    Some(delta)
}

fn clean_envelope_context(text: &str, max_chars: usize) -> Option<String> {
    let without_code = strip_fenced_code_blocks(text);
    let collapsed = collapse_whitespace(&without_code);
    if collapsed.is_empty() {
        return None;
    }
    Some(truncate_chars(&collapsed, max_chars).to_owned())
}

fn strip_fenced_code_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut active_fence: Option<&str> = None;

    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(fence) = active_fence {
            if trimmed.starts_with(fence) {
                active_fence = None;
            }
            continue;
        }
        if trimmed.starts_with("```") {
            active_fence = Some("```");
            out.push_str(" [code omitted] ");
            continue;
        }
        if trimmed.starts_with("~~~") {
            active_fence = Some("~~~");
            out.push_str(" [code omitted] ");
            continue;
        }
        out.push_str(line);
        out.push(' ');
    }
    out
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}
