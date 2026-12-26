//! Pure content utilities for Hindsight anti-feedback tag stripping, bounded recall query
//! composition, and canonical retention payload extraction.

use oms_contracts::{CanonicalMessage, ContentBlock, MessageRole};
use oms_sdk::sanitize_terminal_text;
use serde::{Deserialize, Serialize};

use crate::{hindsight::client::RecallResult, placement::truncate_chars};

/// Default character ceiling for recall queries sent to Hindsight.
pub const DEFAULT_RECALL_MAX_QUERY_CHARS: usize = 1_600;

/// Hard upper bound on a single retained exchange payload text (bytes).
pub const MAX_RETAINED_EXCHANGE_BYTES: usize = 16 * 1024;

/// Default recall prompt preamble wrapped inside `<memories>` contributions.
pub const DEFAULT_RECALL_PREAMBLE: &str = "Relevant memories from past conversations (prioritize recent when conflicting). Only use memories that are directly useful to continue this conversation; ignore the rest:";

/// Pairs of injected memory tags that MUST be stripped before retaining or composing queries
/// so recalled/curated memory blocks never create a recall-to-retain feedback loop.
const MEMORY_TAG_PAIRS: &[(&str, &str)] = &[
    ("<memories>", "</memories>"),
    ("<mental_models>", "</mental_models>"),
    ("<hindsight_memories>", "</hindsight_memories>"),
    ("<relevant_memories>", "</relevant_memories>"),
];

/// Canonical memory wrapper tag names neutralized when scrubbing untrusted remote fields.
const MEMORY_TAG_NAMES: &[&str] = &[
    "memories",
    "mental_models",
    "hindsight_memories",
    "relevant_memories",
];

/// Maximum iterative passes used to neutralize nested/reconstructed memory tag delimiters.
const MAX_TAG_NEUTRALIZE_PASSES: usize = 8;

/// Maximum span after a memory tag name scanned while looking for a closing `>`.
const MAX_TAG_SPAN_BYTES: usize = 128;

/// Conversational message shape used for Hindsight query composition and transcript framing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HindsightMessage {
    /// Speaker role (`"user"` or `"assistant"`).
    pub role: String,
    /// Plain text content of the message.
    pub content: String,
    /// Optional ISO-8601 timestamp recorded by the originating session entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

/// Extracted text and role metadata parsed from a canonical retention payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedExchange {
    /// Extracted human-readable text.
    pub text: String,
    /// Optional normalized speaker role (`"user"`, `"assistant"`, `"tool"`, etc.).
    pub role: Option<String>,
}

/// Strip `<memories>`, `<mental_models>`, and legacy memory blocks without regex backtracking.
pub fn strip_memory_tags(content: &str) -> String {
    let mut current = content.to_owned();
    for &(open_tag, close_tag) in MEMORY_TAG_PAIRS {
        current = strip_tag_block(&current, open_tag, close_tag);
    }
    current
}

fn strip_tag_block(input: &str, open_tag: &str, close_tag: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut offset = 0usize;
    while let Some(rel_open) = lower.get(offset..).and_then(|rest| rest.find(open_tag)) {
        let open_pos = offset.saturating_add(rel_open);
        if let Some(before) = input.get(offset..open_pos) {
            out.push_str(before);
        }
        let after_open = open_pos.saturating_add(open_tag.len());
        if let Some(rel_close) = lower
            .get(after_open..)
            .and_then(|rest| rest.find(close_tag))
        {
            offset = after_open
                .saturating_add(rel_close)
                .saturating_add(close_tag.len());
        } else {
            // Unclosed memory tag: keep trailing text unmodified after emitting the tag literally.
            if let Some(raw_open) = input.get(open_pos..after_open) {
                out.push_str(raw_open);
            }
            offset = after_open;
        }
    }
    if let Some(tail) = input.get(offset..) {
        out.push_str(tail);
    }
    out
}

/// Strip paired memory tag blocks AND any bare or reconstructed opening/closing memory tag
/// delimiters (ASCII case-insensitively) so untrusted remote text cannot break out of
/// `<memories>` or `<mental_models>` prompt contributions.
pub fn neutralize_memory_tag_delimiters(content: &str) -> String {
    let mut current = strip_memory_tags(content);
    for _ in 0..MAX_TAG_NEUTRALIZE_PASSES {
        let (next, changed) = strip_bare_memory_delimiters_once(&current);
        current = next;
        if !changed {
            return current;
        }
    }
    current.replace('<', "&lt;").replace('>', "&gt;")
}

/// Neutralize memory tag delimiters and collapse newlines/control characters to single spaces
/// for single-line metadata fields (`model.name`, `memory_type`, `mentioned_at`).
pub fn sanitize_inline_metadata(text: &str) -> String {
    let tag_free = neutralize_memory_tag_delimiters(text);
    let mut out = String::with_capacity(tag_free.len());
    let mut pending_space = false;
    for ch in tag_free.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !out.is_empty() {
                pending_space = true;
            }
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}

fn strip_bare_memory_delimiters_once(input: &str) -> (String, bool) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;
    let mut changed = false;

    while pos < bytes.len() {
        if bytes.get(pos).copied() == Some(b'<') {
            if let Some(tag_len) = match_memory_tag_delimiter(input.get(pos..).unwrap_or_default())
            {
                pos = pos.saturating_add(tag_len);
                changed = true;
                continue;
            }
        }
        let Some(ch) = input.get(pos..).and_then(|slice| slice.chars().next()) else {
            break;
        };
        out.push(ch);
        pos = pos.saturating_add(ch.len_utf8());
    }
    (out, changed)
}

fn match_memory_tag_delimiter(slice: &str) -> Option<usize> {
    let bytes = slice.as_bytes();
    if bytes.first().copied() != Some(b'<') {
        return None;
    }
    let mut idx = 1usize;
    while bytes.get(idx).is_some_and(u8::is_ascii_whitespace) {
        idx = idx.saturating_add(1);
    }
    if bytes.get(idx).copied() == Some(b'/') {
        idx = idx.saturating_add(1);
        while bytes.get(idx).is_some_and(u8::is_ascii_whitespace) {
            idx = idx.saturating_add(1);
        }
    }
    let tail = slice.get(idx..)?;
    let matched_name = MEMORY_TAG_NAMES.iter().copied().find(|&name| {
        tail.len() >= name.len()
            && tail
                .get(..name.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(name))
    })?;
    idx = idx.saturating_add(matched_name.len());

    match bytes.get(idx).copied()? {
        b'>' => Some(idx.saturating_add(1)),
        byte if byte.is_ascii_whitespace() || byte == b'/' => {
            let scan_limit = idx.saturating_add(MAX_TAG_SPAN_BYTES).min(bytes.len());
            for pos in idx..scan_limit {
                match bytes.get(pos).copied() {
                    Some(b'>') => return Some(pos.saturating_add(1)),
                    Some(b'<' | b'\n' | b'\r') => return None,
                    _ => {}
                }
            }
            None
        }
        _ => None,
    }
}

/// Return `true` when `content` carries at least one Unicode letter or digit.
///
/// Drops punctuation-only or whitespace-only placeholder turns (`"."`, `"..."`) before retain or
/// recall touches them.
pub fn has_substantive_content(content: &str) -> bool {
    content.chars().any(char::is_alphanumeric)
}

/// Format recall results as a deterministic bullet list for `<memories>` prompt contributions.
///
/// Defensively strips terminal/bidi escapes and memory tag delimiters from recall text and
/// inline metadata (`memory_type`, `mentioned_at`) so untrusted server entries cannot break out
/// of `<memories>` or spoof headings/bullets.
pub fn format_memories(results: &[RecallResult]) -> String {
    if results.is_empty() {
        return String::new();
    }
    let mut blocks = Vec::with_capacity(results.len());
    for item in results {
        let safe_text = neutralize_memory_tag_delimiters(&sanitize_terminal_text(&item.text));
        let trimmed = safe_text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut line = format!("- {trimmed}");
        if let Some(raw_kind) = item.memory_type.as_deref() {
            let kind = sanitize_inline_metadata(&sanitize_terminal_text(raw_kind));
            if !kind.is_empty() {
                line.push_str(" [");
                line.push_str(&kind);
                line.push(']');
            }
        }
        if let Some(raw_ts) = item.mentioned_at.as_deref() {
            let mentioned_at = sanitize_inline_metadata(&sanitize_terminal_text(raw_ts));
            if !mentioned_at.is_empty() {
                line.push_str(" (");
                line.push_str(&mentioned_at);
                line.push(')');
            }
        }
        blocks.push(line);
    }
    blocks.join("\n\n")
}

/// Render recalled results inside a bounded `<memories>` block for `TurnLocalRecall`.
pub fn render_memories_block(preamble: &str, results: &[RecallResult]) -> Option<String> {
    let formatted = format_memories(results);
    if formatted.is_empty() {
        return None;
    }
    let safe_preamble = neutralize_memory_tag_delimiters(&sanitize_terminal_text(preamble));
    Some(format!(
        "<memories>\n{}\n\n{formatted}\n</memories>",
        safe_preamble.trim()
    ))
}

/// Compose and bound a recall query from the latest user prompt plus up to `recall_context_turns`
/// trailing user-bounded turns from `messages`, always preserving the latest prompt.
pub fn compose_recall_query(
    latest_query: &str,
    messages: &[HindsightMessage],
    recall_context_turns: usize,
    max_chars: usize,
) -> String {
    let latest_clean = strip_memory_tags(latest_query).trim().to_owned();
    if latest_clean.is_empty() {
        return String::new();
    }
    if recall_context_turns <= 1 || messages.is_empty() {
        return truncate_query_only(&latest_clean, max_chars);
    }

    let sliced = slice_last_turns_by_user_boundary(messages, recall_context_turns);
    let trailing_user_idx = sliced.iter().rposition(|msg| msg.role == "user");

    let mut context_entries = Vec::new();
    for (idx, msg) in sliced.iter().enumerate() {
        let clean = strip_memory_tags(&msg.content).trim().to_owned();
        if clean.is_empty() || (msg.role == "assistant" && !has_substantive_content(&clean)) {
            continue;
        }
        if trailing_user_idx == Some(idx) && clean == latest_clean {
            continue;
        }
        let indented = indent_role_prefixes(&clean);
        context_entries.push(format!("{}: {indented}", msg.role));
    }

    if context_entries.is_empty() {
        return truncate_query_only(&latest_clean, max_chars);
    }

    let header = "Prior context:\n\n";
    let suffix = format!("\n\n{latest_clean}");
    if max_chars == 0 {
        return format!("{header}{}{suffix}", context_entries.join("\n"));
    }

    let suffix_chars = suffix.chars().count();
    let header_chars = header.chars().count();
    if header_chars.saturating_add(suffix_chars) >= max_chars {
        return truncate_query_only(&latest_clean, max_chars);
    }

    let mut kept_reversed = Vec::new();
    let mut used = header_chars.saturating_add(suffix_chars);
    for entry in context_entries.iter().rev() {
        let sep_len = usize::from(!kept_reversed.is_empty());
        let entry_chars = entry.chars().count();
        let next_used = used.saturating_add(sep_len).saturating_add(entry_chars);
        if next_used > max_chars {
            break;
        }
        used = next_used;
        kept_reversed.push(entry.as_str());
    }
    if kept_reversed.is_empty() {
        return truncate_query_only(&latest_clean, max_chars);
    }
    kept_reversed.reverse();
    format!("{header}{}{suffix}", kept_reversed.join("\n"))
}

fn truncate_query_only(latest: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return latest.to_owned();
    }
    truncate_chars(latest, max_chars).to_owned()
}

fn slice_last_turns_by_user_boundary(
    messages: &[HindsightMessage],
    turns: usize,
) -> &[HindsightMessage] {
    if messages.is_empty() || turns == 0 {
        return &[];
    }
    let mut seen = 0usize;
    for (idx, msg) in messages.iter().enumerate().rev() {
        if msg.role == "user" {
            seen = seen.saturating_add(1);
            if seen >= turns {
                return messages.get(idx..).unwrap_or(messages);
            }
        }
    }
    messages
}

fn indent_role_prefixes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
            if line.starts_with("user: ")
                || line.starts_with("assistant: ")
                || line.starts_with("system: ")
                || line.starts_with("tool: ")
            {
                out.push_str("  ");
            }
        }
        out.push_str(line);
    }
    out
}

/// Format conversational messages into a Hindsight retention transcript with `[role: ...]` markers.
pub fn format_retention_transcript(
    messages: &[HindsightMessage],
    retain_full_window: bool,
    include_timestamps: bool,
) -> Option<(String, usize)> {
    if messages.is_empty() {
        return None;
    }
    let target = if retain_full_window {
        messages
    } else {
        let last_user_idx = messages.iter().rposition(|msg| msg.role == "user")?;
        messages.get(last_user_idx..).unwrap_or(messages)
    };

    let mut parts = Vec::new();
    for msg in target {
        let clean = strip_memory_tags(&msg.content).trim().to_owned();
        if !has_substantive_content(&clean) {
            continue;
        }
        let header = format!("[role: {}]", msg.role);
        let stamped = if include_timestamps {
            match msg.timestamp.as_deref().map(str::trim) {
                Some(ts) if !ts.is_empty() => format!("{header}\n[timestamp: {ts}]"),
                _ => header,
            }
        } else {
            header
        };
        parts.push(format!("{stamped}\n{clean}\n[{}:end]", msg.role));
    }

    if parts.is_empty() {
        return None;
    }
    let transcript = parts.join("\n\n");
    if transcript.trim().len() < 10 {
        return None;
    }
    Some((transcript, parts.len()))
}

/// Extract clean conversational user/assistant text from a canonical retention payload.
///
/// Tool outputs and untrusted tool-call payloads are deliberately excluded so external web
/// pages or foreign files cannot poison long-term memory recall.
pub fn extract_exchange_payload(bytes: &[u8]) -> Option<ExtractedExchange> {
    if bytes.is_empty() {
        return None;
    }

    if let Ok(canonical) = serde_json::from_slice::<CanonicalMessage>(bytes) {
        let role = match canonical.role {
            MessageRole::User => "user",
            MessageRole::Assistant => "assistant",
            MessageRole::System | MessageRole::Developer | MessageRole::Tool => return None,
        };
        let mut text_parts = Vec::new();
        for block in &canonical.content {
            if let ContentBlock::Text { text } = block {
                let clean = strip_memory_tags(text).trim().to_owned();
                if has_substantive_content(&clean) {
                    text_parts.push(clean);
                }
            }
        }
        if text_parts.is_empty() {
            return None;
        }
        return Some(ExtractedExchange {
            text: text_parts.join("\n"),
            role: Some(role.to_owned()),
        });
    }

    let utf8 = std::str::from_utf8(bytes).ok()?;
    let trimmed = utf8.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let obj = value.as_object()?;
        let role = obj
            .get("role")
            .and_then(serde_json::Value::as_str)
            .map(str::to_ascii_lowercase);
        if matches!(role.as_deref(), Some("tool" | "system")) {
            return None;
        }
        for field in ["content", "text", "summary"] {
            if let Some(raw_text) = obj.get(field).and_then(serde_json::Value::as_str) {
                let clean = strip_memory_tags(raw_text).trim().to_owned();
                if has_substantive_content(&clean) {
                    return Some(ExtractedExchange { text: clean, role });
                }
            }
        }
        return None;
    }

    let clean = strip_memory_tags(trimmed).trim().to_owned();
    if !has_substantive_content(&clean) {
        return None;
    }
    Some(ExtractedExchange {
        text: clean,
        role: None,
    })
}
