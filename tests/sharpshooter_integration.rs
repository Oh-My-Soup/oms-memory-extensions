//! Integration tests for Sharpshooter friction-gated project decision memory, host-enforced
//! verbatim evidence admission, confined atomic delta queue, consolidation invariants, and
//! hard scope erasure.

#![cfg(feature = "sharpshooter")]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, CanonicalMessage, ContentBlock, ContentDigest, ExecutionContextScope,
    IdempotencyKey, MessageRole, ModuleId, PromptRegion, RetentionRecord, RetentionStatus,
    SessionId, TurnId,
};
use oms_memory_extensions::{
    MemoryExtError, MemoryRedactor,
    sharpshooter::{
        ConsolidationInput, ConsolidationModelOutput, ConsolidationModelPort, ConsolidationOutcome,
        ConsolidationSkipReason, ConsolidationTrigger, DecisionConsolidator, DecisionDelta,
        DecisionDeltaKind, DecisionDeltaQueue, DecisionDeltaSource, DecisionMemoryFile,
        ExtractionCandidate, ExtractionEnvelope, FrictionExtractorPort, FrictionSignals,
        ReplacementFile, SHARPSHOOTER_MAX_FILE_LINES, SharpshooterConfig, SharpshooterMemorySystem,
        SharpshooterState, admit_delta, build_extraction_envelope,
        validate_and_redact_replacements,
    },
};
use oms_sdk::{FixedClock, MemorySystem, SdkError};
use tempfile::TempDir;

struct StaticExtractor {
    candidates: Vec<ExtractionCandidate>,
    calls: AtomicUsize,
}

impl StaticExtractor {
    fn new(candidates: Vec<ExtractionCandidate>) -> Self {
        Self {
            candidates,
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl FrictionExtractorPort for StaticExtractor {
    async fn extract(
        &self,
        _envelope: &ExtractionEnvelope,
    ) -> Result<Vec<ExtractionCandidate>, MemoryExtError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.candidates.clone())
    }
}

struct FailingConsolidationModel;

#[async_trait]
impl ConsolidationModelPort for FailingConsolidationModel {
    async fn consolidate(
        &self,
        _input: &ConsolidationInput,
    ) -> Result<ConsolidationModelOutput, MemoryExtError> {
        Err(MemoryExtError::Internal(
            "model timeout with leaked token sk-proj-consolidationsecret12345".to_owned(),
        ))
    }
}

fn project_scope(seed: &[u8], label: &str) -> ExecutionContextScope {
    ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(seed),
        label: Some(label.to_owned()),
    }
}

fn make_retention_record(
    module_id: &str,
    key: &str,
    payload: &[u8],
    created_at_unix_ms: u64,
) -> RetentionRecord {
    let digest = ContentDigest::sha256_of(payload);
    RetentionRecord {
        idempotency_key: IdempotencyKey::new(key).expect("key"),
        exchange_entry_id: 1,
        module_id: ModuleId::new(module_id).expect("module id"),
        session_id: SessionId::new(3),
        branch_id: BranchId::new(1),
        status: RetentionStatus::RetentionRequested,
        payload_ref: BlobRef::from_sha256_digest(&digest),
        created_at_unix_ms,
        acknowledged_at_unix_ms: None,
    }
}

#[test]
fn friction_extractor_admission_enforces_verbatim_evidence_and_redacts_secrets() {
    let redactor = MemoryRedactor::new(vec!["custom-project-secret-1234".to_owned()]);
    let prompt = "No, stop using raw std::fs! Always route writes through private::replace_file (not custom-project-secret-1234).";

    // Fabricated / paraphrased evidence not verbatim in prompt MUST be rejected fail-closed.
    let fabricated = ExtractionCandidate {
        kind: DecisionDeltaKind::ArchitectureDecision,
        statement: "Route writes through private::replace_file".to_owned(),
        rejected_alternative: Some("raw std::fs".to_owned()),
        rationale: None,
        source: DecisionDeltaSource::ExplicitUser,
        evidence: "always use atomic replacement".to_owned(),
        friction: FrictionSignals {
            corrective: true,
            regression: false,
            subtle: false,
        },
    };
    assert!(admit_delta(&fabricated, prompt, "sess-1", 1_000, &redactor).is_none());

    // Verbatim evidence passes admission and scrubs secrets before persisting.
    let valid = ExtractionCandidate {
        kind: DecisionDeltaKind::ArchitectureDecision,
        statement: "Always route writes through private::replace_file with sk-proj-abc123456789012"
            .to_owned(),
        rejected_alternative: Some("raw std::fs".to_owned()),
        rationale: Some("avoid custom-project-secret-1234 leaks".to_owned()),
        source: DecisionDeltaSource::ExplicitUser,
        evidence: "Always route writes through private::replace_file".to_owned(),
        friction: FrictionSignals {
            corrective: true,
            regression: false,
            subtle: true,
        },
    };
    let admitted = admit_delta(&valid, prompt, "sess-1", 1_000, &redactor).expect("admitted");
    assert!(!admitted.statement.contains("sk-proj-abc123456789012"));
    assert!(admitted.statement.contains("[REDACTED]"));
    assert!(
        !admitted
            .rationale
            .as_deref()
            .unwrap_or_default()
            .contains("custom-project-secret-1234")
    );
}

#[test]
fn extraction_envelope_filters_slash_commands_short_prompts_and_strips_code_fences() {
    assert!(build_extraction_envelope("/memory stats", None, None, 2).is_none());
    assert!(build_extraction_envelope("y", None, None, 2).is_none());
    assert!(build_extraction_envelope("short", None, None, 10).is_none());

    let envelope = build_extraction_envelope(
        "Use option 2 for all new modules going forward",
        Some("Prior prompt\n```rust\nfn secret() {}\n```\nafter fence"),
        Some("Options:\n~~~\ncode block\n~~~\nOption 1 vs Option 2"),
        8,
    )
    .expect("valid envelope");

    assert_eq!(
        envelope.prompt,
        "Use option 2 for all new modules going forward"
    );
    let prev = envelope.previous_human.expect("previous_human");
    assert!(prev.contains("[code omitted]"));
    assert!(!prev.contains("fn secret()"));
    let assistant = envelope.assistant_context.expect("assistant_context");
    assert!(assistant.contains("[code omitted]"));
    assert!(!assistant.contains("code block"));
}

#[test]
fn decision_delta_queue_persists_atomically_orders_chronologically_and_enforces_caps() {
    let dir = TempDir::new().expect("tempdir");
    let scope = project_scope(b"queue-repo", "queue");
    let queue = DecisionDeltaQueue::open(dir.path().join("queue"), 3, 2).expect("open queue");

    let make_delta = |session: &str, ts: u64, stmt: &str| DecisionDelta {
        version: 1,
        kind: DecisionDeltaKind::Constraint,
        statement: stmt.to_owned(),
        rejected_alternative: None,
        rationale: None,
        source: DecisionDeltaSource::ExplicitUser,
        evidence: stmt.to_owned(),
        friction: FrictionSignals {
            corrective: true,
            regression: false,
            subtle: false,
        },
        session_id: session.to_owned(),
        timestamp_ms: ts,
    };

    let tok_b = queue
        .enqueue(&scope, &make_delta("sess/b", 200, "second"))
        .expect("enqueue b");
    let tok_a2 = queue
        .enqueue(&scope, &make_delta("sess/a", 150, "first-later"))
        .expect("enqueue a2");
    let tok_a1 = queue
        .enqueue(&scope, &make_delta("sess/a", 100, "first-earlier"))
        .expect("enqueue a1");

    // Scope cap (3) must fail closed on 4th delta.
    let cap_err = queue
        .enqueue(&scope, &make_delta("sess/c", 300, "overflow"))
        .expect_err("scope cap must reject");
    assert!(matches!(cap_err, MemoryExtError::CapacityExceeded(_)));

    let groups = queue.list_grouped(&scope).expect("list grouped");
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].session_id, "sess-a");
    assert_eq!(groups[0].deltas[0].delta.statement, "first-earlier");
    assert_eq!(groups[0].deltas[1].delta.statement, "first-later");
    assert_eq!(groups[1].session_id, "sess-b");

    // Per-session cap (2) must fail closed after freeing a slot in another session.
    assert_eq!(queue.consume(&scope, &[tok_b]).expect("consume b"), 1);
    let sess_cap_err = queue
        .enqueue(&scope, &make_delta("sess/a", 175, "session overflow"))
        .expect_err("session cap must reject");
    assert!(matches!(sess_cap_err, MemoryExtError::CapacityExceeded(_)));

    assert_eq!(
        queue.consume(&scope, &[tok_a1, tok_a2]).expect("consume a"),
        2
    );
    assert_eq!(queue.depth(&scope).expect("depth"), 0);
}

#[tokio::test]
async fn decision_consolidator_gates_on_friction_enforces_120_line_ceiling_and_blocks_full_wipe() {
    let dir = TempDir::new().expect("tempdir");
    let scope = project_scope(b"cons-repo", "cons");
    let clock = Arc::new(FixedClock::new(1_000_000));

    let extractor = Arc::new(StaticExtractor::new(vec![
        // No friction signals -> MUST NOT be promoted into decision files.
        ExtractionCandidate {
            kind: DecisionDeltaKind::ArchitectureDecision,
            statement: "Trivial non-friction note".to_owned(),
            rejected_alternative: None,
            rationale: None,
            source: DecisionDeltaSource::ExplicitUser,
            evidence: "keep things tidy".to_owned(),
            friction: FrictionSignals {
                corrective: false,
                regression: false,
                subtle: false,
            },
        },
        // Corrective friction -> MUST be promoted to architecture.md.
        ExtractionCandidate {
            kind: DecisionDeltaKind::ArchitectureDecision,
            statement: "Use DNS-pinned HTTP brokers for every outbound memory call".to_owned(),
            rejected_alternative: Some("raw reqwest".to_owned()),
            rationale: Some("blocks DNS rebinding".to_owned()),
            source: DecisionDeltaSource::ExplicitUser,
            evidence: "Always pin DNS".to_owned(),
            friction: FrictionSignals {
                corrective: true,
                regression: false,
                subtle: false,
            },
        },
    ]));

    let system = SharpshooterMemorySystem::open_deterministic(
        dir.path().join("state"),
        SharpshooterConfig::default(),
        extractor,
    )
    .expect("open")
    .with_clock(clock);

    let tokens = system
        .extract_and_enqueue(
            &scope,
            "s-1",
            "Please keep things tidy. Always pin DNS on outbound memory requests.",
            None,
            None,
        )
        .await
        .expect("extract");
    assert_eq!(tokens.len(), 2);

    let outcome = system
        .consolidate_scope(&scope, true)
        .await
        .expect("consolidate");
    assert!(matches!(
        outcome,
        ConsolidationOutcome::Applied {
            sessions: 1,
            deltas: 2,
            ..
        }
    ));
    assert_eq!(system.queue().depth(&scope).expect("queue emptied"), 0);

    let snapshots = system.read_file_snapshots(&scope).expect("snapshots");
    let arch = &snapshots[0];
    assert_eq!(arch.file, DecisionMemoryFile::Architecture);
    assert!(arch.content.contains("Use DNS-pinned HTTP brokers"));
    assert!(!arch.content.contains("Trivial non-friction note"));

    // Validation unit checks: >120 lines rejected, duplicate files rejected, full wipe rejected.
    let mut existing = BTreeMap::new();
    existing.insert(DecisionMemoryFile::Architecture, arch.content.clone());
    existing.insert(DecisionMemoryFile::Product, String::new());
    existing.insert(DecisionMemoryFile::Style, String::new());

    let too_many_lines = (0..=SHARPSHOOTER_MAX_FILE_LINES)
        .map(|idx| format!("- line {idx}"))
        .collect::<Vec<_>>()
        .join("\n");
    let line_err = validate_and_redact_replacements(
        &[ReplacementFile {
            file: DecisionMemoryFile::Architecture,
            content: too_many_lines,
        }],
        &existing,
        &MemoryRedactor::default(),
    )
    .expect_err("121 lines must exceed hard ceiling");
    assert!(matches!(line_err, MemoryExtError::CapacityExceeded(_)));

    let wipe_err = validate_and_redact_replacements(
        &[ReplacementFile {
            file: DecisionMemoryFile::Architecture,
            content: String::new(),
        }],
        &existing,
        &MemoryRedactor::default(),
    )
    .expect_err("all-empty replacement must not wipe non-empty memory");
    assert!(matches!(wipe_err, MemoryExtError::InvalidArgument(_)));
}

#[tokio::test]
async fn decision_consolidator_applies_exponential_backoff_after_consecutive_failures() {
    let dir = TempDir::new().expect("tempdir");
    let scope = project_scope(b"backoff-repo", "backoff");
    let clock = Arc::new(FixedClock::new(10_000_000));

    let system = SharpshooterMemorySystem::open(
        dir.path().join("state"),
        SharpshooterConfig {
            interval_minutes: 5,
            ..SharpshooterConfig::default()
        },
        Arc::new(StaticExtractor::new(Vec::new())),
        Arc::new(FailingConsolidationModel),
    )
    .expect("open")
    .with_clock(clock.clone());

    let delta = DecisionDelta {
        version: 1,
        kind: DecisionDeltaKind::StyleDecision,
        statement: "Prefer behavior-named tests".to_owned(),
        rejected_alternative: None,
        rationale: None,
        source: DecisionDeltaSource::ExplicitUser,
        evidence: "behavior-named tests".to_owned(),
        friction: FrictionSignals {
            corrective: true,
            regression: false,
            subtle: false,
        },
        session_id: "sess-backoff".to_owned(),
        timestamp_ms: 10_000_000,
    };
    system.enqueue_delta(&scope, delta).expect("enqueue");

    // Failure #1 -> backoff = 5m (300_000 ms), error message redacted in state.json.
    assert!(system.consolidate_scope(&scope, false).await.is_err());
    let state_1 = system.consolidator().read_state(&scope).expect("state 1");
    let err_1 = state_1.last_error.as_ref().expect("recorded error 1");
    assert_eq!(err_1.failures, 1);
    assert!(!err_1.message.contains("sk-proj-consolidationsecret12345"));
    assert!(err_1.message.contains("[REDACTED]"));
    assert_eq!(
        DecisionConsolidator::next_consolidation_at_ms(&state_1, 5),
        10_000_000 + 300_000
    );

    // Before backoff elapses, non-forced consolidation skips with NotDue.
    clock.set_unix_ms(10_000_000 + 100_000);
    assert_eq!(
        system.consolidate_scope(&scope, false).await.expect("skip"),
        ConsolidationOutcome::Skipped(ConsolidationSkipReason::NotDue)
    );

    // Failure #2 -> backoff doubles to 10m (600_000 ms).
    clock.set_unix_ms(10_000_000 + 300_000);
    assert!(system.consolidate_scope(&scope, false).await.is_err());
    let state_2: SharpshooterState = system.consolidator().read_state(&scope).expect("state 2");
    assert_eq!(
        DecisionConsolidator::next_consolidation_at_ms(&state_2, 5),
        10_300_000 + 600_000
    );
}

#[test]
fn decision_consolidator_redacts_secrets_before_writing_decision_files() {
    let redactor = MemoryRedactor::new(vec!["secret-api-literal-xyz".to_owned()]);
    let validated = validate_and_redact_replacements(
        &[ReplacementFile {
            file: DecisionMemoryFile::Style,
            content:
                "- Never commit ghp_abcdefghijklmnopqrstuvwxyz123456 or secret-api-literal-xyz\n"
                    .to_owned(),
        }],
        &BTreeMap::new(),
        &redactor,
    )
    .expect("validated");

    let written = &validated[0].content;
    assert!(!written.contains("ghp_abcdefghijklmnopqrstuvwxyz123456"));
    assert!(!written.contains("secret-api-literal-xyz"));
    assert!(written.contains("[REDACTED]"));
}

#[tokio::test]
async fn sharpshooter_memory_system_emits_session_start_contributions_and_deduplicates_retains() {
    let dir = TempDir::new().expect("tempdir");
    let scope = project_scope(b"sys-repo", "sys");
    let clock = Arc::new(FixedClock::new(20_000));

    let extractor = Arc::new(StaticExtractor::new(vec![ExtractionCandidate {
        kind: DecisionDeltaKind::ProductDecision,
        statement: "Never silently coerce unsupported sampling options".to_owned(),
        rejected_alternative: Some("silent drop".to_owned()),
        rationale: Some("fail closed on decoding bounds".to_owned()),
        source: DecisionDeltaSource::ExplicitUser,
        evidence: "Never silently coerce unsupported sampling options".to_owned(),
        friction: FrictionSignals {
            corrective: false,
            regression: true,
            subtle: false,
        },
    }]));

    let cfg = SharpshooterConfig {
        consolidation_trigger: ConsolidationTrigger::OnRetainImmediate,
        ..SharpshooterConfig::default()
    };
    let system = SharpshooterMemorySystem::open_deterministic(
        dir.path().join("state"),
        cfg,
        extractor.clone(),
    )
    .expect("open")
    .with_clock(clock);

    let msg = CanonicalMessage {
        entry_id: 1,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Regression: Never silently coerce unsupported sampling options in providers."
                .to_owned(),
        }],
        created_at_unix_ms: 20_000,
        injection_receipts: Vec::new(),
    };
    let payload = serde_json::to_vec(&msg).expect("serialize");
    let record = make_retention_record(
        system.module_identity().module_id.as_str(),
        "ss-ret-1",
        &payload,
        20_000,
    );

    system
        .retain_exchange(record.clone(), &payload, &scope)
        .await
        .expect("retain 1");
    // Duplicate retention record with the same idempotency_key must be a no-op.
    system
        .retain_exchange(record, &payload, &scope)
        .await
        .expect("retain dup");
    assert_eq!(extractor.calls.load(Ordering::SeqCst), 1);

    let contributions = system
        .retrieve_contributions(SessionId::new(3), BranchId::new(1), "sampling", &scope)
        .await
        .expect("retrieve");
    assert_eq!(contributions.len(), 1);
    assert_eq!(contributions[0].placement, PromptRegion::SessionStartMemory);

    let bytes = system
        .load_contribution_bytes_scoped(&scope, &contributions[0].content_ref)
        .expect("load blob");
    let text = String::from_utf8(bytes).expect("utf8");
    assert!(text.contains("## product"));
    assert!(text.contains("Never silently coerce unsupported sampling options"));

    let hits = system.search(&scope, "sampling", 10).expect("search");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].file, DecisionMemoryFile::Product);
}

#[tokio::test]
async fn sharpshooter_memory_system_hard_erases_scope_files_queue_and_blobs_and_blocks_stale_retains()
 {
    let dir = TempDir::new().expect("tempdir");
    let scope = project_scope(b"ss-erase-repo", "ss-erase");
    let clock = Arc::new(FixedClock::new(30_000));

    let extractor = Arc::new(StaticExtractor::new(vec![ExtractionCandidate {
        kind: DecisionDeltaKind::StyleDecision,
        statement: "Avoid foo/mod.rs modules".to_owned(),
        rejected_alternative: Some("mod.rs".to_owned()),
        rationale: None,
        source: DecisionDeltaSource::ExplicitUser,
        evidence: "Avoid foo/mod.rs modules".to_owned(),
        friction: FrictionSignals {
            corrective: true,
            regression: false,
            subtle: false,
        },
    }]));

    let system = SharpshooterMemorySystem::open_deterministic(
        dir.path().join("state"),
        SharpshooterConfig {
            consolidation_trigger: ConsolidationTrigger::OnRetainImmediate,
            ..SharpshooterConfig::default()
        },
        extractor,
    )
    .expect("open")
    .with_clock(clock.clone());

    let msg = CanonicalMessage {
        entry_id: 1,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Avoid foo/mod.rs modules in this codebase.".to_owned(),
        }],
        created_at_unix_ms: 25_000,
        injection_receipts: Vec::new(),
    };
    let payload = serde_json::to_vec(&msg).expect("serialize");
    let record = make_retention_record(
        system.module_identity().module_id.as_str(),
        "ss-erase-key",
        &payload,
        25_000,
    );

    system
        .retain_exchange(record.clone(), &payload, &scope)
        .await
        .expect("retain");
    let contributions = system
        .retrieve_contributions(SessionId::new(3), BranchId::new(1), "mod.rs", &scope)
        .await
        .expect("retrieve");
    assert_eq!(contributions.len(), 1);
    let old_blob = contributions[0].content_ref.clone();

    // Also queue one unconsolidated delta so erasure wipes both files and queue.
    system
        .enqueue_delta(
            &scope,
            DecisionDelta {
                version: 1,
                kind: DecisionDeltaKind::Constraint,
                statement: "Pending delta to erase".to_owned(),
                rejected_alternative: None,
                rationale: None,
                source: DecisionDeltaSource::ExplicitUser,
                evidence: "Pending delta".to_owned(),
                friction: FrictionSignals {
                    corrective: false,
                    regression: false,
                    subtle: true,
                },
                session_id: "pending-sess".to_owned(),
                timestamp_ms: 26_000,
            },
        )
        .expect("enqueue pending");
    assert_eq!(system.queue().depth(&scope).expect("depth"), 1);

    clock.set_unix_ms(40_000);
    system.delete_scope(&scope).await.expect("delete_scope");

    assert_eq!(system.queue().depth(&scope).expect("depth after erase"), 0);
    assert_eq!(
        system
            .retrieve_contributions(SessionId::new(3), BranchId::new(1), "mod.rs", &scope)
            .await
            .expect("empty retrieve"),
        Vec::new()
    );
    assert!(
        system
            .load_contribution_bytes_scoped(&scope, &old_blob)
            .is_err()
    );
    assert_eq!(
        system.search(&scope, "mod.rs", 10).expect("search"),
        Vec::new()
    );
    assert!(
        !system
            .is_retained(&scope, "ss-erase-key")
            .expect("retained")
    );
    assert_eq!(
        system.scope_erased_at_ms(&scope).expect("erased at"),
        Some(40_000)
    );

    // Replaying a stale retention record created before hard erasure MUST return MemoryDeleted.
    let stale_err = system
        .retain_exchange(record, &payload, &scope)
        .await
        .expect_err("stale retain must fail closed");
    assert!(matches!(stale_err, SdkError::MemoryDeleted(_)));
}

#[cfg(unix)]
#[tokio::test]
async fn sharpshooter_storage_rejects_symlink_escape_on_queue_and_decision_files() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new().expect("tempdir");
    let outside = TempDir::new().expect("outside");
    let victim = outside.path().join("architecture.md");
    std::fs::write(&victim, b"untouched").expect("seed victim");

    let state_dir = dir.path().join("state");
    let system = SharpshooterMemorySystem::open_deterministic(
        &state_dir,
        SharpshooterConfig::default(),
        Arc::new(StaticExtractor::new(Vec::new())),
    )
    .expect("open");

    let scope = project_scope(b"symlink-repo", "symlink");
    let scope_dir = state_dir
        .join("scopes")
        .join(oms_memory_extensions::scope_dir_key(&scope));
    oms_platform_user::private::create_trusted_dir(&scope_dir).expect("create scope dir");
    symlink(&victim, scope_dir.join("architecture.md")).expect("plant symlink");

    let read_err = system
        .read_file_snapshots(&scope)
        .expect_err("symlink decision file must be rejected");
    assert!(matches!(read_err, MemoryExtError::SymlinkBlocked { .. }));

    let delete_err = system
        .delete_scope(&scope)
        .await
        .expect_err("symlink inside scope must block erasure instead of escaping");
    assert!(matches!(delete_err, SdkError::CapabilityDenied(_)));
    assert_eq!(std::fs::read(&victim).expect("victim intact"), b"untouched");
}

#[tokio::test]
async fn sharpshooter_rejects_mismatched_module_id_and_tampered_payload_digest_fail_closed() {
    let dir = TempDir::new().expect("tempdir");
    let scope = project_scope(b"fail-closed-ss", "fail-closed");
    let system = SharpshooterMemorySystem::open_deterministic(
        dir.path().join("state"),
        SharpshooterConfig::default(),
        Arc::new(StaticExtractor::new(Vec::new())),
    )
    .expect("open");

    let bad_mod = make_retention_record("oms/other-module", "ss-k1", b"payload", 100);
    assert!(matches!(
        system.retain_exchange(bad_mod, b"payload", &scope).await,
        Err(SdkError::InvalidArgument(_))
    ));

    let bad_digest = make_retention_record(
        system.module_identity().module_id.as_str(),
        "ss-k2",
        b"original",
        100,
    );
    assert!(matches!(
        system
            .retain_exchange(bad_digest, b"tampered", &scope)
            .await,
        Err(SdkError::InvalidArgument(_))
    ));
}

struct FailOnceExtractor {
    candidates: Vec<ExtractionCandidate>,
    calls: AtomicUsize,
}

impl FailOnceExtractor {
    fn new(candidates: Vec<ExtractionCandidate>) -> Self {
        Self {
            candidates,
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl FrictionExtractorPort for FailOnceExtractor {
    async fn extract(
        &self,
        _envelope: &ExtractionEnvelope,
    ) -> Result<Vec<ExtractionCandidate>, MemoryExtError> {
        let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            return Err(MemoryExtError::Internal(
                "transient extractor outage".to_owned(),
            ));
        }
        Ok(self.candidates.clone())
    }
}

#[tokio::test]
async fn sharpshooter_retain_exchange_retries_after_transient_extractor_and_queue_capacity_failures()
 {
    let dir = TempDir::new().expect("tempdir");
    let scope = project_scope(b"ss-retry-repo", "ss-retry");
    let clock = Arc::new(FixedClock::new(50_000));

    let extractor = Arc::new(FailOnceExtractor::new(vec![ExtractionCandidate {
        kind: DecisionDeltaKind::ArchitectureDecision,
        statement: "Record idempotency keys only after extraction and enqueue succeed".to_owned(),
        rejected_alternative: Some("recording key before extraction".to_owned()),
        rationale: Some("transient failures must remain retryable".to_owned()),
        source: DecisionDeltaSource::ExplicitUser,
        evidence: "Record idempotency keys only after extraction".to_owned(),
        friction: FrictionSignals {
            corrective: true,
            regression: false,
            subtle: false,
        },
    }]));

    let cfg = SharpshooterConfig {
        consolidation_trigger: ConsolidationTrigger::Deferred,
        max_queue_deltas_per_scope: 1,
        ..SharpshooterConfig::default()
    };
    let system = SharpshooterMemorySystem::open_deterministic(
        dir.path().join("state"),
        cfg,
        extractor.clone(),
    )
    .expect("open")
    .with_clock(clock);

    let msg = CanonicalMessage {
        entry_id: 1,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Fix: Record idempotency keys only after extraction and enqueue succeed."
                .to_owned(),
        }],
        created_at_unix_ms: 50_000,
        injection_receipts: Vec::new(),
    };
    let payload = serde_json::to_vec(&msg).expect("serialize");
    let record = make_retention_record(
        system.module_identity().module_id.as_str(),
        "ss-retry-extractor-key",
        &payload,
        50_000,
    );

    // Attempt 1 fails transiently in the extractor; key MUST NOT be marked retained.
    assert!(
        system
            .retain_exchange(record.clone(), &payload, &scope)
            .await
            .is_err()
    );
    assert!(
        !system
            .is_retained(&scope, "ss-retry-extractor-key")
            .expect("check retained")
    );
    assert_eq!(system.queue().depth(&scope).expect("queue depth"), 0);

    // Attempt 2 retries with the exact same idempotency key and succeeds.
    system
        .retain_exchange(record.clone(), &payload, &scope)
        .await
        .expect("retry succeeds");
    assert!(
        system
            .is_retained(&scope, "ss-retry-extractor-key")
            .expect("check retained")
    );
    assert_eq!(system.queue().depth(&scope).expect("queue depth"), 1);

    // Attempt 3 is now an idempotent no-op (extractor not called again).
    system
        .retain_exchange(record, &payload, &scope)
        .await
        .expect("duplicate no-op");
    assert_eq!(extractor.calls.load(Ordering::SeqCst), 2);

    // Queue is now full (max_queue_deltas_per_scope == 1). A new exchange hits CapacityExceeded
    // and MUST NOT mark its key retained, so retrying after consolidation succeeds.
    let second_record = make_retention_record(
        system.module_identity().module_id.as_str(),
        "ss-retry-capacity-key",
        &payload,
        51_000,
    );
    assert!(
        system
            .retain_exchange(second_record.clone(), &payload, &scope)
            .await
            .is_err()
    );
    assert!(
        !system
            .is_retained(&scope, "ss-retry-capacity-key")
            .expect("capacity failure must not mark key retained")
    );

    // Consolidate to free queue space, then retry the second exchange.
    let _outcome = system
        .consolidate_scope(&scope, true)
        .await
        .expect("consolidate");
    assert_eq!(system.queue().depth(&scope).expect("queue drained"), 0);

    system
        .retain_exchange(second_record, &payload, &scope)
        .await
        .expect("retry after queue drain succeeds");
    assert!(
        system
            .is_retained(&scope, "ss-retry-capacity-key")
            .expect("check retained")
    );
    assert_eq!(system.queue().depth(&scope).expect("queue depth"), 1);
}
