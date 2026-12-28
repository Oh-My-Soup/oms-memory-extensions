//! Regression tests for durable >4,096 remote-document hard erasure, fail-closed erasure
//! manifest capacity, and streaming DNS-pinned response byte-ceiling enforcement.

#![cfg(feature = "hindsight")]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, HttpBrokerRequest, HttpBrokerResponse,
    IdempotencyKey, ModuleId, RedirectPolicy, RetentionRecord, RetentionStatus, SessionId,
};
use oms_memory_extensions::{
    MemoryExtError,
    hindsight::{
        BankScope, DnsResolver, HindsightClient, HindsightClientConfig, HindsightMemoryConfig,
        HindsightMemorySystem, HindsightOutbox, MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE,
        MentalModelsPolicy, OutboxEvent, PinnedHttpStreamBroker, RecallOptions, RetainDeliveryMode,
        StaticDnsResolver,
    },
    scope_dir_key,
};
use oms_sdk::{FixedClock, HttpBrokerStreamResponse, HttpCredentialBroker, MemorySystem, SdkError};
use tempfile::TempDir;
use tokio::sync::mpsc;

fn public_dns_resolver() -> Arc<dyn DnsResolver> {
    Arc::new(StaticDnsResolver::new().with_record(
        "hindsight.example.com",
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    ))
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
        idempotency_key: IdempotencyKey::new(key).expect("idempotency key"),
        exchange_entry_id: 1,
        module_id: ModuleId::new(module_id).expect("module id"),
        session_id: SessionId::new(9),
        branch_id: BranchId::new(1),
        status: RetentionStatus::RetentionRequested,
        payload_ref: BlobRef::from_sha256_digest(&digest),
        created_at_unix_ms,
        acknowledged_at_unix_ms: None,
    }
}

/// Pinned broker that tracks every remote DELETE URL and can fail specific document IDs once with
/// HTTP 503 to verify checkpointed retry across >4,096 records.
struct ErasureTrackingPinnedBroker {
    fail_once_doc_ids: Mutex<BTreeSet<String>>,
    retain_calls: AtomicUsize,
    successful_deleted_docs: Mutex<Vec<String>>,
    successful_deleted_models: Mutex<Vec<String>>,
    failed_delete_docs: Mutex<Vec<String>>,
}

impl ErasureTrackingPinnedBroker {
    fn new(fail_once_doc_ids: impl IntoIterator<Item = String>) -> Self {
        Self {
            fail_once_doc_ids: Mutex::new(fail_once_doc_ids.into_iter().collect()),
            retain_calls: AtomicUsize::new(0),
            successful_deleted_docs: Mutex::new(Vec::new()),
            successful_deleted_models: Mutex::new(Vec::new()),
            failed_delete_docs: Mutex::new(Vec::new()),
        }
    }

    fn successful_deleted_docs(&self) -> Vec<String> {
        self.successful_deleted_docs
            .lock()
            .expect("lock deleted docs")
            .clone()
    }

    fn successful_deleted_models(&self) -> Vec<String> {
        self.successful_deleted_models
            .lock()
            .expect("lock deleted models")
            .clone()
    }

    fn failed_delete_docs(&self) -> Vec<String> {
        self.failed_delete_docs
            .lock()
            .expect("lock failed delete docs")
            .clone()
    }

    fn retain_call_count(&self) -> usize {
        self.retain_calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HttpCredentialBroker for ErasureTrackingPinnedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "HindsightClient must never call unpinned execute_http".to_owned(),
        ))
    }

    async fn execute_http_pinned(
        &self,
        req: HttpBrokerRequest,
        _pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerResponse, SdkError> {
        if req.method == "PUT" && req.url.contains("/banks/") {
            return Ok(HttpBrokerResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: br#"{"bank_id":"oms"}"#.to_vec(),
                final_url: req.url,
                redirect_count: 0,
            });
        }
        if req.method == "POST" && req.url.ends_with("/memories") {
            self.retain_calls.fetch_add(1, Ordering::SeqCst);
            return Ok(HttpBrokerResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: br#"{"accepted":1}"#.to_vec(),
                final_url: req.url,
                redirect_count: 0,
            });
        }
        if req.method == "DELETE" {
            if let Some((_, doc_id)) = req.url.rsplit_once("/documents/") {
                let mut fail_once = self.fail_once_doc_ids.lock().expect("lock fail_once");
                if fail_once.remove(doc_id) {
                    drop(fail_once);
                    self.failed_delete_docs
                        .lock()
                        .expect("lock failed docs")
                        .push(doc_id.to_owned());
                    return Ok(HttpBrokerResponse {
                        status: 503,
                        headers: BTreeMap::new(),
                        body: br#"{"detail":"transient delete failure"}"#.to_vec(),
                        final_url: req.url,
                        redirect_count: 0,
                    });
                }
                drop(fail_once);
                self.successful_deleted_docs
                    .lock()
                    .expect("lock deleted docs")
                    .push(doc_id.to_owned());
                return Ok(HttpBrokerResponse {
                    status: 200,
                    headers: BTreeMap::new(),
                    body: br#"{"deleted":true}"#.to_vec(),
                    final_url: req.url,
                    redirect_count: 0,
                });
            }
            if let Some((_, model_id)) = req.url.rsplit_once("/mental-models/") {
                self.successful_deleted_models
                    .lock()
                    .expect("lock deleted models")
                    .push(model_id.to_owned());
                return Ok(HttpBrokerResponse {
                    status: 200,
                    headers: BTreeMap::new(),
                    body: br#"{"deleted":true}"#.to_vec(),
                    final_url: req.url,
                    redirect_count: 0,
                });
            }
        }
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: b"{}".to_vec(),
            final_url: req.url,
            redirect_count: 0,
        })
    }
}

struct StagedOutboxWave<'spec> {
    state_dir: &'spec std::path::Path,
    scope: &'spec ExecutionContextScope,
    bank_id: &'spec str,
    tags: &'spec [String],
    key_prefix: &'spec str,
    created_at_unix_ms: u64,
}

/// Stage a wave of valid pending [`OutboxEvent`] files directly in the confined outbox events
/// directory so >4,096-record tests run every single record through real `flush_outbox` ->
/// `drain_scope` -> `retain_batch` -> `acknowledge_delivered` -> `erasure_manifests` without
/// paying 8,000+ per-event `fsync` calls during test setup.
fn stage_pending_outbox_wave(
    spec: &StagedOutboxWave<'_>,
    range: std::ops::Range<usize>,
    expected_doc_ids: &mut BTreeSet<String>,
) {
    let outbox_dir = spec
        .state_dir
        .join("scopes")
        .join(scope_dir_key(spec.scope))
        .join("outbox");
    let events_dir = outbox_dir.join("events");
    std::fs::create_dir_all(&events_dir).expect("create outbox events dir");

    for doc_num in range.clone() {
        let key = format!("{}:{doc_num:06}", spec.key_prefix);
        let event_id = HindsightOutbox::event_id_for_key(&key);
        expected_doc_ids.insert(event_id.clone());
        let event = OutboxEvent {
            version: 1,
            id: event_id.clone(),
            idempotency_key: key,
            bank_id: spec.bank_id.to_owned(),
            document_id: event_id.clone(),
            sequence: u64::try_from(doc_num).expect("sequence fits u64"),
            tags: spec.tags.to_vec(),
            created_at_unix_ms: spec.created_at_unix_ms,
            content: format!("durable decision note {doc_num}"),
            context: "bulk-test".to_owned(),
            session_id: "session-bulk".to_owned(),
        };
        let encoded = serde_json::to_vec(&event).expect("serialize OutboxEvent");
        std::fs::write(events_dir.join(format!("{event_id}.json")), encoded)
            .expect("write staged OutboxEvent");
    }

    let next_seq = u64::try_from(range.end).expect("next sequence fits u64");
    std::fs::write(
        outbox_dir.join("sequence.json"),
        format!(r#"{{"next":{next_seq}}}"#),
    )
    .expect("advance sequence.json");
}

#[tokio::test]
async fn hindsight_delete_scope_hard_erases_all_documents_past_4096_acknowledged_eviction_in_per_project_tagged_bank()
 {
    let total_docs: usize = MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE + 64; // 4,160 (> 4,096)
    let api_edge_count: usize = 32; // First 32 and final 32 go through enqueue_outbox_item directly
    let wave_size: usize = 800; // Strictly below MAX_OUTBOX_EVENTS_PER_SCOPE (1,000)

    let early_fail_key = "ret:bulk:000005"; // Enqueued via API & evicted from acknowledged.json
    let late_fail_key = "ret:bulk:004140"; // Enqueued via API past 4,096 in the final shard
    let early_fail_doc_id = HindsightOutbox::event_id_for_key(early_fail_key);
    let late_fail_doc_id = HindsightOutbox::event_id_for_key(late_fail_key);

    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let scope = project_scope(b"bulk-erasure-tagged", "/repos/bulk-tagged");
    let clock = Arc::new(FixedClock::new(100_000));

    let broker = Arc::new(ErasureTrackingPinnedBroker::new([
        early_fail_doc_id.clone(),
        late_fail_doc_id.clone(),
    ]));
    let client = HindsightClient::with_dns_resolver(
        HindsightClientConfig::new("https://hindsight.example.com"),
        broker.clone(),
        public_dns_resolver(),
    )
    .expect("build client");

    let cfg = HindsightMemoryConfig {
        bank_scope: BankScope::PerProjectTagged,
        delivery_mode: RetainDeliveryMode::EnqueueOnly,
        mental_models_policy: MentalModelsPolicy::Disabled,
        ..HindsightMemoryConfig::default()
    };
    let system = HindsightMemorySystem::open(&state_dir, cfg, client)
        .expect("open system")
        .with_clock(clock.clone());
    let target = system.resolve_bank_target(&scope).expect("resolve target");

    let mut expected_doc_ids = BTreeSet::new();

    // 1. Enqueue & flush the earliest 32 records through the public enqueue_outbox_item API.
    for doc_num in 0..api_edge_count {
        let key = format!("ret:bulk:{doc_num:06}");
        expected_doc_ids.insert(HindsightOutbox::event_id_for_key(&key));
        system
            .enqueue_outbox_item(
                &scope,
                key,
                "session-bulk",
                format!("durable decision note {doc_num}"),
                "bulk-test",
            )
            .expect("enqueue early item");
    }
    let early_report = system.flush_outbox(&scope).await.expect("flush early wave");
    assert_eq!(early_report.delivered, api_edge_count);
    assert_eq!(early_report.kept, 0);

    // 2. Drain middle records through real flush_outbox -> drain_scope -> acknowledge_delivered.
    let wave_spec = StagedOutboxWave {
        state_dir: &state_dir,
        scope: &scope,
        bank_id: &target.bank_id,
        tags: &target.retain_tags,
        key_prefix: "ret:bulk",
        created_at_unix_ms: 100_000,
    };
    let middle_end = total_docs - api_edge_count;
    let mut seq_index = api_edge_count;
    while seq_index < middle_end {
        let wave_end = (seq_index + wave_size).min(middle_end);
        stage_pending_outbox_wave(&wave_spec, seq_index..wave_end, &mut expected_doc_ids);
        let report = system.flush_outbox(&scope).await.expect("flush wave");
        assert_eq!(report.delivered, wave_end - seq_index);
        assert_eq!(report.kept, 0);
        seq_index = wave_end;
    }

    // 3. Enqueue & flush the final 32 records past 4,096 via enqueue_outbox_item + flush_outbox.
    for doc_num in middle_end..total_docs {
        let key = format!("ret:bulk:{doc_num:06}");
        expected_doc_ids.insert(HindsightOutbox::event_id_for_key(&key));
        system
            .enqueue_outbox_item(
                &scope,
                key,
                "session-bulk",
                format!("durable decision note {doc_num}"),
                "bulk-test",
            )
            .expect("enqueue late item past 4096");
    }
    let late_report = system.flush_outbox(&scope).await.expect("flush late wave");
    assert_eq!(late_report.delivered, api_edge_count);
    assert_eq!(late_report.kept, 0);

    // Confirm acknowledged.json actually evicted the oldest 64 records (non-vacuous proof).
    let ack_path = state_dir
        .join("scopes")
        .join(scope_dir_key(&scope))
        .join("outbox")
        .join("acknowledged.json");
    let ack_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&ack_path).expect("read acknowledged.json"))
            .expect("parse acknowledged.json");
    let ack_entries = ack_json["entries"]
        .as_array()
        .expect("acknowledged entries array");
    assert_eq!(
        ack_entries.len(),
        MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE,
        "acknowledged.json dedup cache must stay capped at 4,096"
    );

    // Every single one of the 4,160 delivered docs — including doc #0..#63 evicted from
    // acknowledged.json — MUST still be tracked in the durable erasure manifest.
    let tracked = system
        .tracked_remote_documents(&scope)
        .expect("tracked remote documents");
    assert_eq!(tracked.len(), total_docs);
    let tracked_ids: BTreeSet<String> = tracked.into_iter().map(|doc| doc.document_id).collect();
    assert_eq!(tracked_ids, expected_doc_ids);
    assert!(tracked_ids.contains(&HindsightOutbox::event_id_for_key("ret:bulk:000000")));
    assert!(tracked_ids.contains(&early_fail_doc_id));
    assert!(tracked_ids.contains(&late_fail_doc_id));

    // Attempt 1 fails mid-way on evicted doc #5 (HTTP 503); local plaintext is already wiped.
    clock.set_unix_ms(200_000);
    assert!(system.delete_scope(&scope).await.is_err());
    assert_eq!(
        system.scope_erased_at_ms(&scope).expect("tombstone"),
        Some(200_000)
    );
    assert!(
        !state_dir
            .join("scopes")
            .join(scope_dir_key(&scope))
            .exists(),
        "local scope plaintext directory must be wiped even when remote delete fails mid-way"
    );

    // Attempt 2 resumes from doc #5 without re-deleting prior docs and fails on doc #4,120.
    clock.set_unix_ms(205_000);
    assert!(system.delete_scope(&scope).await.is_err());

    // Attempt 3 completes all remaining documents AND both project-tagged mental models.
    clock.set_unix_ms(210_000);
    system
        .delete_scope(&scope)
        .await
        .expect("final delete_scope retry succeeds");

    // Verify both injected 503s were hit and every single one of the 4,160 unique docs was
    // confirmed deleted ONCE (zero orphans, zero duplicate successful deletes).
    let failed_docs = broker.failed_delete_docs();
    assert_eq!(failed_docs, vec![early_fail_doc_id, late_fail_doc_id]);

    let deleted_list = broker.successful_deleted_docs();
    assert_eq!(
        deleted_list.len(),
        total_docs,
        "every single document across >4,096 records must be deleted once without duplicates"
    );
    let deleted_set: BTreeSet<String> = deleted_list.into_iter().collect();
    assert_eq!(
        deleted_set, expected_doc_ids,
        "remote deletion set must match all 4,160 retained documents including evicted earliest docs"
    );

    let deleted_models = broker.successful_deleted_models();
    assert!(
        deleted_models
            .iter()
            .any(|id| id.starts_with("project-conventions-"))
            && deleted_models
                .iter()
                .any(|id| id.starts_with("project-decisions-")),
        "expected project-tagged mental models deleted, got {deleted_models:?}"
    );

    // Erasure manifest shards and directory must be completely pruned after confirmed deletion.
    assert_eq!(
        system
            .tracked_remote_documents(&scope)
            .expect("tracked after delete"),
        Vec::new()
    );
    assert!(
        !state_dir
            .join("erasure_manifests")
            .join(scope_dir_key(&scope))
            .exists(),
        "erasure manifest directory must be pruned after all remote deletions are confirmed"
    );

    // Stale retain predating erasure remains blocked by monotonic tombstone.
    let stale_payload = b"stale pre-erasure exchange";
    let stale_record = make_retention_record(
        system.module_identity().module_id.as_str(),
        "ret:stale-after-4160",
        stale_payload,
        150_000,
    );
    assert!(matches!(
        system
            .retain_exchange(stale_record, stale_payload, &scope)
            .await,
        Err(SdkError::MemoryDeleted(_))
    ));
}

#[tokio::test]
async fn hindsight_delete_scope_hard_erases_all_documents_past_4096_acknowledged_eviction_in_global_bank()
 {
    let total_docs: usize = MAX_ACKNOWLEDGED_RECORDS_PER_SCOPE + 16; // 4,112 (> 4,096)
    let api_edge_count: usize = 16;
    let wave_size: usize = 800;

    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let scope = project_scope(b"bulk-erasure-global", "/repos/bulk-global");
    let broker = Arc::new(ErasureTrackingPinnedBroker::new(Vec::<String>::new()));
    let client = HindsightClient::with_dns_resolver(
        HindsightClientConfig::new("https://hindsight.example.com"),
        broker.clone(),
        public_dns_resolver(),
    )
    .expect("build client");

    let cfg = HindsightMemoryConfig {
        bank_scope: BankScope::Global,
        delivery_mode: RetainDeliveryMode::EnqueueOnly,
        mental_models_policy: MentalModelsPolicy::Disabled,
        ..HindsightMemoryConfig::default()
    };
    let system = HindsightMemorySystem::open(&state_dir, cfg, client)
        .expect("open system")
        .with_clock(Arc::new(FixedClock::new(300_000)));
    let target = system.resolve_bank_target(&scope).expect("resolve target");

    let mut expected_doc_ids = BTreeSet::new();
    for doc_num in 0..api_edge_count {
        let key = format!("ret:global:{doc_num:06}");
        expected_doc_ids.insert(HindsightOutbox::event_id_for_key(&key));
        system
            .enqueue_outbox_item(
                &scope,
                key,
                "session-global",
                format!("global decision {doc_num}"),
                "global-test",
            )
            .expect("enqueue early global item");
    }
    let early_report = system
        .flush_outbox(&scope)
        .await
        .expect("flush early global wave");
    assert_eq!(early_report.delivered, api_edge_count);

    let wave_spec = StagedOutboxWave {
        state_dir: &state_dir,
        scope: &scope,
        bank_id: &target.bank_id,
        tags: &target.retain_tags,
        key_prefix: "ret:global",
        created_at_unix_ms: 300_000,
    };
    let middle_end = total_docs - api_edge_count;
    let mut seq_index = api_edge_count;
    while seq_index < middle_end {
        let wave_end = (seq_index + wave_size).min(middle_end);
        stage_pending_outbox_wave(&wave_spec, seq_index..wave_end, &mut expected_doc_ids);
        let report = system
            .flush_outbox(&scope)
            .await
            .expect("flush global wave");
        assert_eq!(report.delivered, wave_end - seq_index);
        seq_index = wave_end;
    }

    for doc_num in middle_end..total_docs {
        let key = format!("ret:global:{doc_num:06}");
        expected_doc_ids.insert(HindsightOutbox::event_id_for_key(&key));
        system
            .enqueue_outbox_item(
                &scope,
                key,
                "session-global",
                format!("global decision {doc_num}"),
                "global-test",
            )
            .expect("enqueue late global item past 4096");
    }
    let late_report = system
        .flush_outbox(&scope)
        .await
        .expect("flush late global wave");
    assert_eq!(late_report.delivered, api_edge_count);

    system
        .delete_scope(&scope)
        .await
        .expect("global delete_scope succeeds");

    let deleted_set: BTreeSet<String> = broker.successful_deleted_docs().into_iter().collect();
    assert_eq!(deleted_set.len(), total_docs);
    assert_eq!(deleted_set, expected_doc_ids);
    assert!(
        deleted_set.contains(&HindsightOutbox::event_id_for_key("ret:global:000000")),
        "earliest document evicted from acknowledged.json must still be deleted in Global bank"
    );
    assert_eq!(
        system
            .tracked_remote_documents(&scope)
            .expect("tracked empty"),
        Vec::new()
    );
}

#[tokio::test]
async fn hindsight_outbox_fails_closed_before_delivery_when_erasure_manifest_reaches_capacity() {
    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let scope = project_scope(b"manifest-cap-repo", "/repos/manifest-cap");
    let broker = Arc::new(ErasureTrackingPinnedBroker::new(Vec::<String>::new()));
    let client = HindsightClient::with_dns_resolver(
        HindsightClientConfig::new("https://hindsight.example.com"),
        broker.clone(),
        public_dns_resolver(),
    )
    .expect("build client");

    let cfg = HindsightMemoryConfig {
        bank_scope: BankScope::PerProjectTagged,
        delivery_mode: RetainDeliveryMode::EnqueueOnly,
        mental_models_policy: MentalModelsPolicy::Disabled,
        ..HindsightMemoryConfig::default()
    };
    // Configure tight manifest cap: 4 entries/shard x 2 shards = 8 total tracked documents.
    let system = HindsightMemorySystem::open(&state_dir, cfg.clone(), client.clone())
        .expect("open system")
        .with_clock(Arc::new(FixedClock::new(400_000)))
        .with_erasure_manifest_limits(4, 2);

    let mut expected_ids = BTreeSet::new();
    for doc_num in 0..7 {
        let key = format!("ret:cap:{doc_num}");
        expected_ids.insert(HindsightOutbox::event_id_for_key(&key));
        system
            .enqueue_outbox_item(&scope, key, "s-cap", format!("note {doc_num}"), "cap")
            .expect("enqueue within cap");
    }
    let report = system.flush_outbox(&scope).await.expect("deliver 7 items");
    assert_eq!(report.delivered, 7);
    let retain_calls_after_7 = broker.retain_call_count();

    // Enqueue 8th item (fits remaining 1 slot), then attempt 9th item -> fails closed on enqueue.
    expected_ids.insert(HindsightOutbox::event_id_for_key("ret:cap:7"));
    system
        .enqueue_outbox_item(&scope, "ret:cap:7", "s-cap", "note 7", "cap")
        .expect("8th item fits final slot");
    let enqueue_9th_err = system
        .enqueue_outbox_item(&scope, "ret:cap:8", "s-cap", "note 8", "cap")
        .expect_err("9th item must fail closed before exhausting erasure manifest");
    assert!(matches!(
        enqueue_9th_err,
        MemoryExtError::CapacityExceeded(_)
    ));

    // Reopen with a tighter 1-shard limit (4 slots, already exceeded by existing 2 shards / 7
    // delivered docs) and verify flush_outbox fails closed BEFORE sending any HTTP retain request.
    let tighter_system = HindsightMemorySystem::open(&state_dir, cfg, client)
        .expect("reopen tighter system")
        .with_clock(Arc::new(FixedClock::new(400_100)))
        .with_erasure_manifest_limits(4, 1);
    let drain_err = tighter_system
        .flush_outbox(&scope)
        .await
        .expect_err("deliver_chunk must fail closed BEFORE HTTP retain when manifest is full");
    assert!(matches!(drain_err, MemoryExtError::CapacityExceeded(_)));
    assert_eq!(
        broker.retain_call_count(),
        retain_calls_after_7,
        "no HTTP retain_batch call may be sent once erasure manifest capacity is reached"
    );

    // delete_scope must still absorb the 8th pending item and hard-erase ALL 8 documents cleanly.
    system
        .delete_scope(&scope)
        .await
        .expect("delete_scope succeeds at full manifest capacity");
    let deleted_set: BTreeSet<String> = broker.successful_deleted_docs().into_iter().collect();
    assert_eq!(deleted_set, expected_ids);
    assert_eq!(
        system
            .tracked_remote_documents(&scope)
            .expect("tracked empty"),
        Vec::new()
    );
}

enum ScriptedStreamAction {
    /// Spawn a background producer pushing `chunk_count` chunks of `chunk_bytes` over channel(1).
    Flood {
        status: u16,
        headers: BTreeMap<String, String>,
        redirect_count: u8,
        chunk_count: usize,
        chunk_bytes: usize,
        sent_chunks: Arc<AtomicUsize>,
    },
    /// Send exact slices in order.
    Chunks {
        status: u16,
        headers: BTreeMap<String, String>,
        redirect_count: u8,
        chunks: Vec<Vec<u8>>,
    },
}

struct ScriptedPinnedStreamBroker {
    actions: Mutex<VecDeque<ScriptedStreamAction>>,
    recorded_reqs: Mutex<Vec<(HttpBrokerRequest, Vec<SocketAddr>)>>,
}

impl ScriptedPinnedStreamBroker {
    fn new(actions: Vec<ScriptedStreamAction>) -> Self {
        Self {
            actions: Mutex::new(actions.into()),
            recorded_reqs: Mutex::new(Vec::new()),
        }
    }

    fn calls(&self) -> Vec<(HttpBrokerRequest, Vec<SocketAddr>)> {
        self.recorded_reqs.lock().expect("lock reqs").clone()
    }
}

#[async_trait]
impl PinnedHttpStreamBroker for ScriptedPinnedStreamBroker {
    async fn execute_http_pinned_stream(
        &self,
        req: HttpBrokerRequest,
        pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        let final_url = req.url.clone();
        self.recorded_reqs
            .lock()
            .expect("lock reqs")
            .push((req, pinned_addrs.to_vec()));

        let action = self
            .actions
            .lock()
            .expect("lock actions")
            .pop_front()
            .expect("scripted stream action");

        match action {
            ScriptedStreamAction::Flood {
                status,
                headers,
                redirect_count,
                chunk_count,
                chunk_bytes,
                sent_chunks,
            } => {
                let (tx, rx) = mpsc::channel(1);
                tokio::spawn(async move {
                    for _ in 0..chunk_count {
                        let payload = vec![b'x'; chunk_bytes];
                        if tx.send(Ok(payload)).await.is_err() {
                            break;
                        }
                        sent_chunks.fetch_add(1, Ordering::SeqCst);
                    }
                });
                Ok(HttpBrokerStreamResponse {
                    status,
                    headers,
                    final_url,
                    redirect_count,
                    chunks: rx,
                })
            }
            ScriptedStreamAction::Chunks {
                status,
                headers,
                redirect_count,
                chunks,
            } => {
                let (tx, rx) = mpsc::channel(chunks.len().max(1));
                tokio::spawn(async move {
                    for chunk in chunks {
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                });
                Ok(HttpBrokerStreamResponse {
                    status,
                    headers,
                    final_url,
                    redirect_count,
                    chunks: rx,
                })
            }
        }
    }
}

struct OversizedBufferedPinnedBroker {
    responses: Mutex<VecDeque<HttpBrokerResponse>>,
}

#[async_trait]
impl HttpCredentialBroker for OversizedBufferedPinnedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("unpinned call forbidden".to_owned()))
    }

    async fn execute_http_pinned(
        &self,
        _req: HttpBrokerRequest,
        _pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerResponse, SdkError> {
        Ok(self
            .responses
            .lock()
            .expect("lock responses")
            .pop_front()
            .expect("scripted buffered response"))
    }
}

#[tokio::test]
async fn hindsight_client_aborts_oversized_pinned_stream_before_buffering_unbounded_body() {
    let flood_sent = Arc::new(AtomicUsize::new(0));
    let header_reject_sent = Arc::new(AtomicUsize::new(0));
    let redirect_reject_sent = Arc::new(AtomicUsize::new(0));

    // Exact-cap JSON body split across 2 chunks (exact length == 2,048 bytes).
    let prefix = r#"{"results":[{"text":""#;
    let suffix = r#""}]}"#;
    let pad_len = 2_048 - prefix.len() - suffix.len();
    let exact_body = format!("{prefix}{}{suffix}", "a".repeat(pad_len));
    assert_eq!(exact_body.len(), 2_048);
    let exact_bytes = exact_body.into_bytes();
    let (exact_first, exact_second) = exact_bytes.split_at(1_024);

    let stream_broker = Arc::new(ScriptedPinnedStreamBroker::new(vec![
        // 1. Unbounded 64 KiB stream (64 x 1 KiB) against 2 KiB cap -> must abort mid-stream!
        ScriptedStreamAction::Flood {
            status: 200,
            headers: BTreeMap::new(),
            redirect_count: 0,
            chunk_count: 64,
            chunk_bytes: 1_024,
            sent_chunks: Arc::clone(&flood_sent),
        },
        // 2. Oversized Content-Length header -> must reject BEFORE reading any chunk!
        ScriptedStreamAction::Flood {
            status: 200,
            headers: BTreeMap::from([("Content-Length".to_owned(), "99999999".to_owned())]),
            redirect_count: 0,
            chunk_count: 16,
            chunk_bytes: 512,
            sent_chunks: Arc::clone(&header_reject_sent),
        },
        // 3. Forbidden 302 redirect -> must reject BEFORE reading any chunk!
        ScriptedStreamAction::Flood {
            status: 302,
            headers: BTreeMap::from([("location".to_owned(), "https://evil.example/".to_owned())]),
            redirect_count: 0,
            chunk_count: 16,
            chunk_bytes: 512,
            sent_chunks: Arc::clone(&redirect_reject_sent),
        },
        // 4. Exact-cap multi-chunk valid JSON response (2,048 bytes) -> succeeds cleanly.
        ScriptedStreamAction::Chunks {
            status: 200,
            headers: BTreeMap::from([("content-length".to_owned(), "2048".to_owned())]),
            redirect_count: 0,
            chunks: vec![exact_first.to_vec(), exact_second.to_vec()],
        },
    ]));

    let mut cfg = HindsightClientConfig::new("https://hindsight.example.com");
    cfg.max_response_bytes = 2_048;
    let client = HindsightClient::with_streaming_dns_resolver(
        cfg.clone(),
        stream_broker.clone(),
        public_dns_resolver(),
    )
    .expect("build streaming client");

    // 1. Mid-stream cap breach aborts BEFORE reading/buffering chunks 5..64.
    let err = client
        .recall("oms", "oversized stream", &RecallOptions::default())
        .await
        .expect_err("oversized stream must fail closed");
    assert!(matches!(err, MemoryExtError::CapacityExceeded(_)));
    tokio::task::yield_now().await;
    let pulled = flood_sent.load(Ordering::SeqCst);
    assert!(
        pulled <= 4,
        "streaming consumer must drop channel and halt upstream producer promptly (pulled {pulled}/64 chunks)"
    );

    // 2. Oversized Content-Length header rejected with <= 1 pre-queued chunk (receiver dropped
    //    before any recv() call).
    let cl_err = client
        .recall("oms", "oversized header", &RecallOptions::default())
        .await
        .expect_err("oversized Content-Length must fail closed");
    assert!(matches!(cl_err, MemoryExtError::CapacityExceeded(_)));
    tokio::task::yield_now().await;
    assert!(
        header_reject_sent.load(Ordering::SeqCst) <= 1,
        "oversized Content-Length must close stream before reading body chunks"
    );

    // 3. Forbidden redirect on streaming response rejected before reading body chunks.
    let redir_err = client
        .recall("oms", "streaming redirect", &RecallOptions::default())
        .await
        .expect_err("302 streaming response must fail closed");
    assert!(matches!(redir_err, MemoryExtError::RedirectDenied(_)));
    tokio::task::yield_now().await;
    assert!(
        redirect_reject_sent.load(Ordering::SeqCst) <= 1,
        "forbidden redirect must close stream before reading body chunks"
    );

    // 4. Exact-cap response (2,048 bytes across 2 chunks) succeeds cleanly.
    let ok = client
        .recall("oms", "exact cap", &RecallOptions::default())
        .await
        .expect("exact-cap streaming response must succeed");
    assert_eq!(ok.results.len(), 1);
    assert_eq!(ok.results[0].text.len(), pad_len);

    // All streaming calls enforced DNS pinning + RedirectPolicy::DenyAll.
    let calls = stream_broker.calls();
    assert_eq!(calls.len(), 4);
    let expected_pinned = vec![SocketAddr::new(
        IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
        443,
    )];
    for (req, addrs) in calls {
        assert_eq!(req.redirect_policy, RedirectPolicy::DenyAll);
        assert_eq!(addrs, expected_pinned);
    }

    // 5. Defense-in-depth on buffered HttpCredentialBroker::execute_http_pinned: both oversized
    //    Content-Length and oversized raw body without Content-Length fail closed.
    let buffered_broker = Arc::new(OversizedBufferedPinnedBroker {
        responses: Mutex::new(VecDeque::from([
            HttpBrokerResponse {
                status: 200,
                headers: BTreeMap::from([("content-length".to_owned(), "4096".to_owned())]),
                body: b"{}".to_vec(),
                final_url: "https://hindsight.example.com".to_owned(),
                redirect_count: 0,
            },
            HttpBrokerResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: vec![b'z'; 2_049],
                final_url: "https://hindsight.example.com".to_owned(),
                redirect_count: 0,
            },
        ])),
    });
    let buffered_client =
        HindsightClient::with_dns_resolver(cfg, buffered_broker, public_dns_resolver())
            .expect("build buffered client");
    assert!(matches!(
        buffered_client
            .recall("oms", "buffered header cap", &RecallOptions::default())
            .await,
        Err(MemoryExtError::CapacityExceeded(_))
    ));
    assert!(matches!(
        buffered_client
            .recall("oms", "buffered body cap", &RecallOptions::default())
            .await,
        Err(MemoryExtError::CapacityExceeded(_))
    ));
}
