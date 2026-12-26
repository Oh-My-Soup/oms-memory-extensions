//! Manifest conformance, secret redaction kernel, prompt placement, and confined storage tests.

use std::path::Path;

use oms_contracts::{BlobRef, ContentDigest, ExecutionContextScope, ModuleManifest, PromptRegion};
use oms_memory_extensions::{
    ConfinedMemoryStore, MemoryExtError, MemoryRedactor, REDACTION_SENTINEL,
    sanitize_memory_placement, scope_dir_key,
};
use tempfile::TempDir;

#[test]
fn oms_module_manifest_parses_with_expected_memory_slot_and_features() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("oms-module.toml");
    let raw = std::fs::read_to_string(&manifest_path).expect("read oms-module.toml");
    let manifest: ModuleManifest = toml::from_str(&raw).expect("parse ModuleManifest");

    assert_eq!(manifest.module_id.as_str(), "oms/memory-extensions");
    assert_eq!(manifest.interfaces.len(), 1);
    let iface = &manifest.interfaces[0];
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feat| feat == "hindsight_remote")
    );
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feat| feat == "sharpshooter_friction_memory")
    );
    assert!(
        iface
            .negotiated_features
            .iter()
            .any(|feat| feat == "scope_deletion")
    );
}

#[test]
fn sanitize_memory_placement_never_permits_system_instructions_or_tool_defs() {
    assert_eq!(
        sanitize_memory_placement(PromptRegion::SessionStartMemory),
        PromptRegion::SessionStartMemory
    );
    assert_eq!(
        sanitize_memory_placement(PromptRegion::TurnLocalRecall),
        PromptRegion::TurnLocalRecall
    );
    for disallowed in [
        PromptRegion::SystemInstructions,
        PromptRegion::ToolDefs,
        PromptRegion::HistoricalExchanges,
        PromptRegion::VolatileTail,
        PromptRegion::CompactionEpoch,
    ] {
        assert_eq!(
            sanitize_memory_placement(disallowed),
            PromptRegion::TurnLocalRecall,
            "disallowed placement {disallowed:?} must be coerced to TurnLocalRecall"
        );
    }
}

#[test]
fn redactor_scrubs_registered_literals_via_redaction_kernel_longest_first() {
    let short_secret = "custom-token-alpha";
    let long_secret = "custom-token-alpha-supersecret-999";
    let redactor = MemoryRedactor::new(vec![
        short_secret.to_owned(),
        long_secret.to_owned(),
        "tiny".to_owned(), // ignored (< 8 bytes)
    ]);
    assert_eq!(redactor.literal_rule_count(), 2);

    let input = format!("Use {long_secret} and fallback {short_secret} in tests");
    let (redacted, hits) = redactor.redact(&input);
    assert!(!redacted.contains(long_secret));
    assert!(!redacted.contains(short_secret));
    assert_eq!(
        redacted,
        format!("Use {REDACTION_SENTINEL} and fallback {REDACTION_SENTINEL} in tests")
    );
    assert_eq!(hits, 2);
}

#[test]
fn redactor_scrubs_pem_blocks_bearer_tokens_assignments_and_provider_prefixes() {
    let redactor = MemoryRedactor::default();
    let sample = concat!(
        "Authorization: Bearer   eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.secret\n",
        "standalone jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.signaturepart12345\n",
        "api_key = \"super_secret_value_12345\"\n",
        "openai token sk-proj-abcdefghijklmnopqrstuvwxyz123456\n",
        "github token ghp_1234567890abcdefghijklmnopqrstuvwxyz\n",
        "aws key AKIAIOSFODNN7EXAMPLE\n",
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----\n",
        "normal text survives intact"
    );

    let (clean, count) = redactor.redact(sample);
    assert!(count >= 7, "expected at least 7 redactions, got {count}");
    assert!(!clean.contains("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"));
    assert!(!clean.contains("signaturepart12345"));
    assert!(!clean.contains("super_secret_value_12345"));
    assert!(!clean.contains("sk-proj-abcdefghijklmnopqrstuvwxyz123456"));
    assert!(!clean.contains("ghp_1234567890abcdefghijklmnopqrstuvwxyz"));
    assert!(!clean.contains("AKIAIOSFODNN7EXAMPLE"));
    assert!(!clean.contains("MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw"));
    assert!(clean.contains("normal text survives intact"));
}

#[test]
fn redactor_debug_output_never_prints_registered_secrets() {
    let secret = "ultra-classified-literal-9876543210";
    let redactor = MemoryRedactor::new(vec![secret.to_owned()]);
    let debug_text = format!("{redactor:?}");
    assert!(!debug_text.contains(secret));
    assert!(debug_text.contains("literal_rule_count"));
}

#[test]
fn redactor_strips_terminal_escape_and_bidi_spoofing_sequences() {
    let redactor = MemoryRedactor::default();
    let hostile = "\x1b[31mred\x1b[0m \u{202E}spoofed\u{202C} safe";
    let (clean, _) = redactor.redact_and_sanitize(hostile);
    assert!(!clean.contains('\x1b'));
    assert!(!clean.contains('\u{202E}'));
    assert!(clean.contains("safe"));
}

#[test]
fn redactor_scrubs_embedded_url_credentials_while_preserving_emails_and_at_paths() {
    let redactor = MemoryRedactor::default();
    let sample = concat!(
        "db=postgres://admin:supersecret@db.internal:5432/app ",
        "api=https://user:my_token@api.example.com/v1/items?k=v ",
        "git=https://token_only@git.example.com/org/repo.git ",
        "cache=redis://:p@ssword@cache.local:6379/0 ",
        "mq=amqp://broker:secret123@[::1]:5672/vhost ",
        "contact=alice@example.com ",
        "profile=https://example.com/@handle/posts ",
        "search=https://example.com/find?email=alice@example.com"
    );

    let (clean, hits) = redactor.redact(sample);
    assert_eq!(hits, 5);
    assert!(clean.contains("db=postgres://[REDACTED]@db.internal:5432/app"));
    assert!(clean.contains("api=https://[REDACTED]@api.example.com/v1/items?k=v"));
    assert!(clean.contains("git=https://[REDACTED]@git.example.com/org/repo.git"));
    assert!(clean.contains("cache=redis://[REDACTED]@cache.local:6379/0"));
    assert!(clean.contains("mq=amqp://[REDACTED]@[::1]:5672/vhost"));
    assert!(!clean.contains("supersecret"));
    assert!(!clean.contains("my_token"));
    assert!(!clean.contains("token_only"));
    assert!(!clean.contains("p@ssword"));
    assert!(!clean.contains("secret123"));

    // Ordinary emails and `@` in URL paths/queries must survive untouched.
    assert!(clean.contains("contact=alice@example.com"));
    assert!(clean.contains("profile=https://example.com/@handle/posts"));
    assert!(clean.contains("search=https://example.com/find?email=alice@example.com"));

    // Redaction must be idempotent on already-redacted URLs.
    let (second_pass, second_hits) = redactor.redact(&clean);
    assert_eq!(second_pass, clean);
    assert_eq!(second_hits, 0);

    // Byte-level redaction must equally scrub embedded URL credentials.
    let clean_bytes = redactor.redact_bytes(b"postgres://admin:bytesecret@db.internal:5432/app");
    assert_eq!(
        String::from_utf8(clean_bytes).expect("utf8"),
        "postgres://[REDACTED]@db.internal:5432/app"
    );
}

#[test]
fn confined_store_enforces_cross_scope_blob_isolation_and_integrity_checks() {
    let dir = TempDir::new().expect("tempdir");
    let store = ConfinedMemoryStore::open(dir.path().join("store")).expect("open store");

    let scope_a = ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(b"project-alpha"),
        label: Some("alpha".to_owned()),
    };
    let scope_b = ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(b"project-beta"),
        label: Some("beta".to_owned()),
    };

    let payload = b"curated memory payload for alpha";
    let blob_ref = store
        .store_contribution_blob(&scope_a, payload)
        .expect("store blob");

    let loaded = store
        .load_contribution_blob(&scope_a, &blob_ref)
        .expect("load own blob");
    assert_eq!(loaded, payload);

    // Cross-scope lookup must fail closed.
    let cross_err = store
        .load_contribution_blob(&scope_b, &blob_ref)
        .expect_err("scope B must not access scope A blobs");
    assert!(matches!(cross_err, MemoryExtError::NotFound(_)));

    // Non-content-addressed BlobRef must fail closed.
    let opaque_ref = BlobRef::new("blob:opaque-id").expect("valid ref");
    let opaque_err = store
        .load_contribution_blob(&scope_a, &opaque_ref)
        .expect_err("opaque blob ref must be rejected");
    assert!(matches!(opaque_err, MemoryExtError::InvalidArgument(_)));

    // Tampering with stored blob bytes must fail SHA-256 verification.
    let digest = ContentDigest::sha256_of(payload);
    let blob_path = format!(
        "scopes/{}/blobs/{}.blob",
        scope_dir_key(&scope_a),
        digest.as_hex()
    );
    store
        .write_private_atomic(&blob_path, b"tampered-bytes")
        .expect("overwrite blob");
    let integrity_err = store
        .load_contribution_blob(&scope_a, &blob_ref)
        .expect_err("tampered blob must fail integrity check");
    assert!(matches!(integrity_err, MemoryExtError::Internal(_)));
}

#[test]
fn confined_store_rejects_path_traversal_and_reserved_metadata_components() {
    let dir = TempDir::new().expect("tempdir");
    let store = ConfinedMemoryStore::open(dir.path().join("store")).expect("open store");

    for bad_path in [
        "../escape.txt",
        "/etc/passwd",
        "scopes/.git/config",
        "scopes/.oms/secret",
        "scopes/.oms-meta/file",
        "",
    ] {
        assert!(
            store.write_private_atomic(bad_path, b"nope").is_err(),
            "expected rejection for `{bad_path}`"
        );
    }
}

#[cfg(unix)]
#[test]
fn confined_store_blocks_symlinks_on_read_write_and_erasure() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new().expect("tempdir");
    let outside = TempDir::new().expect("outside tempdir");
    let target_file = outside.path().join("victim.txt");
    std::fs::write(&target_file, b"do not touch").expect("seed victim file");

    let store_dir = dir.path().join("store");
    let store = ConfinedMemoryStore::open(&store_dir).expect("open store");
    let link_path = store_dir.join("evil-link.txt");
    symlink(&target_file, &link_path).expect("create symlink");

    let read_err = store
        .read_bounded("evil-link.txt", 1024)
        .expect_err("symlink read must be blocked");
    assert!(matches!(read_err, MemoryExtError::SymlinkBlocked { .. }));

    let write_err = store
        .write_private_atomic("evil-link.txt", b"overwrite")
        .expect_err("symlink write must be blocked");
    assert!(matches!(write_err, MemoryExtError::SymlinkBlocked { .. }));

    let erase_err = store
        .overwrite_and_remove_file("evil-link.txt")
        .expect_err("symlink erasure must be blocked");
    assert!(matches!(erase_err, MemoryExtError::SymlinkBlocked { .. }));

    assert_eq!(
        std::fs::read(&target_file).expect("read victim"),
        b"do not touch"
    );
}

#[cfg(unix)]
#[test]
fn confined_store_refuses_world_writable_existing_root_directory() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().expect("tempdir");
    let open_dir = dir.path().join("world-writable");
    std::fs::create_dir(&open_dir).expect("create dir");
    std::fs::set_permissions(&open_dir, std::fs::Permissions::from_mode(0o777))
        .expect("set world-writable");

    let err = ConfinedMemoryStore::open(&open_dir)
        .expect_err("world-writable root directory must fail closed");
    assert!(matches!(err, MemoryExtError::Storage { .. }));
}
