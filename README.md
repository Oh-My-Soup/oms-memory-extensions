# oms-memory-extensions

Opt-in retrieval memory backends for [OMS](https://github.com/Oh-My-Soup/oms-next):

- **`hindsight`** (`feature = "hindsight"`): Remote Hindsight memory backend implementing `oms_sdk::MemorySystem`, featuring source-bounded DNS-pinned brokered HTTP streaming (`HttpCredentialBroker::execute_http_pinned_stream` + `RedirectPolicy::DenyAll`), `BankScope` routing (`Global`, `PerProject`, `PerProjectTagged`), curated `MentalModelManager` / `MentalModelSeed` lifecycle, durable idempotent outbox queuing, pre-egress secret scrubbing via `oms-redaction-kernel`, and hard `delete_scope` erasure.
- **`sharpshooter`** (`feature = "sharpshooter"`): Local friction-gated project decision memory backend implementing `oms_sdk::MemorySystem`, featuring `FrictionExtractorPort` with host-enforced verbatim evidence admission, confined atomic `DecisionDeltaQueue` (`ConfinedRoot` + `oms_platform_user::private::replace_file`), friction-gated `DecisionConsolidator` over `architecture.md`, `product.md`, and `style.md`, pre-persistence secret scrubbing via `oms-redaction-kernel`, and hard `delete_scope` erasure.

## Security Invariants

- `#![forbid(unsafe_code)]` across the crate.
- Typed `PromptContribution`s are placed strictly in `SessionStartMemory` or `TurnLocalRecall`; memory backends never emit `SystemInstructions` or `ToolDefs` and never mutate system prompt authority.
- All outbound HTTP traffic in `HindsightClient` validates URLs and resolved DNS records fail-closed against SSRF/rebinding, pins resolved socket addresses into source-bounded `HttpCredentialBroker::execute_http_pinned_stream` calls with `RedirectPolicy::DenyAll`, and refuses to construct with brokers that lack this support.
- All local storage uses directory-handle confinement (`ConfinedRoot`) and private atomic file replacement (`oms_platform_user::private::replace_file`) with bounded file sizes, queue capacities, and entry counts.
- All persisted and outbound memory payloads pass through `oms-redaction-kernel` plus credential-pattern scrubbing before leaving the process or landing on disk.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-platform`, and `oms-engine` next to this repo.

```bash
cargo test --workspace --all-features
```

## License

[MIT](LICENSE)
