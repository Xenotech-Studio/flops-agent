# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-19

### Added

- Realtime audio/text/tool abstractions, OpenAI Realtime and Qwen Omni Realtime
  adapters, `RealtimeSessionBridge`, canonical history seeding and write-back
  helpers, and the optional `realtime` dependency extra (`websockets>=12`).
- `tool_definitions` parameter on `register_on_executor_package` so host
  products can inject product-specific schemas for the nine built-in executor
  basic tools while retaining framework routing and capability requirements.
- Configurable `ProjectionConfig.user_soft_trim_exempt_field` (default
  `"isMeta"` for backward compatibility) and optional
  `ProjectionConfig.user_soft_trim_exempt_predicate` for user soft-trim
  exemption during compaction and realtime history seeding.
- Public `Runtime.patch_session_meta(session, patch, *, keys=None)` and
  `Runtime.clear_session_suspended_if(session, predicate, *, keys=None)` to run
  surgical metadata updates and conditional suspend-marker clears off-loop
  inside the same per-session serialized, cancel-shielded I/O lane as history
  and lifecycle marker writes.

### Changed

- Removed Flops product-specific copy (`tmp/` review exemption, server-side
  conda wrapping details, and product-only tool names) from the default
  `flops_agent.tools.on_executor.BASIC_TOOLS` descriptions while keeping all
  nine tool names and parameter contracts compatible.
- Unified realtime history seeding (`build_realtime_history_seed`) with normal
  compaction projection so both obey `ProjectionConfig.user_soft_trim_exempt`
  without implicitly equating `is_system` with `isMeta`.
- Updated `pyproject.toml` to PEP 639 SPDX license metadata (`license = "MIT"`,
  `license-files = ["LICENSE"]`), enabled the `realtime` extra in CI and
  release verification, and added release-tag, test, typecheck, and isolated
  artifact smoke gates to the PyPI publish workflow.

### Fixed

- Preserved `0.3.0` rollback and mixed-deployment compatibility in
  `stable_compaction`: `parameters()` omits `user_soft_trim_exempt_field` when
  equal to the `0.3.0` default `"isMeta"` (keeping `parameters_sha256`
  identical) while persisting any non-default value explicitly, and
  `frozen_config()` fails closed with `ProjectionFailure` on unknown or
  malformed projection parameters instead of raising raw `TypeError` or
  silently discarding unknown semantics.
- Shielded worker-thread database calls inside `Runtime`'s per-session I/O lane
  against mid-write task cancellation so an in-flight thread always completes
  before releasing the session lock and propagating `CancelledError`, preventing
  duplicate or out-of-order writes from cancellation settlement or concurrent
  writers.
- Shared per-session database lock registries across `Runtime.with_overrides`
  when the derived runtime uses the same `database`, and scoped locks weakly
  per event loop to avoid leaks or cross-loop reuse errors.
- Hardened realtime bridge close boundaries, single-item side-queue draining,
  response isolation, tool delivery, interruption write-back, and Qwen protocol
  conformance.

## [0.3.0] - 2026-12-11

### Removed

- **Breaking:** the OpenAI/LiteLLM duck-shape fallback in `StreamAccumulator`.
  `LLMStreamClient.acompletion` must now yield typed `StreamChunk` values; a
  provider SDK object raises `TypeError` instead of being silently adapted.
  Translate wire formats inside the client, as `OpenAIStreamClient` does.

### Added

- `ProviderStreamChunk` in the public facade and stream contract to surface
  provider-side activity without dispatching to the local tool executor, with
  guaranteed upstream async-iterator closure on completion, failure, or stop.
- Pre-output steering (cancelling and replacing an in-flight LLM attempt when
  steering input arrives before visible output begins) and bounded completion
  retries via `LLMStreamRetryPolicy`.
- `Runner.before_llm_call` (fired before each `acompletion` attempt, including
  retries) and `Runner.on_stream_open` (fired once the stream handle opens)
  lifecycle hooks.
- One-shot deterministic request recovery via `Runner.recover_llm_failure`,
  evaluated before ordinary transient retry classification.
- Authoritative runner cancellation and tool-dispatch state:
  `Runner.stream_acc` holds only the current uncommitted, non-discarded stream
  attempt; `Runner.in_dispatch` and `Runner.dispatch_committed_count` advance
  synchronously immediately after each tool message appends to `Session`;
  explicit stops settle `on_cancelled()` and emit `Cancelled` once.
- Stable compaction generations with frozen tool projections, forced context
  compaction, recursive summary folding on context overflow, exact run-boundary
  planning within send limits, repetition abbreviation, and measured compaction
  diagnostics.
- Identity-chain history verification for stable compaction generations
  (`history_digest_version` 3). With `identity_field`, `initial_state` and every
  later generation hash only the persistence identity each message carries, never
  its content; `adopt_identity` re-keys a content-verified v2 generation without
  changing its decisions. Sound only when the persistence layer issues a new
  identity whenever a message's model-visible content changes. A summarized prefix
  containing unidentified (uncommitted) turns is refused with
  `history_identity_incomplete`. v2 content generations are unchanged.
- Optional `prepare_message` for `stable_compaction.project`, `plan`, and
  `choose_recent_boundary`. Callers may pass stored rows (for example still
  encrypted); only the retained tail and the older rows a rule actually reads
  (reinjected tool results, the calls naming them, tool names the window cannot
  resolve) are prepared, with results byte-identical to preparing everything.
  Identity-chain (v3) generations only; content-digest generations prepare all
  rows. `ProjectionConfig.expand_canonical_to_llm_messages` accepts a precomputed
  `tool_call_names` map.
- Support for windowed `MutableSequence` `Session.messages` containers, bounded
  compaction scans, lazy reverse tool reinject scans, async
  `clear_session_suspended`, and `Session` intent helpers.
- Optional `Database.synchronize_session` capability for atomic, identity-aware
  reconciliation when independent writers append to a live session. Existing
  database implementations retain their count-based synchronization behavior.
- Typed boundary contracts for provider stream chunks, tool calls and outcomes,
  dispatch records, run metadata, and interaction events in the public event
  union, backed by public-surface contract tests.

### Changed

- Normalized provider chunks at the framework boundary and tightened runtime
  contracts for embedding applications.
- Calibrated compaction token estimation for CJK content and improved summary
  preservation with raw-history backfilling within budget.
- Clarified neutral `Session` and tool-package extension points and rewrote
  framework documentation in English around a Learn / Reference structure.

### Fixed

- Exempted `isMeta` system notifications from user soft-trim during compaction.
- Persisted shutdown interruption markers in `Runtime.shutdown` before returning
  so graceful reloads are not misclassified as crashes on recovery.
- Standardized framework metadata timestamps to UTC.
- Handled dict returns from `MessageList.find_tool_call_message` and verified
  compaction summary sources with normalized history checks.

## [0.2.0] - 2026-09-14

### Added

- An independently installable service-agent kernel with run lifecycle,
  streaming SSE, cancellation, suspension, persistence, recovery, compaction,
  and tool dispatch primitives.
- Explicit `TransportKey` value-object injection for transport cryptography.
- A `src/` package layout, typed public facade, runnable sample product, and
  tutorial documentation for framework users.

### Changed

- Removed deployment-specific assumptions so the kernel accepts explicit values
  and application-provided seams instead of reading host configuration.
- Corrected lifecycle, stream-retry, compaction, crypto, and persistence edge
  cases discovered while stabilizing the public API.

[Unreleased]: https://github.com/Xenotech-Studio/flops-agent/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/Xenotech-Studio/flops-agent/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Xenotech-Studio/flops-agent/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Xenotech-Studio/flops-agent/releases/tag/v0.2.0
## Continue reading

You have reached the end of this reading path. After checking the released version, return to [Learn](README.md) to work through the complete flow, or to [Reference](reference.md) to look up interfaces and limits.
