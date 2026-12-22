# Realtime Model Sessions

> **SDK availability:** Currently supported in **Python (`flops-agent >= 0.4.0`, optional extra `flops-agent[realtime]`) only**. Realtime multimodal sessions (`RealtimeClient`, `RealtimeSession`, `RealtimeSessionBridge`, `OpenAIRealtimeClient`, `QwenOmniRealtimeClient`) are **not yet implemented** in `flops_agent_js` or `flops_agent_rust`.

`flops_agent.realtime` provides the bidirectional client, event, history-seeding,
and session write-back abstractions for realtime multimodal models (such as
OpenAI Realtime and Alibaba Cloud DashScope Qwen-Omni Realtime), complementing
the turn-based `LLMStreamClient` seam.

## Responsibility Boundary

The framework owns only protocol-level lifecycle, typed bidirectional events,
history conversion with fidelity reporting, tool-call pairing, and interruption /
error classification:

| Concern | Owner |
|---|---|
| `RealtimeClient`, `RealtimeSession`, `RealtimeSessionBridge` | Framework |
| Bidirectional `RealtimeInputEvent` / `RealtimeOutputEvent` vocabulary | Framework |
| Provider wire adapters (`OpenAIRealtimeClient`, `QwenOmniRealtimeClient`) | Framework |
| Existing-session history seeding & fidelity warnings (`HistoryReplayReport`) | Framework |
| Tool-call pairing, historical `call_id` isolation, single-channel `SessionWriteBackEvent` | Framework |
| `Database` persistence (`append_messages` / `replace_message`), `keys`, auth | **Product** |
| API key / ephemeral token acquisition, BYOK routing, proxy endpoints | **Product** |
| Media topology (browser WebRTC vs server WebSocket relay), audio storage | **Product** |
| Playback timing (`audio_end_ms`) & optional client-aligned `heard_transcript` | **Product** |
| Concurrency lease between realtime calls and turn-based `Runtime` / `RunPool` | **Product** |
| Tool subset selection & compaction/summarization scheduling | **Product** |

## Single Write-Back Channel & Tool Pairing Guarantees

- All `SessionWriteBackEvent` records flow through ONE wakeable async stream
  (`bridge.events()`), carrying a deterministic `idempotency_key` and canonical
  message `external_id`s. Methods like `send_text`, `submit_tool_result`, and
  `interrupt` never double-emit write-backs via both return values and `events()`.
- `await bridge.end_call()` defaults to `emit_to_events=False`: it atomically
  drains any undelivered write-backs plus terminal flushes into
  `summary.final_write_backs` and marks them delivered so `events()` never
  duplicates them — making `summary = await bridge.end_call(); break` inside
  `async for ev in bridge.events():` lossless. Pass `emit_to_events=True` when
  an external task ends a call whose active `events()` consumer will run to EOF.
- Tool exchanges are flushed atomically as paired `tool_exchange` tuples
  `(assistant(tool_calls=[...]), tool_1, ..., tool_k)` so user barge-in during
  background tool execution never leaves non-adjacent `role="tool"` messages in
  the persisted `Session`.
- `submit_tool_result` keeps `call_id` in `pending_tool_calls` until wire
  delivery succeeds, never sends `response.create` while another response is
  active or when the originating response was cancelled/failed (using an explicit
  target-response auto-respond state machine), and resolves concurrent in-flight
  `end_call()` cleanly without double-counting, duplicate writes, or falsely
  claiming external cancellation succeeded (`fidelity="delivery_unknown"`,
  `execution_status="unknown"`, `cancelled=False`, `retry_safe=False`). Mid-flight
  transport failures set `delivery_uncertain=True` and raise
  `ToolResultDeliveryAmbiguousError` on blind retry.

## Provider Capability Matrix & Fidelity Limits

| Capability | OpenAI Realtime (`ga`) | OpenAI Realtime (`beta`) | Qwen Omni Realtime (default) |
|---|---|---|---|
| Wire session schema | Nested (`session.type="realtime"`) | Flat (`OpenAI-Beta: realtime=v1`) | Flat (`session_schema="flat"`) or nested |
| Output modalities normalization | `["audio"]` (audio + transcript) or `["text"]` | `["text", "audio"]` or subset | Audio always normalized to `["text", "audio"]`; text-only `["text"]` |
| Default flat output audio format | `audio/pcm` @ 24 kHz | `pcm16` | `pcm24` (24 kHz PCM) |
| Tool schema | Flat (`type="function", name=...`) | Flat | Configurable `tool_schema="nested"` (default) or `"flat"` |
| Clearing `tools` mid-session | Pass `tools=()` -> `"tools": []` | Pass `tools=()` -> `"tools": []` | Pass `tools=()` -> `"tools": []` |
| History injection default | `conversation_items` | `conversation_items` | `instructions_context` (conservative) |
| Historical `function_call` / `function_call_output` items | Supported (never re-executed; dangling calls repaired by policy) | Supported (never re-executed) | Disabled by default (opt-in after model verification) |
| Live `function_call_output` submission | Supported | Supported | Supported |
| Realtime image input | `conversation.item.create` (`input_image`) | Unsupported | `input_image_buffer.append` (JPEG <= 256 KB b64, audio-first enforced by default) |
| `conversation.item.truncate` | Supported (audio turns only) | Supported (audio turns only) | Disabled by default (opt-in after model verification) |
| Assistant raw audio replay from text history | **Unsupported** (`audio_lossless=False`) | **Unsupported** | **Unsupported** |
| User audio waveform recovery on re-call | **Unsupported** (`audio_not_recoverable`) | **Unsupported** | **Unsupported** |

## Testing Separation

- **Offline unit & wire-protocol tests** (`tests/test_realtime_*.py`) run against
  in-memory fake `RealtimeWebSocket` / `RealtimeTransportFactory` implementations
  with zero network access and zero credentials.
- **Live provider API verification** is intentionally separated from the offline
  test suite and requires product-supplied credentials and target model snapshots
  (in particular, per-model verification of Qwen-Omni `tool_schema` nested vs
  flat, `input_audio_transcription.model`, `conversation.item.create`, and
  `conversation.item.truncate` before opting in via client flags or
  `capabilities_override`).
