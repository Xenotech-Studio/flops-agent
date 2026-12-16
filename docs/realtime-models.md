# Realtime Model Sessions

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
| Tool-call pairing, historical `call_id` isolation, `SessionWriteBackEvent` | Framework |
| `Database` persistence (`append_messages` / `replace_message`), `keys`, auth | **Product** |
| API key / ephemeral token acquisition, BYOK routing, proxy endpoints | **Product** |
| Media topology (browser WebRTC vs server WebSocket relay), audio storage | **Product** |
| Playback timing (`audio_end_ms`) & optional client-aligned `heard_transcript` | **Product** |
| Concurrency lease between realtime calls and turn-based `Runtime` / `RunPool` | **Product** |
| Tool subset selection & compaction/summarization scheduling | **Product** |

## Provider Capability Matrix & Fidelity Limits

| Capability | OpenAI Realtime (`ga`) | OpenAI Realtime (`beta`) | Qwen Omni Realtime (default) |
|---|---|---|---|
| Wire session schema | Nested (`session.type="realtime"`) | Flat (`OpenAI-Beta: realtime=v1`) | Flat (`session_schema="flat"`) or nested |
| History injection default | `conversation_items` | `conversation_items` | `instructions_context` (conservative) |
| Historical `function_call` / `function_call_output` items | Supported (never re-executed) | Supported (never re-executed) | Disabled by default (opt-in after model verification) |
| Live `function_call_output` submission | Supported | Supported | Supported |
| Realtime image input | `conversation.item.create` (`input_image`) | Unsupported | `input_image_buffer.append` |
| `conversation.item.truncate` | Supported | Supported | Disabled by default (opt-in after model verification) |
| Assistant raw audio replay from text history | **Unsupported** (`audio_lossless=False`) | **Unsupported** | **Unsupported** |
| User audio waveform recovery on re-call | **Unsupported** (`audio_not_recoverable`) | **Unsupported** | **Unsupported** |

## Testing Separation

- **Offline unit & wire-protocol tests** (`tests/test_realtime_*.py`) run against
  in-memory fake `RealtimeWebSocket` / `RealtimeTransportFactory` implementations
  with zero network access and zero credentials.
- **Live provider API verification** is intentionally separated from the offline
  test suite and requires product-supplied credentials and target model snapshots
  (in particular, per-model verification of Qwen-Omni `conversation.item.create`
  and `conversation.item.truncate` before opting in via `capabilities_override`).
