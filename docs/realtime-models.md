# Realtime Model Sessions

> **SDK availability:** Supported across **Python (`flops-agent >= 0.4.0`, PyPI, optional extra `flops-agent[realtime]`)**, **JavaScript / TypeScript (`flops_agent_js`, local source — not yet in npm `0.3.0`)**, and **Rust (`flops_agent_rust`, local source — not yet published on crates.io)**.

`flops_agent.realtime` provides the bidirectional client, event, history-seeding,
and session write-back abstractions for realtime multimodal models (such as
OpenAI Realtime and Alibaba Cloud DashScope Qwen-Omni Realtime), complementing
the turn-based `LLMStreamClient` seam.

## Quick example

Open a realtime call against an existing conversation `session_id`, seed prior
messages, forward a live user turn, and drain canonical `SessionWriteBackEvent`
frames cleanly at `end_call`:

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
from flops_agent import (
    OpenAIRealtimeClient,
    RealtimeSessionBridge,
    RealtimeSessionConfig,
    SessionWriteBackEvent,
    TurnDetectionConfig,
)

client = OpenAIRealtimeClient(
    model="gpt-realtime",
    api_key="...",              # product-supplied credential (or custom transport=...)
)
bridge = RealtimeSessionBridge(
    client=client,
    session_id="sess-1",
    config=RealtimeSessionConfig(
        voice="marin",
        turn_detection=TurnDetectionConfig(mode="server_vad"),
    ),
)

report = await bridge.start(
    history_messages=[
        {"role": "user", "content": "Prior context"},
        {"role": "assistant", "content": "Noted."},
    ]
)
await bridge.send_text("Give me a quick spoken status update.")

async for ev in bridge.events():
    if isinstance(ev, SessionWriteBackEvent):
        # Persist ev.messages via Database.append_messages / replace_message
        print(ev.record_kind, ev.operation, ev.idempotency_key)
        break

summary = await bridge.end_call()
# summary.final_write_backs holds any undelivered or terminal write-backs
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```ts
import {
  OpenAIRealtimeClient,
  RealtimeSessionBridge,
  RealtimeSessionConfig,
  SessionWriteBackEvent,
  TurnDetectionConfig,
} from "flops_agent_js";

const client = new OpenAIRealtimeClient({
  model: "gpt-realtime",
  api_key: "...",               // product-supplied credential (or custom transport)
});
const bridge = new RealtimeSessionBridge({
  client,
  session_id: "sess-1",
  config: new RealtimeSessionConfig({
    voice: "marin",
    turn_detection: new TurnDetectionConfig({ mode: "server_vad" }),
  }),
});

const report = await bridge.start({
  history_messages: [
    { role: "user", content: "Prior context" },
    { role: "assistant", content: "Noted." },
  ],
});
await bridge.send_text("Give me a quick spoken status update.");

for await (const ev of bridge.events()) {
  if (ev instanceof SessionWriteBackEvent) {
    // Persist ev.messages via Database.append_messages / replace_message
    console.log(ev.record_kind, ev.operation, ev.idempotency_key);
    break;
  }
}

const summary = await bridge.end_call();
// summary.final_write_backs holds any undelivered or terminal write-backs
```

</details>
<details>
<summary>Rust</summary>

```rust
use std::sync::Arc;
use futures::StreamExt;
use serde_json::json;
use flops_agent_rust::{
    OpenAIRealtimeClient, RealtimeCloseReason, RealtimeOutputEvent,
    RealtimeSessionBridge, RealtimeSessionConfig, TurnDetectionConfig,
    TurnDetectionMode,
};

let client = Arc::new(
    OpenAIRealtimeClient::new("gpt-realtime")
        .with_api_key("..."),   // product-supplied credential (or .with_transport(...))
);
let bridge = RealtimeSessionBridge::new(
    client,
    "sess-1",
    Some(RealtimeSessionConfig {
        voice: Some("marin".to_string()),
        turn_detection: Some(TurnDetectionConfig {
            mode: TurnDetectionMode::ServerVad,
            ..Default::default()
        }),
        ..Default::default()
    }),
    None,
    None,
);

let history = vec![
    json!({"role": "user", "content": "Prior context"}).as_object().unwrap().clone(),
    json!({"role": "assistant", "content": "Noted."}).as_object().unwrap().clone(),
];
let _report = bridge.start(&history, None, None, None).await?;
bridge.send_text("Give me a quick spoken status update.", "user", None, true).await?;

let mut events = bridge.events().await?;
while let Some(ev) = events.next().await {
    if let RealtimeOutputEvent::SessionWriteBack(wb) = ev {
        // Persist wb.messages via Database::append_messages / replace_message
        println!("{:?} {:?} {}", wb.record_kind, wb.operation, wb.idempotency_key);
        break;
    }
}

let summary = bridge.end_call(RealtimeCloseReason::CallEnded, 1000, "", false).await?;
// summary.final_write_backs holds any undelivered or terminal write-backs
```

</details>
<!-- /lang-tabs -->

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
- `end_call()` defaults to `emit_to_events=false`: it atomically
  drains any undelivered write-backs plus terminal flushes into
  `summary.final_write_backs` and marks them delivered so `events()` never
  duplicates them — making `end_call(); break` inside the event loop lossless.
  Pass `emit_to_events=true` when an external task ends a call whose active
  `events()` consumer will run to EOF.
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
  `execution_status="unknown"`, `cancelled=false`, `retry_safe=false`). Mid-flight
  transport failures set `delivery_uncertain=true` and raise
  `ToolResultDeliveryAmbiguousError` (`RealtimeError::ToolResultDeliveryAmbiguous` in Rust) on blind retry.

## Provider Capability Matrix & Fidelity Limits

| Capability | OpenAI Realtime (`ga`) | OpenAI Realtime (`beta`) | Qwen Omni Realtime (default) |
|---|---|---|---|
| Wire session schema | Nested (`session.type="realtime"`) | Flat (`OpenAI-Beta: realtime=v1`) | Flat (`session_schema="flat"`) or nested |
| Output modalities normalization | `["audio"]` (audio + transcript) or `["text"]` | `["text", "audio"]` or subset | Audio always normalized to `["text", "audio"]`; text-only `["text"]` |
| Default flat output audio format | `audio/pcm` @ 24 kHz | `pcm16` | `pcm24` (24 kHz PCM) |
| Tool schema | Flat (`type="function", name=...`) | Flat | Configurable `tool_schema="nested"` (default) or `"flat"` |
| Clearing `tools` mid-session | Pass empty `tools` -> `"tools": []` | Pass empty `tools` -> `"tools": []` | Pass empty `tools` -> `"tools": []` |
| History injection default | `conversation_items` | `conversation_items` | `instructions_context` (conservative) |
| Historical `function_call` / `function_call_output` items | Supported (never re-executed; dangling calls repaired by policy) | Supported (never re-executed) | Disabled by default (opt-in after model verification) |
| Live `function_call_output` submission | Supported | Supported | Supported |
| Realtime image input | `conversation.item.create` (`input_image`) | Unsupported | `input_image_buffer.append` (JPEG <= 256 KB b64, audio-first enforced by default) |
| `conversation.item.truncate` | Supported (audio turns only) | Supported (audio turns only) | Disabled by default (opt-in after model verification) |
| Assistant raw audio replay from text history | **Unsupported** (`audio_lossless=false`) | **Unsupported** | **Unsupported** |
| User audio waveform recovery on re-call | **Unsupported** (`audio_not_recoverable`) | **Unsupported** | **Unsupported** |

## Testing Separation

- **Offline unit & wire-protocol tests** (Python `tests/test_realtime_*.py`, JS/TS `tests/test_realtime.test.ts`, Rust `tests/realtime_parity.rs`) run against
  in-memory fake `RealtimeWebSocket` / `RealtimeTransportFactory` implementations
  with zero network access and zero credentials.
- **Live provider API verification** is intentionally separated from the offline
  test suite and requires product-supplied credentials and target model snapshots
  (in particular, per-model verification of Qwen-Omni `tool_schema` nested vs
  flat, `input_audio_transcription.model`, `conversation.item.create`, and
  `conversation.item.truncate` before opting in via client flags or
  `capabilities_override`).
