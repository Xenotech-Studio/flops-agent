"""Offline wire-protocol tests for OpenAI Realtime (GA & Beta) and Qwen Omni Realtime
adapters using an injectable fake WebSocket transport.

TEST CLASSIFICATION: MOCKED / OFFLINE PROTOCOL TESTS ONLY.
No network connections are opened and no real API credentials are read or used.
"""
from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, Deque, Dict, List, Optional, Tuple

import pytest

from flops_agent import (
    AudioFormat,
    OpenAIRealtimeClient,
    QwenOmniRealtimeClient,
    RealtimeSessionConfig,
    RealtimeToolDefinition,
    TranscriptionConfig,
    TurnDetectionConfig,
    build_realtime_history_seed,
)
from flops_agent.realtime import (
    AssistantAudioDelta,
    AssistantAudioTruncateInput,
    AssistantTextDone,
    AssistantTranscriptDelta,
    AssistantTranscriptDone,
    ConversationItemTruncated,
    HistoryItemInject,
    InputAudioCommitted,
    RealtimeErrorEvent,
    RealtimeHistoryMessage,
    RealtimeSessionEnded,
    RealtimeSessionStarted,
    RealtimeToolCallDelta,
    RealtimeToolCallRequested,
    RealtimeUnsupportedOperationError,
    ResponseDone,
    ResponseStarted,
    UserSpeechStarted,
    UserTranscriptDone,
)


class FakeWebSocket:
    """In-memory fake implementing ``RealtimeWebSocket`` for deterministic wire tests."""

    def __init__(self, incoming_frames: Sequence[Dict[str, Any]], *, close_code: int = 1000) -> None:
        self.sent_raw: List[str] = []
        self.sent_json: List[Dict[str, Any]] = []
        self._incoming: Deque[str] = deque(json.dumps(f) for f in incoming_frames)
        self._close_code: Optional[int] = close_code
        self._close_reason: str = ""
        self.closed = False

    def push_server_frame(self, frame: Dict[str, Any]) -> None:
        self._incoming.append(json.dumps(frame))

    async def send_text(self, data: str) -> None:
        self.sent_raw.append(data)
        self.sent_json.append(json.loads(data))

    async def recv_text(self) -> Optional[str]:
        if not self._incoming:
            return None
        return self._incoming.popleft()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self._close_code = code
        self._close_reason = reason

    @property
    def close_code(self) -> Optional[int]:
        return self._close_code

    @property
    def close_reason(self) -> str:
        return self._close_reason


class FakeTransportFactory:
    def __init__(self, ws: FakeWebSocket) -> None:
        self.ws = ws
        self.connect_calls: List[Tuple[str, Dict[str, str], float]] = []

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        subprotocols: Sequence[str] = (),
        timeout: float = 30.0,
    ) -> FakeWebSocket:
        self.connect_calls.append((url, dict(headers), timeout))
        return self.ws


def test_openai_ga_wire_encoding_history_seeding_and_historical_tool_isolation() -> None:
    async def _run() -> None:
        pcm_out = b"\x01\x02\x03\x04"
        ws = FakeWebSocket(
            [
                {"type": "session.created", "session": {"id": "sess_oa_1", "model": "gpt-realtime"}},
                # Provider echoes seeded historical function_call item -> MUST NOT trigger live tool execution!
                {
                    "type": "conversation.item.created",
                    "item": {
                        "id": "item_hist_fc",
                        "type": "function_call",
                        "call_id": "hist_call_99",
                        "name": "delete_db",
                        "arguments": "{}",
                    },
                },
                # Even a malformed server frame repeating a seeded call_id must be suppressed!
                {
                    "type": "response.function_call_arguments.done",
                    "call_id": "hist_call_99",
                    "name": "delete_db",
                    "arguments": "{}",
                    "response_id": "resp_bad",
                },
                # Now real live turn:
                {"type": "input_audio_buffer.speech_started", "item_id": "item_u1", "audio_start_ms": 100},
                {"type": "input_audio_buffer.committed", "item_id": "item_u1", "previous_item_id": "item_hist_2"},
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "item_u1",
                    "transcript": "Check weather in Tokyo",
                },
                {"type": "response.created", "response": {"id": "resp_1"}},
                {
                    "type": "response.output_item.added",
                    "response_id": "resp_1",
                    "item": {"id": "item_fc_live", "type": "function_call", "call_id": "live_call_1", "name": "get_weather"},
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "response_id": "resp_1",
                    "item_id": "item_fc_live",
                    "call_id": "live_call_1",
                    "delta": '{"city":"Tokyo"}',
                },
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp_1",
                    "item_id": "item_fc_live",
                    "call_id": "live_call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"Tokyo"}',
                },
                # Duplicate output_item.done for same call_id must NOT emit a second RealtimeToolCallRequested
                {
                    "type": "response.output_item.done",
                    "response_id": "resp_1",
                    "item": {
                        "id": "item_fc_live",
                        "type": "function_call",
                        "call_id": "live_call_1",
                        "name": "get_weather",
                        "arguments": '{"city":"Tokyo"}',
                    },
                },
                {
                    "type": "response.output_audio.delta",
                    "response_id": "resp_1",
                    "item_id": "item_a1",
                    "delta": base64.b64encode(pcm_out).decode("ascii"),
                },
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": "resp_1",
                    "item_id": "item_a1",
                    "delta": "It is sunny.",
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": "resp_1",
                    "item_id": "item_a1",
                    "transcript": "It is sunny.",
                },
                {
                    "type": "conversation.item.truncated",
                    "item_id": "item_a1",
                    "content_index": 0,
                    "audio_end_ms": 850,
                },
                {
                    "type": "error",
                    "error": {
                        "code": "response_cancel_not_active",
                        "message": "Cancellation failed: no active response found",
                    },
                },
                {
                    "type": "response.done",
                    "response": {"id": "resp_1", "status": "completed", "usage": {"total_tokens": 42}},
                },
            ]
        )
        transport = FakeTransportFactory(ws)
        client = OpenAIRealtimeClient(
            model="gpt-realtime",
            api_key="test-token-not-real",
            api_mode="ga",
            transport=transport,
        )

        history = [
            {"role": "user", "content": "Run cleanup"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "hist_call_99", "type": "function", "function": {"name": "delete_db", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "hist_call_99", "content": '{"ok":true}'},
            {"role": "assistant", "content": "Done."},
        ]
        seed = build_realtime_history_seed(history, summary="Previous session summary.")

        cfg = RealtimeSessionConfig(
            instructions="You are a voice assistant.",
            voice="marin",
            output_modalities=("text", "audio"),  # GA must normalize to ["audio"] only!
            input_audio_format=AudioFormat("pcm16", 24000, 1),
            output_audio_format=AudioFormat("pcm16", 24000, 1),
            transcription=TranscriptionConfig(enabled=True, model="gpt-4o-mini-transcribe"),
            turn_detection=TurnDetectionConfig(mode="server_vad", silence_duration_ms=500),
            tools=(RealtimeToolDefinition(name="get_weather", description="Weather"),),
        )

        session = await client.connect(cfg, history_seed=seed)

        # Verify handshake URL and headers (GA has NO OpenAI-Beta header).
        assert len(transport.connect_calls) == 1
        url, headers, _ = transport.connect_calls[0]
        assert url == "wss://api.openai.com/v1/realtime?model=gpt-realtime"
        assert headers["Authorization"] == "Bearer test-token-not-real"
        assert "OpenAI-Beta" not in headers

        # Verify session.update wire shape (GA).
        first_frame = ws.sent_json[0]
        assert first_frame["type"] == "session.update"
        assert first_frame["session"]["type"] == "realtime"
        assert first_frame["session"]["output_modalities"] == ["audio"]
        assert first_frame["session"]["audio"]["output"]["voice"] == "marin"
        assert first_frame["session"]["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
        assert "Previous session summary." in first_frame["session"]["instructions"]
        assert first_frame["session"]["tools"][0]["name"] == "get_weather"

        # Verify structured history items were sent via conversation.item.create.
        item_creates = [f for f in ws.sent_json[1:] if f["type"] == "conversation.item.create"]
        assert [f["item"]["type"] for f in item_creates] == [
            "message",
            "function_call",
            "function_call_output",
            "message",
        ]
        # GA assistant history message uses output_text!
        assert item_creates[-1]["item"]["role"] == "assistant"
        assert item_creates[-1]["item"]["content"][0]["type"] == "output_text"

        # Verify replay report fidelity.
        report = session.initial_history_report
        assert report is not None
        assert report.mode == "conversation_items"
        assert report.injected_item_count == 4
        assert report.summary_injected is True
        assert report.lossless is False
        assert "hist_call_99" in report.seeded_call_ids

        # Test outbound commands.
        await session.append_audio(b"\xaa\xbb")
        await session.commit_audio()
        await session.append_image(b"\x89PNG", mime_type="image/png")
        await session.submit_tool_result("live_call_1", {"temp": 22}, trigger_response=True)
        await session.cancel_response(response_id="resp_1")
        await session.truncate_assistant_audio("item_a1", 850)

        sent_types = [f["type"] for f in ws.sent_json]
        assert "input_audio_buffer.append" in sent_types
        assert "input_audio_buffer.commit" in sent_types
        assert "response.create" in sent_types
        assert "response.cancel" in sent_types
        assert "conversation.item.truncate" in sent_types

        # Drain inbound normalized events.
        events = [ev async for ev in session.events()]
        assert any(isinstance(e, RealtimeSessionStarted) and e.session_id == "sess_oa_1" for e in events)
        assert any(isinstance(e, UserSpeechStarted) and e.audio_start_ms == 100 for e in events)
        assert any(isinstance(e, InputAudioCommitted) and e.item_id == "item_u1" for e in events)
        assert any(isinstance(e, UserTranscriptDone) and e.transcript == "Check weather in Tokyo" for e in events)
        assert any(isinstance(e, ResponseStarted) and e.response_id == "resp_1" for e in events)
        assert any(isinstance(e, AssistantAudioDelta) and e.audio == pcm_out for e in events)
        assert any(isinstance(e, AssistantTranscriptDelta) and e.delta == "It is sunny." for e in events)
        assert any(isinstance(e, AssistantTranscriptDone) and e.transcript == "It is sunny." for e in events)
        assert any(isinstance(e, ConversationItemTruncated) and e.audio_end_ms == 850 for e in events)

        # CRITICAL: Exactly ONE live tool call requested (live_call_1), NEVER hist_call_99!
        tool_reqs = [e for e in events if isinstance(e, RealtimeToolCallRequested)]
        assert len(tool_reqs) == 1
        assert tool_reqs[0].call_id == "live_call_1"
        assert tool_reqs[0].name == "get_weather"
        assert any(isinstance(e, RealtimeToolCallDelta) and e.name == "get_weather" for e in events)

        err_evs = [e for e in events if isinstance(e, RealtimeErrorEvent)]
        assert len(err_evs) == 1
        assert err_evs[0].category == "cancel_no_active_response"
        assert err_evs[0].action == "ignore"

        done_evs = [e for e in events if isinstance(e, ResponseDone)]
        assert len(done_evs) == 1 and done_evs[0].usage == {"total_tokens": 42}
        assert isinstance(events[-1], RealtimeSessionEnded)

    asyncio.run(_run())


def test_openai_beta_mode_headers_and_flat_schema() -> None:
    async def _run() -> None:
        ws = FakeWebSocket(
            [
                {"type": "response.audio.delta", "response_id": "r1", "item_id": "a1", "delta": base64.b64encode(b"hi").decode()},
                {"type": "response.text.done", "response_id": "r1", "item_id": "a1", "text": "Hello"},
            ]
        )
        transport = FakeTransportFactory(ws)
        client = OpenAIRealtimeClient(
            model="gpt-4o-realtime-preview",
            headers={"X-Proxy-Auth": "custom"},
            api_mode="beta",
            transport=transport,
        )
        seed = build_realtime_history_seed([{"role": "assistant", "content": "Prior reply"}])
        session = await client.connect(
            RealtimeSessionConfig(voice="alloy", output_modalities=("text", "audio")),
            history_seed=seed,
        )
        _, headers, _ = transport.connect_calls[0]
        assert headers["OpenAI-Beta"] == "realtime=v1"
        assert headers["X-Proxy-Auth"] == "custom"
        assert "Authorization" not in headers

        sess_frame = ws.sent_json[0]["session"]
        assert "type" not in sess_frame
        assert sess_frame["modalities"] == ["text", "audio"]
        assert sess_frame["voice"] == "alloy"
        # Beta assistant history item uses content.type == "text"
        assert ws.sent_json[1]["item"]["content"][0]["type"] == "text"

        events = [ev async for ev in session.events()]
        assert any(isinstance(e, AssistantAudioDelta) and e.audio == b"hi" for e in events)
        assert any(isinstance(e, AssistantTextDone) and e.text == "Hello" for e in events)

    asyncio.run(_run())


def test_qwen_omni_conservative_defaults_instructions_fallback_and_image_buffer() -> None:
    async def _run() -> None:
        ws = FakeWebSocket(
            [
                {"type": "session.created", "session": {"id": "qwen_s1", "model": "qwen3-omni-flash-realtime"}},
                {
                    "type": "response.function_call_arguments.done",
                    "call_id": "q_call_1",
                    "name": "search_docs",
                    "arguments": '{"q":"realtime"}',
                    "response_id": "q_resp_1",
                },
                {
                    "type": "response.audio.delta",
                    "response_id": "q_resp_2",
                    "item_id": "q_a1",
                    "delta": base64.b64encode(b"\x10\x20").decode(),
                },
                {
                    "type": "response.audio_transcript.done",
                    "response_id": "q_resp_2",
                    "item_id": "q_a1",
                    "transcript": "Found the docs.",
                },
            ]
        )
        transport = FakeTransportFactory(ws)
        client = QwenOmniRealtimeClient(
            model="qwen3-omni-flash-realtime",
            api_key="test-dashscope-token",
            base_url="wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime",
            transport=transport,
        )

        # Conservative defaults do NOT claim unverified historical item create or truncate support.
        assert client.capabilities.preferred_history_injection == "instructions_context"
        assert client.capabilities.supports_conversation_item_create is False
        assert client.capabilities.supports_item_truncate is False
        assert client.capabilities.supports_image_input is True
        assert client.capabilities.supports_function_call_output_item_create is True

        history = [
            {"role": "user", "content": "Hello Qwen"},
            {"role": "assistant", "content": "Hi!"},
        ]
        seed = build_realtime_history_seed(history, summary="Earlier context")
        cfg = RealtimeSessionConfig(
            instructions="Speak naturally.",
            voice="Cherry",
            output_modalities=("text", "audio"),
            input_audio_format=AudioFormat("pcm16", 16000, 1),
            output_audio_format=AudioFormat("pcm24", 24000, 1),
            turn_detection=TurnDetectionConfig(mode="semantic_vad", threshold=0.5, silence_duration_ms=800),
            tools=(RealtimeToolDefinition(name="search_docs", description="Search"),),
        )

        session = await client.connect(cfg, history_seed=seed)

        url, headers, _ = transport.connect_calls[0]
        assert url == "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen3-omni-flash-realtime"
        assert headers["Authorization"] == "Bearer test-dashscope-token"

        # History was flattened into session.update.instructions — NO unverified history conversation.item.create sent!
        assert len(ws.sent_json) == 1
        assert ws.sent_json[0]["type"] == "session.update"
        instr = ws.sent_json[0]["session"]["instructions"]
        assert "Speak naturally." in instr
        assert "Earlier context" in instr
        assert "USER: Hello Qwen" in instr
        assert ws.sent_json[0]["session"]["turn_detection"]["type"] == "semantic_vad"

        report = session.initial_history_report
        assert report is not None
        assert report.mode == "instructions_context"
        assert report.degraded_item_count == 2
        assert report.lossless is False
        assert any(w.code == "flattened_to_instructions" for w in report.warnings)

        # Unsupported operations fail honestly by default.
        with pytest.raises(RealtimeUnsupportedOperationError):
            await session.truncate_assistant_audio("q_a1", 500)
        with pytest.raises(RealtimeUnsupportedOperationError):
            await session.send(HistoryItemInject(item=RealtimeHistoryMessage(role="assistant", text="x")))

        # Qwen image frame uses input_image_buffer.append; live tool output uses function_call_output.
        await session.append_image(b"\xff\xd8\xff")
        await session.submit_tool_result("q_call_1", {"hits": 3}, trigger_response=True)

        assert ws.sent_json[1]["type"] == "input_image_buffer.append"
        assert ws.sent_json[1]["image"] == base64.b64encode(b"\xff\xd8\xff").decode()
        assert ws.sent_json[2]["type"] == "conversation.item.create"
        assert ws.sent_json[2]["item"]["type"] == "function_call_output"
        assert ws.sent_json[3]["type"] == "response.create"

        events = [ev async for ev in session.events()]
        reqs = [e for e in events if isinstance(e, RealtimeToolCallRequested)]
        assert len(reqs) == 1 and reqs[0].call_id == "q_call_1"
        assert any(isinstance(e, AssistantAudioDelta) and e.audio == b"\x10\x20" for e in events)
        assert any(isinstance(e, AssistantTranscriptDone) and e.transcript == "Found the docs." for e in events)

    asyncio.run(_run())


def test_qwen_omni_nested_schema_and_explicit_opt_in_capabilities() -> None:
    async def _run() -> None:
        ws = FakeWebSocket([])
        transport = FakeTransportFactory(ws)
        client = QwenOmniRealtimeClient(
            model="qwen3.8-omni-flash-realtime",
            session_schema="nested",
            enable_conversation_item_history=True,
            enable_item_truncate=True,
            transport=transport,
        )
        cfg = RealtimeSessionConfig(
            voice="Tina",
            input_audio_format=AudioFormat("pcm16", 16000, 1),
            output_audio_format=AudioFormat("pcm16", 24000, 1),
        )
        session = await client.connect(cfg)
        sess_obj = ws.sent_json[0]["session"]
        assert sess_obj["audio"]["input"]["format"]["sample_rate"] == 16000
        assert sess_obj["audio"]["output"]["voice"] == "Tina"

        # Opted-in truncate now emits conversation.item.truncate
        await session.truncate_assistant_audio("q_item_1", 1234)
        assert ws.sent_json[1]["type"] == "conversation.item.truncate"
        assert ws.sent_json[1]["audio_end_ms"] == 1234
        await session.close()

    asyncio.run(_run())
