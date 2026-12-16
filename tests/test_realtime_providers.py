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
    RealtimeCapabilities,
    RealtimeSessionConfig,
    RealtimeToolDefinition,
    TranscriptionConfig,
    TurnDetectionConfig,
    build_realtime_history_seed,
)
from flops_agent.providers._realtime_wire import OpenAIDialectDecoder
from flops_agent.realtime import (
    AssistantAudioDelta,
    AssistantTextDone,
    AssistantTranscriptDelta,
    AssistantTranscriptDone,
    ConversationItemTruncated,
    HistoryItemInject,
    InputAudioCommitted,
    RealtimeError,
    RealtimeErrorEvent,
    RealtimeErrorPolicy,
    RealtimeHistoryMessage,
    RealtimeSessionEnded,
    RealtimeSessionStarted,
    RealtimeSessionStateError,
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

    def __init__(
        self,
        incoming_frames: Sequence[Dict[str, Any]],
        *,
        close_code: Optional[int] = 1000,
        fail_on_recv: Optional[BaseException] = None,
    ) -> None:
        self.sent_raw: List[str] = []
        self.sent_json: List[Dict[str, Any]] = []
        self._incoming: Deque[str] = deque(json.dumps(f) for f in incoming_frames)
        self._close_code: Optional[int] = close_code
        self._close_reason: str = ""
        self._fail_on_recv = fail_on_recv
        self.close_calls = 0

    async def send_text(self, data: str) -> None:
        self.sent_raw.append(data)
        self.sent_json.append(json.loads(data))

    async def recv_text(self) -> Optional[str]:
        if self._incoming:
            return self._incoming.popleft()
        if self._fail_on_recv is not None:
            exc = self._fail_on_recv
            self._fail_on_recv = None
            raise exc
        return None

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.close_calls += 1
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


def test_decoder_ignores_incomplete_function_call_preserves_empty_args_and_waits_for_name() -> None:
    """Regression tests for Bug #2a and Bug #9."""
    dec = OpenAIDialectDecoder(
        provider="openai",
        model="gpt-realtime",
        capabilities=RealtimeCapabilities(provider="openai", protocol_mode="openai_beta"),
        error_policy=RealtimeErrorPolicy(),
        output_audio_format=AudioFormat("pcm16", 24000, 1),
    )

    # Bug #2a: status="incomplete" function_call MUST NOT emit RealtimeToolCallRequested!
    evs_inc = dec.decode_object(
        {
            "type": "response.output_item.done",
            "response_id": "r_cancel",
            "item": {
                "id": "fc_inc",
                "type": "function_call",
                "status": "incomplete",
                "call_id": "call_interrupted",
                "name": "delete_records",
                "arguments": "",
            },
        },
        seeded_call_ids=set(),
    )
    assert not any(isinstance(e, RealtimeToolCallRequested) for e in evs_inc)

    # Bug #9: Beta response.function_call_arguments.done missing name must wait for output_item.done!
    evs_noname = dec.decode_object(
        {
            "type": "response.function_call_arguments.done",
            "response_id": "r_beta",
            "call_id": "c_noname",
            "arguments": '{"x": 1}',
        },
        seeded_call_ids=set(),
    )
    assert not any(isinstance(e, RealtimeToolCallRequested) for e in evs_noname)

    evs_done = dec.decode_object(
        {
            "type": "response.output_item.done",
            "response_id": "r_beta",
            "item": {
                "id": "item_c_noname",
                "type": "function_call",
                "status": "completed",
                "call_id": "c_noname",
                "name": "real_tool",
            },
        },
        seeded_call_ids=set(),
    )
    reqs = [e for e in evs_done if isinstance(e, RealtimeToolCallRequested)]
    assert len(reqs) == 1
    assert reqs[0].name == "real_tool"
    assert reqs[0].arguments == '{"x": 1}'

    # Bug #2a (empty arguments verbatim): empty "" arguments must NOT be fabricated into "{}".
    evs_empty = dec.decode_object(
        {
            "type": "response.function_call_arguments.done",
            "response_id": "r_e",
            "call_id": "c_empty",
            "name": "tool_e",
            "arguments": "",
        },
        seeded_call_ids=set(),
    )
    assert isinstance(evs_empty[0], RealtimeToolCallRequested)
    assert evs_empty[0].arguments == ""


def test_openai_ga_wire_encoding_history_seeding_clear_tools_and_historical_tool_isolation() -> None:
    async def _run() -> None:
        pcm_out = b"\x01\x02\x03\x04"
        ws = FakeWebSocket(
            [
                {"type": "session.created", "session": {"id": "sess_oa_1", "model": "gpt-realtime"}},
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
                {
                    "type": "response.function_call_arguments.done",
                    "call_id": "hist_call_99",
                    "name": "delete_db",
                    "arguments": "{}",
                    "response_id": "resp_bad",
                },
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
                {
                    "type": "response.output_item.done",
                    "response_id": "resp_1",
                    "item": {
                        "id": "item_fc_live",
                        "type": "function_call",
                        "status": "completed",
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
            output_modalities=("text", "audio"),
            input_audio_format=AudioFormat("pcm16", 24000, 1),
            output_audio_format=AudioFormat("pcm16", 24000, 1),
            transcription=TranscriptionConfig(enabled=True, model="gpt-4o-mini-transcribe"),
            turn_detection=TurnDetectionConfig(mode="server_vad", silence_duration_ms=500),
            tools=(RealtimeToolDefinition(name="get_weather", description="Weather"),),
        )

        session = await client.connect(cfg, history_seed=seed)

        # P2 #2: Updating session with tools=() explicitly clears tools with "tools": []!
        await session.update_session(RealtimeSessionConfig(tools=()))
        clear_frame = ws.sent_json[-1]
        assert clear_frame["type"] == "session.update"
        assert clear_frame["session"]["tools"] == []

        assert len(transport.connect_calls) == 1
        url, headers, _ = transport.connect_calls[0]
        assert url == "wss://api.openai.com/v1/realtime?model=gpt-realtime"
        assert headers["Authorization"] == "Bearer test-token-not-real"
        assert "OpenAI-Beta" not in headers

        first_frame = ws.sent_json[0]
        assert first_frame["type"] == "session.update"
        assert first_frame["session"]["type"] == "realtime"
        assert first_frame["session"]["output_modalities"] == ["audio"]
        assert first_frame["session"]["tools"][0]["name"] == "get_weather"

        item_creates = [f for f in ws.sent_json if f["type"] == "conversation.item.create"]
        assert [f["item"]["type"] for f in item_creates] == [
            "message",
            "function_call",
            "function_call_output",
            "message",
        ]
        assert item_creates[-1]["item"]["content"][0]["type"] == "output_text"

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

        tool_reqs = [e for e in events if isinstance(e, RealtimeToolCallRequested)]
        assert len(tool_reqs) == 1 and tool_reqs[0].call_id == "live_call_1"
        assert any(isinstance(e, RealtimeToolCallDelta) and e.name == "get_weather" for e in events)

        err_evs = [e for e in events if isinstance(e, RealtimeErrorEvent)]
        assert len(err_evs) == 1 and err_evs[0].action == "ignore"

        done_evs = [e for e in events if isinstance(e, ResponseDone)]
        assert len(done_evs) == 1 and done_evs[0].usage == {"total_tokens": 42}
        assert isinstance(events[-1], RealtimeSessionEnded)

    asyncio.run(_run())


def test_openai_beta_inline_image_degrades_honestly_and_mixed_mode_avoids_orphan_output() -> None:
    """Regression tests for Bug #8b and Bug #8d."""

    async def _run() -> None:
        # 8d: Beta + include_inline_images=True MUST NOT silently drop images with lossless=True!
        ws_beta = FakeWebSocket([])
        client_beta = OpenAIRealtimeClient(
            model="gpt-4o-realtime-preview",
            api_mode="beta",
            transport=FakeTransportFactory(ws_beta),
        )
        img_seed = build_realtime_history_seed(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                }
            ],
            include_inline_images=True,
        )
        sess_beta = await client_beta.connect(RealtimeSessionConfig(), history_seed=img_seed)
        rep = sess_beta.initial_history_report
        assert rep is not None
        assert rep.lossless is False
        assert any(w.code == "media_degraded" for w in rep.warnings)
        # Beta wire item has visible placeholder instead of empty ""
        assert "omitted" in ws_beta.sent_json[1]["item"]["content"][0]["text"]
        await sess_beta.close()

        # 8b: Mixed capability (supports_function_call_item_create=False, output=True)
        # MUST NOT emit an orphaned function_call_output and MUST keep chronological order!
        ws_mix = FakeWebSocket([])
        mix_caps = RealtimeCapabilities(
            provider="openai",
            protocol_mode="openai_ga",
            supports_conversation_item_create=True,
            supports_assistant_text_item_create=True,
            supports_function_call_item_create=False,
            supports_function_call_output_item_create=True,
        )
        client_mix = OpenAIRealtimeClient(
            transport=FakeTransportFactory(ws_mix),
            capabilities_override=mix_caps,
        )
        mix_seed = build_realtime_history_seed(
            [
                {"role": "user", "content": "Early msg"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c_mix", "type": "function", "function": {"name": "calc", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c_mix", "content": "42"},
                {"role": "user", "content": "Follow up after tool"},
            ]
        )
        sess_mix = await client_mix.connect(RealtimeSessionConfig(instructions="Base"), history_seed=mix_seed)
        creates = [f["item"] for f in ws_mix.sent_json if f["type"] == "conversation.item.create"]
        # Prefix [Early msg, calc, 42] degraded into instructions in order; ONLY trailing user item injected!
        assert len(creates) == 1
        assert creates[0]["type"] == "message" and creates[0]["content"][0]["text"] == "Follow up after tool"
        assert not any(c["type"] == "function_call_output" for c in creates)
        assert "ASSISTANT_TOOL_CALL [id=c_mix, name=calc]" in ws_mix.sent_json[0]["session"]["instructions"]
        assert sess_mix.initial_history_report is not None
        assert sess_mix.initial_history_report.mode == "mixed"
        await sess_mix.close()

    asyncio.run(_run())


def test_qwen_omni_default_config_wire_conformance_and_image_constraints() -> None:
    """Regression test for Bug #6 & P2 #2/#3: Qwen with DEFAULT RealtimeSessionConfig() must
    emit DashScope-valid modalities=['text','audio'], output_audio_format='pcm24', nested tools
    schema (with flat opt-in), transcription config, tools=[] clear, and JPEG + audio-first guards."""

    async def _run() -> None:
        ws = FakeWebSocket(
            [
                {"type": "session.created", "session": {"id": "qwen_s1", "model": "qwen3-omni-flash-realtime"}},
                {"type": "response.audio.delta", "response_id": "qr1", "item_id": "qa1", "delta": base64.b64encode(b"\x10\x20").decode()},
                {"type": "response.text.done", "response_id": "qr1", "item_id": "qa1", "text": "OK"},
            ]
        )
        transport = FakeTransportFactory(ws)
        client = QwenOmniRealtimeClient(
            model="qwen3-omni-flash-realtime",
            api_key="test-dashscope-token",
            transport=transport,
        )

        # Connect using DEFAULT RealtimeSessionConfig (only adding a tool) — no manual overrides!
        default_cfg = RealtimeSessionConfig(
            tools=(RealtimeToolDefinition(name="get_weather", description="Weather"),),
        )
        session = await client.connect(default_cfg)

        first = ws.sent_json[0]["session"]
        assert first["modalities"] == ["text", "audio"]
        assert first["output_audio_format"] == "pcm24"
        assert first["input_audio_transcription"] == {"model": "gummy-realtime-v1"}
        assert first["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            }
        ]

        # Disabling transcription sends explicit None; clearing tools sends explicit []!
        await session.update_session(
            RealtimeSessionConfig(
                output_modalities=("text",),
                transcription=TranscriptionConfig(enabled=False),
                tools=(),
            )
        )
        second = ws.sent_json[1]["session"]
        assert second["modalities"] == ["text"]
        assert second["input_audio_transcription"] is None
        assert second["tools"] == []

        # ResponseCreateInput with ("audio",) also normalizes to ["text", "audio"]!
        await session.request_response(modalities=("audio",))
        assert ws.sent_json[2]["response"]["modalities"] == ["text", "audio"]

        # P2 #3: Qwen image constraints (non-JPEG rejected, image-before-audio rejected, >256KB rejected).
        with pytest.raises(RealtimeUnsupportedOperationError):
            await session.append_image(b"\x89PNG", mime_type="image/png")
        with pytest.raises(RealtimeSessionStateError):
            await session.append_image(b"\xff\xd8\xff", mime_type="image/jpeg")

        # After sending audio, valid JPEG succeeds while oversized JPEG fails.
        await session.append_audio(b"\x00\x01")
        with pytest.raises(RealtimeError):
            await session.append_image(b"\xff" * (250 * 1024), mime_type="image/jpeg")
        await session.append_image(b"\xff\xd8\xff", mime_type="image/jpeg")
        assert ws.sent_json[-1]["type"] == "input_image_buffer.append"

        # Conservative defaults still refuse unverified truncate & history item create.
        with pytest.raises(RealtimeUnsupportedOperationError):
            await session.truncate_assistant_audio("qa1", 500)
        with pytest.raises(RealtimeUnsupportedOperationError):
            await session.send(HistoryItemInject(item=RealtimeHistoryMessage(role="assistant", text="x")))

        events = [ev async for ev in session.events()]
        audio_ev = next(e for e in events if isinstance(e, AssistantAudioDelta))
        assert audio_ev.format is not None and audio_ev.format.encoding == "pcm24"
        assert any(isinstance(e, AssistantTextDone) and e.text == "OK" for e in events)

    asyncio.run(_run())


def test_qwen_flat_tool_schema_and_auth_close_code_1008_cleanup() -> None:
    """Verify Qwen flat tool_schema opt-in AND Bug #7 close_code=1008 on provider adapter."""

    class _Closed1008(RuntimeError):
        code = 1008
        reason = "invalid api key"

    async def _run() -> None:
        ws = FakeWebSocket([], close_code=1008, fail_on_recv=_Closed1008("closed"))
        client = QwenOmniRealtimeClient(
            tool_schema="flat",
            session_schema="nested",
            enable_conversation_item_history=True,
            enable_item_truncate=True,
            transport=FakeTransportFactory(ws),
        )
        sess = await client.connect(
            RealtimeSessionConfig(
                voice="Tina",
                tools=(RealtimeToolDefinition(name="ping"),),
            )
        )
        assert ws.sent_json[0]["session"]["tools"][0]["name"] == "ping"
        assert "function" not in ws.sent_json[0]["session"]["tools"][0]

        events = [ev async for ev in sess.events()]
        assert isinstance(events[0], RealtimeErrorEvent)
        assert events[0].category == "auth"
        assert events[0].action == "terminate_call"
        assert isinstance(events[1], RealtimeSessionEnded)
        assert events[1].code == 1008
        # Socket was closed immediately on failure (zero leak!)
        assert ws.close_calls == 1

    asyncio.run(_run())


def test_round3_defect5_mixed_history_fixed_point_closure_over_non_adjacent_tool_results() -> None:
    """Regression test for Round-3 Defect #5: mixed history injection MUST compute fixed-point
    closure over non-adjacent tool results (including chained calls) so ZERO orphaned
    function_call_output items are ever sent via conversation.item.create while preserving
    chronological order."""

    async def _run() -> None:
        caps = RealtimeCapabilities(
            provider="openai",
            protocol_mode="openai_ga",
            supports_conversation_item_create=True,
            supports_assistant_text_item_create=False,
            supports_function_call_item_create=True,
            supports_function_call_output_item_create=True,
        )

        # Case A: [ToolCall(c1), Assistant(non-injectable), User("mid"), ToolResult(c1),
        #          ToolCall(c2), User("mid2"), ToolResult(c2), User("final")]
        # Closure must degrade [0..3] (through ToolResult(c1)) into instructions and keep
        # [4..7] (complete c2 pair + final user) in conversation.item.create!
        ws_a = FakeWebSocket([])
        client_a = OpenAIRealtimeClient(transport=FakeTransportFactory(ws_a), capabilities_override=caps)
        seed_a = build_realtime_history_seed([
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f1", "arguments": "{}"}}]},
            {"role": "assistant", "content": "Non-injectable assistant note"},
            {"role": "user", "content": "Interleaved user message"},
            {"role": "tool", "tool_call_id": "c1", "content": "out1"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "f2", "arguments": "{}"}}]},
            {"role": "user", "content": "Mid2"},
            {"role": "tool", "tool_call_id": "c2", "content": "out2"},
            {"role": "user", "content": "Final question"},
        ])
        sess_a = await client_a.connect(RealtimeSessionConfig(instructions="Base"), history_seed=seed_a)
        creates_a = [f["item"] for f in ws_a.sent_json if f["type"] == "conversation.item.create"]
        # Zero orphaned function_call_output: c1 is in instructions, ONLY c2 + final are in item.create!
        injected_fc_ids = {it["call_id"] for it in creates_a if it["type"] == "function_call"}
        injected_fco_ids = {it["call_id"] for it in creates_a if it["type"] == "function_call_output"}
        assert injected_fco_ids <= injected_fc_ids
        assert injected_fc_ids == {"c2"}
        assert injected_fco_ids == {"c2"}
        assert creates_a[-1]["content"][0]["text"] == "Final question"
        assert "TOOL_RESULT [id=c1, name=f1]: out1" in ws_a.sent_json[0]["session"]["instructions"]
        assert sess_a.initial_history_report is not None
        assert sess_a.initial_history_report.mode == "mixed"
        assert sess_a.initial_history_report.lossless is False
        assert any(w.code == "degraded_to_instructions" for w in sess_a.initial_history_report.warnings)
        await sess_a.close()

        # Case B (chained closure): [ToolCall(c1), Assistant(x), ToolCall(c2), ToolResult(c1),
        #                            User("between"), ToolResult(c2), User("tail")]
        # Sweeping past ToolResult(c1) pulls ToolCall(c2) into degraded, which MUST trigger
        # a second closure pass pulling ToolResult(c2) into degraded too, leaving ONLY User("tail")!
        ws_b = FakeWebSocket([])
        client_b = OpenAIRealtimeClient(transport=FakeTransportFactory(ws_b), capabilities_override=caps)
        seed_b = build_realtime_history_seed([
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f1", "arguments": "{}"}}]},
            {"role": "assistant", "content": "Non-injectable"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "f2", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out1"},
            {"role": "user", "content": "Between"},
            {"role": "tool", "tool_call_id": "c2", "content": "out2"},
            {"role": "user", "content": "Tail only"},
        ])
        sess_b = await client_b.connect(RealtimeSessionConfig(instructions="Base"), history_seed=seed_b)
        creates_b = [f["item"] for f in ws_b.sent_json if f["type"] == "conversation.item.create"]
        assert len(creates_b) == 1
        assert creates_b[0]["type"] == "message" and creates_b[0]["content"][0]["text"] == "Tail only"
        assert "TOOL_RESULT [id=c2, name=f2]: out2" in ws_b.sent_json[0]["session"]["instructions"]
        await sess_b.close()

    asyncio.run(_run())
