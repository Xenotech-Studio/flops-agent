"""Offline end-to-end tests for ``RealtimeSessionBridge`` covering:
- Out-of-order async user ASR transcription & deduplication (anchor + replace)
- Assistant playback interruption & heard_audio_end_ms fidelity tracking
- Parallel tool-call batching, ToolExecutor integration & strict pairing invariants
- Aborted tool-call cleanup on call end so normal text conversation resumes cleanly
- Multi-call continuity: existing text Session -> Call 1 -> normal text -> Compaction -> Call 2

TEST CLASSIFICATION: MOCKED / OFFLINE PROTOCOL & BRIDGE TESTS ONLY.
No network connections are opened and no real API credentials are read or used.
"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, Deque, Dict, List, Optional

import pytest

from flops_agent import (
    InMemoryDatabase,
    InterruptionPolicy,
    OpenAIRealtimeClient,
    QwenOmniRealtimeClient,
    RealtimeSessionBridge,
    RealtimeSessionConfig,
    Session,
    ToolContext,
    ToolRegistry,
)
from flops_agent.realtime import (
    DuplicateToolResultError,
    HistorySeedApplied,
    RealtimeOutputEvent,
    RealtimeToolCallRequested,
    ResponseInterrupted,
    SessionWriteBackEvent,
    UnknownToolCallError,
)
from flops_agent.seams.compaction_store import CompactionRecord
from flops_agent.seams.executor import DefaultToolExecutor


class _ScriptedWS:
    def __init__(self, frames: Sequence[Dict[str, Any]]) -> None:
        self._frames: Deque[Dict[str, Any]] = deque(frames)
        self.sent: List[Dict[str, Any]] = []
        self._close_code: Optional[int] = 1000
        self._close_reason: str = ""

    def push(self, frame: Dict[str, Any]) -> None:
        self._frames.append(frame)

    async def send_text(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def recv_text(self) -> Optional[str]:
        if not self._frames:
            return None
        return json.dumps(self._frames.popleft())

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self._close_code = code
        self._close_reason = reason

    @property
    def close_code(self) -> Optional[int]:
        return self._close_code

    @property
    def close_reason(self) -> str:
        return self._close_reason


class _ScriptedTransport:
    def __init__(self, ws: _ScriptedWS) -> None:
        self.ws = ws

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        subprotocols: Sequence[str] = (),
        timeout: float = 30.0,
    ) -> _ScriptedWS:
        return self.ws


def _apply_write_back(db: InMemoryDatabase, session: Session, wb: SessionWriteBackEvent) -> None:
    """Simulated product-layer write-back consumer using Database.append_messages / replace_message."""
    if wb.operation == "append":
        msgs = [dict(m) for m in wb.messages]
        db.append_messages(session.session_id, msgs, owner_id=session.owner_id)
        for m in msgs:
            session.append(m)
        return
    assert wb.operation == "replace" and wb.replaces_external_id
    idx = session.index_of(wb.replaces_external_id)
    replacement = dict(wb.messages[0])
    db.replace_message(session.session_id, idx, replacement, owner_id=session.owner_id)
    session.messages[idx] = replacement


def test_out_of_order_async_asr_anchor_replace_and_deduplication() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "session.created", "session": {"id": "s1"}},
                # 1. User finishes speaking and audio buffer is committed -> causal slot 0
                {"type": "input_audio_buffer.committed", "item_id": "item_u1", "previous_item_id": None},
                # 2. Assistant replies BEFORE Whisper ASR finishes! -> causal slot 1
                {"type": "response.created", "response": {"id": "resp_1"}},
                {"type": "response.output_audio_transcript.delta", "response_id": "resp_1", "item_id": "item_a1", "delta": "Sure, "},
                {"type": "response.output_audio_transcript.done", "response_id": "resp_1", "item_id": "item_a1", "transcript": "Sure, checking now."},
                {"type": "response.done", "response": {"id": "resp_1", "status": "completed"}},
                # 3. Async user ASR arrives LATE!
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "item_u1", "transcript": "Please check my calendar."},
                # 4. Duplicate ASR completed frame for same item_id -> MUST be deduplicated!
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "item_u1", "transcript": "Please check my calendar."},
                # 5. Second user turn whose ASR fails
                {"type": "input_audio_buffer.committed", "item_id": "item_u2", "previous_item_id": "item_a1"},
                {"type": "conversation.item.input_audio_transcription.failed", "item_id": "item_u2", "error": {"code": "asr_err", "message": "noise"}},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_1")
        session = Session("conv_1")

        bridge = RealtimeSessionBridge(client=client, session_id="conv_1", call_id="call_asr")
        await bridge.start(history_messages=session.messages)

        write_backs: List[SessionWriteBackEvent] = []
        async for ev in bridge.events():
            if isinstance(ev, SessionWriteBackEvent):
                write_backs.append(ev)
                _apply_write_back(db, session, ev)

        # Placeholder append -> assistant append -> user replace -> u2 placeholder -> u2 failed replace
        assert [(w.record_kind, w.operation) for w in write_backs] == [
            ("user_audio_placeholder", "append"),
            ("assistant_transcript", "append"),
            ("user_transcript", "replace"),
            ("user_audio_placeholder", "append"),
            ("user_transcript_failed", "replace"),
        ]
        # Persisted Session maintains EXACT causal order despite late ASR!
        stored = db.load_messages("conv_1")
        assert [m["role"] for m in stored] == ["user", "assistant", "user"]
        assert stored[0]["content"] == "Please check my calendar."
        assert stored[0]["realtime"]["fidelity"] == "asr_transcript_only"
        assert stored[1]["content"] == "Sure, checking now."
        assert stored[2]["realtime"]["fidelity"] == "asr_failed"

    asyncio.run(_run())


def test_assistant_interruption_heard_range_and_qwen_unsupported_truncate() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "resp_talk"}},
                {"type": "response.output_audio_transcript.delta", "response_id": "resp_talk", "item_id": "item_a1", "delta": "Here is a very long answer that keeps going"},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_int", call_id="call_int")
        await bridge.start()

        # Consume delta while response is in-flight, then interrupt with heard audio_end_ms=1450.
        assert bridge.session is not None
        gen = bridge.events()
        seen: List[RealtimeOutputEvent] = []
        for _ in range(3):  # HistorySeedApplied, ResponseStarted, AssistantTranscriptDelta
            seen.append(await anext(gen))

        interrupted_ev, wb = await bridge.interrupt(audio_end_ms=1450, reason="user_barge_in")
        assert interrupted_ev.truncated_at_ms == 1450
        assert interrupted_ev.truncation_supported is True
        assert wb is not None
        assert wb.operation == "append"
        assert wb.interrupted is True
        assert wb.heard_audio_end_ms == 1450
        assert wb.transcript_may_exceed_heard_audio is True
        assert wb.fidelity == "truncated_on_interrupt"
        assert wb.messages[0]["realtime"]["transcript_may_exceed_heard_audio"] is True

        # Wire received both response.cancel and conversation.item.truncate(1450).
        sent_types = [f["type"] for f in ws.sent]
        assert "response.cancel" in sent_types
        trunc = next(f for f in ws.sent if f["type"] == "conversation.item.truncate")
        assert trunc["item_id"] == "item_a1" and trunc["audio_end_ms"] == 1450

        # Late client-aligned interrupt replaces the already-emitted assistant message in place!
        _, wb_aligned = await bridge.interrupt(
            audio_end_ms=1450,
            heard_transcript="Here is a very",
            item_id="item_a1",
        )
        assert wb_aligned is not None
        assert wb_aligned.operation == "replace"
        assert wb_aligned.replaces_external_id == "rt:call_int:item_a1"
        assert wb_aligned.fidelity == "client_aligned_interrupt"
        assert wb_aligned.transcript_may_exceed_heard_audio is False
        assert wb_aligned.messages[0]["content"] == "Here is a very"

        await bridge.end_call()

        # Now verify Qwen (supports_item_truncate=False) honestly reports truncation_supported=False!
        q_ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "qr1"}},
                {"type": "response.audio_transcript.delta", "response_id": "qr1", "item_id": "qa1", "delta": "Talking"},
            ]
        )
        q_client = QwenOmniRealtimeClient(transport=_ScriptedTransport(q_ws))
        q_bridge = RealtimeSessionBridge(client=q_client, session_id="conv_q", call_id="call_q")
        await q_bridge.start()
        q_gen = q_bridge.events()
        for _ in range(3):
            await anext(q_gen)
        q_int, _ = await q_bridge.interrupt(audio_end_ms=900)
        assert q_int.truncation_supported is False
        assert not any(f["type"] == "conversation.item.truncate" for f in q_ws.sent)
        assert any(f["type"] == "response.cancel" for f in q_ws.sent)
        await q_bridge.end_call()

    asyncio.run(_run())


def test_parallel_tool_calls_pairing_executor_and_duplicate_guards() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "resp_tools"}},
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp_tools",
                    "item_id": "fc_1",
                    "call_id": "call_1",
                    "name": "add",
                    "arguments": '{"a": 2, "b": 3}',
                },
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp_tools",
                    "item_id": "fc_2",
                    "call_id": "call_2",
                    "name": "add",
                    "arguments": '{"a": 10, "b": 5}',
                },
                {"type": "response.done", "response": {"id": "resp_tools", "status": "completed"}},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_tools", call_id="call_t")
        await bridge.start()

        reg = ToolRegistry()
        reg.register_package("/tools/math", name="math", description="Math tools")

        def add(a: int, b: int) -> Dict[str, int]:
            return {"sum": int(a) + int(b)}

        reg.register_tool(
            "/tools/math",
            "add",
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "Add two integers",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                        "required": ["a", "b"],
                    },
                },
            },
            handler=add,
        )
        executor = DefaultToolExecutor()

        db = InMemoryDatabase()
        db.create_session("conv_tools")
        session = Session("conv_tools")

        tool_events: List[RealtimeToolCallRequested] = []
        write_backs: List[SessionWriteBackEvent] = []

        async for ev in bridge.events():
            if isinstance(ev, RealtimeToolCallRequested):
                tool_events.append(ev)
                if ev.call_id == "call_1":
                    # Submit call_1 BEFORE response.done! Because parent response is still streaming
                    # and call_2 arrives next, bridge must NOT send response.create prematurely and
                    # must hold call_1's tool_result write-back until assistant(tool_calls=[call_1, call_2]) flushes.
                    ctx = ToolContext(
                        user_id="u1",
                        session_id="conv_tools",
                        function_name="add",
                        tool_domains=["/tools/math"],
                        session=session,
                        tool_call_id=ev.call_id,
                        registry=reg,
                    )
                    outcome = await bridge.dispatch_tool_call(ev, executor, ctx)
                    assert outcome.ok and outcome.value == {"sum": 5}
            elif isinstance(ev, SessionWriteBackEvent):
                write_backs.append(ev)
                _apply_write_back(db, session, ev)

        # Because call_2 remained pending at response.done, NO premature response.create was sent!
        assert [f["type"] for f in ws.sent].count("response.create") == 0

        # Verify duplicate & unknown call_id guards (before/after end_call).
        with pytest.raises(DuplicateToolResultError):
            await bridge.submit_tool_result("call_1", "again")
        with pytest.raises(UnknownToolCallError):
            await bridge.submit_tool_result("call_never_existed", "nope")

        # EOF of events() already flushed synthetic_abort for unanswered call_2;
        # end_call() reports accurate counts idempotently.
        summary = await bridge.end_call(reason="call_ended")
        assert summary.tool_calls_completed == 1
        assert summary.tool_calls_aborted == 1
        for wb in summary.final_write_backs:
            _apply_write_back(db, session, wb)

        stored = db.load_messages("conv_tools")
        # Strict OpenAI pairing order: assistant(tool_calls=[call_1, call_2]), tool(call_1), tool(call_2 aborted)
        assert stored[0]["role"] == "assistant"
        assert [tc["id"] for tc in stored[0]["tool_calls"]] == ["call_1", "call_2"]
        assert stored[1]["role"] == "tool" and stored[1]["tool_call_id"] == "call_1"
        assert stored[2]["role"] == "tool" and stored[2]["tool_call_id"] == "call_2"
        assert stored[2]["realtime"]["fidelity"] == "synthetic_abort"
        assert session.has_tool_result("call_1") and session.has_tool_result("call_2")

    asyncio.run(_run())


def test_parallel_tool_calls_waits_for_last_sibling_before_response_create() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r_par"}},
                {"type": "response.function_call_arguments.done", "response_id": "r_par", "call_id": "c1", "name": "f1", "arguments": "{}"},
                {"type": "response.function_call_arguments.done", "response_id": "r_par", "call_id": "c2", "name": "f2", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r_par", "status": "completed"}},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_par")
        await bridge.start()

        # Consume through response.done (both c1 and c2 are now pending simultaneously).
        gen = bridge.events()
        for _ in range(6):  # HistorySeedApplied, ResponseStarted, c1, c2, ResponseDone, assistant_tool_calls WB
            await anext(gen)

        assert set(bridge.pending_tool_calls) == {"c1", "c2"}
        await bridge.submit_tool_result("c1", {"r": 1})
        # c2 is still pending -> NO response.create yet!
        assert not any(f["type"] == "response.create" for f in ws.sent)

        await bridge.submit_tool_result("c2", {"r": 2})
        # Now all siblings finished -> EXACTLY ONE response.create sent!
        assert [f["type"] for f in ws.sent].count("response.create") == 1

        await bridge.end_call()

    asyncio.run(_run())


def test_full_continuity_text_call1_resume_text_compaction_call2() -> None:
    """End-to-end continuity test:
    Existing text session -> Realtime Call 1 (with transcript + tool) ->
    End Call 1 -> Normal text turn -> CompactionRecord -> Realtime Call 2 re-call.
    """
    async def _run() -> None:
        db = InMemoryDatabase()
        db.create_session("sess_e2e")
        initial_msgs = [
            {"role": "user", "content": "Hi, I need travel help."},
            {"role": "assistant", "content": "Happy to help with your trip!"},
        ]
        db.append_messages("sess_e2e", initial_msgs)
        session = Session("sess_e2e", messages=db.load_messages("sess_e2e"))

        # --- Call 1 ---
        ws1 = _ScriptedWS(
            [
                {"type": "session.created", "session": {"id": "oa_call_1"}},
                {"type": "input_audio_buffer.committed", "item_id": "u_c1"},
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "u_c1", "transcript": "Find flights to Kyoto"},
                {"type": "response.created", "response": {"id": "r_c1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r_c1", "call_id": "tc_c1", "name": "search_flights", "arguments": '{"to":"Kyoto"}'},
                {"type": "response.done", "response": {"id": "r_c1", "status": "completed"}},
            ]
        )
        client1 = OpenAIRealtimeClient(transport=_ScriptedTransport(ws1))
        bridge1 = RealtimeSessionBridge(
            client=client1,
            session_id="sess_e2e",
            config=RealtimeSessionConfig(instructions="Travel agent"),
            call_id="rt_call_1",
        )
        report1 = await bridge1.start(history_messages=session.messages)
        assert report1.injected_item_count == 2

        gen1 = bridge1.events()
        seen_seed1 = False
        while True:
            try:
                ev = await anext(gen1)
            except StopAsyncIteration:
                break
            if isinstance(ev, HistorySeedApplied):
                seen_seed1 = True
            elif isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)
            elif isinstance(ev, RealtimeToolCallRequested):
                # Wait until after response.done? Here submit after collecting or directly:
                _, wbs = await bridge1.submit_tool_result(ev.call_id, {"flights": ["JL101"]}, trigger_response=False)
                for wb in wbs:
                    _apply_write_back(db, session, wb)
        assert seen_seed1
        summary1 = await bridge1.end_call()
        for wb in summary1.final_write_backs:
            _apply_write_back(db, session, wb)

        # --- Resume normal text conversation on the same Session ---
        normal_turn = [
            {"role": "user", "content": "Book JL101 please."},
            {"role": "assistant", "content": "JL101 is reserved."},
        ]
        db.append_messages("sess_e2e", normal_turn)
        for m in normal_turn:
            session.append(m)
        assert session.has_tool_call("tc_c1") and session.has_tool_result("tc_c1")

        # --- Compaction summarizes turns [0:2), leaving Call 1 + normal turns in recent tail ---
        comp = CompactionRecord(
            id="cmp_after_c1",
            covers_exclusive_end=2,
            summary_text="User started a travel planning session.",
        )

        # --- Call 2 (re-call carrying summary + recent structured messages including Call 1 tool) ---
        ws2 = _ScriptedWS(
            [
                {"type": "session.created", "session": {"id": "oa_call_2"}},
                # Echo historical Call 1 tool -> must NEVER re-execute!
                {
                    "type": "conversation.item.created",
                    "item": {"type": "function_call", "call_id": "tc_c1", "name": "search_flights", "arguments": '{"to":"Kyoto"}'},
                },
                {"type": "response.created", "response": {"id": "r_c2"}},
                {"type": "response.output_audio_transcript.done", "response_id": "r_c2", "item_id": "a_c2", "transcript": "Welcome back! Your JL101 reservation is confirmed."},
                {"type": "response.done", "response": {"id": "r_c2", "status": "completed"}},
            ]
        )
        client2 = OpenAIRealtimeClient(transport=_ScriptedTransport(ws2))
        bridge2 = RealtimeSessionBridge(
            client=client2,
            session_id="sess_e2e",
            config=RealtimeSessionConfig(instructions="Travel agent"),
            call_id="rt_call_2",
        )
        report2 = await bridge2.start(history_messages=session.messages, compaction=comp)
        assert report2.summary_injected is True
        assert report2.mode == "conversation_items"
        assert report2.audio_lossless is False
        assert report2.lossless is False
        assert "tc_c1" in report2.seeded_call_ids
        assert any(w.code == "audio_not_recoverable" for w in report2.warnings)

        # Verify Call 2 never re-emits tc_c1 as a live tool call.
        call2_tool_reqs: List[RealtimeToolCallRequested] = []
        async for ev in bridge2.events():
            if isinstance(ev, RealtimeToolCallRequested):
                call2_tool_reqs.append(ev)
            elif isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)
        assert call2_tool_reqs == []
        await bridge2.end_call()

        final_msgs = db.load_messages("sess_e2e")
        assert final_msgs[-1]["role"] == "assistant"
        assert "JL101" in final_msgs[-1]["content"]

    asyncio.run(_run())


def test_barge_in_auto_cancel_on_user_speech_started() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "resp_active"}},
                {"type": "response.output_audio_transcript.delta", "response_id": "resp_active", "item_id": "a_active", "delta": "Starting to talk..."},
                {"type": "input_audio_buffer.speech_started", "item_id": "u_barge", "audio_start_ms": 400},
                {"type": "response.done", "response": {"id": "resp_active", "status": "cancelled"}},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(
            client=client,
            session_id="conv_barge",
            interruption_policy=InterruptionPolicy(cancel_active_response_on_user_speech=True),
        )
        await bridge.start()

        events = [ev async for ev in bridge.events()]
        assert any(isinstance(e, ResponseInterrupted) and e.reason == "user_speech_started" for e in events)
        assert any(f["type"] == "response.cancel" for f in ws.sent)
        # Cancelled response flushes partial buffered transcript with interrupted=True!
        wbs = [e for e in events if isinstance(e, SessionWriteBackEvent)]
        assert len(wbs) == 1
        assert wbs[0].record_kind == "interrupted_assistant_transcript"
        assert wbs[0].interrupted is True
        assert wbs[0].messages[0]["content"] == "Starting to talk..."

    asyncio.run(_run())


def test_arrival_order_mode_send_text_and_fast_single_tool_deferred_response_create() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "input_audio_buffer.committed", "item_id": "u_arr"},
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "u_arr", "transcript": "Run tool"},
                {"type": "response.created", "response": {"id": "r_fast"}},
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "r_fast",
                    "call_id": "c_fast",
                    "name": "ping",
                    "arguments": "{}",
                },
                {"type": "response.done", "response": {"id": "r_fast", "status": "completed"}},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(
            client=client,
            session_id="conv_arr",
            interruption_policy=InterruptionPolicy(write_back_mode="arrival_order"),
        )
        await bridge.start()

        # Live text input emits an exact_text user write-back immediately.
        txt_wb = await bridge.send_text("typed note", trigger_response=False)
        assert txt_wb is not None and txt_wb.fidelity == "exact_text"

        write_backs: List[SessionWriteBackEvent] = []
        async for ev in bridge.events():
            if isinstance(ev, RealtimeToolCallRequested):
                # Submit fast single tool BEFORE response.done arrives -> response.create
                # must defer until response.done so it doesn't collide with in-flight response.
                await bridge.submit_tool_result(ev.call_id, {"pong": True})
                assert not any(f["type"] == "response.create" for f in ws.sent)
            elif isinstance(ev, SessionWriteBackEvent):
                write_backs.append(ev)

        # After response.done, deferred response.create fired exactly once!
        assert [f["type"] for f in ws.sent].count("response.create") == 1
        # In arrival_order mode, NO user_audio_placeholder is emitted.
        assert all(w.record_kind != "user_audio_placeholder" for w in write_backs)
        assert [w.record_kind for w in write_backs] == [
            "user_transcript",  # from send_text
            "user_transcript",  # from u_arr ASR completed
            "assistant_tool_calls",
            "tool_result",
        ]
        await bridge.end_call()

    asyncio.run(_run())
