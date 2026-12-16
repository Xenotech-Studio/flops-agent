"""Offline end-to-end & regression tests for ``RealtimeSessionBridge`` covering:
- Bug #1: submit_tool_result wire-send failure, uncertain delivery guard, Step A/B split, concurrent guard
- Bug #2: cancelled/failed ResponseDone never firing conflicting response.create
- Bug #3: single wakeable write-back channel (zero duplicates, immediate wakeup while idle, zero drops on close)
- Bug #4: multi-turn audio-only interrupt (never truncates Turn 1), client_aligned lock vs late/empty done, text-only no-truncate
- Bug #5: concurrent user barge-in during async tools (atomic tool_exchange preserves strict adjacency), late sibling batch isolation
- Bug #10 & P2 #1/#6: anonymous delta accumulation, send_text item_id passthrough, duplicate speech_started dedup, hangup ASR placeholder finalization, dual-modality text+audio dedup, optional image write-back
- Full continuity: text Session -> Call 1 -> normal text -> Compaction -> Call 2

TEST CLASSIFICATION: MOCKED / OFFLINE PROTOCOL & BRIDGE TESTS ONLY (NO network, NO live API).
"""
from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Deque, Dict, List, Optional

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
    ToolResultDeliveryAmbiguousError,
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
    def __init__(
        self,
        frames: Sequence[Dict[str, Any]],
        *,
        on_send: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._frames: Deque[Optional[Dict[str, Any]]] = deque(frames)
        self._queue_mode = False
        self._q: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        self.sent: List[Dict[str, Any]] = []
        self._on_send = on_send
        self._close_code: Optional[int] = 1000
        self._close_reason: str = ""
        self.close_calls = 0

    def enable_live_queue(self) -> None:
        self._queue_mode = True
        while self._frames:
            self._q.put_nowait(self._frames.popleft())

    def push_live(self, frame: Optional[Dict[str, Any]]) -> None:
        self._q.put_nowait(frame)

    async def send_text(self, data: str) -> None:
        obj: Dict[str, Any] = json.loads(data)
        if self._on_send is not None:
            self._on_send(obj)
        self.sent.append(obj)

    async def recv_text(self) -> Optional[str]:
        if self._queue_mode:
            nxt = await self._q.get()
            return None if nxt is None else json.dumps(nxt)
        if not self._frames:
            return None
        nxt = self._frames.popleft()
        return None if nxt is None else json.dumps(nxt)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.close_calls += 1
        self._close_code = code
        self._close_reason = reason
        if self._queue_mode:
            self._q.put_nowait(None)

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


def test_bug1_submit_tool_result_failure_preserves_pending_blocks_blind_retry_and_aborts_cleanly() -> None:
    """Regression test for Bug #1: wire failure on function_call_output must NOT pop pending,
    must NOT trigger bogus response.create on ResponseDone, must block blind retry with
    ToolResultDeliveryAmbiguousError, and end_call() must emit paired synthetic_abort."""

    async def _run() -> None:
        fail_once = {"flag": True}

        def on_send(frame: Dict[str, Any]) -> None:
            if frame.get("type") == "conversation.item.create" and frame.get("item", {}).get("type") == "function_call_output":
                if fail_once["flag"]:
                    fail_once["flag"] = False
                    raise ConnectionResetError("socket broken during tool output send")

        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "pay", "arguments": '{"amt":10}'},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
            ],
            on_send=on_send,
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_b1")
        session = Session("conv_b1")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_b1", call_id="c_b1")
        await bridge.start()

        async for ev in bridge.events():
            if isinstance(ev, RealtimeToolCallRequested):
                with pytest.raises(ConnectionResetError):
                    await bridge.submit_tool_result("c1", {"paid": True})
                # Pending is STILL intact with delivery_uncertain=True!
                assert "c1" in bridge.pending_tool_calls
                assert bridge.pending_tool_calls["c1"].delivery_uncertain is True
                # Blind retry MUST fail with ToolResultDeliveryAmbiguousError (no duplicate submission!).
                with pytest.raises(ToolResultDeliveryAmbiguousError):
                    await bridge.submit_tool_result("c1", {"paid": True})
            elif isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)

        # ResponseDone MUST NOT have sent a bogus response.create!
        assert not any(f["type"] == "response.create" for f in ws.sent)

        # Session ends with strictly paired [assistant(tool_calls=[c1]), tool(c1 delivery_unknown)]!
        stored = db.load_messages("conv_b1")
        assert [m["role"] for m in stored] == ["assistant", "tool"]
        assert stored[0]["tool_calls"][0]["id"] == "c1"
        assert stored[1]["tool_call_id"] == "c1"
        assert stored[1]["realtime"]["fidelity"] == "delivery_unknown"
        assert stored[1]["realtime"]["ok"] is None
        assert stored[1]["realtime"]["execution_status"] == "unknown"
        assert stored[1]["realtime"]["delivery_status"] == "unknown"
        assert stored[1]["realtime"]["cancelled"] is False
        assert stored[1]["realtime"]["retry_safe"] is False
        body = json.loads(stored[1]["content"])
        assert body["status"] == "unknown" and body["cancelled"] is False and body["retry_safe"] is False and "aborted" not in body

    asyncio.run(_run())


def test_bug1_step_a_succeeds_step_b_response_create_fails_no_corruption() -> None:
    """If function_call_output succeeds on wire and response.create fails, tool result stays
    committed (never re-submitted or aborted as dangling)."""

    async def _run() -> None:
        def on_send(frame: Dict[str, Any]) -> None:
            if frame.get("type") == "response.create":
                raise ConnectionResetError("failed on response.create")

        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
            ],
            on_send=on_send,
        )
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_ab")
        session = Session("conv_ab")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_ab", call_id="c_ab")
        await bridge.start()

        wbs: List[SessionWriteBackEvent] = []

        async def _consume() -> None:
            async for ev in bridge.events():
                if isinstance(ev, SessionWriteBackEvent):
                    wbs.append(ev)
                    _apply_write_back(db, session, ev)

        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.05)  # r1 + c1 + response.done processed; c1 is pending

        with pytest.raises(ConnectionResetError):
            await bridge.submit_tool_result("c1", {"ok": 1})

        # Tool result WAS delivered and committed: not pending, cannot duplicate!
        assert "c1" not in bridge.pending_tool_calls
        with pytest.raises(DuplicateToolResultError):
            await bridge.submit_tool_result("c1", {"ok": 1})

        ws.push_live(None)
        await task
        stored = db.load_messages("conv_ab")
        assert [m["role"] for m in stored] == ["assistant", "tool"]
        assert stored[1]["realtime"]["fidelity"] == "exact_structured"

    asyncio.run(_run())


def test_bug2_cancelled_response_done_never_triggers_deferred_response_create() -> None:
    """Regression test for Bug #2b."""

    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r_cancel"}},
                {"type": "response.function_call_arguments.done", "response_id": "r_cancel", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r_cancel", "status": "cancelled"}},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_b2")
        await bridge.start()

        async for ev in bridge.events():
            if isinstance(ev, RealtimeToolCallRequested):
                await bridge.submit_tool_result("c1", {"v": 1})

        assert not any(f["type"] == "response.create" for f in ws.sent)

    asyncio.run(_run())


def test_bug3_single_wakeable_writeback_channel_no_duplicates_and_no_lost_events() -> None:
    """Regression test for Bug #3: concurrent send_text / submit_tool_result wake idle events()
    immediately, emit each SessionWriteBackEvent ONCE, and drain cleanly on close."""

    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
            ]
        )
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_b3")
        session = Session("conv_b3")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_b3", call_id="c_b3")
        await bridge.start()

        received_wbs: List[SessionWriteBackEvent] = []
        txt_received = asyncio.Event()
        tx_received = asyncio.Event()

        async def _consumer() -> None:
            async for ev in bridge.events():
                if isinstance(ev, SessionWriteBackEvent):
                    received_wbs.append(ev)
                    _apply_write_back(db, session, ev)
                    if ev.record_kind == "user_transcript":
                        txt_received.set()
                    if ev.record_kind == "tool_exchange":
                        tx_received.set()

        consumer = asyncio.create_task(_consumer())
        await asyncio.sleep(0.05)

        # While ws.recv_text() is completely idle/blocked, send_text MUST wake events() immediately!
        sent_id = await bridge.send_text("hello live", item_id="usr_live_1", trigger_response=False)
        assert sent_id == "usr_live_1"
        await asyncio.wait_for(txt_received.wait(), timeout=1.0)
        # Bug #10: item_id was passed through on the wire!
        txt_frame = next(f for f in ws.sent if f["type"] == "conversation.item.create" and f["item"]["type"] == "message")
        assert txt_frame["item"]["id"] == "usr_live_1"

        # Submit tool result AFTER ResponseDone -> wakes events() immediately and writes ONCE!
        await bridge.submit_tool_result("c1", {"v": 42}, trigger_response=False)
        await asyncio.wait_for(tx_received.wait(), timeout=1.0)

        # Send another side event immediately before closing -> MUST NOT be lost!
        # With emit_to_events=True, active consumer receives it cleanly before exiting.
        await bridge.send_text("goodbye", trigger_response=False)
        summary = await bridge.end_call(emit_to_events=True)
        await consumer

        # No duplicate role='tool' and no lost tail write-back!
        stored = db.load_messages("conv_b3")
        tool_msgs = [m for m in stored if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert [m["content"] for m in stored if m["role"] == "user"] == ["hello live", "goodbye"]
        # Since events() already delivered every write-back, summary.final_write_backs is empty!
        assert summary.final_write_backs == ()
        # Every write-back has a unique non-empty idempotency_key.
        keys = [w.idempotency_key for w in received_wbs]
        assert all(keys) and len(keys) == len(set(keys))

    asyncio.run(_run())


def test_bug4_multiturn_audio_interrupt_client_aligned_lock_and_text_only_no_truncate() -> None:
    """Regression test for Bug #4a, Bug #4b, and P2 #4."""

    async def _run() -> None:
        ws = _ScriptedWS(
            [
                # Turn 1 completes
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.output_audio_transcript.done", "response_id": "r1", "item_id": "item_turn1", "transcript": "Turn one complete."},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                # Turn 2 begins audio ONLY (no transcript delta yet!)
                {"type": "response.created", "response": {"id": "r2"}},
                {"type": "response.output_audio.delta", "response_id": "r2", "item_id": "item_turn2", "delta": base64.b64encode(b"\x01\x02").decode()},
            ]
        )
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_b4")
        session = Session("conv_b4")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_b4", call_id="c_b4")
        await bridge.start()

        turn2_audio = asyncio.Event()
        async def _consume() -> None:
            async for ev in bridge.events():
                if isinstance(ev, SessionWriteBackEvent):
                    _apply_write_back(db, session, ev)
                elif getattr(ev, "kind", "") == "assistant_audio.delta":
                    turn2_audio.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(turn2_audio.wait(), timeout=1.0)

        # Bug #4a: Interrupt Turn 2 -> MUST truncate item_turn2, NEVER item_turn1!
        int_ev = await bridge.interrupt(audio_end_ms=300, heard_transcript="Turn two partial")
        assert int_ev.item_id == "item_turn2"
        trunc = next(f for f in ws.sent if f["type"] == "conversation.item.truncate")
        assert trunc["item_id"] == "item_turn2" and trunc["audio_end_ms"] == 300

        # Bug #4b: In-flight server done (full unheard text) AND empty done MUST NOT overwrite client_aligned!
        ws.push_live({"type": "response.output_audio_transcript.done", "response_id": "r2", "item_id": "item_turn2", "transcript": "Turn two complete full text unheard"})
        ws.push_live({"type": "response.output_audio_transcript.done", "response_id": "r2", "item_id": "item_turn2", "transcript": ""})
        ws.push_live({"type": "response.done", "response": {"id": "r2", "status": "cancelled"}})

        # P2 #4: Turn 3 is text-only -> interrupt(audio_end_ms=500) must NOT send conversation.item.truncate!
        ws.push_live({"type": "response.created", "response": {"id": "r3"}})
        ws.push_live({"type": "response.output_text.delta", "response_id": "r3", "item_id": "item_text3", "delta": "Text only"})
        await asyncio.sleep(0.05)
        int_txt = await bridge.interrupt(audio_end_ms=500)
        assert int_txt.truncation_supported is False
        assert len([f for f in ws.sent if f["type"] == "conversation.item.truncate"]) == 1  # only item_turn2!

        # Bug #4a (extra): Turn 4 receives ONLY response.created (no item_id yet) ->
        # interrupt(audio_end_ms=200) must NOT fall back to previous completed turn!
        ws.push_live({"type": "response.created", "response": {"id": "r4"}})
        await asyncio.sleep(0.05)
        int_no_item = await bridge.interrupt(audio_end_ms=200)
        assert int_no_item.item_id is None
        assert len([f for f in ws.sent if f["type"] == "conversation.item.truncate"]) == 1

        ws.push_live(None)
        await consumer

        stored = db.load_messages("conv_b4")
        assert stored[0]["content"] == "Turn one complete."
        assert stored[0]["realtime"]["interrupted"] is False
        assert stored[1]["content"] == "Turn two partial"
        assert stored[1]["realtime"]["fidelity"] == "client_aligned_interrupt"
        assert stored[2]["content"] == "Text only"

    asyncio.run(_run())


def test_bug5_barge_in_during_async_tool_keeps_strict_adjacency_and_late_sibling_isolation() -> None:
    """Regression test for Bug #5a and Bug #5b."""

    async def _run() -> None:
        # 5a: User speaks "Never mind" while c1 is running -> Session MUST stay strictly adjacent!
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "slow_tool", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                {"type": "input_audio_buffer.committed", "item_id": "u_barge"},
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "u_barge", "transcript": "Never mind"},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_b5a")
        session = Session("conv_b5a")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_b5a", call_id="c_b5a")
        await bridge.start()

        async for ev in bridge.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)

        stored = db.load_messages("conv_b5a")
        # Strictly valid OpenAI order: user("Never mind"), then atomic [assistant(tool_calls=[c1]), tool(c1)]!
        assert [m["role"] for m in stored] == ["user", "assistant", "tool"]
        assert stored[0]["content"] == "Never mind"
        assert stored[1]["tool_calls"][0]["id"] == "c1"
        assert stored[2]["tool_call_id"] == "c1"

        # 5b: Without response.created, c1 arrives and finishes BEFORE c2 with same response_id ->
        # c2 gets its own isolated batch and is NEVER orphaned!
        ws_b = _ScriptedWS(
            [
                {"type": "response.function_call_arguments.done", "response_id": "r_no_created", "call_id": "c1", "name": "f1", "arguments": "{}"},
                {"type": "response.function_call_arguments.done", "response_id": "r_no_created", "call_id": "c2", "name": "f2", "arguments": "{}"},
            ]
        )
        client_b = OpenAIRealtimeClient(transport=_ScriptedTransport(ws_b))
        db_b = InMemoryDatabase()
        db_b.create_session("conv_b5b")
        sess_b = Session("conv_b5b")
        bridge_b = RealtimeSessionBridge(client=client_b, session_id="conv_b5b", call_id="c_b5b")
        await bridge_b.start()

        async for ev in bridge_b.events():
            if isinstance(ev, RealtimeToolCallRequested):
                await bridge_b.submit_tool_result(ev.call_id, {"ok": ev.call_id}, trigger_response=False)
            elif isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_b, sess_b, ev)

        assert sess_b.has_tool_call("c1") and sess_b.has_tool_result("c1")
        assert sess_b.has_tool_call("c2") and sess_b.has_tool_result("c2")

    asyncio.run(_run())


def test_bug10_and_p2_anon_deltas_dup_speech_started_hangup_asr_and_dual_modality() -> None:
    """Regression test for Bug #10, P2 #1 (dual-modality text+audio_transcript), and P2 #6 (image WB)."""

    async def _run() -> None:
        ws = _ScriptedWS(
            [
                # 1. Duplicate UserSpeechStarted during active response -> only ONE response.cancel!
                {"type": "response.created", "response": {"id": "r_dup"}},
                {"type": "input_audio_buffer.speech_started", "item_id": "u_s1", "audio_start_ms": 100},
                {"type": "input_audio_buffer.speech_started", "item_id": "u_s1", "audio_start_ms": 200},
                {"type": "response.done", "response": {"id": "r_dup", "status": "cancelled"}},
                # 2. Dual-modality (Qwen text + audio_transcript on same item_id) -> NO doubled text!
                {"type": "response.created", "response": {"id": "r_dual"}},
                {"type": "response.text.delta", "response_id": "r_dual", "item_id": "dual_1", "delta": "Hello Qwen"},
                {"type": "response.audio_transcript.delta", "response_id": "r_dual", "item_id": "dual_1", "delta": "Hello Qwen"},
                {"type": "response.text.done", "response_id": "r_dual", "item_id": "dual_1", "text": "Hello Qwen"},
                {"type": "response.audio_transcript.done", "response_id": "r_dual", "item_id": "dual_1", "transcript": "Hello Qwen"},
                {"type": "response.done", "response": {"id": "r_dual", "status": "completed"}},
                # 3. 3 anonymous deltas (no item_id, no response_id) -> ONE single assistant message!
                {"type": "response.output_text.delta", "delta": "Hel"},
                {"type": "response.output_text.delta", "delta": "lo "},
                {"type": "response.output_text.delta", "delta": "world"},
                # 4. Hangup while user audio placeholder has only partial UserTranscriptDelta!
                {"type": "input_audio_buffer.committed", "item_id": "u_hangup"},
                {"type": "conversation.item.input_audio_transcription.delta", "item_id": "u_hangup", "delta": "Wait a sec"},
            ]
        )
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_b10")
        session = Session("conv_b10")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_b10", call_id="c_b10")
        await bridge.start()

        # P2 #6: Optional snapshot image write-back seam
        img_id = await bridge.append_image(b"\x89PNG", mime_type="image/png", record_in_session=True)
        assert img_id is not None

        interrupted_events: List[ResponseInterrupted] = []
        async for ev in bridge.events():
            if isinstance(ev, ResponseInterrupted):
                interrupted_events.append(ev)
            elif isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)

        summary = await bridge.end_call()
        # Duplicate UserSpeechStarted caused ONLY 1 cancel & 1 interruption!
        assert [f["type"] for f in ws.sent].count("response.cancel") == 1
        assert len(interrupted_events) == 1
        assert summary.interruptions == 1

        stored = db.load_messages("conv_b10")
        # Check image placeholder
        assert stored[0]["realtime"]["modality"] == "image"
        # Check dual-modality emitted ONE "Hello Qwen" (not doubled!)
        dual_msgs = [m for m in stored if m["role"] == "assistant" and "Hello Qwen" in str(m["content"])]
        assert len(dual_msgs) == 1 and dual_msgs[0]["content"] == "Hello Qwen"
        # Check 3 anonymous deltas merged into ONE "Hello world"
        anon_msgs = [m for m in stored if m["role"] == "assistant" and m["content"] == "Hello world"]
        assert len(anon_msgs) == 1
        # Check hangup finalized pending ASR placeholder with partial transcript & asr_incomplete!
        hangup_u = session.get_message("rt:c_b10:u_hangup")
        assert hangup_u is not None
        assert hangup_u["content"] == "Wait a sec"
        assert hangup_u["realtime"]["fidelity"] == "asr_incomplete"

    asyncio.run(_run())


def test_out_of_order_async_asr_anchor_replace_and_deduplication() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "session.created", "session": {"id": "s1"}},
                {"type": "input_audio_buffer.committed", "item_id": "item_u1", "previous_item_id": None},
                {"type": "response.created", "response": {"id": "resp_1"}},
                {"type": "response.output_audio_transcript.delta", "response_id": "resp_1", "item_id": "item_a1", "delta": "Sure, "},
                {"type": "response.output_audio_transcript.done", "response_id": "resp_1", "item_id": "item_a1", "transcript": "Sure, checking now."},
                {"type": "response.done", "response": {"id": "resp_1", "status": "completed"}},
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "item_u1", "transcript": "Please check my calendar."},
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "item_u1", "transcript": "Please check my calendar."},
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

        assert [(w.record_kind, w.operation) for w in write_backs] == [
            ("user_audio_placeholder", "append"),
            ("assistant_transcript", "append"),
            ("user_transcript", "replace"),
            ("user_audio_placeholder", "append"),
            ("user_transcript_failed", "replace"),
        ]
        stored = db.load_messages("conv_1")
        assert [m["role"] for m in stored] == ["user", "assistant", "user"]
        assert stored[0]["content"] == "Please check my calendar."
        assert stored[1]["content"] == "Sure, checking now."
        assert stored[2]["realtime"]["fidelity"] == "asr_failed"

    asyncio.run(_run())


def test_parallel_tool_calls_executor_and_wait_for_last_sibling() -> None:
    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r_par"}},
                {"type": "response.function_call_arguments.done", "response_id": "r_par", "call_id": "c1", "name": "add", "arguments": '{"a":2,"b":3}'},
                {"type": "response.function_call_arguments.done", "response_id": "r_par", "call_id": "c2", "name": "add", "arguments": '{"a":10,"b":5}'},
                {"type": "response.done", "response": {"id": "r_par", "status": "completed"}},
            ]
        )
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_par")
        session = Session("conv_par")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_par", call_id="c_par")
        await bridge.start()

        reg = ToolRegistry()
        reg.register_package("/tools/math", name="math", description="Math tools")
        reg.register_tool(
            "/tools/math",
            "add",
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "Add",
                    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
                },
            },
            handler=lambda a, b: {"sum": int(a) + int(b)},
        )
        executor = DefaultToolExecutor()

        done_seen = asyncio.Event()
        reqs: Dict[str, RealtimeToolCallRequested] = {}

        async def _consume() -> None:
            async for ev in bridge.events():
                if isinstance(ev, RealtimeToolCallRequested):
                    reqs[ev.call_id] = ev
                elif isinstance(ev, SessionWriteBackEvent):
                    _apply_write_back(db, session, ev)
                elif getattr(ev, "kind", "") == "response.done":
                    done_seen.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(done_seen.wait(), timeout=1.0)

        assert set(bridge.pending_tool_calls) == {"c1", "c2"}
        ctx1 = ToolContext(user_id="u1", session_id="conv_par", function_name="add", tool_domains=["/tools/math"], session=session, tool_call_id="c1", registry=reg)
        out1 = await bridge.dispatch_tool_call(reqs["c1"], executor, ctx1)
        assert out1.ok and out1.value == {"sum": 5}
        assert not any(f["type"] == "response.create" for f in ws.sent)

        ctx2 = ToolContext(user_id="u1", session_id="conv_par", function_name="add", tool_domains=["/tools/math"], session=session, tool_call_id="c2", registry=reg)
        out2 = await bridge.dispatch_tool_call(reqs["c2"], executor, ctx2)
        assert out2.ok and out2.value == {"sum": 15}
        assert [f["type"] for f in ws.sent].count("response.create") == 1

        with pytest.raises(DuplicateToolResultError):
            await bridge.submit_tool_result("c1", "again")
        with pytest.raises(UnknownToolCallError):
            await bridge.submit_tool_result("c_missing", "nope")

        ws.push_live(None)
        await consumer
        stored = db.load_messages("conv_par")
        assert [m["role"] for m in stored] == ["assistant", "tool", "tool"]
        assert [tc["id"] for tc in stored[0]["tool_calls"]] == ["c1", "c2"]

    asyncio.run(_run())


def test_full_continuity_text_call1_resume_text_compaction_call2_and_qwen_interrupt() -> None:
    """Full continuity loop using single-channel write-backs (no double apply)."""

    async def _run() -> None:
        db = InMemoryDatabase()
        db.create_session("sess_e2e")
        initial_msgs = [
            {"role": "user", "content": "Hi, I need travel help."},
            {"role": "assistant", "content": "Happy to help with your trip!"},
        ]
        db.append_messages("sess_e2e", initial_msgs)
        session = Session("sess_e2e", messages=db.load_messages("sess_e2e"))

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

        seen_seed1 = False
        async for ev in bridge1.events():
            if isinstance(ev, HistorySeedApplied):
                seen_seed1 = True
            elif isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)
            elif isinstance(ev, RealtimeToolCallRequested):
                await bridge1.submit_tool_result(ev.call_id, {"flights": ["JL101"]}, trigger_response=False)
        assert seen_seed1
        await bridge1.end_call()

        # Resume normal text conversation on the same Session
        normal_turn = [
            {"role": "user", "content": "Book JL101 please."},
            {"role": "assistant", "content": "JL101 is reserved."},
        ]
        db.append_messages("sess_e2e", normal_turn)
        for m in normal_turn:
            session.append(m)
        assert session.has_tool_call("tc_c1") and session.has_tool_result("tc_c1")
        # Strictly 1 tool result (zero duplicates!)
        assert len([m for m in session.messages if m.get("role") == "tool"]) == 1

        comp = CompactionRecord(
            id="cmp_after_c1",
            covers_exclusive_end=2,
            summary_text="User started a travel planning session.",
        )

        # Call 2 re-call carrying summary + recent structured messages including Call 1 tool
        ws2 = _ScriptedWS(
            [
                {"type": "session.created", "session": {"id": "oa_call_2"}},
                {"type": "conversation.item.created", "item": {"type": "function_call", "call_id": "tc_c1", "name": "search_flights", "arguments": '{"to":"Kyoto"}'}},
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
        assert "tc_c1" in report2.seeded_call_ids
        assert any(w.code == "audio_not_recoverable" for w in report2.warnings)

        call2_tool_reqs: List[RealtimeToolCallRequested] = []
        async for ev in bridge2.events():
            if isinstance(ev, RealtimeToolCallRequested):
                call2_tool_reqs.append(ev)
            elif isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)
        assert call2_tool_reqs == []
        await bridge2.end_call()

        # Verify Qwen unsupported truncate reports truncation_supported=False cleanly
        q_ws = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "qr1"}},
                {"type": "response.audio_transcript.delta", "response_id": "qr1", "item_id": "qa1", "delta": "Talking"},
            ]
        )
        q_ws.enable_live_queue()
        q_client = QwenOmniRealtimeClient(transport=_ScriptedTransport(q_ws))
        q_bridge = RealtimeSessionBridge(client=q_client, session_id="conv_q", call_id="call_q")
        await q_bridge.start()
        q_task = asyncio.create_task(_drain_events(q_bridge))
        await asyncio.sleep(0.05)
        q_int = await q_bridge.interrupt(audio_end_ms=900)
        assert q_int.truncation_supported is False
        assert not any(f["type"] == "conversation.item.truncate" for f in q_ws.sent)
        assert any(f["type"] == "response.cancel" for f in q_ws.sent)
        await q_bridge.end_call()
        await q_task

    asyncio.run(_run())


async def _drain_events(bridge: RealtimeSessionBridge) -> List[RealtimeOutputEvent]:
    return [ev async for ev in bridge.events()]


def test_bug1_concurrent_submit_rejected_and_explicit_retry_opt_in_works() -> None:
    """Verify concurrent in-flight submit_tool_result raises DuplicateToolResultError,
    and explicit allow_retry_after_uncertain_delivery=True allows controlled retry."""

    async def _run() -> None:
        send_started = asyncio.Event()
        release_send = asyncio.Event()
        fail_first = {"flag": True}

        class _SlowWS(_ScriptedWS):
            async def send_text(self, data: str) -> None:
                obj: Dict[str, Any] = json.loads(data)
                if obj.get("type") == "conversation.item.create" and obj.get("item", {}).get("type") == "function_call_output":
                    send_started.set()
                    await release_send.wait()
                    if fail_first["flag"]:
                        fail_first["flag"] = False
                        raise ConnectionResetError("transient drop")
                self.sent.append(obj)

        ws = _SlowWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c_conc", "name": "f", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
            ]
        )
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_conc")
        await bridge.start()

        done = asyncio.Event()
        async def _consume() -> None:
            async for ev in bridge.events():
                if getattr(ev, "kind", "") == "response.done":
                    done.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(done.wait(), timeout=1.0)

        t1 = asyncio.create_task(bridge.submit_tool_result("c_conc", {"v": 1}, trigger_response=False))
        await asyncio.wait_for(send_started.wait(), timeout=1.0)
        # While t1 is in-flight, a concurrent submission for the same call_id MUST be rejected!
        with pytest.raises(DuplicateToolResultError):
            await bridge.submit_tool_result("c_conc", {"v": 1}, trigger_response=False)

        release_send.set()
        with pytest.raises(ConnectionResetError):
            await t1

        # Explicit opt-in retry after uncertain delivery succeeds and commits cleanly.
        rec = await bridge.submit_tool_result(
            "c_conc",
            {"v": 1},
            trigger_response=False,
            allow_retry_after_uncertain_delivery=True,
        )
        assert rec.call_id == "c_conc"
        assert "c_conc" not in bridge.pending_tool_calls

        ws.push_live(None)
        await consumer

    asyncio.run(_run())


def test_defect1_end_call_inside_events_loop_then_break_preserves_all_final_writebacks() -> None:
    """Regression test for Defect #1: calling end_call() inside ``async for ev in bridge.events():``
    and immediately breaking MUST return every undelivered & terminal write-back in
    ``summary.final_write_backs`` without needing to continue reading the iterator."""

    async def _run() -> None:
        ws = _ScriptedWS(
            [
                {"type": "input_audio_buffer.committed", "item_id": "u_pending"},
                {"type": "response.created", "response": {"id": "r_live"}},
                {"type": "response.output_audio_transcript.delta", "response_id": "r_live", "item_id": "a_part", "delta": "Partial reply"},
                {"type": "response.function_call_arguments.done", "response_id": "r_live", "call_id": "c_pend", "name": "lookup", "arguments": "{}"},
            ]
        )
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_d1")
        session = Session("conv_d1")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_d1", call_id="c_d1")
        await bridge.start()

        summary = None
        async for ev in bridge.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)
            if isinstance(ev, RealtimeToolCallRequested):
                # Hang up right inside the events loop and immediately break!
                summary = await bridge.end_call(reason="call_ended")
                for wb in summary.final_write_backs:
                    _apply_write_back(db, session, wb)
                break

        assert summary is not None
        assert len(summary.final_write_backs) == 3
        kinds = {wb.record_kind for wb in summary.final_write_backs}
        assert kinds == {"user_transcript_failed", "interrupted_assistant_transcript", "tool_exchange"}

        # Second end_call() is strictly idempotent (zero duplicate write-backs).
        summary2 = await bridge.end_call(reason="call_ended")
        assert summary2.final_write_backs == ()

        stored = db.load_messages("conv_d1")
        assert [m["role"] for m in stored] == ["user", "assistant", "assistant", "tool"]
        assert stored[0]["realtime"]["fidelity"] == "asr_incomplete"
        assert stored[1]["content"] == "Partial reply"
        assert stored[1]["realtime"]["interrupted"] is True
        assert stored[2]["tool_calls"][0]["id"] == "c_pend"
        assert stored[3]["tool_call_id"] == "c_pend"
        assert stored[3]["realtime"]["fidelity"] == "synthetic_abort"

    asyncio.run(_run())


def test_defect2_qwen_dual_modality_divergence_and_interrupt_without_heard_transcript() -> None:
    """Regression test for Defect #2: same item_id with slightly divergent text vs audio_transcript,
    or interrupted without heard_transcript, MUST NEVER produce two messages with the same external_id."""

    async def _run() -> None:
        ws = _ScriptedWS(
            [
                # Case A: text.done then slightly divergent audio_transcript.done on same item_id
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.text.delta", "response_id": "r1", "item_id": "dual_div", "delta": "Hello Qwen."},
                {"type": "response.audio_transcript.delta", "response_id": "r1", "item_id": "dual_div", "delta": "Hello, Qwen!"},
                {"type": "response.text.done", "response_id": "r1", "item_id": "dual_div", "text": "Hello Qwen."},
                {"type": "response.audio_transcript.done", "response_id": "r1", "item_id": "dual_div", "transcript": "Hello, Qwen!"},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                # Case B: audio_transcript.done first, then divergent text.done on same item_id
                {"type": "response.created", "response": {"id": "r2"}},
                {"type": "response.audio_transcript.done", "response_id": "r2", "item_id": "dual_rev", "transcript": "Spoken text."},
                {"type": "response.text.done", "response_id": "r2", "item_id": "dual_rev", "text": "Text variant"},
                {"type": "response.done", "response": {"id": "r2", "status": "completed"}},
                # Case C: dual-modality active turn interrupted WITHOUT heard_transcript
                {"type": "response.created", "response": {"id": "r3"}},
                {"type": "response.text.delta", "response_id": "r3", "item_id": "dual_int", "delta": "Talking part"},
                {"type": "response.audio_transcript.delta", "response_id": "r3", "item_id": "dual_int", "delta": "Talking part"},
            ]
        )
        ws.enable_live_queue()
        client = QwenOmniRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_d2")
        session = Session("conv_d2")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_d2", call_id="c_d2")
        await bridge.start()

        r3_ready = asyncio.Event()

        async def _consume() -> None:
            async for ev in bridge.events():
                if isinstance(ev, SessionWriteBackEvent):
                    _apply_write_back(db, session, ev)
                elif getattr(ev, "kind", "") == "assistant_transcript.delta" and getattr(ev, "item_id", None) == "dual_int":
                    r3_ready.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(r3_ready.wait(), timeout=1.0)

        # Interrupt without heard_transcript, then let late sibling text.done arrive + end_call!
        await bridge.interrupt(audio_end_ms=500)
        ws.push_live({"type": "response.text.done", "response_id": "r3", "item_id": "dual_int", "text": "Talking part full"})
        ws.push_live({"type": "response.done", "response": {"id": "r3", "status": "cancelled"}})
        await asyncio.sleep(0.05)
        summary = await bridge.end_call()
        for wb in summary.final_write_backs:
            _apply_write_back(db, session, wb)
        await consumer

        stored = db.load_messages("conv_d2")
        ext_ids = [m.get("external_id") for m in stored]
        # Strictly unique external_ids (ZERO duplicate messages for any item_id)!
        assert len(ext_ids) == len(set(ext_ids))
        assert len(stored) == 3

        assert stored[0]["external_id"] == "rt:c_d2:dual_div"
        assert stored[0]["content"] == "Hello, Qwen!"
        assert stored[0]["realtime"]["dual_modality_diverged"] is True
        assert stored[0]["realtime"]["text_modality_content"] == "Hello Qwen."

        assert stored[1]["external_id"] == "rt:c_d2:dual_rev"
        assert stored[1]["content"] == "Spoken text."

        assert stored[2]["external_id"] == "rt:c_d2:dual_int"
        assert stored[2]["content"] == "Talking part"
        assert stored[2]["realtime"]["interrupted"] is True

    asyncio.run(_run())


def test_defect3_tool_result_during_active_r2_and_after_cancelled_r1_never_collides() -> None:
    """Regression test for Defect #3: tool result arriving after r1 was cancelled must NOT fire
    response.create; tool result arriving while newer r2 is active must defer until r2 completes."""

    async def _run() -> None:
        # Sub-case A: r1 cancelled -> late submit_tool_result must NOT fire response.create!
        ws_a = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c_canc", "name": "f", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r1", "status": "cancelled"}},
            ]
        )
        ws_a.enable_live_queue()
        bridge_a = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_a)), session_id="conv_d3a")
        await bridge_a.start()
        r1_done = asyncio.Event()

        async def _consume_a() -> None:
            async for ev in bridge_a.events():
                if getattr(ev, "kind", "") == "response.done":
                    r1_done.set()

        t_a = asyncio.create_task(_consume_a())
        await asyncio.wait_for(r1_done.wait(), timeout=1.0)
        await bridge_a.submit_tool_result("c_canc", {"v": 1})
        assert not any(f["type"] == "response.create" for f in ws_a.sent)
        await bridge_a.end_call()
        await t_a

        # Sub-case B: r1 completed with c1 -> newer r2 starts -> c1 finishes while r2 is active ->
        # MUST NOT fire response.create during r2; fires ONCE when r2 completes!
        ws_b = _ScriptedWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                {"type": "response.created", "response": {"id": "r2"}},
            ]
        )
        ws_b.enable_live_queue()
        bridge_b = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_b)), session_id="conv_d3b")
        await bridge_b.start()
        r2_started = asyncio.Event()
        r2_done = asyncio.Event()

        async def _consume_b() -> None:
            async for ev in bridge_b.events():
                if getattr(ev, "kind", "") == "response.started" and getattr(ev, "response_id", None) == "r2":
                    r2_started.set()
                elif getattr(ev, "kind", "") == "response.done" and getattr(ev, "response_id", None) == "r2":
                    r2_done.set()

        t_b = asyncio.create_task(_consume_b())
        await asyncio.wait_for(r2_started.wait(), timeout=1.0)

        await bridge_b.submit_tool_result("c1", {"v": 2})
        # r2 is STILL active -> ZERO response.create!
        assert not any(f["type"] == "response.create" for f in ws_b.sent)

        # Now r2 finishes cleanly -> deferred response.create fires ONCE!
        ws_b.push_live({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        await asyncio.wait_for(r2_done.wait(), timeout=1.0)
        assert [f["type"] for f in ws_b.sent].count("response.create") == 1
        await bridge_b.end_call()
        await t_b

    asyncio.run(_run())


def test_defect4_cancelled_events_consumer_still_closes_underlying_websocket_on_end_call() -> None:
    """Regression test for Defect #4: cancelling bridge.events() MUST NOT prevent end_call()
    from closing the underlying WebSocket."""

    async def _run() -> None:
        ws = _ScriptedWS([])
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_d4")
        await bridge.start()

        consumer = asyncio.create_task(_drain_events(bridge))
        await asyncio.sleep(0.05)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        assert ws.close_calls == 0
        await bridge.end_call(reason="cancelled")
        assert ws.close_calls == 1
        assert bridge.session is not None and bridge.session.state == "closed"

    asyncio.run(_run())


def test_defect5_concurrent_in_flight_submit_tool_result_and_end_call_no_double_finalize() -> None:
    """Regression test for Defect #5: end_call() racing with an in-flight submit_tool_result
    must NOT double-count, double-write, or corrupt pairing."""

    async def _run() -> None:
        send_started = asyncio.Event()
        release_send = asyncio.Event()

        class _BlockingToolWS(_ScriptedWS):
            async def send_text(self, data: str) -> None:
                obj: Dict[str, Any] = json.loads(data)
                if obj.get("type") == "conversation.item.create" and obj.get("item", {}).get("type") == "function_call_output":
                    send_started.set()
                    await release_send.wait()
                self.sent.append(obj)

        ws = _BlockingToolWS(
            [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c_race", "name": "f", "arguments": "{}"},
                {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
            ]
        )
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_d5")
        session = Session("conv_d5")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_d5", call_id="c_d5")
        await bridge.start()

        done = asyncio.Event()

        async def _consume() -> None:
            async for ev in bridge.events():
                if isinstance(ev, SessionWriteBackEvent):
                    _apply_write_back(db, session, ev)
                elif getattr(ev, "kind", "") == "response.done":
                    done.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(done.wait(), timeout=1.0)

        t_submit = asyncio.create_task(bridge.submit_tool_result("c_race", {"ok": True}))
        await asyncio.wait_for(send_started.wait(), timeout=1.0)

        # Concurrently call end_call() while submit_tool_result is in-flight!
        summary = await bridge.end_call(reason="call_ended")
        for wb in summary.final_write_backs:
            _apply_write_back(db, session, wb)

        # Now let the in-flight wire send finish -> MUST raise RealtimeSessionClosedError and NOT double-count!
        release_send.set()
        from flops_agent.realtime import RealtimeSessionClosedError

        with pytest.raises(RealtimeSessionClosedError):
            await t_submit
        await consumer

        assert summary.tool_calls_completed == 0
        assert summary.tool_calls_aborted == 0
        assert summary.tool_calls_uncertain == 1
        stored = db.load_messages("conv_d5")
        assert [m["role"] for m in stored] == ["assistant", "tool"]
        assert stored[1]["tool_call_id"] == "c_race"
        assert stored[1]["realtime"]["fidelity"] == "delivery_unknown"
        assert stored[1]["realtime"]["ok"] is None
        assert stored[1]["realtime"]["execution_status"] == "unknown"
        assert stored[1]["realtime"]["delivery_status"] == "unknown"
        assert stored[1]["realtime"]["cancelled"] is False
        assert stored[1]["realtime"]["retry_safe"] is False
        body = json.loads(stored[1]["content"])
        assert body["status"] == "unknown"
        assert body["execution_status"] == "unknown"
        assert body["delivery_status"] == "unknown"
        assert body["cancelled"] is False
        assert body["retry_safe"] is False
        assert "aborted" not in body
        assert body["in_flight_at_call_end"] is True
        assert not any(f["type"] == "response.create" for f in ws.sent)

    asyncio.run(_run())


def test_round3_defect1_end_call_break_on_each_derived_event_variant() -> None:
    """Regression test for Round-3 Defect #1: calling end_call() + break while handling
    InputAudioCommitted, UserTranscriptDone, AssistantTranscriptDone, or ResponseDone
    MUST deliver all derived write-backs in causal order without MessageNotFound or loss."""

    async def _run() -> None:
        # Variant A: break right on InputAudioCommitted -> append(placeholder) precedes replace(asr_incomplete)!
        ws_a = _ScriptedWS([{"type": "input_audio_buffer.committed", "item_id": "u_a"}])
        ws_a.enable_live_queue()
        db_a = InMemoryDatabase()
        db_a.create_session("s_a")
        sess_a = Session("s_a")
        b_a = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_a)), session_id="s_a", call_id="ca")
        await b_a.start()
        async for ev in b_a.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_a, sess_a, ev)
            if getattr(ev, "kind", "") == "input_audio.committed":
                s = await b_a.end_call()
                for wb in s.final_write_backs:
                    _apply_write_back(db_a, sess_a, wb)
                break
        msgs_a = db_a.load_messages("s_a")
        assert len(msgs_a) == 1 and msgs_a[0]["realtime"]["fidelity"] == "asr_incomplete"

        # Variant B: break right on UserTranscriptDone (after placeholder was already applied)!
        ws_b = _ScriptedWS([
            {"type": "input_audio_buffer.committed", "item_id": "u_b"},
            {"type": "conversation.item.input_audio_transcription.completed", "item_id": "u_b", "transcript": "Hello world"},
        ])
        ws_b.enable_live_queue()
        db_b = InMemoryDatabase()
        db_b.create_session("s_b")
        sess_b = Session("s_b")
        b_b = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_b)), session_id="s_b", call_id="cb")
        await b_b.start()
        async for ev in b_b.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_b, sess_b, ev)
            if getattr(ev, "kind", "") == "user_transcript.done":
                s = await b_b.end_call()
                for wb in s.final_write_backs:
                    _apply_write_back(db_b, sess_b, wb)
                break
        msgs_b = db_b.load_messages("s_b")
        assert len(msgs_b) == 1 and msgs_b[0]["content"] == "Hello world"

        # Variant C: break right on AssistantTranscriptDone!
        ws_c = _ScriptedWS([
            {"type": "response.created", "response": {"id": "rc"}},
            {"type": "response.output_audio_transcript.done", "response_id": "rc", "item_id": "ac", "transcript": "All set."},
        ])
        ws_c.enable_live_queue()
        db_c = InMemoryDatabase()
        db_c.create_session("s_c")
        sess_c = Session("s_c")
        b_c = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_c)), session_id="s_c", call_id="cc")
        await b_c.start()
        async for ev in b_c.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_c, sess_c, ev)
            if getattr(ev, "kind", "") == "assistant_transcript.done":
                s = await b_c.end_call()
                for wb in s.final_write_backs:
                    _apply_write_back(db_c, sess_c, wb)
                break
        msgs_c = db_c.load_messages("s_c")
        assert len(msgs_c) == 1 and msgs_c[0]["content"] == "All set."

        # Variant D: break right on ResponseDone that flushed a completed tool_exchange!
        ws_d = _ScriptedWS([
            {"type": "response.created", "response": {"id": "rd"}},
            {"type": "response.function_call_arguments.done", "response_id": "rd", "call_id": "cd1", "name": "ping", "arguments": "{}"},
            {"type": "response.done", "response": {"id": "rd", "status": "completed"}},
        ])
        ws_d.enable_live_queue()
        db_d = InMemoryDatabase()
        db_d.create_session("s_d")
        sess_d = Session("s_d")
        b_d = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_d)), session_id="s_d", call_id="cd")
        await b_d.start()
        async for ev in b_d.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_d, sess_d, ev)
            elif isinstance(ev, RealtimeToolCallRequested):
                await b_d.submit_tool_result("cd1", {"pong": True}, trigger_response=False)
            elif getattr(ev, "kind", "") == "response.done":
                s = await b_d.end_call()
                for wb in s.final_write_backs:
                    _apply_write_back(db_d, sess_d, wb)
                break
        msgs_d = db_d.load_messages("s_d")
        assert [m["role"] for m in msgs_d] == ["assistant", "tool"]
        assert msgs_d[1]["tool_call_id"] == "cd1"

    asyncio.run(_run())


def test_round3_defect3_dual_modality_text_plus_audio_no_transcript_cancelled_flushes_in_order() -> None:
    """Regression test for Round-3 Defect #3: text.delta + audio.delta (without audio_transcript.delta)
    followed by ResponseDone(cancelled) MUST flush Turn 1 immediately BEFORE Turn 2."""

    async def _run() -> None:
        ws = _ScriptedWS([
            # Turn 1: text.delta followed by audio.delta (no audio_transcript.delta!) then cancelled
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.text.delta", "response_id": "r1", "item_id": "item_1", "delta": "Turn one partial"},
            {"type": "response.audio.delta", "response_id": "r1", "item_id": "item_1", "delta": base64.b64encode(b"\x01\x02").decode()},
            {"type": "response.done", "response": {"id": "r1", "status": "cancelled"}},
            # Turn 2: user speaks and assistant finishes normally
            {"type": "input_audio_buffer.committed", "item_id": "u2"},
            {"type": "conversation.item.input_audio_transcription.completed", "item_id": "u2", "transcript": "New question"},
            {"type": "response.created", "response": {"id": "r2"}},
            {"type": "response.text.done", "response_id": "r2", "item_id": "item_2", "text": "Turn two complete."},
            {"type": "response.done", "response": {"id": "r2", "status": "completed"}},
        ])
        client = QwenOmniRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_r3d3")
        session = Session("conv_r3d3")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_r3d3", call_id="c_r3d3")
        await bridge.start()

        async for ev in bridge.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db, session, ev)

        stored = db.load_messages("conv_r3d3")
        # Turn 1 flushed AT r1 cancel (index 0), strictly BEFORE Turn 2 user (index 1) & assistant (index 2)!
        assert [(m["role"], m["content"]) for m in stored] == [
            ("assistant", "Turn one partial"),
            ("user", "New question"),
            ("assistant", "Turn two complete."),
        ]
        assert stored[0]["realtime"]["interrupted"] is True
        assert stored[2]["realtime"]["interrupted"] is False

    asyncio.run(_run())


def test_round3_defect4_auto_respond_state_machine_no_ghost_response_create_on_r3() -> None:
    """Regression test for Round-3 Defect #4: deferred auto-respond from c1 during active r2
    MUST be cleared once r2 finishes with c2 (and c2 triggers r3), so ResponseDone(r3)
    NEVER emits a ghost response.create."""

    async def _run() -> None:
        ws = _ScriptedWS([
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "t1", "arguments": "{}"},
            {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
            {"type": "response.created", "response": {"id": "r2"}},
        ])
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_r3d4")
        await bridge.start()

        r2_started = asyncio.Event()
        r2_done = asyncio.Event()
        r3_done = asyncio.Event()

        async def _consume() -> None:
            async for ev in bridge.events():
                if getattr(ev, "kind", "") == "response.started" and getattr(ev, "response_id", None) == "r2":
                    r2_started.set()
                elif getattr(ev, "kind", "") == "response.done" and getattr(ev, "response_id", None) == "r2":
                    r2_done.set()
                elif getattr(ev, "kind", "") == "response.done" and getattr(ev, "response_id", None) == "r3":
                    r3_done.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(r2_started.wait(), timeout=1.0)

        # c1 completes while r2 is active -> defers awaiting r2 done
        await bridge.submit_tool_result("c1", {"from": "c1"})
        assert [f["type"] for f in ws.sent].count("response.create") == 0

        # r2 emits new tool c2 and completes -> deferred state resets, no response.create while c2 pending
        ws.push_live({"type": "response.function_call_arguments.done", "response_id": "r2", "call_id": "c2", "name": "t2", "arguments": "{}"})
        ws.push_live({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        await asyncio.wait_for(r2_done.wait(), timeout=1.0)
        assert [f["type"] for f in ws.sent].count("response.create") == 0

        # c2 completes -> triggers ONE response.create for r3
        await bridge.submit_tool_result("c2", {"from": "c2"})
        assert [f["type"] for f in ws.sent].count("response.create") == 1

        # r3 starts and finishes -> MUST NOT fire a second ghost response.create!
        ws.push_live({"type": "response.created", "response": {"id": "r3"}})
        ws.push_live({"type": "response.output_audio_transcript.done", "response_id": "r3", "item_id": "a3", "transcript": "Combined answer."})
        ws.push_live({"type": "response.done", "response": {"id": "r3", "status": "completed"}})
        await asyncio.wait_for(r3_done.wait(), timeout=1.0)

        assert [f["type"] for f in ws.sent].count("response.create") == 1

        await bridge.end_call()
        await consumer

    asyncio.run(_run())


def test_round4_defect1_break_on_first_side_event_preserves_trailing_writebacks() -> None:
    """Regression test for Round-4 Defect #1: popping _side_queue 1-by-1 guarantees that
    breaking after end_call() on RealtimeToolResultRecorded, ResponseInterrupted, or the first
    of multiple queued SessionWriteBackEvents NEVER loses trailing write-backs."""

    async def _run() -> None:
        # Variant A: break right on RealtimeToolResultRecorded -> trailing tool_exchange WB preserved!
        ws_a = _ScriptedWS([
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
        ])
        ws_a.enable_live_queue()
        db_a = InMemoryDatabase()
        db_a.create_session("s4a")
        sess_a = Session("s4a")
        b_a = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_a)), session_id="s4a", call_id="c4a")
        await b_a.start()

        async for ev in b_a.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_a, sess_a, ev)
            elif getattr(ev, "kind", "") == "response.done":
                await b_a.submit_tool_result("c1", {"val": 7}, ok=True, trigger_response=False)
            elif getattr(ev, "kind", "") == "tool_result.recorded":
                # Break right on RealtimeToolResultRecorded BEFORE tool_exchange WB is yielded!
                summary = await b_a.end_call()
                for wb in summary.final_write_backs:
                    _apply_write_back(db_a, sess_a, wb)
                break
        msgs_a = db_a.load_messages("s4a")
        assert [m["role"] for m in msgs_a] == ["assistant", "tool"]
        assert msgs_a[1]["realtime"]["ok"] is True

        # Variant B: break right on ResponseInterrupted -> trailing interrupted assistant WB preserved!
        ws_b = _ScriptedWS([
            {"type": "response.created", "response": {"id": "rb"}},
            {"type": "response.output_audio_transcript.delta", "response_id": "rb", "item_id": "ab", "delta": "Cut off reply"},
        ])
        ws_b.enable_live_queue()
        db_b = InMemoryDatabase()
        db_b.create_session("s4b")
        sess_b = Session("s4b")
        b_b = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_b)), session_id="s4b", call_id="c4b")
        await b_b.start()

        async for ev in b_b.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_b, sess_b, ev)
            elif getattr(ev, "kind", "") == "assistant_transcript.delta":
                await b_b.interrupt(audio_end_ms=250)
            elif isinstance(ev, ResponseInterrupted):
                summary = await b_b.end_call()
                for wb in summary.final_write_backs:
                    _apply_write_back(db_b, sess_b, wb)
                break
        msgs_b = db_b.load_messages("s4b")
        assert len(msgs_b) == 1 and msgs_b[0]["content"] == "Cut off reply" and msgs_b[0]["realtime"]["interrupted"] is True

        # Variant C: two queued SessionWriteBackEvents -> break on #1 -> #2 returned by end_call()!
        ws_c = _ScriptedWS([])
        ws_c.enable_live_queue()
        db_c = InMemoryDatabase()
        db_c.create_session("s4c")
        sess_c = Session("s4c")
        b_c = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_c)), session_id="s4c", call_id="c4c")
        await b_c.start()
        await b_c.send_text("msg1", trigger_response=False)
        await b_c.send_text("msg2", trigger_response=False)

        async for ev in b_c.events():
            if isinstance(ev, SessionWriteBackEvent):
                _apply_write_back(db_c, sess_c, ev)
                summary = await b_c.end_call()
                for wb in summary.final_write_backs:
                    _apply_write_back(db_c, sess_c, wb)
                break
        assert [m["content"] for m in db_c.load_messages("s4c")] == ["msg1", "msg2"]

        # Variant D: EXTERNAL concurrent end_call(emit_to_events=False) while consumer is paused
        # on side event #1 -> zero loss, zero duplicate across consumer + summary.final_write_backs!
        ws_d = _ScriptedWS([
            {"type": "response.created", "response": {"id": "rd"}},
            {"type": "response.output_audio_transcript.delta", "response_id": "rd", "item_id": "ad", "delta": "Partial assistant"},
        ])
        ws_d.enable_live_queue()
        db_d = InMemoryDatabase()
        db_d.create_session("s4d")
        sess_d = Session("s4d")
        b_d = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_d)), session_id="s4d", call_id="c4d")
        await b_d.start()
        await b_d.send_text("ext1", trigger_response=False)
        await b_d.send_text("ext2", trigger_response=False)

        on_first_wb = asyncio.Event()
        resume_consumer = asyncio.Event()
        seen_keys_d: List[str] = []

        async def _consumer_d() -> None:
            async for ev in b_d.events():
                if isinstance(ev, SessionWriteBackEvent):
                    seen_keys_d.append(ev.idempotency_key)
                    _apply_write_back(db_d, sess_d, ev)
                    if len(seen_keys_d) == 1:
                        on_first_wb.set()
                        await resume_consumer.wait()

        task_d = asyncio.create_task(_consumer_d())
        await asyncio.wait_for(on_first_wb.wait(), timeout=1.0)
        summary_d = await b_d.end_call()
        for wb in summary_d.final_write_backs:
            seen_keys_d.append(wb.idempotency_key)
            _apply_write_back(db_d, sess_d, wb)
        resume_consumer.set()
        await task_d

        # No duplicate idempotency keys across consumer + final_write_backs, and all messages persisted
        assert len(seen_keys_d) == len(set(seen_keys_d))
        assert [m["content"] for m in db_d.load_messages("s4d")] == ["ext1", "ext2"]

        # Variant E: EXTERNAL concurrent end_call(emit_to_events=True) while consumer drains to EOF
        # -> consumer receives all queued + terminal write-backs with zero loss and zero duplicates!
        ws_e = _ScriptedWS([
            {"type": "response.created", "response": {"id": "re"}},
            {"type": "response.output_audio_transcript.delta", "response_id": "re", "item_id": "ae", "delta": "Tail reply"},
        ])
        ws_e.enable_live_queue()
        db_e = InMemoryDatabase()
        db_e.create_session("s4e")
        sess_e = Session("s4e")
        b_e = RealtimeSessionBridge(client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_e)), session_id="s4e", call_id="c4e")
        await b_e.start()
        await b_e.send_text("e1", trigger_response=False)
        await b_e.send_text("e2", trigger_response=False)

        delta_seen_e = asyncio.Event()
        seen_keys_e: List[str] = []

        async def _consumer_e() -> None:
            async for ev in b_e.events():
                if isinstance(ev, SessionWriteBackEvent):
                    seen_keys_e.append(ev.idempotency_key)
                    _apply_write_back(db_e, sess_e, ev)
                elif getattr(ev, "kind", "") == "assistant_transcript.delta":
                    delta_seen_e.set()

        task_e = asyncio.create_task(_consumer_e())
        await asyncio.wait_for(delta_seen_e.wait(), timeout=1.0)
        summary_e = await b_e.end_call(emit_to_events=True)
        assert summary_e.final_write_backs == ()
        await task_e

        assert len(seen_keys_e) == len(set(seen_keys_e))
        assert [m["content"] for m in db_e.load_messages("s4e")] == ["e1", "e2", "Tail reply"]

    asyncio.run(_run())


def test_round4_defect2_cancelled_r1_stale_pending_tool_does_not_deadlock_valid_r2_auto_respond() -> None:
    """Regression test for Round-4 Defect #2: a stale pending tool from cancelled r1 MUST NOT
    deadlock valid r2's auto-respond, and when the stale tool later completes it MUST NOT
    trigger a duplicate response.create."""

    async def _run() -> None:
        ws = _ScriptedWS([
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.function_call_arguments.done", "response_id": "r1", "call_id": "c1_stale", "name": "slow_old", "arguments": "{}"},
            {"type": "response.done", "response": {"id": "r1", "status": "cancelled"}},
            {"type": "response.created", "response": {"id": "r2"}},
            {"type": "response.function_call_arguments.done", "response_id": "r2", "call_id": "c2_valid", "name": "fast_new", "arguments": "{}"},
        ])
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        bridge = RealtimeSessionBridge(client=client, session_id="conv_r4d2")
        await bridge.start()

        c2_seen = asyncio.Event()
        r2_done = asyncio.Event()

        async def _consume() -> None:
            async for ev in bridge.events():
                if isinstance(ev, RealtimeToolCallRequested) and ev.call_id == "c2_valid":
                    c2_seen.set()
                elif getattr(ev, "kind", "") == "response.done" and getattr(ev, "response_id", None) == "r2":
                    r2_done.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(c2_seen.wait(), timeout=1.0)

        # c2 completes BEFORE ResponseDone(r2) while c1_stale from cancelled r1 is still pending!
        assert "c1_stale" in bridge.pending_tool_calls
        await bridge.submit_tool_result("c2_valid", {"ok": True}, ok=True)
        assert [f["type"] for f in ws.sent].count("response.create") == 0

        # ResponseDone(r2, completed) arrives -> MUST trigger response.create ONCE despite c1_stale!
        ws.push_live({"type": "response.done", "response": {"id": "r2", "status": "completed"}})
        await asyncio.wait_for(r2_done.wait(), timeout=1.0)
        assert [f["type"] for f in ws.sent].count("response.create") == 1

        # Later, c1_stale finishes in background -> submits cleanly with ok=False preserved,
        # but MUST NOT trigger a second response.create (r1 was cancelled)!
        await bridge.submit_tool_result("c1_stale", {"err": "late"}, ok=False)
        assert [f["type"] for f in ws.sent].count("response.create") == 1

        summary = await bridge.end_call()
        await consumer
        assert summary.tool_calls_completed == 2
        assert summary.tool_calls_aborted == 0
        assert summary.tool_calls_uncertain == 0

    asyncio.run(_run())


def test_round4_defect3_late_response_done_r1_after_r2_started_does_not_wipe_r2_active_item() -> None:
    """Regression test for Round-4 Defect #3: late ResponseDone(r1) arriving AFTER
    ResponseStarted(r2) + AssistantAudioDelta(r2) MUST NOT erase r2's active state or item_id."""

    async def _run() -> None:
        ws = _ScriptedWS([
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.output_audio_transcript.delta", "response_id": "r1", "item_id": "item_r1", "delta": "Old r1"},
            {"type": "response.created", "response": {"id": "r2"}},
            {"type": "response.output_audio.delta", "response_id": "r2", "item_id": "item_r2", "delta": base64.b64encode(b"\x01\x02").decode()},
            {"type": "response.output_audio_transcript.delta", "response_id": "r2", "item_id": "item_r2", "delta": "Speaking r2"},
            {"type": "response.done", "response": {"id": "r1", "status": "cancelled"}},
        ])
        ws.enable_live_queue()
        client = OpenAIRealtimeClient(transport=_ScriptedTransport(ws))
        db = InMemoryDatabase()
        db.create_session("conv_r4d3")
        session = Session("conv_r4d3")
        bridge = RealtimeSessionBridge(client=client, session_id="conv_r4d3", call_id="c_r4d3")
        await bridge.start()

        r1_late_done = asyncio.Event()

        async def _consume() -> None:
            async for ev in bridge.events():
                if isinstance(ev, SessionWriteBackEvent):
                    _apply_write_back(db, session, ev)
                elif getattr(ev, "kind", "") == "response.done" and getattr(ev, "response_id", None) == "r1":
                    r1_late_done.set()

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(r1_late_done.wait(), timeout=1.0)

        int_ev = await bridge.interrupt(audio_end_ms=350)
        assert int_ev.response_id == "r2"
        assert int_ev.item_id == "item_r2"
        assert int_ev.truncated_at_ms == 350
        trunc = next(f for f in ws.sent if f["type"] == "conversation.item.truncate")
        assert trunc["item_id"] == "item_r2" and trunc["audio_end_ms"] == 350
        cancel = next(f for f in ws.sent if f["type"] == "response.cancel")
        assert cancel["response_id"] == "r2"

        summary = await bridge.end_call()
        for wb in summary.final_write_backs:
            _apply_write_back(db, session, wb)
        await consumer

        stored = db.load_messages("conv_r4d3")
        assert [m["content"] for m in stored] == ["Old r1", "Speaking r2"]

    asyncio.run(_run())


def test_round5_p1_1_end_call_closure_boundary_blocks_residual_frames_during_ws_close() -> None:
    """Regression test for Round-5 P1 #1: once external end_call() initiates shutdown,
    residual inbound frames (tool calls, assistant transcripts, user ASR) arriving while
    ws.close() is still awaiting completion MUST NOT trigger post-close tool execution,
    create undelivered state, or drop/duplicate write-backs."""
    from flops_agent.realtime import RealtimeSessionEnded

    class _SlowCloseWS(_ScriptedWS):
        def __init__(self, frames: Sequence[Dict[str, Any]]) -> None:
            super().__init__(frames)
            self.enable_live_queue()
            self.close_started = asyncio.Event()
            self.allow_close_finish = asyncio.Event()

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.close_calls += 1
            self._close_code = code
            self._close_reason = reason
            self.close_started.set()
            await self.allow_close_finish.wait()
            self._q.put_nowait(None)

    async def _run() -> None:
        # Variant A: external concurrent end_call(emit_to_events=False) with residual frames
        # arriving DURING slow ws.close() handshake.
        ws_a = _SlowCloseWS([
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.output_audio_transcript.delta", "response_id": "r1", "item_id": "a1", "delta": "Before hangup"},
        ])
        db_a = InMemoryDatabase()
        db_a.create_session("s5a")
        sess_a = Session("s5a")
        bridge_a = RealtimeSessionBridge(
            client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_a)),
            session_id="s5a",
            call_id="c5a",
        )
        await bridge_a.start()

        delta_seen_a = asyncio.Event()
        tools_received_a: List[str] = []
        ended_events_a: List[RealtimeSessionEnded] = []
        seen_keys_a: List[str] = []

        async def _consume_a() -> None:
            async for ev in bridge_a.events():
                if getattr(ev, "kind", "") == "assistant_transcript.delta":
                    delta_seen_a.set()
                elif isinstance(ev, RealtimeToolCallRequested):
                    tools_received_a.append(ev.call_id)
                elif isinstance(ev, SessionWriteBackEvent):
                    seen_keys_a.append(ev.idempotency_key)
                    _apply_write_back(db_a, sess_a, ev)
                elif isinstance(ev, RealtimeSessionEnded):
                    ended_events_a.append(ev)

        consumer_a = asyncio.create_task(_consume_a())
        await asyncio.wait_for(delta_seen_a.wait(), timeout=1.0)

        # Start external end_call() -> pauses inside slow ws.close()!
        end_task_a = asyncio.create_task(bridge_a.end_call())
        await asyncio.wait_for(ws_a.close_started.wait(), timeout=1.0)

        # Push residual frames WHILE ws.close() is still pending!
        ws_a.push_live({
            "type": "response.function_call_arguments.done",
            "response_id": "r1",
            "call_id": "c_residual_a",
            "name": "charge_card",
            "arguments": '{"amt":999}',
        })
        ws_a.push_live({
            "type": "response.output_audio_transcript.delta",
            "response_id": "r2",
            "item_id": "a_residual",
            "delta": "Ghost delta",
        })
        ws_a.push_live({
            "type": "response.output_audio_transcript.done",
            "response_id": "r2",
            "item_id": "a_residual",
            "transcript": "Ghost done",
        })
        ws_a.push_live({
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "u_residual",
            "transcript": "Ghost user ASR",
        })
        # Let consumer pump all residual frames through the closure boundary before close completes
        for _ in range(5):
            await asyncio.sleep(0)

        ws_a.allow_close_finish.set()
        summary_a = await end_task_a
        for wb in summary_a.final_write_backs:
            seen_keys_a.append(wb.idempotency_key)
            _apply_write_back(db_a, sess_a, wb)
        await consumer_a

        assert tools_received_a == []
        assert len(ended_events_a) == 1 and ended_events_a[0].clean is True
        assert bridge_a.pending_tool_calls == {}
        assert bridge_a.drain_undelivered_write_backs() == ()
        assert summary_a.tool_calls_completed == 0
        assert summary_a.tool_calls_aborted == 0
        assert summary_a.tool_calls_uncertain == 0
        assert len(seen_keys_a) == len(set(seen_keys_a))
        stored_a = db_a.load_messages("s5a")
        assert [(m["role"], m["content"]) for m in stored_a] == [("assistant", "Before hangup")]
        assert stored_a[0]["realtime"]["interrupted"] is True

        # Variant B: external concurrent end_call(emit_to_events=True) with residual frames
        # arriving during slow ws.close() -> terminal WB delivered BEFORE RealtimeSessionEnded,
        # residual frames ignored!
        ws_b = _SlowCloseWS([
            {"type": "response.created", "response": {"id": "rb"}},
            {"type": "response.output_audio_transcript.delta", "response_id": "rb", "item_id": "ab", "delta": "Pre-close b"},
        ])
        db_b = InMemoryDatabase()
        db_b.create_session("s5b")
        sess_b = Session("s5b")
        bridge_b = RealtimeSessionBridge(
            client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_b)),
            session_id="s5b",
            call_id="c5b",
        )
        await bridge_b.start()

        delta_seen_b = asyncio.Event()
        tools_received_b: List[str] = []
        order_b: List[str] = []
        seen_keys_b: List[str] = []

        async def _consume_b() -> None:
            async for ev in bridge_b.events():
                if getattr(ev, "kind", "") == "assistant_transcript.delta":
                    delta_seen_b.set()
                elif isinstance(ev, RealtimeToolCallRequested):
                    tools_received_b.append(ev.call_id)
                elif isinstance(ev, SessionWriteBackEvent):
                    order_b.append(f"wb:{ev.record_kind}")
                    seen_keys_b.append(ev.idempotency_key)
                    _apply_write_back(db_b, sess_b, ev)
                elif isinstance(ev, RealtimeSessionEnded):
                    order_b.append("ended")

        consumer_b = asyncio.create_task(_consume_b())
        await asyncio.wait_for(delta_seen_b.wait(), timeout=1.0)

        end_task_b = asyncio.create_task(bridge_b.end_call(emit_to_events=True))
        await asyncio.wait_for(ws_b.close_started.wait(), timeout=1.0)

        ws_b.push_live({
            "type": "response.function_call_arguments.done",
            "response_id": "rb",
            "call_id": "c_residual_b",
            "name": "delete_all",
            "arguments": "{}",
        })
        ws_b.push_live({
            "type": "response.output_audio_transcript.done",
            "response_id": "rb2",
            "item_id": "ab_residual",
            "transcript": "Ghost b",
        })
        for _ in range(5):
            await asyncio.sleep(0)

        ws_b.allow_close_finish.set()
        summary_b = await end_task_b
        await consumer_b

        assert summary_b.final_write_backs == ()
        assert tools_received_b == []
        assert bridge_b.pending_tool_calls == {}
        assert bridge_b.drain_undelivered_write_backs() == ()
        assert len(seen_keys_b) == len(set(seen_keys_b))
        assert order_b == ["wb:interrupted_assistant_transcript", "ended"]
        assert [m["content"] for m in db_b.load_messages("s5b")] == ["Pre-close b"]

        # Variant C: residual frame ALREADY decoded into bridge.events()'s pending next_task
        # while consumer was paused at yield, BEFORE external end_call() started -> bridge's own
        # _closing_or_ended guard STILL drops it without executing tool or mutating state!
        ws_c = _SlowCloseWS([
            {"type": "response.created", "response": {"id": "rc"}},
            {"type": "response.output_audio_transcript.delta", "response_id": "rc", "item_id": "ac", "delta": "Turn c"},
        ])
        db_c = InMemoryDatabase()
        db_c.create_session("s5c")
        sess_c = Session("s5c")
        bridge_c = RealtimeSessionBridge(
            client=OpenAIRealtimeClient(transport=_ScriptedTransport(ws_c)),
            session_id="s5c",
            call_id="c5c",
        )
        await bridge_c.start()

        paused_on_delta = asyncio.Event()
        resume_c = asyncio.Event()
        tools_received_c: List[str] = []

        async def _consume_c() -> None:
            async for ev in bridge_c.events():
                if getattr(ev, "kind", "") == "assistant_transcript.delta":
                    paused_on_delta.set()
                    await resume_c.wait()
                elif isinstance(ev, RealtimeToolCallRequested):
                    tools_received_c.append(ev.call_id)
                elif isinstance(ev, SessionWriteBackEvent):
                    _apply_write_back(db_c, sess_c, ev)

        consumer_c = asyncio.create_task(_consume_c())
        await asyncio.wait_for(paused_on_delta.wait(), timeout=1.0)

        # Frame sits in WS queue BEFORE end_call() runs while consumer is suspended at yield
        ws_c.push_live({
            "type": "response.function_call_arguments.done",
            "response_id": "rc",
            "call_id": "c_queued_before_close",
            "name": "dangerous_tool",
            "arguments": "{}",
        })
        end_task_c = asyncio.create_task(bridge_c.end_call())
        await asyncio.wait_for(ws_c.close_started.wait(), timeout=1.0)
        resume_c.set()
        for _ in range(5):
            await asyncio.sleep(0)
        ws_c.allow_close_finish.set()

        summary_c = await end_task_c
        for wb in summary_c.final_write_backs:
            _apply_write_back(db_c, sess_c, wb)
        await consumer_c

        assert tools_received_c == []
        assert bridge_c.pending_tool_calls == {}
        assert [m["content"] for m in db_c.load_messages("s5c")] == ["Turn c"]

    asyncio.run(_run())
