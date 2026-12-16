"""Offline unit tests for realtime client/session base abstractions, error policies,
close-code classification, socket cleanup, and public contract exports.

TEST CLASSIFICATION: MOCKED / OFFLINE UNIT TESTS ONLY (NO network, NO live API).
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import List, Optional

import pytest
from typing_extensions import override

import flops_agent as fa
from flops_agent import (
    AudioFormat,
    OpenAIRealtimeClient,
    QwenOmniRealtimeClient,
    RealtimeCapabilities,
    RealtimeClient,
    RealtimeErrorEvent,
    RealtimeErrorPolicy,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeSessionEnded,
    RealtimeToolDefinition,
    ToolResultDeliveryAmbiguousError,
    tool_definitions_from_schemas,
)
from flops_agent.realtime import (
    AssistantAudioTruncateInput,
    InputAudioAppend,
    InputTextMessage,
    RealtimeCloseReason,
    RealtimeInputEvent,
    RealtimeOutputEvent,
    RealtimeSessionClosedError,
    RealtimeSessionStateError,
    RealtimeUnsupportedOperationError,
)
from flops_agent.seams.realtime_client import (
    RealtimeClient as SeamRealtimeClient,
    RealtimeSession as SeamRealtimeSession,
)


class _CloseCodeExc(RuntimeError):
    def __init__(self, msg: str, code: int, reason: str = "") -> None:
        super().__init__(msg)
        self.code = code
        self.reason = reason


class _DummyRealtimeSession(RealtimeSession):
    def __init__(
        self,
        *,
        scripted_events: Optional[List[RealtimeOutputEvent]] = None,
        fail_on_recv: Optional[BaseException] = None,
        fail_on_send: Optional[BaseException] = None,
        capabilities: Optional[RealtimeCapabilities] = None,
    ) -> None:
        super().__init__(
            provider="dummy",
            model="dummy-rt",
            capabilities=capabilities
            or RealtimeCapabilities(
                provider="dummy",
                protocol_mode="dummy_v1",
                supports_item_truncate=False,
            ),
        )
        self.sent: List[RealtimeInputEvent] = []
        self._scripted = list(scripted_events or [])
        self._fail_on_recv = fail_on_recv
        self._fail_on_send = fail_on_send
        self.closed_calls = 0
        self.last_close_reason: Optional[RealtimeCloseReason] = None

    @override
    async def _open(self) -> None:
        return None

    @override
    async def _send_event(self, event: RealtimeInputEvent) -> None:
        if self._fail_on_send is not None:
            raise self._fail_on_send
        self.sent.append(event)

    @override
    async def _iter_raw_events(self) -> AsyncIterator[RealtimeOutputEvent]:
        for ev in self._scripted:
            yield ev
        if self._fail_on_recv is not None:
            raise self._fail_on_recv

    @override
    async def _close(self, *, reason: RealtimeCloseReason, code: int, detail: str) -> None:
        self.closed_calls += 1
        self.last_close_reason = reason


class _DummyRealtimeClient(RealtimeClient):
    def __init__(self, session: _DummyRealtimeSession) -> None:
        super().__init__(
            provider="dummy",
            model="dummy-rt",
            capabilities=session.capabilities,
        )
        self._session = session

    @override
    def create_session(
        self, *, extra_headers: Optional[Mapping[str, str]] = None
    ) -> RealtimeSession:
        return self._session


def test_realtime_public_exports_and_seam_identity() -> None:
    assert SeamRealtimeClient is RealtimeClient
    assert SeamRealtimeSession is RealtimeSession
    assert issubclass(OpenAIRealtimeClient, RealtimeClient)
    assert issubclass(QwenOmniRealtimeClient, RealtimeClient)
    assert hasattr(fa, "realtime")
    assert hasattr(fa, "RealtimeSessionBridge")
    assert hasattr(fa, "ToolResultDeliveryAmbiguousError")
    assert ToolResultDeliveryAmbiguousError is fa.ToolResultDeliveryAmbiguousError


def test_tool_definitions_from_schemas_normalizes_all_shapes() -> None:
    def lookup_order(order_id: str) -> str:
        """Look up an order by id."""
        return order_id

    chat_schema = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    flat_schema = {
        "type": "function",
        "name": "ping",
        "description": "Ping host",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }
    direct_def = RealtimeToolDefinition(name="direct", description="Direct def")

    defs = tool_definitions_from_schemas([lookup_order, chat_schema, flat_schema, direct_def])
    by_name = {d.name: d for d in defs}
    assert set(by_name) == {"lookup_order", "get_weather", "ping", "direct"}
    assert by_name["get_weather"].to_realtime_schema() == {
        "type": "function",
        "name": "get_weather",
        "description": "Weather lookup",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
    assert by_name["get_weather"].to_nested_schema()["function"]["name"] == "get_weather"
    assert "order_id" in by_name["lookup_order"].parameters["properties"]


def test_error_policy_classification() -> None:
    policy = RealtimeErrorPolicy()

    benign = policy.classify_provider_error(
        code="response_cancel_not_active",
        message="Cancellation failed: no active response found",
    )
    assert benign.category == "cancel_no_active_response"
    assert benign.recoverable is True
    assert benign.action == "ignore"

    auth = policy.classify_provider_error(code="invalid_api_key", message="Unauthorized")
    assert auth.category == "auth"
    assert auth.recoverable is False
    assert auth.action == "terminate_call"

    expired = policy.classify_provider_error(
        code="session_expired", message="Maximum duration reached"
    )
    assert expired.category == "session_expired"
    assert expired.recoverable is False
    assert expired.action == "retry_or_reconnect"

    rate = policy.classify_provider_error(code="rate_limit_exceeded", message="Too many requests")
    assert rate.category == "rate_limit"
    assert rate.recoverable is True
    assert rate.action == "warn"

    ws_auth = policy.classify_transport_error(RuntimeError("closed"), close_code=1008)
    assert ws_auth.category == "auth" and ws_auth.action == "terminate_call"

    ws_drop = policy.classify_transport_error(RuntimeError("dropped"), close_code=1006)
    assert ws_drop.category == "transport_closed" and ws_drop.action == "retry_or_reconnect"


def test_session_lifecycle_capability_checks_and_errors() -> None:
    async def _run() -> None:
        sess = _DummyRealtimeSession()
        assert sess.state == "idle"

        with pytest.raises(RealtimeSessionClosedError):
            await sess.send(InputAudioAppend(audio=b"\x00\x01"))

        with pytest.raises(RealtimeSessionStateError):
            async for _ in sess.events():
                pass

        client = _DummyRealtimeClient(sess)
        opened = await client.connect(RealtimeSessionConfig(instructions="hi"))
        assert opened.state == "open"
        assert len(sess.sent) == 1

        with pytest.raises(RealtimeUnsupportedOperationError):
            await opened.send(AssistantAudioTruncateInput(item_id="item_1", audio_end_ms=500))

        await opened.send(InputTextMessage(text="hello"))
        assert len(sess.sent) == 2

        events = [ev async for ev in opened.events()]
        assert len(events) == 1
        assert isinstance(events[0], RealtimeSessionEnded)
        assert events[0].clean is True
        assert opened.state == "closed"
        assert sess.closed_calls == 1

        with pytest.raises(RealtimeSessionClosedError):
            await opened.append_audio(b"\x00\x01")

        with pytest.raises(RealtimeSessionStateError):
            await opened.open()

    asyncio.run(_run())


def test_session_transport_close_code_1008_classified_as_auth_and_closes_socket() -> None:
    """Regression test for Bug #7: close_code=1008/4001/4003 must classify as auth/terminate_call
    and MUST close the underlying transport without leaking."""

    async def _run() -> None:
        sess = _DummyRealtimeSession(
            fail_on_recv=_CloseCodeExc("policy violation", code=1008, reason="bad token")
        )
        await sess.open()
        events = [ev async for ev in sess.events()]
        assert len(events) == 2
        assert isinstance(events[0], RealtimeErrorEvent)
        assert events[0].category == "auth"
        assert events[0].action == "terminate_call"
        assert events[0].recoverable is False
        assert isinstance(events[1], RealtimeSessionEnded)
        assert events[1].reason == "error"
        assert events[1].code == 1008
        assert events[1].clean is False
        assert sess.state == "failed"
        assert sess.closed_calls == 1
        # Subsequent close() is idempotent and does not leak or double-close.
        await sess.close()
        assert sess.closed_calls == 1

    asyncio.run(_run())


def test_connect_cancelled_closes_with_cancelled_reason() -> None:
    """Regression test for P2 #6: CancelledError during connect() closes with reason='cancelled'."""

    async def _run() -> None:
        sess = _DummyRealtimeSession(fail_on_send=asyncio.CancelledError())
        client = _DummyRealtimeClient(sess)
        with pytest.raises(asyncio.CancelledError):
            await client.connect(RealtimeSessionConfig(instructions="hi"))
        assert sess.last_close_reason == "cancelled"
        assert sess.closed_calls == 1

    asyncio.run(_run())


def test_session_propagates_cancelled_error_unchanged() -> None:
    async def _run() -> None:
        sess = _DummyRealtimeSession(fail_on_recv=asyncio.CancelledError())
        await sess.open()
        with pytest.raises(asyncio.CancelledError):
            async for _ in sess.events():
                pass
        assert sess.close_reason == "cancelled"

    asyncio.run(_run())


def test_audio_format_helpers() -> None:
    pcm = AudioFormat("pcm16", 16000, 1)
    assert pcm.openai_ga_format() == {"type": "audio/pcm", "rate": 16000}
    assert pcm.openai_beta_format() == "pcm16"
    assert AudioFormat("g711_ulaw", 8000).openai_ga_format() == {"type": "audio/pcmu"}
    assert AudioFormat("g711_alaw", 8000).openai_ga_format() == {"type": "audio/pcma"}


def test_round4_real_websockets_connection_closed_adapter_offline() -> None:
    """Offline simulation of real ``websockets`` ConnectionClosedOK / ConnectionClosedError
    through ``_WebSocketsAdapter`` and ``OpenAIRealtimeSession`` (NO network, NO API key)."""
    websockets_exc = pytest.importorskip("websockets.exceptions")
    websockets_frames = pytest.importorskip("websockets.frames")

    from flops_agent.realtime.client import _WebSocketsAdapter  # pyright: ignore[reportPrivateUsage]

    class _FakeWSConn:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc
            self.close_calls = 0
            self.close_code: Optional[int] = None
            self.close_reason: str = ""

        async def send(self, data: str) -> None:
            return None

        async def recv(self) -> str:
            raise self._exc

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.close_calls += 1
            self.close_code = code
            self.close_reason = reason

    class _AdapterTransport:
        def __init__(self, conn: _FakeWSConn) -> None:
            self._conn = conn

        async def connect(
            self,
            url: str,
            *,
            headers: Mapping[str, str],
            subprotocols: object = (),
            timeout: float = 30.0,
        ) -> _WebSocketsAdapter:
            return _WebSocketsAdapter(self._conn)

    async def _run() -> None:
        # 1. Clean 1000 close -> clean RealtimeSessionEnded, zero error event
        ok_close = websockets_frames.Close(1000, "normal bye")
        conn_ok = _FakeWSConn(websockets_exc.ConnectionClosedOK(ok_close, None))
        sess_ok = await OpenAIRealtimeClient(transport=_AdapterTransport(conn_ok)).connect()  # type: ignore[arg-type]
        evs_ok = [ev async for ev in sess_ok.events()]
        assert len(evs_ok) == 1
        assert isinstance(evs_ok[0], RealtimeSessionEnded)
        assert evs_ok[0].clean is True and evs_ok[0].code == 1000

        # 2. Policy violation 1008 -> auth / terminate_call + socket closed!
        auth_close = websockets_frames.Close(1008, "invalid token")
        conn_auth = _FakeWSConn(websockets_exc.ConnectionClosedError(auth_close, None))
        sess_auth = await OpenAIRealtimeClient(transport=_AdapterTransport(conn_auth)).connect()  # type: ignore[arg-type]
        evs_auth = [ev async for ev in sess_auth.events()]
        assert isinstance(evs_auth[0], RealtimeErrorEvent)
        assert evs_auth[0].category == "auth" and evs_auth[0].action == "terminate_call"
        assert isinstance(evs_auth[1], RealtimeSessionEnded)
        assert evs_auth[1].code == 1008 and evs_auth[1].clean is False
        assert conn_auth.close_calls == 1

        # 3. Abnormal 1006 -> transport_closed / retry_or_reconnect + socket closed!
        abn_close = websockets_frames.Close(1006, "abnormal")
        conn_abn = _FakeWSConn(websockets_exc.ConnectionClosedError(abn_close, None))
        sess_abn = await OpenAIRealtimeClient(transport=_AdapterTransport(conn_abn)).connect()  # type: ignore[arg-type]
        evs_abn = [ev async for ev in sess_abn.events()]
        assert isinstance(evs_abn[0], RealtimeErrorEvent)
        assert evs_abn[0].category == "transport_closed" and evs_abn[0].action == "retry_or_reconnect"
        assert isinstance(evs_abn[1], RealtimeSessionEnded)
        assert evs_abn[1].code == 1006 and evs_abn[1].clean is False
        assert conn_abn.close_calls == 1

    asyncio.run(_run())


def test_round5_p1_2_websockets_client_close_1000_without_peer_ack_vs_real_failures() -> None:
    """Regression test for Round-5 P1 #2: in websockets >= 13.1, when the client initiates a
    clean close(1000/1001) and the peer drops TCP without echoing a Close frame, websockets
    raises ``ConnectionClosedError(rcvd=None, sent=Close(1000, ...))`` and exposes
    ``conn.close_code == 1006``. That MUST be recognized as a clean hangup (NO false 1006
    error or retry_or_reconnect), whereas real network drops (``rcvd=None, sent=None``),
    abnormal local closes (``sent=Close(1011)``), and peer errors (``rcvd=Close(1008)``)
    MUST NEVER be swallowed."""
    websockets_exc = pytest.importorskip("websockets.exceptions")
    websockets_frames = pytest.importorskip("websockets.frames")

    from flops_agent import InMemoryDatabase, RealtimeSessionBridge, Session
    from flops_agent.realtime import SessionWriteBackEvent
    from flops_agent.realtime.client import _WebSocketsAdapter  # pyright: ignore[reportPrivateUsage]

    class _RealisticWS13Conn:
        """Simulates websockets 13.1 connection behavior (including Protocol.close_code == 1006
        whenever ``close_rcvd is None``)."""

        def __init__(
            self,
            *,
            initial_frames: Sequence[str] = (),
            recv_exc: Optional[BaseException] = None,
            drop_tcp_without_peer_ack_on_close: bool = False,
        ) -> None:
            self._q: asyncio.Queue[object] = asyncio.Queue()
            for f in initial_frames:
                self._q.put_nowait(f)
            if recv_exc is not None:
                self._q.put_nowait(recv_exc)
            self._drop_on_close = drop_tcp_without_peer_ack_on_close
            self.close_calls = 0
            self.close_code: Optional[int] = None
            self.close_reason: str = ""

        async def send(self, data: str) -> None:
            return None

        async def recv(self) -> str:
            item = await self._q.get()
            if isinstance(item, BaseException):
                raise item
            return str(item)

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.close_calls += 1
            if self._drop_on_close:
                # Realistic websockets 13.1 behavior: peer dropped TCP before echoing Close!
                # Protocol.close_code returns 1006 (ABNORMAL_CLOSURE) because close_rcvd is None,
                # and recv() raises ConnectionClosedError(rcvd=None, sent=Close(code, reason)).
                self.close_code = 1006
                self.close_reason = ""
                sent_frame = websockets_frames.Close(code, reason)
                self._q.put_nowait(websockets_exc.ConnectionClosedError(None, sent_frame))
            else:
                self.close_code = code
                self.close_reason = reason

    class _RealisticTransport:
        def __init__(self, conn: _RealisticWS13Conn) -> None:
            self._conn = conn

        async def connect(
            self,
            url: str,
            *,
            headers: Mapping[str, str],
            subprotocols: object = (),
            timeout: float = 30.0,
        ) -> _WebSocketsAdapter:
            return _WebSocketsAdapter(self._conn)

    async def _run() -> None:
        # Case 1: Active session.close(code=1000) -> peer drops TCP without echoing Close
        # (rcvd=None, sent=Close(1000), conn.close_code=1006) -> CLEAN hangup, NO 1006/reconnect!
        conn1 = _RealisticWS13Conn(drop_tcp_without_peer_ack_on_close=True)
        sess1 = await OpenAIRealtimeClient(transport=_RealisticTransport(conn1)).connect()  # type: ignore[arg-type]
        evs1: List[RealtimeOutputEvent] = []

        async def _consume1() -> None:
            async for ev in sess1.events():
                evs1.append(ev)

        t1 = asyncio.create_task(_consume1())
        await asyncio.sleep(0)
        await sess1.close(reason="call_ended", code=1000, detail="user_hung_up")
        await t1

        assert not any(isinstance(e, RealtimeErrorEvent) for e in evs1)
        assert len(evs1) == 1 and isinstance(evs1[0], RealtimeSessionEnded)
        assert evs1[0].clean is True
        assert evs1[0].code == 1000
        assert evs1[0].reason == "call_ended"
        assert sess1.state == "closed"

        # Case 2: End-to-end RealtimeSessionBridge.end_call() under the same peer TCP drop ->
        # clean hangup, zero false errors, pending assistant turn flushed cleanly!
        import json as _json

        conn2 = _RealisticWS13Conn(
            initial_frames=[
                _json.dumps({"type": "response.created", "response": {"id": "r1"}}),
                _json.dumps({
                    "type": "response.output_audio_transcript.delta",
                    "response_id": "r1",
                    "item_id": "a1",
                    "delta": "Good bye",
                }),
            ],
            drop_tcp_without_peer_ack_on_close=True,
        )
        db2 = InMemoryDatabase()
        db2.create_session("s_ws13")
        session2 = Session("s_ws13")
        bridge2 = RealtimeSessionBridge(
            client=OpenAIRealtimeClient(transport=_RealisticTransport(conn2)),  # type: ignore[arg-type]
            session_id="s_ws13",
            call_id="c_ws13",
        )
        await bridge2.start()

        delta_seen2 = asyncio.Event()
        errors2: List[RealtimeErrorEvent] = []
        ended2: List[RealtimeSessionEnded] = []

        async def _consume2() -> None:
            async for ev in bridge2.events():
                if getattr(ev, "kind", "") == "assistant_transcript.delta":
                    delta_seen2.set()
                elif isinstance(ev, RealtimeErrorEvent):
                    errors2.append(ev)
                elif isinstance(ev, RealtimeSessionEnded):
                    ended2.append(ev)
                elif isinstance(ev, SessionWriteBackEvent):
                    db2.append_messages(session2.session_id, [dict(m) for m in ev.messages])

        t2 = asyncio.create_task(_consume2())
        await asyncio.wait_for(delta_seen2.wait(), timeout=1.0)
        summary2 = await bridge2.end_call(reason="call_ended", code=1000)
        for wb in summary2.final_write_backs:
            db2.append_messages(session2.session_id, [dict(m) for m in wb.messages])
        await t2

        assert errors2 == []
        assert len(ended2) == 1 and ended2[0].clean is True and ended2[0].code == 1000
        assert [m["content"] for m in db2.load_messages("s_ws13")] == ["Good bye"]

        # Case 3: Real network drop while open (rcvd=None, sent=None, conn.close_code=1006) ->
        # MUST NOT be swallowed! Emits 1006 transport_closed + retry_or_reconnect!
        conn3 = _RealisticWS13Conn(recv_exc=websockets_exc.ConnectionClosedError(None, None))
        conn3.close_code = 1006
        sess3 = await OpenAIRealtimeClient(transport=_RealisticTransport(conn3)).connect()  # type: ignore[arg-type]
        evs3 = [ev async for ev in sess3.events()]
        assert isinstance(evs3[0], RealtimeErrorEvent)
        assert evs3[0].category == "transport_closed" and evs3[0].action == "retry_or_reconnect"
        assert isinstance(evs3[1], RealtimeSessionEnded)
        assert evs3[1].code == 1006 and evs3[1].clean is False
        assert sess3.state == "failed"

        # Case 4: Abnormal local close code 1011 without peer ack (rcvd=None, sent=Close(1011)) ->
        # MUST NOT be treated as clean hangup!
        conn4 = _RealisticWS13Conn(
            recv_exc=websockets_exc.ConnectionClosedError(None, websockets_frames.Close(1011, "internal_err"))
        )
        conn4.close_code = 1006
        sess4 = await OpenAIRealtimeClient(transport=_RealisticTransport(conn4)).connect()  # type: ignore[arg-type]
        evs4 = [ev async for ev in sess4.events()]
        assert isinstance(evs4[0], RealtimeErrorEvent)
        assert isinstance(evs4[1], RealtimeSessionEnded) and evs4[1].clean is False
        assert sess4.state == "failed"

        # Case 5: Peer sent error close 1008 EVEN when client sent Close(1000) ->
        # MUST NOT be swallowed! Classified as auth / terminate_call!
        conn5 = _RealisticWS13Conn(
            recv_exc=websockets_exc.ConnectionClosedError(
                websockets_frames.Close(1008, "key revoked"),
                websockets_frames.Close(1000, "call_ended"),
                rcvd_then_sent=True,
            )
        )
        conn5.close_code = 1008
        sess5 = await OpenAIRealtimeClient(transport=_RealisticTransport(conn5)).connect()  # type: ignore[arg-type]
        evs5 = [ev async for ev in sess5.events()]
        assert isinstance(evs5[0], RealtimeErrorEvent)
        assert evs5[0].category == "auth" and evs5[0].action == "terminate_call"
        assert isinstance(evs5[1], RealtimeSessionEnded)
        assert evs5[1].code == 1008 and evs5[1].clean is False
        assert sess5.state == "failed"

    asyncio.run(_run())
