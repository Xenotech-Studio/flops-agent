"""Offline unit tests for realtime client/session base abstractions, error policies,
and public contract exports (NO network, NO live provider API calls).
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import Any, List, Optional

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


class _DummyRealtimeSession(RealtimeSession):
    def __init__(
        self,
        *,
        scripted_events: Optional[List[RealtimeOutputEvent]] = None,
        fail_on_recv: Optional[BaseException] = None,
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
        self.closed_calls = 0

    @override
    async def _open(self) -> None:
        return None

    @override
    async def _send_event(self, event: RealtimeInputEvent) -> None:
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

        # Unsupported truncate raises explicitly rather than silently dropping.
        with pytest.raises(RealtimeUnsupportedOperationError):
            await opened.send(AssistantAudioTruncateInput(item_id="item_1", audio_end_ms=500))

        await opened.send(InputTextMessage(text="hello"))
        assert len(sess.sent) == 2

        events = [ev async for ev in opened.events()]
        assert len(events) == 1
        assert isinstance(events[0], RealtimeSessionEnded)
        assert events[0].clean is True
        assert opened.state == "closed"

        # Sending after close raises RealtimeSessionClosedError.
        with pytest.raises(RealtimeSessionClosedError):
            await opened.append_audio(b"\x00\x01")

        # Re-opening a closed session is forbidden.
        with pytest.raises(RealtimeSessionStateError):
            await opened.open()

    asyncio.run(_run())


def test_session_transport_failure_emits_error_then_unclean_end() -> None:
    async def _run() -> None:
        sess = _DummyRealtimeSession(fail_on_recv=ConnectionResetError("socket reset"))
        await sess.open()
        events = [ev async for ev in sess.events()]
        assert len(events) == 2
        assert isinstance(events[0], RealtimeErrorEvent)
        assert events[0].category == "transport_error"
        assert events[0].action == "retry_or_reconnect"
        assert isinstance(events[1], RealtimeSessionEnded)
        assert events[1].reason == "error"
        assert events[1].clean is False
        assert sess.state == "failed"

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
