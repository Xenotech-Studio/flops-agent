"""Realtime model client seam for the framework.

Counterpart to :mod:`flops_agent.seams.llm_client`. While ``LLMStreamClient``
represents one-shot turn-based streaming completions, ``RealtimeClient`` and
``RealtimeSession`` represent persistent bidirectional realtime model sessions.
"""
from __future__ import annotations

from flops_agent.realtime.client import (
    RealtimeClient,
    RealtimeError,
    RealtimeSession,
    RealtimeSessionClosedError,
    RealtimeSessionState,
    RealtimeSessionStateError,
    RealtimeTransportFactory,
    RealtimeUnsupportedOperationError,
    RealtimeWebSocket,
    WebSocketsTransportFactory,
)

__all__ = [
    "RealtimeClient",
    "RealtimeSession",
    "RealtimeSessionState",
    "RealtimeError",
    "RealtimeSessionStateError",
    "RealtimeSessionClosedError",
    "RealtimeUnsupportedOperationError",
    "RealtimeWebSocket",
    "RealtimeTransportFactory",
    "WebSocketsTransportFactory",
]
