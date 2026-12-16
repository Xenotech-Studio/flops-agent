"""Batteries included: ready-to-use seam implementations with optional dependencies."""
from __future__ import annotations

from .openai import OpenAIStreamClient
from .openai_realtime import (
    DEFAULT_OPENAI_REALTIME_URL,
    OpenAIRealtimeAPIMode,
    OpenAIRealtimeClient,
    OpenAIRealtimeSession,
    openai_realtime_capabilities,
)
from .qwen_omni_realtime import (
    DEFAULT_QWEN_OMNI_REALTIME_URL,
    QwenOmniRealtimeClient,
    QwenOmniRealtimeSession,
    QwenSessionSchemaMode,
    qwen_omni_realtime_capabilities,
)

__all__ = [
    "OpenAIStreamClient",
    "DEFAULT_OPENAI_REALTIME_URL",
    "OpenAIRealtimeAPIMode",
    "OpenAIRealtimeClient",
    "OpenAIRealtimeSession",
    "openai_realtime_capabilities",
    "DEFAULT_QWEN_OMNI_REALTIME_URL",
    "QwenSessionSchemaMode",
    "QwenOmniRealtimeClient",
    "QwenOmniRealtimeSession",
    "qwen_omni_realtime_capabilities",
]
