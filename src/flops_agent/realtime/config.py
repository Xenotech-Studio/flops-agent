"""Configuration, capability descriptors, tool conversion, and error/interruption policies
for realtime model sessions.

These types define the provider-neutral contract for configuring bidirectional
realtime sessions (OpenAI Realtime, Qwen Omni Realtime, and custom adapters).
The framework does not discover credentials, choose media topology, or own
product-level session routing; callers supply explicit configuration and hooks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, cast

from flops_agent.tools.schema import normalize_tools

AudioEncoding = Literal["pcm16", "pcm24", "g711_ulaw", "g711_alaw"]
OutputModality = Literal["text", "audio"]
TurnDetectionMode = Literal["server_vad", "semantic_vad", "none"]
HistoryInjectionStrategy = Literal["conversation_items", "instructions_context"]

RealtimeErrorCategory = Literal[
    "auth",
    "rate_limit",
    "invalid_request",
    "unsupported_operation",
    "cancel_no_active_response",
    "transcription_failed",
    "transport_closed",
    "transport_error",
    "protocol_error",
    "provider_internal",
    "session_expired",
    "unknown",
]

RealtimeErrorAction = Literal[
    "ignore",
    "warn",
    "retry_or_reconnect",
    "fallback_text_chat",
    "terminate_call",
]


def _default_parameters_schema() -> Dict[str, Any]:
    return {"type": "object", "properties": {}, "required": []}


def _empty_dict() -> Dict[str, Any]:
    return {}


@dataclass(frozen=True)
class AudioFormat:
    """Wire audio format descriptor for realtime input or output streams."""

    encoding: AudioEncoding = "pcm16"
    sample_rate: int = 24000
    channels: int = 1

    def openai_ga_format(self) -> Dict[str, Any]:
        """Map to OpenAI Realtime GA ``audio.*.format`` object."""
        if self.encoding == "g711_ulaw":
            return {"type": "audio/pcmu"}
        if self.encoding == "g711_alaw":
            return {"type": "audio/pcma"}
        return {"type": "audio/pcm", "rate": self.sample_rate}

    def openai_beta_format(self) -> str:
        """Map to OpenAI Realtime Beta / DashScope flat audio format string."""
        if self.encoding in ("pcm16", "pcm24", "g711_ulaw", "g711_alaw"):
            return self.encoding
        return "pcm16"


@dataclass(frozen=True)
class TranscriptionConfig:
    """User speech-to-text transcription settings for a realtime session."""

    enabled: bool = True
    model: Optional[str] = None
    language: Optional[str] = None
    prompt: Optional[str] = None


@dataclass(frozen=True)
class TurnDetectionConfig:
    """Server-side voice activity / turn-boundary detection configuration."""

    mode: TurnDetectionMode = "server_vad"
    threshold: Optional[float] = None
    prefix_padding_ms: Optional[int] = None
    silence_duration_ms: Optional[int] = None
    create_response: bool = True
    interrupt_response: bool = True
    eagerness: Optional[Literal["low", "medium", "high", "auto"]] = None


@dataclass(frozen=True)
class RealtimeToolDefinition:
    """Provider-neutral function tool declaration for realtime sessions.

    OpenAI Realtime uses flat top-level fields (:meth:`to_realtime_schema`),
    while several DashScope Qwen-Omni Realtime specifications use Chat-style
    nested ``{"type": "function", "function": {...}}`` (:meth:`to_nested_schema`).
    """

    name: str
    description: str = ""
    parameters: Dict[str, Any] = field(default_factory=_default_parameters_schema)

    def to_realtime_schema(self) -> Dict[str, Any]:
        """Serialize into the flat realtime function-tool JSON schema."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.parameters),
        }

    def to_nested_schema(self) -> Dict[str, Any]:
        """Serialize into the nested Chat/DashScope function-tool JSON schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


def tool_definitions_from_schemas(tools: Sequence[Any]) -> Tuple[RealtimeToolDefinition, ...]:
    """Convert framework ``tools`` (callables, Chat Completions schemas, or flat
    realtime tool dicts) into :class:`RealtimeToolDefinition` tuples.

    Products choose which subset of tools to expose during a realtime call;
    this helper performs only schema normalization.
    """
    out: List[RealtimeToolDefinition] = []
    chat_like: List[Any] = []
    for item in tools:
        if isinstance(item, RealtimeToolDefinition):
            out.append(item)
            continue
        if isinstance(item, Mapping):
            mapping = cast(Mapping[str, Any], item)
            if mapping.get("type") == "function" and isinstance(mapping.get("name"), str) and "function" not in mapping:
                params = mapping.get("parameters")
                out.append(
                    RealtimeToolDefinition(
                        name=str(mapping["name"]),
                        description=str(mapping.get("description") or ""),
                        parameters=dict(cast(Mapping[str, Any], params))
                        if isinstance(params, Mapping)
                        else _default_parameters_schema(),
                    )
                )
                continue
        chat_like.append(item)

    if chat_like:
        schemas, _ = normalize_tools(chat_like)
        for schema in schemas:
            fn_raw = schema.get("function")
            fn = cast(Mapping[str, Any], fn_raw) if isinstance(fn_raw, Mapping) else schema
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            params = fn.get("parameters")
            out.append(
                RealtimeToolDefinition(
                    name=name,
                    description=str(fn.get("description") or ""),
                    parameters=dict(cast(Mapping[str, Any], params))
                    if isinstance(params, Mapping)
                    else _default_parameters_schema(),
                )
            )
    return tuple(out)


@dataclass(frozen=True)
class RealtimeSessionConfig:
    """Provider-neutral configuration applied to a realtime session.

    ``tools`` semantics:
    - ``None`` (default): omit ``tools`` from ``session.update`` (keep current tools).
    - ``()`` (empty tuple): explicitly send ``"tools": []`` to clear registered tools.
    - non-empty tuple: register the given tools and ``tool_choice``.
    """

    instructions: str = ""
    voice: Optional[str] = None
    output_modalities: Tuple[OutputModality, ...] = ("audio",)
    input_audio_format: AudioFormat = field(default_factory=AudioFormat)
    output_audio_format: AudioFormat = field(default_factory=AudioFormat)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    turn_detection: Optional[TurnDetectionConfig] = field(default_factory=TurnDetectionConfig)
    tools: Optional[Tuple[RealtimeToolDefinition, ...]] = None
    tool_choice: Any = "auto"
    max_output_tokens: Optional[int | Literal["inf"]] = None
    temperature: Optional[float] = None
    extra_session_fields: Dict[str, Any] = field(default_factory=_empty_dict)


@dataclass(frozen=True)
class RealtimeCapabilities:
    """Declared protocol capabilities of a realtime adapter/model.

    Adapters must set flags conservatively based on documented/verified protocol
    behavior. Unsupported operations are surfaced explicitly rather than
    silently emulated as lossless.
    """

    provider: str
    protocol_mode: str
    supports_audio_input: bool = True
    supports_audio_output: bool = True
    supports_image_input: bool = False
    #: Whether historical ``conversation.item.create`` messages accept inline ``input_image`` blocks.
    supports_history_image_item_create: bool = False
    supports_text_input: bool = True
    supports_tool_calling: bool = True
    supports_conversation_item_create: bool = True
    supports_assistant_text_item_create: bool = True
    supports_function_call_item_create: bool = True
    supports_function_call_output_item_create: bool = True
    #: Realtime APIs do not support losslessly restoring assistant raw audio from text transcripts.
    supports_assistant_audio_replay: bool = False
    #: Persisted text/transcript history cannot restore original user speech waveforms.
    supports_user_audio_replay_from_text_history: bool = False
    supports_response_cancel: bool = True
    supports_item_truncate: bool = True
    supports_output_audio_clear: bool = False
    supports_simultaneous_text_and_audio_modality: bool = False
    preferred_history_injection: HistoryInjectionStrategy = "conversation_items"
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ErrorClassification:
    """Outcome of :meth:`RealtimeErrorPolicy.classify`."""

    category: RealtimeErrorCategory
    recoverable: bool
    action: RealtimeErrorAction


@dataclass(frozen=True)
class RealtimeErrorPolicy:
    """Provider-neutral error classification and recovery recommendation.

    The framework classifies protocol/transport errors and recommends an action;
    the product layer decides whether to reconnect, downgrade to text chat, or
    surface a termination banner.
    """

    benign_cancel_codes: Tuple[str, ...] = (
        "response_cancel_not_active",
        "invalid_request_error.no_active_response",
    )
    auth_codes: Tuple[str, ...] = (
        "invalid_api_key",
        "authentication_error",
        "unauthorized",
        "invalid_auth",
        "InvalidApiKey",
    )
    rate_limit_codes: Tuple[str, ...] = (
        "rate_limit_exceeded",
        "Throttling",
        "Throttling.RateQuota",
    )
    session_expired_codes: Tuple[str, ...] = (
        "session_expired",
        "session_timeout",
        "max_session_duration_exceeded",
    )
    unsupported_codes: Tuple[str, ...] = (
        "unsupported_operation",
        "unsupported_event",
        "invalid_event_type",
        "unknown_event",
    )

    def classify_provider_error(
        self,
        *,
        code: Optional[str] = None,
        message: str = "",
        error_type: Optional[str] = None,
    ) -> ErrorClassification:
        """Classify a provider ``error`` frame into category, recoverability, and action."""
        code_norm = (code or "").strip()
        msg_lower = (message or "").lower()
        type_lower = (error_type or "").lower()

        if code_norm in self.benign_cancel_codes or (
            "no active response" in msg_lower and "cancel" in msg_lower
        ):
            return ErrorClassification("cancel_no_active_response", True, "ignore")

        if code_norm in self.auth_codes or "authentication" in type_lower or "unauthorized" in msg_lower or "invalid api key" in msg_lower:
            return ErrorClassification("auth", False, "terminate_call")

        if code_norm in self.session_expired_codes or "session expired" in msg_lower or "maximum duration" in msg_lower:
            return ErrorClassification("session_expired", False, "retry_or_reconnect")

        if code_norm in self.rate_limit_codes or "rate limit" in msg_lower or "throttl" in msg_lower:
            return ErrorClassification("rate_limit", True, "warn")

        if code_norm in self.unsupported_codes or "not supported" in msg_lower or "unsupported" in msg_lower:
            return ErrorClassification("unsupported_operation", True, "warn")

        if "audio_end_ms" in msg_lower or "truncate" in msg_lower:
            return ErrorClassification("invalid_request", True, "warn")

        if "server_error" in type_lower or "internal" in msg_lower:
            return ErrorClassification("provider_internal", True, "retry_or_reconnect")

        if "invalid_request" in type_lower or "invalid" in code_norm.lower():
            return ErrorClassification("invalid_request", True, "warn")

        return ErrorClassification("unknown", True, "warn")

    def classify_transport_error(
        self,
        exc: BaseException,
        *,
        close_code: Optional[int] = None,
    ) -> ErrorClassification:
        """Classify a transport/socket error or abnormal close code."""
        if close_code in (1008, 4001, 4003):
            return ErrorClassification("auth", False, "terminate_call")
        if close_code in (1000, 1001):
            return ErrorClassification("transport_closed", False, "terminate_call")
        if close_code is not None and close_code >= 1002:
            return ErrorClassification("transport_closed", False, "retry_or_reconnect")
        msg = str(exc).lower()
        if "401" in msg or "403" in msg or "unauthorized" in msg:
            return ErrorClassification("auth", False, "terminate_call")
        return ErrorClassification("transport_error", False, "retry_or_reconnect")


@dataclass(frozen=True)
class InterruptionPolicy:
    """Policy governing barge-in cancellation, truncation, and end-of-call cleanup."""

    #: Cancel the active model response automatically when user speech starts.
    cancel_active_response_on_user_speech: bool = True
    #: Send ``conversation.item.truncate`` when ``audio_end_ms`` is known and provider supports it.
    truncate_assistant_audio_on_interrupt: bool = True
    #: Send ``output_audio_buffer.clear`` when provider supports it (typically WebRTC-backed sessions).
    clear_output_audio_buffer_on_interrupt: bool = False
    #: Record explicit interrupted/truncated fidelity metadata on partial assistant transcripts.
    mark_interrupted_transcript_fidelity: bool = True
    #: On call end, emit synthetic aborted ``role="tool"`` write-back records for unanswered tool calls
    #: so resuming normal text chat against the same Session does not fail tool-call pairing validation.
    synthesize_aborted_tool_results_on_call_end: bool = True
    #: Automatically request a new model response once all pending tool calls for a response have results.
    auto_respond_when_all_tools_done: bool = True
    #: How user audio turns are written back when async ASR finishes after assistant output.
    #: ``"anchor_and_replace"`` emits an empty user placeholder on audio commit and replaces it on ASR completion
    #: to preserve strict causal ordering; ``"arrival_order"`` emits only once transcript arrives.
    write_back_mode: Literal["anchor_and_replace", "arrival_order"] = "anchor_and_replace"


__all__ = [
    "AudioEncoding",
    "OutputModality",
    "TurnDetectionMode",
    "HistoryInjectionStrategy",
    "RealtimeErrorCategory",
    "RealtimeErrorAction",
    "AudioFormat",
    "TranscriptionConfig",
    "TurnDetectionConfig",
    "RealtimeToolDefinition",
    "tool_definitions_from_schemas",
    "RealtimeSessionConfig",
    "RealtimeCapabilities",
    "ErrorClassification",
    "RealtimeErrorPolicy",
    "InterruptionPolicy",
]
