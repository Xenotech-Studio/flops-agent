"""Strongly-typed bidirectional input and output event vocabulary for realtime models.

All events are immutable dataclasses discriminated by a literal ``kind`` field.
Adapters translate between these provider-neutral events and provider wire
frames (OpenAI Realtime GA/Beta, Qwen Omni Realtime, or custom transports).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple, TypeAlias

from flops_agent.entities.contracts import JSONMapping, ToolCall
from flops_agent.realtime.config import (
    AudioFormat,
    OutputModality,
    RealtimeCapabilities,
    RealtimeErrorAction,
    RealtimeErrorCategory,
    RealtimeSessionConfig,
)
from flops_agent.realtime.history import (
    HistoryReplayReport,
    RealtimeHistoryItem,
    WriteBackFidelity,
    tool_call_from_realtime,
)

RealtimeCloseReason = Literal[
    "client_close",
    "call_ended",
    "server_close",
    "session_expired",
    "error",
    "cancelled",
]

TranscriptFidelity = Literal["provider_asr", "client_text"]

SessionWriteBackRecordKind = Literal[
    "user_audio_placeholder",
    "user_transcript",
    "user_transcript_failed",
    "user_image_placeholder",
    "assistant_transcript",
    "assistant_text",
    "interrupted_assistant_transcript",
    "tool_exchange",
    "assistant_tool_calls",
    "tool_result",
    "aborted_tool_result",
]

SessionWriteBackOperation = Literal["append", "replace"]


# ──────────────────────────────────────────────────────────────────────────────
#  Client -> Realtime Session (Input Events)
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SessionUpdateInput:
    """Update live session configuration (instructions, voice, VAD, tools, formats)."""

    config: RealtimeSessionConfig
    event_id: Optional[str] = None
    kind: Literal["session.update"] = "session.update"


@dataclass(frozen=True)
class InputAudioAppend:
    """Append raw audio bytes to the provider input audio buffer."""

    audio: bytes
    format: Optional[AudioFormat] = None
    event_id: Optional[str] = None
    kind: Literal["input_audio.append"] = "input_audio.append"


@dataclass(frozen=True)
class InputAudioCommit:
    """Commit the current input audio buffer as a user conversation item."""

    event_id: Optional[str] = None
    kind: Literal["input_audio.commit"] = "input_audio.commit"


@dataclass(frozen=True)
class InputAudioClear:
    """Discard un-committed bytes in the input audio buffer."""

    event_id: Optional[str] = None
    kind: Literal["input_audio.clear"] = "input_audio.clear"


@dataclass(frozen=True)
class InputImageAppend:
    """Send an image/video frame (raw bytes) into a multimodal realtime session."""

    image: bytes
    mime_type: str = "image/jpeg"
    detail: Literal["auto", "low", "high"] = "auto"
    event_id: Optional[str] = None
    kind: Literal["input_image.append"] = "input_image.append"


@dataclass(frozen=True)
class InputTextMessage:
    """Inject a live text message (user or system) during an active realtime session."""

    text: str
    role: Literal["user", "system"] = "user"
    item_id: Optional[str] = None
    trigger_response: bool = False
    event_id: Optional[str] = None
    kind: Literal["input_text.message"] = "input_text.message"


@dataclass(frozen=True)
class HistoryItemInject:
    """Inject one historical item (message, function_call, or function_call_output)."""

    item: RealtimeHistoryItem
    previous_item_id: Optional[str] = None
    event_id: Optional[str] = None
    kind: Literal["history.item_inject"] = "history.item_inject"


@dataclass(frozen=True)
class ToolResultInput:
    """Return the execution output of a live tool call back to the realtime model."""

    call_id: str
    output: str
    ok: bool = True
    tool_name: Optional[str] = None
    item_id: Optional[str] = None
    trigger_response: bool = False
    event_id: Optional[str] = None
    kind: Literal["tool.result"] = "tool.result"


@dataclass(frozen=True)
class ResponseCreateInput:
    """Explicitly trigger model response generation."""

    instructions: Optional[str] = None
    modalities: Optional[Tuple[OutputModality, ...]] = None
    metadata: Optional[JSONMapping] = None
    event_id: Optional[str] = None
    kind: Literal["response.create"] = "response.create"


@dataclass(frozen=True)
class ResponseCancelInput:
    """Cancel an in-progress model response (barge-in / user interrupt)."""

    response_id: Optional[str] = None
    reason: str = "user_interrupt"
    event_id: Optional[str] = None
    kind: Literal["response.cancel"] = "response.cancel"


@dataclass(frozen=True)
class AssistantAudioTruncateInput:
    """Truncate a previous assistant audio item to the duration actually heard by the user."""

    item_id: str
    audio_end_ms: int
    content_index: int = 0
    event_id: Optional[str] = None
    kind: Literal["assistant_audio.truncate"] = "assistant_audio.truncate"


@dataclass(frozen=True)
class OutputAudioClearInput:
    """Clear provider-buffered output audio (applicable to WebRTC/server-buffered transports)."""

    event_id: Optional[str] = None
    kind: Literal["output_audio.clear"] = "output_audio.clear"


@dataclass(frozen=True)
class ProviderRawInput:
    """Escape hatch for sending a provider-specific client JSON frame."""

    event_type: str
    payload: JSONMapping
    kind: Literal["provider.raw_input"] = "provider.raw_input"


RealtimeInputEvent: TypeAlias = (
    SessionUpdateInput
    | InputAudioAppend
    | InputAudioCommit
    | InputAudioClear
    | InputImageAppend
    | InputTextMessage
    | HistoryItemInject
    | ToolResultInput
    | ResponseCreateInput
    | ResponseCancelInput
    | AssistantAudioTruncateInput
    | OutputAudioClearInput
    | ProviderRawInput
)


# ──────────────────────────────────────────────────────────────────────────────
#  Realtime Session -> Product / Bridge (Output Events)
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RealtimeSessionStarted:
    """Provider acknowledged session creation."""

    provider: str
    model: str
    session_id: Optional[str] = None
    capabilities: Optional[RealtimeCapabilities] = None
    raw_session: Optional[JSONMapping] = None
    kind: Literal["session.started"] = "session.started"


@dataclass(frozen=True)
class RealtimeSessionUpdated:
    """Provider acknowledged a ``session.update`` configuration change."""

    session_id: Optional[str] = None
    raw_session: Optional[JSONMapping] = None
    kind: Literal["session.updated"] = "session.updated"


@dataclass(frozen=True)
class RealtimeSessionEnded:
    """Terminal lifecycle event emitted once when a realtime session closes."""

    reason: RealtimeCloseReason
    code: Optional[int] = None
    detail: str = ""
    clean: bool = True
    kind: Literal["session.ended"] = "session.ended"


@dataclass(frozen=True)
class UserSpeechStarted:
    """VAD detected start of user speech."""

    item_id: Optional[str] = None
    audio_start_ms: Optional[int] = None
    kind: Literal["user_speech.started"] = "user_speech.started"


@dataclass(frozen=True)
class UserSpeechStopped:
    """VAD detected end of user speech."""

    item_id: Optional[str] = None
    audio_end_ms: Optional[int] = None
    kind: Literal["user_speech.stopped"] = "user_speech.stopped"


@dataclass(frozen=True)
class InputAudioCommitted:
    """Provider committed user audio into a conversation item (establishes causal order)."""

    item_id: Optional[str] = None
    previous_item_id: Optional[str] = None
    kind: Literal["input_audio.committed"] = "input_audio.committed"


@dataclass(frozen=True)
class UserTranscriptDelta:
    """Incremental ASR transcript chunk for a user speech item."""

    delta: str
    item_id: Optional[str] = None
    content_index: int = 0
    kind: Literal["user_transcript.delta"] = "user_transcript.delta"


@dataclass(frozen=True)
class UserTranscriptDone:
    """Finalized ASR transcript for a user speech item (may arrive out-of-order after reply)."""

    transcript: str
    item_id: Optional[str] = None
    content_index: int = 0
    fidelity: TranscriptFidelity = "provider_asr"
    kind: Literal["user_transcript.done"] = "user_transcript.done"


@dataclass(frozen=True)
class UserTranscriptFailed:
    """Provider ASR failed for a committed user audio item."""

    item_id: Optional[str] = None
    error_message: str = ""
    error_code: Optional[str] = None
    kind: Literal["user_transcript.failed"] = "user_transcript.failed"


@dataclass(frozen=True)
class ResponseStarted:
    """Model started generating a new response."""

    response_id: str
    kind: Literal["response.started"] = "response.started"


@dataclass(frozen=True)
class AssistantAudioDelta:
    """Incremental synthesized audio bytes from the assistant."""

    audio: bytes
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: int = 0
    format: Optional[AudioFormat] = None
    kind: Literal["assistant_audio.delta"] = "assistant_audio.delta"


@dataclass(frozen=True)
class AssistantAudioDone:
    """Assistant finished streaming audio for one content part."""

    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: int = 0
    kind: Literal["assistant_audio.done"] = "assistant_audio.done"


@dataclass(frozen=True)
class AssistantTranscriptDelta:
    """Incremental transcript chunk of assistant speech (represents server-generated speech)."""

    delta: str
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: int = 0
    kind: Literal["assistant_transcript.delta"] = "assistant_transcript.delta"


@dataclass(frozen=True)
class AssistantTranscriptDone:
    """Completed server-side transcript of assistant speech."""

    transcript: str
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: int = 0
    kind: Literal["assistant_transcript.done"] = "assistant_transcript.done"


@dataclass(frozen=True)
class AssistantTextDelta:
    """Incremental text chunk for text-modality assistant output."""

    delta: str
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: int = 0
    kind: Literal["assistant_text.delta"] = "assistant_text.delta"


@dataclass(frozen=True)
class AssistantTextDone:
    """Completed text-modality assistant output."""

    text: str
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: int = 0
    kind: Literal["assistant_text.done"] = "assistant_text.done"


@dataclass(frozen=True)
class ResponseDone:
    """Model response reached terminal status."""

    response_id: Optional[str] = None
    status: Literal["completed", "cancelled", "incomplete", "failed", "in_progress", "unknown"] = "completed"
    status_details: Optional[JSONMapping] = None
    usage: Optional[JSONMapping] = None
    kind: Literal["response.done"] = "response.done"


@dataclass(frozen=True)
class ResponseInterrupted:
    """An active assistant response was interrupted (barge-in or explicit cancel)."""

    response_id: Optional[str] = None
    item_id: Optional[str] = None
    reason: str = "user_interrupt"
    truncated_at_ms: Optional[int] = None
    truncation_supported: bool = True
    kind: Literal["response.interrupted"] = "response.interrupted"


@dataclass(frozen=True)
class ConversationItemTruncated:
    """Provider confirmed server-side truncation of an assistant audio item."""

    item_id: str
    content_index: int = 0
    audio_end_ms: int = 0
    kind: Literal["conversation_item.truncated"] = "conversation_item.truncated"


@dataclass(frozen=True)
class RealtimeToolCallDelta:
    """Incremental JSON argument fragment for a live model tool call."""

    call_id: str
    args_delta: str
    name: Optional[str] = None
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    kind: Literal["tool_call.delta"] = "tool_call.delta"


@dataclass(frozen=True)
class RealtimeToolCallRequested:
    """A live model tool call is assembled and ready for product/executor handling.

    Historical tool calls injected via :class:`HistoryItemInject` MUST NEVER emit
    this event.
    """

    call_id: str
    name: str
    arguments: str
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    kind: Literal["tool_call.requested"] = "tool_call.requested"

    def to_tool_call(self) -> ToolCall:
        """Convert into the framework's standard :class:`~flops_agent.ToolCall`."""
        return tool_call_from_realtime(self.call_id, self.name, self.arguments)


@dataclass(frozen=True)
class RealtimeToolResultRecorded:
    """Tool execution output was submitted back into the realtime session."""

    call_id: str
    tool_name: str
    output: str
    ok: bool = True
    kind: Literal["tool_result.recorded"] = "tool_result.recorded"


@dataclass(frozen=True)
class HistorySeedApplied:
    """Report emitted once initial session history seeding completes."""

    report: HistoryReplayReport
    kind: Literal["history.seed_applied"] = "history.seed_applied"


@dataclass(frozen=True)
class SessionWriteBackEvent:
    """Product-layer persistence seam: structured message delta to write into the
    existing ``Session`` / ``Database``.

    The framework NEVER mutates the product database directly. Instead, it emits
    canonical message dicts plus explicit ordering, deduplication, and fidelity
    metadata:
    - ``operation == "append"``: append ``messages`` via ``Database.append_messages``.
    - ``operation == "replace"``: locate the previously written message matching
      ``replaces_external_id`` (or ``replaces_item_id``) and update it in place
      via ``Database.replace_message`` (e.g. when async ASR completes after an
      assistant turn, or when an assistant reply is truncated on barge-in).
    """

    session_id: str
    call_id: str
    record_kind: SessionWriteBackRecordKind
    messages: Tuple[Dict[str, Any], ...]
    fidelity: WriteBackFidelity
    operation: SessionWriteBackOperation = "append"
    idempotency_key: str = ""
    causal_index: int = 0
    item_id: Optional[str] = None
    previous_item_id: Optional[str] = None
    replaces_item_id: Optional[str] = None
    replaces_external_id: Optional[str] = None
    tool_call_id: Optional[str] = None
    interrupted: bool = False
    heard_audio_end_ms: Optional[int] = None
    transcript_may_exceed_heard_audio: bool = False
    kind: Literal["session.write_back"] = "session.write_back"


@dataclass(frozen=True)
class RealtimeErrorEvent:
    """Structured error from the provider or transport with classification and action."""

    message: str
    category: RealtimeErrorCategory
    recoverable: bool
    action: RealtimeErrorAction
    code: Optional[str] = None
    param: Optional[str] = None
    event_id: Optional[str] = None
    raw: Optional[JSONMapping] = None
    exc: Optional[BaseException] = None
    kind: Literal["error"] = "error"


@dataclass(frozen=True)
class ProviderRawOutput:
    """Escape hatch for provider server events without a normalized framework event."""

    event_type: str
    payload: JSONMapping
    kind: Literal["provider.raw_output"] = "provider.raw_output"


RealtimeOutputEvent: TypeAlias = (
    RealtimeSessionStarted
    | RealtimeSessionUpdated
    | RealtimeSessionEnded
    | UserSpeechStarted
    | UserSpeechStopped
    | InputAudioCommitted
    | UserTranscriptDelta
    | UserTranscriptDone
    | UserTranscriptFailed
    | ResponseStarted
    | AssistantAudioDelta
    | AssistantAudioDone
    | AssistantTranscriptDelta
    | AssistantTranscriptDone
    | AssistantTextDelta
    | AssistantTextDone
    | ResponseDone
    | ResponseInterrupted
    | ConversationItemTruncated
    | RealtimeToolCallDelta
    | RealtimeToolCallRequested
    | RealtimeToolResultRecorded
    | HistorySeedApplied
    | SessionWriteBackEvent
    | RealtimeErrorEvent
    | ProviderRawOutput
)


__all__ = [
    "RealtimeCloseReason",
    "TranscriptFidelity",
    "SessionWriteBackRecordKind",
    "SessionWriteBackOperation",
    # Input events
    "SessionUpdateInput",
    "InputAudioAppend",
    "InputAudioCommit",
    "InputAudioClear",
    "InputImageAppend",
    "InputTextMessage",
    "HistoryItemInject",
    "ToolResultInput",
    "ResponseCreateInput",
    "ResponseCancelInput",
    "AssistantAudioTruncateInput",
    "OutputAudioClearInput",
    "ProviderRawInput",
    "RealtimeInputEvent",
    # Output events
    "RealtimeSessionStarted",
    "RealtimeSessionUpdated",
    "RealtimeSessionEnded",
    "UserSpeechStarted",
    "UserSpeechStopped",
    "InputAudioCommitted",
    "UserTranscriptDelta",
    "UserTranscriptDone",
    "UserTranscriptFailed",
    "ResponseStarted",
    "AssistantAudioDelta",
    "AssistantAudioDone",
    "AssistantTranscriptDelta",
    "AssistantTranscriptDone",
    "AssistantTextDelta",
    "AssistantTextDone",
    "ResponseDone",
    "ResponseInterrupted",
    "ConversationItemTruncated",
    "RealtimeToolCallDelta",
    "RealtimeToolCallRequested",
    "RealtimeToolResultRecorded",
    "HistorySeedApplied",
    "SessionWriteBackEvent",
    "RealtimeErrorEvent",
    "ProviderRawOutput",
    "RealtimeOutputEvent",
]
