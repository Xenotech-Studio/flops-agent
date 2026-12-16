"""Shared wire helpers for OpenAI-Realtime dialect WebSocket adapters.

Both OpenAI Realtime (GA and Beta) and Alibaba DashScope Qwen-Omni Realtime
speak variations of the same JSON event dialect. This internal module shares
strictly-typed JSON extraction, base64 audio encoding/decoding, server-event
normalization (including GA + Beta event-name aliases), and historical
``call_id`` suppression so seeded historical tool calls are never emitted as
live executable requests.
"""
from __future__ import annotations

import base64
import json
from typing import Any, Dict, List, Literal, Mapping, Optional, Set, cast
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from flops_agent.entities.contracts import JSONMapping
from flops_agent.realtime.config import (
    AudioFormat,
    RealtimeCapabilities,
    RealtimeErrorPolicy,
)
from flops_agent.realtime.events import (
    AssistantAudioDelta,
    AssistantAudioDone,
    AssistantTextDelta,
    AssistantTextDone,
    AssistantTranscriptDelta,
    AssistantTranscriptDone,
    ConversationItemTruncated,
    InputAudioCommitted,
    ProviderRawOutput,
    RealtimeErrorEvent,
    RealtimeOutputEvent,
    RealtimeSessionStarted,
    RealtimeSessionUpdated,
    RealtimeToolCallDelta,
    RealtimeToolCallRequested,
    ResponseDone,
    ResponseStarted,
    UserSpeechStarted,
    UserSpeechStopped,
    UserTranscriptDelta,
    UserTranscriptDone,
    UserTranscriptFailed,
)


def append_query_param(url: str, key: str, value: str) -> str:
    """Return ``url`` with ``key=value`` set (preserving any existing query parameters)."""
    parsed = urlparse(url)
    pairs = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != key]
    pairs.append((key, value))
    return urlunparse(parsed._replace(query=urlencode(pairs)))


def as_dict(value: object) -> Dict[str, Any]:
    return cast(Dict[str, Any], value) if isinstance(value, dict) else {}


def as_str(value: object) -> Optional[str]:
    return value if isinstance(value, str) else None


def as_int(value: object) -> Optional[int]:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def b64_encode(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def b64_decode(data: str) -> bytes:
    if not data:
        return b""
    return base64.b64decode(data)


class OpenAIDialectDecoder:
    """Stateful decoder for OpenAI-Realtime dialect server JSON frames.

    Safety invariants
    -----------------
    1. Tracks ``call_id -> name`` from ``response.output_item.added`` so argument
       deltas and completions carry the tool name; if ``arguments.done`` arrives
       without a known ``name`` (e.g. OpenAI Beta when ``output_item.added`` was
       missed or reordered), holds the arguments until ``response.output_item.done``
       supplies the real ``name`` instead of emitting an empty-name tool call.
    2. NEVER emits :class:`RealtimeToolCallRequested` for ``incomplete``,
       ``cancelled``, ``failed``, or ``in_progress`` ``function_call`` items in
       ``response.output_item.done``.
    3. Preserves raw ``arguments`` verbatim (never fabricates ``"{}"`` from an
       empty string).
    4. Deduplicates by ``call_id`` and suppresses any ``call_id`` present in
       ``seeded_call_ids`` so historical injected tools can NEVER be re-executed.
    """

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        capabilities: RealtimeCapabilities,
        error_policy: RealtimeErrorPolicy,
        output_audio_format: AudioFormat,
    ) -> None:
        self._provider = provider
        self._model = model
        self._capabilities = capabilities
        self._error_policy = error_policy
        self._output_audio_format = output_audio_format
        self._call_names: Dict[str, str] = {}
        self._call_arg_buffers: Dict[str, List[str]] = {}
        self._pending_done_args: Dict[str, str] = {}
        self._emitted_call_ids: Set[str] = set()

    def set_output_audio_format(self, fmt: AudioFormat) -> None:
        self._output_audio_format = fmt

    def decode_frame(
        self,
        raw_text: str,
        *,
        seeded_call_ids: Set[str],
    ) -> List[RealtimeOutputEvent]:
        """Decode one server JSON text frame into zero or more typed output events."""
        try:
            parsed: Any = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return [
                RealtimeErrorEvent(
                    message=f"Malformed JSON frame from {self._provider}: {exc}",
                    category="protocol_error",
                    recoverable=True,
                    action="warn",
                    exc=exc,
                )
            ]
        if not isinstance(parsed, dict):
            return [
                RealtimeErrorEvent(
                    message=f"Expected JSON object frame from {self._provider}, got {type(parsed).__name__}",
                    category="protocol_error",
                    recoverable=True,
                    action="warn",
                )
            ]
        obj = cast(Dict[str, Any], parsed)
        return self.decode_object(obj, seeded_call_ids=seeded_call_ids)

    def decode_object(
        self,
        obj: Dict[str, Any],
        *,
        seeded_call_ids: Set[str],
    ) -> List[RealtimeOutputEvent]:
        ev_type = as_str(obj.get("type")) or ""
        raw_mapping = cast(JSONMapping, obj)

        if ev_type == "session.created":
            sess = as_dict(obj.get("session"))
            return [
                RealtimeSessionStarted(
                    provider=self._provider,
                    model=as_str(sess.get("model")) or self._model,
                    session_id=as_str(sess.get("id")),
                    capabilities=self._capabilities,
                    raw_session=cast(JSONMapping, sess) if sess else None,
                )
            ]

        if ev_type == "session.updated":
            sess = as_dict(obj.get("session"))
            return [
                RealtimeSessionUpdated(
                    session_id=as_str(sess.get("id")),
                    raw_session=cast(JSONMapping, sess) if sess else None,
                )
            ]

        if ev_type == "input_audio_buffer.speech_started":
            return [
                UserSpeechStarted(
                    item_id=as_str(obj.get("item_id")),
                    audio_start_ms=as_int(obj.get("audio_start_ms")),
                )
            ]

        if ev_type == "input_audio_buffer.speech_stopped":
            return [
                UserSpeechStopped(
                    item_id=as_str(obj.get("item_id")),
                    audio_end_ms=as_int(obj.get("audio_end_ms")),
                )
            ]

        if ev_type == "input_audio_buffer.committed":
            return [
                InputAudioCommitted(
                    item_id=as_str(obj.get("item_id")),
                    previous_item_id=as_str(obj.get("previous_item_id")),
                )
            ]

        if ev_type == "conversation.item.input_audio_transcription.delta":
            delta = as_str(obj.get("delta")) or ""
            return [
                UserTranscriptDelta(
                    delta=delta,
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                )
            ]

        if ev_type == "conversation.item.input_audio_transcription.completed":
            transcript = as_str(obj.get("transcript")) or ""
            return [
                UserTranscriptDone(
                    transcript=transcript,
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                    fidelity="provider_asr",
                )
            ]

        if ev_type == "conversation.item.input_audio_transcription.failed":
            err = as_dict(obj.get("error"))
            return [
                UserTranscriptFailed(
                    item_id=as_str(obj.get("item_id")),
                    error_message=as_str(err.get("message")) or "transcription_failed",
                    error_code=as_str(err.get("code")),
                )
            ]

        if ev_type == "response.created":
            resp = as_dict(obj.get("response"))
            resp_id = as_str(resp.get("id")) or as_str(obj.get("response_id")) or ""
            return [ResponseStarted(response_id=resp_id)]

        # Both GA (response.output_audio.*) and Beta/Qwen (response.audio.*) names
        if ev_type in ("response.output_audio.delta", "response.audio.delta"):
            raw_delta = as_str(obj.get("delta")) or ""
            try:
                audio_bytes = b64_decode(raw_delta)
            except Exception as exc:
                return [
                    RealtimeErrorEvent(
                        message=f"Invalid base64 audio delta: {exc}",
                        category="protocol_error",
                        recoverable=True,
                        action="warn",
                        exc=exc,
                    )
                ]
            return [
                AssistantAudioDelta(
                    audio=audio_bytes,
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                    format=self._output_audio_format,
                )
            ]

        if ev_type in ("response.output_audio.done", "response.audio.done"):
            return [
                AssistantAudioDone(
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                )
            ]

        if ev_type in ("response.output_audio_transcript.delta", "response.audio_transcript.delta"):
            return [
                AssistantTranscriptDelta(
                    delta=as_str(obj.get("delta")) or "",
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                )
            ]

        if ev_type in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
            return [
                AssistantTranscriptDone(
                    transcript=as_str(obj.get("transcript")) or "",
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                )
            ]

        if ev_type in ("response.output_text.delta", "response.text.delta"):
            return [
                AssistantTextDelta(
                    delta=as_str(obj.get("delta")) or "",
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                )
            ]

        if ev_type in ("response.output_text.done", "response.text.done"):
            return [
                AssistantTextDone(
                    text=as_str(obj.get("text")) or "",
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                    content_index=as_int(obj.get("content_index")) or 0,
                )
            ]

        if ev_type == "response.output_item.added":
            item = as_dict(obj.get("item"))
            if item.get("type") == "function_call":
                call_id = as_str(item.get("call_id")) or ""
                name = as_str(item.get("name")) or ""
                if call_id and name:
                    self._call_names[call_id] = name
            return [ProviderRawOutput(event_type=ev_type, payload=raw_mapping)]

        if ev_type == "response.function_call_arguments.delta":
            call_id = as_str(obj.get("call_id")) or ""
            if call_id in seeded_call_ids:
                return []
            delta = as_str(obj.get("delta")) or ""
            if call_id:
                self._call_arg_buffers.setdefault(call_id, []).append(delta)
            return [
                RealtimeToolCallDelta(
                    call_id=call_id,
                    args_delta=delta,
                    name=as_str(obj.get("name")) or self._call_names.get(call_id),
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                )
            ]

        if ev_type == "response.function_call_arguments.done":
            call_id = as_str(obj.get("call_id")) or ""
            if not call_id or call_id in seeded_call_ids or call_id in self._emitted_call_ids:
                return []
            name = as_str(obj.get("name")) or self._call_names.get(call_id) or ""
            raw_args = as_str(obj.get("arguments"))
            args = raw_args if raw_args is not None else "".join(self._call_arg_buffers.get(call_id, []))
            if not name:
                # OpenAI Beta's arguments.done omits ``name``; if output_item.added was
                # absent/reordered, wait for output_item.done instead of emitting name="".
                self._pending_done_args[call_id] = args
                return [ProviderRawOutput(event_type=ev_type, payload=raw_mapping)]
            self._emitted_call_ids.add(call_id)
            self._pending_done_args.pop(call_id, None)
            return [
                RealtimeToolCallRequested(
                    call_id=call_id,
                    name=name,
                    arguments=args,
                    response_id=as_str(obj.get("response_id")),
                    item_id=as_str(obj.get("item_id")),
                )
            ]

        if ev_type == "response.output_item.done":
            item = as_dict(obj.get("item"))
            if item.get("type") == "function_call":
                call_id = as_str(item.get("call_id")) or ""
                item_status = as_str(item.get("status"))
                # CRITICAL: Never emit an executable tool call for interrupted/incomplete/cancelled items.
                if item_status is not None and item_status != "completed":
                    self._pending_done_args.pop(call_id, None)
                    return [ProviderRawOutput(event_type=ev_type, payload=raw_mapping)]
                if call_id and call_id not in seeded_call_ids and call_id not in self._emitted_call_ids:
                    name = as_str(item.get("name")) or self._call_names.get(call_id) or ""
                    if not name:
                        return [ProviderRawOutput(event_type=ev_type, payload=raw_mapping)]
                    raw_args = as_str(item.get("arguments"))
                    if raw_args is not None:
                        args = raw_args
                        self._pending_done_args.pop(call_id, None)
                    elif call_id in self._pending_done_args:
                        args = self._pending_done_args.pop(call_id)
                    else:
                        args = "".join(self._call_arg_buffers.get(call_id, []))
                    self._emitted_call_ids.add(call_id)
                    return [
                        RealtimeToolCallRequested(
                            call_id=call_id,
                            name=name,
                            arguments=args,
                            response_id=as_str(obj.get("response_id")),
                            item_id=as_str(item.get("id")),
                        )
                    ]
            return [ProviderRawOutput(event_type=ev_type, payload=raw_mapping)]

        # CRITICAL: conversation.item.created / conversation.item.added / conversation.item.done
        # are echoed when seeding history via conversation.item.create. Never emit
        # RealtimeToolCallRequested from conversation.item.* frames!
        if ev_type in ("conversation.item.created", "conversation.item.added", "conversation.item.done"):
            return [ProviderRawOutput(event_type=ev_type, payload=raw_mapping)]

        if ev_type == "conversation.item.truncated":
            return [
                ConversationItemTruncated(
                    item_id=as_str(obj.get("item_id")) or "",
                    content_index=as_int(obj.get("content_index")) or 0,
                    audio_end_ms=as_int(obj.get("audio_end_ms")) or 0,
                )
            ]

        if ev_type == "response.done":
            resp = as_dict(obj.get("response"))
            resp_id = as_str(resp.get("id")) or as_str(obj.get("response_id"))
            raw_status = as_str(resp.get("status")) or "completed"
            status: Literal["completed", "cancelled", "incomplete", "failed", "in_progress", "unknown"]
            if raw_status in ("completed", "cancelled", "incomplete", "failed", "in_progress"):
                status = raw_status
            else:
                status = "unknown"
            details = as_dict(resp.get("status_details"))
            usage = as_dict(resp.get("usage"))
            events: List[RealtimeOutputEvent] = []
            # If response.done failed, surface the error detail before ResponseDone.
            if status == "failed" and details:
                err_obj = as_dict(details.get("error"))
                if err_obj:
                    code = as_str(err_obj.get("code"))
                    msg = as_str(err_obj.get("message")) or "response_failed"
                    err_type = as_str(err_obj.get("type"))
                    cls = self._error_policy.classify_provider_error(
                        code=code, message=msg, error_type=err_type
                    )
                    events.append(
                        RealtimeErrorEvent(
                            message=msg,
                            category=cls.category,
                            recoverable=cls.recoverable,
                            action=cls.action,
                            code=code,
                            raw=cast(JSONMapping, err_obj),
                        )
                    )
            events.append(
                ResponseDone(
                    response_id=resp_id,
                    status=status,
                    status_details=cast(JSONMapping, details) if details else None,
                    usage=cast(JSONMapping, usage) if usage else None,
                )
            )
            return events

        if ev_type == "error":
            err = as_dict(obj.get("error"))
            code = as_str(err.get("code")) or as_str(obj.get("code"))
            msg = as_str(err.get("message")) or as_str(obj.get("message")) or "provider_error"
            err_type = as_str(err.get("type"))
            param = as_str(err.get("param"))
            cls = self._error_policy.classify_provider_error(
                code=code, message=msg, error_type=err_type
            )
            return [
                RealtimeErrorEvent(
                    message=msg,
                    category=cls.category,
                    recoverable=cls.recoverable,
                    action=cls.action,
                    code=code,
                    param=param,
                    event_id=as_str(err.get("event_id")) or as_str(obj.get("event_id")),
                    raw=raw_mapping,
                )
            ]

        return [ProviderRawOutput(event_type=ev_type, payload=raw_mapping)]


def merge_headers(
    *,
    api_key: Optional[str],
    base_headers: Optional[Mapping[str, str]],
    extra_headers: Optional[Mapping[str, str]],
    protocol_headers: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Assemble connection headers without ever reading ambient environment secrets."""
    out: Dict[str, str] = {}
    if protocol_headers:
        out.update(protocol_headers)
    if api_key:
        out["Authorization"] = f"Bearer {api_key}"
    if base_headers:
        out.update(base_headers)
    if extra_headers:
        out.update(extra_headers)
    return out


__all__ = [
    "append_query_param",
    "as_dict",
    "as_str",
    "as_int",
    "b64_encode",
    "b64_decode",
    "OpenAIDialectDecoder",
    "merge_headers",
]
