"""Alibaba Cloud DashScope Qwen-Omni Realtime WebSocket client and session adapter.

Protocol honesty & conservative capability defaults
---------------------------------------------------
DashScope Qwen-Omni Realtime (e.g. ``qwen-omni-turbo-realtime``,
``qwen3-omni-flash-realtime``, ``qwen3.5-omni-realtime``,
``qwen3.8-omni-flash-realtime``) uses an OpenAI-Realtime dialect over
``wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=...`` (or regional /
workspace-specific endpoints supplied via ``base_url``), with specific protocol
constraints documented by Alibaba Cloud Model Studio:

- ``modalities`` must be ``["text"]`` or ``["text", "audio"]`` (never ``["audio"]``
  alone); requesting audio automatically normalizes to ``["text", "audio"]``.
- Flat schema uses ``output_audio_format: "pcm24"`` (24 kHz PCM16LE); nested
  schema uses ``audio.input.format`` / ``audio.output.format`` objects.
- Tool schema varies across DashScope snapshots/layers (nested
  ``{"type": "function", "function": {...}}`` vs flat); configurable via
  ``tool_schema="nested"`` (default) or ``"flat"``.
- ``input_image_buffer.append`` accepts JPEG images (base64 <= 256 KB) and
  requires audio frames to precede visual frames unless explicitly disabled.
- Historical ``conversation.item.create`` (past assistant/function_call items)
  and ``conversation.item.truncate`` are disabled by default until verified on
  the target model snapshot (defaults to ``instructions_context`` injection).

Credentials are supplied explicitly by the caller; this module NEVER reads
environment variables or secret files.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, Dict, List, Literal, Optional, cast

from typing_extensions import override

from flops_agent.providers._realtime_wire import (
    OpenAIDialectDecoder,
    append_query_param,
    b64_encode,
    merge_headers,
)
from flops_agent.realtime.client import (
    RealtimeClient,
    RealtimeError,
    RealtimeSession,
    RealtimeSessionStateError,
    RealtimeTransportFactory,
    RealtimeUnsupportedOperationError,
    RealtimeWebSocket,
    WebSocketsTransportFactory,
)
from flops_agent.realtime.config import (
    AudioFormat,
    OutputModality,
    RealtimeCapabilities,
    RealtimeErrorPolicy,
    RealtimeSessionConfig,
)
from flops_agent.realtime.events import (
    AssistantAudioTruncateInput,
    HistoryItemInject,
    InputAudioAppend,
    InputAudioClear,
    InputAudioCommit,
    InputImageAppend,
    InputTextMessage,
    OutputAudioClearInput,
    RealtimeCloseReason,
    RealtimeInputEvent,
    RealtimeOutputEvent,
    RealtimeSessionEnded,
    ResponseCancelInput,
    ResponseCreateInput,
    SessionUpdateInput,
    ToolResultInput,
)
from flops_agent.realtime.history import (
    RealtimeHistoryItem,
    RealtimeHistoryMessage,
    RealtimeHistoryToolCall,
)

QwenSessionSchemaMode = Literal["flat", "nested"]
QwenToolSchemaMode = Literal["nested", "flat"]

DEFAULT_QWEN_OMNI_REALTIME_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
DEFAULT_QWEN_TRANSCRIPTION_MODEL = "gummy-realtime-v1"
QWEN_MAX_IMAGE_BASE64_BYTES = 256 * 1024


def _normalize_qwen_modalities(modalities: Sequence[OutputModality]) -> List[str]:
    """DashScope Qwen-Omni only accepts ``["text"]`` or ``["text", "audio"]`` (never ``["audio"]`` alone)."""
    if not modalities or "audio" in modalities:
        return ["text", "audio"]
    return ["text"]


def _normalize_qwen_output_audio_format(fmt: AudioFormat) -> Tuple_AudioFormat_Wire:
    """Resolve Qwen flat output audio format string and normalized AudioFormat.

    Framework default ``AudioFormat("pcm16", 24000, 1)`` maps to DashScope's
    ``"pcm24"`` (24 kHz PCM) in flat schema so default configs stay protocol-valid.
    """
    if fmt.encoding in ("pcm16", "pcm24") and fmt.sample_rate == 24000:
        return "pcm24", AudioFormat("pcm24", 24000, fmt.channels)
    return fmt.openai_beta_format(), fmt


Tuple_AudioFormat_Wire = tuple[str, AudioFormat]


def qwen_omni_realtime_capabilities(
    *,
    enable_conversation_item_history: bool = False,
    enable_item_truncate: bool = False,
) -> RealtimeCapabilities:
    """Return conservative protocol capabilities for DashScope Qwen-Omni Realtime."""
    return RealtimeCapabilities(
        provider="qwen_omni",
        protocol_mode="qwen_omni_dashscope",
        supports_audio_input=True,
        supports_audio_output=True,
        supports_image_input=True,
        supports_history_image_item_create=False,
        supports_text_input=True,
        supports_tool_calling=True,
        supports_conversation_item_create=enable_conversation_item_history,
        supports_assistant_text_item_create=enable_conversation_item_history,
        supports_function_call_item_create=enable_conversation_item_history,
        supports_function_call_output_item_create=True,
        supports_assistant_audio_replay=False,
        supports_user_audio_replay_from_text_history=False,
        supports_response_cancel=True,
        supports_item_truncate=enable_item_truncate,
        supports_output_audio_clear=False,
        supports_simultaneous_text_and_audio_modality=True,
        preferred_history_injection=(
            "conversation_items" if enable_conversation_item_history else "instructions_context"
        ),
        notes=(
            "DashScope Qwen-Omni Realtime dialect; modalities normalize audio to ['text', 'audio'].",
            "input_image_buffer.append accepts JPEG <= 256KB base64 after audio frames begin.",
            "Historical assistant/function_call conversation.item.create and conversation.item.truncate "
            "are disabled by default unless explicitly opted in after model-specific verification.",
            "Assistant raw audio cannot be replayed from text transcripts.",
        ),
    )


def _encode_qwen_turn_detection(cfg: RealtimeSessionConfig) -> Optional[Dict[str, Any]]:
    td = cfg.turn_detection
    if td is None or td.mode == "none":
        return None
    out: Dict[str, Any] = {"type": td.mode}
    if td.threshold is not None:
        out["threshold"] = td.threshold
    if td.prefix_padding_ms is not None:
        out["prefix_padding_ms"] = td.prefix_padding_ms
    if td.silence_duration_ms is not None:
        out["silence_duration_ms"] = td.silence_duration_ms
    return out


def encode_qwen_session_update(
    cfg: RealtimeSessionConfig,
    *,
    session_schema: QwenSessionSchemaMode = "flat",
    tool_schema: QwenToolSchemaMode = "nested",
    default_transcription_model: Optional[str] = DEFAULT_QWEN_TRANSCRIPTION_MODEL,
    event_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a DashScope Qwen-Omni Realtime ``session.update`` wire frame."""
    modalities = _normalize_qwen_modalities(cfg.output_modalities)
    session: Dict[str, Any] = {"modalities": modalities}
    if cfg.instructions:
        session["instructions"] = cfg.instructions

    if session_schema == "nested":
        in_fmt = cfg.input_audio_format
        out_fmt = cfg.output_audio_format
        audio_input: Dict[str, Any] = {
            "format": {
                "type": "pcm" if in_fmt.encoding in ("pcm16", "pcm24") else in_fmt.encoding,
                "sample_rate": in_fmt.sample_rate,
                "sample_format": "s16le",
                "channels": in_fmt.channels,
            }
        }
        audio_output: Dict[str, Any] = {
            "format": {
                "type": "pcm" if out_fmt.encoding in ("pcm16", "pcm24") else out_fmt.encoding,
                "sample_rate": out_fmt.sample_rate,
            }
        }
        if cfg.voice:
            audio_output["voice"] = cfg.voice
        session["audio"] = {"input": audio_input, "output": audio_output}
    else:
        if cfg.voice:
            session["voice"] = cfg.voice
        session["input_audio_format"] = cfg.input_audio_format.openai_beta_format()
        out_wire, _ = _normalize_qwen_output_audio_format(cfg.output_audio_format)
        session["output_audio_format"] = out_wire

    if not cfg.transcription.enabled:
        session["input_audio_transcription"] = None
    else:
        tr_model = cfg.transcription.model or default_transcription_model
        if tr_model:
            tr: Dict[str, Any] = {"model": tr_model}
            if cfg.transcription.language:
                tr["language"] = cfg.transcription.language
            session["input_audio_transcription"] = tr

    session["turn_detection"] = _encode_qwen_turn_detection(cfg)

    if cfg.tools is not None:
        if tool_schema == "nested":
            session["tools"] = [t.to_nested_schema() for t in cfg.tools]
        else:
            session["tools"] = [t.to_realtime_schema() for t in cfg.tools]
        if cfg.tools:
            session["tool_choice"] = cfg.tool_choice
    if cfg.temperature is not None:
        session["temperature"] = cfg.temperature
    if cfg.max_output_tokens is not None:
        session["max_response_output_tokens"] = cfg.max_output_tokens
    if cfg.extra_session_fields:
        session.update(cfg.extra_session_fields)

    frame: Dict[str, Any] = {"type": "session.update", "session": session}
    if event_id:
        frame["event_id"] = event_id
    return frame


def encode_qwen_history_item(
    item: RealtimeHistoryItem,
    *,
    previous_item_id: Optional[str] = None,
    event_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Encode a historical item for Qwen models opted into ``conversation_items`` mode."""
    wire_item: Dict[str, Any]
    if isinstance(item, RealtimeHistoryMessage):
        content_type = "text" if item.role == "assistant" else "input_text"
        body = item.text
        if item.images:
            img_note = f"[{len(item.images)} image(s) omitted in Qwen item replay]"
            body = f"{body}\n{img_note}".strip()
        wire_item = {
            "type": "message",
            "role": item.role,
            "content": [{"type": content_type, "text": body}],
        }
    elif isinstance(item, RealtimeHistoryToolCall):
        wire_item = {
            "type": "function_call",
            "call_id": item.call_id,
            "name": item.name,
            "arguments": item.arguments,
        }
    else:
        wire_item = {
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": item.output,
        }
    frame: Dict[str, Any] = {"type": "conversation.item.create", "item": wire_item}
    if previous_item_id:
        frame["previous_item_id"] = previous_item_id
    if event_id:
        frame["event_id"] = event_id
    return frame


class QwenOmniRealtimeSession(RealtimeSession):
    """Live bidirectional WebSocket session speaking DashScope Qwen-Omni Realtime."""

    def __init__(
        self,
        *,
        url: str,
        model: str,
        session_schema: QwenSessionSchemaMode,
        tool_schema: QwenToolSchemaMode,
        default_transcription_model: Optional[str],
        require_audio_before_image: bool,
        max_image_b64_bytes: int,
        headers: Mapping[str, str],
        transport: RealtimeTransportFactory,
        timeout: float,
        capabilities: RealtimeCapabilities,
        error_policy: RealtimeErrorPolicy,
    ) -> None:
        super().__init__(
            provider="qwen_omni",
            model=model,
            capabilities=capabilities,
            error_policy=error_policy,
        )
        self._url = url
        self._session_schema: QwenSessionSchemaMode = session_schema
        self._tool_schema: QwenToolSchemaMode = tool_schema
        self._default_transcription_model = default_transcription_model
        self._require_audio_before_image = require_audio_before_image
        self._max_image_b64_bytes = max_image_b64_bytes
        self._has_sent_audio = False
        self._headers = dict(headers)
        self._transport = transport
        self._timeout = timeout
        self._ws: Optional[RealtimeWebSocket] = None
        self._decoder = OpenAIDialectDecoder(
            provider="qwen_omni",
            model=model,
            capabilities=capabilities,
            error_policy=error_policy,
            output_audio_format=AudioFormat("pcm24", 24000, 1),
        )

    @override
    def _transport_close_code(self, exc: Optional[BaseException] = None) -> Optional[int]:
        code = super()._transport_close_code(exc)
        if code is not None:
            return code
        return self._ws.close_code if self._ws is not None else None

    @override
    def _transport_close_reason(self, exc: Optional[BaseException] = None) -> str:
        reason = super()._transport_close_reason(exc)
        if reason:
            return reason
        return self._ws.close_reason if self._ws is not None else ""

    @override
    async def _open(self) -> None:
        self._ws = await self._transport.connect(
            self._url,
            headers=self._headers,
            timeout=self._timeout,
        )

    async def _send_json(self, payload: Mapping[str, Any]) -> None:
        assert self._ws is not None
        await self._ws.send_text(json.dumps(payload, ensure_ascii=False))

    @override
    async def _send_event(self, event: RealtimeInputEvent) -> None:
        if isinstance(event, SessionUpdateInput):
            _, norm_fmt = _normalize_qwen_output_audio_format(event.config.output_audio_format)
            self._decoder.set_output_audio_format(norm_fmt)
            await self._send_json(
                encode_qwen_session_update(
                    event.config,
                    session_schema=self._session_schema,
                    tool_schema=self._tool_schema,
                    default_transcription_model=self._default_transcription_model,
                    event_id=event.event_id,
                )
            )
            return

        if isinstance(event, InputAudioAppend):
            frame: Dict[str, Any] = {
                "type": "input_audio_buffer.append",
                "audio": b64_encode(event.audio),
            }
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            self._has_sent_audio = True
            return

        if isinstance(event, InputAudioCommit):
            frame = {"type": "input_audio_buffer.commit"}
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            return

        if isinstance(event, InputAudioClear):
            frame = {"type": "input_audio_buffer.clear"}
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            return

        if isinstance(event, InputImageAppend):
            if event.mime_type.lower() not in ("image/jpeg", "image/jpg"):
                raise RealtimeUnsupportedOperationError(
                    f"DashScope Qwen-Omni input_image_buffer.append requires JPEG images, got {event.mime_type!r}"
                )
            if self._require_audio_before_image and not self._has_sent_audio:
                raise RealtimeSessionStateError(
                    "DashScope Qwen-Omni requires sending audio via input_audio_buffer.append "
                    "before sending image frames (set require_audio_before_image=False to bypass)."
                )
            encoded_img = b64_encode(event.image)
            if self._max_image_b64_bytes > 0 and len(encoded_img) > self._max_image_b64_bytes:
                raise RealtimeError(
                    f"Qwen-Omni image base64 payload ({len(encoded_img)} bytes) exceeds "
                    f"limit ({self._max_image_b64_bytes} bytes)."
                )
            frame = {
                "type": "input_image_buffer.append",
                "image": encoded_img,
            }
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            return

        if isinstance(event, InputTextMessage):
            item: Dict[str, Any] = {
                "type": "message",
                "role": event.role,
                "content": [{"type": "input_text", "text": event.text}],
            }
            if event.item_id:
                item["id"] = event.item_id
            frame = {"type": "conversation.item.create", "item": item}
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            if event.trigger_response:
                await self._send_json({"type": "response.create"})
            return

        if isinstance(event, HistoryItemInject):
            await self._send_json(
                encode_qwen_history_item(
                    event.item,
                    previous_item_id=event.previous_item_id,
                    event_id=event.event_id,
                )
            )
            return

        if isinstance(event, ToolResultInput):
            item = {
                "type": "function_call_output",
                "call_id": event.call_id,
                "output": event.output,
            }
            if event.item_id:
                item["id"] = event.item_id
            frame = {"type": "conversation.item.create", "item": item}
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            if event.trigger_response:
                await self._send_json({"type": "response.create"})
            return

        if isinstance(event, ResponseCreateInput):
            resp: Dict[str, Any] = {}
            if event.instructions is not None:
                resp["instructions"] = event.instructions
            if event.modalities is not None:
                resp["modalities"] = _normalize_qwen_modalities(event.modalities)
            if event.metadata is not None:
                resp["metadata"] = dict(event.metadata)
            frame = {"type": "response.create"}
            if resp:
                frame["response"] = resp
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            return

        if isinstance(event, ResponseCancelInput):
            frame = {"type": "response.cancel"}
            if event.response_id:
                frame["response_id"] = event.response_id
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            return

        if isinstance(event, AssistantAudioTruncateInput):
            frame = {
                "type": "conversation.item.truncate",
                "item_id": event.item_id,
                "content_index": event.content_index,
                "audio_end_ms": event.audio_end_ms,
            }
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            return

        if isinstance(event, OutputAudioClearInput):
            frame = {"type": "output_audio_buffer.clear"}
            if event.event_id:
                frame["event_id"] = event.event_id
            await self._send_json(frame)
            return

        raw_payload = dict(cast(Dict[str, Any], event.payload))
        raw_payload.setdefault("type", event.event_type)
        await self._send_json(raw_payload)

    @override
    async def _iter_raw_events(self) -> AsyncIterator[RealtimeOutputEvent]:
        assert self._ws is not None
        while True:
            raw_text = await self._ws.recv_text()
            if raw_text is None:
                code = self._ws.close_code
                reason_str = self._ws.close_reason
                close_reason: RealtimeCloseReason = (
                    self._close_reason
                    if self._close_reason is not None
                    else ("server_close" if code in (None, 1000, 1001) else "error")
                )
                yield RealtimeSessionEnded(
                    reason=close_reason,
                    code=code,
                    detail=reason_str,
                    clean=(code in (None, 1000, 1001)),
                )
                return
            for out_ev in self._decoder.decode_frame(raw_text, seeded_call_ids=self._seeded_call_ids):
                yield out_ev

    @override
    async def _close(self, *, reason: RealtimeCloseReason, code: int, detail: str) -> None:
        if self._ws is not None:
            await self._ws.close(code=code, reason=detail or reason)


class QwenOmniRealtimeClient(RealtimeClient):
    """Realtime client adapter for Alibaba Cloud DashScope Qwen-Omni Realtime."""

    def __init__(
        self,
        *,
        model: str = "qwen3-omni-flash-realtime",
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_QWEN_OMNI_REALTIME_URL,
        session_schema: QwenSessionSchemaMode = "flat",
        tool_schema: QwenToolSchemaMode = "nested",
        default_transcription_model: Optional[str] = DEFAULT_QWEN_TRANSCRIPTION_MODEL,
        require_audio_before_image: bool = True,
        max_image_b64_bytes: int = QWEN_MAX_IMAGE_BASE64_BYTES,
        enable_conversation_item_history: bool = False,
        enable_item_truncate: bool = False,
        headers: Optional[Mapping[str, str]] = None,
        transport: Optional[RealtimeTransportFactory] = None,
        timeout: float = 30.0,
        error_policy: Optional[RealtimeErrorPolicy] = None,
        capabilities_override: Optional[RealtimeCapabilities] = None,
    ) -> None:
        caps = capabilities_override or qwen_omni_realtime_capabilities(
            enable_conversation_item_history=enable_conversation_item_history,
            enable_item_truncate=enable_item_truncate,
        )
        super().__init__(
            provider="qwen_omni",
            model=model,
            capabilities=caps,
            error_policy=error_policy,
        )
        self._api_key = api_key
        self._base_url = base_url
        self._session_schema: QwenSessionSchemaMode = session_schema
        self._tool_schema: QwenToolSchemaMode = tool_schema
        self._default_transcription_model = default_transcription_model
        self._require_audio_before_image = require_audio_before_image
        self._max_image_b64_bytes = max_image_b64_bytes
        self._headers = dict(headers) if headers else {}
        self._transport: RealtimeTransportFactory = transport or WebSocketsTransportFactory()
        self._timeout = timeout

    @property
    def session_schema(self) -> QwenSessionSchemaMode:
        return self._session_schema

    @property
    def tool_schema(self) -> QwenToolSchemaMode:
        return self._tool_schema

    @property
    def url(self) -> str:
        return append_query_param(self._base_url, "model", self.model)

    @override
    def create_session(
        self,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> QwenOmniRealtimeSession:
        merged = merge_headers(
            api_key=self._api_key,
            base_headers=self._headers,
            extra_headers=extra_headers,
        )
        return QwenOmniRealtimeSession(
            url=self.url,
            model=self.model,
            session_schema=self._session_schema,
            tool_schema=self._tool_schema,
            default_transcription_model=self._default_transcription_model,
            require_audio_before_image=self._require_audio_before_image,
            max_image_b64_bytes=self._max_image_b64_bytes,
            headers=merged,
            transport=self._transport,
            timeout=self._timeout,
            capabilities=self.capabilities,
            error_policy=self.error_policy,
        )


__all__ = [
    "QwenSessionSchemaMode",
    "QwenToolSchemaMode",
    "DEFAULT_QWEN_OMNI_REALTIME_URL",
    "DEFAULT_QWEN_TRANSCRIPTION_MODEL",
    "QWEN_MAX_IMAGE_BASE64_BYTES",
    "qwen_omni_realtime_capabilities",
    "encode_qwen_session_update",
    "encode_qwen_history_item",
    "QwenOmniRealtimeSession",
    "QwenOmniRealtimeClient",
]
