"""OpenAI Realtime API WebSocket client and session adapter.

Supports both official OpenAI Realtime wire modes:
- ``api_mode="ga"`` (default): Generally Available Realtime API schema
  (``session.type="realtime"``, nested ``audio.input``/``audio.output``,
  ``output_modalities``, ``output_text`` assistant items, and GA event names
  such as ``response.output_audio.delta``).
- ``api_mode="beta"``: Legacy ``OpenAI-Beta: realtime=v1`` schema (flat
  ``session.update``, ``modalities``, ``text`` assistant items, and
  ``response.audio.delta``).

Credentials are supplied explicitly by the caller (API key, ephemeral client
secret, or custom proxy headers). This module NEVER reads environment variables
or secret files on disk.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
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
    RealtimeSession,
    RealtimeTransportFactory,
    RealtimeWebSocket,
    WebSocketsTransportFactory,
)
from flops_agent.realtime.config import (
    AudioFormat,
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

OpenAIRealtimeAPIMode = Literal["ga", "beta"]

DEFAULT_OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime"


def openai_realtime_capabilities(api_mode: OpenAIRealtimeAPIMode = "ga") -> RealtimeCapabilities:
    """Return conservative official protocol capabilities for OpenAI Realtime."""
    if api_mode == "beta":
        return RealtimeCapabilities(
            provider="openai",
            protocol_mode="openai_beta",
            supports_audio_input=True,
            supports_audio_output=True,
            supports_image_input=False,
            supports_history_image_item_create=False,
            supports_text_input=True,
            supports_tool_calling=True,
            supports_conversation_item_create=True,
            supports_assistant_text_item_create=True,
            supports_function_call_item_create=True,
            supports_function_call_output_item_create=True,
            supports_assistant_audio_replay=False,
            supports_user_audio_replay_from_text_history=False,
            supports_response_cancel=True,
            supports_item_truncate=True,
            supports_output_audio_clear=False,
            supports_simultaneous_text_and_audio_modality=True,
            preferred_history_injection="conversation_items",
            notes=(
                "Uses OpenAI-Beta: realtime=v1 wire schema.",
                "Assistant raw audio cannot be injected via conversation.item.create.",
                "Inline input_image history blocks are not supported in Beta mode.",
            ),
        )
    return RealtimeCapabilities(
        provider="openai",
        protocol_mode="openai_ga",
        supports_audio_input=True,
        supports_audio_output=True,
        supports_image_input=True,
        supports_history_image_item_create=True,
        supports_text_input=True,
        supports_tool_calling=True,
        supports_conversation_item_create=True,
        supports_assistant_text_item_create=True,
        supports_function_call_item_create=True,
        supports_function_call_output_item_create=True,
        supports_assistant_audio_replay=False,
        supports_user_audio_replay_from_text_history=False,
        supports_response_cancel=True,
        supports_item_truncate=True,
        supports_output_audio_clear=False,
        supports_simultaneous_text_and_audio_modality=False,
        preferred_history_injection="conversation_items",
        notes=(
            "Uses OpenAI Realtime GA wire schema (session.type='realtime').",
            "GA output_modalities accepts ['audio'] (audio + transcript) or ['text'], not both simultaneously.",
            "GA RealtimeSessionCreateRequestParam does not accept top-level temperature.",
            "Assistant raw audio cannot be injected via conversation.item.create.",
        ),
    )


def _encode_turn_detection(cfg: RealtimeSessionConfig) -> Optional[Dict[str, Any]]:
    td = cfg.turn_detection
    if td is None or td.mode == "none":
        return None
    out: Dict[str, Any] = {"type": td.mode}
    if td.mode == "server_vad":
        if td.threshold is not None:
            out["threshold"] = td.threshold
        if td.prefix_padding_ms is not None:
            out["prefix_padding_ms"] = td.prefix_padding_ms
        if td.silence_duration_ms is not None:
            out["silence_duration_ms"] = td.silence_duration_ms
    elif td.eagerness is not None:
        out["eagerness"] = td.eagerness
    out["create_response"] = td.create_response
    out["interrupt_response"] = td.interrupt_response
    return out


def encode_openai_session_update(
    cfg: RealtimeSessionConfig,
    *,
    api_mode: OpenAIRealtimeAPIMode = "ga",
    event_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an OpenAI Realtime ``session.update`` wire frame (GA or Beta)."""
    session: Dict[str, Any] = {}
    if api_mode == "ga":
        session["type"] = "realtime"
        if cfg.instructions:
            session["instructions"] = cfg.instructions
        # GA forbids requesting both ["text", "audio"] at once; ["audio"] emits audio + transcript.
        if "audio" in cfg.output_modalities:
            session["output_modalities"] = ["audio"]
        elif "text" in cfg.output_modalities:
            session["output_modalities"] = ["text"]

        audio_input: Dict[str, Any] = {
            "format": cfg.input_audio_format.openai_ga_format(),
            "turn_detection": _encode_turn_detection(cfg),
        }
        if cfg.transcription.enabled:
            tr: Dict[str, Any] = {}
            if cfg.transcription.model:
                tr["model"] = cfg.transcription.model
            else:
                tr["model"] = "gpt-4o-mini-transcribe"
            if cfg.transcription.language:
                tr["language"] = cfg.transcription.language
            if cfg.transcription.prompt:
                tr["prompt"] = cfg.transcription.prompt
            audio_input["transcription"] = tr
        else:
            audio_input["transcription"] = None

        audio_output: Dict[str, Any] = {
            "format": cfg.output_audio_format.openai_ga_format(),
        }
        if cfg.voice:
            audio_output["voice"] = cfg.voice
        session["audio"] = {"input": audio_input, "output": audio_output}

        if cfg.tools is not None:
            session["tools"] = [t.to_realtime_schema() for t in cfg.tools]
            if cfg.tools:
                session["tool_choice"] = cfg.tool_choice
        if cfg.max_output_tokens is not None:
            session["max_output_tokens"] = cfg.max_output_tokens
    else:
        session["modalities"] = list(cfg.output_modalities) if cfg.output_modalities else ["text", "audio"]
        if cfg.instructions:
            session["instructions"] = cfg.instructions
        if cfg.voice:
            session["voice"] = cfg.voice
        session["input_audio_format"] = cfg.input_audio_format.openai_beta_format()
        session["output_audio_format"] = cfg.output_audio_format.openai_beta_format()
        if cfg.transcription.enabled:
            tr = {"model": cfg.transcription.model or "whisper-1"}
            if cfg.transcription.language:
                tr["language"] = cfg.transcription.language
            if cfg.transcription.prompt:
                tr["prompt"] = cfg.transcription.prompt
            session["input_audio_transcription"] = tr
        else:
            session["input_audio_transcription"] = None
        session["turn_detection"] = _encode_turn_detection(cfg)
        if cfg.tools is not None:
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


def encode_openai_history_item(
    item: RealtimeHistoryItem,
    *,
    api_mode: OpenAIRealtimeAPIMode = "ga",
    previous_item_id: Optional[str] = None,
    event_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Encode one :class:`RealtimeHistoryItem` into ``conversation.item.create``."""
    wire_item: Dict[str, Any]
    if isinstance(item, RealtimeHistoryMessage):
        parts: List[Dict[str, Any]] = []
        if item.role == "assistant":
            text_type = "output_text" if api_mode == "ga" else "text"
            if item.text:
                parts.append({"type": text_type, "text": item.text})
        else:
            body_text = item.text
            if item.role == "user" and item.images and api_mode != "ga":
                img_note = f"[{len(item.images)} image(s) omitted in OpenAI Beta replay]"
                body_text = f"{body_text}\n{img_note}".strip()
            if body_text:
                parts.append({"type": "input_text", "text": body_text})
            if item.role == "user" and api_mode == "ga":
                for img_uri in item.images:
                    parts.append({"type": "input_image", "image_url": img_uri, "detail": "auto"})
        fallback_type = (
            "output_text"
            if (item.role == "assistant" and api_mode == "ga")
            else ("text" if item.role == "assistant" else "input_text")
        )
        wire_item = {
            "type": "message",
            "role": item.role,
            "content": parts or [{"type": fallback_type, "text": ""}],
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


class OpenAIRealtimeSession(RealtimeSession):
    """Live bidirectional WebSocket session speaking OpenAI Realtime GA or Beta."""

    def __init__(
        self,
        *,
        url: str,
        model: str,
        api_mode: OpenAIRealtimeAPIMode,
        headers: Mapping[str, str],
        transport: RealtimeTransportFactory,
        timeout: float,
        capabilities: RealtimeCapabilities,
        error_policy: RealtimeErrorPolicy,
    ) -> None:
        super().__init__(
            provider="openai",
            model=model,
            capabilities=capabilities,
            error_policy=error_policy,
        )
        self._url = url
        self._api_mode: OpenAIRealtimeAPIMode = api_mode
        self._headers = dict(headers)
        self._transport = transport
        self._timeout = timeout
        self._ws: Optional[RealtimeWebSocket] = None
        self._decoder = OpenAIDialectDecoder(
            provider="openai",
            model=model,
            capabilities=capabilities,
            error_policy=error_policy,
            output_audio_format=AudioFormat("pcm16", 24000, 1),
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
            self._decoder.set_output_audio_format(event.config.output_audio_format)
            await self._send_json(
                encode_openai_session_update(
                    event.config, api_mode=self._api_mode, event_id=event.event_id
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
            data_uri = f"data:{event.mime_type};base64,{b64_encode(event.image)}"
            frame = {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": data_uri,
                            "detail": event.detail,
                        }
                    ],
                },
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
                encode_openai_history_item(
                    event.item,
                    api_mode=self._api_mode,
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
                if self._api_mode == "ga":
                    resp["output_modalities"] = ["audio"] if "audio" in event.modalities else ["text"]
                else:
                    resp["modalities"] = list(event.modalities)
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


class OpenAIRealtimeClient(RealtimeClient):
    """Realtime client adapter for OpenAI Realtime API (GA and Beta)."""

    def __init__(
        self,
        *,
        model: str = "gpt-realtime",
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_OPENAI_REALTIME_URL,
        api_mode: OpenAIRealtimeAPIMode = "ga",
        headers: Optional[Mapping[str, str]] = None,
        transport: Optional[RealtimeTransportFactory] = None,
        timeout: float = 30.0,
        error_policy: Optional[RealtimeErrorPolicy] = None,
        capabilities_override: Optional[RealtimeCapabilities] = None,
    ) -> None:
        caps = capabilities_override or openai_realtime_capabilities(api_mode)
        super().__init__(
            provider="openai",
            model=model,
            capabilities=caps,
            error_policy=error_policy,
        )
        self._api_key = api_key
        self._base_url = base_url
        self._api_mode: OpenAIRealtimeAPIMode = api_mode
        self._headers = dict(headers) if headers else {}
        self._transport: RealtimeTransportFactory = transport or WebSocketsTransportFactory()
        self._timeout = timeout

    @property
    def api_mode(self) -> OpenAIRealtimeAPIMode:
        return self._api_mode

    @property
    def url(self) -> str:
        return append_query_param(self._base_url, "model", self.model)

    @override
    def create_session(
        self,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> OpenAIRealtimeSession:
        proto_headers = {"OpenAI-Beta": "realtime=v1"} if self._api_mode == "beta" else None
        merged = merge_headers(
            api_key=self._api_key,
            base_headers=self._headers,
            extra_headers=extra_headers,
            protocol_headers=proto_headers,
        )
        return OpenAIRealtimeSession(
            url=self.url,
            model=self.model,
            api_mode=self._api_mode,
            headers=merged,
            transport=self._transport,
            timeout=self._timeout,
            capabilities=self.capabilities,
            error_policy=self.error_policy,
        )


__all__ = [
    "OpenAIRealtimeAPIMode",
    "DEFAULT_OPENAI_REALTIME_URL",
    "openai_realtime_capabilities",
    "encode_openai_session_update",
    "encode_openai_history_item",
    "OpenAIRealtimeSession",
    "OpenAIRealtimeClient",
]
