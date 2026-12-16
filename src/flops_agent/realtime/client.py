"""Base abstractions for realtime model clients, live sessions, and injectable transports.

Counterpart to :class:`flops_agent.seams.llm_client.LLMStreamClient` (which models
one-shot streaming chat completions). Realtime models operate over persistent
bidirectional sessions where audio, text, images, transcripts, tool calls, and
interruption signals flow concurrently in both directions.

Boundary contract
-----------------
- ``RealtimeClient`` / ``RealtimeSession`` own connection lifecycle, bidirectional
  typed event translation, capability reporting, and history-seed injection.
- Products own credentials/key acquisition, BYOK routing, media gateway topology
  (WebSocket relay vs WebRTC), persistence (``Database`` / ``Session``), and
  mutual exclusion with turn-based ``Runtime`` / ``RunPool`` runs.
- ``asyncio.CancelledError`` ALWAYS propagates unchanged, matching ``LLMStreamClient``.
"""
from __future__ import annotations

import asyncio
import inspect
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from typing import Any, List, Literal, Optional, Protocol, Tuple, cast, runtime_checkable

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
    RealtimeErrorEvent,
    RealtimeInputEvent,
    RealtimeOutputEvent,
    RealtimeSessionEnded,
    ResponseCancelInput,
    ResponseCreateInput,
    SessionUpdateInput,
    ToolResultInput,
)
from flops_agent.realtime.history import (
    HistoryFidelityWarning,
    HistoryReplayMode,
    HistoryReplayReport,
    RealtimeHistoryItem,
    RealtimeHistoryMessage,
    RealtimeHistorySeed,
    RealtimeHistoryToolCall,
    RealtimeHistoryToolResult,
    format_history_as_instructions,
)
from flops_agent.tools.schema import result_to_content

RealtimeSessionState = Literal["idle", "connecting", "open", "closing", "closed", "failed"]


class RealtimeError(RuntimeError):
    """Base exception for realtime client/session operational errors."""


class RealtimeSessionStateError(RealtimeError):
    """Raised when an operation is invalid in the session's current lifecycle state."""


class RealtimeSessionClosedError(RealtimeSessionStateError):
    """Raised when attempting to send on a realtime session that is not open."""


class RealtimeUnsupportedOperationError(RealtimeError):
    """Raised when an input event requires a capability the active adapter does not support."""


# ──────────────────────────────────────────────────────────────────────────────
#  Injectable transport seam (keeps media/network topology pluggable & testable)
# ──────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class RealtimeWebSocket(Protocol):
    """Minimal async text-frame WebSocket transport seam used by realtime adapters."""

    async def send_text(self, data: str) -> None:
        """Send one UTF-8 JSON text frame."""
        ...

    async def recv_text(self) -> Optional[str]:
        """Receive the next UTF-8 text frame, or ``None`` on clean EOF/close."""
        ...

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """Close the transport gracefully."""
        ...

    @property
    def close_code(self) -> Optional[int]:
        """WebSocket close code if closed, else ``None``."""
        ...

    @property
    def close_reason(self) -> str:
        """WebSocket close reason string if closed."""
        ...


@runtime_checkable
class RealtimeTransportFactory(Protocol):
    """Factory that opens a :class:`RealtimeWebSocket` connection."""

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        subprotocols: Sequence[str] = (),
        timeout: float = 30.0,
    ) -> RealtimeWebSocket:
        ...


def _extract_clean_local_close(exc: Optional[BaseException]) -> Optional[Tuple[int, str]]:
    """Detect a client-initiated clean WebSocket close (1000/1001) where the
    peer dropped TCP without echoing a Close frame back.

    In ``websockets >= 13.1``, this raises ``ConnectionClosedError(rcvd=None, sent=Close(1000, ...))``.
    Real network drops have ``sent=None``, abnormal local closes have
    ``sent.code not in (1000, 1001)``, and peer-sent errors have ``rcvd is not None`` —
    none of those match here and are never swallowed.
    """
    if exc is None:
        return None
    if not (hasattr(exc, "rcvd") and hasattr(exc, "sent")):
        return None
    rcvd = getattr(exc, "rcvd", None)
    sent = getattr(exc, "sent", None)
    if rcvd is not None or sent is None:
        return None
    sent_code = getattr(sent, "code", None)
    if isinstance(sent_code, int) and not isinstance(sent_code, bool) and sent_code in (1000, 1001):
        sent_reason = getattr(sent, "reason", None)
        return (sent_code, sent_reason if isinstance(sent_reason, str) else "")
    return None


def _extract_exc_close_code(exc: Optional[BaseException]) -> Optional[int]:
    if exc is None:
        return None
    if hasattr(exc, "rcvd"):
        rcvd = getattr(exc, "rcvd", None)
        if rcvd is not None:
            rcvd_code = getattr(rcvd, "code", None)
            if isinstance(rcvd_code, int) and not isinstance(rcvd_code, bool):
                return rcvd_code
        return 1006
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    return None


def _extract_exc_close_reason(exc: Optional[BaseException]) -> str:
    if exc is None:
        return ""
    if hasattr(exc, "rcvd"):
        rcvd = getattr(exc, "rcvd", None)
        if rcvd is not None:
            rcvd_reason = getattr(rcvd, "reason", None)
            if isinstance(rcvd_reason, str) and rcvd_reason:
                return rcvd_reason
        return ""
    reason = getattr(exc, "reason", None)
    if isinstance(reason, str) and reason:
        return reason
    return ""


class _WebSocketsAdapter:
    """Thin wrapper normalizing ``websockets`` client connections to :class:`RealtimeWebSocket`."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._close_code: Optional[int] = None
        self._close_reason: str = ""
        self._local_clean_close: bool = False

    async def send_text(self, data: str) -> None:
        await self._conn.send(data)

    async def recv_text(self) -> Optional[str]:
        try:
            frame: Any = await self._conn.recv()
        except Exception as exc:
            if type(exc).__name__.startswith("ConnectionClosed"):
                local_clean = _extract_clean_local_close(exc)
                if local_clean is not None:
                    clean_code, clean_reason = local_clean
                    self._local_clean_close = True
                    self._close_code = clean_code
                    if clean_reason:
                        self._close_reason = clean_reason
                    return None
                code = _extract_exc_close_code(exc)
                reason = _extract_exc_close_reason(exc)
                if code is not None:
                    self._close_code = code
                if reason:
                    self._close_reason = reason
                if self._close_code in (1000, 1001):
                    return None
                raise
            raise
        if isinstance(frame, bytes):
            return frame.decode("utf-8", errors="replace")
        return str(frame)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self._close_code = code
        self._close_reason = reason
        await self._conn.close(code=code, reason=reason)

    @property
    def close_code(self) -> Optional[int]:
        if self._local_clean_close and self._close_code is not None:
            return self._close_code
        raw = getattr(self._conn, "close_code", None)
        if isinstance(raw, int):
            return raw
        return self._close_code

    @property
    def close_reason(self) -> str:
        if self._local_clean_close and self._close_reason:
            return self._close_reason
        raw = getattr(self._conn, "close_reason", None)
        if isinstance(raw, str) and raw:
            return raw
        return self._close_reason


class WebSocketsTransportFactory:
    """Default :class:`RealtimeTransportFactory` backed by the optional ``websockets`` library.

    Install with ``pip install "flops-agent[realtime]"`` or inject a custom
    :class:`RealtimeTransportFactory` (for proxies, custom TLS, or tests).
    """

    def __init__(self, *, max_size: Optional[int] = 16 * 1024 * 1024) -> None:
        self.max_size = max_size

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        subprotocols: Sequence[str] = (),
        timeout: float = 30.0,
    ) -> RealtimeWebSocket:
        try:
            import websockets  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                'WebSocketsTransportFactory requires websockets: pip install "flops-agent[realtime]"'
            ) from exc

        connect_fn: Any = websockets.connect
        sig = inspect.signature(connect_fn)
        kwargs: dict[str, Any] = {
            "open_timeout": timeout,
            "max_size": self.max_size,
        }
        if subprotocols:
            kwargs["subprotocols"] = list(subprotocols)
        if "additional_headers" in sig.parameters:
            kwargs["additional_headers"] = dict(headers)
        elif "extra_headers" in sig.parameters:
            kwargs["extra_headers"] = dict(headers)
        conn = await connect_fn(url, **kwargs)
        return _WebSocketsAdapter(conn)


# ──────────────────────────────────────────────────────────────────────────────
#  RealtimeSession & RealtimeClient abstract base classes
# ──────────────────────────────────────────────────────────────────────────────


class RealtimeSession(ABC):
    """Base class for one live bidirectional realtime model session.

    Subclasses implement the four protected wire primitives:
    :meth:`_open`, :meth:`_send_event`, :meth:`_iter_raw_events`, and :meth:`_close`.
    This base class enforces the lifecycle state machine, capability checks,
    historical ``call_id`` isolation, ``CancelledError`` propagation,
    guaranteed transport cleanup (including on failure), and provider-aware
    history seeding.
    """

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        capabilities: RealtimeCapabilities,
        error_policy: Optional[RealtimeErrorPolicy] = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._capabilities = capabilities
        self._error_policy = error_policy or RealtimeErrorPolicy()
        self._state: RealtimeSessionState = "idle"
        self._close_reason: Optional[RealtimeCloseReason] = None
        self._ended_emitted: bool = False
        self._consuming_events: bool = False
        self._transport_opened: bool = False
        self._transport_closed: bool = False
        self._seeded_call_ids: set[str] = set()
        self._initial_history_report: Optional[HistoryReplayReport] = None

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> RealtimeCapabilities:
        return self._capabilities

    @property
    def error_policy(self) -> RealtimeErrorPolicy:
        return self._error_policy

    @property
    def state(self) -> RealtimeSessionState:
        return self._state

    @property
    def is_open(self) -> bool:
        return self._state == "open"

    @property
    def close_reason(self) -> Optional[RealtimeCloseReason]:
        return self._close_reason

    @property
    def seeded_call_ids(self) -> frozenset[str]:
        """Historical tool ``call_id`` values injected into this session (never executable)."""
        return frozenset(self._seeded_call_ids)

    @property
    def initial_history_report(self) -> Optional[HistoryReplayReport]:
        """Fidelity report from the initial history seed applied at :meth:`RealtimeClient.connect`."""
        return self._initial_history_report

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def open(self) -> None:
        """Open the underlying realtime transport."""
        if self._state == "open":
            return
        if self._state != "idle":
            raise RealtimeSessionStateError(
                f"Cannot open realtime session in state {self._state!r}"
            )
        self._state = "connecting"
        try:
            await self._open()
        except asyncio.CancelledError:
            self._state = "closed"
            self._close_reason = "cancelled"
            raise
        except Exception:
            self._state = "failed"
            self._close_reason = "error"
            raise
        self._transport_opened = True
        self._transport_closed = False
        self._state = "open"

    async def _ensure_transport_closed(
        self,
        *,
        reason: RealtimeCloseReason,
        code: int = 1000,
        detail: str = "",
    ) -> None:
        if not self._transport_opened or self._transport_closed:
            return
        self._transport_closed = True
        try:
            await self._close(reason=reason, code=code, detail=detail)
        except Exception:
            # Transport may already be broken on error paths; never mask original error.
            pass

    async def close(
        self,
        *,
        reason: RealtimeCloseReason = "client_close",
        code: int = 1000,
        detail: str = "",
    ) -> None:
        """Close the realtime session idempotently, ensuring underlying transport cleanup
        even when the session previously entered ``"failed"`` state.
        """
        if self._state == "idle":
            self._state = "closed"
            self._close_reason = reason
            return
        if self._state == "failed":
            # Ensure leaked transport is still closed idempotently without losing failed state.
            await self._ensure_transport_closed(reason=reason, code=code, detail=detail)
            return
        if self._state == "closed":
            await self._ensure_transport_closed(reason=reason, code=code, detail=detail)
            return
        self._state = "closing"
        self._close_reason = reason
        try:
            await self._ensure_transport_closed(reason=reason, code=code, detail=detail)
        finally:
            if self.state != "failed":
                self._state = "closed"

    async def __aenter__(self) -> "RealtimeSession":
        if self._state == "idle":
            await self.open()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        reason: RealtimeCloseReason = (
            "cancelled"
            if exc_type is asyncio.CancelledError
            else ("error" if exc_type is not None else "client_close")
        )
        await self.close(reason=reason)

    # ── Bidirectional input ──────────────────────────────────────────────────

    def _ensure_open(self) -> None:
        if self._state != "open":
            raise RealtimeSessionClosedError(
                f"Realtime session is not open (state={self._state!r})"
            )

    def _validate_input_capability(self, event: RealtimeInputEvent) -> None:
        caps = self._capabilities
        if isinstance(event, InputAudioAppend) and not caps.supports_audio_input:
            raise RealtimeUnsupportedOperationError(
                f"Provider {self._provider!r} does not support audio input"
            )
        if isinstance(event, InputImageAppend) and not caps.supports_image_input:
            raise RealtimeUnsupportedOperationError(
                f"Provider {self._provider!r} does not support realtime image input"
            )
        if isinstance(event, InputTextMessage) and not caps.supports_text_input:
            raise RealtimeUnsupportedOperationError(
                f"Provider {self._provider!r} does not support realtime text input"
            )
        if isinstance(event, AssistantAudioTruncateInput) and not caps.supports_item_truncate:
            raise RealtimeUnsupportedOperationError(
                f"Provider {self._provider!r} ({caps.protocol_mode}) does not declare "
                "support for conversation.item.truncate"
            )
        if isinstance(event, OutputAudioClearInput) and not caps.supports_output_audio_clear:
            raise RealtimeUnsupportedOperationError(
                f"Provider {self._provider!r} ({caps.protocol_mode}) does not declare "
                "support for output_audio_buffer.clear"
            )
        if isinstance(event, ResponseCancelInput) and not caps.supports_response_cancel:
            raise RealtimeUnsupportedOperationError(
                f"Provider {self._provider!r} does not support response.cancel"
            )
        if isinstance(event, HistoryItemInject):
            if not caps.supports_conversation_item_create:
                raise RealtimeUnsupportedOperationError(
                    f"Provider {self._provider!r} ({caps.protocol_mode}) does not support "
                    "conversation.item.create history injection"
                )
            item = event.item
            if isinstance(item, RealtimeHistoryMessage) and item.role == "assistant" and not caps.supports_assistant_text_item_create:
                raise RealtimeUnsupportedOperationError(
                    f"Provider {self._provider!r} ({caps.protocol_mode}) does not support "
                    "injecting historical assistant message items"
                )
            if isinstance(item, RealtimeHistoryToolCall) and not caps.supports_function_call_item_create:
                raise RealtimeUnsupportedOperationError(
                    f"Provider {self._provider!r} ({caps.protocol_mode}) does not support "
                    "injecting historical function_call items"
                )
            if isinstance(item, RealtimeHistoryToolResult) and not caps.supports_function_call_output_item_create:
                raise RealtimeUnsupportedOperationError(
                    f"Provider {self._provider!r} ({caps.protocol_mode}) does not support "
                    "injecting historical function_call_output items"
                )
        if isinstance(event, ToolResultInput) and not caps.supports_function_call_output_item_create:
            raise RealtimeUnsupportedOperationError(
                f"Provider {self._provider!r} ({caps.protocol_mode}) does not support "
                "submitting function_call_output items"
            )

    async def send(self, event: RealtimeInputEvent) -> None:
        """Send one typed input event to the live realtime session."""
        self._ensure_open()
        self._validate_input_capability(event)
        if isinstance(event, HistoryItemInject):
            item = event.item
            if isinstance(item, (RealtimeHistoryToolCall, RealtimeHistoryToolResult)):
                self._seeded_call_ids.add(item.call_id)
        await self._send_event(event)

    # Convenience typed helpers over send()

    async def update_session(self, config: RealtimeSessionConfig) -> None:
        await self.send(SessionUpdateInput(config=config))

    async def append_audio(self, audio: bytes, *, format: Optional[AudioFormat] = None) -> None:
        await self.send(InputAudioAppend(audio=audio, format=format))

    async def commit_audio(self) -> None:
        await self.send(InputAudioCommit())

    async def clear_audio(self) -> None:
        await self.send(InputAudioClear())

    async def append_image(
        self,
        image: bytes,
        *,
        mime_type: str = "image/jpeg",
        detail: Literal["auto", "low", "high"] = "auto",
    ) -> None:
        await self.send(InputImageAppend(image=image, mime_type=mime_type, detail=detail))

    async def send_text(
        self,
        text: str,
        *,
        role: Literal["user", "system"] = "user",
        item_id: Optional[str] = None,
        trigger_response: bool = True,
    ) -> None:
        await self.send(
            InputTextMessage(
                text=text,
                role=role,
                item_id=item_id,
                trigger_response=trigger_response,
            )
        )

    async def inject_history_item(
        self,
        item: RealtimeHistoryItem,
        *,
        previous_item_id: Optional[str] = None,
    ) -> None:
        await self.send(HistoryItemInject(item=item, previous_item_id=previous_item_id))

    async def submit_tool_result(
        self,
        call_id: str,
        output: object,
        *,
        ok: bool = True,
        tool_name: Optional[str] = None,
        trigger_response: bool = True,
    ) -> None:
        await self.send(
            ToolResultInput(
                call_id=call_id,
                output=result_to_content(output),
                ok=ok,
                tool_name=tool_name,
                trigger_response=trigger_response,
            )
        )

    async def request_response(
        self,
        *,
        instructions: Optional[str] = None,
        modalities: Optional[Tuple[OutputModality, ...]] = None,
    ) -> None:
        await self.send(ResponseCreateInput(instructions=instructions, modalities=modalities))

    async def cancel_response(
        self,
        *,
        response_id: Optional[str] = None,
        reason: str = "user_interrupt",
    ) -> None:
        await self.send(ResponseCancelInput(response_id=response_id, reason=reason))

    async def truncate_assistant_audio(
        self,
        item_id: str,
        audio_end_ms: int,
        *,
        content_index: int = 0,
    ) -> None:
        await self.send(
            AssistantAudioTruncateInput(
                item_id=item_id,
                audio_end_ms=audio_end_ms,
                content_index=content_index,
            )
        )

    async def clear_output_audio(self) -> None:
        await self.send(OutputAudioClearInput())

    # ── Provider-aware history seeding ───────────────────────────────────────

    def _can_inject_item(self, item: RealtimeHistoryItem) -> bool:
        caps = self._capabilities
        if not caps.supports_conversation_item_create:
            return False
        if isinstance(item, RealtimeHistoryMessage):
            if item.role == "assistant":
                return caps.supports_assistant_text_item_create
            return True
        if isinstance(item, RealtimeHistoryToolCall):
            return caps.supports_function_call_item_create and caps.supports_function_call_output_item_create
        # A historical function_call_output can ONLY be injected if its paired function_call
        # can also be injected via conversation.item.create; otherwise server rejects unknown call_id!
        return caps.supports_function_call_item_create and caps.supports_function_call_output_item_create

    async def inject_history_seed(
        self,
        seed: RealtimeHistorySeed,
        *,
        config: Optional[RealtimeSessionConfig] = None,
    ) -> HistoryReplayReport:
        """Apply ``seed`` (and optional ``config``) to this open session according to
        :attr:`capabilities`, preserving chronological order and tool-call pairing,
        and returning an explicit fidelity :class:`HistoryReplayReport`.
        """
        self._ensure_open()
        self._seeded_call_ids.update(seed.seeded_call_ids)
        base_cfg = config or RealtimeSessionConfig()

        if seed.is_empty:
            if config is not None:
                await self.update_session(config)
            audio_lossless = not seed.contains_unrecoverable_audio and not any(
                w.code in ("audio_not_recoverable", "assistant_audio_not_replayable")
                for w in seed.warnings
            )
            report = HistoryReplayReport(
                mode="none",
                injected_item_count=0,
                degraded_item_count=0,
                summary_injected=False,
                audio_lossless=audio_lossless,
                lossless=seed.lossless and len(seed.warnings) == 0 and audio_lossless,
                warnings=seed.warnings,
                seeded_call_ids=seed.seeded_call_ids,
            )
            self._initial_history_report = report
            return report

        warnings: List[HistoryFidelityWarning] = list(seed.warnings)
        caps = self._capabilities

        use_instructions_only = (
            caps.preferred_history_injection == "instructions_context"
            or not caps.supports_conversation_item_create
        )

        if use_instructions_only:
            dropped_inline_images = sum(
                len(it.images) for it in seed.items if isinstance(it, RealtimeHistoryMessage)
            )
            if dropped_inline_images > 0:
                warnings.append(
                    HistoryFidelityWarning(
                        code="media_degraded",
                        message=(
                            f"{dropped_inline_images} inline image(s) could not be injected in "
                            "instructions_context mode and were replaced with text placeholders."
                        ),
                        item_count=dropped_inline_images,
                    )
                )
            merged_instructions = format_history_as_instructions(
                seed,
                base_instructions=base_cfg.instructions,
                include_items=True,
            )
            await self.update_session(replace(base_cfg, instructions=merged_instructions))
            if seed.items:
                warnings.append(
                    HistoryFidelityWarning(
                        code="flattened_to_instructions",
                        message=(
                            f"Provider {self._provider!r} ({caps.protocol_mode}) uses "
                            "instructions_context history injection; recent structured messages "
                            "and tool history were flattened into session instructions."
                        ),
                        item_count=len(seed.items),
                    )
                )
            report = HistoryReplayReport(
                mode="instructions_context",
                injected_item_count=0,
                degraded_item_count=len(seed.items),
                summary_injected=bool(seed.summary_text),
                audio_lossless=False,
                lossless=False,
                warnings=tuple(warnings),
                seeded_call_ids=seed.seeded_call_ids,
            )
            self._initial_history_report = report
            return report

        # Chronological split: degrade prefix through the last non-injectable item into
        # instructions so chronological order is NEVER inverted and no orphaned
        # function_call_output is ever injected without its preceding function_call!
        last_non_injectable = -1
        for idx, item in enumerate(seed.items):
            if not self._can_inject_item(item):
                last_non_injectable = idx

        split_idx = last_non_injectable + 1
        # Fixed-point closure over ALL remaining items (including non-adjacent tool results):
        # if ANY RealtimeHistoryToolResult anywhere in seed.items[split_idx:] references a
        # call_id whose RealtimeHistoryToolCall lies in seed.items[:split_idx], advance
        # split_idx past that result and re-check so chronological order is preserved and
        # ZERO orphaned function_call_output items can ever reach conversation.item.create!
        changed = True
        while changed:
            changed = False
            degraded_call_ids = {
                it.call_id for it in seed.items[:split_idx] if isinstance(it, RealtimeHistoryToolCall)
            }
            for j in range(split_idx, len(seed.items)):
                cand = seed.items[j]
                if isinstance(cand, RealtimeHistoryToolResult) and cand.call_id in degraded_call_ids:
                    split_idx = j + 1
                    changed = True
                    break

        degraded = list(seed.items[:split_idx])
        injectable = list(seed.items[split_idx:])

        # Check for inline images that cannot be sent structurally.
        degraded_img_count = sum(
            len(it.images) for it in degraded if isinstance(it, RealtimeHistoryMessage)
        )
        if not caps.supports_history_image_item_create:
            degraded_img_count += sum(
                len(it.images) for it in injectable if isinstance(it, RealtimeHistoryMessage)
            )
        if degraded_img_count > 0:
            warnings.append(
                HistoryFidelityWarning(
                    code="media_degraded",
                    message=(
                        f"{degraded_img_count} inline image(s) cannot be injected structurally by "
                        f"{self._provider!r} ({caps.protocol_mode}) and were downgraded to text placeholders."
                    ),
                    item_count=degraded_img_count,
                )
            )

        if degraded:
            degraded_seed = RealtimeHistorySeed(
                summary_text=seed.summary_text,
                summary_covers_exclusive_end=seed.summary_covers_exclusive_end,
                items=tuple(degraded),
                total_source_messages=seed.total_source_messages,
                included_start_index=seed.included_start_index,
                warnings=(),
                lossless=False,
            )
            merged_instructions = format_history_as_instructions(
                degraded_seed,
                base_instructions=base_cfg.instructions,
                include_items=True,
            )
            warnings.append(
                HistoryFidelityWarning(
                    code="degraded_to_instructions",
                    message=(
                        f"{len(degraded)} historical item(s) could not be injected via "
                        "conversation.item.create and were placed into session instructions "
                        "preserving chronological order."
                    ),
                    item_count=len(degraded),
                )
            )
        elif seed.summary_text:
            merged_instructions = format_history_as_instructions(
                seed,
                base_instructions=base_cfg.instructions,
                include_items=False,
            )
        else:
            merged_instructions = base_cfg.instructions

        if config is not None or merged_instructions != base_cfg.instructions:
            await self.update_session(replace(base_cfg, instructions=merged_instructions))

        for item in injectable:
            await self.inject_history_item(item)

        if degraded and injectable:
            mode: HistoryReplayMode = "mixed"
        elif degraded:
            mode = "instructions_context"
        else:
            mode = "conversation_items"

        audio_lossless = not seed.contains_unrecoverable_audio and not any(
            w.code in ("audio_not_recoverable", "assistant_audio_not_replayable") for w in warnings
        )
        report = HistoryReplayReport(
            mode=mode,
            injected_item_count=len(injectable),
            degraded_item_count=len(degraded),
            summary_injected=bool(seed.summary_text),
            audio_lossless=audio_lossless,
            lossless=len(warnings) == 0 and audio_lossless,
            warnings=tuple(warnings),
            seeded_call_ids=seed.seeded_call_ids,
        )
        self._initial_history_report = report
        return report

    # ── Transport error metadata hooks ───────────────────────────────────────

    def _transport_close_code(self, exc: Optional[BaseException] = None) -> Optional[int]:
        """Return WebSocket close code from ``exc`` or underlying transport, if available."""
        return _extract_exc_close_code(exc)

    def _transport_close_reason(self, exc: Optional[BaseException] = None) -> str:
        """Return WebSocket close reason from ``exc`` or underlying transport, if available."""
        return _extract_exc_close_reason(exc)

    # ── Bidirectional output stream ──────────────────────────────────────────

    async def events(self) -> AsyncIterator[RealtimeOutputEvent]:
        """Iterate normalized output events until the session terminates.

        ``asyncio.CancelledError`` propagates unchanged. Guarantees at most one
        terminal :class:`RealtimeSessionEnded` event and closes the underlying
        transport on abnormal failure so sockets never leak.
        """
        if self._state == "idle":
            raise RealtimeSessionStateError("Cannot iterate events before session.open()")
        if self._consuming_events:
            raise RealtimeSessionStateError("RealtimeSession.events() supports a single active consumer")
        self._consuming_events = True
        try:
            async for event in self._iter_raw_events():
                if isinstance(event, RealtimeSessionEnded):
                    self._ended_emitted = True
                    self._close_reason = event.reason
                    if self._state not in ("closed", "failed"):
                        self._state = "closed" if event.clean else "failed"
                    await self._ensure_transport_closed(
                        reason=event.reason,
                        code=event.code or 1000,
                        detail=event.detail,
                    )
                    yield event
                    return
                # Hard closure boundary: once client initiated close(), ignore any
                # residual non-terminal wire frames arriving before close completes.
                if self._state in ("closing", "closed"):
                    continue
                yield event
        except asyncio.CancelledError:
            self._close_reason = "cancelled"
            # Do NOT falsely mark state="closed" while underlying transport is still open;
            # callers must still be able to await session.close() / bridge.end_call() to
            # cleanly close the WebSocket without leaking it.
            raise
        except Exception as exc:
            local_clean = _extract_clean_local_close(exc)
            if local_clean is not None and self._state in ("closing", "closed"):
                clean_code, clean_reason = local_clean
                reason = self._close_reason or "client_close"
                await self._ensure_transport_closed(
                    reason=reason,
                    code=clean_code,
                    detail=clean_reason,
                )
                if self._state != "closed":
                    self._state = "closed"
                if not self._ended_emitted:
                    self._ended_emitted = True
                    yield RealtimeSessionEnded(
                        reason=reason,
                        code=clean_code,
                        detail=clean_reason,
                        clean=True,
                    )
                return
            self._state = "failed"
            self._close_reason = "error"
            close_code = self._transport_close_code(exc)
            close_detail = self._transport_close_reason(exc) or str(exc) or type(exc).__name__
            classification = self._error_policy.classify_transport_error(exc, close_code=close_code)
            await self._ensure_transport_closed(
                reason="error",
                code=close_code or 1011,
                detail=close_detail,
            )
            yield RealtimeErrorEvent(
                message=close_detail,
                category=classification.category,
                recoverable=classification.recoverable,
                action=classification.action,
                exc=exc,
            )
            if not self._ended_emitted:
                self._ended_emitted = True
                yield RealtimeSessionEnded(
                    reason="error",
                    code=close_code,
                    detail=close_detail,
                    clean=False,
                )
            return
        finally:
            self._consuming_events = False

        if not self._ended_emitted:
            self._ended_emitted = True
            reason = self._close_reason or "server_close"
            if self._state not in ("closed", "failed"):
                self._state = "closed"
            await self._ensure_transport_closed(reason=reason, code=1000, detail="")
            yield RealtimeSessionEnded(reason=reason, clean=(reason != "error"))

    def __aiter__(self) -> AsyncIterator[RealtimeOutputEvent]:
        return self.events()

    # ── Subclass wire primitives ─────────────────────────────────────────────

    @abstractmethod
    async def _open(self) -> None:
        ...

    @abstractmethod
    async def _send_event(self, event: RealtimeInputEvent) -> None:
        ...

    @abstractmethod
    def _iter_raw_events(self) -> AsyncIterator[RealtimeOutputEvent]:
        ...

    @abstractmethod
    async def _close(self, *, reason: RealtimeCloseReason, code: int, detail: str) -> None:
        ...


class RealtimeClient(ABC):
    """Abstract base class for realtime model providers (counterpart to ``LLMStreamClient``).

    Construct once with provider/model/transport settings; call :meth:`connect`
    to start an isolated bidirectional :class:`RealtimeSession` for one call.
    """

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        capabilities: RealtimeCapabilities,
        error_policy: Optional[RealtimeErrorPolicy] = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._capabilities = capabilities
        self._error_policy = error_policy or RealtimeErrorPolicy()

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> RealtimeCapabilities:
        return self._capabilities

    @property
    def error_policy(self) -> RealtimeErrorPolicy:
        return self._error_policy

    @abstractmethod
    def create_session(
        self,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> RealtimeSession:
        """Create an unopened :class:`RealtimeSession` bound to this client."""
        ...

    async def connect(
        self,
        config: Optional[RealtimeSessionConfig] = None,
        *,
        history_seed: Optional[RealtimeHistorySeed] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> RealtimeSession:
        """Open a new :class:`RealtimeSession` and apply optional initial config and history seed."""
        session = self.create_session(extra_headers=extra_headers)
        await session.open()
        try:
            if history_seed is not None:
                await session.inject_history_seed(history_seed, config=config)
            elif config is not None:
                await session.update_session(config)
        except asyncio.CancelledError:
            await session.close(reason="cancelled")
            raise
        except BaseException:
            await session.close(reason="error")
            raise
        return session


_ = cast

__all__ = [
    "RealtimeSessionState",
    "RealtimeError",
    "RealtimeSessionStateError",
    "RealtimeSessionClosedError",
    "RealtimeUnsupportedOperationError",
    "RealtimeWebSocket",
    "RealtimeTransportFactory",
    "WebSocketsTransportFactory",
    "RealtimeSession",
    "RealtimeClient",
]
