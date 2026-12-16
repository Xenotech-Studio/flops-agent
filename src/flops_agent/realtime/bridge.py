"""Session-aware realtime call bridge: history seeding, out-of-order ASR
reconciliation, tool-call pairing, interruption handling, and product write-back
seams.

Architectural boundary
----------------------
``RealtimeSessionBridge`` connects one live :class:`RealtimeSession` to an
existing conversation's ``session_id`` WITHOUT owning or mutating product
storage, encryption keys, or ``RunPool`` scheduling:

1. **Read boundary**: Product supplies ``history_messages`` (e.g. from
   ``Database.load_messages`` / ``Session.messages``) plus optional
   ``CompactionRecord`` or summary text to :meth:`start`.
2. **Write-back boundary**: As user speech, assistant speech/text, tool calls,
   tool results, and interruptions happen, the bridge emits
   :class:`SessionWriteBackEvent` frames carrying canonical OpenAI/``flops_agent``
   message dicts, ``operation`` (``"append"`` or ``"replace"``), ``item_id``,
   ``previous_item_id``, ``causal_index``, and explicit fidelity markers. The
   product layer persists them via its own ``Database.append_messages`` /
   ``Database.replace_message`` with its own authorization and ``keys``.
3. **Concurrency boundary**: ``Runtime`` / ``RunPool`` enforces at most one
   active turn-based ``Run`` per ``session_id``. The product layer coordinates
   mutual exclusion between a realtime call and normal text runs on the same
   ``session_id``.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from flops_agent.engine.compaction import ProjectionConfig
from flops_agent.entities.contracts import ToolCall, ToolOutcome
from flops_agent.realtime.client import (
    RealtimeClient,
    RealtimeError,
    RealtimeSession,
    RealtimeSessionStateError,
    RealtimeUnsupportedOperationError,
)
from flops_agent.realtime.config import (
    AudioFormat,
    InterruptionPolicy,
    RealtimeSessionConfig,
)
from flops_agent.realtime.events import (
    AssistantAudioDone,
    AssistantTextDelta,
    AssistantTextDone,
    AssistantTranscriptDelta,
    AssistantTranscriptDone,
    ConversationItemTruncated,
    HistorySeedApplied,
    InputAudioCommitted,
    RealtimeCloseReason,
    RealtimeErrorEvent,
    RealtimeOutputEvent,
    RealtimeSessionEnded,
    RealtimeToolCallRequested,
    RealtimeToolResultRecorded,
    ResponseDone,
    ResponseInterrupted,
    ResponseStarted,
    SessionWriteBackEvent,
    UserSpeechStarted,
    UserTranscriptDone,
    UserTranscriptFailed,
)
from flops_agent.realtime.history import (
    HistoryReplayReport,
    RealtimeHistorySeed,
    WriteBackFidelity,
    build_realtime_history_seed,
    make_assistant_tool_calls_message,
    make_assistant_transcript_message,
    make_realtime_external_id,
    make_tool_result_message,
    make_user_audio_placeholder_message,
    make_user_transcript_message,
    tool_call_from_realtime,
)
from flops_agent.seams.compaction_store import CompactionRecord
from flops_agent.seams.executor import ToolExecutor
from flops_agent.tools.registry import ToolContext
from flops_agent.tools.schema import result_to_content


class UnknownToolCallError(RealtimeError):
    """Raised when submitting a result for a ``call_id`` that is not pending in this call."""


class DuplicateToolResultError(RealtimeError):
    """Raised when submitting a result more than once for the same ``call_id``."""


@dataclass
class PendingToolCall:
    """In-flight live tool call awaiting product/executor output."""

    call_id: str
    name: str
    arguments: str
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    causal_index: int = 0


@dataclass(frozen=True)
class RealtimeCallSummary:
    """Diagnostic summary returned by :meth:`RealtimeSessionBridge.end_call`."""

    call_id: str
    session_id: str
    provider: str
    model: str
    close_reason: RealtimeCloseReason
    history_replay_report: Optional[HistoryReplayReport]
    write_back_count: int
    tool_calls_completed: int
    tool_calls_aborted: int
    interruptions: int
    final_write_backs: Tuple[SessionWriteBackEvent, ...] = ()


def _empty_str_list() -> List[str]:
    return []


@dataclass
class _AssistantTurnBuffer:
    item_id: Optional[str]
    response_id: Optional[str]
    causal_index: int
    modality: Literal["audio", "text"] = "audio"
    chunks: List[str] = field(default_factory=_empty_str_list)
    finalized: bool = False
    emitted_external_id: Optional[str] = None
    interrupted: bool = False
    heard_audio_end_ms: Optional[int] = None

    @property
    def text(self) -> str:
        return "".join(self.chunks)


@dataclass
class _UserItemState:
    item_id: str
    previous_item_id: Optional[str]
    causal_index: int
    anchored: bool = False
    completed_transcript: Optional[str] = None
    failed: bool = False


class RealtimeSessionBridge:
    """Coordinates one realtime call against an existing ``session_id``.

    Emits all underlying :class:`RealtimeOutputEvent` values together with
    :class:`HistorySeedApplied`, :class:`SessionWriteBackEvent`,
    :class:`RealtimeToolResultRecorded`, and :class:`ResponseInterrupted` seam
    events for the product layer to handle.
    """

    def __init__(
        self,
        *,
        client: RealtimeClient,
        session_id: str,
        config: Optional[RealtimeSessionConfig] = None,
        interruption_policy: Optional[InterruptionPolicy] = None,
        call_id: Optional[str] = None,
    ) -> None:
        self._client = client
        self._session_id = session_id
        self._config = config or RealtimeSessionConfig()
        self._policy = interruption_policy or InterruptionPolicy()
        self._call_id = call_id or f"rtcall_{uuid.uuid4().hex[:12]}"

        self._session: Optional[RealtimeSession] = None
        self._history_report: Optional[HistoryReplayReport] = None
        self._seeded_call_ids: set[str] = set()

        # Causal ordering & deduplication state
        self._causal_seq: int = 0
        self._user_items: Dict[str, _UserItemState] = {}
        self._assistant_turns: Dict[str, _AssistantTurnBuffer] = {}
        self._active_response_id: Optional[str] = None
        self._active_assistant_key: Optional[str] = None
        self._last_assistant_item_id: Optional[str] = None

        # Tool call pairing & grouping state
        self._seen_live_call_ids: set[str] = set()
        self._pending_tools: Dict[str, PendingToolCall] = {}
        self._completed_tool_ids: set[str] = set()
        # Group parallel tool calls by response_id so one canonical assistant(tool_calls=[...])
        # message precedes all its paired role="tool" messages.
        self._response_tool_batches: Dict[str, List[PendingToolCall]] = {}
        self._flushed_tool_batches: set[str] = set()
        self._queued_tool_result_writebacks: Dict[str, List[SessionWriteBackEvent]] = {}
        self._pending_auto_respond_batches: set[str] = set()

        # Synthesized events emitted asynchronously (e.g. from send_text / submit_tool_result / interrupt)
        self._side_events: deque[RealtimeOutputEvent] = deque()

        # Accounting
        self._write_back_count: int = 0
        self._tool_calls_completed: int = 0
        self._tool_calls_aborted: int = 0
        self._interruptions: int = 0
        self._ended: bool = False

    @property
    def call_id(self) -> str:
        return self._call_id

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def session(self) -> Optional[RealtimeSession]:
        return self._session

    @property
    def history_report(self) -> Optional[HistoryReplayReport]:
        return self._history_report

    @property
    def pending_tool_calls(self) -> Dict[str, PendingToolCall]:
        return dict(self._pending_tools)

    def _next_causal_index(self) -> int:
        idx = self._causal_seq
        self._causal_seq += 1
        return idx

    def _record_write_back(self, ev: SessionWriteBackEvent) -> SessionWriteBackEvent:
        self._write_back_count += 1
        return ev

    # ── Start / lifecycle ────────────────────────────────────────────────────

    async def start(
        self,
        *,
        history_messages: Sequence[Mapping[str, Any]] = (),
        summary: Optional[str] = None,
        compaction: Optional[CompactionRecord] = None,
        history_seed: Optional[RealtimeHistorySeed] = None,
        recent_message_limit: Optional[int] = 24,
        max_history_chars: int = 24_000,
        projection_config: Optional[ProjectionConfig] = None,
        include_tool_history: bool = True,
        include_inline_images: bool = False,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> HistoryReplayReport:
        """Open the underlying realtime session and seed it from existing session history."""
        if self._session is not None:
            raise RealtimeSessionStateError("RealtimeSessionBridge has already been started")

        seed = history_seed
        if seed is None:
            seed = build_realtime_history_seed(
                history_messages,
                summary=summary,
                compaction=compaction,
                recent_message_limit=recent_message_limit,
                max_history_chars=max_history_chars,
                projection_config=projection_config,
                include_tool_history=include_tool_history,
                include_inline_images=include_inline_images,
            )

        self._seeded_call_ids = set(seed.seeded_call_ids)
        session = await self._client.connect(
            self._config,
            history_seed=seed,
            extra_headers=extra_headers,
        )
        self._session = session
        report = session.initial_history_report or HistoryReplayReport(
            mode="none",
            audio_lossless=True,
            lossless=True,
            seeded_call_ids=seed.seeded_call_ids,
        )
        self._history_report = report
        self._side_events.append(HistorySeedApplied(report=report))
        return report

    def _require_open_session(self) -> RealtimeSession:
        if self._session is None or not self._session.is_open:
            raise RealtimeSessionStateError("RealtimeSessionBridge does not have an open session")
        return self._session

    # ── Inbound media / text forwarding ──────────────────────────────────────

    async def append_audio(self, audio: bytes, *, format: Optional[AudioFormat] = None) -> None:
        await self._require_open_session().append_audio(audio, format=format)

    async def commit_audio(self) -> None:
        await self._require_open_session().commit_audio()

    async def clear_audio(self) -> None:
        await self._require_open_session().clear_audio()

    async def append_image(
        self,
        image: bytes,
        *,
        mime_type: str = "image/jpeg",
        detail: Literal["auto", "low", "high"] = "auto",
    ) -> None:
        await self._require_open_session().append_image(image, mime_type=mime_type, detail=detail)

    async def send_text(
        self,
        text: str,
        *,
        role: Literal["user", "system"] = "user",
        trigger_response: bool = True,
    ) -> Optional[SessionWriteBackEvent]:
        """Send a live text message during the call and emit a write-back event for user turns."""
        session = self._require_open_session()
        item_id = f"txt_{uuid.uuid4().hex[:10]}"
        await session.send_text(text, role=role, trigger_response=trigger_response)
        if role == "user":
            causal = self._next_causal_index()
            msg = make_user_transcript_message(
                text,
                call_id=self._call_id,
                item_id=item_id,
                modality="text",
                fidelity="exact_text",
            )
            wb = self._record_write_back(
                SessionWriteBackEvent(
                    session_id=self._session_id,
                    call_id=self._call_id,
                    record_kind="user_transcript",
                    messages=(msg,),
                    fidelity="exact_text",
                    operation="append",
                    causal_index=causal,
                    item_id=item_id,
                )
            )
            self._side_events.append(wb)
            return wb
        return None

    # ── Tool call pairing & execution seam ───────────────────────────────────

    async def submit_tool_result(
        self,
        call_id: str,
        output: object,
        *,
        ok: bool = True,
        trigger_response: Optional[bool] = None,
    ) -> Tuple[RealtimeToolResultRecorded, Tuple[SessionWriteBackEvent, ...]]:
        """Submit the product's tool output back to the realtime model and prepare
        paired ``SessionWriteBackEvent`` record(s).

        Validates ``call_id`` against live pending calls (rejecting unknown,
        historical, or duplicate submissions). When a single model response
        issued multiple parallel tool calls and ``trigger_response is None``,
        waits until all pending calls in that response finish before sending
        ``response.create``.
        """
        if call_id in self._completed_tool_ids:
            raise DuplicateToolResultError(f"Tool result already submitted for call_id={call_id!r}")
        pending = self._pending_tools.pop(call_id, None)
        if pending is None:
            raise UnknownToolCallError(f"No pending live tool call found for call_id={call_id!r}")

        session = self._require_open_session()
        output_str = result_to_content(output)
        batch_key = pending.response_id or f"single:{call_id}"

        # Determine whether any sibling calls in the same response are still pending,
        # or whether the parent response is still actively streaming more tool calls.
        siblings_remaining = any(
            (p.response_id or f"single:{p.call_id}") == batch_key
            for p in self._pending_tools.values()
        )
        parent_still_streaming = (
            pending.response_id is not None and self._active_response_id == pending.response_id
        )
        if trigger_response is not None:
            should_respond = trigger_response
        elif self._policy.auto_respond_when_all_tools_done:
            if siblings_remaining or parent_still_streaming:
                should_respond = False
                if parent_still_streaming:
                    self._pending_auto_respond_batches.add(batch_key)
            else:
                should_respond = True
        else:
            should_respond = False

        await session.submit_tool_result(
            call_id,
            output_str,
            ok=ok,
            tool_name=pending.name,
            trigger_response=should_respond,
        )

        self._completed_tool_ids.add(call_id)
        self._tool_calls_completed += 1

        recorded = RealtimeToolResultRecorded(
            call_id=call_id,
            tool_name=pending.name,
            output=output_str,
            ok=ok,
        )
        tool_wb = SessionWriteBackEvent(
            session_id=self._session_id,
            call_id=self._call_id,
            record_kind="tool_result",
            messages=(
                make_tool_result_message(
                    call_id,
                    output_str,
                    call_id=self._call_id,
                    tool_name=pending.name,
                    ok=ok,
                    fidelity="exact_structured",
                ),
            ),
            fidelity="exact_structured",
            operation="append",
            causal_index=self._next_causal_index(),
            item_id=pending.item_id,
            tool_call_id=call_id,
        )

        emitted_wbs: List[SessionWriteBackEvent] = []
        if batch_key in self._flushed_tool_batches or self._active_response_id != pending.response_id:
            # Flush parent assistant(tool_calls=[...]) first if not yet emitted.
            emitted_wbs.extend(self._flush_tool_batch(batch_key))
            emitted_wbs.append(self._record_write_back(tool_wb))
        else:
            # Response is still streaming sibling tool calls; hold tool_result write-back
            # until response.done flushes assistant(tool_calls=[...]) so OpenAI pairing order holds.
            self._queued_tool_result_writebacks.setdefault(batch_key, []).append(tool_wb)

        self._side_events.append(recorded)
        for wb in emitted_wbs:
            self._side_events.append(wb)
        return recorded, tuple(emitted_wbs)

    async def dispatch_tool_call(
        self,
        event: RealtimeToolCallRequested,
        executor: ToolExecutor,
        ctx: ToolContext,
        *,
        trigger_response: Optional[bool] = None,
    ) -> ToolOutcome:
        """Optional helper bridging a live :class:`RealtimeToolCallRequested` to
        the framework's :class:`ToolExecutor` seam and submitting its outcome.
        """
        call: ToolCall = event.to_tool_call()
        outcome = await executor.execute(call, ctx)
        await self.submit_tool_result(
            event.call_id,
            outcome.value,
            ok=outcome.ok,
            trigger_response=trigger_response,
        )
        return outcome

    # ── Interruption / barge-in ──────────────────────────────────────────────

    async def interrupt(
        self,
        *,
        audio_end_ms: Optional[int] = None,
        heard_transcript: Optional[str] = None,
        item_id: Optional[str] = None,
        reason: str = "user_interrupt",
    ) -> Tuple[ResponseInterrupted, Optional[SessionWriteBackEvent]]:
        """Handle barge-in / user interruption.

        Cancels any active model response, optionally sends
        ``conversation.item.truncate`` when ``audio_end_ms`` is supplied and
        supported by the provider, optionally clears server output audio buffer,
        and emits an explicit interrupted assistant write-back record carrying
        fidelity metadata (including ``transcript_may_exceed_heard_audio`` when
        no client-aligned ``heard_transcript`` is available).
        """
        session = self._require_open_session()
        target_response_id = self._active_response_id
        target_item_id = item_id or self._active_assistant_key or self._last_assistant_item_id
        if target_item_id and target_item_id.startswith("resp:"):
            buf = self._assistant_turns.get(target_item_id)
            target_item_id = buf.item_id if buf is not None else None

        if target_response_id is not None and session.capabilities.supports_response_cancel:
            try:
                await session.cancel_response(response_id=target_response_id, reason=reason)
            except RealtimeUnsupportedOperationError:
                pass

        truncation_supported = session.capabilities.supports_item_truncate
        if (
            audio_end_ms is not None
            and target_item_id
            and self._policy.truncate_assistant_audio_on_interrupt
        ):
            if truncation_supported:
                try:
                    await session.truncate_assistant_audio(target_item_id, max(0, int(audio_end_ms)))
                except RealtimeUnsupportedOperationError:
                    truncation_supported = False
            else:
                truncation_supported = False

        if (
            self._policy.clear_output_audio_buffer_on_interrupt
            and session.capabilities.supports_output_audio_clear
        ):
            try:
                await session.clear_output_audio()
            except RealtimeUnsupportedOperationError:
                pass

        self._interruptions += 1
        interrupted_event = ResponseInterrupted(
            response_id=target_response_id,
            item_id=target_item_id,
            reason=reason,
            truncated_at_ms=audio_end_ms,
            truncation_supported=truncation_supported,
        )
        self._side_events.append(interrupted_event)

        wb = self._finalize_interrupted_assistant_turn(
            item_id=target_item_id,
            audio_end_ms=audio_end_ms,
            heard_transcript=heard_transcript,
        )
        if wb is not None:
            self._side_events.append(wb)
        return interrupted_event, wb

    # ── End call & cleanup for resuming normal conversation ──────────────────

    async def end_call(
        self,
        *,
        reason: RealtimeCloseReason = "call_ended",
        code: int = 1000,
        detail: str = "",
    ) -> RealtimeCallSummary:
        """Close the realtime session and flush any incomplete turns or unanswered
        tool calls so the product can safely resume normal text conversation on
        the same ``Session``.
        """
        final_write_backs = self._flush_all_on_end(reason=reason)
        if self._session is not None and self._session.is_open:
            await self._session.close(reason=reason, code=code, detail=detail)
        self._ended = True
        return RealtimeCallSummary(
            call_id=self._call_id,
            session_id=self._session_id,
            provider=self._client.provider,
            model=self._client.model,
            close_reason=reason,
            history_replay_report=self._history_report,
            write_back_count=self._write_back_count,
            tool_calls_completed=self._tool_calls_completed,
            tool_calls_aborted=self._tool_calls_aborted,
            interruptions=self._interruptions,
            final_write_backs=tuple(final_write_backs),
        )

    # ── Event stream processing ──────────────────────────────────────────────

    def _drain_side_events(self) -> List[RealtimeOutputEvent]:
        out: List[RealtimeOutputEvent] = []
        while self._side_events:
            out.append(self._side_events.popleft())
        return out

    async def events(self) -> AsyncIterator[RealtimeOutputEvent]:
        """Iterate all realtime events interleaved with bridge seam events.

        ``asyncio.CancelledError`` propagates unchanged.
        """
        if self._session is None:
            raise RealtimeSessionStateError("Call bridge.start() before iterating bridge.events()")

        for ev in self._drain_side_events():
            yield ev

        async for event in self._session.events():
            for ev in self._drain_side_events():
                yield ev

            # Filter/suppress any event that would accidentally re-execute a seeded historical tool.
            if isinstance(event, RealtimeToolCallRequested):
                if event.call_id in self._seeded_call_ids or event.call_id in self._seen_live_call_ids:
                    continue

            # Update bridge state BEFORE yielding ``event`` so callers reacting
            # inline inside ``async for ev in bridge.events():`` (e.g. calling
            # ``submit_tool_result`` or ``interrupt``) observe up-to-date state.
            derived = await self._handle_output_event(event)
            yield event

            for ev in derived:
                yield ev
            for ev in self._drain_side_events():
                yield ev

        # Flush any leftover buffered turns/tool calls on unexpected disconnect / clean close.
        if not self._ended:
            for wb in self._flush_all_on_end(
                reason=(self._session.close_reason or "server_close")
            ):
                yield wb
            self._ended = True

    def __aiter__(self) -> AsyncIterator[RealtimeOutputEvent]:
        return self.events()

    # ── Internal state transitions ───────────────────────────────────────────

    async def _handle_output_event(self, event: RealtimeOutputEvent) -> List[RealtimeOutputEvent]:
        emitted: List[RealtimeOutputEvent] = []

        if isinstance(event, UserSpeechStarted):
            if (
                self._active_response_id is not None
                and self._policy.cancel_active_response_on_user_speech
                and self._session is not None
                and self._session.is_open
            ):
                # Trigger automatic server-side cancel on barge-in (without fabricating audio_end_ms;
                # product can still call bridge.interrupt(audio_end_ms=...) with exact playback offset).
                try:
                    await self._session.cancel_response(
                        response_id=self._active_response_id,
                        reason="user_speech_started",
                    )
                except (RealtimeUnsupportedOperationError, RealtimeError):
                    pass
                self._interruptions += 1
                emitted.append(
                    ResponseInterrupted(
                        response_id=self._active_response_id,
                        item_id=self._last_assistant_item_id,
                        reason="user_speech_started",
                        truncated_at_ms=None,
                        truncation_supported=self._session.capabilities.supports_item_truncate,
                    )
                )
            return emitted

        if isinstance(event, InputAudioCommitted):
            if event.item_id:
                state = self._user_items.get(event.item_id)
                if state is None:
                    state = _UserItemState(
                        item_id=event.item_id,
                        previous_item_id=event.previous_item_id,
                        causal_index=self._next_causal_index(),
                    )
                    self._user_items[event.item_id] = state
                if self._policy.write_back_mode == "anchor_and_replace" and not state.anchored and state.completed_transcript is None:
                    state.anchored = True
                    msg = make_user_audio_placeholder_message(
                        call_id=self._call_id,
                        item_id=event.item_id,
                        previous_item_id=event.previous_item_id,
                    )
                    emitted.append(
                        self._record_write_back(
                            SessionWriteBackEvent(
                                session_id=self._session_id,
                                call_id=self._call_id,
                                record_kind="user_audio_placeholder",
                                messages=(msg,),
                                fidelity="pending_asr_transcript",
                                operation="append",
                                causal_index=state.causal_index,
                                item_id=event.item_id,
                                previous_item_id=event.previous_item_id,
                            )
                        )
                    )
            return emitted

        if isinstance(event, UserTranscriptDone):
            item_id = event.item_id or f"usr_{self._causal_seq}"
            state = self._user_items.get(item_id)
            if state is None:
                state = _UserItemState(
                    item_id=item_id,
                    previous_item_id=None,
                    causal_index=self._next_causal_index(),
                )
                self._user_items[item_id] = state
            # Deduplicate identical completed transcripts for the same item_id.
            if state.completed_transcript == event.transcript:
                return emitted
            was_anchored_or_emitted = state.anchored or state.completed_transcript is not None or state.failed
            state.completed_transcript = event.transcript
            state.failed = False
            fidelity: WriteBackFidelity = (
                "exact_text" if event.fidelity == "client_text" else "asr_transcript_only"
            )
            msg = make_user_transcript_message(
                event.transcript,
                call_id=self._call_id,
                item_id=item_id,
                previous_item_id=state.previous_item_id,
                modality="text" if event.fidelity == "client_text" else "audio",
                fidelity=fidelity,
            )
            emitted.append(
                self._record_write_back(
                    SessionWriteBackEvent(
                        session_id=self._session_id,
                        call_id=self._call_id,
                        record_kind="user_transcript",
                        messages=(msg,),
                        fidelity=fidelity,
                        operation="replace" if was_anchored_or_emitted else "append",
                        causal_index=state.causal_index,
                        item_id=item_id,
                        previous_item_id=state.previous_item_id,
                        replaces_item_id=item_id if was_anchored_or_emitted else None,
                        replaces_external_id=(
                            make_realtime_external_id(self._call_id, item_id)
                            if was_anchored_or_emitted
                            else None
                        ),
                    )
                )
            )
            return emitted

        if isinstance(event, UserTranscriptFailed):
            item_id = event.item_id
            if item_id and item_id in self._user_items:
                state = self._user_items[item_id]
                if not state.failed and state.completed_transcript is None:
                    state.failed = True
                    msg = make_user_transcript_message(
                        f"[User audio transcription failed: {event.error_message or event.error_code or 'unknown'}]",
                        call_id=self._call_id,
                        item_id=item_id,
                        previous_item_id=state.previous_item_id,
                        modality="audio",
                        fidelity="asr_failed",
                    )
                    emitted.append(
                        self._record_write_back(
                            SessionWriteBackEvent(
                                session_id=self._session_id,
                                call_id=self._call_id,
                                record_kind="user_transcript_failed",
                                messages=(msg,),
                                fidelity="asr_failed",
                                operation="replace" if state.anchored else "append",
                                causal_index=state.causal_index,
                                item_id=item_id,
                                previous_item_id=state.previous_item_id,
                                replaces_item_id=item_id if state.anchored else None,
                                replaces_external_id=(
                                    make_realtime_external_id(self._call_id, item_id)
                                    if state.anchored
                                    else None
                                ),
                            )
                        )
                    )
            return emitted

        if isinstance(event, ResponseStarted):
            self._active_response_id = event.response_id
            return emitted

        if isinstance(event, (AssistantTranscriptDelta, AssistantTextDelta)):
            key = self._assistant_buffer_key(event.item_id, event.response_id)
            modality: Literal["audio", "text"] = (
                "audio" if isinstance(event, AssistantTranscriptDelta) else "text"
            )
            buf = self._get_or_create_assistant_buffer(key, event.item_id, event.response_id, modality)
            buf.chunks.append(event.delta)
            self._active_assistant_key = key
            if event.item_id:
                self._last_assistant_item_id = event.item_id
            return emitted

        if isinstance(event, (AssistantTranscriptDone, AssistantTextDone)):
            key = self._assistant_buffer_key(event.item_id, event.response_id)
            is_audio = isinstance(event, AssistantTranscriptDone)
            text = event.transcript if isinstance(event, AssistantTranscriptDone) else event.text
            buf = self._get_or_create_assistant_buffer(
                key,
                event.item_id,
                event.response_id,
                "audio" if is_audio else "text",
            )
            if event.item_id:
                self._last_assistant_item_id = event.item_id
            # Deduplicate if already finalized with identical text.
            if buf.finalized and buf.text == text:
                return emitted
            buf.chunks = [text]
            was_emitted = buf.emitted_external_id is not None
            buf.finalized = True
            fidelity = (
                "truncated_on_interrupt"
                if buf.interrupted
                else ("assistant_transcript_only" if is_audio else "exact_text")
            )
            item_id = buf.item_id or f"asst_{buf.causal_index}"
            ext_id = make_realtime_external_id(self._call_id, item_id)
            buf.emitted_external_id = ext_id
            msg = make_assistant_transcript_message(
                text,
                call_id=self._call_id,
                item_id=item_id,
                response_id=buf.response_id,
                modality="audio" if is_audio else "text",
                fidelity=fidelity,
                interrupted=buf.interrupted,
                heard_audio_end_ms=buf.heard_audio_end_ms,
                transcript_may_exceed_heard_audio=buf.interrupted,
            )
            emitted.append(
                self._record_write_back(
                    SessionWriteBackEvent(
                        session_id=self._session_id,
                        call_id=self._call_id,
                        record_kind=(
                            "interrupted_assistant_transcript"
                            if buf.interrupted
                            else ("assistant_transcript" if is_audio else "assistant_text")
                        ),
                        messages=(msg,),
                        fidelity=fidelity,
                        operation="replace" if was_emitted else "append",
                        causal_index=buf.causal_index,
                        item_id=item_id,
                        replaces_item_id=item_id if was_emitted else None,
                        replaces_external_id=ext_id if was_emitted else None,
                        interrupted=buf.interrupted,
                        heard_audio_end_ms=buf.heard_audio_end_ms,
                        transcript_may_exceed_heard_audio=buf.interrupted,
                    )
                )
            )
            return emitted

        if isinstance(event, ConversationItemTruncated):
            buf = self._assistant_turns.get(event.item_id)
            if buf is not None:
                buf.interrupted = True
                buf.heard_audio_end_ms = event.audio_end_ms
            return emitted

        if isinstance(event, RealtimeToolCallRequested):
            self._seen_live_call_ids.add(event.call_id)
            pending = PendingToolCall(
                call_id=event.call_id,
                name=event.name,
                arguments=event.arguments,
                response_id=event.response_id or self._active_response_id,
                item_id=event.item_id,
                causal_index=self._next_causal_index(),
            )
            self._pending_tools[event.call_id] = pending
            batch_key = pending.response_id or f"single:{event.call_id}"
            self._response_tool_batches.setdefault(batch_key, []).append(pending)
            # If response_id is absent (some providers omit it), flush immediately.
            if pending.response_id is None:
                emitted.extend(self._flush_tool_batch(batch_key))
            return emitted

        if isinstance(event, ResponseDone):
            resp_id = event.response_id or self._active_response_id
            if resp_id == self._active_response_id:
                self._active_response_id = None
            # Flush partial assistant transcript if cancelled/incomplete before *.done arrived.
            if event.status in ("cancelled", "incomplete") and self._active_assistant_key is not None:
                buf = self._assistant_turns.get(self._active_assistant_key)
                if buf is not None and not buf.finalized and buf.text:
                    wb = self._finalize_interrupted_assistant_turn(
                        item_id=buf.item_id or self._active_assistant_key,
                        audio_end_ms=buf.heard_audio_end_ms,
                        heard_transcript=None,
                    )
                    if wb is not None:
                        emitted.append(wb)
            self._active_assistant_key = None
            # Flush any tool-call batch belonging to this completed response, followed by any
            # queued tool_result write-backs that arrived before response.done.
            if resp_id is not None:
                emitted.extend(self._flush_tool_batch(resp_id))
                if resp_id in self._pending_auto_respond_batches:
                    self._pending_auto_respond_batches.discard(resp_id)
                    still_pending = any(
                        (p.response_id or f"single:{p.call_id}") == resp_id
                        for p in self._pending_tools.values()
                    )
                    if not still_pending and self._session is not None and self._session.is_open:
                        await self._session.request_response()
            return emitted

        if isinstance(event, (AssistantAudioDone, RealtimeErrorEvent, RealtimeSessionEnded)):
            return emitted

        return emitted

    def _assistant_buffer_key(self, item_id: Optional[str], response_id: Optional[str]) -> str:
        if item_id:
            return item_id
        if response_id:
            return f"resp:{response_id}"
        return f"anon:{self._causal_seq}"

    def _get_or_create_assistant_buffer(
        self,
        key: str,
        item_id: Optional[str],
        response_id: Optional[str],
        modality: Literal["audio", "text"],
    ) -> _AssistantTurnBuffer:
        buf = self._assistant_turns.get(key)
        if buf is None:
            buf = _AssistantTurnBuffer(
                item_id=item_id,
                response_id=response_id or self._active_response_id,
                causal_index=self._next_causal_index(),
                modality=modality,
            )
            self._assistant_turns[key] = buf
        else:
            if item_id and not buf.item_id:
                buf.item_id = item_id
            if response_id and not buf.response_id:
                buf.response_id = response_id
        return buf

    def _finalize_interrupted_assistant_turn(
        self,
        *,
        item_id: Optional[str],
        audio_end_ms: Optional[int],
        heard_transcript: Optional[str],
    ) -> Optional[SessionWriteBackEvent]:
        buf: Optional[_AssistantTurnBuffer] = None
        if item_id and item_id in self._assistant_turns:
            buf = self._assistant_turns[item_id]
        elif self._active_assistant_key and self._active_assistant_key in self._assistant_turns:
            buf = self._assistant_turns[self._active_assistant_key]
        if buf is None:
            return None

        buf.interrupted = True
        if audio_end_ms is not None:
            buf.heard_audio_end_ms = audio_end_ms

        text = heard_transcript if heard_transcript is not None else buf.text
        if not text and buf.emitted_external_id is None:
            return None

        was_emitted = buf.emitted_external_id is not None
        buf.finalized = True
        resolved_item_id = buf.item_id or f"asst_{buf.causal_index}"
        ext_id = make_realtime_external_id(self._call_id, resolved_item_id)
        buf.emitted_external_id = ext_id
        fidelity: WriteBackFidelity = (
            "client_aligned_interrupt"
            if heard_transcript is not None
            else (
                "truncated_on_interrupt"
                if self._policy.mark_interrupted_transcript_fidelity
                else "assistant_transcript_only"
            )
        )
        may_exceed = heard_transcript is None
        msg = make_assistant_transcript_message(
            text,
            call_id=self._call_id,
            item_id=resolved_item_id,
            response_id=buf.response_id,
            modality=buf.modality,
            fidelity=fidelity,
            interrupted=True,
            heard_audio_end_ms=buf.heard_audio_end_ms,
            transcript_may_exceed_heard_audio=may_exceed,
        )
        return self._record_write_back(
            SessionWriteBackEvent(
                session_id=self._session_id,
                call_id=self._call_id,
                record_kind="interrupted_assistant_transcript",
                messages=(msg,),
                fidelity=fidelity,
                operation="replace" if was_emitted else "append",
                causal_index=buf.causal_index,
                item_id=resolved_item_id,
                replaces_item_id=resolved_item_id if was_emitted else None,
                replaces_external_id=ext_id if was_emitted else None,
                interrupted=True,
                heard_audio_end_ms=buf.heard_audio_end_ms,
                transcript_may_exceed_heard_audio=may_exceed,
            )
        )

    def _flush_tool_batch(self, batch_key: str) -> List[SessionWriteBackEvent]:
        out: List[SessionWriteBackEvent] = []
        if batch_key not in self._flushed_tool_batches:
            calls = self._response_tool_batches.get(batch_key)
            if calls:
                self._flushed_tool_batches.add(batch_key)
                tc_objs = [tool_call_from_realtime(c.call_id, c.name, c.arguments) for c in calls]
                msg = make_assistant_tool_calls_message(
                    tc_objs,
                    call_id=self._call_id,
                    response_id=calls[0].response_id,
                )
                out.append(
                    self._record_write_back(
                        SessionWriteBackEvent(
                            session_id=self._session_id,
                            call_id=self._call_id,
                            record_kind="assistant_tool_calls",
                            messages=(msg,),
                            fidelity="exact_structured",
                            operation="append",
                            causal_index=calls[0].causal_index,
                            tool_call_id=calls[0].call_id,
                        )
                    )
                )
        queued = self._queued_tool_result_writebacks.pop(batch_key, [])
        for wb in queued:
            out.append(self._record_write_back(wb))
        return out

    def _flush_all_on_end(self, *, reason: RealtimeCloseReason) -> List[SessionWriteBackEvent]:
        out: List[SessionWriteBackEvent] = []
        # 1. Flush any unfinished assistant turn buffer as interrupted.
        for key, buf in list(self._assistant_turns.items()):
            if not buf.finalized and buf.text:
                wb = self._finalize_interrupted_assistant_turn(
                    item_id=buf.item_id or key,
                    audio_end_ms=buf.heard_audio_end_ms,
                    heard_transcript=None,
                )
                if wb is not None:
                    out.append(wb)

        # 2. Flush any unflushed tool-call batches before handling unanswered tool calls.
        for batch_key in list(self._response_tool_batches.keys()):
            if batch_key not in self._flushed_tool_batches or batch_key in self._queued_tool_result_writebacks:
                out.extend(self._flush_tool_batch(batch_key))

        # 3. Handle still-pending tool calls so normal text chat resumption won't hit orphaned tool_calls.
        if self._pending_tools and self._policy.synthesize_aborted_tool_results_on_call_end:
            for call_id, pending in list(self._pending_tools.items()):
                self._pending_tools.pop(call_id, None)
                self._tool_calls_aborted += 1
                payload = json.dumps(
                    {
                        "aborted": True,
                        "reason": f"realtime_call_ended:{reason}",
                        "tool_name": pending.name,
                    },
                    ensure_ascii=False,
                )
                msg = make_tool_result_message(
                    call_id,
                    payload,
                    call_id=self._call_id,
                    tool_name=pending.name,
                    ok=False,
                    fidelity="synthetic_abort",
                )
                out.append(
                    self._record_write_back(
                        SessionWriteBackEvent(
                            session_id=self._session_id,
                            call_id=self._call_id,
                            record_kind="aborted_tool_result",
                            messages=(msg,),
                            fidelity="synthetic_abort",
                            operation="append",
                            causal_index=self._next_causal_index(),
                            tool_call_id=call_id,
                        )
                    )
                )
        return out


# Suppress unused import warning for asyncio (kept for future async helpers / type refs).
_ = asyncio

__all__ = [
    "UnknownToolCallError",
    "DuplicateToolResultError",
    "PendingToolCall",
    "RealtimeCallSummary",
    "RealtimeSessionBridge",
]
