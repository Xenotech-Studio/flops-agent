"""Session-aware realtime call bridge: history seeding, out-of-order ASR
reconciliation, atomic tool-call pairing, interruption handling, and a single
wakeable product write-back channel.

Architectural boundary
----------------------
``RealtimeSessionBridge`` connects one live :class:`RealtimeSession` to an
existing conversation's ``session_id`` WITHOUT owning or mutating product
storage, encryption keys, or ``RunPool`` scheduling:

1. **Read boundary**: Product supplies ``history_messages`` (e.g. from
   ``Database.load_messages`` / ``Session.messages``) plus optional
   ``CompactionRecord`` or summary text to :meth:`start`.
2. **Single write-back channel**: All :class:`SessionWriteBackEvent` frames flow
   through one wakeable async channel (:meth:`events`) carrying canonical
   OpenAI/``flops_agent`` message dicts, ``operation`` (``"append"`` or
   ``"replace"``), ``idempotency_key``, ``item_id``, ``previous_item_id``,
   ``causal_index``, and explicit fidelity markers. Methods such as
   :meth:`send_text`, :meth:`submit_tool_result`, and :meth:`interrupt` enqueue
   their write-backs once into that channel and NEVER double-emit via both
   return values and ``events()``.
3. **Tool pairing & failure safety**:
   - Pending tool calls stay in ``pending_tool_calls`` until wire delivery of
     ``function_call_output`` succeeds. Pre-send errors stay retryable;
     ambiguous transport errors mark ``delivery_uncertain=True`` and raise
     :class:`ToolResultDeliveryAmbiguousError` on blind retry to prevent
     duplicate side effects.
   - Tool batches write back atomically as paired ``tool_exchange`` message
     tuples ``(assistant(tool_calls=[...]), tool_1, ..., tool_k)`` so user
     barge-in or concurrent turns NEVER split ``assistant(tool_calls)`` from
     its ``role="tool"`` results.
4. **Concurrency boundary**: ``Runtime`` / ``RunPool`` enforces at most one
   active turn-based ``Run`` per ``session_id``. The product layer coordinates
   mutual exclusion between a realtime call and normal text runs.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Literal, Optional, Set, Tuple, cast

from flops_agent.engine.compaction import ProjectionConfig
from flops_agent.entities.contracts import ToolCall, ToolOutcome
from flops_agent.realtime.client import (
    RealtimeClient,
    RealtimeError,
    RealtimeSession,
    RealtimeSessionClosedError,
    RealtimeSessionStateError,
    RealtimeUnsupportedOperationError,
)
from flops_agent.realtime.config import (
    AudioFormat,
    InterruptionPolicy,
    RealtimeSessionConfig,
)
from flops_agent.realtime.events import (
    AssistantAudioDelta,
    AssistantAudioDone,
    AssistantTextDelta,
    AssistantTextDone,
    AssistantTranscriptDelta,
    AssistantTranscriptDone,
    ConversationItemTruncated,
    HistorySeedApplied,
    InputAudioCommitted,
    ProviderRawOutput,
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
    UserTranscriptDelta,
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
    """Raised when submitting a result more than once (or concurrently) for the same ``call_id``."""


class ToolResultDeliveryAmbiguousError(RealtimeError):
    """Raised when retrying a ``call_id`` whose prior wire submission failed mid-flight.

    The provider may have already accepted the ``function_call_output`` before
    the transport failed. Blindly retrying risks duplicate execution or protocol
    errors; callers must explicitly inspect state or opt in with
    ``allow_retry_after_uncertain_delivery=True``.
    """


@dataclass
class PendingToolCall:
    """In-flight live tool call awaiting product/executor output."""

    call_id: str
    name: str
    arguments: str
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    causal_index: int = 0
    batch_key: str = ""
    #: True if a previous wire send failed after transmission began (delivery outcome unknown).
    delivery_uncertain: bool = False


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
    #: Tool calls whose wire delivery or external execution status was unknown at call end
    #: (e.g. in-flight or mid-flight wire failure). Kept distinct from ``tool_calls_aborted``.
    tool_calls_uncertain: int = 0
    #: Write-back events produced during ``end_call`` that were NOT already yielded by ``events()``.
    final_write_backs: Tuple[SessionWriteBackEvent, ...] = ()


def _empty_str_list() -> List[str]:
    return []


@dataclass
class _AssistantTurnBuffer:
    item_id: Optional[str]
    response_id: Optional[str]
    causal_index: int
    modality: Literal["audio", "text"] = "audio"
    content_index: int = 0
    chunks: List[str] = field(default_factory=_empty_str_list)
    finalized: bool = False
    emitted_external_id: Optional[str] = None
    interrupted: bool = False
    client_aligned: bool = False
    heard_audio_end_ms: Optional[int] = None
    has_audio: bool = False

    @property
    def text(self) -> str:
        return "".join(self.chunks)


@dataclass
class _UserItemState:
    item_id: str
    previous_item_id: Optional[str]
    causal_index: int
    anchored: bool = False
    partial_chunks: List[str] = field(default_factory=_empty_str_list)
    completed_transcript: Optional[str] = None
    failed: bool = False
    finalized_on_end: bool = False


def _empty_pending_list() -> List[PendingToolCall]:
    return []


def _empty_result_dict() -> Dict[str, Dict[str, Any]]:
    return {}


@dataclass
class _ToolBatch:
    batch_key: str
    response_id: Optional[str]
    causal_index: int
    calls: List[PendingToolCall] = field(default_factory=_empty_pending_list)
    results: Dict[str, Dict[str, Any]] = field(default_factory=_empty_result_dict)
    sealed: bool = False
    flushed: bool = False

    def all_answered(self) -> bool:
        return bool(self.calls) and all(c.call_id in self.results for c in self.calls)


class RealtimeSessionBridge:
    """Coordinates one realtime call against an existing ``session_id``.

    Emits all underlying :class:`RealtimeOutputEvent` values together with
    :class:`HistorySeedApplied`, :class:`SessionWriteBackEvent`,
    :class:`RealtimeToolResultRecorded`, and :class:`ResponseInterrupted`
    through one wakeable event stream (:meth:`events`).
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
        self._seeded_call_ids: Set[str] = set()

        # Causal ordering & deduplication state
        self._causal_seq: int = 0
        self._wb_seq: int = 0
        self._user_items: Dict[str, _UserItemState] = {}
        # Keyed by (base_key, modality, content_index) so dual-modality text+audio_transcript
        # never concatenate into doubled text.
        self._assistant_turns: Dict[Tuple[str, Literal["audio", "text"], int], _AssistantTurnBuffer] = {}
        self._assistant_by_item_id: Dict[str, _AssistantTurnBuffer] = {}
        self._active_anon_keys: Dict[Tuple[Literal["audio", "text"], int], str] = {}

        # Active response & interruption isolation (never bleed previous turn into current turn!)
        self._active_response_id: Optional[str] = None
        self._current_response_assistant_item_id: Optional[str] = None
        self._current_response_assistant_key: Optional[Tuple[str, Literal["audio", "text"], int]] = None
        self._last_completed_audio_item_id: Optional[str] = None
        self._cancelled_response_ids: Set[str] = set()
        self._response_terminal_status: Dict[str, str] = {}

        # Tool call pairing & atomic batching state
        self._seen_live_call_ids: Set[str] = set()
        self._pending_tools: Dict[str, PendingToolCall] = {}
        self._in_flight_tool_ids: Set[str] = set()
        self._completed_tool_ids: Set[str] = set()
        self._aborted_tool_ids: Set[str] = set()
        self._tool_batches: Dict[str, _ToolBatch] = {}
        # Explicit single-source-of-truth auto-respond state machine:
        # "idle" | "awaiting_response_done" waiting on one specific target response id.
        self._auto_respond_state: Literal["idle", "awaiting_response_done"] = "idle"
        self._auto_respond_target_resp_id: Optional[str] = None

        # Unified wakeable event channel (FIFO deque popped 1-by-1 so undelivered items remain
        # safely recoverable by end_call() even when consumer breaks mid-burst).
        self._side_queue: Deque[RealtimeOutputEvent] = deque()
        self._side_wake: Optional[asyncio.Event] = None
        self._events_consumer_active: bool = False
        self._yielded_wb_keys: Set[str] = set()
        self._all_emitted_wb_keys: Set[str] = set()

        # Accounting
        self._write_back_count: int = 0
        self._tool_calls_completed: int = 0
        self._tool_calls_aborted: int = 0
        self._tool_calls_uncertain: int = 0
        self._interruptions: int = 0
        self._closing_or_ended: bool = False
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

    def _next_idempotency_key(self, tag: str) -> str:
        seq = self._wb_seq
        self._wb_seq += 1
        return f"{self._call_id}:{tag}:{seq}"

    def _record_write_back(self, ev: SessionWriteBackEvent) -> SessionWriteBackEvent:
        self._write_back_count += 1
        if ev.idempotency_key:
            self._all_emitted_wb_keys.add(ev.idempotency_key)
        return ev

    def _reset_auto_respond(self) -> None:
        self._auto_respond_state = "idle"
        self._auto_respond_target_resp_id = None

    def _enqueue_event(self, ev: RealtimeOutputEvent) -> None:
        self._side_queue.append(ev)
        if self._side_wake is not None:
            self._side_wake.set()

    def _pop_one_side_event(self) -> Optional[RealtimeOutputEvent]:
        """Atomically pop a SINGLE event from ``_side_queue`` right before yielding it,
        leaving all subsequent queued events safely inside ``_side_queue`` so an inline
        ``end_call(); break`` never loses queued write-backs."""
        if not self._side_queue:
            if self._side_wake is not None:
                self._side_wake.clear()
            return None
        ev = self._side_queue.popleft()
        if not self._side_queue and self._side_wake is not None:
            self._side_wake.clear()
        return ev

    def _has_pending_tools_for_response(self, response_id: str) -> bool:
        """Whether ``response_id`` itself still has unanswered live tool calls.

        Stale pending tools from an earlier cancelled/failed response are isolated
        by ``response_id`` and NEVER block a newer valid response's auto-respond.
        """
        return any(p.response_id == response_id for p in self._pending_tools.values())

    def drain_undelivered_write_backs(self) -> Tuple[SessionWriteBackEvent, ...]:
        """Collect any queued :class:`SessionWriteBackEvent` items not yet consumed by :meth:`events`.

        Each returned event is marked delivered so it will never be emitted a second time.
        """
        out: List[SessionWriteBackEvent] = []
        remaining: Deque[RealtimeOutputEvent] = deque()
        while self._side_queue:
            ev = self._side_queue.popleft()
            if isinstance(ev, SessionWriteBackEvent):
                if ev.idempotency_key not in self._yielded_wb_keys:
                    self._yielded_wb_keys.add(ev.idempotency_key)
                    out.append(ev)
            else:
                remaining.append(ev)
        self._side_queue = remaining
        if not self._side_queue and self._side_wake is not None:
            self._side_wake.clear()
        return tuple(out)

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
            audio_lossless=not seed.contains_unrecoverable_audio,
            lossless=seed.lossless and len(seed.warnings) == 0,
            warnings=seed.warnings,
            seeded_call_ids=seed.seeded_call_ids,
        )
        self._history_report = report
        self._enqueue_event(HistorySeedApplied(report=report))
        return report

    def _require_open_session(self) -> RealtimeSession:
        if self._closing_or_ended or self._ended:
            raise RealtimeSessionClosedError("RealtimeSessionBridge is closing or has already ended")
        if self._session is None or not self._session.is_open:
            raise RealtimeSessionClosedError("RealtimeSessionBridge does not have an open session")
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
        record_in_session: bool = False,
        caption: str = "[Image frame sent during realtime call]",
    ) -> Optional[str]:
        """Forward an image/video frame to the realtime session.

        By default ``record_in_session=False`` (continuous video frames should
        not flood conversation history). Pass ``record_in_session=True`` for a
        deliberate single image snapshot to emit a user placeholder write-back
        event onto :meth:`events`.
        """
        await self._require_open_session().append_image(image, mime_type=mime_type, detail=detail)
        if self._closing_or_ended or self._ended:
            raise RealtimeSessionClosedError("Realtime call ended while image upload was in flight")
        if record_in_session:
            item_id = f"img_{uuid.uuid4().hex[:10]}"
            causal = self._next_causal_index()
            msg = make_user_transcript_message(
                caption,
                call_id=self._call_id,
                item_id=item_id,
                modality="image",
                fidelity="media_placeholder",
            )
            wb = self._record_write_back(
                SessionWriteBackEvent(
                    session_id=self._session_id,
                    call_id=self._call_id,
                    record_kind="user_image_placeholder",
                    messages=(msg,),
                    fidelity="media_placeholder",
                    operation="append",
                    idempotency_key=self._next_idempotency_key(f"img:{item_id}"),
                    causal_index=causal,
                    item_id=item_id,
                )
            )
            self._enqueue_event(wb)
            return item_id
        return None

    async def send_text(
        self,
        text: str,
        *,
        role: Literal["user", "system"] = "user",
        item_id: Optional[str] = None,
        trigger_response: bool = True,
    ) -> str:
        """Send a live text message during the call (passing ``item_id`` to the provider).

        For ``role="user"``, enqueues one ``SessionWriteBackEvent`` onto
        :meth:`events` (never double-emitted) and returns the ``item_id``.
        """
        session = self._require_open_session()
        resolved_id = item_id or f"txt_{uuid.uuid4().hex[:10]}"
        await session.send_text(
            text,
            role=role,
            item_id=resolved_id,
            trigger_response=trigger_response,
        )
        if self._closing_or_ended or self._ended:
            raise RealtimeSessionClosedError("Realtime call ended while send_text was in flight")
        if trigger_response:
            self._reset_auto_respond()
        if role == "user":
            causal = self._next_causal_index()
            msg = make_user_transcript_message(
                text,
                call_id=self._call_id,
                item_id=resolved_id,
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
                    idempotency_key=self._next_idempotency_key(f"txt:{resolved_id}"),
                    causal_index=causal,
                    item_id=resolved_id,
                )
            )
            self._enqueue_event(wb)
        return resolved_id

    # ── Tool call pairing & execution seam ───────────────────────────────────

    async def submit_tool_result(
        self,
        call_id: str,
        output: object,
        *,
        ok: bool = True,
        trigger_response: Optional[bool] = None,
        allow_retry_after_uncertain_delivery: bool = False,
    ) -> RealtimeToolResultRecorded:
        """Submit the product's tool output back to the realtime model.

        Safety & single-channel semantics
        ---------------------------------
        - Never removes ``call_id`` from ``pending_tool_calls`` before wire
          delivery of ``function_call_output`` succeeds.
        - Rejects concurrent or duplicate submissions with
          :class:`DuplicateToolResultError`.
        - If a prior wire send failed mid-flight (delivery outcome unknown),
          marks ``pending.delivery_uncertain = True`` and rejects blind retries
          with :class:`ToolResultDeliveryAmbiguousError` unless the caller
          explicitly opts in with ``allow_retry_after_uncertain_delivery=True``.
        - Separates ``function_call_output`` delivery from ``response.create``
          so a failure on ``response.create`` does NOT corrupt tool pairing.
        - Emits :class:`RealtimeToolResultRecorded` and (once the batch is
          complete and sealed) ONE atomic paired ``tool_exchange``
          :class:`SessionWriteBackEvent` solely through :meth:`events`.
        """
        if self._closing_or_ended or self._ended:
            raise RealtimeSessionClosedError("RealtimeSessionBridge is closing or has already ended")
        if call_id in self._completed_tool_ids:
            raise DuplicateToolResultError(f"Tool result already submitted for call_id={call_id!r}")
        if call_id in self._aborted_tool_ids:
            raise RealtimeSessionClosedError(f"Tool call {call_id!r} was already aborted at call end")
        if call_id in self._in_flight_tool_ids:
            raise DuplicateToolResultError(
                f"Tool result submission is already in flight for call_id={call_id!r}"
            )
        pending = self._pending_tools.get(call_id)
        if pending is None:
            raise UnknownToolCallError(f"No pending live tool call found for call_id={call_id!r}")
        if pending.delivery_uncertain and not allow_retry_after_uncertain_delivery:
            raise ToolResultDeliveryAmbiguousError(
                f"Previous wire submission for call_id={call_id!r} failed mid-flight; "
                "delivery outcome is uncertain. Inspect provider state or pass "
                "allow_retry_after_uncertain_delivery=True to explicitly retry."
            )

        session = self._require_open_session()
        output_str = result_to_content(output)

        # Step A: Deliver function_call_output WITHOUT triggering response.create yet.
        self._in_flight_tool_ids.add(call_id)
        try:
            await session.submit_tool_result(
                call_id,
                output_str,
                ok=ok,
                tool_name=pending.name,
                trigger_response=False,
            )
        except (RealtimeUnsupportedOperationError, RealtimeSessionClosedError):
            self._in_flight_tool_ids.discard(call_id)
            raise
        except BaseException:
            self._in_flight_tool_ids.discard(call_id)
            if call_id not in self._aborted_tool_ids and not self._ended:
                pending.delivery_uncertain = True
            raise

        self._in_flight_tool_ids.discard(call_id)
        # Concurrency guard: if end_call() finalized/aborted this call while Step A was
        # awaiting wire I/O, do NOT double-count, double-write, or trigger a new response!
        if call_id in self._aborted_tool_ids or self._closing_or_ended or self._ended:
            raise RealtimeSessionClosedError(
                f"Realtime call ended while tool result for call_id={call_id!r} was in flight"
            )

        # Step A succeeded and call is still live: atomically commit local pairing state.
        self._pending_tools.pop(call_id, None)
        self._completed_tool_ids.add(call_id)
        self._tool_calls_completed += 1

        batch_key = pending.batch_key or pending.response_id or f"single:{call_id}"
        batch = self._tool_batches.get(batch_key)
        if batch is None:
            batch = _ToolBatch(
                batch_key=batch_key,
                response_id=pending.response_id,
                causal_index=pending.causal_index,
                calls=[pending],
                sealed=True,
            )
            self._tool_batches[batch_key] = batch

        batch.results[call_id] = make_tool_result_message(
            call_id,
            output_str,
            call_id=self._call_id,
            tool_name=pending.name,
            ok=ok,
            fidelity="exact_structured",
        )

        recorded = RealtimeToolResultRecorded(
            call_id=call_id,
            tool_name=pending.name,
            output=output_str,
            ok=ok,
        )
        self._enqueue_event(recorded)

        # Flush the atomic paired exchange only once the batch is sealed AND all sibling calls answered.
        if batch.sealed and batch.all_answered() and not batch.flushed:
            wb = self._flush_tool_batch_atomic(batch)
            if wb is not None:
                self._enqueue_event(wb)

        # Step B: Decide whether to send response.create (ONLY after Step A succeeded!).
        siblings_remaining = any(
            (p.batch_key or p.response_id or f"single:{p.call_id}") == batch_key
            for p in self._pending_tools.values()
        )
        orig_status = (
            self._response_terminal_status.get(pending.response_id)
            if pending.response_id is not None
            else None
        )
        orig_aborted = orig_status in ("cancelled", "failed", "incomplete")

        should_respond = False
        if trigger_response is True:
            self._reset_auto_respond()
            should_respond = True
        elif trigger_response is None and self._policy.auto_respond_when_all_tools_done:
            if siblings_remaining or orig_aborted:
                should_respond = False
            elif self._active_response_id is not None:
                # Either parent response r1 is still streaming OR a newer response r2 is
                # currently active: wait on THAT specific active response id and NEVER fire
                # response.create while any response is active!
                self._auto_respond_state = "awaiting_response_done"
                self._auto_respond_target_resp_id = self._active_response_id
                should_respond = False
            else:
                # Triggering a new response now satisfies all previously delivered tool outputs.
                self._reset_auto_respond()
                should_respond = True

        if should_respond:
            await session.request_response()

        return recorded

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
        if self._closing_or_ended or self._ended:
            raise RealtimeSessionClosedError("RealtimeSessionBridge is closing or has already ended")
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
    ) -> ResponseInterrupted:
        """Handle barge-in / user interruption.

        Safety guarantees
        -----------------
        - When a response is active, NEVER falls back to an older completed
          turn's ``item_id`` if the current response has not yet emitted an
          assistant ``item_id``.
        - Only sends ``conversation.item.truncate`` when the target item is an
          audio item (never truncates text-only items) and provider declares
          ``supports_item_truncate``.
        - Locks ``client_aligned`` when ``heard_transcript`` is supplied so
          in-flight server ``AssistantTranscriptDone`` frames cannot overwrite
          or wipe the client-aligned text.
        - Emits :class:`ResponseInterrupted` and any resulting
          :class:`SessionWriteBackEvent` solely through :meth:`events`.
        """
        session = self._require_open_session()
        target_response_id = self._active_response_id

        # Resolve target item_id strictly without bleeding into an older completed turn.
        if item_id is not None:
            target_item_id: Optional[str] = item_id
        elif self._active_response_id is not None:
            target_item_id = self._current_response_assistant_item_id
        else:
            target_item_id = self._last_completed_audio_item_id

        if (
            target_response_id is not None
            and target_response_id not in self._cancelled_response_ids
            and session.capabilities.supports_response_cancel
        ):
            self._cancelled_response_ids.add(target_response_id)
            try:
                await session.cancel_response(response_id=target_response_id, reason=reason)
            except RealtimeUnsupportedOperationError:
                pass

        # Locate buffer to verify modality before attempting audio truncation.
        target_buf = self._find_assistant_buffer_for_interrupt(target_item_id)
        is_audio_target = (
            True
            if target_buf is None
            else (target_buf.modality == "audio" or target_buf.has_audio)
        )

        truncation_supported = session.capabilities.supports_item_truncate
        if (
            audio_end_ms is not None
            and target_item_id
            and is_audio_target
            and self._policy.truncate_assistant_audio_on_interrupt
        ):
            if truncation_supported:
                try:
                    await session.truncate_assistant_audio(target_item_id, max(0, int(audio_end_ms)))
                except RealtimeUnsupportedOperationError:
                    truncation_supported = False
            else:
                truncation_supported = False
        elif not is_audio_target:
            truncation_supported = False

        if (
            self._policy.clear_output_audio_buffer_on_interrupt
            and session.capabilities.supports_output_audio_clear
        ):
            try:
                await session.clear_output_audio()
            except RealtimeUnsupportedOperationError:
                pass

        if self._closing_or_ended or self._ended:
            raise RealtimeSessionClosedError("Realtime call ended while interrupt was in flight")
        self._reset_auto_respond()
        self._interruptions += 1
        interrupted_event = ResponseInterrupted(
            response_id=target_response_id,
            item_id=target_item_id,
            reason=reason,
            truncated_at_ms=audio_end_ms if is_audio_target else None,
            truncation_supported=truncation_supported,
        )
        self._enqueue_event(interrupted_event)

        wb = self._finalize_interrupted_assistant_turn(
            target_buf=target_buf,
            item_id=target_item_id,
            audio_end_ms=audio_end_ms if is_audio_target else None,
            heard_transcript=heard_transcript,
        )
        if wb is not None:
            self._enqueue_event(wb)
        return interrupted_event

    # ── End call & cleanup for resuming normal conversation ──────────────────

    async def end_call(
        self,
        *,
        reason: RealtimeCloseReason = "call_ended",
        code: int = 1000,
        detail: str = "",
        emit_to_events: bool = False,
    ) -> RealtimeCallSummary:
        """Close the realtime session and flush any incomplete turns, unresolved
        ASR placeholders, or unanswered tool calls so the product can safely
        resume normal text conversation on the same ``Session``.

        Terminal write-back delivery contract
        -------------------------------------
        - Default (``emit_to_events=False``): ``end_call()`` atomically drains
          all undelivered queued write-backs plus terminal end-of-call flushes,
          marks their ``idempotency_key`` as delivered (so ``events()`` will
          NEVER duplicate them even if it keeps running to EOF), and returns
          them in :attr:`RealtimeCallSummary.final_write_backs`. This makes
          calling ``summary = await bridge.end_call(); break`` inside
          ``async for ev in bridge.events():`` completely lossless without
          needing to continue reading a stopped iterator.
        - Opt-in (``emit_to_events=True``): when ``events()`` has an active
          consumer, enqueues terminal write-backs onto ``events()`` instead and
          returns ``final_write_backs=()``. If no consumer is active, falls
          back to returning them in ``final_write_backs`` so nothing is lost.
        - Always invokes ``session.close()`` idempotently (including after
          ``events()`` cancellation or transport failure) so sockets never leak.
        """
        self._closing_or_ended = True
        self._reset_auto_respond()
        final_wbs = self._flush_all_on_end(reason=reason)

        if emit_to_events and self._events_consumer_active:
            for wb in final_wbs:
                self._enqueue_event(wb)
            undelivered: Tuple[SessionWriteBackEvent, ...] = ()
        else:
            pre = list(self.drain_undelivered_write_backs())
            extra: List[SessionWriteBackEvent] = []
            for wb in final_wbs:
                if wb.idempotency_key not in self._yielded_wb_keys:
                    self._yielded_wb_keys.add(wb.idempotency_key)
                    extra.append(wb)
            undelivered = tuple(pre + extra)
        if self._side_wake is not None:
            self._side_wake.set()

        if self._session is not None:
            await self._session.close(reason=reason, code=code, detail=detail)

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
            tool_calls_uncertain=self._tool_calls_uncertain,
            final_write_backs=undelivered,
        )

    # ── Unified wakeable event stream ────────────────────────────────────────

    def _should_yield_event(self, ev: RealtimeOutputEvent) -> bool:
        if isinstance(ev, SessionWriteBackEvent):
            if ev.idempotency_key and ev.idempotency_key in self._yielded_wb_keys:
                return False
            if ev.idempotency_key:
                self._yielded_wb_keys.add(ev.idempotency_key)
        return True

    async def events(self) -> AsyncIterator[RealtimeOutputEvent]:
        """Iterate all realtime events interleaved with bridge seam events.

        Pulls one underlying session event at a time (preventing eager race-ahead
        past inline handlers) while concurrently racing against an internal
        wakeup signal so events enqueued by ``send_text``, ``submit_tool_result``,
        ``interrupt``, and ``end_call`` wake the consumer immediately even while
        the underlying WebSocket is idle, and are always drained before exit.
        ``asyncio.CancelledError`` propagates unchanged.
        """
        if self._session is None:
            raise RealtimeSessionStateError("Call bridge.start() before iterating bridge.events()")
        if self._events_consumer_active:
            raise RealtimeSessionStateError("RealtimeSessionBridge.events() supports a single active consumer")

        wake = asyncio.Event()
        self._side_wake = wake
        if self._side_queue:
            wake.set()
        self._events_consumer_active = True

        session = self._session
        session_iter = session.events().__aiter__()
        next_task: Optional[asyncio.Task[RealtimeOutputEvent]] = None
        wake_task: Optional[asyncio.Task[bool]] = None

        async def _next_event() -> RealtimeOutputEvent:
            return await session_iter.__anext__()

        try:
            while True:
                # 1. Drain any already-queued side events ONE AT A TIME so calling
                #    ``end_call(); break`` on event #0 leaves event #1..N in _side_queue!
                while True:
                    side_ev = self._pop_one_side_event()
                    if side_ev is None:
                        break
                    if self._should_yield_event(side_ev):
                        yield side_ev

                # 2. Ensure one pending pull from the underlying session stream.
                if next_task is None:
                    next_task = asyncio.create_task(_next_event())

                # 3. Race session event against side-event wakeup (so concurrent callers wake idle loop!).
                wake_task = asyncio.create_task(wake.wait())
                done, _ = await asyncio.wait(
                    {next_task, wake_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if wake_task in done:
                    wake_task = None
                    while True:
                        side_ev = self._pop_one_side_event()
                        if side_ev is None:
                            break
                        if self._should_yield_event(side_ev):
                            yield side_ev
                else:
                    wake_task.cancel()
                    try:
                        await wake_task
                    except asyncio.CancelledError:
                        pass
                    wake_task = None

                if next_task in done:
                    completed = next_task
                    next_task = None
                    try:
                        event = completed.result()
                    except StopAsyncIteration:
                        break

                    # Hard closure boundary: once end_call() has initiated shutdown,
                    # NEVER process or yield residual non-terminal inbound events
                    # arriving while ws.close() is still completing (prevents post-hangup
                    # tool execution and undelivered state after final_write_backs).
                    if self._closing_or_ended:
                        if isinstance(event, RealtimeSessionEnded):
                            while True:
                                side_ev = self._pop_one_side_event()
                                if side_ev is None:
                                    break
                                if self._should_yield_event(side_ev):
                                    yield side_ev
                            if self._should_yield_event(event):
                                yield event
                            break
                        continue

                    if isinstance(event, RealtimeToolCallRequested):
                        if event.call_id in self._seeded_call_ids or event.call_id in self._seen_live_call_ids:
                            continue

                    # Update bridge state and place ALL derived events onto _side_queue BEFORE
                    # yielding ``event``! Combined with 1-by-1 popping below, an inline
                    # ``end_call(); break`` on ``event`` OR on any earlier side event leaves all
                    # remaining write-backs safely in _side_queue for end_call() to return.
                    derived = await self._handle_output_event(event)
                    for d_ev in derived:
                        self._enqueue_event(d_ev)
                    if self._should_yield_event(event):
                        yield event
                    while True:
                        side_ev = self._pop_one_side_event()
                        if side_ev is None:
                            break
                        if self._should_yield_event(side_ev):
                            yield side_ev

            # Drain any side events pushed just before EOF, then flush end-of-call cleanup.
            while True:
                side_ev = self._pop_one_side_event()
                if side_ev is None:
                    break
                if self._should_yield_event(side_ev):
                    yield side_ev
            for wb in self._flush_all_on_end(reason=(session.close_reason or "server_close")):
                self._enqueue_event(wb)
            while True:
                side_ev = self._pop_one_side_event()
                if side_ev is None:
                    break
                if self._should_yield_event(side_ev):
                    yield side_ev
        except asyncio.CancelledError:
            raise
        finally:
            for t in (next_task, wake_task):
                if t is not None and not t.done():
                    t.cancel()
                    try:
                        await t
                    except BaseException:
                        pass
            self._events_consumer_active = False
            self._side_wake = None

    def __aiter__(self) -> AsyncIterator[RealtimeOutputEvent]:
        return self.events()

    # ── Internal state transitions ───────────────────────────────────────────

    async def _handle_output_event(self, event: RealtimeOutputEvent) -> List[RealtimeOutputEvent]:
        emitted: List[RealtimeOutputEvent] = []
        if self._closing_or_ended:
            return emitted

        if isinstance(event, ProviderRawOutput):
            if event.event_type == "response.output_item.added":
                raw_item = event.payload.get("item")
                if isinstance(raw_item, dict):
                    item_dict = cast(Dict[str, Any], raw_item)
                    if item_dict.get("type") == "message" and item_dict.get("role") == "assistant":
                        raw_id = item_dict.get("id")
                        if isinstance(raw_id, str) and raw_id:
                            self._current_response_assistant_item_id = raw_id
            return emitted

        if isinstance(event, UserSpeechStarted):
            # User started speaking a fresh turn; discard any stale deferred auto-respond.
            self._reset_auto_respond()
            if (
                self._active_response_id is not None
                and self._active_response_id not in self._cancelled_response_ids
                and self._policy.cancel_active_response_on_user_speech
                and self._session is not None
                and self._session.is_open
            ):
                self._cancelled_response_ids.add(self._active_response_id)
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
                        # Never report a stale previous turn's item_id for the active response!
                        item_id=self._current_response_assistant_item_id,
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
                if (
                    self._policy.write_back_mode == "anchor_and_replace"
                    and not state.anchored
                    and state.completed_transcript is None
                ):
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
                                idempotency_key=self._next_idempotency_key(f"u_anchor:{event.item_id}"),
                                causal_index=state.causal_index,
                                item_id=event.item_id,
                                previous_item_id=event.previous_item_id,
                            )
                        )
                    )
            return emitted

        if isinstance(event, UserTranscriptDelta):
            if event.item_id:
                state = self._user_items.get(event.item_id)
                if state is None:
                    state = _UserItemState(
                        item_id=event.item_id,
                        previous_item_id=None,
                        causal_index=self._next_causal_index(),
                    )
                    self._user_items[event.item_id] = state
                state.partial_chunks.append(event.delta)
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
            if state.completed_transcript == event.transcript:
                return emitted
            was_anchored_or_emitted = (
                state.anchored
                or state.completed_transcript is not None
                or state.failed
                or state.finalized_on_end
            )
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
                        idempotency_key=self._next_idempotency_key(f"u_done:{item_id}"),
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
                                idempotency_key=self._next_idempotency_key(f"u_fail:{item_id}"),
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
            # A new response started by the server already observes all previously submitted
            # tool outputs; supersede any deferred auto-respond aimed at an older response.
            if (
                self._auto_respond_state == "awaiting_response_done"
                and self._auto_respond_target_resp_id != event.response_id
            ):
                self._reset_auto_respond()
            self._active_response_id = event.response_id
            self._current_response_assistant_item_id = None
            self._current_response_assistant_key = None
            self._active_anon_keys.clear()
            return emitted

        if isinstance(event, AssistantAudioDelta):
            key = self._assistant_buffer_key(event.item_id, event.response_id, "audio", event.content_index)
            buf = self._get_or_create_assistant_buffer(
                key, event.item_id, event.response_id, "audio", event.content_index
            )
            buf.has_audio = True
            self._current_response_assistant_key = key
            if event.item_id:
                self._current_response_assistant_item_id = event.item_id
            return emitted

        if isinstance(event, (AssistantTranscriptDelta, AssistantTextDelta)):
            modality: Literal["audio", "text"] = (
                "audio" if isinstance(event, AssistantTranscriptDelta) else "text"
            )
            key = self._assistant_buffer_key(event.item_id, event.response_id, modality, event.content_index)
            buf = self._get_or_create_assistant_buffer(
                key, event.item_id, event.response_id, modality, event.content_index
            )
            if modality == "audio":
                buf.has_audio = True
            if not buf.client_aligned:
                buf.chunks.append(event.delta)
            self._current_response_assistant_key = key
            if event.item_id:
                self._current_response_assistant_item_id = event.item_id
            return emitted

        if isinstance(event, (AssistantTranscriptDone, AssistantTextDone)):
            is_audio = isinstance(event, AssistantTranscriptDone)
            modality = "audio" if is_audio else "text"
            text = event.transcript if isinstance(event, AssistantTranscriptDone) else event.text
            key = self._assistant_buffer_key(event.item_id, event.response_id, modality, event.content_index)
            buf = self._get_or_create_assistant_buffer(
                key, event.item_id, event.response_id, modality, event.content_index
            )
            if is_audio:
                buf.has_audio = True
            if event.item_id:
                self._current_response_assistant_item_id = event.item_id

            # Guard 1: Never overwrite client-aligned interrupted text with late server done!
            if buf.client_aligned:
                return emitted
            # Guard 2: Never wipe already-persisted/buffered interrupted text with empty post-cancel done!
            if buf.interrupted and not text and buf.text:
                return emitted
            # Guard 3: Never replace an already-emitted interrupted transcript with a longer unheard server transcript!
            if buf.interrupted and buf.emitted_external_id is not None:
                return emitted
            # Guard 4: Same-item_id dual-modality (e.g. Qwen text + audio_transcript) merge!
            # NEVER emit two assistant messages with the same external_id.
            merged_replaces_ext: Optional[str] = None
            alternate_text_meta: Optional[str] = None
            if event.item_id and event.item_id in self._assistant_by_item_id:
                existing = self._assistant_by_item_id[event.item_id]
                if existing is not buf:
                    if existing.client_aligned or existing.interrupted:
                        buf.finalized = True
                        buf.interrupted = True
                        buf.client_aligned = existing.client_aligned
                        return emitted
                    if existing.finalized and existing.emitted_external_id is not None:
                        if existing.text == text or not text:
                            buf.finalized = True
                            buf.emitted_external_id = existing.emitted_external_id
                            return emitted
                        # Spoken audio_transcript is canonical when text already arrived first ->
                        # upgrade the single canonical message in place via operation="replace"
                        # while preserving the text modality variant in fidelity metadata!
                        if is_audio and existing.modality == "text":
                            merged_replaces_ext = existing.emitted_external_id
                            alternate_text_meta = existing.text
                        else:
                            # Audio already emitted; keep spoken audio canonical unless it was empty.
                            if existing.text:
                                buf.finalized = True
                                buf.emitted_external_id = existing.emitted_external_id
                                return emitted
                            merged_replaces_ext = existing.emitted_external_id
            # Guard 5: Exact duplicate done on same buffer.
            if buf.finalized and buf.text == text:
                return emitted

            buf.chunks = [text]
            was_emitted = (buf.emitted_external_id is not None) or (merged_replaces_ext is not None)
            buf.finalized = True
            if is_audio and buf.item_id:
                self._last_completed_audio_item_id = buf.item_id

            fidelity: WriteBackFidelity = (
                "truncated_on_interrupt"
                if buf.interrupted
                else ("assistant_transcript_only" if is_audio else "exact_text")
            )
            resolved_item_id = buf.item_id or f"asst_{buf.causal_index}"
            ext_id = merged_replaces_ext or make_realtime_external_id(self._call_id, resolved_item_id)
            buf.emitted_external_id = ext_id
            if buf.item_id:
                self._assistant_by_item_id[buf.item_id] = buf
            msg = make_assistant_transcript_message(
                text,
                call_id=self._call_id,
                item_id=resolved_item_id,
                response_id=buf.response_id,
                modality=modality,
                fidelity=fidelity,
                interrupted=buf.interrupted,
                heard_audio_end_ms=buf.heard_audio_end_ms,
                transcript_may_exceed_heard_audio=buf.interrupted,
            )
            if alternate_text_meta is not None:
                rt_meta = cast(Dict[str, Any], msg["realtime"])
                rt_meta["dual_modality_diverged"] = True
                rt_meta["text_modality_content"] = alternate_text_meta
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
                        idempotency_key=self._next_idempotency_key(f"a_done:{resolved_item_id}"),
                        causal_index=buf.causal_index,
                        item_id=resolved_item_id,
                        replaces_item_id=resolved_item_id if was_emitted else None,
                        replaces_external_id=ext_id if was_emitted else None,
                        interrupted=buf.interrupted,
                        heard_audio_end_ms=buf.heard_audio_end_ms,
                        transcript_may_exceed_heard_audio=buf.interrupted,
                    )
                )
            )
            return emitted

        if isinstance(event, ConversationItemTruncated):
            buf = self._find_assistant_buffer_for_interrupt(event.item_id)
            if buf is not None:
                buf.interrupted = True
                buf.heard_audio_end_ms = event.audio_end_ms
            return emitted

        if isinstance(event, RealtimeToolCallRequested):
            self._seen_live_call_ids.add(event.call_id)
            resp_id = event.response_id or self._active_response_id
            base_key = resp_id or f"single:{event.call_id}"
            existing_batch = self._tool_batches.get(base_key)
            if existing_batch is not None and existing_batch.flushed:
                # Late sibling arrived after batch already flushed: open a new isolated batch so
                # its assistant(tool_calls) is NEVER dropped and its tool result is NEVER orphaned!
                batch_key = f"{base_key}:late:{event.call_id}"
            else:
                batch_key = base_key

            pending = PendingToolCall(
                call_id=event.call_id,
                name=event.name,
                arguments=event.arguments,
                response_id=resp_id,
                item_id=event.item_id,
                causal_index=self._next_causal_index(),
                batch_key=batch_key,
            )
            self._pending_tools[event.call_id] = pending
            batch = self._tool_batches.get(batch_key)
            if batch is None:
                batch = _ToolBatch(
                    batch_key=batch_key,
                    response_id=resp_id,
                    causal_index=pending.causal_index,
                    # If no response_id (or response is not actively streaming), seal immediately.
                    sealed=(resp_id is None or self._active_response_id != resp_id),
                )
                self._tool_batches[batch_key] = batch
            batch.calls.append(pending)
            return emitted

        if isinstance(event, ResponseDone):
            resp_id = event.response_id or self._active_response_id
            # Only clear active-response tracking when this ResponseDone matches the currently
            # active response! A late ResponseDone(r1) arriving AFTER ResponseStarted(r2) +
            # AssistantAudioDelta(r2) MUST NEVER wipe r2's active item or active response state.
            is_current_response = (
                (resp_id is None)
                or (self._active_response_id is None)
                or (self._active_response_id == resp_id)
            )
            if is_current_response and resp_id == self._active_response_id:
                self._active_response_id = None

            # Flush ALL unfinalized assistant turns belonging ONLY to THIS cancelled/incomplete
            # response (never touching a newer active response r2's buffers!).
            if event.status in ("cancelled", "incomplete"):
                flushed_cancel_items: Set[str] = set()
                candidate_keys: List[Tuple[str, Literal["audio", "text"], int]] = []
                if is_current_response and self._current_response_assistant_key is not None:
                    candidate_keys.append(self._current_response_assistant_key)
                for k, b in self._assistant_turns.items():
                    if k not in candidate_keys and (
                        (resp_id is not None and b.response_id == resp_id)
                        or (
                            is_current_response
                            and self._current_response_assistant_item_id is not None
                            and b.item_id == self._current_response_assistant_item_id
                        )
                    ):
                        candidate_keys.append(k)
                for k in candidate_keys:
                    buf = self._assistant_turns.get(k)
                    if buf is None or buf.finalized or buf.client_aligned:
                        continue
                    if buf.item_id and buf.item_id in flushed_cancel_items:
                        buf.finalized = True
                        continue
                    has_text = bool(buf.text) or (
                        bool(buf.item_id)
                        and any(
                            k_base == buf.item_id and sib.text
                            for (k_base, _, _), sib in self._assistant_turns.items()
                        )
                    )
                    if not has_text:
                        continue
                    wb = self._finalize_interrupted_assistant_turn(
                        target_buf=buf,
                        item_id=buf.item_id,
                        audio_end_ms=buf.heard_audio_end_ms,
                        heard_transcript=None,
                    )
                    if wb is not None:
                        if buf.item_id:
                            flushed_cancel_items.add(buf.item_id)
                        emitted.append(wb)

            if is_current_response:
                self._current_response_assistant_key = None
                self._current_response_assistant_item_id = None
                self._active_anon_keys.clear()

            if resp_id is not None:
                self._response_terminal_status[resp_id] = event.status
                # Seal tool batch for this response; flush atomically if all calls are already answered.
                batch = self._tool_batches.get(resp_id)
                if batch is not None:
                    batch.sealed = True
                    if batch.all_answered() and not batch.flushed:
                        wb = self._flush_tool_batch_atomic(batch)
                        if wb is not None:
                            emitted.append(wb)

                # Explicit auto-respond state machine isolated by response_id:
                # 1. A stale pending tool from an earlier cancelled r1 NEVER blocks valid r2
                #    (we check _has_pending_tools_for_response(resp_id), not global _pending_tools!).
                # 2. A late ResponseDone(r1, cancelled) NEVER wipes _auto_respond_target_resp_id == "r2"!
                matched_target = (
                    self._auto_respond_state == "awaiting_response_done"
                    and self._auto_respond_target_resp_id == resp_id
                )
                if matched_target:
                    self._reset_auto_respond()
                    if (
                        event.status == "completed"
                        and not self._has_pending_tools_for_response(resp_id)
                        and self._active_response_id is None
                        and not self._closing_or_ended
                        and self._session is not None
                        and self._session.is_open
                    ):
                        await self._session.request_response()
                elif event.status != "completed" and (
                    self._auto_respond_target_resp_id in (None, resp_id)
                ):
                    self._reset_auto_respond()
            return emitted

        if isinstance(event, (AssistantAudioDone, RealtimeErrorEvent, RealtimeSessionEnded)):
            return emitted

        return emitted

    def _assistant_buffer_key(
        self,
        item_id: Optional[str],
        response_id: Optional[str],
        modality: Literal["audio", "text"],
        content_index: int,
    ) -> Tuple[str, Literal["audio", "text"], int]:
        if item_id:
            return (item_id, modality, content_index)
        if response_id:
            return (f"resp:{response_id}", modality, content_index)
        # Anonymous stream (no item_id and no response_id): reuse active key for this turn!
        anon_slot = (modality, content_index)
        existing = self._active_anon_keys.get(anon_slot)
        if existing is None:
            existing = f"anon:{self._causal_seq}"
            self._active_anon_keys[anon_slot] = existing
        return (existing, modality, content_index)

    def _get_or_create_assistant_buffer(
        self,
        key: Tuple[str, Literal["audio", "text"], int],
        item_id: Optional[str],
        response_id: Optional[str],
        modality: Literal["audio", "text"],
        content_index: int,
    ) -> _AssistantTurnBuffer:
        buf = self._assistant_turns.get(key)
        if buf is None:
            buf = _AssistantTurnBuffer(
                item_id=item_id,
                response_id=response_id or self._active_response_id,
                causal_index=self._next_causal_index(),
                modality=modality,
                content_index=content_index,
                has_audio=(modality == "audio"),
            )
            self._assistant_turns[key] = buf
        else:
            if item_id and not buf.item_id:
                buf.item_id = item_id
            if response_id and not buf.response_id:
                buf.response_id = response_id
        if item_id and item_id not in self._assistant_by_item_id:
            self._assistant_by_item_id[item_id] = buf
        return buf

    def _find_assistant_buffer_for_interrupt(
        self, target_item_id: Optional[str]
    ) -> Optional[_AssistantTurnBuffer]:
        if target_item_id:
            # Prefer audio modality buffer for that item_id if present.
            for (k_base, k_mod, _), buf in self._assistant_turns.items():
                if k_base == target_item_id and k_mod == "audio":
                    return buf
            if target_item_id in self._assistant_by_item_id:
                return self._assistant_by_item_id[target_item_id]
        if self._current_response_assistant_key is not None:
            return self._assistant_turns.get(self._current_response_assistant_key)
        return None

    def _sync_sibling_assistant_buffers(
        self,
        item_id: Optional[str],
        *,
        interrupted: bool,
        client_aligned: bool,
        heard_audio_end_ms: Optional[int],
        emitted_external_id: str,
        finalized: bool,
    ) -> None:
        """Keep all modality buffers sharing ``item_id`` synchronized so dual-modality
        siblings can never emit a second assistant message with the same external_id."""
        if not item_id:
            return
        for (k_base, _, _), sibling in self._assistant_turns.items():
            if k_base == item_id:
                sibling.interrupted = sibling.interrupted or interrupted
                sibling.client_aligned = sibling.client_aligned or client_aligned
                if heard_audio_end_ms is not None:
                    sibling.heard_audio_end_ms = heard_audio_end_ms
                sibling.emitted_external_id = emitted_external_id
                if finalized:
                    sibling.finalized = True

    def _finalize_interrupted_assistant_turn(
        self,
        *,
        target_buf: Optional[_AssistantTurnBuffer],
        item_id: Optional[str],
        audio_end_ms: Optional[int],
        heard_transcript: Optional[str],
    ) -> Optional[SessionWriteBackEvent]:
        buf = target_buf or self._find_assistant_buffer_for_interrupt(item_id)
        if buf is None:
            return None

        resolved_item_id = buf.item_id or item_id or f"asst_{buf.causal_index}"
        existing_ext_id = buf.emitted_external_id
        if existing_ext_id is None and buf.item_id and buf.item_id in self._assistant_by_item_id:
            existing_ext_id = self._assistant_by_item_id[buf.item_id].emitted_external_id

        buf.interrupted = True
        if audio_end_ms is not None:
            buf.heard_audio_end_ms = audio_end_ms

        if heard_transcript is not None:
            buf.chunks = [heard_transcript]
            buf.client_aligned = True
            text = heard_transcript
        else:
            text = buf.text
            # If audio buffer had no transcript text yet (e.g. Qwen text+audio interrupted mid-speech),
            # fall back to sibling text modality buffer for the same item_id rather than losing text.
            if not text and buf.item_id:
                for (k_base, _, _), sibling in self._assistant_turns.items():
                    if k_base == buf.item_id and sibling is not buf and sibling.text:
                        text = sibling.text
                        buf.chunks = [text]
                        break

        if not text and existing_ext_id is None:
            return None

        was_emitted = existing_ext_id is not None
        buf.finalized = True
        ext_id = existing_ext_id or make_realtime_external_id(self._call_id, resolved_item_id)
        buf.emitted_external_id = ext_id
        if buf.item_id:
            self._assistant_by_item_id[buf.item_id] = buf
            self._sync_sibling_assistant_buffers(
                buf.item_id,
                interrupted=True,
                client_aligned=buf.client_aligned,
                heard_audio_end_ms=buf.heard_audio_end_ms,
                emitted_external_id=ext_id,
                finalized=True,
            )
        fidelity: WriteBackFidelity = (
            "client_aligned_interrupt"
            if buf.client_aligned
            else (
                "truncated_on_interrupt"
                if self._policy.mark_interrupted_transcript_fidelity
                else "assistant_transcript_only"
            )
        )
        may_exceed = not buf.client_aligned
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
                idempotency_key=self._next_idempotency_key(f"a_int:{resolved_item_id}"),
                causal_index=buf.causal_index,
                item_id=resolved_item_id,
                replaces_item_id=resolved_item_id if was_emitted else None,
                replaces_external_id=ext_id if was_emitted else None,
                interrupted=True,
                heard_audio_end_ms=buf.heard_audio_end_ms,
                transcript_may_exceed_heard_audio=may_exceed,
            )
        )

    def _flush_tool_batch_atomic(self, batch: _ToolBatch) -> Optional[SessionWriteBackEvent]:
        """Emit ONE atomic paired ``tool_exchange`` write-back containing
        ``(assistant(tool_calls=[...]), tool_1, ..., tool_k)`` so Session always
        preserves strict OpenAI/DashScope adjacency.
        """
        if batch.flushed or not batch.calls:
            return None
        batch.flushed = True
        tc_objs = [tool_call_from_realtime(c.call_id, c.name, c.arguments) for c in batch.calls]
        assistant_msg = make_assistant_tool_calls_message(
            tc_objs,
            call_id=self._call_id,
            response_id=batch.response_id,
            batch_id=batch.batch_key,
        )
        ordered_msgs: List[Dict[str, Any]] = [assistant_msg]
        has_unknown = False
        has_abort = False
        for c in batch.calls:
            t_msg = batch.results.get(c.call_id)
            if t_msg is not None:
                ordered_msgs.append(t_msg)
                rt_meta = cast(Dict[str, Any], t_msg.get("realtime") or {})
                f = rt_meta.get("fidelity")
                if f == "delivery_unknown":
                    has_unknown = True
                elif f == "synthetic_abort":
                    has_abort = True
        fidelity: WriteBackFidelity = (
            "delivery_unknown"
            if has_unknown
            else ("synthetic_abort" if has_abort else "exact_structured")
        )
        return self._record_write_back(
            SessionWriteBackEvent(
                session_id=self._session_id,
                call_id=self._call_id,
                record_kind="tool_exchange",
                messages=tuple(ordered_msgs),
                fidelity=fidelity,
                operation="append",
                idempotency_key=self._next_idempotency_key(f"tx:{batch.batch_key}"),
                causal_index=batch.causal_index,
                tool_call_id=batch.calls[0].call_id,
            )
        )

    def _flush_all_on_end(self, *, reason: RealtimeCloseReason) -> List[SessionWriteBackEvent]:
        if self._ended:
            return []
        self._ended = True
        out: List[SessionWriteBackEvent] = []

        # 1. Finalize any anchored unresolved user ASR placeholders so Session never
        #    keeps a dangling empty content="" placeholder after hangup.
        for item_id, state in list(self._user_items.items()):
            if state.anchored and state.completed_transcript is None and not state.failed and not state.finalized_on_end:
                state.finalized_on_end = True
                partial = "".join(state.partial_chunks).strip()
                if partial:
                    content = partial
                    record_kind: Literal["user_transcript", "user_transcript_failed"] = "user_transcript"
                else:
                    content = f"[User audio transcription incomplete: call ended ({reason}) before ASR finished]"
                    record_kind = "user_transcript_failed"
                msg = make_user_transcript_message(
                    content,
                    call_id=self._call_id,
                    item_id=item_id,
                    previous_item_id=state.previous_item_id,
                    modality="audio",
                    fidelity="asr_incomplete",
                )
                out.append(
                    self._record_write_back(
                        SessionWriteBackEvent(
                            session_id=self._session_id,
                            call_id=self._call_id,
                            record_kind=record_kind,
                            messages=(msg,),
                            fidelity="asr_incomplete",
                            operation="replace",
                            idempotency_key=self._next_idempotency_key(f"u_end:{item_id}"),
                            causal_index=state.causal_index,
                            item_id=item_id,
                            previous_item_id=state.previous_item_id,
                            replaces_item_id=item_id,
                            replaces_external_id=make_realtime_external_id(self._call_id, item_id),
                        )
                    )
                )

        # 2. Flush any unfinished assistant turn buffer as interrupted (deduplicated per item_id).
        flushed_item_ids: Set[str] = set()
        for _, buf in list(self._assistant_turns.items()):
            if buf.finalized or not buf.text:
                continue
            if buf.item_id and buf.item_id in flushed_item_ids:
                buf.finalized = True
                continue
            wb = self._finalize_interrupted_assistant_turn(
                target_buf=buf,
                item_id=buf.item_id,
                audio_end_ms=buf.heard_audio_end_ms,
                heard_transcript=None,
            )
            if wb is not None:
                if buf.item_id:
                    flushed_item_ids.add(buf.item_id)
                out.append(wb)

        # 3. Synthesize protocol-pairing tool results for any unanswered calls and atomically flush
        #    every unflushed tool batch.
        #    CRITICAL: For in-flight or delivery-uncertain calls, NEVER claim aborted=true or that
        #    external execution was cancelled — explicitly record execution/delivery status as
        #    "unknown" with fidelity="delivery_unknown" so neither model nor product retries blindly.
        for batch in list(self._tool_batches.values()):
            if batch.flushed:
                continue
            batch.sealed = True
            for call in batch.calls:
                if call.call_id in batch.results:
                    continue
                self._pending_tools.pop(call.call_id, None)
                self._aborted_tool_ids.add(call.call_id)
                was_in_flight = call.call_id in self._in_flight_tool_ids
                is_uncertain = was_in_flight or call.delivery_uncertain
                if self._policy.synthesize_aborted_tool_results_on_call_end:
                    if is_uncertain:
                        self._tool_calls_uncertain += 1
                        payload = json.dumps(
                            {
                                "status": "unknown",
                                "execution_status": "unknown",
                                "delivery_status": "unknown",
                                "cancelled": False,
                                "retry_safe": False,
                                "reason": (
                                    f"realtime_call_ended_while_in_flight:{reason}"
                                    if was_in_flight
                                    else f"realtime_call_ended_delivery_uncertain:{reason}"
                                ),
                                "tool_name": call.name,
                                "in_flight_at_call_end": was_in_flight,
                                "delivery_uncertain": True,
                                "note": (
                                    "Realtime call ended while tool execution/delivery status was unknown. "
                                    "Do not assume external execution stopped or blindly re-execute."
                                ),
                            },
                            ensure_ascii=False,
                        )
                        t_msg = make_tool_result_message(
                            call.call_id,
                            payload,
                            call_id=self._call_id,
                            tool_name=call.name,
                            ok=None,
                            fidelity="delivery_unknown",
                        )
                        rt_meta = cast(Dict[str, Any], t_msg["realtime"])
                        rt_meta["execution_status"] = "unknown"
                        rt_meta["delivery_status"] = "unknown"
                        rt_meta["cancelled"] = False
                        rt_meta["retry_safe"] = False
                        batch.results[call.call_id] = t_msg
                    else:
                        self._tool_calls_aborted += 1
                        payload = json.dumps(
                            {
                                "status": "unknown",
                                "execution_status": "unknown",
                                "delivery_status": "not_submitted",
                                "cancelled": False,
                                "retry_safe": False,
                                "reason": f"realtime_call_ended:{reason}",
                                "tool_name": call.name,
                                "note": (
                                    "Realtime call ended before a tool result was submitted. "
                                    "External execution was not cancelled by the framework; "
                                    "verify external state before retrying."
                                ),
                            },
                            ensure_ascii=False,
                        )
                        t_msg = make_tool_result_message(
                            call.call_id,
                            payload,
                            call_id=self._call_id,
                            tool_name=call.name,
                            ok=None,
                            fidelity="synthetic_abort",
                        )
                        rt_meta = cast(Dict[str, Any], t_msg["realtime"])
                        rt_meta["execution_status"] = "unknown"
                        rt_meta["delivery_status"] = "not_submitted"
                        rt_meta["cancelled"] = False
                        rt_meta["retry_safe"] = False
                        batch.results[call.call_id] = t_msg
            if batch.all_answered() or not self._policy.synthesize_aborted_tool_results_on_call_end:
                wb = self._flush_tool_batch_atomic(batch)
                if wb is not None:
                    out.append(wb)

        return out


__all__ = [
    "UnknownToolCallError",
    "DuplicateToolResultError",
    "ToolResultDeliveryAmbiguousError",
    "PendingToolCall",
    "RealtimeCallSummary",
    "RealtimeSessionBridge",
]
