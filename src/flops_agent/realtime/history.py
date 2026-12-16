"""History conversion, fidelity markers, and canonical session message builders
for bridging existing ``Session`` histories with realtime model calls.

Design principles
-----------------
1. **No silent lossy conversion**: Realtime sessions cannot recover raw audio
   waveforms from persisted text/transcript history, nor can they replay
   assistant audio or reasoning traces. Every omission, trim, fallback to
   ``instructions``, or non-recoverable audio state is recorded explicitly in
   :class:`HistoryFidelityWarning` and :class:`HistoryReplayReport`.
2. **Protocol-safe slicing**: Reuses
   :func:`flops_agent.engine.compaction.adjust_tail_start_for_tool_protocol` so
   recent-message windows never split in the middle of a ``tool_calls`` /
   ``tool`` result exchange, and strips orphaned tool results with an explicit
   warning.
3. **Never re-execute historical tools**: Historical tool calls are converted to
   :class:`RealtimeHistoryToolCall` records carrying ``historical=True``; live
   adapters and bridges keep seeded ``call_id`` values separate from newly
   generated live tool calls.
4. **Canonical Session compatibility**: Write-back helpers produce standard
   OpenAI/``flops_agent`` canonical message dicts (``role``, ``content``,
   ``tool_calls``, ``tool_call_id``) plus an optional non-intrusive
   ``realtime`` metadata dict ignored by ``stable_compaction`` digests, so
   normal turn-based conversation resumes immediately after a call ends and a
   subsequent call can re-ingest the combined history cleanly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, TypeAlias, cast

from flops_agent.engine.compaction import (
    ProjectionConfig,
    adjust_tail_start_for_tool_protocol,
    content_text_and_image_count,
    is_image_block,
    middle_omit_trim,
)
from flops_agent.entities.contracts import ToolCall, ToolFunction
from flops_agent.seams.compaction_store import CompactionRecord
from flops_agent.tools.schema import result_to_content, tool_call_to_openai

#: Metadata key attached to canonical Session messages produced during a realtime call.
REALTIME_META_KEY = "realtime"

HistoryFidelityCode = Literal[
    "audio_not_recoverable",
    "assistant_audio_not_replayable",
    "summary_replaced_older_turns",
    "reasoning_omitted",
    "media_degraded",
    "content_trimmed",
    "orphaned_tool_result_dropped",
    "unanswered_tool_call_detected",
    "flattened_to_instructions",
    "degraded_to_instructions",
    "interrupted_turn_in_history",
    "pending_asr_placeholder_in_history",
]

HistoryReplayMode = Literal[
    "none",
    "conversation_items",
    "mixed",
    "instructions_context",
]

WriteBackFidelity = Literal[
    "exact_text",
    "exact_structured",
    "asr_transcript_only",
    "pending_asr_transcript",
    "asr_failed",
    "assistant_transcript_only",
    "truncated_on_interrupt",
    "client_aligned_interrupt",
    "synthetic_abort",
]


@dataclass(frozen=True)
class HistoryFidelityWarning:
    """Structured indicator that a piece of history could not be replayed losslessly."""

    code: HistoryFidelityCode
    message: str
    source_index: Optional[int] = None
    item_count: int = 1


@dataclass(frozen=True)
class RealtimeHistoryMessage:
    """A historical text (and optionally inline-image) message ready for seeding."""

    role: Literal["system", "user", "assistant"]
    text: str
    images: Tuple[str, ...] = ()
    source_index: Optional[int] = None
    from_realtime_call_id: Optional[str] = None
    interrupted: bool = False
    heard_audio_end_ms: Optional[int] = None
    kind: Literal["message"] = "message"


@dataclass(frozen=True)
class RealtimeHistoryToolCall:
    """A historical assistant function call for context replay only (never re-executed)."""

    call_id: str
    name: str
    arguments: str
    source_index: Optional[int] = None
    historical: Literal[True] = True
    kind: Literal["function_call"] = "function_call"


@dataclass(frozen=True)
class RealtimeHistoryToolResult:
    """A historical tool execution output paired with a preceding :class:`RealtimeHistoryToolCall`."""

    call_id: str
    output: str
    tool_name: Optional[str] = None
    source_index: Optional[int] = None
    historical: Literal[True] = True
    kind: Literal["function_call_output"] = "function_call_output"


RealtimeHistoryItem: TypeAlias = (
    RealtimeHistoryMessage | RealtimeHistoryToolCall | RealtimeHistoryToolResult
)


@dataclass(frozen=True)
class RealtimeHistorySeed:
    """Prepared history package to seed a new realtime session from an existing Session."""

    summary_text: Optional[str] = None
    summary_covers_exclusive_end: Optional[int] = None
    items: Tuple[RealtimeHistoryItem, ...] = ()
    total_source_messages: int = 0
    included_start_index: int = 0
    warnings: Tuple[HistoryFidelityWarning, ...] = ()
    #: Always False whenever audio waveforms are unavailable, summary compacted older turns,
    #: media/reasoning was omitted, or content was trimmed.
    lossless: bool = False
    #: True if source messages contained any prior realtime turns whose raw audio cannot be recovered.
    contains_unrecoverable_audio: bool = False

    @property
    def seeded_call_ids(self) -> frozenset[str]:
        """All historical tool ``call_id`` values in this seed (must never be re-executed)."""
        return frozenset(
            item.call_id
            for item in self.items
            if isinstance(item, (RealtimeHistoryToolCall, RealtimeHistoryToolResult))
        )

    @property
    def is_empty(self) -> bool:
        return not self.summary_text and not self.items


@dataclass(frozen=True)
class HistoryReplayReport:
    """Audit report describing how a :class:`RealtimeHistorySeed` was applied to a provider."""

    mode: HistoryReplayMode
    injected_item_count: int = 0
    degraded_item_count: int = 0
    summary_injected: bool = False
    audio_lossless: bool = False
    lossless: bool = False
    warnings: Tuple[HistoryFidelityWarning, ...] = ()
    seeded_call_ids: frozenset[str] = frozenset()


def _extract_inline_data_uri_images(content: Any) -> Tuple[Tuple[str, ...], int]:
    """Return ``(data_uri_images, non_inline_image_count)`` from a canonical content field."""
    if not isinstance(content, list):
        return (), 0
    inline: List[str] = []
    non_inline = 0
    for block in cast(List[Any], content):
        if not is_image_block(block):
            continue
        b = cast(Mapping[str, Any], block)
        url: Optional[str] = None
        img_url = b.get("image_url")
        if isinstance(img_url, str):
            url = img_url
        elif isinstance(img_url, Mapping):
            raw_u = cast(Mapping[str, Any], img_url).get("url")
            if isinstance(raw_u, str):
                url = raw_u
        if url and url.startswith("data:image/"):
            inline.append(url)
        else:
            non_inline += 1
    return tuple(inline), non_inline


def _extract_tool_calls(msg: Mapping[str, Any]) -> List[Tuple[str, str, str]]:
    """Extract ``(call_id, name, arguments_json)`` tuples from an assistant message."""
    raw = msg.get("tool_calls")
    if not isinstance(raw, list):
        return []
    out: List[Tuple[str, str, str]] = []
    for idx, entry in enumerate(cast(List[Any], raw)):
        if not isinstance(entry, Mapping):
            continue
        tc = cast(Mapping[str, Any], entry)
        fn_raw = tc.get("function")
        fn: Mapping[str, Any] = cast(Mapping[str, Any], fn_raw) if isinstance(fn_raw, Mapping) else {}
        name = str(fn.get("name") or "")
        if not name:
            continue
        raw_id = tc.get("id")
        call_id = str(raw_id) if isinstance(raw_id, str) and raw_id else f"hist_call_{idx}"
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            args_str = raw_args
        elif raw_args is None:
            args_str = "{}"
        else:
            try:
                args_str = json.dumps(raw_args, ensure_ascii=False)
            except (TypeError, ValueError):
                args_str = str(raw_args)
        out.append((call_id, name, args_str))
    return out


def build_realtime_history_seed(
    messages: Sequence[Mapping[str, Any]],
    *,
    summary: Optional[str] = None,
    compaction: Optional[CompactionRecord] = None,
    recent_message_limit: Optional[int] = 24,
    max_history_chars: int = 24_000,
    projection_config: Optional[ProjectionConfig] = None,
    include_tool_history: bool = True,
    include_inline_images: bool = False,
) -> RealtimeHistorySeed:
    """Build a :class:`RealtimeHistorySeed` from existing canonical ``Session.messages``.

    Supports both first-time calls from an existing text session and subsequent
    re-calls carrying a compaction summary plus recent structured messages
    (including tool calls and tool outputs).

    Args:
        messages: Canonical session messages (e.g. ``session.messages``).
        summary: Optional explicit conversation summary text. Overrides
            ``compaction.summary_text`` when both are given.
        compaction: Optional active :class:`CompactionRecord`. When present,
            recent messages start no earlier than ``compaction.covers_exclusive_end``
            (aligned for tool-call pairing) unless fewer messages follow.
        recent_message_limit: Maximum number of recent canonical messages to
            consider (``None`` for all messages after summary boundary).
        max_history_chars: Soft character budget for the structured tail items.
        projection_config: Optional :class:`ProjectionConfig` used for soft
            trimming long tool results / user texts.
        include_tool_history: Whether to preserve structured tool calls and
            results in the seed.
        include_inline_images: Whether to retain ``data:image/...`` URIs on user
            messages instead of replacing them with text placeholders.
    """
    cfg = projection_config or ProjectionConfig()
    summary_text = (summary if summary is not None else (compaction.summary_text if compaction else None))
    if summary_text is not None:
        summary_text = summary_text.strip() or None
    covers_end = compaction.covers_exclusive_end if compaction is not None else None

    raw_msgs: List[Dict[str, Any]] = [dict(m) for m in messages]
    total = len(raw_msgs)
    warnings: List[HistoryFidelityWarning] = []

    if total == 0 and not summary_text:
        return RealtimeHistorySeed(
            summary_text=None,
            summary_covers_exclusive_end=covers_end,
            items=(),
            total_source_messages=0,
            included_start_index=0,
            warnings=(),
            lossless=True,
            contains_unrecoverable_audio=False,
        )

    # Determine tail start boundary.
    start = 0
    if covers_end is not None and 0 < covers_end <= total:
        start = covers_end
    if recent_message_limit is not None and recent_message_limit >= 0:
        limit_start = max(0, total - recent_message_limit)
        if limit_start > start:
            start = limit_start

    # Align start so we never cut between an assistant tool_calls turn and its tool outputs.
    start = adjust_tail_start_for_tool_protocol(raw_msgs, start)

    if start > 0:
        warnings.append(
            HistoryFidelityWarning(
                code="summary_replaced_older_turns",
                message=(
                    f"Messages [0:{start}) of {total} are not replayed verbatim "
                    f"({'covered by summary' if summary_text else 'outside recent window'})."
                ),
                source_index=0,
                item_count=start,
            )
        )

    items: List[RealtimeHistoryItem] = []
    seen_call_ids: Dict[str, str] = {}
    answered_call_ids: set[str] = set()
    contains_unrecoverable_audio = False
    reasoning_omitted_count = 0
    trimmed_count = 0
    media_degraded_count = 0
    used_chars = 0

    for idx in range(start, total):
        msg = raw_msgs[idx]
        role = str(msg.get("role") or "")
        rt_meta_raw = msg.get(REALTIME_META_KEY)
        rt_meta: Mapping[str, Any] = cast(Mapping[str, Any], rt_meta_raw) if isinstance(rt_meta_raw, Mapping) else {}
        from_call_id = str(rt_meta["call_id"]) if isinstance(rt_meta.get("call_id"), str) else None
        interrupted = bool(rt_meta.get("interrupted", False))
        heard_ms_raw = rt_meta.get("heard_audio_end_ms")
        heard_ms = int(heard_ms_raw) if isinstance(heard_ms_raw, int) else None

        if rt_meta.get("modality") == "audio" or rt_meta.get("audio_recoverable") is False:
            contains_unrecoverable_audio = True
        if rt_meta.get("fidelity") == "pending_asr_transcript":
            warnings.append(
                HistoryFidelityWarning(
                    code="pending_asr_placeholder_in_history",
                    message=f"Message #{idx} had an unresolved ASR transcript placeholder.",
                    source_index=idx,
                )
            )
        if interrupted:
            warnings.append(
                HistoryFidelityWarning(
                    code="interrupted_turn_in_history",
                    message=(
                        f"Assistant message #{idx} was interrupted during a previous realtime call"
                        + (f" (heard_audio_end_ms={heard_ms})" if heard_ms is not None else "")
                        + "; transcript may exceed what the user actually heard."
                    ),
                    source_index=idx,
                )
            )

        if role == "system":
            text, img_count = content_text_and_image_count(msg.get("content"))
            if img_count > 0:
                media_degraded_count += img_count
                text = (text + "\n" if text else "") + f"[{img_count} image(s) omitted]"
            if text.strip():
                items.append(RealtimeHistoryMessage(role="system", text=text, source_index=idx))
                used_chars += len(text)
            continue

        if role == "user":
            text, img_count = content_text_and_image_count(msg.get("content"))
            inline_images: Tuple[str, ...] = ()
            if img_count > 0:
                if include_inline_images:
                    inline_images, non_inline = _extract_inline_data_uri_images(msg.get("content"))
                    if non_inline > 0:
                        media_degraded_count += non_inline
                        text = (text + "\n" if text else "") + f"[{non_inline} non-inline image(s) omitted]"
                else:
                    media_degraded_count += img_count
                    text = (text + "\n" if text else "") + f"[{img_count} image(s) omitted in realtime text replay]"
            if cfg.user_msg_soft_trim_enabled and len(text) > cfg.user_latest_msg_min_chars:
                trimmed = middle_omit_trim(text, cfg.user_latest_msg_min_chars)
                if trimmed != text:
                    trimmed_count += 1
                    text = trimmed
            if text or inline_images:
                items.append(
                    RealtimeHistoryMessage(
                        role="user",
                        text=text,
                        images=inline_images,
                        source_index=idx,
                        from_realtime_call_id=from_call_id,
                    )
                )
                used_chars += len(text)
            continue

        if role == "assistant":
            for rkey in ("reasoning_content", "thinking", "reasoning"):
                rval = msg.get(rkey)
                if isinstance(rval, str) and rval.strip():
                    reasoning_omitted_count += 1
                    break

            text, img_count = content_text_and_image_count(msg.get("content"))
            if img_count > 0:
                media_degraded_count += img_count
                text = (text + "\n" if text else "") + f"[{img_count} image(s) omitted]"
            if interrupted and text:
                suffix = f" [interrupted at {heard_ms}ms]" if heard_ms is not None else " [interrupted]"
                if not text.endswith(suffix):
                    text = text + suffix
            if text:
                items.append(
                    RealtimeHistoryMessage(
                        role="assistant",
                        text=text,
                        source_index=idx,
                        from_realtime_call_id=from_call_id,
                        interrupted=interrupted,
                        heard_audio_end_ms=heard_ms,
                    )
                )
                used_chars += len(text)

            tool_calls = _extract_tool_calls(msg)
            if tool_calls and include_tool_history:
                for call_id, tool_name, args_str in tool_calls:
                    if cfg.toolcall_args_soft_trim_enabled and len(args_str) > cfg.toolcall_args_soft_trim_max_chars:
                        args_str = middle_omit_trim(args_str, cfg.toolcall_args_soft_trim_max_chars)
                        trimmed_count += 1
                    seen_call_ids[call_id] = tool_name
                    items.append(
                        RealtimeHistoryToolCall(
                            call_id=call_id,
                            name=tool_name,
                            arguments=args_str,
                            source_index=idx,
                        )
                    )
                    used_chars += len(tool_name) + len(args_str)
            continue

        if role == "tool":
            if not include_tool_history:
                continue
            tcid_raw = msg.get("tool_call_id")
            call_id = str(tcid_raw) if isinstance(tcid_raw, str) and tcid_raw else ""
            if not call_id or call_id not in seen_call_ids:
                warnings.append(
                    HistoryFidelityWarning(
                        code="orphaned_tool_result_dropped",
                        message=f"Dropped orphaned tool result at message #{idx} (tool_call_id={call_id!r}).",
                        source_index=idx,
                    )
                )
                continue
            tool_name = seen_call_ids[call_id]
            raw_out = cfg.tool_content_to_raw_str(msg.get("content"))
            trimmed_out = cfg.soft_trim_tool_text(raw_out, tool_name=tool_name)
            if trimmed_out != raw_out:
                trimmed_count += 1
            answered_call_ids.add(call_id)
            items.append(
                RealtimeHistoryToolResult(
                    call_id=call_id,
                    output=trimmed_out,
                    tool_name=tool_name,
                    source_index=idx,
                )
            )
            used_chars += len(trimmed_out)
            continue

    # Check for unanswered historical tool calls.
    unanswered = [cid for cid in seen_call_ids if cid not in answered_call_ids]
    if unanswered:
        warnings.append(
            HistoryFidelityWarning(
                code="unanswered_tool_call_detected",
                message=(
                    f"Historical window contains {len(unanswered)} unanswered tool call(s): "
                    f"{', '.join(unanswered[:4])}; realtime models may reject dangling function_call items."
                ),
                item_count=len(unanswered),
            )
        )

    # Enforce overall max_history_chars by dropping oldest complete turns from the front of `items`.
    if max_history_chars > 0 and used_chars > max_history_chars and len(items) > 1:
        dropped = 0
        while used_chars > max_history_chars and len(items) > 1:
            removed = items.pop(0)
            dropped += 1
            if isinstance(removed, RealtimeHistoryMessage):
                used_chars -= len(removed.text)
            elif isinstance(removed, RealtimeHistoryToolCall):
                used_chars -= len(removed.name) + len(removed.arguments)
                # Also drop its paired tool result(s) so we never leave an orphaned output.
                kept: List[RealtimeHistoryItem] = []
                for it in items:
                    if isinstance(it, RealtimeHistoryToolResult) and it.call_id == removed.call_id:
                        used_chars -= len(it.output)
                        dropped += 1
                        continue
                    kept.append(it)
                items = kept
            else:
                used_chars -= len(removed.output)
        if dropped > 0:
            warnings.append(
                HistoryFidelityWarning(
                    code="content_trimmed",
                    message=f"Dropped {dropped} oldest history item(s) to fit max_history_chars={max_history_chars}.",
                    item_count=dropped,
                )
            )

    if contains_unrecoverable_audio:
        warnings.append(
            HistoryFidelityWarning(
                code="audio_not_recoverable",
                message=(
                    "Prior realtime call turns are replayed from text transcripts only; "
                    "original user/assistant audio waveforms and prosody are not recoverable."
                ),
            )
        )
    if any(isinstance(it, RealtimeHistoryMessage) and it.role == "assistant" for it in items):
        warnings.append(
            HistoryFidelityWarning(
                code="assistant_audio_not_replayable",
                message="Historical assistant replies are injected as text only; assistant audio replay is unsupported.",
            )
        )
    if reasoning_omitted_count > 0:
        warnings.append(
            HistoryFidelityWarning(
                code="reasoning_omitted",
                message=f"Omitted reasoning traces from {reasoning_omitted_count} assistant message(s).",
                item_count=reasoning_omitted_count,
            )
        )
    if media_degraded_count > 0:
        warnings.append(
            HistoryFidelityWarning(
                code="media_degraded",
                message=f"Replaced {media_degraded_count} image/media block(s) with text placeholders.",
                item_count=media_degraded_count,
            )
        )
    if trimmed_count > 0:
        warnings.append(
            HistoryFidelityWarning(
                code="content_trimmed",
                message=f"Soft-trimmed {trimmed_count} long message/tool field(s) for realtime context budget.",
                item_count=trimmed_count,
            )
        )

    lossless = len(warnings) == 0 and not contains_unrecoverable_audio

    return RealtimeHistorySeed(
        summary_text=summary_text,
        summary_covers_exclusive_end=covers_end,
        items=tuple(items),
        total_source_messages=total,
        included_start_index=start,
        warnings=tuple(warnings),
        lossless=lossless,
        contains_unrecoverable_audio=contains_unrecoverable_audio,
    )


def format_history_as_instructions(
    seed: RealtimeHistorySeed,
    *,
    base_instructions: str = "",
    include_items: bool = True,
) -> str:
    """Render ``seed`` (summary and optionally structured items) into a delimited
    system-instructions block.

    Used either for summary injection alongside ``conversation.item.create``, or
    as the full instructions-context fallback for providers/models that do not
    support structured historical item creation.
    """
    sections: List[str] = []
    if base_instructions.strip():
        sections.append(base_instructions.strip())

    if seed.summary_text:
        sections.append(
            "[Prior conversation summary — reference context only]\n"
            + seed.summary_text.strip()
        )

    if include_items and seed.items:
        lines: List[str] = [
            "[Recent conversation history — already completed turns; do NOT re-execute historical tool calls]"
        ]
        for item in seed.items:
            if isinstance(item, RealtimeHistoryMessage):
                tag = item.role.upper()
                if item.interrupted:
                    tag += " (INTERRUPTED)"
                lines.append(f"{tag}: {item.text}")
            elif isinstance(item, RealtimeHistoryToolCall):
                lines.append(
                    f"ASSISTANT_TOOL_CALL [id={item.call_id}, name={item.name}]: {item.arguments}"
                )
            else:
                label = f"id={item.call_id}"
                if item.tool_name:
                    label += f", name={item.tool_name}"
                lines.append(f"TOOL_RESULT [{label}]: {item.output}")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


# ──────────────────────────────────────────────────────────────────────────────
#  Canonical Session message builders (for product write-back seams)
# ──────────────────────────────────────────────────────────────────────────────


def make_realtime_external_id(call_id: str, item_id: str) -> str:
    """Deterministic external message id for ``Session.index_of`` / ``Database.replace_message``."""
    return f"rt:{call_id}:{item_id}"


def make_user_audio_placeholder_message(
    *,
    call_id: str,
    item_id: str,
    previous_item_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Canonical placeholder user message emitted on audio commit before async ASR finishes."""
    return {
        "role": "user",
        "content": "",
        "external_id": make_realtime_external_id(call_id, item_id),
        REALTIME_META_KEY: {
            "call_id": call_id,
            "item_id": item_id,
            "previous_item_id": previous_item_id,
            "modality": "audio",
            "fidelity": "pending_asr_transcript",
            "audio_recoverable": False,
        },
    }


def make_user_transcript_message(
    transcript: str,
    *,
    call_id: str,
    item_id: Optional[str] = None,
    previous_item_id: Optional[str] = None,
    modality: Literal["audio", "text"] = "audio",
    fidelity: WriteBackFidelity = "asr_transcript_only",
) -> Dict[str, Any]:
    """Build a canonical user message for Session write-back."""
    msg: Dict[str, Any] = {
        "role": "user",
        "content": transcript,
        REALTIME_META_KEY: {
            "call_id": call_id,
            "item_id": item_id,
            "previous_item_id": previous_item_id,
            "modality": modality,
            "fidelity": fidelity,
            "audio_recoverable": False,
        },
    }
    if item_id:
        msg["external_id"] = make_realtime_external_id(call_id, item_id)
    return msg


def make_assistant_transcript_message(
    text: str,
    *,
    call_id: str,
    item_id: Optional[str] = None,
    response_id: Optional[str] = None,
    modality: Literal["audio", "text"] = "audio",
    fidelity: WriteBackFidelity = "assistant_transcript_only",
    interrupted: bool = False,
    heard_audio_end_ms: Optional[int] = None,
    transcript_may_exceed_heard_audio: bool = False,
) -> Dict[str, Any]:
    """Build a canonical assistant reply message for Session write-back."""
    meta: Dict[str, Any] = {
        "call_id": call_id,
        "item_id": item_id,
        "response_id": response_id,
        "modality": modality,
        "fidelity": fidelity,
        "interrupted": interrupted,
        "audio_recoverable": False,
    }
    if heard_audio_end_ms is not None:
        meta["heard_audio_end_ms"] = heard_audio_end_ms
    if transcript_may_exceed_heard_audio:
        meta["transcript_may_exceed_heard_audio"] = True
    msg: Dict[str, Any] = {
        "role": "assistant",
        "content": text,
        REALTIME_META_KEY: meta,
    }
    if item_id:
        msg["external_id"] = make_realtime_external_id(call_id, item_id)
    return msg


def make_assistant_tool_calls_message(
    calls: Sequence[ToolCall],
    *,
    call_id: str,
    response_id: Optional[str] = None,
    content: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a canonical assistant ``tool_calls`` message compatible with ``Session`` and ``Runner``."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [tool_call_to_openai(c) for c in calls],
        REALTIME_META_KEY: {
            "call_id": call_id,
            "response_id": response_id,
            "modality": "tool_call",
            "fidelity": "exact_structured",
            "audio_recoverable": False,
        },
    }


def make_tool_result_message(
    tool_call_id: str,
    output: object,
    *,
    call_id: str,
    tool_name: Optional[str] = None,
    ok: bool = True,
    fidelity: WriteBackFidelity = "exact_structured",
) -> Dict[str, Any]:
    """Build a canonical ``role='tool'`` message paired with ``tool_call_id``."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": result_to_content(output),
        REALTIME_META_KEY: {
            "call_id": call_id,
            "tool_name": tool_name,
            "ok": ok,
            "modality": "tool_result",
            "fidelity": fidelity,
            "audio_recoverable": False,
        },
    }


def tool_call_from_realtime(call_id: str, name: str, arguments: str) -> ToolCall:
    """Convert realtime tool call fields into a framework :class:`ToolCall`."""
    return ToolCall(id=call_id, function=ToolFunction(name=name, arguments=arguments or "{}"))


__all__ = [
    "REALTIME_META_KEY",
    "HistoryFidelityCode",
    "HistoryReplayMode",
    "WriteBackFidelity",
    "HistoryFidelityWarning",
    "RealtimeHistoryMessage",
    "RealtimeHistoryToolCall",
    "RealtimeHistoryToolResult",
    "RealtimeHistoryItem",
    "RealtimeHistorySeed",
    "HistoryReplayReport",
    "build_realtime_history_seed",
    "format_history_as_instructions",
    "make_realtime_external_id",
    "make_user_audio_placeholder_message",
    "make_user_transcript_message",
    "make_assistant_transcript_message",
    "make_assistant_tool_calls_message",
    "make_tool_result_message",
    "tool_call_from_realtime",
]
