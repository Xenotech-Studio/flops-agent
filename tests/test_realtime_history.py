"""Offline unit tests for existing-session history conversion, fidelity markers,
dangling-tool repair, atomic budget trimming, isMeta/is_system preservation,
and compatibility with ``Session`` and ``stable_compaction``.

TEST CLASSIFICATION: MOCKED / OFFLINE UNIT TESTS ONLY (NO network).
"""
from __future__ import annotations

from flops_agent import Session, build_realtime_history_seed, format_history_as_instructions
from flops_agent.engine.compaction import ProjectionConfig
from flops_agent.engine.stable_compaction import history_digest_v2
from flops_agent.realtime import (
    REALTIME_META_KEY,
    RealtimeHistoryMessage,
    RealtimeHistoryToolCall,
    RealtimeHistoryToolResult,
    make_assistant_tool_calls_message,
    make_assistant_transcript_message,
    make_tool_result_message,
    make_user_transcript_message,
    tool_call_from_realtime,
)
from flops_agent.seams.compaction_store import CompactionRecord


def test_history_seed_preserves_summary_and_aligned_tool_window() -> None:
    messages = [
        {"role": "user", "content": "Old question 1"},
        {"role": "assistant", "content": "Old answer 1"},
        {"role": "user", "content": "Check server health"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_health_1",
                    "type": "function",
                    "function": {"name": "check_health", "arguments": '{"host":"prod-1"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_health_1", "content": '{"status":"ok"}'},
        {"role": "assistant", "content": "prod-1 is healthy."},
    ]
    compaction = CompactionRecord(
        id="cmp_1",
        covers_exclusive_end=2,
        summary_text="Earlier user asked a basic greeting question.",
    )

    seed = build_realtime_history_seed(
        messages,
        compaction=compaction,
        recent_message_limit=2,
    )
    assert seed.summary_text == "Earlier user asked a basic greeting question."
    assert seed.included_start_index == 3
    assert seed.lossless is False
    assert any(w.code == "summary_replaced_older_turns" for w in seed.warnings)
    assert any(w.code == "assistant_audio_not_replayable" for w in seed.warnings)

    assert len(seed.items) == 3
    assert isinstance(seed.items[0], RealtimeHistoryToolCall)
    assert seed.items[0].call_id == "call_health_1"
    assert seed.items[0].historical is True
    assert isinstance(seed.items[1], RealtimeHistoryToolResult)
    assert seed.items[1].call_id == "call_health_1"
    assert seed.items[1].tool_name == "check_health"
    assert isinstance(seed.items[2], RealtimeHistoryMessage)
    assert seed.items[2].role == "assistant"
    assert seed.seeded_call_ids == frozenset({"call_health_1"})


def test_history_seed_flags_non_recoverable_audio_reasoning_media_and_repairs_dangling_call() -> None:
    """Regression test for Bug #8a: dangling historical function_call is repaired with a
    synthetic aborted output by default (or dropped under policy='drop') so realtime
    providers never see a bare dangling function_call."""
    messages = [
        {"role": "tool", "tool_call_id": "call_orphan", "content": "stale"},
        make_user_transcript_message("Hey there", call_id="rtcall_old", item_id="u_old"),
        {
            "role": "assistant",
            "content": "Let me think about that",
            "reasoning_content": "private chain of thought",
            REALTIME_META_KEY: {
                "call_id": "rtcall_old",
                "modality": "audio",
                "interrupted": True,
                "heard_audio_end_ms": 1200,
                "audio_recoverable": False,
            },
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look at this"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_dangling",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
    ]

    seed = build_realtime_history_seed(messages, recent_message_limit=None)
    codes = {w.code for w in seed.warnings}
    assert "orphaned_tool_result_dropped" in codes
    assert "audio_not_recoverable" in codes
    assert "assistant_audio_not_replayable" in codes
    assert "interrupted_turn_in_history" in codes
    assert "reasoning_omitted" in codes
    assert "media_degraded" in codes
    assert "unanswered_tool_call_detected" in codes
    assert seed.contains_unrecoverable_audio is True
    assert seed.lossless is False

    # Default policy='synthesize_unknown' pairs call_dangling with honest status='unknown'
    # (cancelled=False, retry_safe=False, never claiming aborted=True)!
    import json
    assert isinstance(seed.items[-2], RealtimeHistoryToolCall)
    assert seed.items[-2].call_id == "call_dangling"
    assert isinstance(seed.items[-1], RealtimeHistoryToolResult)
    assert seed.items[-1].call_id == "call_dangling"
    body = json.loads(seed.items[-1].output)
    assert body["status"] == "unknown"
    assert body["execution_status"] == "unknown"
    assert body["cancelled"] is False
    assert body["retry_safe"] is False
    assert "aborted" not in body
    assert body["reason"] == "unanswered_in_prior_history"

    # Policy='drop' removes the dangling call entirely.
    seed_drop = build_realtime_history_seed(
        messages, recent_message_limit=None, dangling_tool_call_policy="drop"
    )
    assert not any(
        isinstance(it, RealtimeHistoryToolCall) and it.call_id == "call_dangling"
        for it in seed_drop.items
    )


def test_history_seed_atomic_budget_trimming_never_empties_last_tool_pair() -> None:
    """Regression test for Bug #8c: tight max_history_chars must NEVER trim a final
    [ToolCall, ToolResult] pair down to an empty list."""
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c_only", "type": "function", "function": {"name": "read", "arguments": '{"k":"v"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c_only", "content": "result_payload_" + "x" * 200},
    ]
    seed = build_realtime_history_seed(messages, max_history_chars=50)
    assert len(seed.items) == 2
    assert isinstance(seed.items[0], RealtimeHistoryToolCall)
    assert isinstance(seed.items[1], RealtimeHistoryToolResult)


def test_history_seed_inline_images_budget_trimming_and_is_meta_exempt() -> None:
    """Regression test for Bug #8c & P2 #5: atomic unit trimming drops paired tools together
    when a newer turn exists, and isMeta / is_system user messages skip soft-trimming."""
    data_uri = "data:image/png;base64,iVBORw0KGgo="
    long_meta = "STRUCTURED_NOTIFICATION:" + ("A" * 5_000)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Diagram"},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "x" * 10_000},
        {"role": "user", "content": "Latest short question"},
    ]

    cfg = ProjectionConfig(
        tool_soft_trim_max_chars=500,
        tool_soft_trim_head_chars=150,
        tool_soft_trim_tail_chars=150,
        user_latest_msg_min_chars=500,
    )
    seed_full = build_realtime_history_seed(
        messages,
        projection_config=cfg,
        include_inline_images=True,
        max_history_chars=5000,
    )
    assert isinstance(seed_full.items[0], RealtimeHistoryMessage)
    assert seed_full.items[0].images == (data_uri,)

    # format_history_as_instructions must render an explicit placeholder for inline images!
    rendered = format_history_as_instructions(seed_full)
    assert "[1 image(s) omitted in instructions context]" in rendered

    seed = build_realtime_history_seed(
        messages,
        projection_config=cfg,
        include_inline_images=True,
        max_history_chars=200,
    )
    codes = {w.code for w in seed.warnings}
    assert "content_trimmed" in codes
    assert not any(isinstance(it, RealtimeHistoryToolResult) for it in seed.items)
    assert isinstance(seed.items[-1], RealtimeHistoryMessage)
    assert seed.items[-1].text == "Latest short question"

    # Exemption strictly follows ProjectionConfig (no implicit equating of isMeta and is_system).
    meta_seed = build_realtime_history_seed(
        [
            {"role": "user", "content": long_meta, "isMeta": True},
            {"role": "user", "content": long_meta, "is_system": True},
        ],
        projection_config=cfg,
        max_history_chars=50_000,
    )
    assert isinstance(meta_seed.items[0], RealtimeHistoryMessage)
    assert meta_seed.items[0].text == long_meta
    assert isinstance(meta_seed.items[1], RealtimeHistoryMessage)
    assert meta_seed.items[1].text != long_meta

    cfg_sys = ProjectionConfig(
        tool_soft_trim_max_chars=500,
        tool_soft_trim_head_chars=150,
        tool_soft_trim_tail_chars=150,
        user_latest_msg_min_chars=500,
        user_soft_trim_exempt_field="is_system",
    )
    sys_seed = build_realtime_history_seed(
        [
            {"role": "user", "content": long_meta, "isMeta": True},
            {"role": "user", "content": long_meta, "is_system": True},
        ],
        projection_config=cfg_sys,
        max_history_chars=50_000,
    )
    assert isinstance(sys_seed.items[0], RealtimeHistoryMessage)
    assert sys_seed.items[0].text != long_meta
    assert isinstance(sys_seed.items[1], RealtimeHistoryMessage)
    assert sys_seed.items[1].text == long_meta


def test_canonical_write_back_messages_are_session_and_compaction_compatible() -> None:
    u_msg = make_user_transcript_message("Book flight", call_id="c1", item_id="item_u1")
    tc_msg = make_assistant_tool_calls_message(
        [tool_call_from_realtime("tc_1", "book_flight", '{"dest":"SFO"}')],
        call_id="c1",
        response_id="resp_1",
    )
    tr_msg = make_tool_result_message("tc_1", {"booked": True}, call_id="c1", tool_name="book_flight")
    a_msg = make_assistant_transcript_message("Booked to SFO!", call_id="c1", item_id="item_a1")

    assert tc_msg["external_id"] == "rt:c1:tc:resp_1"
    assert tr_msg["external_id"] == "rt:c1:tr:tc_1"
    # Empty arguments preserved verbatim (never fabricated into "{}")
    assert tool_call_from_realtime("tc_empty", "f", "").function.arguments == ""

    session = Session("sess_1", messages=[u_msg, tc_msg, tr_msg, a_msg])
    assert session.has_tool_call("tc_1")
    assert session.has_tool_result("tc_1")
    assert session.index_of("rt:c1:item_u1") == 0
    assert session.ends_with_open_reply is True

    stripped = [{k: v for k, v in m.items() if k != REALTIME_META_KEY} for m in session.messages]
    assert history_digest_v2(session.messages) == history_digest_v2(stripped)


def test_defect6_non_adjacent_tool_budget_trim_no_orphan_and_empty_seed_with_warnings_not_lossless() -> None:
    """Regression test for Defect #6:
    (a) Non-adjacent [tool_call, interleaved_msg, tool_result] trimmed by budget must NEVER leave
        an orphaned RealtimeHistoryToolResult.
    (b) An empty seed that carries warnings (e.g. dropped orphan or skipped prefix) MUST report
        lossless=False in both build_realtime_history_seed and inject_history_seed."""
    import asyncio
    from collections.abc import Mapping, Sequence
    from typing import Any, List, Optional
    from flops_agent import OpenAIRealtimeClient, RealtimeSessionConfig

    # 6a-1: Non-adjacent tool call + result followed by a newer message -> drop entire span atomically.
    messages_with_tail = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c_na", "type": "function", "function": {"name": "search", "arguments": '{"q":"long query text"}'}}
            ],
        },
        {"role": "user", "content": "interleaved message " + ("x" * 100)},
        {"role": "tool", "tool_call_id": "c_na", "content": "tool output " + ("y" * 100)},
        {"role": "user", "content": "Latest question"},
    ]
    seed_trimmed = build_realtime_history_seed(messages_with_tail, max_history_chars=40)
    assert not any(isinstance(it, RealtimeHistoryToolResult) for it in seed_trimmed.items)
    assert len(seed_trimmed.items) == 1
    assert isinstance(seed_trimmed.items[0], RealtimeHistoryMessage)
    assert seed_trimmed.items[0].text == "Latest question"

    # 6a-2: Non-adjacent span is the ONLY unit -> kept intact as one valid span (no orphan, no empty).
    seed_only_span = build_realtime_history_seed(messages_with_tail[:3], max_history_chars=40)
    assert len(seed_only_span.items) == 3
    assert isinstance(seed_only_span.items[0], RealtimeHistoryToolCall)
    assert isinstance(seed_only_span.items[2], RealtimeHistoryToolResult)

    # 6b: Empty seed with warnings MUST report lossless=False on inject_history_seed!
    empty_with_warn = build_realtime_history_seed(
        [{"role": "tool", "tool_call_id": "orphan_only", "content": "dropped"}],
    )
    assert empty_with_warn.is_empty is True
    assert empty_with_warn.lossless is False
    assert any(w.code == "orphaned_tool_result_dropped" for w in empty_with_warn.warnings)

    class _NoopWS:
        def __init__(self) -> None:
            self.sent: List[str] = []

        async def send_text(self, data: str) -> None:
            self.sent.append(data)

        async def recv_text(self) -> Optional[str]:
            return None

        async def close(self, code: int = 1000, reason: str = "") -> None:
            return None

        @property
        def close_code(self) -> Optional[int]:
            return 1000

        @property
        def close_reason(self) -> str:
            return ""

    class _NoopTransport:
        async def connect(
            self,
            url: str,
            *,
            headers: Mapping[str, str],
            subprotocols: Sequence[str] = (),
            timeout: float = 30.0,
        ) -> Any:
            return _NoopWS()

    async def _run() -> None:
        client = OpenAIRealtimeClient(transport=_NoopTransport())
        sess = await client.connect(RealtimeSessionConfig(), history_seed=empty_with_warn)
        rep = sess.initial_history_report
        assert rep is not None
        assert rep.mode == "none"
        assert rep.lossless is False
        assert any(w.code == "orphaned_tool_result_dropped" for w in rep.warnings)
        await sess.close()

    asyncio.run(_run())
