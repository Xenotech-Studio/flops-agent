"""Offline unit tests for existing-session history conversion, fidelity markers,
and compatibility with ``Session`` and ``stable_compaction`` (NO network).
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

    # recent_message_limit=2 would land on role="tool" (index 4); alignment must pull back to index 3!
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


def test_history_seed_flags_non_recoverable_audio_reasoning_media_and_orphans() -> None:
    messages = [
        # Orphaned tool result at index 0 with no preceding assistant tool_call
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

    asst_items = [it for it in seed.items if isinstance(it, RealtimeHistoryMessage) and it.role == "assistant"]
    assert len(asst_items) == 1
    assert "[interrupted at 1200ms]" in asst_items[0].text


def test_history_seed_inline_images_and_budget_trimming() -> None:
    data_uri = "data:image/png;base64,iVBORw0KGgo="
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

    cfg = ProjectionConfig(tool_soft_trim_max_chars=500, tool_soft_trim_head_chars=150, tool_soft_trim_tail_chars=150)
    seed_full = build_realtime_history_seed(
        messages,
        projection_config=cfg,
        include_inline_images=True,
        max_history_chars=5000,
    )
    assert isinstance(seed_full.items[0], RealtimeHistoryMessage)
    assert seed_full.items[0].images == (data_uri,)

    seed = build_realtime_history_seed(
        messages,
        projection_config=cfg,
        include_inline_images=True,
        max_history_chars=200,
    )
    codes = {w.code for w in seed.warnings}
    assert "content_trimmed" in codes
    # Dropping tool call from front must also drop its paired tool result so no orphan remains.
    assert not any(isinstance(it, RealtimeHistoryToolResult) for it in seed.items)
    assert isinstance(seed.items[-1], RealtimeHistoryMessage)
    assert seed.items[-1].text == "Latest short question"


def test_format_history_as_instructions_includes_no_reexecute_notice() -> None:
    messages = [
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c_calc", "type": "function", "function": {"name": "calc", "arguments": '{"expr":"2+2"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c_calc", "content": "4"},
        {"role": "assistant", "content": "It is 4."},
    ]
    seed = build_realtime_history_seed(messages, summary="Math chat")
    rendered = format_history_as_instructions(seed, base_instructions="Be concise.")
    assert "Be concise." in rendered
    assert "Math chat" in rendered
    assert "do NOT re-execute historical tool calls" in rendered
    assert "ASSISTANT_TOOL_CALL [id=c_calc, name=calc]" in rendered
    assert "TOOL_RESULT [id=c_calc, name=calc]: 4" in rendered


def test_canonical_write_back_messages_are_session_and_compaction_compatible() -> None:
    u_msg = make_user_transcript_message("Book flight", call_id="c1", item_id="item_u1")
    tc_msg = make_assistant_tool_calls_message(
        [tool_call_from_realtime("tc_1", "book_flight", '{"dest":"SFO"}')],
        call_id="c1",
        response_id="resp_1",
    )
    tr_msg = make_tool_result_message("tc_1", {"booked": True}, call_id="c1", tool_name="book_flight")
    a_msg = make_assistant_transcript_message("Booked to SFO!", call_id="c1", item_id="item_a1")

    session = Session("sess_1", messages=[u_msg, tc_msg, tr_msg, a_msg])
    assert session.has_tool_call("tc_1")
    assert session.has_tool_result("tc_1")
    assert session.index_of("rt:c1:item_u1") == 0
    assert session.ends_with_open_reply is True

    # Non-intrusive realtime metadata must NOT change stable_compaction canonical content digests.
    stripped = [{k: v for k, v in m.items() if k != REALTIME_META_KEY} for m in session.messages]
    assert history_digest_v2(session.messages) == history_digest_v2(stripped)
