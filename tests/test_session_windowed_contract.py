"""Contract tests for windowed MutableSequence sessions and bounded compaction."""
from __future__ import annotations

from collections.abc import MutableSequence
from typing import Any, Dict, List, Optional, Tuple, overload

import pytest

from flops_agent.engine import compaction, stable_compaction as stable
from flops_agent.engine.runtime import Runtime
from flops_agent.entities.session import Session
from flops_agent.seams.compaction_store import CompactionRecord
from flops_agent.seams.database import InMemoryDatabase


class _CountingWindowSequence(MutableSequence[Dict[str, Any]]):
    """MutableSequence that records every index read so tests prove prefix is untouched."""

    def __init__(self, items: List[Dict[str, Any]], *, forbidden_before: int = 0, allowed_points: set[int] | None = None) -> None:
        self._items = list(items)
        self.forbidden_before = forbidden_before
        self.allowed_points = set(allowed_points or ())
        self.read_indices: List[int] = []

    def __len__(self) -> int:
        return len(self._items)

    @overload
    def __getitem__(self, index: int) -> Dict[str, Any]: ...
    @overload
    def __getitem__(self, index: slice) -> List[Dict[str, Any]]: ...
    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self._items))
            return [self[i] for i in range(start, stop, step)]
        i = index if index >= 0 else len(self._items) + index
        if i < self.forbidden_before and i not in self.allowed_points:
            raise AssertionError(f"Forbidden prefix read at index {i} (< {self.forbidden_before})")
        self.read_indices.append(i)
        return self._items[i]

    def __setitem__(self, index: Any, value: Any) -> None:
        self._items[index] = value

    def __delitem__(self, index: Any) -> None:
        del self._items[index]

    def insert(self, index: int, value: Dict[str, Any]) -> None:
        self._items.insert(index, value)


class _WindowedDB(InMemoryDatabase):
    def __init__(self) -> None:
        super().__init__()
        self.open_calls = 0

    def open_session_messages(
        self,
        session_id: str,
        *,
        owner_id: str = "",
        keys: Any = None,
        meta: Any = None,
    ) -> MutableSequence[Dict[str, Any]]:
        self.open_calls += 1
        return _CountingWindowSequence(self.load_messages(session_id, owner_id=owner_id))


def test_runtime_preserves_mutable_sequence_via_open_session_messages() -> None:
    db = _WindowedDB()
    db.append_messages("s1", [{"role": "user", "content": "hi", "_msg_id": "m0"}], owner_id="u1")
    rt = Runtime(database=db)
    sess = rt.load_session_sync("s1", owner_id="u1")
    assert sess is not None
    assert db.open_calls == 1
    assert isinstance(sess.messages, _CountingWindowSequence)
    assert len(sess.messages) == 1


def test_in_memory_database_bounded_read_helpers() -> None:
    db = InMemoryDatabase()
    msgs = [{"role": "user", "content": f"m{i}", "_msg_id": f"id-{i}"} for i in range(10)]
    db.append_messages("s1", msgs, owner_id="u1")
    assert [m["_msg_id"] for m in db.load_tail("s1", 3, owner_id="u1")] == ["id-7", "id-8", "id-9"]
    assert db.load_tail("s1", 0, owner_id="u1") == []
    assert db.load_message("s1", "id-4", owner_id="u1") == msgs[4]
    assert db.load_message("s1", "missing", owner_id="u1") is None
    batches = list(db.iter_messages("s1", start=2, end=8, batch_size=3, owner_id="u1"))
    assert len(batches) == 2
    assert [m["_msg_id"] for b in batches for m in b] == [f"id-{i}" for i in range(2, 8)]


def test_session_intent_apis_and_standard_sequence_semantics() -> None:
    msgs: List[Dict[str, Any]] = [
        {"role": "user", "content": "u0", "external_id": "m0"},
        {
            "role": "assistant",
            "content": "",
            "external_id": "m1",
            "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "ok", "external_id": "m2"},
        {"role": "assistant", "content": "done", "external_id": "m3"},
        {"role": "user", "content": "u1", "external_id": "m4"},
        {"role": "assistant", "content": "ans1", "external_id": "m5"},
    ]
    # Tail-first operations must not touch prefix when match is in tail.
    seq = _CountingWindowSequence(msgs, forbidden_before=4)
    sess = Session("s1", messages=seq)

    assert sess.get_message("m5") == msgs[5]
    assert sess.contains_message("m4") is True
    assert sess.index_of("m5") == 5
    assert sess.last_user_turn_index() == 4
    # Rewinding to last user turn only scans back to index 4, keeping index 4 and removing index 5.
    removed_count = sess.rewind_to_user_turn(-1)
    assert removed_count == 1
    assert len(sess.messages) == 5
    assert sess.messages[-1]["external_id"] == "m4"

    # Standard Python sequence semantics: `in` compares full dicts, NOT by id string!
    full_sess = Session("s2", messages=list(msgs))
    assert ("m0" in full_sess.messages) is False
    assert (msgs[0] in full_sess.messages) is True
    assert full_sess.find_tool_call("tc1") == (1, msgs[1])
    assert full_sess.has_any_tool_activity() is True


def test_stable_compaction_zero_prefix_read_and_exact_equivalence() -> None:
    cfg = compaction.ProjectionConfig()
    policy = compaction.CompactionPolicy(enabled=True, reserved_tail_messages=4)
    fmt = lambda _m: ""

    history: List[Dict[str, Any]] = []
    for i in range(40):
        history.append({"role": "user", "content": f"user turn {i}", "_msg_id": f"u{i}"})
        history.append({
            "role": "assistant",
            "content": "",
            "_msg_id": f"a{i}",
            "tool_calls": [{"id": f"tc-{i}", "type": "function", "function": {"name": "search", "arguments": f'{{"q":{i}}}'}}],
        })
        history.append({
            "role": "tool",
            "tool_call_id": f"tc-{i}",
            "content": f"result {i} " + ("x" * 260),
            "_msg_id": f"t{i}",
        })
        history.append({"role": "assistant", "content": f"reply {i}", "_msg_id": f"r{i}"})

    # Build a v3 state with summary covering [0, 120) and active tail [120, 160).
    init = stable.initial_state(
        cfg, policy, history[:120], None, format_metadata=fmt, identity_field="_msg_id"
    )
    record = CompactionRecord(
        id="sum-1",
        covers_exclusive_end=120,
        summary_text="Summary of turns 0..29 with full context " + ("detail " * 40),
        created_at=1.0,
    )
    state = stable.next_generation(
        cfg,
        policy,
        history,
        init,
        record,
        format_metadata=fmt,
        target_tokens=50_000,
        fixed_overhead_tokens=100,
    )
    assert state["tail_start"] == 120
    assert state["reinject_indices"], "expected reinjected tool results from compacted prefix"

    # Baseline projection on plain full list.
    baseline = stable.project(cfg, history, record, state, format_metadata=fmt, fixed_overhead_tokens=100)

    # Windowed sequence forbidding ALL reads < 120 except boundary predecessor (119),
    # reinject_indices, and their parent assistant indices (idx - 1).
    allowed = {119}
    for idx in state["reinject_indices"]:
        allowed.add(idx)
        allowed.add(idx - 1)
    windowed = _CountingWindowSequence(history, forbidden_before=120, allowed_points=allowed)

    # 1. Direct projection (prepare_message=None) with prefix_verified=True
    proj_direct = stable.project(
        cfg,
        windowed,
        record,
        state,
        format_metadata=fmt,
        fixed_overhead_tokens=100,
        prefix_verified=True,
    )
    assert proj_direct.messages == baseline.messages
    assert proj_direct.total_tokens == baseline.total_tokens

    # 2. Lazy projection (prepare_message supplied) with prefix_verified=True
    prepare_calls: List[str] = []
    def _prepare(msg: Dict[str, Any]) -> Dict[str, Any]:
        prepare_calls.append(str(msg.get("_msg_id")))
        return dict(msg)

    windowed_lazy = _CountingWindowSequence(history, forbidden_before=120, allowed_points=allowed)
    proj_lazy = stable.project(
        cfg,
        windowed_lazy,
        record,
        state,
        format_metadata=fmt,
        fixed_overhead_tokens=100,
        prepare_message=_prepare,
        prefix_verified=True,
    )
    assert proj_lazy.messages == baseline.messages
    assert proj_lazy.total_tokens == baseline.total_tokens
    # Must NOT have prepared the 120 summarized prefix messages!
    assert len(prepare_calls) <= (len(history) - 120) + 2 * len(state["reinject_indices"])

    # 3. Tampering boundary predecessor fails even when prefix_verified=True!
    tampered = list(history)
    tampered[119] = {**tampered[119], "_msg_id": "tampered-id"}
    verdict = stable.check_history(state, tampered, prefix_verified=True)
    assert verdict.status == "prefix_changed"
