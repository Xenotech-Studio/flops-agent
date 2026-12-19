"""Regression tests for Runtime's per-session serialized & cancel-shielded database lane."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
import os
import sys
import threading
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from flops_agent import InMemoryDatabase, Runtime, Session  # noqa: E402

_CTX_KEY: ContextVar[str] = ContextVar("test_session_io_lane_key", default="")


class InstrumentedDatabase(InMemoryDatabase):
    """Thread-safe in-memory database recording per-session concurrency, order, and keys."""

    def __init__(self) -> None:
        super().__init__()
        self._guard = threading.Lock()
        self.active_by_session: Dict[Tuple[str, str], int] = {}
        self.max_concurrent_by_session: Dict[Tuple[str, str], int] = {}
        self.global_active = 0
        self.max_global_concurrent = 0
        self.events: List[Tuple[str, str, str]] = []
        self.seen_keys: List[Tuple[str, Optional[Mapping[str, Any]], str]] = []
        self.block_append_once: Optional[Tuple[threading.Event, threading.Event]] = None
        self.block_patch_once: Optional[Tuple[threading.Event, threading.Event]] = None
        self.block_sessions_barrier: Optional[threading.Barrier] = None
        self.fail_next_append: Optional[Exception] = None
        self.fail_next_patch: Optional[Exception] = None

    def _enter(self, owner_id: str, session_id: str, op: str) -> None:
        key = (owner_id, session_id)
        with self._guard:
            self.active_by_session[key] = self.active_by_session.get(key, 0) + 1
            self.max_concurrent_by_session[key] = max(
                self.max_concurrent_by_session.get(key, 0),
                self.active_by_session[key],
            )
            self.global_active += 1
            self.max_global_concurrent = max(self.max_global_concurrent, self.global_active)
            self.events.append(("start", session_id, op))

    def _exit(self, owner_id: str, session_id: str, op: str) -> None:
        key = (owner_id, session_id)
        with self._guard:
            self.events.append(("end", session_id, op))
            self.active_by_session[key] -= 1
            self.global_active -= 1

    def append_messages(
        self,
        session_id: str,
        messages: List[Dict[str, Any]],
        *,
        owner_id: str = "",
        keys: Optional[Mapping[str, Any]] = None,
    ) -> None:
        op = f"append:{len(messages)}"
        self._enter(owner_id, session_id, op)
        try:
            with self._guard:
                self.seen_keys.append((op, dict(keys) if keys is not None else None, _CTX_KEY.get()))
                blocker = self.block_append_once
                self.block_append_once = None
                err = self.fail_next_append
                self.fail_next_append = None
                barrier = self.block_sessions_barrier
            if blocker is not None:
                entered, release = blocker
                entered.set()
                assert release.wait(5.0)
            if barrier is not None:
                barrier.wait(timeout=5.0)
            if err is not None:
                raise err
            super().append_messages(session_id, messages, owner_id=owner_id, keys=keys)
        finally:
            self._exit(owner_id, session_id, op)

    def replace_message(
        self,
        session_id: str,
        index: int,
        message: Dict[str, Any],
        *,
        owner_id: str = "",
        keys: Optional[Mapping[str, Any]] = None,
    ) -> None:
        op = f"replace:{index}"
        self._enter(owner_id, session_id, op)
        try:
            super().replace_message(session_id, index, message, owner_id=owner_id, keys=keys)
        finally:
            self._exit(owner_id, session_id, op)

    def patch_meta(
        self,
        session_id: str,
        fields: Dict[str, Any],
        *,
        owner_id: str = "",
        keys: Optional[Mapping[str, Any]] = None,
    ) -> None:
        op = f"patch:{','.join(sorted(fields))}"
        self._enter(owner_id, session_id, op)
        try:
            with self._guard:
                self.seen_keys.append((op, dict(keys) if keys is not None else None, _CTX_KEY.get()))
                blocker = self.block_patch_once
                self.block_patch_once = None
                err = self.fail_next_patch
                self.fail_next_patch = None
            if blocker is not None:
                entered, release = blocker
                entered.set()
                assert release.wait(5.0)
            if err is not None:
                raise err
            super().patch_meta(session_id, fields, owner_id=owner_id, keys=keys)
        finally:
            self._exit(owner_id, session_id, op)


def test_cancelled_persist_waits_for_thread_before_cancel_snapshot_and_repeated_cancel() -> None:
    async def go() -> None:
        db = InstrumentedDatabase()
        entered = threading.Event()
        release = threading.Event()
        db.block_append_once = (entered, release)

        rt = Runtime(database=db)
        session = Session("s1", owner_id="u1")
        session.append({"role": "user", "content": "msg1"})

        async def worker() -> None:
            try:
                await rt.persist_session_delta(session)
            except asyncio.CancelledError:
                session.append({"role": "assistant", "content": "[cancelled]"})
                await rt.persist_session_delta(session)
                await rt.patch_session_meta(session, {"cancel_settled": True})
                raise

        task = asyncio.create_task(worker())
        assert await asyncio.to_thread(entered.wait, 3.0)
        # Cancel repeatedly while the worker thread is still running.
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0.01)
        assert not task.done(), "must keep waiting for the in-flight worker thread"
        assert len(session.messages) == 1, "cancel handler must not run before thread finishes"

        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3.0)

        assert db.max_concurrent_by_session[("u1", "s1")] == 1
        assert [m["content"] for m in db.load_messages("s1", owner_id="u1")] == ["msg1", "[cancelled]"]
        assert (db.load_meta("s1", owner_id="u1") or {}).get("cancel_settled") is True

    asyncio.run(go())


def test_cancel_while_waiting_for_lock_propagates_immediately_without_blocking() -> None:
    async def go() -> None:
        db = InstrumentedDatabase()
        entered = threading.Event()
        release = threading.Event()
        db.block_append_once = (entered, release)

        rt = Runtime(database=db)
        session = Session("s1", owner_id="u1")
        session.append({"role": "user", "content": "first"})

        holder = asyncio.create_task(rt.persist_session_delta(session))
        assert await asyncio.to_thread(entered.wait, 3.0)

        waiter = asyncio.create_task(rt.patch_session_meta(session, {"queued": True}))
        await asyncio.sleep(0.01)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, 1.0)

        release.set()
        await asyncio.wait_for(holder, 3.0)
        assert (db.load_meta("s1", owner_id="u1") or {}).get("queued") is None
        assert db.count_messages("s1", owner_id="u1") == 1

    asyncio.run(go())


def test_exception_releases_lock_both_normally_and_during_cancellation() -> None:
    async def go() -> None:
        db = InstrumentedDatabase()
        rt = Runtime(database=db)
        session = Session("s1", owner_id="u1")
        session.append({"role": "user", "content": "msg1"})

        # 1) Normal exception releases lock so subsequent writes succeed.
        db.fail_next_patch = RuntimeError("transient patch failure")
        with pytest.raises(RuntimeError, match="transient patch failure"):
            await rt.patch_session_meta(session, {"a": 1})
        await rt.patch_session_meta(session, {"a": 2})
        assert (db.load_meta("s1", owner_id="u1") or {}).get("a") == 2

        # 2) Exception raised while draining after cancellation releases lock and propagates CancelledError.
        entered = threading.Event()
        release = threading.Event()
        db.block_patch_once = (entered, release)
        db.fail_next_patch = RuntimeError("write failed during cancel")

        task = asyncio.create_task(rt.patch_session_meta(session, {"b": 1}))
        assert await asyncio.to_thread(entered.wait, 3.0)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3.0)

        # Lock must be free for the next operation.
        await asyncio.wait_for(rt.patch_session_meta(session, {"after_error": True}), 2.0)
        assert (db.load_meta("s1", owner_id="u1") or {}).get("after_error") is True

    asyncio.run(go())


def test_different_sessions_run_in_parallel() -> None:
    async def go() -> None:
        db = InstrumentedDatabase()
        db.block_sessions_barrier = threading.Barrier(2)
        rt = Runtime(database=db)
        s1 = Session("s1", owner_id="u1")
        s2 = Session("s2", owner_id="u1")
        s1.append({"role": "user", "content": "one"})
        s2.append({"role": "user", "content": "two"})

        await asyncio.wait_for(
            asyncio.gather(
                rt.persist_session_delta(s1),
                rt.persist_session_delta(s2),
            ),
            5.0,
        )
        assert db.max_global_concurrent == 2
        assert db.max_concurrent_by_session[("u1", "s1")] == 1
        assert db.max_concurrent_by_session[("u1", "s2")] == 1

    asyncio.run(go())


def test_patch_session_meta_contract_contextvars_and_ordering() -> None:
    async def go() -> None:
        db = InstrumentedDatabase()
        rt = Runtime(database=db)
        session = Session("s1", owner_id="u1")
        session.append({"role": "assistant", "content": "step1"})
        await rt.persist_session_delta(session)

        # Contextvar + keys forwarding + None deletion + empty patch no-op.
        tok = _CTX_KEY.set("ctx-secret-scope")
        try:
            await rt.patch_session_meta(session, {"title": "Hello", "temp": "x"}, keys={"k": "v"})
            await rt.patch_session_meta(session, {"temp": None})
            before_events = len(db.events)
            await rt.patch_session_meta(session, {})
            assert len(db.events) == before_events
        finally:
            _CTX_KEY.reset(tok)

        meta = db.load_meta("s1", owner_id="u1") or {}
        assert meta == {"title": "Hello"}
        assert ("patch:temp,title", {"k": "v"}, "ctx-secret-scope") in db.seen_keys

        # Suspend + replace + history + patch ordering with parent & with_overrides derived runtime.
        derived = rt.with_overrides(model="m2")
        entered = threading.Event()
        release = threading.Event()
        db.block_patch_once = (entered, release)

        t_susp = asyncio.create_task(rt.mark_session_suspended_async(session, {"kind": "ask", "run_id": "r1"}))
        assert await asyncio.to_thread(entered.wait, 3.0)

        session.messages[0]["content"] = "step1-truncated"
        session.append({"role": "tool", "tool_call_id": "tc1", "content": "ok"})
        t_rep = asyncio.create_task(derived.replace_session_message(session, 0))
        t_hist = asyncio.create_task(derived.persist_session_delta(session))
        t_meta = asyncio.create_task(derived.patch_session_meta(session, {"updated_at": "2026-12-19T00:00:00Z"}))
        await asyncio.sleep(0.02)
        release.set()

        await asyncio.wait_for(asyncio.gather(t_susp, t_rep, t_hist, t_meta), 5.0)
        assert db.max_concurrent_by_session[("u1", "s1")] == 1
        assert db.load_messages("s1", owner_id="u1")[0]["content"] == "step1-truncated"
        assert len(db.load_messages("s1", owner_id="u1")) == 2
        meta_after = db.load_meta("s1", owner_id="u1") or {}
        assert meta_after["pending_interaction"]["kind"] == "ask"
        assert meta_after["updated_at"] == "2026-12-19T00:00:00Z"

    asyncio.run(go())


def test_runtime_reusable_across_repeated_event_loops() -> None:
    db = InstrumentedDatabase()
    rt = Runtime(database=db)
    session = Session("s_reloop", owner_id="u1")

    async def contend(tag: str) -> None:
        await asyncio.gather(
            rt.patch_session_meta(session, {f"k1_{tag}": 1}),
            rt.patch_session_meta(session, {f"k2_{tag}": 2}),
        )

    asyncio.run(contend("a"))
    asyncio.run(contend("b"))
    meta = db.load_meta("s_reloop", owner_id="u1") or {}
    assert meta == {"k1_a": 1, "k2_a": 2, "k1_b": 1, "k2_b": 2}


def test_clear_session_suspended_if_is_atomic_cancel_shielded_and_serialized() -> None:
    async def go() -> None:
        db = InstrumentedDatabase()
        rt = Runtime(database=db)
        session = Session("s_cas", owner_id="u1")
        await rt.mark_session_suspended_async(session, {"kind": "review", "review_id": "rev_1"})

        # Non-matching predicate leaves both memory and database untouched.
        assert await rt.clear_session_suspended_if(
            session, lambda m: isinstance(m, dict) and m.get("review_id") == "rev_other"
        ) is False
        assert session.meta.get(session.suspended_field, {}).get("review_id") == "rev_1"
        assert (db.load_meta("s_cas", owner_id="u1") or {}).get(session.suspended_field, {}).get("review_id") == "rev_1"

        # Matching clear cancelled mid-write must wait for the worker thread before
        # a concurrent marker write enters the session lane (no overlap / reorder).
        entered = threading.Event()
        release = threading.Event()
        db.block_patch_once = (entered, release)

        clear_task = asyncio.create_task(
            rt.clear_session_suspended_if(
                session, lambda m: isinstance(m, dict) and m.get("review_id") == "rev_1"
            )
        )
        assert await asyncio.to_thread(entered.wait, 3.0)

        # Start a concurrent re-mark for a newer review while the clear is mid-flight,
        # and repeatedly cancel the clear task.
        remark_task = asyncio.create_task(
            rt.mark_session_suspended_async(session, {"kind": "review", "review_id": "rev_2"})
        )
        for _ in range(3):
            clear_task.cancel()
            await asyncio.sleep(0.01)
        assert not clear_task.done()
        assert not remark_task.done(), "concurrent marker write must wait for cancelled clear's thread"

        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(clear_task, 3.0)
        await asyncio.wait_for(remark_task, 3.0)

        assert db.max_concurrent_by_session[("u1", "s_cas")] == 1
        final_marker = (db.load_meta("s_cas", owner_id="u1") or {}).get(session.suspended_field)
        assert isinstance(final_marker, dict) and final_marker.get("review_id") == "rev_2"

    asyncio.run(go())
