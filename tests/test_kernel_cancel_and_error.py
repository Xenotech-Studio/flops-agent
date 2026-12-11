"""Two hooks into the framework's drive loop: task cancellation must not lose the terminal state;
failure text can be customized via Runner.describe_error.

Cancellation: when the host calls ``run.task.cancel()`` (shutdown / hard cancel), the framework must
still ``finish`` (subscribers get the sentinel, terminal state lands in the store), then re-raise
CancelledError as-is (never swallow it, or shutdown would hang); the session marker is left uncleared
(recovery relies on it).
Error text: the ``Error`` event's message goes through ``describe_error``, defaulting to the raw
exception text; the host can override it with a user-facing message.
"""
import asyncio
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from flops_agent import Query, Runner, Runtime, Session  # noqa: E402
from flops_agent.engine.execution import RunStatus  # noqa: E402
from flops_agent.engine.runtime import LLMStreamRetryPolicy  # noqa: E402
from flops_agent.entities import events as ev  # noqa: E402
from conftest import finish_chunk, reasoning_chunk, text_chunk, tool_chunk  # noqa: E402


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)




class SlowLLM:
    """Yields for 50ms between each chunk -- leaves a window for external cancellation."""

    async def acompletion(self, **kw):
        async def gen():
            for i in range(50):
                await asyncio.sleep(0.05)
                yield text_chunk(f"chunk{i}")
        return gen()


class ExplodingLLM:
    async def acompletion(self, **kw):
        raise RuntimeError("provider says: quota exceeded (code 429)")


def test_task_cancel_still_finishes_run_and_reraises():
    async def go():
        runtime = Runtime(llm=SlowLLM())
        run = runtime.start(Session("s1"), Query.text("q"))
        drained = []

        async def subscriber():
            async for d in run.subscribe():
                drained.append(d)

        sub = asyncio.create_task(subscriber())
        await asyncio.sleep(0.12)                  # the stream has already started
        assert run.task is not None
        run.task.cancel()
        results = await asyncio.gather(run.task, return_exceptions=True)
        assert isinstance(results[0], asyncio.CancelledError), "CancelledError must be re-raised as-is"
        assert run.done, "must still finish after cancellation, or subscribers wait forever for the sentinel"
        assert run.status is RunStatus.STOPPED
        await asyncio.wait_for(sub, 1.0)          # the subscriber wakes up and ends normally
        assert runtime.runs.find("s1") is None    # removed from the pool
    _run(go())
    print("test_task_cancel_still_finishes_run_and_reraises OK")


def test_describe_error_shapes_the_error_event():
    async def go():
        class FriendlyRunner(Runner):
            def describe_error(self, exc):
                return "Model quota exhausted, please try again later" if "quota" in str(exc) else str(exc)

        run = Runtime(llm=ExplodingLLM(), runner=FriendlyRunner).start(Session("s1"), Query.text("q"))
        events = [d.event async for d in run]
        errors = [e for e in events if isinstance(e, ev.Error)]
        assert run.status is RunStatus.FAILED
        assert errors and errors[0].message == "Model quota exhausted, please try again later", errors
    _run(go())
    print("test_describe_error_shapes_the_error_event OK")


def test_describe_error_default_is_the_exception_text():
    async def go():
        run = Runtime(llm=ExplodingLLM()).start(Session("s1"), Query.text("q"))
        events = [d.event async for d in run]
        errors = [e for e in events if isinstance(e, ev.Error)]
        assert errors and "quota exceeded" in errors[0].message
    _run(go())
    print("test_describe_error_default_is_the_exception_text OK")


def test_hard_cancel_with_failed_cleanup_reports_failure_without_cancelled_event():
    async def go():
        entered = asyncio.Event()
        emitted = []

        class FailureRunner(Runner):
            async def accept_query(self):
                entered.set()
                await asyncio.Event().wait()

            async def on_cancelled(self):
                raise OSError("snapshot write failed")

            async def emit(self, event):
                emitted.append(event)
                await super().emit(event)

        runtime = Runtime(runner=FailureRunner)
        run = runtime.start(Session("s_failed_cancel"), Query.text("q"))
        await asyncio.wait_for(entered.wait(), 2)
        await run.stop()
        assert run.task is not None
        run.task.cancel()
        result = await asyncio.wait_for(asyncio.gather(run.task, return_exceptions=True), 2)
        assert isinstance(result[0], asyncio.CancelledError)
        assert run.status is RunStatus.FAILED
        assert any(isinstance(event, ev.Error) for event in emitted)
        assert not any(isinstance(event, ev.Cancelled) for event in emitted)
    _run(go())


def test_completed_stop_during_shutdown_is_persisted_as_terminal():
    from flops_agent.seams.run_store import InMemoryRunStore

    async def go():
        entered = asyncio.Event()
        release = asyncio.Event()

        class ShutdownRunner(Runner):
            async def on_cancelled(self):
                entered.set()
                await release.wait()

        store = InMemoryRunStore()
        runtime = Runtime(llm=SlowLLM(), runner=ShutdownRunner, run_store=store)
        run = runtime.start(Session("s_stop_reload"), Query.text("q"))
        await run.stop()
        await asyncio.wait_for(entered.wait(), 2)
        await runtime.shutdown()
        release.set()
        assert run.task is not None
        await asyncio.wait_for(run.task, 2)
        assert run.status is RunStatus.STOPPED
        meta = store.get_meta(run.id)
        assert meta is not None and meta.status == "stopped"
        assert run.id not in store.list_active_run_ids()

    _run(go())


_TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in _TESTS:
        t()
    print(f"\nALL {len(_TESTS)} CANCEL/ERROR TESTS PASSED")


def test_hard_cancel_after_stop_emits_cancelled_and_runs_on_run_end():
    """The host calls stop() then task.cancel(): the framework must wind down through on_cancelled,
    emit Cancelled, then call on_run_end before re-raising; a shutdown-style cancel (without stop())
    does not emit Cancelled."""
    async def go():
        calls = []

        class R(Runner):
            async def on_cancelled(self):
                calls.append("on_cancelled")

            async def on_run_end(self, status):
                calls.append(("on_run_end", status))

        runtime = Runtime(llm=SlowLLM(), runner=R)
        run = runtime.start(Session("s1"), Query.text("q"))
        got = []

        async def sub():
            async for d in run.subscribe():
                got.append(d.event)

        s = asyncio.create_task(sub())
        await asyncio.sleep(0.12)
        await run.stop()                 # explicit stop ...
        run.task.cancel()                # ... then a hard cancel, without waiting for that to finish
        await asyncio.gather(run.task, return_exceptions=True)
        await asyncio.wait_for(s, 1.0)
        assert "on_cancelled" in calls
        assert ("on_run_end", RunStatus.STOPPED) in calls
        assert any(isinstance(e, ev.Cancelled) for e in got)
    _run(go())
    print("test_hard_cancel_after_stop_emits_cancelled_and_runs_on_run_end OK")


def test_on_run_end_runs_after_finish_on_normal_completion():
    async def go():
        seen = []

        class R(Runner):
            async def on_run_end(self, status):
                seen.append((status, self.run.done))

        run = Runtime(llm=ExplodingLLM(), runner=R).start(Session("s1"), Query.text("q"))
        async for _ in run:
            pass
        await asyncio.gather(run.task, return_exceptions=True)
        assert seen == [(RunStatus.FAILED, True)], seen   # only called after finish has landed the terminal state
    _run(go())
    print("test_on_run_end_runs_after_finish_on_normal_completion OK")


def test_stream_acc_cleared_after_commit_before_post_tool_cancel():
    """Once build_reply() commits the assistant turn to session, stream_acc must be None
    so cancellation during on_step_end() or at loop()'s top-of-step stop_requested check
    never sees a stale accumulator from the already-committed step."""
    async def go():
        # Path 1: hard cancel strikes during on_step_end() after tool execution finishes.
        entered_step_end = asyncio.Event()
        observed_hard = []

        class ToolOnceLLM:
            async def acompletion(self, **kw):
                async def gen():
                    yield reasoning_chunk("thinking step 1")
                    yield tool_chunk("ping", {"x": 1}, cid="call_post_tool_hard")
                    yield finish_chunk("tool_calls")
                return gen()

        class HardCancelRunner(Runner):
            async def execute_tool(self, call, stream_sink=None):
                return {"ok": True}

            async def on_step_end(self):
                entered_step_end.set()
                await asyncio.sleep(10)

            async def on_cancelled(self):
                observed_hard.append(self.stream_acc)

        runtime = Runtime(llm=ToolOnceLLM(), runner=HardCancelRunner)
        run = runtime.start(Session("s_hard"), Query.text("q"))
        await asyncio.wait_for(entered_step_end.wait(), 2.0)
        await run.stop()
        assert run.task is not None
        run.task.cancel()
        await asyncio.gather(run.task, return_exceptions=True)
        assert observed_hard == [None], f"stale stream_acc leaked into on_cancelled: {observed_hard!r}"

        # Path 2: soft stop requested while the last tool finishes -> loop() exits at top-of-step
        # BEFORE the next run_step() resets per-step state.
        observed_soft = []

        class SoftStopRunner(Runner):
            async def execute_tool(self, call, stream_sink=None):
                await self.run.stop()
                return {"ok": True}

            async def on_cancelled(self):
                observed_soft.append(self.stream_acc)

        runtime2 = Runtime(llm=ToolOnceLLM(), runner=SoftStopRunner)
        run2 = runtime2.start(Session("s_soft"), Query.text("q"))
        async for _ in run2:
            pass
        assert run2.status is RunStatus.STOPPED
        assert observed_soft == [None], f"stale stream_acc leaked on soft stop: {observed_soft!r}"
    _run(go())
    print("test_stream_acc_cleared_after_commit_before_post_tool_cancel OK")


def test_stream_acc_preserved_when_cancelled_mid_stream():
    """Mid-stream cancellation (before build_reply commits) must STILL expose stream_acc
    to on_cancelled so interruption snapshots can capture uncommitted partial output."""
    async def go():
        captured = []

        class R(Runner):
            async def on_cancelled(self):
                captured.append(self.stream_acc.text if self.stream_acc is not None else None)

        runtime = Runtime(llm=SlowLLM(), runner=R)
        run = runtime.start(Session("s_mid"), Query.text("q"))
        await asyncio.sleep(0.12)
        await run.stop()
        assert run.task is not None
        run.task.cancel()
        await asyncio.gather(run.task, return_exceptions=True)
        assert len(captured) == 1 and captured[0] is not None and "chunk0" in captured[0], captured
    _run(go())
    print("test_stream_acc_preserved_when_cancelled_mid_stream OK")


def test_stream_acc_cleared_when_silent_reply_rescue_arms():
    """If arm_reply_rescue() returns True without landing a turn, stream_acc must be cleared
    so a stop arriving before the rescue step starts does not snapshot the discarded attempt."""
    async def go():
        observed = []

        class ReasoningOnlyLLM:
            async def acompletion(self, **kw):
                async def gen():
                    yield reasoning_chunk("silent thinking only")
                    yield finish_chunk("stop")
                return gen()

        class RescueCancelRunner(Runner):
            def arm_reply_rescue(self):
                self.reply_rescue = {"applied": False}
                return True

            async def ending_after_step(self, step_completed):
                await self.run.stop()
                return await super().ending_after_step(step_completed)

            async def on_cancelled(self):
                observed.append(self.stream_acc)

        runtime = Runtime(llm=ReasoningOnlyLLM(), runner=RescueCancelRunner)
        run = runtime.start(Session("s_rescue"), Query.text("q"))
        async for _ in run:
            pass
        assert run.status is RunStatus.STOPPED
        assert observed == [None], observed
    _run(go())
    print("test_stream_acc_cleared_when_silent_reply_rescue_arms OK")


def test_stream_acc_cleared_during_retry_backoff_cancel():
    """When an LLM attempt fails mid-stream with partial text/tool_calls and enters retry
    backoff, stream_acc must be cleared before retry emit/hook/sleep awaits so cancellation
    during backoff never persists the discarded attempt."""
    async def go():
        entered_retry = asyncio.Event()
        observed = []

        class FlakyPartialLLM:
            async def acompletion(self, **kw):
                async def gen():
                    yield text_chunk("partial failed text")
                    yield tool_chunk("exec", {"cmd": "x"}, cid="call_failed_attempt")
                    raise RuntimeError("transient disconnect")
                return gen()

        class RetryCancelRunner(Runner):
            async def on_llm_stream_retry(self, attempt, exc, partial_text):
                # Even BEFORE product hook runs, framework has already cleared stream_acc.
                assert self.stream_acc is None, f"expected None in retry hook, got {self.stream_acc!r}"
                entered_retry.set()

            async def on_cancelled(self):
                observed.append(self.stream_acc)

        policy = LLMStreamRetryPolicy(
            max_attempts=2,
            backoffs=(5.0,),
            is_retriable=lambda exc: isinstance(exc, RuntimeError),
        )
        runtime = Runtime(llm=FlakyPartialLLM(), runner=RetryCancelRunner, llm_stream_retry=policy)
        run = runtime.start(Session("s_retry_cancel"), Query.text("q"))
        await asyncio.wait_for(entered_retry.wait(), 2.0)
        await run.stop()
        assert run.task is not None
        run.task.cancel()
        await asyncio.gather(run.task, return_exceptions=True)
        assert observed == [None], f"discarded retry attempt leaked stream_acc: {observed!r}"
    _run(go())
    print("test_stream_acc_cleared_during_retry_backoff_cancel OK")


def test_stream_acc_cleared_when_steer_abandoned_and_stop_races():
    """When pre-output steer abandons an attempt that already accumulated reasoning and a
    stop/cancel wins before _accept_steer() builds a new request, on_cancelled must NOT
    observe the abandoned reasoning in stream_acc."""
    async def go():
        saw_reasoning = asyncio.Event()
        observed = []

        class ReasoningStallLLM:
            async def acompletion(self, **kw):
                async def gen():
                    yield reasoning_chunk("abandoned reasoning before steer")
                    saw_reasoning.set()
                    await asyncio.sleep(10)
                return gen()

        class SteerStopRunner(Runner):
            async def _accept_steer(self):
                # Simulate stop winning right as _accept_steer begins.
                await self.run.stop()
                await super()._accept_steer()

            async def on_cancelled(self):
                observed.append(
                    self.stream_acc.reasoning if self.stream_acc is not None else None
                )

        runtime = Runtime(llm=ReasoningStallLLM(), runner=SteerStopRunner)
        run = runtime.start(Session("s_steer_stop"), Query.text("q"))
        await asyncio.wait_for(saw_reasoning.wait(), 2.0)
        runtime.deliver("s_steer_stop", {"role": "user", "content": "steer msg"}, when="step")
        await asyncio.wait_for(run.wait(), 2.0)
        assert run.status is RunStatus.STOPPED
        assert observed == [None], f"abandoned steer reasoning leaked into on_cancelled: {observed!r}"
    _run(go())
    print("test_stream_acc_cleared_when_steer_abandoned_and_stop_races OK")


def test_dispatch_committed_count_advances_before_on_tool_result_and_clears_on_suspend():
    """Framework contract: ``in_dispatch`` and ``dispatch_committed_count`` must advance
    synchronously right after ``session.append(tool_msg)`` (BEFORE ``on_tool_result`` awaits)
    so hard cancellation during post-tool hooks sees the exact already-committed count."""
    async def go():
        entered_on_tool_result = asyncio.Event()
        observed = []

        class TwoToolLLM:
            async def acompletion(self, **kw):
                async def gen():
                    yield tool_chunk("t0", {"i": 0}, cid="call_0", index=0)
                    yield tool_chunk("t1", {"i": 1}, cid="call_1", index=1)
                    yield finish_chunk("tool_calls")
                return gen()

        class PostToolCancelRunner(Runner):
            async def execute_tool(self, call, stream_sink=None):
                return {"ok": call.id}

            async def on_tool_result(self, call, result, index):
                # Framework MUST already have advanced dispatch_committed_count to index + 1!
                assert self.in_dispatch is True
                assert self.dispatch_committed_count == index + 1
                entered_on_tool_result.set()
                await asyncio.sleep(10)

            async def on_cancelled(self):
                observed.append((self.stream_acc, self.in_dispatch, self.dispatch_committed_count))

        runtime = Runtime(llm=TwoToolLLM(), runner=PostToolCancelRunner)
        session = Session("s_post_tool_slot")
        run = runtime.start(session, Query.text("q"))
        await asyncio.wait_for(entered_on_tool_result.wait(), 2.0)
        await run.stop()
        assert run.task is not None
        run.task.cancel()
        await asyncio.gather(run.task, return_exceptions=True)
        assert observed == [(None, True, 1)], f"expected (None, True, 1), got {observed!r}"
        # Confirm tool 0 message was indeed already appended to session
        tool_msgs = [m for m in session.messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "call_0"
    _run(go())
    print("test_dispatch_committed_count_advances_before_on_tool_result_and_clears_on_suspend OK")


def test_cancel_settlement_survives_repeated_hard_cancel_without_republishing():
    async def go():
        in_hook = asyncio.Event()
        finish_hook = asyncio.Event()
        frame_delivered = asyncio.Event()
        finish_emit = asyncio.Event()
        calls = []

        class SettlementRunner(Runner):
            async def execute_tool(self, call, stream_sink=None):
                await self.run.stop()
                return {"ok": True}

            async def on_cancelled(self):
                calls.append("hook")
                in_hook.set()
                await finish_hook.wait()

            async def emit(self, event):
                await super().emit(event)
                if isinstance(event, ev.Cancelled):
                    calls.append("frame")
                    frame_delivered.set()
                    await finish_emit.wait()

        class OneToolLLM:
            async def acompletion(self, **kw):
                async def gen():
                    yield tool_chunk("ping", {"x": 1}, cid="call_reentry")
                    yield finish_chunk("tool_calls")
                return gen()

        runtime = Runtime(llm=OneToolLLM(), runner=SettlementRunner)
        run = runtime.start(Session("s_reentry"), Query.text("q"))
        await asyncio.wait_for(in_hook.wait(), 2.0)
        assert run.task is not None
        run.task.cancel()
        await asyncio.sleep(0)
        assert calls == ["hook"]
        finish_hook.set()
        await asyncio.wait_for(frame_delivered.wait(), 2.0)
        run.task.cancel()
        await asyncio.sleep(0)
        assert calls == ["hook", "frame"]
        finish_emit.set()
        result = await asyncio.wait_for(asyncio.gather(run.task, return_exceptions=True), 2.0)
        assert isinstance(result[0], asyncio.CancelledError)
        assert calls == ["hook", "frame"]
        assert run.status is RunStatus.STOPPED
    _run(go())


_TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in _TESTS:
        t()
    print(f"\nALL {len(_TESTS)} CANCEL/ERROR TESTS PASSED")
