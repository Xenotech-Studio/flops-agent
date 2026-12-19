"""isMeta user notifications must never be middle-omitted by the read-time soft-trim.

Regression: a forwarded-WeChat / background-task notification is injected as a
``role=user, isMeta=True`` message. Once it is no longer the *latest* user message (regime B),
regime A's 600-char ``middle_omit_trim`` used to cut its middle out -- corrupting the numbered
list inside (the reported "~176 chars missing from the middle") with no way for the agent to
recover the elided span. It must now pass through untouched, while a genuine large *user paste*
in the same historical position is still trimmed.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from flops_agent.engine.compaction import ProjectionConfig  # noqa: E402


def _fmt(_meta):
    return ""


def _wechat_notification_body() -> str:
    head = "【微信新消息】\n- 会话: 项目群\n\n【正文】\n"
    entries = "\n".join(
        f"{i}. 发言人{i}：这是第 {i} 条转发的聊天记录明细，内容足够长以撑开正文，"
        f"确保整段正文远超过 regime A 的 600 字符预算，从而触发中段省略；补一些字数占位。" for i in range(1, 8)
    )
    tail = "\n\n这条来自你挂的微信监听器。要回复用 resource_node_wechat_send。"
    return head + entries + tail


def _project(messages):
    cfg = ProjectionConfig()  # defaults: soft-trim on, regime A = 600 chars, exempt_meta = True
    # No regime-B override -> every user message weighed/built under regime A (600).
    out = cfg.expand_canonical_to_llm_messages(messages, format_metadata=_fmt)
    return [m for m in out if m.get("role") == "user"]


def test_ismeta_notification_survives_soft_trim():
    body = _wechat_notification_body()
    assert len(body) > 600, "fixture must exceed regime-A budget to exercise the trim"
    messages = [
        {"role": "user", "content": body, "isMeta": True, "kind": "task_event"},
        {"role": "user", "content": "后面再来一条真实用户消息，把 isMeta 挤成历史（非最新）。"},
    ]
    users = _project(messages)
    injected = users[0]["content"]
    # Full body preserved -- including the middle entries that used to be omitted.
    assert injected == body, "isMeta notification must not be trimmed"
    for i in range(1, 8):
        assert f"\n{i}. " in ("\n" + injected), f"entry {i} missing from projected body"
    assert "…" not in injected and "字符" not in injected.split("【正文】")[1].split("这条来自")[0][:5], \
        "no middle-omission marker expected in an exempt message"


def test_real_user_paste_still_trimmed():
    """The exemption is scoped to isMeta -- a plain large user paste in the same historical
    slot is still middle-omitted, so we didn't disable the feature wholesale."""
    paste = "".join(f"行{i} 这是一段很长的粘贴内容。" for i in range(1, 120))
    assert len(paste) > 600
    messages = [
        {"role": "user", "content": paste},
        {"role": "user", "content": "最新的真实用户消息。"},
    ]
    users = _project(messages)
    projected = users[0]["content"]
    assert projected != paste, "a plain historical user paste should still be trimmed"
    assert len(projected) <= 600 + 64, "trimmed paste should sit around the regime-A budget"


def test_exempt_flag_off_restores_old_behavior():
    body = _wechat_notification_body()
    cfg = ProjectionConfig(user_msg_soft_trim_exempt_meta=False)
    messages = [
        {"role": "user", "content": body, "isMeta": True, "kind": "task_event"},
        {"role": "user", "content": "最新消息。"},
    ]
    out = cfg.expand_canonical_to_llm_messages(messages, format_metadata=_fmt)
    injected = [m for m in out if m.get("role") == "user"][0]["content"]
    assert injected != body and len(injected) <= 600 + 64, \
        "with the exemption off, isMeta reverts to being trimmed"


def test_default_does_not_equate_is_system_with_ismeta():
    """Default compat field is 'isMeta'; 'is_system' must NOT be silently exempted."""
    body = _wechat_notification_body()
    messages = [
        {"role": "user", "content": body, "is_system": True},
        {"role": "user", "content": "最新用户消息。"},
    ]
    users = _project(messages)
    assert users[0]["content"] != body and len(users[0]["content"]) <= 600 + 64


def test_custom_exempt_field_is_system_and_empty_field():
    body = _wechat_notification_body()
    messages = [
        {"role": "user", "content": body, "is_system": True},
        {"role": "user", "content": body, "isMeta": True},
        {"role": "user", "content": "最新消息。"},
    ]
    cfg_sys = ProjectionConfig(user_soft_trim_exempt_field="is_system")
    out_sys = [
        m for m in cfg_sys.expand_canonical_to_llm_messages(messages, format_metadata=_fmt)
        if m.get("role") == "user"
    ]
    assert out_sys[0]["content"] == body, "configured is_system marker must be exempt"
    assert out_sys[1]["content"] != body, "unconfigured isMeta must be trimmed when field='is_system'"

    cfg_empty = ProjectionConfig(user_soft_trim_exempt_field="")
    out_empty = [
        m for m in cfg_empty.expand_canonical_to_llm_messages(messages, format_metadata=_fmt)
        if m.get("role") == "user"
    ]
    assert out_empty[0]["content"] != body and out_empty[1]["content"] != body


def test_custom_predicate_and_master_switch_and_null_markers():
    body = _wechat_notification_body()
    messages = [
        {"role": "user", "content": body, "kind": "structured_notice"},
        {"role": "user", "content": body, "isMeta": True},
        {"role": "user", "content": body, "isMeta": None},
        {"role": "user", "content": None, "isMeta": True},
        {"role": "user", "content": "最新消息。"},
    ]
    cfg_pred = ProjectionConfig(
        user_soft_trim_exempt_predicate=lambda m: m.get("kind") == "structured_notice",
    )
    out = [
        m for m in cfg_pred.expand_canonical_to_llm_messages(messages, format_metadata=_fmt)
        if m.get("role") == "user"
    ]
    assert out[0]["content"] == body, "predicate match is exempt"
    assert out[1]["content"] != body, "predicate overrides field instead of widening exemption"
    assert out[2]["content"] != body, "falsy/None marker is never exempt"
    assert out[3]["content"] is None, "null content preserved cleanly"

    # Master switch off overrides predicate too.
    cfg_off = ProjectionConfig(
        user_msg_soft_trim_exempt_meta=False,
        user_soft_trim_exempt_predicate=lambda _m: True,
    )
    out_off = [
        m for m in cfg_off.expand_canonical_to_llm_messages(messages[:2] + messages[-1:], format_metadata=_fmt)
        if m.get("role") == "user"
    ]
    assert out_off[0]["content"] != body and out_off[1]["content"] != body


def test_realtime_and_normal_paths_consistent_and_stable_compaction_roundtrip():
    from flops_agent.engine import stable_compaction as stable
    from flops_agent.engine.compaction import CompactionPolicy
    from flops_agent.realtime.history import RealtimeHistoryMessage, build_realtime_history_seed

    body = _wechat_notification_body() * 8  # > 4000 chars (exceeds user_latest_msg_min_chars too)
    assert len(body) > 4000
    cases = [
        (ProjectionConfig(user_latest_msg_min_chars=500), True, False),
        (ProjectionConfig(user_latest_msg_min_chars=500, user_soft_trim_exempt_field="is_system"), False, True),
        (ProjectionConfig(user_latest_msg_min_chars=500, user_msg_soft_trim_exempt_meta=False), False, False),
        (
            ProjectionConfig(
                user_latest_msg_min_chars=500,
                user_soft_trim_exempt_predicate=lambda m: bool(m.get("is_system")),
            ),
            False,
            True,
        ),
    ]
    msgs = [
        {"role": "user", "content": body, "isMeta": True},
        {"role": "user", "content": body, "is_system": True},
        {"role": "user", "content": "tail"},
    ]
    for cfg, expect_meta_exempt, expect_sys_exempt in cases:
        normal_users = [
            m for m in cfg.expand_canonical_to_llm_messages(msgs, format_metadata=_fmt)
            if m.get("role") == "user"
        ]
        seed = build_realtime_history_seed(msgs, projection_config=cfg, max_history_chars=200_000)
        rt_users = [it for it in seed.items if isinstance(it, RealtimeHistoryMessage) and it.role == "user"]
        assert (normal_users[0]["content"] == body) is expect_meta_exempt
        assert (rt_users[0].text == body) is expect_meta_exempt
        assert (normal_users[1]["content"] == body) is expect_sys_exempt
        assert (rt_users[1].text == body) is expect_sys_exempt

    # stable_compaction parameters / frozen_config compatibility contract:
    # 1. Default user_soft_trim_exempt_field == "isMeta" is omitted from persisted parameters
    #    so v0.3.0 rollback / mixed deployments never hit FrozenConfig.__init__ TypeError.
    policy = CompactionPolicy()
    default_state = stable.initial_state(ProjectionConfig(), policy, msgs[:1], None, format_metadata=_fmt)
    assert "user_soft_trim_exempt_field" not in default_state["parameters"]["projection"]
    assert "user_soft_trim_exempt_predicate" not in default_state["parameters"]["projection"]
    # Omitted field in an older/default state must always restore canonical "isMeta", even if
    # the caller's current runtime config uses a different field such as "is_system".
    frozen_from_default = stable.frozen_config(
        ProjectionConfig(user_soft_trim_exempt_field="is_system"),
        default_state,
    )
    assert frozen_from_default.user_soft_trim_exempt_field == "isMeta"

    # 2. Non-default user_soft_trim_exempt_field (e.g. "is_system" or "") MUST be persisted
    #    explicitly so new semantics are never silently dropped or falsely rollback-compatible,
    #    and runtime predicates are preserved without being clobbered.
    pred = lambda m: m.get("kind") == "notice"  # noqa: E731
    cfg_st = ProjectionConfig(user_soft_trim_exempt_field="is_system", user_soft_trim_exempt_predicate=pred)
    state = stable.initial_state(cfg_st, policy, msgs[:1], None, format_metadata=_fmt)
    assert state["parameters"]["projection"]["user_soft_trim_exempt_field"] == "is_system"
    assert "user_soft_trim_exempt_predicate" not in state["parameters"]["projection"]
    frozen = stable.frozen_config(ProjectionConfig(user_soft_trim_exempt_predicate=pred), state)
    assert frozen.user_soft_trim_exempt_field == "is_system"
    assert frozen.user_soft_trim_exempt_predicate is pred

    cfg_empty_field = ProjectionConfig(user_soft_trim_exempt_field="")
    state_empty = stable.initial_state(cfg_empty_field, policy, msgs[:1], None, format_metadata=_fmt)
    assert state_empty["parameters"]["projection"]["user_soft_trim_exempt_field"] == ""
    assert stable.frozen_config(ProjectionConfig(), state_empty).user_soft_trim_exempt_field == ""

    # 3. Already-written online state carrying explicit "user_soft_trim_exempt_field": "isMeta"
    #    loads cleanly with exact fidelity.
    explicit_ismeta_state = dict(default_state)
    explicit_ismeta_state["parameters"] = {
        "projection": {**default_state["parameters"]["projection"], "user_soft_trim_exempt_field": "isMeta"},
        "compaction": dict(default_state["parameters"]["compaction"]),
        "renderer": default_state["parameters"]["renderer"],
    }
    assert stable.frozen_config(ProjectionConfig(), explicit_ismeta_state).user_soft_trim_exempt_field == "isMeta"

    # 4. Unknown future projection parameters fail closed with ProjectionFailure (never silently
    #    swallowed and never leaking raw TypeError).
    future_state = dict(default_state)
    future_state["parameters"] = {
        "projection": {**default_state["parameters"]["projection"], "future_semantic_flag": True},
        "compaction": dict(default_state["parameters"]["compaction"]),
        "renderer": default_state["parameters"]["renderer"],
    }
    try:
        stable.frozen_config(ProjectionConfig(), future_state)
        raise AssertionError("expected ProjectionFailure for unknown future parameter")
    except stable.ProjectionFailure as exc:
        assert "unsupported_projection_parameters" in str(exc) and "future_semantic_flag" in str(exc)

    # 5. Malformed persisted projection values also fail closed with ProjectionFailure.
    malformed_state = dict(default_state)
    malformed_state["parameters"] = {
        "projection": {**default_state["parameters"]["projection"], "tool_soft_trim_exempt_names": "not-a-list"},
        "compaction": dict(default_state["parameters"]["compaction"]),
        "renderer": default_state["parameters"]["renderer"],
    }
    try:
        stable.frozen_config(ProjectionConfig(), malformed_state)
        raise AssertionError("expected ProjectionFailure for malformed exempt_names")
    except stable.ProjectionFailure as exc:
        assert "invalid_projection_parameters" in str(exc)


if __name__ == "__main__":
    test_ismeta_notification_survives_soft_trim()
    test_real_user_paste_still_trimmed()
    test_exempt_flag_off_restores_old_behavior()
    test_default_does_not_equate_is_system_with_ismeta()
    test_custom_exempt_field_is_system_and_empty_field()
    test_custom_predicate_and_master_switch_and_null_markers()
    test_realtime_and_normal_paths_consistent_and_stable_compaction_roundtrip()
    print("OK")
