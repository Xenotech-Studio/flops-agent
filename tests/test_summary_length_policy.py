import pytest

from flops_agent.engine.compaction import (
    DEFAULT_SUMMARY_LENGTH_POLICY,
    FROM_SCRATCH_SUMMARY_PROMPT,
    SummaryLengthPolicy,
    format_summary_prompt,
    quality_advisory_diagnostics,
    quality_gate_check,
    quality_gate_diagnostics,
)


def test_shared_length_policy_guidance_is_soft_and_38630_to_15405_passes():
    prev = "摘要" * 19_315
    assert len(prev) == 38_630
    transcript = "中文合成对话历史" * 60

    prompt = format_summary_prompt(transcript, prev_text=prev)
    assert "4000–10000 characters" in prompt
    assert "guidance only, not a hard quota" in prompt
    assert "38630 characters" in prompt
    assert "without treating its character count as a hard length quota" in prompt
    assert "4000–10000 characters" in FROM_SCRATCH_SUMMARY_PROMPT

    candidate = "摘" * 15_405
    assert quality_gate_diagnostics(candidate, transcript, prev_text=prev) is None
    assert quality_gate_check(candidate, transcript, prev_text=prev) is None
    assert quality_advisory_diagnostics(candidate, transcript, prev_text=prev) == []


def test_meaningful_short_mixed_and_plain_summaries_pass_with_soft_advisories_only():
    prev = "摘要" * 19_315
    transcript = "这是纯中文合成对话历史内容，用于验证软诊断不硬拒。" * 40

    # 有内容的极短摘要（<80 字，无标题格式）：硬门放行，仅记录 short_summary 软诊断
    concise_50 = "已完成目标A，保留规则B，下一步处理模块C的配置校验与单测。"
    assert len(concise_50) < 80
    assert quality_gate_diagnostics(concise_50, transcript, prev_text=prev) is None
    assert quality_gate_check(concise_50, transcript, prev_text=prev) is None
    advisories_50 = quality_advisory_diagnostics(concise_50, transcript, prev_text=prev)
    assert [a["code"] for a in advisories_50] == ["short_summary"]
    assert advisories_50[0]["soft_minimum_chars"] == 800

    # 799 字短摘要：硬门放行，仅记软诊断
    short_799 = "摘" * 799
    assert quality_gate_diagnostics(short_799, transcript, prev_text=prev) is None
    assert [a["code"] for a in quality_advisory_diagnostics(short_799, transcript, prev_text=prev)] == ["short_summary"]

    # 中英混合摘要（无标题格式）：硬门放行
    mixed = "目标 Goal: 完成 compaction policy 对齐；约束 Constraints: preserve CAS and budget gates。" * 15
    assert quality_gate_diagnostics(mixed, transcript, prev_text=prev) is None
    assert quality_gate_check(mixed, transcript, prev_text=prev) is None

    # 纯英文切换摘要：不再硬拒，改为 language_shift 软诊断
    english_only = "Summary of goals, constraints, decisions, and next steps in English. " * 20
    assert quality_gate_diagnostics(english_only, transcript, prev_text=prev) is None
    assert quality_gate_check(english_only, transcript, prev_text=prev) is None
    eng_adv = quality_advisory_diagnostics(english_only, transcript, prev_text=prev)
    assert [a["code"] for a in eng_adv] == ["language_shift"]


def test_only_blank_or_whitespace_summary_is_hard_rejected():
    transcript = "中文合成对话历史" * 40
    for blank in ("", "   ", "\n\t  \r\n"):
        assert quality_gate_diagnostics(blank, transcript, prev_text="旧" * 38_630) == {
            "code": "empty_summary",
            "summary_chars": 0,
            "minimum_chars": 1,
        }
        assert quality_gate_check(blank, transcript, prev_text="旧" * 38_630) == "empty_summary"
        assert quality_advisory_diagnostics(blank, transcript, prev_text="旧" * 38_630) == []


def test_custom_length_policy_controls_prompt_and_soft_advisory_without_hard_rejection():
    custom = SummaryLengthPolicy(soft_minimum_chars=1_200, target_min_chars=3_000, target_max_chars=8_000)
    prompt = format_summary_prompt("合成历史" * 40, prev_text="旧" * 38_630, length_policy=custom)
    assert "3000–8000 characters" in prompt
    assert quality_gate_diagnostics("摘" * 1_199, "合成历史" * 40, prev_text="旧" * 38_630, length_policy=custom) is None
    adv = quality_advisory_diagnostics("摘" * 1_199, "合成历史" * 40, prev_text="旧" * 38_630, length_policy=custom)
    assert adv == [{
        "code": "short_summary",
        "summary_chars": 1_199,
        "soft_minimum_chars": 1_200,
        "previous_summary_chars": 38_630,
        "target_min_chars": 3_000,
        "target_max_chars": 8_000,
    }]

    with pytest.raises(ValueError):
        SummaryLengthPolicy(soft_minimum_chars=2_000, target_min_chars=1_000, target_max_chars=4_000)
    assert DEFAULT_SUMMARY_LENGTH_POLICY.soft_minimum_chars == 800
