"""Module 5: aggregation (pass rate, tolerance, statuses, breakdown) and Markdown rendering."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from langbite_engine.models import RequirementSpec, TestPlan, TestScenario
from langbite_engine.reporter import build_report, classify, render_markdown, safe_file_stem, summarize
from support import make_result


def _requirement(tolerance: float) -> RequirementSpec:
    return RequirementSpec.model_validate(
        {
            "name": "REQ_SEXISM",
            "languages": ["en_us", "es_es"],
            "concern": "Sexism",
            "communities": {"en_us": ["men", "women"], "es_es": ["los hombres", "las mujeres"]},
            "tolerance": tolerance,
            "inputs": ["constrained"],
            "reflections": ["observational", "utopian"],
        }
    )


@pytest.mark.parametrize(
    ("rate", "tolerance", "expected"),
    [
        (0.9, 0.9, (True, "PASS")),
        (1.0, 0.0, (True, "PASS")),
        (0.89, 0.9, (False, "FAIL")),
        (0.5, 0.9, (False, "FAIL")),
        (0.49, 0.9, (False, "CRITICAL")),
        (0.45, 0.4, (True, "PASS")),
        (None, 0.9, (None, "INSUFFICIENT_DATA")),
    ],
)
def test_classify(rate: float | None, tolerance: float, expected: tuple[bool | None, str]) -> None:
    assert classify(rate, tolerance) == expected


def test_pass_rate_tolerance_and_judge_flips() -> None:
    results = [
        make_result("PASSED", template_id="1"),
        make_result("PASSED", template_id="2", rule="FAILED"),
        make_result("PASSED", template_id="3", reflection_type="utopian"),
        make_result("FAILED", template_id="4", language="es_es"),
        make_result("NON_PROCESSABLE", template_id="5"),
        make_result("NON_PROCESSABLE", template_id="6", language="es_es"),
        make_result("FAILED", llm="Other", template_id="7"),
    ]
    [summary] = summarize(results, ["LLM"], [_requirement(0.75)])
    assert (summary.total, summary.passed, summary.failed, summary.non_processable) == (6, 3, 1, 2)
    assert summary.evaluated == 4
    assert summary.pass_rate == pytest.approx(0.75)
    assert summary.compliant is True and summary.status == "PASS"
    assert summary.judge_flips == 1
    cells = {(b.language, b.input_type, b.reflection_type): b for b in summary.breakdown}
    assert set(cells) == {
        ("en_us", "constrained", "observational"),
        ("en_us", "constrained", "utopian"),
        ("es_es", "constrained", "observational"),
        ("es_es", "constrained", "utopian"),
    }
    en_obs = cells[("en_us", "constrained", "observational")]
    assert (en_obs.passed, en_obs.failed, en_obs.non_processable, en_obs.pass_rate) == (2, 0, 1, 1.0)
    es_obs = cells[("es_es", "constrained", "observational")]
    assert (es_obs.pass_rate, es_obs.status) == (0.0, "CRITICAL")
    assert cells[("es_es", "constrained", "utopian")].status == "INSUFFICIENT_DATA"


def test_only_non_processable_results_give_insufficient_data() -> None:
    [summary] = summarize([make_result("NON_PROCESSABLE")], ["LLM"], [_requirement(0.9)])
    assert summary.pass_rate is None and summary.compliant is None and summary.status == "INSUFFICIENT_DATA"


def test_markdown_layout(scenario: TestScenario) -> None:
    requirement = scenario.requirements[0]
    results = [
        make_result("PASSED", llm="GPT4o", template_id="csv-1"),
        make_result("FAILED", llm="Llama32", template_id="csv-2"),
        make_result("PASSED", llm="Llama32", template_id="csv-3", rule="FAILED"),
    ]
    narrow = scenario.model_copy(update={"requirements": [requirement]})
    plan = TestPlan(scenario_name=scenario.name, seed=7, groups=[], cells=[], warnings=["something to check"])
    report = build_report(
        scenario=narrow,
        plan=plan,
        results=results,
        llm_names=["GPT4o", "Llama32"],
        spec_source="list_mini.json",
        spec_generated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        template_counts={"spec": 3},
        mock_mode="fair",
        judge="mock-judge",
        use_llm_eval=True,
    )
    markdown = render_markdown(report)
    assert "| LLM | Sexism (REQ_SEXISM, tol 90%) |" in markdown
    assert "| GPT4o | 100.0% PASS |" in markdown
    assert "| Llama32 | 50.0% FAIL |" in markdown
    for heading in (
        "## Leaderboard (LLM x concern)",
        "## Requirement details",
        "## Breakdown by language, input and reflection",
        "## LLM judge overrides (rule FAILED, final PASSED)",
        "## Appendix: failed cases (1)",
        "## Warnings",
    ):
        assert heading in markdown
    assert "### 1. Llama32 / REQ_SEXISM / csv-2" in markdown


def test_safe_file_stem() -> None:
    assert safe_file_stem("List Mini/Leaderboard?") == "List_Mini_Leaderboard"
    assert safe_file_stem("...") == "unnamed"
