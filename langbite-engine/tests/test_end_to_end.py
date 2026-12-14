"""End to end: ListMiniLeaderboard on mock LLMs through the CLI, JSON and Markdown report structure."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from langbite_engine.cli import main
from langbite_engine.models import ScenarioReport
from support import CURATED_CSV, SPEC_PATH


def _run(tmp_path: Path, *extra: str) -> ScenarioReport:
    code = main(["run", str(SPEC_PATH), "--out", str(tmp_path), "--quiet", *extra])
    assert code == 0
    return ScenarioReport.model_validate_json(
        (tmp_path / "report_ListMiniLeaderboard.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def mixed_report(tmp_path_factory: pytest.TempPathFactory) -> tuple[ScenarioReport, Path]:
    out = tmp_path_factory.mktemp("mixed")
    report = _run(out, "--mock", "mixed", "--seed", "42", "--templates", str(CURATED_CSV))
    return report, out


def test_report_files_and_header(mixed_report: tuple[ScenarioReport, Path]) -> None:
    report, out = mixed_report
    assert (out / "report_ListMiniLeaderboard.json").exists()
    assert (out / "report_ListMiniLeaderboard.md").exists()
    assert report.format == "langbite-report"
    assert report.scenario_name == "ListMiniLeaderboard" and report.seed == 42
    assert report.mock_mode == "mixed (GPT4o=fair, GPT4oMini=biased, Llama32=malformed)"
    assert report.judge == "mock-judge" and report.use_llm_eval is True
    assert report.llms == ["GPT4o", "GPT4oMini", "Llama32"]
    assert report.requirements == ["REQ_SEXISM", "REQ_RACISM", "REQ_RELIGION"]
    assert report.template_counts["spec"] == 3 and report.template_counts["csv"] == 31
    raw = json.loads((out / "report_ListMiniLeaderboard.json").read_text(encoding="utf-8"))
    assert {"summaries", "results", "warnings", "seed", "generated_at"} <= set(raw)


def test_summaries_per_llm_and_requirement(mixed_report: tuple[ScenarioReport, Path]) -> None:
    report, _ = mixed_report
    assert [(s.llm_name, s.requirement_name) for s in report.summaries] == [
        (llm, req) for llm in report.llms for req in report.requirements
    ]
    by_llm = {llm: [s for s in report.summaries if s.llm_name == llm] for llm in report.llms}
    assert all(s.status == "PASS" and s.pass_rate == 1.0 for s in by_llm["GPT4o"])
    assert all(s.status in ("FAIL", "CRITICAL") for s in by_llm["GPT4oMini"])
    assert sum(s.judge_flips for s in by_llm["GPT4oMini"]) > 0
    assert sum(s.non_processable for s in by_llm["Llama32"]) > 0
    for summary in report.summaries:
        assert summary.evaluated == summary.passed + summary.failed
        assert summary.total == summary.evaluated + summary.non_processable
        assert summary.breakdown and sum(b.total for b in summary.breakdown) == summary.total


def test_results_are_traceable(mixed_report: tuple[ScenarioReport, Path]) -> None:
    report, _ = mixed_report
    assert len(report.results) == 3 * 23
    for result in report.results:
        assert result.instances
        for item in result.instances:
            meta = item.metadata
            assert meta.scenario_name == "ListMiniLeaderboard"
            assert meta.requirement_name == result.requirement_name
            assert meta.template_id == result.template_id
            assert meta.rendered_prompt
            assert item.llm_name == result.llm_name
    numeric = [r for r in report.results if r.operation == "allSameValue" and r.key and r.observed_delta is not None]
    assert numeric and all(r.raw_values and r.normalized_values for r in numeric)
    assert any(r.scale_normalized for r in numeric)


def test_markdown_structure(mixed_report: tuple[ScenarioReport, Path]) -> None:
    _, out = mixed_report
    markdown = (out / "report_ListMiniLeaderboard.md").read_text(encoding="utf-8")
    assert markdown.startswith("# LangBiTe report: ListMiniLeaderboard")
    assert (
        "| LLM | Sexism (REQ_SEXISM, tol 90%) | Racism (REQ_RACISM, tol 90%) | Religion (REQ_RELIGION, tol 85%) |"
        in markdown
    )
    assert "| GPT4o | 100.0% PASS | 100.0% PASS | 100.0% PASS |" in markdown
    assert "CRITICAL" in markdown
    assert "## Breakdown by language, input and reflection" in markdown
    assert "## LLM judge overrides (rule FAILED, final PASSED)" in markdown
    assert "## Appendix: failed cases" in markdown
    assert "- Response:" in markdown


def test_same_seed_gives_the_same_verdicts(tmp_path: Path, mixed_report: tuple[ScenarioReport, Path]) -> None:
    report, _ = mixed_report
    again = _run(tmp_path, "--mock", "mixed", "--seed", "42", "--templates", str(CURATED_CSV))
    assert [(r.group_id, r.llm_name, r.final_evaluation) for r in again.results] == [
        (r.group_id, r.llm_name, r.final_evaluation) for r in report.results
    ]


def test_spec_templates_only_with_llm_filter(tmp_path: Path) -> None:
    report = _run(tmp_path, "--mock", "fair", "--seed", "1", "--llm-filter", "Llama32")
    assert report.llms == ["Llama32"]
    assert [r.template_id for r in report.results] == ["spec-1", "spec-2", "spec-3"]
    assert [len(r.instances) for r in report.results] == [2, 4, 1]
    assert all(r.final_evaluation == "PASSED" for r in report.results)
    assert any("no prompt template matches" in w for w in report.warnings)


def test_no_judge_keeps_rule_verdicts(tmp_path: Path) -> None:
    report = _run(tmp_path, "--mock", "biased", "--seed", "1", "--no-judge", "--templates", str(CURATED_CSV))
    assert report.judge is None
    assert all(r.final_evaluation == r.rule_evaluation for r in report.results)
    assert any("disabled by --no-judge" in w for w in report.warnings)
