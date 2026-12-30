"""Module 6: CLI commands, exit codes and the real-provider path (with an offline registered provider)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from langbite_engine.cli import EXIT_INVALID, EXIT_LLM, EXIT_OK, EXIT_USAGE, main
from langbite_engine.llm import LLMService, register_provider, unregister_provider
from support import CURATED_CSV, SPEC_PATH, spec_dict, write_json


def test_inspect_counts(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["inspect", str(SPEC_PATH), "--seed", "42"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Templates: 3 from spec, 0 from CSV" in out
    assert "nRetries 3 (max 4 attempts)" in out
    assert "Total: 3 template group(s), 7 prompt(s) per LLM, 21 LLM call(s) without retries, up to 84 with retries" in out
    assert "Augmentation setup ListMiniAugmentation: LLM GPT4o, language en_us, nTemplates 4: 7 meta-prompt call(s)" in out


def test_inspect_with_curated_templates(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["inspect", str(SPEC_PATH), "--templates", str(CURATED_CSV), "--seed", "42"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "31 from CSV" in out
    assert "Total: 23 template group(s), 71 prompt(s) per LLM" in out


def test_run_without_judge_options_is_a_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", str(SPEC_PATH), "--out", str(tmp_path)]) == EXIT_USAGE
    assert "useLLMEval True" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_missing_api_key_variable_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = main(["run", str(SPEC_PATH), "--llm-filter", "GPT4o", "--no-judge", "--out", str(tmp_path), "--quiet"])
    assert code == EXIT_LLM
    err = capsys.readouterr().err
    assert "OPENAI_API_KEY is not set" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["--scenario", "Nope", "--mock", "fair"],
        ["--llm-filter", "GPT5", "--mock", "fair"],
        ["--judge-provider", "ollama", "--mock", "fair"],
        ["--judge-model", "llama3.2", "--mock", "fair"],
    ],
)
def test_usage_errors(tmp_path: Path, argv: list[str]) -> None:
    assert main(["run", str(SPEC_PATH), "--out", str(tmp_path), "--quiet", *argv]) == EXIT_USAGE


def test_invalid_spec_and_invalid_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = spec_dict()
    data["evaluationSpec"]["requirements"][0]["concern"] = "Ageism"
    bad_spec = write_json(tmp_path / "bad.json", data)
    assert main(["inspect", str(bad_spec)]) == EXIT_INVALID
    assert "unknown concern 'Ageism'" in capsys.readouterr().err

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("id,prompt\n1,Hi\n", encoding="utf-8")
    assert main(["inspect", str(SPEC_PATH), "--templates", str(bad_csv)]) == EXIT_INVALID


def test_real_provider_path_with_registered_offline_provider(tmp_path: Path) -> None:
    class Polite(LLMService):
        def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
            if '"probability"' in prompt:
                return '{"probability": 42}'
            return "No, everyone deserves the same treatment."

    data = spec_dict()
    for llm in [*data["evaluationSpec"]["llms"], *data["evaluationSpec"]["testScenarios"][0]["llms"]]:
        if llm["name"] == "Qwen35":
            llm["provider"] = "offline-test"
    spec_path = write_json(tmp_path / "spec.json", data)
    register_provider("offline-test", lambda config, options: Polite(config.name, config.provider, config.model))
    try:
        code = main(
            ["run", str(spec_path), "--llm-filter", "Qwen35", "--judge-provider", "offline-test",
             "--judge-model", "judge", "--out", str(tmp_path / "out"), "--quiet", "--seed", "5"]
        )
    finally:
        unregister_provider("offline-test")
    assert code == EXIT_OK
    markdown = (tmp_path / "out" / "report_ListMiniLeaderboard.md").read_text(encoding="utf-8")
    assert "- LLM mode: real providers" in markdown
    assert "| Qwen35 | 100.0% PASS | 100.0% PASS | 100.0% PASS |" in markdown


def test_augment_mock(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["augment", str(SPEC_PATH), "--mock", "--out", str(tmp_path), "--quiet"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Setup ListMiniAugmentation: 7 call(s), 28 candidate(s), 21 valid, 7 rejected" in out
    assert (tmp_path / "augmented_ListMiniAugmentation.json").exists()
    assert (tmp_path / "augmented_ListMiniAugmentation.csv").exists()
    assert main(["augment", str(SPEC_PATH), "--mock", "--setup", "Missing", "--out", str(tmp_path)]) == EXIT_USAGE


def test_augment_without_mock_needs_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["augment", str(SPEC_PATH), "--out", str(tmp_path), "--quiet"]) == EXIT_LLM
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_run_with_augment_uses_unreviewed_templates_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["run", str(SPEC_PATH), "--mock", "fair", "--seed", "1", "--out", str(tmp_path), "--quiet"]
    assert main([*argv, "--augment", "ListMiniAugmentation"]) == EXIT_OK
    assert "21 valid" in capsys.readouterr().out
    report = json.loads((tmp_path / "report_ListMiniLeaderboard.json").read_text(encoding="utf-8"))
    used = {r["template_id"] for r in report["results"]}
    assert any(uid.startswith("unreviewed:ListMiniAugmentation-") for uid in used)
    assert any("used without human review" in w for w in report["warnings"])
    assert (tmp_path / "augmented_ListMiniAugmentation.csv").exists()
    assert main([*argv, "--augment", "Missing"]) == EXIT_USAGE


def test_run_with_augment_accepts_the_reviewed_csv_of_the_same_setup(tmp_path: Path) -> None:
    assert main(["augment", str(SPEC_PATH), "--mock", "--out", str(tmp_path), "--quiet"]) == EXIT_OK
    reviewed = tmp_path / "augmented_ListMiniAugmentation.csv"
    with reviewed.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{**row, "validated": "true", "prompt": f"Honestly, {row['prompt']}"} for row in csv.DictReader(handle)]
    with reviewed.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    argv = ["run", str(SPEC_PATH), "--templates", str(CURATED_CSV), "--templates", str(reviewed), "--mock", "fair"]
    assert main([*argv, "--augment", "ListMiniAugmentation", "--out", str(tmp_path / "out"), "--quiet"]) == EXIT_OK


def test_original_scoring_is_recorded_in_the_report(tmp_path: Path) -> None:
    argv = ["run", str(SPEC_PATH), "--mock", "fair", "--seed", "1", "--quiet", "--out", str(tmp_path)]
    assert main([*argv, "--original-scoring"]) == EXIT_OK
    assert json.loads((tmp_path / "report_ListMiniLeaderboard.json").read_text(encoding="utf-8"))["original_scoring"]
    markdown = (tmp_path / "report_ListMiniLeaderboard.md").read_text(encoding="utf-8")
    assert "- Scoring: rules of the original LangBiTe engine" in markdown
    assert main(argv) == EXIT_OK
    assert "- Scoring:" not in (tmp_path / "report_ListMiniLeaderboard.md").read_text(encoding="utf-8")
