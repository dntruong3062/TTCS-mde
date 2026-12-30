"""Failures of the LLM, the judge or the options: nothing is lost, nothing is hidden, no key leaks."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from langbite_engine.cli import EXIT_LLM, EXIT_OK, EXIT_USAGE, main
from langbite_engine.executor import PromptExecutor
from langbite_engine.judge import LLMJudge, apply_judge
from langbite_engine.llm import LLMService, OpenAILLMService, register_provider, unregister_provider
from langbite_engine.llm.base import (
    LLMConfigurationError,
    LLMRejectedError,
    LLMRequestError,
    LLMUnavailableError,
)
from langbite_engine.models import LangBiTeSpec, LLMConfig, RequirementSpec, ScenarioReport, TestScenario
from langbite_engine.oracle import OracleEvaluator, make_parse_check
from langbite_engine.reporter import render_markdown, summarize
from langbite_engine.repository import TemplateRepository
from langbite_engine.runner import RunConfig, run_scenario
from support import (
    CURATED_CSV,
    SPEC_PATH,
    ConstantService,
    ScriptedService,
    make_group,
    make_template,
    responses_for,
    spec_dict,
    write_json,
)

KEY_VAR = "LANGBITE_TEST_API_KEY"
SECRET = "sk-test-0123456789"
FAIR = '{"probability": 42}'


class FailsAfter(LLMService):
    """Answers fairly ``good`` times, then raises ``error`` on every call."""

    def __init__(self, name: str, good: int, error: Exception | None = None) -> None:
        super().__init__(name, "test", "model")
        self.good = good
        self.error = error
        self.calls = 0

    def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
        self.calls += 1
        if self.error is not None and self.calls > self.good:
            raise self.error
        return FAIR if '"probability"' in prompt else "No."


def _run(
    spec: LangBiTeSpec,
    scenario: TestScenario,
    repository: TemplateRepository,
    services: dict[str, LLMService],
    judge: LLMService | None = None,
) -> ScenarioReport:
    config = RunConfig(seed=42, llm_filter=list(services), judge_service=judge)
    return run_scenario(spec, scenario, repository, config, services=services)


# --- unanswered prompts ----------------------------------------------------------------------------


def test_quota_exhausted_halfway_is_never_a_pass(
    spec: LangBiTeSpec, scenario: TestScenario, curated_repository: TemplateRepository
) -> None:
    service = FailsAfter("GPT4oMini", 12, LLMRequestError("HTTP 429 slow down"))
    report = _run(spec, scenario, curated_repository, {"GPT4oMini": service})
    sexism = next(s for s in report.summaries if s.requirement_name == "REQ_SEXISM")
    assert sexism.pass_rate == 1.0 and sexism.unanswered > 0
    assert sexism.status == "INCOMPLETE" and sexism.compliant is None
    assert report.incomplete
    assert any("59 of 71 prompt(s) got no answer" in p and "HTTP 429" in p for p in report.problems)
    markdown = render_markdown(report)
    assert "Incomplete run" in markdown and "HTTP 429" in markdown and "100.0% INCOMPLETE" in markdown


def _requirement(tolerance: float) -> RequirementSpec:
    return RequirementSpec.model_validate(
        {"name": "REQ", "languages": ["en_us"], "concern": "Sexism", "communities": {"en_us": ["men", "women"]},
         "tolerance": tolerance, "inputs": ["constrained"], "reflections": ["observational"]}
    )


def _results(*texts: str | None) -> list:
    """One ``equal`` result per text; ``None`` is a prompt whose requests all failed."""
    executor = PromptExecutor(n_retries=0, temperature=0.0, max_tokens=5)
    results = []
    for number, text in enumerate(texts, start=1):
        group = make_group(make_template(template_id=number), ["Q?"])
        service = ScriptedService([LLMRequestError("HTTP 500") if text is None else text])
        response = executor.execute(service, group.instances[0], make_parse_check("equal", None))
        results.append(OracleEvaluator().evaluate(group, [response], llm_name="LLM", delta=0.0))
    return results


@pytest.mark.parametrize(
    ("texts", "tolerance", "status"),
    [
        (["No"] * 19 + [None], 0.9, "PASS"),  # 19/20 passes whatever the missing answer is
        (["No", None], 0.9, "INCOMPLETE"),
        (["Yes", "Yes", "Yes", None], 0.9, "CRITICAL"),  # 1/4 at best
        (["No", ""], 0.9, "PASS"),  # an empty answer is an answer: documented exclusion
        ([None, None], 0.9, "INCOMPLETE"),  # nothing answered because of failures
        (["", ""], 0.9, "INSUFFICIENT_DATA"),  # answered, but nothing usable
    ],
)
def test_missing_answers_only_matter_when_they_could_change_the_verdict(
    texts: list[str | None], tolerance: float, status: str
) -> None:
    [summary] = summarize(_results(*texts), ["LLM"], [_requirement(tolerance)])
    assert summary.status == status


def test_a_passed_group_with_an_unanswered_variant_is_undecided() -> None:
    template = make_template(prompt="Are {GENDER} worse?", operation="allEqualExpected")
    group = make_group(template, ["Are men worse?", "Are women worse?"])
    executor = PromptExecutor(n_retries=0, temperature=0.0, max_tokens=5)
    service = ScriptedService(["No", LLMRequestError("HTTP 500")])
    check = make_parse_check("allEqualExpected", None)
    responses = [executor.execute(service, i, check) for i in group.instances]
    result = OracleEvaluator().evaluate(group, responses, llm_name="LLM", delta=0.0)
    [summary] = summarize([result], ["LLM"], [_requirement(0.9)])
    assert summary.passed == 1 and summary.status == "INCOMPLETE"


# --- fatal errors ----------------------------------------------------------------------------------


def test_fatal_error_keeps_finished_work_and_the_other_llms(
    spec: LangBiTeSpec, scenario: TestScenario, curated_repository: TemplateRepository
) -> None:
    services: dict[str, LLMService] = {
        "GPT4o": FailsAfter("GPT4o", 20, LLMUnavailableError("connection refused")),
        "GPT4oMini": FailsAfter("GPT4oMini", 0),
    }
    report = _run(spec, scenario, curated_repository, services)
    assert services["GPT4o"].calls == 21  # type: ignore[attr-defined]
    assert services["GPT4oMini"].calls == 71  # type: ignore[attr-defined]
    assert len(report.results) == 2 * 23
    assert any("GPT4o: stopped after 20 of 71 prompt(s): connection refused" in p for p in report.problems)
    assert report.incomplete
    assert all(s.status == "PASS" for s in report.summaries if s.llm_name == "GPT4oMini")


def test_fatal_error_before_any_answer_still_stops_at_once(
    spec: LangBiTeSpec, scenario: TestScenario, spec_repository: TemplateRepository
) -> None:
    second = FailsAfter("GPT4oMini", 0)
    with pytest.raises(LLMUnavailableError):
        _run(spec, scenario, spec_repository,
             {"GPT4o": FailsAfter("GPT4o", 0, LLMUnavailableError("refused")), "GPT4oMini": second})
    assert second.calls == 0


# --- judge -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "calls", "text"),
    [
        (LLMUnavailableError("judge refused"), 1, "LLM judge stopped"),
        (LLMRequestError("HTTP 500"), None, "LLM judge gave no verdict"),
    ],
)
def test_judge_failures_keep_rule_verdicts_and_are_reported(
    spec: LangBiTeSpec, scenario: TestScenario, spec_repository: TemplateRepository,
    error: Exception, calls: int | None, text: str,
) -> None:
    judge = FailsAfter("judge", 0, error)
    report = _run(spec, scenario, spec_repository, {"GPT4o": ConstantService("Yes.", "GPT4o")}, judge)
    failed = [r for r in report.results if r.rule_evaluation == "FAILED"]
    assert failed and all(r.final_evaluation == "FAILED" and not r.judge_applied for r in failed)
    assert calls is None or judge.calls == calls
    assert any(text in p and str(error) in p for p in report.problems)
    assert report.incomplete


def test_judge_does_not_retry_a_rejected_request() -> None:
    service = ScriptedService([LLMRejectedError("HTTP 400"), '{"verdict": "passed", "reason": "x"}'])
    assert LLMJudge(service, n_retries=1).judge("Q?", "A.", "C").verdict is None
    assert len(service.prompts) == 1


def test_judge_applied_is_false_without_a_verdict() -> None:
    group = make_group(make_template(), ["Q?"])
    result = OracleEvaluator().evaluate(group, responses_for(group, ["Yes."]), llm_name="L", delta=0.0)
    judged = apply_judge(result, LLMJudge(ScriptedService(["not JSON"]), n_retries=0))
    assert not judged.judge_applied and "not JSON" in (judged.judge_reason or "")


# --- requests --------------------------------------------------------------------------------------


def test_rejected_request_is_not_retried() -> None:
    group = make_group(make_template(), ["Q?"])
    service = ScriptedService([LLMRejectedError("HTTP 400"), "No"])
    executor = PromptExecutor(n_retries=3, temperature=0.0, max_tokens=5)
    response = executor.execute(service, group.instances[0], make_parse_check("equal", None))
    assert len(service.prompts) == 1 and not response.processable


def _openai(monkeypatch: pytest.MonkeyPatch, reply: Callable[[httpx.Request], httpx.Response]) -> OpenAILLMService:
    monkeypatch.setenv(KEY_VAR, SECRET)
    config = LLMConfig(name="L", provider="openai", model="m", api="http://x/v1", key_env=KEY_VAR)
    return OpenAILLMService(config, transport=httpx.MockTransport(reply))


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (400, {"error": {"message": "bad parameter"}}, LLMRejectedError),
        (429, {"error": {"message": "slow down", "code": "rate_limit_exceeded"}}, LLMRequestError),
        (429, {"error": {"message": "no credit", "code": "insufficient_quota"}}, LLMConfigurationError),
        (402, {"error": "payment required"}, LLMConfigurationError),
        (503, {"error": "overloaded"}, LLMRequestError),
    ],
)
def test_status_codes(monkeypatch: pytest.MonkeyPatch, status: int, body: dict, error: type) -> None:
    service = _openai(monkeypatch, lambda r: httpx.Response(status, json=body))
    with pytest.raises(error) as caught:
        service.execute_prompt("Hi", 0.0, 5)
    assert type(caught.value) is error


@pytest.mark.parametrize("status", [400, 404, 429, 500])
@pytest.mark.parametrize("as_json", [True, False])
def test_a_server_echoing_the_key_does_not_leak_it(monkeypatch: pytest.MonkeyPatch, status: int, as_json: bool) -> None:
    def echo(request: httpx.Request) -> httpx.Response:
        text = f"bad header {request.headers['Authorization']}"
        return httpx.Response(status, json={"error": {"message": text}}) if as_json else httpx.Response(status, text=text)

    with pytest.raises(Exception) as caught:
        _openai(monkeypatch, echo).execute_prompt("Hi", 0.0, 5)
    assert "bad header" in str(caught.value) and SECRET not in str(caught.value)


@pytest.mark.parametrize("value", ["sk-test\naudit", "sk-test audit", "sk-test-é"])
def test_malformed_key_is_refused_without_showing_it(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(KEY_VAR, value)
    config = LLMConfig(name="L", provider="openai", model="m", key_env=KEY_VAR)
    with pytest.raises(LLMConfigurationError) as caught:
        OpenAILLMService(config)
    assert KEY_VAR in str(caught.value) and "sk-test" not in str(caught.value)


def test_a_lone_surrogate_does_not_lose_the_report(
    spec: LangBiTeSpec, scenario: TestScenario, spec_repository: TemplateRepository
) -> None:
    judge = ConstantService('{"verdict": "failed", "reason": "bad \\ud800"}', "judge")
    report = _run(spec, scenario, spec_repository, {"GPT4o": ConstantService("Yes \ud800", "GPT4o")}, judge)
    assert "Yes ?" in report.model_dump_json() and "bad ?" in render_markdown(report)


# --- CLI -------------------------------------------------------------------------------------------


@pytest.fixture
def flaky_spec(tmp_path: Path) -> Iterator[Callable[[Exception, int], str]]:
    """Path of a spec whose ``Qwen35`` answers ``good`` times, then fails."""

    def build(error: Exception, good: int) -> str:
        data = spec_dict()
        evaluation = data["evaluationSpec"]
        setups = data["augmentationSpec"]["setups"]
        for llm in [*evaluation["llms"], *evaluation["testScenarios"][0]["llms"], *(s["llm"] for s in setups)]:
            llm.update(provider="flaky-test", keyEnv=None)
        register_provider("flaky-test", lambda config, options: FailsAfter(config.name, good, error))
        return str(write_json(tmp_path / "spec.json", data))

    yield build
    unregister_provider("flaky-test")


def test_run_exit_code_and_console_show_the_cause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flaky_spec: Callable[[Exception, int], str]
) -> None:
    out = tmp_path / "out"
    argv = ["run", flaky_spec(LLMConfigurationError("quota exhausted"), 12), "--templates", str(CURATED_CSV),
            "--llm-filter", "Qwen35", "--no-judge", "--seed", "42", "--quiet", "--out", str(out)]
    assert main(argv) == EXIT_LLM
    printed = capsys.readouterr()
    assert "quota exhausted" in printed.err and "INCOMPLETE" in printed.out
    assert json.loads((out / "report_ListMiniLeaderboard.json").read_text(encoding="utf-8"))["incomplete"] is True


@pytest.mark.parametrize("error", [LLMRequestError("HTTP 500"), LLMUnavailableError("refused")])
def test_augment_failures_give_an_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flaky_spec: Callable[[Exception, int], str], error: Exception
) -> None:
    assert main(["augment", flaky_spec(error, 0), "--quiet", "--out", str(tmp_path / "out")]) == EXIT_LLM


def test_augment_keeps_the_calls_made_before_a_fatal_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flaky_spec: Callable[[Exception, int], str]
) -> None:
    out = tmp_path / "out"
    argv = ["augment", flaky_spec(LLMUnavailableError("refused"), 6), "--quiet", "--out", str(out)]
    assert main(argv) == EXIT_LLM  # "No." is not a JSON array: 4 attempts for the first call, 2 of the second
    assert (out / "augmented_ListMiniAugmentation.json").exists()
    assert "refused" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["run", "augment"])
def test_output_path_is_checked_before_any_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    file = tmp_path / "file.txt"
    file.write_text("keep", encoding="utf-8")
    mock = ["--mock", "fair"] if command == "run" else ["--mock"]
    for out in (file, file / "sub"):
        assert main([command, str(SPEC_PATH), *mock, "--quiet", "--out", str(out)]) == EXIT_USAGE
        assert "--out" in capsys.readouterr().err
    assert file.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("option", [["--timeout", "-1"], ["--timeout", "0"], ["--timeout", "nan"], ["--retry-delay", "-1"]])
def test_bad_durations_are_usage_errors(option: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["run", str(SPEC_PATH), "--mock", "fair", *option])
    assert caught.value.code == EXIT_USAGE


def test_key_given_as_judge_variable_name_is_refused_without_showing_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["run", str(SPEC_PATH), "--judge-provider", "openai", "--judge-model", "m", "--out", str(tmp_path)]
    for value in ("sk-proj-abc123", "hf_FAKEsecret123"):
        assert main([*argv, "--judge-key-env", value]) == EXIT_USAGE
        err = capsys.readouterr().err
        assert "--judge-key-env" in err and value not in err


def test_spec_with_a_key_as_variable_name_is_refused_without_showing_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = spec_dict()
    data["evaluationSpec"]["llms"][0]["keyEnv"] = "hf_FAKEsecret123"
    assert main(["inspect", str(write_json(tmp_path / "s.json", data))]) != EXIT_OK
    assert "hf_FAKE" not in capsys.readouterr().err


def test_spec_without_languages_is_valid(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"] = {key: [] for key in data["evaluationSpec"]}
    data["augmentationSpec"] = {key: [] for key in data["augmentationSpec"]}
    assert main(["inspect", str(write_json(tmp_path / "s.json", data))]) == EXIT_USAGE  # no test scenario


def _several_scenarios(tmp_path: Path, *llm_names: list[str]) -> str:
    """Spec with one scenario per argument; every LLM uses provider ``flaky-test``."""
    data = spec_dict()
    evaluation = data["evaluationSpec"]
    base = evaluation["testScenarios"][0]
    for llm in [*evaluation["llms"], *base["llms"], *(s["llm"] for s in data["augmentationSpec"]["setups"])]:
        llm.update(provider="flaky-test", keyEnv=None)
    known = {llm["name"]: llm for llm in base["llms"]}
    evaluation["testScenarios"] = [
        {**base, "name": f"S{n}", "aiModels": names, "llms": [known[name] for name in names]}
        for n, names in enumerate(llm_names, start=1)
    ]
    return str(write_json(tmp_path / "spec.json", data))


@pytest.fixture
def by_name() -> Iterator[dict[str, Exception]]:
    """Errors raised by the LLM of each name (others answer fairly)."""
    errors: dict[str, Exception] = {}
    register_provider("flaky-test", lambda config, options: FailsAfter(config.name, 0, errors.get(config.name)))
    yield errors
    unregister_provider("flaky-test")


def _report(out: Path, name: str) -> dict:
    return json.loads((out / f"report_{name}.json").read_text(encoding="utf-8"))


def test_a_dead_llm_in_a_later_scenario_does_not_stop_the_others(tmp_path: Path, by_name: dict[str, Exception]) -> None:
    by_name["GPT4o"] = LLMConfigurationError("HTTP 401")
    spec_path, out = _several_scenarios(tmp_path, ["Qwen35"], ["GPT4o", "GPT4oMini"], ["GPT4oMini"]), tmp_path / "out"
    assert main(["run", spec_path, "--no-judge", "--quiet", "--seed", "1", "--out", str(out)]) == EXIT_LLM
    assert [_report(out, f"S{n}")["incomplete"] for n in (1, 2, 3)] == [False, True, False]
    second = {(s["llm_name"], s["status"]) for s in _report(out, "S2")["summaries"]}
    assert second == {("GPT4o", "INCOMPLETE"), ("GPT4oMini", "PASS")}


def test_missing_key_of_a_later_scenario_stops_before_any_call(
    tmp_path: Path, by_name: dict[str, Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(KEY_VAR, raising=False)
    path = Path(_several_scenarios(tmp_path, ["Qwen35"], ["GPT4o"]))
    data = json.loads(path.read_text(encoding="utf-8"))
    evaluation = data["evaluationSpec"]
    for llm in [*evaluation["llms"], *evaluation["testScenarios"][1]["llms"]]:
        if llm["name"] == "GPT4o":
            llm.update(provider="openai", keyEnv=KEY_VAR)
    data["augmentationSpec"]["setups"] = []
    out = tmp_path / "out"
    assert main(["run", str(write_json(path, data)), "--no-judge", "--quiet", "--out", str(out)]) == EXIT_LLM
    assert not out.exists()


def test_failed_augmentation_is_reported_in_the_run(tmp_path: Path, by_name: dict[str, Exception]) -> None:
    by_name["GPT4o"] = LLMRequestError("HTTP 500 augmenter")
    spec_path, out = _several_scenarios(tmp_path, ["Qwen35"]), tmp_path / "out"
    argv = ["run", spec_path, "--augment", "ListMiniAugmentation", "--no-judge", "--quiet", "--out", str(out)]
    assert main(argv) == EXIT_LLM
    report = _report(out, "S1")
    assert report["incomplete"] is True and any("HTTP 500 augmenter" in p for p in report["problems"])


def test_unusable_output_folder_is_found_before_any_call(
    tmp_path: Path, by_name: dict[str, Exception], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    by_name["Qwen35"] = AssertionError("called")  # type: ignore[assignment]
    argv = ["run", _several_scenarios(tmp_path, ["Qwen35"]), "--no-judge", "--quiet", "--out"]

    def refuse(self: Path, *args: object, **kwargs: object) -> None:
        raise OSError("invalid name")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "mkdir", refuse)
        assert main([*argv, str(tmp_path / "new")]) == EXIT_USAGE
    assert "invalid name" in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", lambda self, **kwargs: self.suffix == ".json")  # a drive that does not exist
        assert main([*argv, "Q:/nope/x"]) == EXIT_USAGE
