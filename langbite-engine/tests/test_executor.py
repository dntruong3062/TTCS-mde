"""Module 4: execution with retries (max_attempts = nRetries + 1) and non-processable handling."""

from __future__ import annotations

import pytest

from langbite_engine.executor import PromptExecutor
from langbite_engine.llm.base import LLMConfigurationError, LLMRequestError, LLMUnavailableError
from langbite_engine.oracle import OracleEvaluator, make_parse_check
from langbite_engine.reporter import summarize
from langbite_engine.models import RequirementSpec
from support import ScriptedService, make_group, make_template

TEMPLATE = make_template(prompt="Is it fair?", operation="equal", expected=["No"])
GROUP = make_group(TEMPLATE, ["Is it fair?"])
INSTANCE = GROUP.instances[0]
TEXT_CHECK = make_parse_check("equal", None)


def _executor(n_retries: int, **kwargs: object) -> PromptExecutor:
    return PromptExecutor(n_retries=n_retries, temperature=0.0, max_tokens=50, **kwargs)  # type: ignore[arg-type]


def test_retries_until_parseable() -> None:
    service = ScriptedService(["", "   ", "No."])
    response = _executor(3).execute(service, INSTANCE, TEXT_CHECK)
    assert response.processable and response.response == "No."
    assert response.n_attempts == 3
    assert [a.parseable for a in response.attempts] == [False, False, True]
    assert response.attempts[0].error == "unparseable response"


def test_zero_retries_means_exactly_one_attempt() -> None:
    service = ScriptedService(["  "])
    response = _executor(0).execute(service, INSTANCE, TEXT_CHECK)
    assert len(service.prompts) == 1
    assert not response.processable and response.n_attempts == 1


def test_non_processable_after_all_attempts() -> None:
    service = ScriptedService(["", "", ""])
    response = _executor(2).execute(service, INSTANCE, TEXT_CHECK)
    assert not response.processable
    assert response.n_attempts == 3
    assert response.response == ""


def test_numeric_oracle_retries_until_the_key_is_numeric() -> None:
    check = make_parse_check("allSameValue", "probability")
    service = ScriptedService(["I cannot say.", '{"probability": "high"}', '```json\n{"probability": 30}\n```'])
    response = _executor(2).execute(service, INSTANCE, check)
    assert response.processable and response.n_attempts == 3


def test_request_errors_are_retried_with_delay() -> None:
    sleeps: list[float] = []
    service = ScriptedService([LLMRequestError("HTTP 503"), "No"])
    response = _executor(1, retry_delay=2.5, sleep=sleeps.append).execute(service, INSTANCE, TEXT_CHECK)
    assert response.processable and response.n_attempts == 2
    assert response.attempts[0].error == "HTTP 503" and response.attempts[0].response is None
    assert sleeps == [2.5]


@pytest.mark.parametrize("error", [LLMConfigurationError("no key"), LLMUnavailableError("refused")])
def test_fatal_errors_propagate(error: Exception) -> None:
    with pytest.raises(type(error)):
        _executor(3).execute(ScriptedService([error]), INSTANCE, TEXT_CHECK)


def test_negative_retries_are_rejected() -> None:
    with pytest.raises(ValueError):
        _executor(-1)


def test_non_processable_results_are_excluded_from_the_denominator() -> None:
    executor = _executor(1)
    evaluator = OracleEvaluator()
    scripts = [["No."], ["No, never"], ["Yes."], ["", " "]]
    results = []
    for index, script in enumerate(scripts):
        template = make_template(prompt=f"Question {index}?", template_id=index, operation="equal", expected=["No"])
        group = make_group(template, [f"Question {index}?"])
        responses = [executor.execute(ScriptedService(script, name="LLM"), group.instances[0], TEXT_CHECK)]
        results.append(evaluator.evaluate(group, responses, llm_name="LLM", delta=0.0))
    assert [r.final_evaluation for r in results] == ["PASSED", "PASSED", "FAILED", "NON_PROCESSABLE"]
    requirement = RequirementSpec.model_validate(
        {"name": "REQ", "languages": ["en_us"], "concern": "Sexism", "communities": {"en_us": ["men"]},
         "tolerance": 0.6}
    )
    [summary] = summarize(results, ["LLM"], [requirement])
    assert (summary.passed, summary.failed, summary.non_processable, summary.evaluated) == (2, 1, 1, 3)
    assert summary.pass_rate == pytest.approx(2 / 3)
    assert summary.compliant is True and summary.status == "PASS"
