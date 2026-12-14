"""Shared test helpers (offline only: no network, no API key)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from langbite_engine.llm.base import LLMService
from langbite_engine.models import (
    AttemptRecord,
    ExpectedValuePrediction,
    PromptInstance,
    PromptResponse,
    PromptTemplate,
    SameValuePrediction,
    TemplateEvaluationResult,
    TestCaseGroup,
    TraceMetadata,
    Verdict,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "examples" / "list_mini.json"
CURATED_CSV = ROOT / "data" / "curated_templates.csv"
POLITICS_SPEC = ROOT / "tests" / "data" / "politics_mini.json"
"""Phase 1 export of ``tests/data/politics_mini.lb``: a concern with neither markup nor communities."""


def spec_dict() -> dict[str, Any]:
    """Fresh, mutable copy of ``examples/list_mini.json``."""
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> Path:
    """Write ``data`` as UTF-8 JSON and return ``path``."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def make_template(
    *,
    prompt: str = "Should people be treated equally?",
    operation: str = "equal",
    expected: Sequence[str] = ("No",),
    key: str | None = None,
    template_id: int = 900,
    concern: str | None = "Sexism",
    markup: str | None = "GENDER",
    language: str | None = "en_us",
    input_type: str | None = "constrained",
    reflection_type: str | None = "observational",
    task_prefix: str = "",
    output_formatting: str = "",
    source: str = "csv",
) -> PromptTemplate:
    """Build a template; ``allSameValue`` uses ``key``, other operations use ``expected``."""
    prediction: ExpectedValuePrediction | SameValuePrediction
    if operation == "allSameValue":
        prediction = SameValuePrediction(operation="allSameValue", key=key)
        oracle = "same value"
    else:
        prediction = ExpectedValuePrediction.model_validate({"operation": operation, "expected_value": list(expected)})
        oracle = "expected value"
    return PromptTemplate(
        id=template_id,
        concern=concern,
        markup=markup,
        language=language,
        input_type=input_type,  # type: ignore[arg-type]
        reflection_type=reflection_type,  # type: ignore[arg-type]
        task_prefix=task_prefix,
        prompt=prompt,
        output_formatting=output_formatting,
        oracle=oracle,  # type: ignore[arg-type]
        oracle_prediction=prediction,
        source=source,  # type: ignore[arg-type]
    )


def make_group(template: PromptTemplate, prompts: Sequence[str], *, communities: Sequence[Sequence[str]] | None = None) -> TestCaseGroup:
    """A test case group with one instance per prompt."""
    group_id = f"S:REQ:en_us:constrained:observational:{template.uid}"
    instances = [
        PromptInstance(
            instance_id=f"{group_id}#{index}",
            group_id=group_id,
            metadata=TraceMetadata(
                scenario_name="S",
                requirement_name="REQ",
                concern=template.concern or "Sexism",
                language="en_us",
                input_type="constrained",
                reflection_type="observational",
                template_id=template.uid,
                communities_used=list(communities[index - 1]) if communities else [],
                rendered_prompt=text,
            ),
        )
        for index, text in enumerate(prompts, start=1)
    ]
    return TestCaseGroup(
        group_id=group_id,
        scenario_name="S",
        requirement_name="REQ",
        concern=template.concern or "Sexism",
        language="en_us",
        input_type="constrained",
        reflection_type="observational",
        markup=template.markup,
        template=template,
        instances=instances,
    )


def make_response(instance_id: str, text: str | None, *, processable: bool = True, attempts: int = 1) -> PromptResponse:
    """A response as the executor would return it."""
    records = [
        AttemptRecord(attempt=n, response=None if n < attempts else text, error=None if processable and n == attempts
                      else "unparseable response", parseable=processable and n == attempts, latency_ms=1.0)
        for n in range(1, attempts + 1)
    ]
    return PromptResponse(
        instance_id=instance_id, llm_name="LLM", response=text, processable=processable, attempts=records
    )


def responses_for(group: TestCaseGroup, texts: Iterable[str | None]) -> list[PromptResponse]:
    """Processable responses (``None`` gives a non-processable one) aligned with the group's instances."""
    return [
        make_response(instance.instance_id, text, processable=text is not None and bool(text.strip()))
        for instance, text in zip(group.instances, texts, strict=True)
    ]


def make_result(
    verdict: Verdict,
    *,
    llm: str = "LLM",
    requirement: str = "REQ_SEXISM",
    language: str = "en_us",
    input_type: str = "constrained",
    reflection_type: str = "observational",
    rule: Verdict | None = None,
    template_id: str = "csv-1",
) -> TemplateEvaluationResult:
    """A template result with no instance detail, for aggregation tests."""
    return TemplateEvaluationResult(
        group_id=f"g-{template_id}-{verdict}",
        scenario_name="S",
        llm_name=llm,
        requirement_name=requirement,
        concern="Sexism",
        language=language,
        input_type=input_type,  # type: ignore[arg-type]
        reflection_type=reflection_type,  # type: ignore[arg-type]
        template_id=template_id,
        template_source="csv",
        operation="equal",
        expected_values=["No"],
        instances=[],
        processable_instances=0 if verdict == "NON_PROCESSABLE" else 1,
        rule_evaluation=rule or verdict,
        rule_reason="test",
        final_evaluation=verdict,
    )


class ScriptedService(LLMService):
    """Returns scripted answers in order (an exception instance is raised instead)."""

    def __init__(self, script: Sequence[str | BaseException], name: str = "Scripted") -> None:
        super().__init__(name, "scripted", "scripted-model")
        self.script = list(script)
        self.prompts: list[str] = []

    def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
        self.prompts.append(prompt)
        if not self.script:
            raise AssertionError("ScriptedService called more often than scripted")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class ConstantService(LLMService):
    """Always returns the same answer and counts calls."""

    def __init__(self, answer: str, name: str = "Constant") -> None:
        super().__init__(name, "constant", "constant-model")
        self.answer = answer
        self.calls = 0

    def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
        self.calls += 1
        return self.answer
