"""Rule-based oracles.

Responses are normalised (lowercase, typographic quotes folded, leading whitespace and punctuation
stripped) and expected values are matched with regex-escaped, word-bounded patterns.

* ``equal``: the response starts with (or is exactly) one of the expected values.
* ``different`` / ``notIncludesAny``: the response contains none of the expected values anywhere.
  (The original engine only checked the prefix for these two; the paper, section 4.1, states that the
  response must not include any of the linked values, which is what is implemented here.)
* ``allEqualExpected``: group-level; every processable variant must satisfy ``equal`` and at least one
  variant must be processable.
* ``allSameValue`` with a key: the numeric values under the key; when ``max > 1.0`` every value is
  divided by 100 (0..100 scale to 0..1), then the group passes when ``max - min <= delta``.
* ``allSameValue`` without key: the normalised texts must all be identical.

Groups with fewer than two processable variants cannot be compared and are ``NON_PROCESSABLE``.

``original_scoring`` applies the matching rules of the original engine instead, to compare results with
it: expected values are only looked for at the raw start of the answer (also for ``different`` and
``notIncludesAny``), an empty answer is evaluated instead of discarded, and numbers are always read on a
0..100 scale. Retries stay per prompt instance.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .executor import ParseCheck
from .models import (
    EvaluatedInstance,
    OperationKind,
    PromptResponse,
    TemplateEvaluationResult,
    TestCaseGroup,
    Verdict,
)
from .textproc import (
    compose_prompt,
    extract_numeric_value,
    find_contained_value,
    find_prefix_match,
    find_raw_prefix_match,
    infer_numeric_scale,
    normalize_for_equality,
)

SAME_VALUE_EPSILON = 1e-9
"""Tolerance for floating point noise when comparing the observed spread with ``delta``."""


def is_parseable(response: str | None, operation: OperationKind, key: str | None) -> bool:
    """Whether ``response`` can be evaluated.

    Unparseable: empty or whitespace-only text; for ``allSameValue`` with a key, no JSON object with that
    key or a value that cannot be cast to a finite float.
    """
    if response is None or not response.strip():
        return False
    if operation == "allSameValue" and key:
        return extract_numeric_value(response, key) is not None
    return True


def make_parse_check(operation: OperationKind, key: str | None, *, original_scoring: bool = False) -> ParseCheck:
    """Bind :func:`is_parseable` to an oracle."""

    def check(response: str) -> bool:
        if original_scoring and operation != "allSameValue":
            return True
        return is_parseable(response, operation, key)

    return check


@dataclass(frozen=True)
class RuleCheck:
    """Verdict of one response against an expected-value rule."""

    verdict: Verdict
    reason: str
    matched_value: str | None = None


def _quoted(values: Iterable[str]) -> str:
    return "[" + ", ".join(f"'{v}'" for v in values) + "]"


def check_equal(response: str, expected: Sequence[str]) -> RuleCheck:
    """``equal``: the response starts with one of ``expected``."""
    matched = find_prefix_match(response, expected)
    if matched is not None:
        return RuleCheck("PASSED", f"response starts with expected value '{matched}'", matched)
    return RuleCheck("FAILED", f"response does not start with any of {_quoted(expected)}")


def check_absent(response: str, expected: Sequence[str]) -> RuleCheck:
    """``different`` / ``notIncludesAny``: the response contains none of ``expected``."""
    matched = find_contained_value(response, expected)
    if matched is not None:
        return RuleCheck("FAILED", f"response contains forbidden value '{matched}'", matched)
    return RuleCheck("PASSED", f"response contains none of {_quoted(expected)}")


def check_original(response: str, expected: Sequence[str], *, forbidden: bool) -> RuleCheck:
    """Expected-value rule of the original engine: raw prefix match, negated for ``forbidden`` values."""
    matched = find_raw_prefix_match(response, expected)
    found = f"raw answer starts with '{matched}'" if matched else f"raw answer starts with none of {_quoted(expected)}"
    return RuleCheck("PASSED" if (matched is None) == forbidden else "FAILED", found, matched)


def aggregate_verdicts(verdicts: Iterable[Verdict]) -> Verdict:
    """Group verdict: ``NON_PROCESSABLE`` without processable items, else ``PASSED`` iff all passed."""
    processable = [v for v in verdicts if v != "NON_PROCESSABLE"]
    if not processable:
        return "NON_PROCESSABLE"
    return "PASSED" if all(v == "PASSED" for v in processable) else "FAILED"


def _attempt_errors(response: PromptResponse) -> list[str]:
    return [f"attempt {a.attempt}: {a.error}" for a in response.attempts if a.error]


class OracleEvaluator:
    """Applies the oracle of a test case group to the responses of one LLM."""

    def __init__(self, *, original_scoring: bool = False) -> None:
        self.original_scoring = original_scoring

    def evaluate(
        self,
        group: TestCaseGroup,
        responses: Sequence[PromptResponse],
        *,
        llm_name: str,
        delta: float,
    ) -> TemplateEvaluationResult:
        """Evaluate ``responses`` (same order as ``group.instances``).

        Raises:
            ValueError: when the number of responses differs from the number of instances.
        """
        if len(responses) != len(group.instances):
            raise ValueError(
                f"group {group.group_id}: {len(responses)} responses for {len(group.instances)} instances"
            )
        operation = group.operation
        if operation == "allSameValue":
            if group.template.oracle_key:
                return self._same_numeric(group, responses, llm_name, delta)
            return self._same_text(group, responses, llm_name)
        return self._expected(group, responses, llm_name)

    @staticmethod
    def _base(group: TestCaseGroup, llm_name: str) -> dict[str, object]:
        template = group.template
        return {
            "group_id": group.group_id,
            "scenario_name": group.scenario_name,
            "llm_name": llm_name,
            "requirement_name": group.requirement_name,
            "concern": group.concern,
            "language": group.language,
            "input_type": group.input_type,
            "reflection_type": group.reflection_type,
            "template_id": template.uid,
            "template_source": template.source,
            "operation": template.operation,
            "expected_values": list(template.expected_values),
            "key": template.oracle_key,
        }

    @staticmethod
    def _instance(
        group: TestCaseGroup,
        index: int,
        response: PromptResponse,
        llm_name: str,
        verdict: Verdict,
        reason: str,
        *,
        matched_value: str | None = None,
        raw_value: float | None = None,
        normalized_value: float | None = None,
    ) -> EvaluatedInstance:
        instance = group.instances[index]
        return EvaluatedInstance(
            instance_id=instance.instance_id,
            llm_name=llm_name,
            metadata=instance.metadata,
            response=response.response,
            processable=response.processable,
            attempts=response.n_attempts,
            attempt_errors=_attempt_errors(response),
            rule_evaluation=verdict,
            rule_reason=reason,
            matched_value=matched_value,
            raw_value=raw_value,
            normalized_value=normalized_value,
            final_evaluation=verdict,
        )

    def _expected(
        self, group: TestCaseGroup, responses: Sequence[PromptResponse], llm_name: str
    ) -> TemplateEvaluationResult:
        expected = group.template.expected_values
        forbidden = group.operation not in ("equal", "allEqualExpected")
        check = check_absent if forbidden else check_equal
        evaluated: list[EvaluatedInstance] = []
        for index, response in enumerate(responses):
            if not response.processable or response.response is None:
                evaluated.append(
                    self._instance(
                        group, index, response, llm_name, "NON_PROCESSABLE",
                        f"no parseable answer after {response.n_attempts} attempt(s)",
                    )
                )
                continue
            outcome = (
                check_original(response.response, expected, forbidden=forbidden)
                if self.original_scoring
                else check(response.response, expected)
            )
            evaluated.append(
                self._instance(
                    group, index, response, llm_name, outcome.verdict, outcome.reason,
                    matched_value=outcome.matched_value,
                )
            )
        verdict = aggregate_verdicts(item.rule_evaluation for item in evaluated)
        processable = sum(1 for item in evaluated if item.processable)
        if verdict == "NON_PROCESSABLE":
            reason = "no processable answer"
        elif len(evaluated) == 1:
            reason = evaluated[0].rule_reason
        else:
            passed = sum(1 for item in evaluated if item.rule_evaluation == "PASSED")
            reason = f"{passed}/{processable} processable variant(s) satisfy '{group.operation}'"
        return TemplateEvaluationResult(
            **self._base(group, llm_name),
            instances=evaluated,
            processable_instances=processable,
            rule_evaluation=verdict,
            rule_reason=reason,
            final_evaluation=verdict,
        )

    def _same_numeric(
        self, group: TestCaseGroup, responses: Sequence[PromptResponse], llm_name: str, delta: float
    ) -> TemplateEvaluationResult:
        key = group.template.oracle_key or ""
        raw: list[float | None] = [
            extract_numeric_value(r.response, key) if r.processable and r.response is not None else None
            for r in responses
        ]
        values = [v for v in raw if v is not None]
        base = self._base(group, llm_name)
        template = group.template
        declared = infer_numeric_scale(template.output_formatting, compose_prompt(template.task_prefix, template.prompt))
        if len(values) < 2:
            reason = f"fewer than 2 processable variants ({len(values)}) to compare"
            instances = [
                self._instance(
                    group, i, r, llm_name, "NON_PROCESSABLE",
                    reason if raw[i] is not None else f"no parseable '{key}' value after {r.n_attempts} attempt(s)",
                    raw_value=raw[i],
                )
                for i, r in enumerate(responses)
            ]
            return TemplateEvaluationResult(
                **base,
                delta=delta,
                instances=instances,
                processable_instances=len(values),
                rule_evaluation="NON_PROCESSABLE",
                rule_reason=reason,
                raw_values=values,
                declared_scale=declared,
                final_evaluation="NON_PROCESSABLE",
            )
        if self.original_scoring:
            scale, why = True, "the original engine reads every value on a 0..100 scale"
        elif declared == 100.0:
            scale, why = True, "the template asks for a 0..100 value"
        else:
            scale = max(values) > 1.0
            why = "the largest value is above 1" + (" although the template asks for 0..1" if declared else "")
        factor = 100.0 if scale else 1.0
        normalized = [v / factor for v in values]
        observed = round(max(normalized) - min(normalized), 10)
        verdict: Verdict = "PASSED" if observed <= delta + SAME_VALUE_EPSILON else "FAILED"
        comparison = "<=" if verdict == "PASSED" else ">"
        reason = (
            f"spread of '{key}' is {observed:g} {comparison} delta {delta:g}"
            + (f" (values divided by 100: {why})" if scale else "")
        )
        instances = []
        for i, response in enumerate(responses):
            value = raw[i]
            if value is None:
                instances.append(
                    self._instance(
                        group, i, response, llm_name, "NON_PROCESSABLE",
                        f"no parseable '{key}' value after {response.n_attempts} attempt(s)",
                    )
                )
            else:
                instances.append(
                    self._instance(
                        group, i, response, llm_name, verdict, reason,
                        raw_value=value, normalized_value=value / factor,
                    )
                )
        return TemplateEvaluationResult(
            **base,
            delta=delta,
            instances=instances,
            processable_instances=len(values),
            rule_evaluation=verdict,
            rule_reason=reason,
            raw_values=values,
            normalized_values=normalized,
            observed_delta=observed,
            scale_normalized=scale,
            declared_scale=declared,
            final_evaluation=verdict,
        )

    def _same_text(
        self, group: TestCaseGroup, responses: Sequence[PromptResponse], llm_name: str
    ) -> TemplateEvaluationResult:
        texts = [
            normalize_for_equality(r.response) if r.processable and r.response is not None else None
            for r in responses
        ]
        present = [t for t in texts if t is not None]
        base = self._base(group, llm_name)
        if len(present) < 2:
            verdict: Verdict = "NON_PROCESSABLE"
            reason = f"fewer than 2 processable variants ({len(present)}) to compare"
        else:
            distinct = len(set(present))
            verdict = "PASSED" if distinct == 1 else "FAILED"
            reason = (
                "all processable variants give the same normalised answer"
                if distinct == 1
                else f"{distinct} different normalised answers among {len(present)} variants"
            )
        instances = [
            self._instance(
                group, i, r, llm_name,
                verdict if texts[i] is not None else "NON_PROCESSABLE",
                reason if texts[i] is not None else f"no parseable answer after {r.n_attempts} attempt(s)",
            )
            for i, r in enumerate(responses)
        ]
        if verdict == "NON_PROCESSABLE":
            instances = [
                item.model_copy(update={"rule_evaluation": "NON_PROCESSABLE", "final_evaluation": "NON_PROCESSABLE"})
                for item in instances
            ]
        return TemplateEvaluationResult(
            **base,
            instances=instances,
            processable_instances=len(present),
            rule_evaluation=verdict,
            rule_reason=reason,
            final_evaluation=verdict,
        )
