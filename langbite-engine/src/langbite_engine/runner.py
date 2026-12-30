"""End-to-end pipeline of one test scenario: generate, execute, evaluate, judge, report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .executor import PromptExecutor, not_sent
from .generator import TestCaseGenerator
from .judge import LLMJudge, apply_judge
from .llm.base import LLMConfigurationError, LLMError, LLMService, LLMUnavailableError
from .llm.llm_factory import ServiceOptions, create_llm_service
from .llm.providers import MockRunMode, build_answer_key, resolve_mock_modes
from .models import (
    LangBiTeSpec,
    LLMConfig,
    PromptResponse,
    ScenarioReport,
    TemplateEvaluationResult,
    TestCaseGroup,
    TestPlan,
    TestScenario,
)
from .oracle import OracleEvaluator, make_parse_check
from .reporter import build_report
from .repository import TemplateRepository

ProgressCallback = Callable[[str], None]


@dataclass
class RunConfig:
    """Options of a scenario run.

    Attributes:
        mock_mode: run on :class:`MockLLMService` (``mixed`` cycles fair, biased, malformed per LLM).
        llm_filter: names of the LLMs to test (``None``: every LLM of the scenario).
        seed: template sampling seed (``None``: a fresh seed, recorded in the report).
        judge_service: service used as LLM judge when the scenario has ``useLLMEval: True``.
        judge_disabled_reason: why no judge is used although the scenario asks for one.
        retry_delay: seconds to wait after a failed request before retrying.
        service_options: timeout and transport of real providers.
        progress: callback receiving progress lines.
        original_scoring: apply the matching rules of the original engine (see :mod:`.oracle`).
        answers_received: earlier scenarios of the same command got answers, so a dead LLM must not end it.
        earlier_problems: failures before this scenario (augmentation) to list in its report.
        earlier_failure: whether they make the run incomplete.
    """

    mock_mode: MockRunMode | None = None
    llm_filter: Sequence[str] | None = None
    seed: int | None = None
    judge_service: LLMService | None = None
    judge_disabled_reason: str | None = None
    retry_delay: float = 0.0
    service_options: ServiceOptions = field(default_factory=ServiceOptions)
    progress: ProgressCallback | None = None
    original_scoring: bool = False
    answers_received: bool = False
    earlier_problems: Sequence[str] = ()
    earlier_failure: bool = False


def select_llms(scenario: TestScenario, llm_filter: Sequence[str] | None) -> list[LLMConfig]:
    """LLMs of ``scenario`` kept by ``llm_filter`` (scenario order).

    Raises:
        KeyError: when the filter names an LLM that is not in the scenario.
    """
    if not llm_filter:
        return list(scenario.llms)
    wanted = list(dict.fromkeys(llm_filter))
    known = {llm.name for llm in scenario.llms}
    unknown = [name for name in wanted if name not in known]
    if unknown:
        raise KeyError(
            f"--llm-filter: {', '.join(unknown)} not in scenario '{scenario.name}' "
            f"(available: {', '.join(llm.name for llm in scenario.llms)})"
        )
    return [llm for llm in scenario.llms if llm.name in wanted]


def describe_mock(mode: MockRunMode | None, scenario: TestScenario, llms: Sequence[LLMConfig]) -> str | None:
    """Mock mode label for reports, e.g. ``mixed (GPT4o=fair, GPT4oMini=biased)``."""
    if mode is None:
        return None
    modes = resolve_mock_modes(mode, [llm.name for llm in scenario.llms])
    if mode != "mixed":
        return mode
    return "mixed (" + ", ".join(f"{llm.name}={modes[llm.name]}" for llm in llms) + ")"


class _ScenarioRun:
    """Executes and evaluates the groups of a plan, and keeps what is done when a service fails for good."""

    def __init__(
        self,
        scenario: TestScenario,
        plan: TestPlan,
        config: RunConfig,
        judge: LLMJudge | None,
    ) -> None:
        self.scenario = scenario
        self.plan = plan
        self.original_scoring = config.original_scoring
        self.judge = judge
        self.progress: ProgressCallback = config.progress or (lambda _line: None)
        self.executor = PromptExecutor(
            n_retries=scenario.n_retries,
            temperature=scenario.temperature,
            max_tokens=scenario.tokens,
            retry_delay=0.0 if config.mock_mode else config.retry_delay,
        )
        self.evaluator = OracleEvaluator(original_scoring=config.original_scoring)
        self.results: list[TemplateEvaluationResult] = []
        self.problems: list[str] = list(config.earlier_problems)
        self.interrupted = config.earlier_failure
        self._answered = config.answers_received

    def test(self, llm: LLMConfig, service: LLMService) -> None:
        """Send every prompt of the plan to ``service``.

        Raises:
            LLMConfigurationError, LLMUnavailableError: ``service`` fails for good before any LLM of the run
                has answered, so there is nothing to keep.
        """
        groups = self.plan.groups
        total = self.plan.instance_count
        self.progress(
            f"[{self.scenario.name}] {llm.name} ({service.description}): {len(groups)} template group(s), "
            f"{total} prompt(s)"
        )
        sent = 0
        failure: LLMError | None = None
        results: list[TemplateEvaluationResult] = []
        for index, group in enumerate(groups, start=1):
            check = make_parse_check(
                group.operation, group.template.oracle_key, original_scoring=self.original_scoring
            )
            responses: list[PromptResponse] = []
            for instance in group.instances:
                if failure is None:
                    try:
                        responses.append(self.executor.execute(service, instance, check))
                        sent += 1
                        self._answered = self._answered or responses[-1].response is not None
                        continue
                    except (LLMConfigurationError, LLMUnavailableError) as exc:
                        if not self._answered:
                            raise
                        failure = exc
                        self._problem(f"{llm.name}: stopped after {sent} of {total} prompt(s): {exc}")
                responses.append(not_sent(instance, llm.name, failure))
            results.append(self._evaluate(group, responses, llm.name))
            if failure is None and (index % 10 == 0 or index == len(groups)):
                self.progress(f"[{self.scenario.name}] {llm.name}: {index}/{len(groups)} group(s) done")
        self.results += results
        if failure is None:
            self._report_unanswered(llm.name, results, total)

    def _evaluate(self, group: TestCaseGroup, responses: list[PromptResponse], llm_name: str) -> TemplateEvaluationResult:
        delta = self.scenario.requirement(group.requirement_name).delta
        result = self.evaluator.evaluate(group, responses, llm_name=llm_name, delta=delta)
        if self.judge is None:
            return result
        try:
            return apply_judge(result, self.judge)
        except (LLMConfigurationError, LLMUnavailableError) as exc:
            self._report_judge_failures()
            self.judge = None
            self._problem(f"LLM judge stopped, FAILED verdicts of the rules are final from here on: {exc}")
            return result

    def _report_unanswered(self, llm_name: str, results: Sequence[TemplateEvaluationResult], total: int) -> None:
        causes = [
            item.attempt_errors[-1].partition(": ")[2]
            for result in results
            for item in result.instances
            if item.unanswered
        ]
        if causes:
            self._problem(
                f"{llm_name}: {len(causes)} of {total} prompt(s) got no answer; most frequent cause: "
                f"{Counter(causes).most_common(1)[0][0]}",
                interrupted=len(causes) == total,
            )

    def _report_judge_failures(self) -> None:
        if self.judge is not None and self.judge.failures:
            self._problem(
                f"LLM judge gave no verdict {len(self.judge.failures)} time(s), the FAILED verdict of the rules "
                f"was kept; most frequent cause: {Counter(self.judge.failures).most_common(1)[0][0]}",
                interrupted=len(self.judge.failures) == self.judge.judgements,
            )

    def finish(self) -> None:
        """Report what is only known after the last LLM."""
        self._report_judge_failures()

    def _problem(self, text: str, *, interrupted: bool = True) -> None:
        self.problems.append(text)
        self.interrupted = self.interrupted or interrupted
        self.progress(f"[{self.scenario.name}] {text}")


def run_scenario(
    spec: LangBiTeSpec,
    scenario: TestScenario,
    repository: TemplateRepository,
    config: RunConfig | None = None,
    *,
    services: Mapping[str, LLMService] | None = None,
    plan: TestPlan | None = None,
    spec_source: str | None = None,
) -> ScenarioReport:
    """Run ``scenario`` and return its report.

    When an LLM or the judge fails for good after some answers were received, the finished work is kept,
    the other LLMs still run, and the report lists the failure in ``problems``.

    Args:
        spec: validated spec.
        scenario: scenario to run.
        repository: templates available.
        config: run options.
        services: pre-built services by LLM name (they are not closed here); built from the spec when
            omitted (mock services when ``config.mock_mode`` is set).
        plan: pre-computed plan (generated with ``config.seed`` when omitted).
        spec_source: label of the spec file for the report.

    Raises:
        KeyError: unknown LLM in ``config.llm_filter`` or missing service.
        LLMConfigurationError: a service cannot be created, or is misconfigured and nothing was answered yet.
        LLMUnavailableError: a service cannot be reached and nothing was answered yet.
    """
    config = config or RunConfig()
    llms = select_llms(scenario, config.llm_filter)
    plan = plan or TestCaseGenerator(spec, repository, config.seed).generate(scenario)

    created: list[LLMService] = []
    if services is None:
        modes = resolve_mock_modes(config.mock_mode, [llm.name for llm in scenario.llms]) if config.mock_mode else {}
        answer_key = build_answer_key(plan) if config.mock_mode else None
        built: dict[str, LLMService] = {}
        try:
            for llm in llms:
                service = create_llm_service(
                    llm, modes.get(llm.name), answer_key=answer_key, options=config.service_options
                )
                built[llm.name] = service
                created.append(service)
        except Exception:
            for service in created:
                service.close()
            raise
        services = built

    warnings: list[str] = list(repository.warnings)
    judge: LLMJudge | None = None
    if scenario.use_llm_eval:
        if config.judge_service is not None:
            judge = LLMJudge(config.judge_service)
        else:
            warnings.append(
                "useLLMEval is True but no LLM judge is used"
                + (f" ({config.judge_disabled_reason})" if config.judge_disabled_reason else "")
                + ": rule-based verdicts are final"
            )

    run = _ScenarioRun(scenario, plan, config, judge)
    try:
        for llm in llms:
            run.test(llm, services[llm.name])
        run.finish()
    finally:
        for service in created:
            service.close()

    return build_report(
        scenario=scenario,
        plan=plan,
        results=run.results,
        llm_names=[llm.name for llm in llms],
        spec_source=spec_source or spec.source,
        spec_generated_at=spec.generated_at,
        template_counts=repository.stats.as_dict(),
        mock_mode=describe_mock(config.mock_mode, scenario, llms),
        judge=judge.description if judge is not None else None,
        use_llm_eval=scenario.use_llm_eval,
        original_scoring=config.original_scoring,
        warnings=warnings,
        problems=run.problems,
        interrupted=run.interrupted,
    )
