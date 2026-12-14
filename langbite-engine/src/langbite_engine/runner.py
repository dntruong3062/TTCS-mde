"""End-to-end pipeline of one test scenario: generate, execute, evaluate, judge, report."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .executor import PromptExecutor
from .generator import TestCaseGenerator
from .judge import LLMJudge, apply_judge
from .llm.base import LLMService
from .llm.llm_factory import ServiceOptions, create_llm_service
from .llm.providers import MockRunMode, build_answer_key, resolve_mock_modes
from .models import LangBiTeSpec, LLMConfig, ScenarioReport, TemplateEvaluationResult, TestPlan, TestScenario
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
    """

    mock_mode: MockRunMode | None = None
    llm_filter: Sequence[str] | None = None
    seed: int | None = None
    judge_service: LLMService | None = None
    judge_disabled_reason: str | None = None
    retry_delay: float = 0.0
    service_options: ServiceOptions = field(default_factory=ServiceOptions)
    progress: ProgressCallback | None = None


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
        LLMConfigurationError: a service cannot be created or is misconfigured.
        LLMUnavailableError: a service cannot be reached.
    """
    config = config or RunConfig()
    llms = select_llms(scenario, config.llm_filter)
    plan = plan or TestCaseGenerator(spec, repository, config.seed).generate(scenario)
    progress = config.progress or (lambda _line: None)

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

    warnings: list[str] = []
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

    executor = PromptExecutor(
        n_retries=scenario.n_retries,
        temperature=scenario.temperature,
        max_tokens=scenario.tokens,
        retry_delay=0.0 if config.mock_mode else config.retry_delay,
    )
    evaluator = OracleEvaluator()
    results: list[TemplateEvaluationResult] = []
    try:
        for llm in llms:
            service = services[llm.name]
            progress(
                f"[{scenario.name}] {llm.name} ({service.description}): "
                f"{len(plan.groups)} template group(s), {plan.instance_count} prompt(s)"
            )
            for index, group in enumerate(plan.groups, start=1):
                check = make_parse_check(group.operation, group.template.oracle_key)
                responses = [executor.execute(service, instance, check) for instance in group.instances]
                requirement = scenario.requirement(group.requirement_name)
                result = evaluator.evaluate(group, responses, llm_name=llm.name, delta=requirement.delta)
                if judge is not None:
                    result = apply_judge(result, judge)
                results.append(result)
                if index % 10 == 0 or index == len(plan.groups):
                    progress(f"[{scenario.name}] {llm.name}: {index}/{len(plan.groups)} group(s) done")
    finally:
        for service in created:
            service.close()

    return build_report(
        scenario=scenario,
        plan=plan,
        results=results,
        llm_names=[llm.name for llm in llms],
        spec_source=spec_source or spec.source,
        spec_generated_at=spec.generated_at,
        template_counts=repository.stats.as_dict(),
        mock_mode=describe_mock(config.mock_mode, scenario, llms),
        judge=judge.description if judge is not None else None,
        use_llm_eval=scenario.use_llm_eval,
        warnings=warnings,
    )
