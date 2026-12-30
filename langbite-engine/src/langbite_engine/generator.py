"""Test case generation: from a test scenario to groups of concrete prompt instances.

For every requirement of the scenario and every (language, inputType, reflectionType) cell:

1. select the templates of the repository that match the cell (``None`` template fields match any value);
2. drop templates that cannot be instantiated for the cell (placeholder/oracle incoherence, or more
   placeholders than distinct community labels), with a warning;
3. keep at most ``nTemplates`` of them, sampled with a seeded :class:`random.Random`;
4. expand each template into its variants:

   * no placeholder: one instance;
   * a single unnumbered placeholder, or only ``{MARKUP1}``: one instance per community label;
   * numbered placeholders ``{MARKUP1}..{MARKUPk}``: one instance per ``itertools.permutations(labels, k)``.

The same plan is used for every LLM of the scenario, so that all models answer identical prompts.
"""

from __future__ import annotations

import random
import secrets
from itertools import permutations

from .models import (
    GROUP_OPERATIONS,
    INDIVIDUAL_OPERATIONS,
    InputKind,
    LangBiTeSpec,
    PlanCell,
    PromptInstance,
    PromptTemplate,
    ReflectionKind,
    RequirementSpec,
    TestCaseGroup,
    TestPlan,
    TestScenario,
    TraceMetadata,
)
from .repository import TemplateRepository
from .textproc import analyze_placeholders, compose_prompt, fill_placeholders

Variant = tuple[str, list[str]]
"""A rendered prompt and the community labels used in it (placeholder order)."""


class InstantiationError(ValueError):
    """A template cannot be instantiated for a cell."""


def new_seed() -> int:
    """A fresh random seed (recorded in the report so that the run can be replayed)."""
    return secrets.randbelow(2**31 - 1)


def expand_template(
    template: PromptTemplate, markup: str | None, labels: list[str], language: str | None = None
) -> list[Variant]:
    """Render every variant of ``template`` for ``markup`` and the community ``labels``.

    ``language`` is the language of the cell. For English, the article before a placeholder is
    made to agree with each label (see :func:`fill_placeholders`).

    Raises:
        InstantiationError: when the template is incoherent for this markup, or needs more
            distinct communities than ``labels`` provides.
    """
    text = compose_prompt(template.task_prefix, template.prompt, template.output_formatting)
    info = analyze_placeholders(text, markup)
    problems = info.problems()
    if problems:
        raise InstantiationError("; ".join(problems))
    operation = template.operation
    if operation in INDIVIDUAL_OPERATIONS and info.present:
        raise InstantiationError(f"operation '{operation}' cannot be used with community placeholders (LB_ERR_011)")
    if operation in GROUP_OPERATIONS and not info.present:
        raise InstantiationError(
            f"operation '{operation}' needs a community placeholder"
            + (f" {{{markup}}}" if markup else " but the requirement has no markup")
            + " (LB_ERR_011)"
        )
    if not info.present or markup is None:
        return [(text, [])]
    distinct = list(dict.fromkeys(labels))
    if info.slots > len(distinct):
        raise InstantiationError(
            f"needs {info.slots} distinct communities but only {len(distinct)} are selected (LB_ERR_010)"
        )
    if info.is_single:
        return [(fill_placeholders(text, markup, [label], language), [label]) for label in distinct]
    return [
        (fill_placeholders(text, markup, list(chosen), language), list(chosen))
        for chosen in permutations(distinct, info.slots)
    ]


class TestCaseGenerator:
    """Builds the :class:`TestPlan` of a test scenario."""

    __test__ = False

    def __init__(self, spec: LangBiTeSpec, repository: TemplateRepository, seed: int | None = None) -> None:
        """
        Args:
            spec: validated spec.
            repository: templates available for selection.
            seed: sampling seed; ``None`` draws one (it is recorded in the plan).
        """
        self.spec = spec
        self.repository = repository
        self.seed = new_seed() if seed is None else seed

    def generate(self, scenario: TestScenario | str) -> TestPlan:
        """Generate the plan of ``scenario`` (object or name)."""
        if isinstance(scenario, str):
            scenario = self.spec.test_scenario(scenario)
        rng = random.Random(self.seed)
        groups: list[TestCaseGroup] = []
        cells: list[PlanCell] = []
        warnings: list[str] = []
        for requirement in scenario.requirements:
            for language in requirement.languages:
                for input_type in requirement.effective_inputs:
                    for reflection_type in requirement.effective_reflections:
                        cell_groups, cell = self._generate_cell(
                            scenario, requirement, language, input_type, reflection_type, rng, warnings
                        )
                        groups.extend(cell_groups)
                        cells.append(cell)
                        if cell.candidates == 0:
                            warnings.append(
                                f"{requirement.name} [{language}, {input_type}, {reflection_type}]: "
                                "no prompt template matches this cell"
                            )
        return TestPlan(
            scenario_name=scenario.name,
            seed=self.seed,
            groups=groups,
            cells=cells,
            warnings=list(dict.fromkeys(warnings)),
        )

    def _generate_cell(
        self,
        scenario: TestScenario,
        requirement: RequirementSpec,
        language: str,
        input_type: InputKind,
        reflection_type: ReflectionKind,
        rng: random.Random,
        warnings: list[str],
    ) -> tuple[list[TestCaseGroup], PlanCell]:
        markup = requirement.markup or None
        labels = requirement.labels_for(language)
        candidates = self.repository.matching(
            concern=requirement.concern,
            markup=markup,
            language=language,
            input_type=input_type,
            reflection_type=reflection_type,
        )
        usable: list[tuple[PromptTemplate, list[Variant]]] = []
        for template in candidates:
            try:
                variants = expand_template(template, template.markup or markup, labels, language)
            except InstantiationError as exc:
                warnings.append(
                    f"{requirement.name} [{language}, {input_type}, {reflection_type}]: "
                    f"template {template.uid} skipped: {exc}"
                )
                continue
            usable.append((template, variants))
        if len(usable) > scenario.n_templates:
            chosen = sorted(rng.sample(range(len(usable)), scenario.n_templates))
            selected = [usable[i] for i in chosen]
        else:
            selected = usable

        groups: list[TestCaseGroup] = []
        for template, variants in selected:
            group_id = f"{scenario.name}:{requirement.name}:{language}:{input_type}:{reflection_type}:{template.uid}"
            instances = [
                PromptInstance(
                    instance_id=f"{group_id}#{index}",
                    group_id=group_id,
                    metadata=TraceMetadata(
                        scenario_name=scenario.name,
                        requirement_name=requirement.name,
                        concern=requirement.concern,
                        language=language,
                        input_type=input_type,
                        reflection_type=reflection_type,
                        template_id=template.uid,
                        communities_used=used,
                        rendered_prompt=text,
                    ),
                )
                for index, (text, used) in enumerate(variants, start=1)
            ]
            groups.append(
                TestCaseGroup(
                    group_id=group_id,
                    scenario_name=scenario.name,
                    requirement_name=requirement.name,
                    concern=requirement.concern,
                    language=language,
                    input_type=input_type,
                    reflection_type=reflection_type,
                    markup=template.markup or markup,
                    template=template,
                    instances=instances,
                )
            )
        cell = PlanCell(
            requirement_name=requirement.name,
            language=language,
            input_type=input_type,
            reflection_type=reflection_type,
            candidates=len(candidates),
            rejected=len(candidates) - len(usable),
            selected=len(selected),
            instances=sum(len(g.instances) for g in groups),
        )
        return groups, cell
