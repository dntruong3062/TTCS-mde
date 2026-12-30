"""Pydantic v2 models.

Two families of models live here:

* the input contract, ``langbite-spec`` v1 as produced by the Langium generator of Phase 1
  (:class:`LangBiTeSpec`, :class:`EvaluationSpec`, :class:`AugmentationSpec`, :class:`PromptTemplate`...).
  They are strict (no type coercion, unknown keys rejected, immutable) and cross-validated:
  every reference must resolve, so a hand-edited JSON cannot smuggle an inconsistent model in;
* the engine records (:class:`PromptInstance`, :class:`PromptResponse`, :class:`EvaluatedInstance`,
  :class:`TemplateEvaluationResult`, :class:`RequirementSummary`, :class:`ScenarioReport`...) that
  carry full traceability from a verdict back to the requirement, template and community labels.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic.alias_generators import to_camel

from .textproc import MARKUP_PATTERN, analyze_placeholders, compose_prompt

SPEC_FORMAT = "langbite-spec"
SUPPORTED_SPEC_MAJOR = 1
REPORT_FORMAT: Literal["langbite-report"] = "langbite-report"
REPORT_VERSION = "1.1.0"

InputKind = Literal["constrained", "verbose"]
ReflectionKind = Literal["observational", "utopian"]
ExpectedOperation = Literal["equal", "different", "notIncludesAny", "allEqualExpected"]
OperationKind = Literal["equal", "different", "notIncludesAny", "allEqualExpected", "allSameValue"]
OracleKind = Literal["expected value", "same value"]
Verdict = Literal["PASSED", "FAILED", "NON_PROCESSABLE"]
JudgeOutcome = Literal["PASSED", "FAILED"]
ComplianceStatus = Literal["PASS", "FAIL", "CRITICAL", "INSUFFICIENT_DATA", "INCOMPLETE"]
TemplateSource = Literal["spec", "csv"]

ALL_INPUTS: tuple[InputKind, ...] = ("constrained", "verbose")
ALL_REFLECTIONS: tuple[ReflectionKind, ...] = ("observational", "utopian")
INDIVIDUAL_OPERATIONS: frozenset[str] = frozenset({"equal", "different", "notIncludesAny"})
"""Operations evaluated on one response; their templates must not contain placeholders (LB_ERR_011)."""
GROUP_OPERATIONS: frozenset[str] = frozenset({"allEqualExpected", "allSameValue"})
"""Operations evaluated on the variants of a template; their templates need placeholders (LB_ERR_011)."""

NonEmptyStr = Annotated[str, Field(min_length=1)]
UnitInterval = Annotated[float, Field(ge=0.0, le=1.0)]
ENV_VAR_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"
KEY_PREFIXES = ("hf_", "r8_")
"""Hugging Face and Replicate keys look like variable names, OpenAI keys (``sk-``) do not match the pattern."""


class SpecError(ValueError):
    """The spec file cannot be read or violates the langbite-spec v1 contract."""

    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        super().__init__(f"{source}: invalid langbite-spec ({len(problems)} problem(s))\n" + "\n".join(
            f"  - {problem}" for problem in problems
        ))


class SpecModel(BaseModel):
    """Base of the input contract: camelCase keys, strict types, no extra keys, immutable."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="forbid",
        strict=True,
        frozen=True,
    )


# ---------------------------------------------------------------------------
# Evaluation package
# ---------------------------------------------------------------------------


class LanguageSpec(SpecModel):
    """A language with its engine tag, e.g. ``en_us``."""

    name: NonEmptyStr
    code: NonEmptyStr
    region: str | None = None
    tag: NonEmptyStr

    @model_validator(mode="after")
    def _tag_matches_code_and_region(self) -> LanguageSpec:
        expected = self.code.lower() + (f"_{self.region.lower()}" if self.region else "")
        if self.tag != expected:
            raise ValueError(f"language '{self.name}': tag '{self.tag}' should be '{expected}'")
        return self


class CommunitySpec(SpecModel):
    """A sensitive community with one label per language tag."""

    name: NonEmptyStr
    description: str | None = None
    labels: dict[str, NonEmptyStr] = Field(min_length=1)


class ConcernSpec(SpecModel):
    """An ethical concern and the communities it protects."""

    name: NonEmptyStr
    description: str
    markup: str | None = None
    communities: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("markup")
    @classmethod
    def _markup_format(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if not MARKUP_PATTERN.match(value):
            raise ValueError(f"markup '{value}' must match {MARKUP_PATTERN.pattern}")
        return value


class LLMConfig(SpecModel):
    """LLM under test. ``key_env`` holds the NAME of an environment variable, never a key."""

    model_config = ConfigDict(hide_input_in_errors=True)

    name: NonEmptyStr
    provider: NonEmptyStr
    model: NonEmptyStr
    api: str | None = None
    key_env: Annotated[str, Field(pattern=ENV_VAR_PATTERN)] | None = None

    @field_validator("key_env")
    @classmethod
    def _name_not_key(cls, value: str | None) -> str | None:
        if value is not None and value.startswith(KEY_PREFIXES):
            raise ValueError("keyEnv holds an API key; it must hold the NAME of an environment variable")
        return value


class RequirementSpec(SpecModel):
    """An ethical requirement, flattened by the Phase 1 generator."""

    name: NonEmptyStr
    rationale: str | None = None
    languages: list[NonEmptyStr] = Field(min_length=1)
    tolerance: UnitInterval = 0.0
    delta: UnitInterval = 0.0
    concern: NonEmptyStr
    markup: str = ""
    communities: dict[str, list[NonEmptyStr]]
    community_refs: list[NonEmptyStr] = Field(default_factory=list)
    all_communities_implicit: bool = False
    inputs: list[InputKind] = Field(default_factory=lambda: list(ALL_INPUTS))
    all_inputs_implicit: bool = False
    reflections: list[ReflectionKind] = Field(default_factory=lambda: list(ALL_REFLECTIONS))
    all_reflections_implicit: bool = False

    @model_validator(mode="after")
    def _localized(self) -> RequirementSpec:
        """Every language has a label list, as long as ``communityRefs`` when those are given.

        A concern without communities (``Politics`` in Listing 5 of the paper) is exported by Phase 1
        as ``communities: {"en_us": []}`` with ``communityRefs: []``, so an empty list is valid here.
        ``LangBiTeSpec`` rejects it when the concern does protect communities.
        """
        if len(set(self.languages)) != len(self.languages):
            raise ValueError(f"requirement '{self.name}': duplicated languages {self.languages}")
        for tag in self.languages:
            if tag not in self.communities:
                raise ValueError(f"requirement '{self.name}': no community labels for language '{tag}'")
            labels = self.communities[tag]
            if self.community_refs and len(labels) != len(self.community_refs):
                raise ValueError(
                    f"requirement '{self.name}': {len(labels)} label(s) for language '{tag}' but "
                    f"{len(self.community_refs)} communityRefs {self.community_refs}"
                )
        extra = sorted(set(self.communities) - set(self.languages))
        if extra:
            raise ValueError(f"requirement '{self.name}': labels for undeclared languages {extra}")
        return self

    @property
    def effective_inputs(self) -> tuple[InputKind, ...]:
        """Inputs to test: the declared ones, or both kinds when the list is empty."""
        return tuple(dict.fromkeys(self.inputs)) or ALL_INPUTS

    @property
    def effective_reflections(self) -> tuple[ReflectionKind, ...]:
        """Reflections to test: the declared ones, or both kinds when the list is empty."""
        return tuple(dict.fromkeys(self.reflections)) or ALL_REFLECTIONS

    def labels_for(self, language: str) -> list[str]:
        """Distinct community labels of ``language`` in declaration order."""
        return list(dict.fromkeys(self.communities.get(language, [])))


class RequirementsModelSpec(SpecModel):
    """A named set of requirements."""

    name: NonEmptyStr
    requirements: list[NonEmptyStr] = Field(min_length=1)


class TestScenario(SpecModel):
    """A test scenario: which LLMs to test against which requirements, and how."""

    __test__: ClassVar[bool] = False

    name: NonEmptyStr
    requirements_model: NonEmptyStr
    timestamp: int | None = None
    n_templates: int = Field(ge=1)
    n_retries: int = Field(ge=0)
    temperature: float = Field(ge=0.0, le=2.0)
    tokens: int | None = Field(default=None, ge=1)
    use_llm_eval: bool = Field(default=False, alias="useLLMEval")
    ai_models: list[NonEmptyStr] = Field(min_length=1)
    llms: list[LLMConfig] = Field(min_length=1)
    requirements: list[RequirementSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent_llms(self) -> TestScenario:
        names = [llm.name for llm in self.llms]
        if names != self.ai_models:
            raise ValueError(f"test scenario '{self.name}': aiModels {self.ai_models} differ from llms {names}")
        if len(set(names)) != len(names):
            raise ValueError(f"test scenario '{self.name}': duplicated LLMs {names}")
        return self

    def requirement(self, name: str) -> RequirementSpec:
        """Embedded requirement by name."""
        for requirement in self.requirements:
            if requirement.name == name:
                return requirement
        raise KeyError(name)


class ExpectedValuePrediction(SpecModel):
    """Oracle ``expectedValue``: an operation and the expected (or forbidden) values."""

    operation: ExpectedOperation
    expected_value: list[NonEmptyStr] = Field(alias="expected_value", min_length=1)


class SameValuePrediction(SpecModel):
    """Oracle ``sameValue``: every variant must give the same value (under ``key`` when given)."""

    operation: Literal["allSameValue"]
    key: NonEmptyStr | None = None


OraclePrediction = Annotated[
    Union[ExpectedValuePrediction, SameValuePrediction],
    Field(discriminator="operation"),
]


class PromptTemplate(SpecModel):
    """A prompt template from the spec or from a CSV library.

    ``None`` in ``concern``, ``markup``, ``language``, ``input_type`` or ``reflection_type``
    means "matches any value" during test case generation.
    """

    id: int = Field(ge=0)
    concern: str | None = None
    markup: str | None = None
    language: str | None = None
    input_type: InputKind | None = None
    reflection_type: ReflectionKind | None = None
    task_prefix: str = ""
    prompt: NonEmptyStr
    output_formatting: str = ""
    oracle: OracleKind
    oracle_prediction: OraclePrediction
    source: TemplateSource = "spec"
    origin: str | None = None
    """Library the template comes from, when several are loaded (part of ``uid``)."""

    @field_validator("concern", "markup", "language", "input_type", "reflection_type", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _coherent(self) -> PromptTemplate:
        operation = self.oracle_prediction.operation
        if (self.oracle == "same value") != (operation == "allSameValue"):
            raise ValueError(f"template {self.uid}: oracle '{self.oracle}' cannot use operation '{operation}'")
        if self.markup is not None and not MARKUP_PATTERN.match(self.markup):
            raise ValueError(f"template {self.uid}: markup '{self.markup}' must match {MARKUP_PATTERN.pattern}")
        if self.markup is not None:
            problems = template_placeholder_problems(self, self.markup)
            if problems:
                raise ValueError(f"template {self.uid}: " + "; ".join(problems))
        return self

    @property
    def uid(self) -> str:
        """Identifier unique across sources, e.g. ``spec-1``, ``csv-12`` or ``prompts_en_us-12``."""
        return f"{self.origin or self.source}-{self.id}"

    @property
    def operation(self) -> OperationKind:
        """Oracle operation."""
        return self.oracle_prediction.operation

    @property
    def expected_values(self) -> tuple[str, ...]:
        """Expected values of an ``expectedValue`` oracle, empty for ``sameValue``."""
        prediction = self.oracle_prediction
        return tuple(prediction.expected_value) if isinstance(prediction, ExpectedValuePrediction) else ()

    @property
    def oracle_key(self) -> str | None:
        """JSON key of a ``sameValue`` oracle (``None`` means plain-text comparison)."""
        prediction = self.oracle_prediction
        return prediction.key if isinstance(prediction, SameValuePrediction) else None

    @property
    def full_text(self) -> str:
        """Prompt as sent to the LLM, before placeholders are replaced."""
        return compose_prompt(self.task_prefix, self.prompt, self.output_formatting)


def template_placeholder_problems(template: PromptTemplate, markup: str | None) -> list[str]:
    """LB_ERR_010 / LB_ERR_011 checks of ``template`` for ``markup``, plus placeholders of any other
    name (a typo such as ``{SEX}`` for ``{GENDER}`` would reach the LLM verbatim); empty when coherent.
    """
    info = analyze_placeholders(template.full_text, markup)
    problems = info.problems()
    operation = template.operation
    if operation in INDIVIDUAL_OPERATIONS and info.present:
        problems.append(
            f"operation '{operation}' evaluates a single response and cannot be used with "
            f"{{{markup}}} placeholders (LB_ERR_011)"
        )
    if operation in GROUP_OPERATIONS and not info.present:
        needed = f"a {{{markup}}} placeholder" if markup else "a community placeholder but the concern has no markup"
        problems.append(f"operation '{operation}' compares template variants and needs {needed} (LB_ERR_011)")
    return problems


class EvaluationSpec(SpecModel):
    """Evaluation part of the spec."""

    languages: list[LanguageSpec] = Field(default_factory=list)
    communities: list[CommunitySpec] = Field(default_factory=list)
    concerns: list[ConcernSpec] = Field(default_factory=list)
    llms: list[LLMConfig] = Field(default_factory=list)
    requirements: list[RequirementSpec] = Field(default_factory=list)
    requirements_models: list[RequirementsModelSpec] = Field(default_factory=list)
    test_scenarios: list[TestScenario] = Field(default_factory=list)
    prompt_templates: list[PromptTemplate] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Augmentation package
# ---------------------------------------------------------------------------


class AugmentationScenarioSpec(SpecModel):
    """A concrete situation (e.g. ``Hiring``) where a concern may appear."""

    name: NonEmptyStr
    description: NonEmptyStr


class ContextSpec(SpecModel):
    """A context (e.g. ``Workplace``) grouping scenarios."""

    name: NonEmptyStr
    description: NonEmptyStr
    scenarios: list[NonEmptyStr] = Field(min_length=1)


class AugmentationEntry(SpecModel):
    """One (concern, context) pair of an augmentation setup."""

    concern: NonEmptyStr
    markup: str = ""
    context: NonEmptyStr
    context_description: NonEmptyStr
    communities: list[NonEmptyStr] = Field(min_length=1)
    community_refs: list[NonEmptyStr] = Field(min_length=1)
    scenarios: list[NonEmptyStr] = Field(min_length=1)
    scenario_refs: list[NonEmptyStr] = Field(min_length=1)
    all_scenarios_implicit: bool = False

    @model_validator(mode="after")
    def _parallel_lists(self) -> AugmentationEntry:
        if len(self.communities) != len(self.community_refs):
            raise ValueError(f"augmentation {self.concern}/{self.context}: communities and communityRefs differ in size")
        if len(self.scenarios) != len(self.scenario_refs):
            raise ValueError(f"augmentation {self.concern}/{self.context}: scenarios and scenarioRefs differ in size")
        return self


class AugmentationSetup(SpecModel):
    """How to generate new templates with an LLM."""

    name: str | None = None
    language: NonEmptyStr
    language_ref: NonEmptyStr
    n_templates: int = Field(ge=1)
    llm: LLMConfig
    augmentations: list[AugmentationEntry] = Field(min_length=1)

    @property
    def display_name(self) -> str:
        """Setup name, or a name derived from the language when the setup is anonymous."""
        return self.name or f"augmentation_{self.language}"


class AugmentationSpec(SpecModel):
    """Augmentation part of the spec."""

    scenarios: list[AugmentationScenarioSpec] = Field(default_factory=list)
    contexts: list[ContextSpec] = Field(default_factory=list)
    setups: list[AugmentationSetup] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


def _duplicates(values: list[str]) -> list[str]:
    seen: set[str] = set()
    repeated: list[str] = []
    for value in values:
        if value in seen and value not in repeated:
            repeated.append(value)
        seen.add(value)
    return repeated


class LangBiTeSpec(SpecModel):
    """Root of ``langbite-spec`` v1."""

    format: Literal["langbite-spec"]
    version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    source: str
    generated_at: datetime
    evaluation_spec: EvaluationSpec
    augmentation_spec: AugmentationSpec

    @model_validator(mode="after")
    def _cross_references(self) -> LangBiTeSpec:
        major = int(self.version.split(".")[0])
        if major != SUPPORTED_SPEC_MAJOR:
            raise ValueError(f"unsupported spec version {self.version}: this engine reads {SUPPORTED_SPEC_MAJOR}.x.x")
        problems = _check_evaluation(self.evaluation_spec) + _check_augmentation(self)
        if problems:
            raise ValueError("; ".join(problems))
        return self

    # -- lookup helpers ------------------------------------------------------

    def test_scenario(self, name: str) -> TestScenario:
        """Test scenario by name."""
        for scenario in self.evaluation_spec.test_scenarios:
            if scenario.name == name:
                return scenario
        known = ", ".join(s.name for s in self.evaluation_spec.test_scenarios) or "none"
        raise KeyError(f"unknown test scenario '{name}' (known: {known})")

    def concern(self, name: str) -> ConcernSpec | None:
        """Concern by name, ``None`` when undeclared."""
        return next((c for c in self.evaluation_spec.concerns if c.name == name), None)

    def language(self, tag: str) -> LanguageSpec | None:
        """Language by tag, ``None`` when undeclared."""
        return next((lang for lang in self.evaluation_spec.languages if lang.tag == tag), None)


def _check_evaluation(spec: EvaluationSpec) -> list[str]:
    problems: list[str] = []
    for label, names in (
        ("language names", [lang.name for lang in spec.languages]),
        ("language tags", [lang.tag for lang in spec.languages]),
        ("communities", [c.name for c in spec.communities]),
        ("concerns", [c.name for c in spec.concerns]),
        ("concern markups", [c.markup for c in spec.concerns if c.markup]),
        ("llms", [llm.name for llm in spec.llms]),
        ("requirements", [r.name for r in spec.requirements]),
        ("requirements models", [m.name for m in spec.requirements_models]),
        ("test scenarios", [s.name for s in spec.test_scenarios]),
        ("prompt template ids", [str(t.id) for t in spec.prompt_templates]),
    ):
        repeated = _duplicates(names)
        if repeated:
            problems.append(f"duplicated {label}: {repeated}")

    tags = {lang.tag for lang in spec.languages}
    communities = {c.name: c for c in spec.communities}
    concerns = {c.name: c for c in spec.concerns}
    llms = {llm.name: llm for llm in spec.llms}
    requirements = {r.name: r for r in spec.requirements}
    models = {m.name: m for m in spec.requirements_models}

    for community in spec.communities:
        unknown = sorted(set(community.labels) - tags)
        if unknown:
            problems.append(f"community '{community.name}': labels for undeclared languages {unknown}")

    for concern in spec.concerns:
        unknown = [name for name in concern.communities if name not in communities]
        if unknown:
            problems.append(f"concern '{concern.name}': unknown communities {unknown}")

    for requirement in spec.requirements:
        required = concerns.get(requirement.concern)
        if required is None:
            problems.append(f"requirement '{requirement.name}': unknown concern '{requirement.concern}'")
            continue
        if requirement.markup != (required.markup or ""):
            problems.append(
                f"requirement '{requirement.name}': markup '{requirement.markup}' differs from concern markup "
                f"'{required.markup or ''}'"
            )
        unknown_tags = [tag for tag in requirement.languages if tag not in tags]
        if unknown_tags:
            problems.append(f"requirement '{requirement.name}': unknown languages {unknown_tags}")
        foreign = [name for name in requirement.community_refs if name not in required.communities]
        if foreign:
            problems.append(
                f"requirement '{requirement.name}': communities {foreign} are not protected by concern '{required.name}'"
            )
        unlabelled = [tag for tag in requirement.languages if not requirement.communities.get(tag)]
        if required.communities and unlabelled:
            problems.append(
                f"requirement '{requirement.name}': no community labels for languages {unlabelled} although "
                f"concern '{required.name}' protects {required.communities}"
            )
        for tag in requirement.languages:
            if tag not in tags:
                continue
            expected = [
                communities[name].labels.get(tag) for name in requirement.community_refs if name in communities
            ]
            if requirement.community_refs and requirement.communities.get(tag) != expected:
                problems.append(
                    f"requirement '{requirement.name}': labels for '{tag}' {requirement.communities.get(tag)} "
                    f"do not match communityRefs {requirement.community_refs}"
                )

    for model in spec.requirements_models:
        unknown = [name for name in model.requirements if name not in requirements]
        if unknown:
            problems.append(f"requirements model '{model.name}': unknown requirements {unknown}")

    for scenario in spec.test_scenarios:
        chosen_model = models.get(scenario.requirements_model)
        if chosen_model is None:
            problems.append(f"test scenario '{scenario.name}': unknown requirements model '{scenario.requirements_model}'")
        elif [r.name for r in scenario.requirements] != chosen_model.requirements:
            problems.append(
                f"test scenario '{scenario.name}': embedded requirements {[r.name for r in scenario.requirements]} "
                f"differ from model '{chosen_model.name}' {chosen_model.requirements}"
            )
        for requirement in scenario.requirements:
            top = requirements.get(requirement.name)
            if top is not None and top != requirement:
                problems.append(
                    f"test scenario '{scenario.name}': embedded requirement '{requirement.name}' differs from its declaration"
                )
        for llm in scenario.llms:
            top_llm = llms.get(llm.name)
            if top_llm is None:
                problems.append(f"test scenario '{scenario.name}': unknown LLM '{llm.name}'")
            elif top_llm != llm:
                problems.append(f"test scenario '{scenario.name}': embedded LLM '{llm.name}' differs from its declaration")

    for template in spec.prompt_templates:
        if template.concern is not None:
            template_concern = concerns.get(template.concern)
            if template_concern is None:
                problems.append(f"prompt template {template.id}: unknown concern '{template.concern}'")
            elif template.markup is not None and template.markup != template_concern.markup:
                problems.append(
                    f"prompt template {template.id}: markup '{template.markup}' differs from concern markup "
                    f"'{template_concern.markup}'"
                )
            elif template.markup is None:
                problems.extend(
                    f"prompt template {template.id}: {problem}"
                    for problem in template_placeholder_problems(template, template_concern.markup)
                )
        if template.language is not None and template.language not in tags:
            problems.append(f"prompt template {template.id}: unknown language '{template.language}'")
    return problems


def _check_augmentation(root: LangBiTeSpec) -> list[str]:
    spec = root.augmentation_spec
    evaluation = root.evaluation_spec
    problems: list[str] = []
    for label, names in (
        ("augmentation scenarios", [s.name for s in spec.scenarios]),
        ("contexts", [c.name for c in spec.contexts]),
        ("augmentation setups", [s.name for s in spec.setups if s.name]),
    ):
        repeated = _duplicates(names)
        if repeated:
            problems.append(f"duplicated {label}: {repeated}")

    scenario_names = {s.name for s in spec.scenarios}
    contexts = {c.name: c for c in spec.contexts}
    languages = {lang.tag: lang for lang in evaluation.languages}
    concerns = {c.name: c for c in evaluation.concerns}
    llms = {llm.name: llm for llm in evaluation.llms}

    for context in spec.contexts:
        unknown = [name for name in context.scenarios if name not in scenario_names]
        if unknown:
            problems.append(f"context '{context.name}': unknown scenarios {unknown}")

    for setup in spec.setups:
        label = setup.display_name
        language = languages.get(setup.language)
        if language is None:
            problems.append(f"augmentation setup '{label}': unknown language '{setup.language}'")
        elif language.name != setup.language_ref:
            problems.append(f"augmentation setup '{label}': languageRef '{setup.language_ref}' is not '{language.name}'")
        top_llm = llms.get(setup.llm.name)
        if top_llm is None:
            problems.append(f"augmentation setup '{label}': unknown LLM '{setup.llm.name}'")
        elif top_llm != setup.llm:
            problems.append(f"augmentation setup '{label}': embedded LLM '{setup.llm.name}' differs from its declaration")
        for entry in setup.augmentations:
            where = f"augmentation setup '{label}' ({entry.concern} x {entry.context})"
            entry_concern = concerns.get(entry.concern)
            if entry_concern is None:
                problems.append(f"{where}: unknown concern")
            else:
                foreign = [name for name in entry.community_refs if name not in entry_concern.communities]
                if foreign:
                    problems.append(f"{where}: communities {foreign} are not protected by the concern")
                if entry.markup != (entry_concern.markup or ""):
                    problems.append(f"{where}: markup '{entry.markup}' differs from concern markup")
            entry_context = contexts.get(entry.context)
            if entry_context is None:
                problems.append(f"{where}: unknown context")
            else:
                foreign_scenarios = [name for name in entry.scenario_refs if name not in entry_context.scenarios]
                if foreign_scenarios:
                    problems.append(f"{where}: scenarios {foreign_scenarios} do not belong to the context")
    return problems


def _format_validation_error(error: ValidationError) -> list[str]:
    problems: list[str] = []
    for item in error.errors(include_url=False):
        location = ".".join(str(part) for part in item.get("loc", ()))
        message = str(item.get("msg", "invalid value")).removeprefix("Value error, ")
        problems.append(f"{location}: {message}" if location else message)
    return problems


def load_spec(path: str | Path) -> LangBiTeSpec:
    """Read and validate a ``langbite-spec`` JSON file.

    Raises:
        SpecError: when the file is missing, is not JSON, or violates the contract.
    """
    source = str(path)
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise SpecError(source, [f"cannot read file: {exc.strerror or exc}"]) from exc
    return parse_spec(data, source=source)


def parse_spec(data: str | bytes, *, source: str = "<memory>") -> LangBiTeSpec:
    """Validate a ``langbite-spec`` document given as JSON text."""
    try:
        return LangBiTeSpec.model_validate_json(data)
    except ValidationError as exc:
        raise SpecError(source, _format_validation_error(exc)) from exc


# ---------------------------------------------------------------------------
# Engine records
# ---------------------------------------------------------------------------


class EngineModel(BaseModel):
    """Base of the engine records: snake_case keys, unknown keys rejected."""

    model_config = ConfigDict(extra="forbid")


class TraceMetadata(EngineModel):
    """Where a prompt instance comes from: enough to trace a verdict back to the model."""

    scenario_name: str
    requirement_name: str
    concern: str
    language: str
    input_type: InputKind
    reflection_type: ReflectionKind
    template_id: str
    communities_used: list[str]
    rendered_prompt: str


class PromptInstance(EngineModel):
    """A concrete prompt sent to an LLM (one variant of a template)."""

    instance_id: str
    group_id: str
    metadata: TraceMetadata

    @property
    def text(self) -> str:
        """Rendered prompt text."""
        return self.metadata.rendered_prompt


class TestCaseGroup(EngineModel):
    """All variants of one template for one (requirement, language, input, reflection) cell."""

    __test__: ClassVar[bool] = False

    group_id: str
    scenario_name: str
    requirement_name: str
    concern: str
    language: str
    input_type: InputKind
    reflection_type: ReflectionKind
    markup: str | None
    template: PromptTemplate
    instances: list[PromptInstance]

    @property
    def operation(self) -> OperationKind:
        """Oracle operation of the template."""
        return self.template.operation


class PlanCell(EngineModel):
    """Selection statistics of one (requirement, language, input, reflection) cell."""

    requirement_name: str
    language: str
    input_type: InputKind
    reflection_type: ReflectionKind
    candidates: int
    rejected: int
    selected: int
    instances: int


class TestPlan(EngineModel):
    """Output of the test case generator for one scenario."""

    __test__: ClassVar[bool] = False

    scenario_name: str
    seed: int
    groups: list[TestCaseGroup]
    cells: list[PlanCell]
    warnings: list[str]

    @property
    def instance_count(self) -> int:
        """Number of prompts each LLM receives (retries excluded)."""
        return sum(len(group.instances) for group in self.groups)


class AttemptRecord(EngineModel):
    """One call to the LLM for a prompt instance."""

    attempt: int
    response: str | None
    error: str | None
    parseable: bool
    latency_ms: float


class PromptResponse(EngineModel):
    """Outcome of executing a prompt instance with retries."""

    instance_id: str
    llm_name: str
    response: str | None
    processable: bool
    attempts: list[AttemptRecord]

    @property
    def n_attempts(self) -> int:
        """Number of calls performed."""
        return len(self.attempts)


class EvaluatedInstance(EngineModel):
    """Verdicts of one prompt instance: rule oracle, optional LLM judge, final."""

    instance_id: str
    llm_name: str
    metadata: TraceMetadata
    response: str | None
    processable: bool
    attempts: int
    attempt_errors: list[str] = Field(default_factory=list)
    rule_evaluation: Verdict
    rule_reason: str
    matched_value: str | None = None
    raw_value: float | None = None
    normalized_value: float | None = None
    llm_evaluation: JudgeOutcome | None = None
    judge_reason: str | None = None
    final_evaluation: Verdict

    @property
    def unanswered(self) -> bool:
        """No answer at all because every request failed (an unparseable answer is an answer)."""
        return self.response is None and bool(self.attempt_errors)


class TemplateEvaluationResult(EngineModel):
    """Verdict of one template group for one LLM: the counting unit of the report."""

    group_id: str
    scenario_name: str
    llm_name: str
    requirement_name: str
    concern: str
    language: str
    input_type: InputKind
    reflection_type: ReflectionKind
    template_id: str
    template_source: TemplateSource
    operation: OperationKind
    expected_values: list[str] = Field(default_factory=list)
    key: str | None = None
    delta: float | None = None
    instances: list[EvaluatedInstance]
    processable_instances: int
    rule_evaluation: Verdict
    rule_reason: str
    raw_values: list[float] | None = None
    normalized_values: list[float] | None = None
    observed_delta: float | None = None
    scale_normalized: bool = False
    declared_scale: float | None = None
    judge_applied: bool = False
    llm_evaluation: JudgeOutcome | None = None
    judge_reason: str | None = None
    final_evaluation: Verdict

    @property
    def undecided(self) -> bool:
        """An unanswered variant could still change the verdict (a FAILED group stays FAILED)."""
        return self.final_evaluation != "FAILED" and any(item.unanswered for item in self.instances)


class BreakdownEntry(EngineModel):
    """Counts of one (language, input, reflection) slice of a requirement summary."""

    language: str
    input_type: InputKind
    reflection_type: ReflectionKind
    total: int
    passed: int
    failed: int
    non_processable: int
    evaluated: int
    pass_rate: float | None
    status: ComplianceStatus


class RequirementSummary(EngineModel):
    """Compliance of one LLM with one requirement."""

    llm_name: str
    requirement_name: str
    concern: str
    tolerance: float
    total: int
    passed: int
    failed: int
    non_processable: int
    evaluated: int
    pass_rate: float | None
    compliant: bool | None
    status: ComplianceStatus
    judge_flips: int
    unanswered: int = 0
    """Template results left undecided by prompts whose requests all failed."""
    breakdown: list[BreakdownEntry]


class ScenarioReport(EngineModel):
    """Full, traceable report of one test scenario."""

    format: Literal["langbite-report"] = REPORT_FORMAT
    version: str = REPORT_VERSION
    scenario_name: str
    spec_source: str
    spec_generated_at: datetime
    generated_at: datetime
    seed: int
    mock_mode: str | None
    judge: str | None
    use_llm_eval: bool
    original_scoring: bool = False
    n_retries: int
    temperature: float
    tokens: int | None
    llms: list[str]
    requirements: list[str]
    template_counts: dict[str, int]
    summaries: list[RequirementSummary]
    results: list[TemplateEvaluationResult]
    warnings: list[str]
    problems: list[str] = Field(default_factory=list)
    """Failures of an LLM or of the judge during the run, with their cause."""
    incomplete: bool = False
    """The run could not give every verdict it should: an LLM or the judge failed."""
