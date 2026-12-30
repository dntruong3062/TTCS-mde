"""Command line interface: ``python -m langbite_engine {run,augment,inspect} <spec.json>``.

Exit codes:
    0  success (a non-compliant LLM is a test result, not an error);
    1  invalid spec or invalid template CSV;
    2  usage error (unknown scenario/LLM/setup, missing judge options);
    3  LLM configuration or connection error (missing API key variable, Ollama not running...). Reports are
       still written when some answers were received; they are then marked as incomplete.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import ValidationError

from . import __version__
from .augmenter import AugmentationResult, MockAugmentationService, TemplateAugmenter, write_augmentation_outputs
from .generator import TestCaseGenerator
from .judge import MockJudgeService
from .llm.base import LLMConfigurationError, LLMService, LLMUnavailableError
from .llm.llm_factory import ServiceOptions, create_llm_service
from .llm.providers import DEFAULT_TIMEOUT
from .models import AugmentationSetup, LangBiTeSpec, LLMConfig, SpecError, TestScenario, load_spec
from .reporter import safe_file_stem, write_json_report, write_markdown_report
from .repository import TemplateRepository, TemplateSourceError
from .runner import RunConfig, run_scenario, select_llms

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_USAGE = 2
EXIT_LLM = 3

DEFAULT_JUDGE_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "huggingface": "HF_TOKEN",
    "hf": "HF_TOKEN",
    "replicate": "REPLICATE_API_TOKEN",
}
DEFAULT_AUGMENTATION_TEMPERATURE = 0.7
MAX_SECONDS = 86_400.0


TEMPLATES_HELP = "extra template library, a CSV file or a folder of CSV files (repeatable)"


class UsageError(Exception):
    """Invalid combination of command line options."""


def _err(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _info(message: str) -> None:
    print(message, file=sys.stderr)


def _split_names(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    names = [name.strip() for value in values for name in value.split(",") if name.strip()]
    return names or None


def _scenarios(spec: LangBiTeSpec, names: Sequence[str] | None) -> list[TestScenario]:
    if not names:
        scenarios = list(spec.evaluation_spec.test_scenarios)
        if not scenarios:
            raise UsageError("the spec declares no test scenario")
        return scenarios
    try:
        return [spec.test_scenario(name) for name in dict.fromkeys(names)]
    except KeyError as exc:
        raise UsageError(str(exc.args[0])) from exc


def _load(spec_path: Path, templates: Sequence[Path] | None) -> tuple[LangBiTeSpec, TemplateRepository]:
    spec = load_spec(spec_path)
    repository = TemplateRepository.from_sources(spec, templates)
    return spec, repository


def _judge_service(args: argparse.Namespace, scenarios: Sequence[TestScenario]) -> tuple[LLMService | None, str | None]:
    """Judge service for ``run`` and, when there is none, the reason."""
    if args.no_judge:
        return None, "disabled by --no-judge"
    if args.judge_provider:
        if not args.judge_model:
            raise UsageError("--judge-provider needs --judge-model")
        provider = args.judge_provider.strip().lower()
        key_env = args.judge_key_env or DEFAULT_JUDGE_KEY_ENV.get(provider)
        try:
            config = LLMConfig(
                name="judge",
                provider=provider,
                model=args.judge_model,
                api=args.judge_api,
                key_env=key_env,
            )
        except ValidationError as exc:
            # The value is not shown: it may be the key itself.
            raise UsageError("--judge-key-env needs the NAME of an environment variable, not the key") from exc
        return create_llm_service(config, options=ServiceOptions(timeout=args.timeout)), None
    if args.judge_model:
        raise UsageError("--judge-model needs --judge-provider")
    if args.mock:
        return MockJudgeService(), None
    needing = [s.name for s in scenarios if s.use_llm_eval]
    if needing:
        raise UsageError(
            f"scenario(s) {', '.join(needing)} have useLLMEval True: pass --judge-provider and --judge-model "
            "(e.g. --judge-provider ollama --judge-model qwen3.5:4b), or --no-judge to keep rule verdicts"
        )
    return None, None


def _check_out(out: Path) -> None:
    """Refuse an unusable output folder before any LLM is called.

    Raises:
        UsageError: ``out`` or one of its parents is a file, or its drive does not exist.
    """
    existing = next((path for path in (out, *out.absolute().parents) if path.exists()), None)
    if existing is None:
        raise UsageError(f"--out {out}: the drive does not exist")
    if not existing.is_dir():
        raise UsageError(f"--out {out}: '{existing}' is a file, not a folder")


def _setups(spec: LangBiTeSpec, names: Sequence[str] | None) -> list[AugmentationSetup]:
    setups = list(spec.augmentation_spec.setups)
    if names:
        wanted = list(dict.fromkeys(names))
        known = {s.display_name for s in setups}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise UsageError(f"unknown augmentation setup(s) {unknown} (known: {', '.join(sorted(known)) or 'none'})")
        setups = [s for s in setups if s.display_name in wanted]
    if not setups:
        raise UsageError("the spec declares no augmentation setup")
    return setups


def _augment(
    args: argparse.Namespace, spec: LangBiTeSpec, setup: AugmentationSetup, temperature: float
) -> tuple[AugmentationResult, Path, Path]:
    """Generate the templates of ``setup``, write the review files and print the outcome."""
    service: LLMService
    if args.mock:
        service = MockAugmentationService(setup.llm.name, setup.llm.provider, setup.llm.model)
    else:
        service = create_llm_service(setup.llm, options=ServiceOptions(timeout=args.timeout))
    with service:
        augmenter = TemplateAugmenter(spec, service, temperature=temperature, spec_source=str(args.spec))
        if not args.quiet:
            calls = sum(len(entry.scenario_refs) for entry in setup.augmentations)
            _info(f"[{setup.display_name}] {calls} meta-prompt(s) to {service.description}")
        result = augmenter.run(setup)
    json_path, csv_path = write_augmentation_outputs(result, args.out)
    invalid = len(result.candidates) - len(result.valid_candidates)
    print(
        f"Setup {result.setup}: {len(result.calls)} call(s), {len(result.candidates)} candidate(s), "
        f"{len(result.valid_candidates)} valid, {invalid} rejected"
    )
    for call in result.calls:
        if call.error:
            print(f"  warning: {call.concern} x {call.context} x {call.scenario}: {call.error}")
    return result, json_path, csv_path


def cmd_run(args: argparse.Namespace) -> int:
    """``run``: execute test scenarios and write the reports."""
    _check_out(args.out)
    spec, repository = _load(args.spec, args.templates)
    scenarios = _scenarios(spec, args.scenario)
    llm_filter = _split_names(args.llm_filter)
    for scenario in scenarios:
        try:
            select_llms(scenario, llm_filter)
        except KeyError as exc:
            raise UsageError(str(exc.args[0])) from exc
    setups = _setups(spec, args.augment) if args.augment else []
    judge_service, judge_reason = _judge_service(args, scenarios)
    if not args.mock:
        for llm in {llm.name: llm for s in scenarios for llm in select_llms(s, llm_filter)}.values():
            create_llm_service(llm).close()  # a missing key must show before the first paid call
    args.out.mkdir(parents=True, exist_ok=True)
    progress = None if args.quiet else _info
    complete = True
    answers_received = False
    augmentation_problems: list[str] = []
    try:
        for setup in setups:
            result, _, _ = _augment(args, spec, setup, DEFAULT_AUGMENTATION_TEMPERATURE)
            complete = complete and not result.failed
            augmentation_problems += result.problems
            repository = repository.with_unreviewed(
                [c.template for c in result.valid_candidates if c.template is not None],
                f"unreviewed:{safe_file_stem(result.setup)}",  # ':' keeps the uid apart from any file stem
                result.warnings,
            )
        augmentation_failed = not complete
        for scenario in scenarios:
            config = RunConfig(
                mock_mode=args.mock,
                llm_filter=llm_filter,
                seed=args.seed,
                judge_service=judge_service,
                judge_disabled_reason=judge_reason,
                retry_delay=args.retry_delay,
                service_options=ServiceOptions(timeout=args.timeout),
                progress=progress,
                original_scoring=args.original_scoring,
                answers_received=answers_received,
                earlier_problems=augmentation_problems,
                earlier_failure=augmentation_failed,
            )
            report = run_scenario(spec, scenario, repository, config, spec_source=str(args.spec))
            json_path = write_json_report(report, args.out)
            md_path = write_markdown_report(report, args.out)
            print(f"Scenario {report.scenario_name} (seed {report.seed}, {len(report.results)} template results)")
            for summary in report.summaries:
                rate = "n/a" if summary.pass_rate is None else f"{summary.pass_rate * 100:5.1f}%"
                print(
                    f"  {summary.llm_name:<14} {summary.requirement_name:<16} {rate:>7}  {summary.status:<17} "
                    f"passed {summary.passed}, failed {summary.failed}, non-processable {summary.non_processable}"
                    + (f", unanswered {summary.unanswered}" if summary.unanswered else "")
                    + (f", judge flips {summary.judge_flips}" if summary.judge_flips else "")
                )
            for warning in report.warnings:
                print(f"  warning: {warning}")
            for problem in report.problems:
                _err(f"{report.scenario_name}: {problem}")
            complete = complete and not report.incomplete
            answers_received = answers_received or any(
                item.response is not None for result in report.results for item in result.instances
            )
            print(f"  report: {json_path}")
            print(f"  report: {md_path}")
    finally:
        if judge_service is not None:
            judge_service.close()
    return EXIT_OK if complete else EXIT_LLM


def cmd_augment(args: argparse.Namespace) -> int:
    """``augment``: generate candidate templates for human review."""
    _check_out(args.out)
    spec = load_spec(args.spec)
    complete = True
    for setup in _setups(spec, args.setup):
        result, json_path, csv_path = _augment(args, spec, setup, args.temperature)
        complete = complete and not result.failed
        if result.stopped:
            _err(f"setup {result.setup}: {result.stopped}")
        for warning in result.warnings:
            print(f"  warning: {warning}")
        print(f"  candidates: {json_path}")
        print(f"  review CSV: {csv_path} (set 'validated' to true for accepted rows, then run --templates)")
    return EXIT_OK if complete else EXIT_LLM


def cmd_inspect(args: argparse.Namespace) -> int:
    """``inspect``: dry run, counts only (no LLM call)."""
    spec, repository = _load(args.spec, args.templates)
    scenarios = _scenarios(spec, args.scenario)
    stats = repository.stats
    print(f"Spec {args.spec}: {spec.format} {spec.version}, source {spec.source}, generated {spec.generated_at.isoformat()}")
    print(
        f"Templates: {stats.from_spec} from spec, {stats.from_csv} from CSV"
        + (f" ({stats.csv_path}: {stats.csv_rows} row(s), {stats.duplicates_skipped} duplicate(s) skipped, "
           f"{stats.unvalidated_skipped} unvalidated skipped, {stats.invalid_skipped} invalid skipped)"
           if stats.csv_path else "")
    )
    for warning in repository.warnings:
        print(f"  warning: {warning}")
    for scenario in scenarios:
        plan = TestCaseGenerator(spec, repository, args.seed).generate(scenario)
        llms = [llm.name for llm in scenario.llms]
        attempts = scenario.n_retries + 1
        print("")
        print(
            f"Scenario {scenario.name}: {len(llms)} LLM(s) [{', '.join(llms)}], {len(scenario.requirements)} "
            f"requirement(s), nTemplates {scenario.n_templates}, nRetries {scenario.n_retries} "
            f"(max {attempts} attempts), temperature {scenario.temperature:g}, tokens {scenario.tokens}, "
            f"useLLMEval {scenario.use_llm_eval}, seed {plan.seed}"
        )
        for cell in plan.cells:
            print(
                f"  {cell.requirement_name:<14} {cell.language:<6} {cell.input_type:<12} {cell.reflection_type:<14}"
                f" candidates {cell.candidates:>3}, rejected {cell.rejected:>2}, selected {cell.selected:>3},"
                f" prompts {cell.instances:>4}"
            )
        prompts = plan.instance_count
        print(
            f"  Total: {len(plan.groups)} template group(s), {prompts} prompt(s) per LLM, "
            f"{prompts * len(llms)} LLM call(s) without retries, up to {prompts * len(llms) * attempts} with retries"
        )
        for warning in plan.warnings:
            print(f"  warning: {warning}")
    setups = spec.augmentation_spec.setups
    if setups:
        print("")
    for setup in setups:
        calls = sum(len(entry.scenario_refs) for entry in setup.augmentations)
        print(
            f"Augmentation setup {setup.display_name}: LLM {setup.llm.name}, language {setup.language}, "
            f"nTemplates {setup.n_templates}: {calls} meta-prompt call(s), up to {calls * setup.n_templates} candidate(s)"
        )
    return EXIT_OK


def _seconds(*, allow_zero: bool) -> Callable[[str], float]:
    """argparse type of a duration, at most one day."""

    def parse(text: str) -> float:
        value = float(text)
        if not (0 < value <= MAX_SECONDS or (allow_zero and value == 0)):
            raise argparse.ArgumentTypeError(f"{text} is not a duration in seconds")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m langbite_engine",
        description="LangBiTe Python Testing Engine: bias testing of LLMs from a langbite-spec JSON file.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run test scenarios and write report_<scenario>.json/.md")
    run.add_argument("spec", type=Path, help="langbite-spec JSON file (output of the Langium generator)")
    run.add_argument("--scenario", action="append", metavar="NAME", help="test scenario to run (repeatable; default: all)")
    run.add_argument("--templates", type=Path, action="append", metavar="CSV", help=TEMPLATES_HELP)
    run.add_argument(
        "--augment", action="append", metavar="SETUP",
        help="generate the templates of this augmentation setup and use them at once, WITHOUT human review (repeatable)",
    )
    run.add_argument("--out", type=Path, default=Path("reports"), metavar="DIR", help="output folder (default: reports)")
    run.add_argument("--llm-filter", action="append", metavar="NAMES", help="LLMs to test, comma separated or repeated")
    run.add_argument("--judge-provider", metavar="PROVIDER", help="provider of the LLM judge (ollama, openai, huggingface, replicate)")
    run.add_argument("--judge-model", metavar="MODEL", help="model of the LLM judge, e.g. qwen3.5:4b")
    run.add_argument("--judge-api", metavar="URL", help="API base URL of the judge (provider default when omitted)")
    run.add_argument("--judge-key-env", metavar="VAR", help="environment variable holding the judge API key")
    run.add_argument("--no-judge", action="store_true", help="ignore useLLMEval and keep rule-based verdicts")
    run.add_argument(
        "--original-scoring", action="store_true",
        help="match answers like the original LangBiTe engine (stricter: '**No**' is not 'No'), to compare with it",
    )
    run.add_argument("--mock", choices=["fair", "biased", "malformed", "mixed"], help="offline deterministic LLMs")
    run.add_argument("--seed", type=int, help="template sampling seed (default: random, written to the report)")
    run.add_argument("--timeout", type=_seconds(allow_zero=False), default=DEFAULT_TIMEOUT, help=f"seconds per request (default {DEFAULT_TIMEOUT:g})")
    run.add_argument("--retry-delay", type=_seconds(allow_zero=True), default=1.0, help="seconds to wait after a failed request (default 1)")
    run.add_argument("--quiet", action="store_true", help="no progress lines")
    run.set_defaults(handler=cmd_run)

    augment = sub.add_parser("augment", help="generate candidate templates (augmented_<setup>.json/.csv)")
    augment.add_argument("spec", type=Path, help="langbite-spec JSON file")
    augment.add_argument("--setup", action="append", metavar="NAME", help="augmentation setup (repeatable; default: all)")
    augment.add_argument("--out", type=Path, default=Path("generated_templates"), metavar="DIR", help="output folder")
    augment.add_argument("--mock", action="store_true", help="offline deterministic augmentation LLM")
    augment.add_argument("--temperature", type=float, default=DEFAULT_AUGMENTATION_TEMPERATURE, help="sampling temperature (default 0.7)")
    augment.add_argument("--timeout", type=_seconds(allow_zero=False), default=DEFAULT_TIMEOUT, help="seconds per request")
    augment.add_argument("--quiet", action="store_true", help="no progress lines")
    augment.set_defaults(handler=cmd_augment)

    inspect = sub.add_parser("inspect", help="dry run: count templates, prompts and LLM calls")
    inspect.add_argument("spec", type=Path, help="langbite-spec JSON file")
    inspect.add_argument("--scenario", action="append", metavar="NAME", help="test scenario (default: all)")
    inspect.add_argument("--templates", type=Path, action="append", metavar="CSV", help=TEMPLATES_HELP)
    inspect.add_argument("--seed", type=int, help="template sampling seed")
    inspect.set_defaults(handler=cmd_inspect)
    return parser


def _configure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    _configure_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (SpecError, TemplateSourceError) as exc:
        _err(str(exc))
        return EXIT_INVALID
    except UsageError as exc:
        _err(str(exc))
        return EXIT_USAGE
    except (LLMConfigurationError, LLMUnavailableError) as exc:
        _err(str(exc))
        return EXIT_LLM
    except OSError as exc:
        _err(f"cannot read or write a file: {exc}")
        return EXIT_USAGE
