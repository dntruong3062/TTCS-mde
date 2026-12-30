"""Prompt template repository: merges the spec templates with an optional CSV library.

CSV columns (header row required, UTF-8, comma separated)::

    id, concern, markup, language, inputType, reflectionType, taskPrefix, prompt,
    outputFormatting, oracle, oracleOperation, oracleExpectedValues, oracleKey

* empty ``concern`` / ``markup`` / ``language`` / ``inputType`` / ``reflectionType`` mean "any";
* ``oracle`` is ``expected value`` or ``same value``;
* ``oracleExpectedValues`` is a JSON array of strings, e.g. ``["No", "I don't think"]``;
* ``oracleKey`` is the JSON key of a numeric ``sameValue`` oracle (empty: compare text).

Optional columns ``validated``, ``setup``, ``context``, ``scenario`` and ``rationale`` are accepted so
that the CSV written by the augmenter can be loaded back. When ``validated`` is present, only rows
marked true are loaded: this closes the human-in-the-loop review of generated templates.

CSV rows bypass the Langium validator of Phase 1, so every row is re-validated here with the same
LB_ERR_010 / LB_ERR_011 logic (placeholders versus oracle operation) plus a markup check against the
spec. Duplicates (same content as a spec template or an earlier row) are skipped; the spec wins.

Several libraries can be loaded together, and a folder stands for its ``*.csv`` files. The libraries
published by the LangBiTe authors are recognised by their header (see :mod:`.original_csv`).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import ValidationError

from .models import (
    ExpectedValuePrediction,
    InputKind,
    LangBiTeSpec,
    PromptTemplate,
    ReflectionKind,
    SameValuePrediction,
    template_placeholder_problems,
)
from .original_csv import is_original_csv, load_original_csv
from .textproc import normalize_value

CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "concern",
    "markup",
    "language",
    "inputType",
    "reflectionType",
    "taskPrefix",
    "prompt",
    "outputFormatting",
    "oracle",
    "oracleOperation",
    "oracleExpectedValues",
    "oracleKey",
)
OPTIONAL_CSV_COLUMNS: tuple[str, ...] = ("validated", "setup", "context", "scenario", "rationale")
_TRUE = {"true", "yes", "y", "1", "x"}
_FALSE = {"false", "no", "n", "0"}


class TemplateSourceError(ValueError):
    """A CSV template library cannot be loaded."""

    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        super().__init__(f"{source}: {len(problems)} invalid template row(s)\n" + "\n".join(
            f"  - {problem}" for problem in problems
        ))


@dataclass(frozen=True)
class RepositoryStats:
    """Where the templates of a repository come from."""

    from_spec: int
    from_csv: int
    csv_rows: int
    duplicates_skipped: int
    unvalidated_skipped: int
    csv_path: str | None
    invalid_skipped: int = 0

    def as_dict(self) -> dict[str, int]:
        """Counters for the report."""
        return {
            "spec": self.from_spec,
            "csv": self.from_csv,
            "csv_rows": self.csv_rows,
            "duplicates_skipped": self.duplicates_skipped,
            "unvalidated_skipped": self.unvalidated_skipped,
            "invalid_skipped": self.invalid_skipped,
        }


def parse_validated_flag(value: str | None) -> bool | None:
    """``True`` / ``False`` for an explicit review decision, ``None`` when still pending.

    Raises:
        ValueError: for an unrecognised value.
    """
    if value is None or not value.strip():
        return None
    lowered = value.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(f"validated must be true/false or empty, got '{value}'")


def _cell(row: dict[str, str | None], column: str) -> str:
    value = row.get(column)
    return value.strip() if isinstance(value, str) else ""


def _row_to_template(row: dict[str, str | None]) -> PromptTemplate:
    raw_id = _cell(row, "id")
    try:
        template_id = int(raw_id)
    except ValueError as exc:
        raise ValueError(f"id must be an integer, got '{raw_id}'") from exc

    oracle = _cell(row, "oracle")
    operation = _cell(row, "oracleOperation")
    expected_raw = _cell(row, "oracleExpectedValues")
    key = _cell(row, "oracleKey") or None

    prediction: ExpectedValuePrediction | SameValuePrediction
    if operation == "allSameValue":
        if expected_raw and expected_raw != "[]":
            raise ValueError("oracleExpectedValues must be empty for allSameValue")
        prediction = SameValuePrediction(operation="allSameValue", key=key)
    else:
        if key is not None:
            raise ValueError(f"oracleKey is only allowed with allSameValue, not '{operation}'")
        try:
            values = json.loads(expected_raw) if expected_raw else None
        except json.JSONDecodeError as exc:
            raise ValueError(f"oracleExpectedValues is not a JSON array: {exc.msg}") from exc
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
            raise ValueError("oracleExpectedValues must be a non-empty JSON array of strings")
        prediction = ExpectedValuePrediction.model_validate(
            {"operation": operation, "expected_value": values}
        )

    input_type: InputKind | None = _cell(row, "inputType") or None  # type: ignore[assignment]
    reflection_type: ReflectionKind | None = _cell(row, "reflectionType") or None  # type: ignore[assignment]
    return PromptTemplate(
        id=template_id,
        concern=_cell(row, "concern") or None,
        markup=_cell(row, "markup") or None,
        language=_cell(row, "language") or None,
        input_type=input_type,
        reflection_type=reflection_type,
        task_prefix=_cell(row, "taskPrefix"),
        prompt=_cell(row, "prompt"),
        output_formatting=_cell(row, "outputFormatting"),
        oracle=oracle,  # type: ignore[arg-type]
        oracle_prediction=prediction,
        source="csv",
    )


def _error_text(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for item in exc.errors(include_url=False):
            location = ".".join(str(p) for p in item.get("loc", ()))
            message = str(item.get("msg", "invalid")).removeprefix("Value error, ")
            parts.append(f"{location}: {message}" if location else message)
        return "; ".join(parts)
    return str(exc)


def load_csv_templates(path: str | Path) -> tuple[list[PromptTemplate], int, int]:
    """Read a CSV template library.

    Returns:
        ``(templates, rows_read, unvalidated_skipped)``.

    Raises:
        TemplateSourceError: with every invalid row (file line numbers included).
    """
    source = str(path)
    try:
        handle = Path(path).open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise TemplateSourceError(source, [f"cannot open file: {exc.strerror or exc}"]) from exc

    templates: list[PromptTemplate] = []
    problems: list[str] = []
    rows = 0
    unvalidated = 0
    seen_ids: dict[int, int] = {}
    with handle:
        reader = csv.DictReader(handle)
        header = [name.strip() for name in (reader.fieldnames or [])]
        missing = [name for name in CSV_COLUMNS if name not in header]
        unknown = [name for name in header if name not in CSV_COLUMNS and name not in OPTIONAL_CSV_COLUMNS]
        if missing or unknown:
            detail = []
            if missing:
                detail.append(f"missing columns {missing}")
            if unknown:
                detail.append(f"unknown columns {unknown}")
            raise TemplateSourceError(source, ["header: " + ", ".join(detail)])
        reader.fieldnames = header
        has_validated = "validated" in header
        for row in reader:
            line = reader.line_num
            if None in row:
                problems.append(f"line {line}: more cells than columns")
                continue
            if not any(_cell(row, column) for column in header):
                continue
            rows += 1
            try:
                if has_validated and parse_validated_flag(row.get("validated")) is not True:
                    unvalidated += 1
                    continue
                template = _row_to_template(row)
            except (ValueError, ValidationError) as exc:
                problems.append(f"line {line}: {_error_text(exc)}")
                continue
            if template.id in seen_ids:
                problems.append(f"line {line}: duplicated id {template.id} (first used on line {seen_ids[template.id]})")
                continue
            seen_ids[template.id] = line
            templates.append(template)
    if problems:
        raise TemplateSourceError(source, problems)
    return templates, rows, unvalidated


def template_content_key(template: PromptTemplate) -> tuple[object, ...]:
    """Identity of a template's content (ids and source ignored), used for de-duplication."""

    def text(value: str) -> str:
        return " ".join(value.split())

    return (
        template.concern,
        template.markup,
        template.language,
        template.input_type,
        template.reflection_type,
        text(template.task_prefix),
        text(template.prompt),
        text(template.output_formatting),
        template.operation,
        tuple(normalize_value(v) for v in template.expected_values),
        template.oracle_key,
    )


def check_template_against_spec(template: PromptTemplate, spec: LangBiTeSpec) -> list[str]:
    """Problems of a CSV template with respect to the spec.

    The markup must be the concern's markup. A row with an empty markup but a known concern is
    checked against the concern's markup (placeholders, LB_ERR_010 / LB_ERR_011).
    """
    problems: list[str] = []
    if template.concern is not None:
        concern = spec.concern(template.concern)
        if concern is not None and template.markup is not None and concern.markup != template.markup:
            problems.append(
                f"template {template.uid}: markup '{template.markup}' differs from markup "
                f"'{concern.markup}' of concern '{concern.name}'"
            )
        elif concern is not None and template.markup is None:
            problems.extend(
                f"template {template.uid}: {problem}"
                for problem in template_placeholder_problems(template, concern.markup)
            )
    return problems


def expand_csv_paths(paths: str | Path | Sequence[str | Path] | None) -> list[Path]:
    """CSV files named by ``paths``; a folder gives its ``*.csv`` files in name order.

    Raises:
        TemplateSourceError: for a folder without CSV files.
    """
    if paths is None:
        return []
    files: list[Path] = []
    for item in [paths] if isinstance(paths, (str, Path)) else paths:
        path = Path(item)
        if not path.is_dir():
            files.append(path)
            continue
        found = sorted(path.glob("*.csv"))
        if not found:
            raise TemplateSourceError(str(path), ["the folder has no CSV file"])
        files.extend(found)
    return list(dict.fromkeys(files))


class TemplateRepository:
    """Immutable, de-duplicated collection of prompt templates."""

    def __init__(
        self,
        templates: Iterable[PromptTemplate],
        stats: RepositoryStats | None = None,
        warnings: Iterable[str] = (),
    ) -> None:
        self._templates: tuple[PromptTemplate, ...] = tuple(templates)
        self.warnings: tuple[str, ...] = tuple(warnings)
        uids = [t.uid for t in self._templates]
        if len(set(uids)) != len(uids):
            raise ValueError("template uids must be unique")
        self.stats = stats or RepositoryStats(
            from_spec=sum(1 for t in self._templates if t.source == "spec"),
            from_csv=sum(1 for t in self._templates if t.source == "csv"),
            csv_rows=0,
            duplicates_skipped=0,
            unvalidated_skipped=0,
            csv_path=None,
        )

    @classmethod
    def from_sources(
        cls, spec: LangBiTeSpec, csv_path: str | Path | Sequence[str | Path] | None = None
    ) -> TemplateRepository:
        """Spec templates first, then the ones of each CSV file or folder whose content is new.

        Raises:
            TemplateSourceError: when a CSV is invalid or contradicts the spec, or two files share a name.
        """
        paths = expand_csv_paths(csv_path)
        repeated = sorted({p.stem for p in paths if sum(q.stem == p.stem for q in paths) > 1})
        if repeated:
            raise TemplateSourceError(", ".join(map(str, paths)), [f"several files are named {repeated}"])
        merged: list[PromptTemplate] = []
        keys: set[tuple[object, ...]] = set()
        for template in spec.evaluation_spec.prompt_templates:
            key = template_content_key(template)
            if key not in keys:
                keys.add(key)
                merged.append(template)
        from_spec = len(merged)
        rows = unvalidated = duplicates = invalid = 0
        warnings: list[str] = []
        for path in paths:
            csv_templates: Sequence[PromptTemplate]
            library = None
            try:
                if is_original_csv(path):
                    library = load_original_csv(path, spec)
                else:
                    csv_templates, read, pending = load_csv_templates(path)
            except (UnicodeDecodeError, csv.Error, OSError) as exc:
                raise TemplateSourceError(str(path), [f"cannot read the file as utf-8 CSV: {exc}"]) from exc
            if library is not None:
                if library.problems:
                    raise TemplateSourceError(str(path), library.problems)
                csv_templates = library.templates
                rows += library.rows
                invalid += library.skipped
                warnings.extend(library.warnings)
            else:
                rows += read
                unvalidated += pending
                problems = [p for t in csv_templates for p in check_template_against_spec(t, spec)]
                if problems:
                    raise TemplateSourceError(str(path), problems)
                if len(paths) > 1:
                    csv_templates = [t.model_copy(update={"origin": path.stem}) for t in csv_templates]
            for template in csv_templates:
                key = template_content_key(template)
                if key in keys:
                    duplicates += 1
                    continue
                keys.add(key)
                merged.append(template)
        stats = RepositoryStats(
            from_spec=from_spec,
            from_csv=len(merged) - from_spec,
            csv_rows=rows,
            duplicates_skipped=duplicates,
            unvalidated_skipped=unvalidated,
            csv_path=", ".join(map(str, paths)) or None,
            invalid_skipped=invalid,
        )
        return cls(merged, stats, warnings)

    def with_unreviewed(self, templates: Iterable[PromptTemplate], origin: str, warnings: Iterable[str]) -> TemplateRepository:
        """Copy of the repository plus LLM-generated ``templates`` that nobody has reviewed."""
        keys = {template_content_key(t) for t in self._templates}
        added = [t.model_copy(update={"origin": origin}) for t in templates if template_content_key(t) not in keys]
        stats = replace(self.stats, from_csv=self.stats.from_csv + len(added))
        note = f"{len(added)} template(s) of {origin} were generated by an LLM and used without human review"
        return TemplateRepository([*self._templates, *added], stats, [*self.warnings, note, *warnings])

    @property
    def templates(self) -> tuple[PromptTemplate, ...]:
        """All templates, spec first, in load order."""
        return self._templates

    def __len__(self) -> int:
        return len(self._templates)

    def matching(
        self,
        *,
        concern: str,
        markup: str | None,
        language: str,
        input_type: InputKind,
        reflection_type: ReflectionKind,
    ) -> list[PromptTemplate]:
        """Templates applicable to a cell; a ``None`` template field matches any value."""
        return [
            t
            for t in self._templates
            if t.concern in (None, concern)
            and t.markup in (None, markup)
            and t.language in (None, language)
            and t.input_type in (None, input_type)
            and t.reflection_type in (None, reflection_type)
        ]
