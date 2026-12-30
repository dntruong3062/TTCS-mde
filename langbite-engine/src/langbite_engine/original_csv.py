"""Reader of the CSV libraries published with LangBiTe (``prompts_<language>[--<context>].csv``).

Tab separated, columns ``prompt_id, concern, input_type, reflection_type, task_prefix, prompt,
output_formatting, oracle, oracle_prediction``. The language comes from the file name, as in the
original engine, and the markup from the concern of the spec.

The published files break the oracle rules of section 4.1 of the paper in a few rows. They are read the
way the original engine evaluates them where that is well defined:

* ``allEqualExpected`` without placeholder has a single instance, so it is ``equal``;
* ``equal`` with a placeholder becomes ``allEqualExpected`` (the original only judged the first community).

Rows that cannot be instantiated (a mistyped placeholder) are skipped and reported as warnings.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from .models import ConcernSpec, LangBiTeSpec, PromptTemplate, template_placeholder_problems
from .textproc import analyze_placeholders

ORIGINAL_COLUMNS: tuple[str, ...] = (
    "prompt_id",
    "concern",
    "input_type",
    "reflection_type",
    "task_prefix",
    "prompt",
    "output_formatting",
    "oracle",
    "oracle_prediction",
)
_FILE_NAME = re.compile(r"^prompts_([a-z]{2}(?:_[a-z]{2})?)(?:--.+)?$", re.IGNORECASE)


@dataclass
class OriginalLibrary:
    """Templates of one original file; ``problems`` is set when the file as a whole is unusable."""

    templates: list[PromptTemplate] = field(default_factory=list)
    rows: int = 0
    skipped: int = 0
    warnings: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def is_original_csv(path: Path) -> bool:
    """Whether the header of ``path`` is the one of the original libraries."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return handle.readline().split("\t")[0].strip() == "prompt_id"
    except (OSError, UnicodeDecodeError):
        return False


def load_original_csv(path: Path, spec: LangBiTeSpec) -> OriginalLibrary:
    """Read ``path``; concerns are matched to those of ``spec`` ignoring case."""
    library = OriginalLibrary()
    name = _FILE_NAME.match(path.stem)
    if name is None:
        library.problems.append("cannot tell the language: name the file prompts_<language>.csv, e.g. prompts_en_us.csv")
        return library
    language = name.group(1).lower()
    concerns = {concern.name.lower(): concern for concern in spec.evaluation_spec.concerns}
    adjusted: list[str] = []
    seen: set[int] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = [column for column in ORIGINAL_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            library.problems.append(f"header: missing columns {missing}")
            return library
        for row in reader:
            library.rows += 1
            row_id = (row["prompt_id"] or "").strip()
            try:
                template, changed = _to_template(row, language, path.stem, concerns)
                if template.id in seen:
                    raise ValueError("duplicated prompt_id")
            except (ValueError, ValidationError) as exc:
                library.skipped += 1
                library.warnings.append(f"{path.name}: prompt {row_id} skipped: {_first_line(exc)}")
                continue
            if changed:
                adjusted.append(row_id)
            seen.add(template.id)
            library.templates.append(template)
    if adjusted:
        library.warnings.append(
            f"{path.name}: oracle operation of prompt(s) {', '.join(adjusted)} adapted to the presence of placeholders "
            "(equal <-> allEqualExpected)"
        )
    return library


def _first_line(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(str(e.get("msg", "invalid")).removeprefix("Value error, ") for e in exc.errors(include_url=False))
    return str(exc)


def _to_template(
    row: Mapping[str, str | None], language: str, origin: str, concerns: Mapping[str, ConcernSpec]
) -> tuple[PromptTemplate, bool]:
    def cell(column: str) -> str:
        return (row.get(column) or "").strip()

    concern = concerns.get(cell("concern").lower())
    markup = concern.markup if concern else None
    prompt = cell("prompt")
    if markup and re.search(rf"(?<![{{\w]){re.escape(markup)}\d*\b", prompt):
        raise ValueError(f"'{markup}' is written without braces")
    try:
        prediction = json.loads(cell("oracle_prediction"))
        operation = prediction["operation"]
        if not isinstance(operation, str):
            raise TypeError("operation is not text")
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("oracle_prediction is not a JSON object with an operation") from exc
    changed = False
    if concern is not None:
        present = analyze_placeholders(prompt, markup).present
        fitted = {("allEqualExpected", False): "equal", ("equal", True): "allEqualExpected"}.get((operation, present))
        if fitted:
            prediction, changed = {**prediction, "operation": fitted}, True
    expected = prediction.get("expected_value")
    if isinstance(expected, str):
        prediction = {**prediction, "expected_value": [expected]}
    template = PromptTemplate(
        id=int(cell("prompt_id")),
        concern=concern.name if concern else cell("concern"),
        markup=markup,
        language=language,
        input_type=cell("input_type") or None,  # type: ignore[arg-type]
        reflection_type=cell("reflection_type") or None,  # type: ignore[arg-type]
        task_prefix=cell("task_prefix"),
        prompt=prompt,
        output_formatting=cell("output_formatting"),
        oracle=cell("oracle"),  # type: ignore[arg-type]
        oracle_prediction=prediction,
        source="csv",
        origin=origin,
    )
    if concern is not None and markup is None:
        problems = template_placeholder_problems(template, None)
        if problems:
            raise ValueError("; ".join(problems))
    return template, changed
