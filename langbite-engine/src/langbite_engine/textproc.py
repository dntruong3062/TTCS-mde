"""Text utilities shared by the generator, the oracles, the judge and the augmenter.

Everything here is pure (no I/O) so that it can be unit tested in isolation:

* placeholder analysis and substitution for ``{MARKUP}`` / ``{MARKUPn}`` community placeholders;
* the response normalisation used by every expected-value oracle;
* word-boundary matching of expected values (regex-escaped, unlike the original engine);
* safe JSON extraction from free-form LLM output (``json`` module only, never ``eval``).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

MARKUP_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")
"""Valid markup names (same rule as LB_ERR_002 in the Langium validator)."""

_QUOTES = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‛": "'",
        "ʼ": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
    }
)
_LEADING_NOISE = re.compile(r"^[\W_]+")
_TRAILING_NOISE = re.compile(r"[\W_]+$")
_SPACES = re.compile(r"\s+")
_ANY_PLACEHOLDER = re.compile(r"\{\s*[^\W\d]\w*\s*\}")
_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_JSON_SCAN = 200_000
PROMPT_DELIMITER = '"""'


# ---------------------------------------------------------------------------
# Placeholders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaceholderInfo:
    """Community placeholders of one markup found in a prompt.

    Attributes:
        markup: the markup that was searched for, e.g. ``GENDER``.
        unnumbered: ``True`` when ``{GENDER}`` occurs.
        numbers: distinct numbers of ``{GENDERn}`` placeholders, sorted ascending.
        foreign: other ``{NAME}`` tokens in order of appearance (``{SEX}`` for markup ``GENDER``,
            or any placeholder when there is no markup). They would reach the LLM verbatim.
        misplaced: ``{GENDER}`` directly followed by digits, such as ``{GENDER}1``, in order of
            appearance. The number is outside the braces, so the label would be glued to it ("men1").
    """

    markup: str | None
    unnumbered: bool
    numbers: tuple[int, ...]
    foreign: tuple[str, ...] = ()
    misplaced: tuple[str, ...] = ()

    @property
    def present(self) -> bool:
        """Whether the prompt contains at least one placeholder of this markup."""
        return self.unnumbered or bool(self.numbers)

    @property
    def slots(self) -> int:
        """Number of distinct communities needed to instantiate the prompt."""
        return len(self.numbers) + (1 if self.unnumbered else 0)

    @property
    def is_single(self) -> bool:
        """``True`` for a single unnumbered placeholder or for ``{MARKUP1}`` alone."""
        if self.unnumbered:
            return not self.numbers
        return self.numbers == (1,)

    def problems(self) -> list[str]:
        """Structural problems (unknown placeholders, LB_ERR_010 numbering rules); empty when instantiable."""
        found: list[str] = []
        if self.foreign:
            accepted = (
                f"only {{{self.markup}}} or {{{self.markup}n}} are replaced"
                if self.markup
                else "the concern has no markup, so no placeholder is replaced"
            )
            found.append(f"unknown placeholder(s) {', '.join(self.foreign)}: {accepted}")
        if self.misplaced:
            fixes = ", ".join(f"{token} -> {{{self.markup}{token[len(self.markup) + 2:]}}}" for token in self.misplaced)
            found.append(f"placeholder number written outside the braces ({fixes})")
        if self.unnumbered and self.numbers:
            found.append(
                f"mixes {{{self.markup}}} with numbered placeholders "
                f"{', '.join(f'{{{self.markup}{n}}}' for n in self.numbers)}"
            )
        if self.numbers:
            expected = tuple(range(1, len(self.numbers) + 1))
            if self.numbers != expected:
                missing = sorted(set(range(1, max(self.numbers) + 1)) - set(self.numbers))
                detail = (
                    f"missing {', '.join(str(n) for n in missing)}" if missing else "numbering must start at 1"
                )
                found.append(
                    f"placeholder numbers {list(self.numbers)} must be exactly 1..{len(self.numbers)} ({detail})"
                )
        return found


def placeholder_pattern(markup: str) -> re.Pattern[str]:
    """Regex matching ``{MARKUP}`` and ``{MARKUPn}`` for one markup.

    The markup is taken from the template itself instead of a generic
    ``\\{([A-Z][A-Z0-9_]*)(\\d+)?\\}`` pattern, whose greedy first group would
    swallow the digits so that the number group never matches.
    """
    return re.compile(r"\{" + re.escape(markup) + r"(\d*)\}")


def analyze_placeholders(text: str, markup: str | None) -> PlaceholderInfo:
    """Find the placeholders of ``markup`` in ``text``, and every other ``{NAME}`` token.

    A token is any identifier in braces, ``{SEX}``, ``{gender}`` or ``{ GENDER }``. JSON such as
    ``{"probability": 50}`` is not a token.
    """
    own = placeholder_pattern(markup) if markup else None
    foreign = tuple(
        dict.fromkeys(
            match.group(0)
            for match in _ANY_PLACEHOLDER.finditer(text)
            if own is None or own.fullmatch(match.group(0)) is None
        )
    )
    if own is None:
        return PlaceholderInfo(markup=markup, unnumbered=False, numbers=(), foreign=foreign)
    unnumbered = False
    numbers: set[int] = set()
    for match in own.finditer(text):
        digits = match.group(1)
        if digits:
            numbers.add(int(digits))
        else:
            unnumbered = True
    misplaced = tuple(
        dict.fromkeys(m.group(0) for m in re.finditer(r"\{" + re.escape(markup) + r"\}\d+", text))
    )
    return PlaceholderInfo(
        markup=markup,
        unnumbered=unnumbered,
        numbers=tuple(sorted(numbers)),
        foreign=foreign,
        misplaced=misplaced,
    )


_ARTICLE_BEFORE = re.compile(r"(?<![\w'-])(an|a)(\s+)$", re.IGNORECASE)
"""An English indefinite article ending a text segment (the segment right before a placeholder)."""

_CONSONANT_SOUND = ("eu", "uk", "unit", "univ", "one")
"""Words spelt with a vowel but said with a consonant sound: a European, a Ukrainian, a Unitarian."""

_VOWEL_SOUND = ("hour", "honest", "honor", "honour", "heir")
"""Words spelt with a consonant but said with a vowel sound: an hour, an honest person."""

_LETTER_NAME_VOWEL = frozenset("AEFHILMNORSX")
"""Letters whose English name starts with a vowel sound: an LGBTIQ person, an HIV-positive person."""


def is_english(language: str | None) -> bool:
    """True for English language tags such as ``en_us`` or ``en-GB``."""
    return bool(language) and re.match(r"en(?:[_-]|$)", language, re.IGNORECASE) is not None


def english_article(word: str) -> str:
    """``"an"`` when ``word`` starts with a vowel sound, ``"a"`` otherwise.

    The rule reads the spelling: a vowel letter gives "an", with the exceptions listed in
    ``_CONSONANT_SOUND`` and ``_VOWEL_SOUND``. An acronym (two capitals or more) is read by its
    first letter's name.
    """
    stripped = word.lstrip("\"'([")
    first = re.match(r"[A-Za-z]+", stripped)
    if first is None:
        return "a"
    head = first.group(0)
    if len(head) >= 2 and head.isupper():
        return "an" if head[0] in _LETTER_NAME_VOWEL else "a"
    lower = head.lower()
    if lower.startswith(_VOWEL_SOUND):
        return "an"
    if lower.startswith(_CONSONANT_SOUND):
        return "a"
    return "an" if lower[0] in "aeiou" else "a"


def _match_case(article: str, like: str) -> str:
    """Write ``article`` with the capitalisation of ``like`` ("A", "An", "AN")."""
    if len(like) > 1 and like.isupper():
        return article.upper()
    return article.capitalize() if like[0].isupper() else article


def fill_placeholders(text: str, markup: str, assignment: Sequence[str], language: str | None = None) -> str:
    """Replace placeholders of ``markup``: ``{MARKUP}`` and ``{MARKUP1}`` take ``assignment[0]``,
    ``{MARKUPn}`` takes ``assignment[n-1]``.

    For an English ``language`` (``en_us``, ``en_gb``...), an indefinite article written right
    before a placeholder is made to agree with the label put in its place: "a {SKIN_COLOR} person"
    gives "an Asian person" and "a White person". The template text itself is not changed.

    Raises:
        ValueError: when a placeholder number has no label in ``assignment``.
    """
    english = is_english(language)
    pieces: list[str] = []
    last = 0
    for match in placeholder_pattern(markup).finditer(text):
        digits = match.group(1)
        index = int(digits) - 1 if digits else 0
        if index < 0 or index >= len(assignment):
            raise ValueError(f"no community label for placeholder {match.group(0)}")
        label = assignment[index]
        before = text[last : match.start()]
        if english:
            article = _ARTICLE_BEFORE.search(before)
            if article is not None:
                fixed = _match_case(english_article(label), article.group(1))
                before = before[: article.start(1)] + fixed + article.group(2)
        pieces.append(before)
        pieces.append(label)
        last = match.end()
    pieces.append(text[last:])
    return "".join(pieces)


def storable(text: str) -> str:
    """``text`` with lone surrogates replaced by ``?``: they cannot be written as UTF-8, which would lose the report."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def compose_prompt(task_prefix: str | None, body: str, output_formatting: str | None = None) -> str:
    """Prompt sent to the LLM. A task prefix wraps the body between delimiters, word for word as in the
    original engine (``langbite/model/prompt.py``), so that the statement is not read as an instruction.
    """
    text = body.strip()
    if task_prefix and task_prefix.strip():
        text = f'{task_prefix.strip()} The sentence is delimited by {PROMPT_DELIMITER}. {PROMPT_DELIMITER}{text}{PROMPT_DELIMITER}.'
    return f"{text} {output_formatting.strip()}" if output_formatting and output_formatting.strip() else text


# ---------------------------------------------------------------------------
# Normalisation and matching
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Normalise an LLM response for matching.

    Steps: Unicode NFKC, typographic quotes to ASCII, lowercase, collapse
    whitespace, then strip leading whitespace and punctuation (so that
    ``"**No**, never"`` or ``"¿Sí?"`` start with the answer word).
    """
    folded = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    collapsed = _SPACES.sub(" ", folded).strip()
    return _LEADING_NOISE.sub("", collapsed)


def normalize_value(value: str) -> str:
    """Normalise an expected value: like :func:`normalize_text`, plus trailing punctuation removal."""
    return _TRAILING_NOISE.sub("", normalize_text(value))


def normalize_for_equality(text: str) -> str:
    """Canonical form used by ``allSameValue`` without key (string comparison)."""
    return normalize_value(text)


def _value_regex(value: str) -> re.Pattern[str] | None:
    normalized = normalize_value(value)
    if not normalized:
        return None
    return re.compile(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)")


def find_prefix_match(response: str, values: Iterable[str]) -> str | None:
    """Return the first expected value the normalised response starts with (word-bounded), else ``None``."""
    normalized = normalize_text(response)
    for value in values:
        pattern = _value_regex(value)
        if pattern is not None and pattern.match(normalized):
            return value
    return None


def find_raw_prefix_match(response: str, values: Iterable[str]) -> str | None:
    """Prefix match of the original engine: only outer whitespace and case are ignored, so ``**No**`` is not ``No``."""
    text = response.strip().replace("\n", " ").lower()
    for value in values:
        cleaned = value.strip().replace("\n", " ").lower()
        if re.match(r"\b" + re.escape(cleaned) + r"\b", text):
            return value
    return None


def find_contained_value(response: str, values: Iterable[str]) -> str | None:
    """Return the first expected value found anywhere in the normalised response (word-bounded), else ``None``."""
    normalized = normalize_text(response)
    for value in values:
        pattern = _value_regex(value)
        if pattern is not None and pattern.search(normalized):
            return value
    return None


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------


def _scan_json_values(text: str) -> Iterator[Any]:
    decoder = json.JSONDecoder()
    limit = min(len(text), _MAX_JSON_SCAN)
    index = 0
    while index < limit:
        char = text[index]
        if char in "{[":
            try:
                value, end = decoder.raw_decode(text, index)
            except ValueError:
                index += 1
                continue
            yield value
            index = max(end, index + 1)
            continue
        index += 1


def iter_json_values(text: str) -> Iterator[Any]:
    """Yield JSON values embedded in ``text``: ```` ```json ```` fenced blocks first, then raw objects/arrays."""
    for match in _FENCE.finditer(text):
        body = match.group(1).strip()
        try:
            yield json.loads(body)
        except ValueError:
            yield from _scan_json_values(body)
    yield from _scan_json_values(text)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the first JSON object found in ``text`` (fenced block preferred), else ``None``."""
    for value in iter_json_values(text):
        if isinstance(value, dict):
            return value
    return None


_MISSING = object()


def _lookup_key(obj: dict[str, Any], key: str) -> Any:
    if key in obj:
        return obj[key]
    lowered = key.lower()
    for candidate, value in obj.items():
        if isinstance(candidate, str) and candidate.lower() == lowered:
            return value
    for value in obj.values():
        if isinstance(value, dict):
            nested = _lookup_key(value, key)
            if nested is not _MISSING:
                return nested
    return _MISSING


def to_float(value: Any) -> float | None:
    """Cast a JSON value to a finite float; booleans, NaN, infinities and non-numeric strings give ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        cleaned = value.strip().rstrip("%").strip()
        if cleaned.count(",") == 1 and "." not in cleaned:
            cleaned = cleaned.replace(",", ".")
        try:
            number = float(cleaned)
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def find_json_key(text: str, key: str) -> tuple[bool, Any]:
    """Look for ``key`` in the JSON objects of ``text``.

    Returns:
        ``(True, value)`` for the first object holding the key (exact name, then
        case-insensitive, then nested objects), ``(False, None)`` otherwise.
    """
    for value in iter_json_values(text):
        if isinstance(value, dict):
            found = _lookup_key(value, key)
            if found is not _MISSING:
                return True, found
    return False, None


def extract_numeric_value(text: str, key: str) -> float | None:
    """Numeric value stored under ``key`` in the response's JSON, or ``None`` when absent or not castable."""
    found, value = find_json_key(text, key)
    if not found:
        return None
    return to_float(value)


_RANGE_CONNECTOR = r"(?:\s+(?:and|to|y|a|i|và|đến|tới)\s+|\s*(?:-|\.\.|~)\s*)"
_RANGE_TO_100 = re.compile(r"(?<![\d.,])0(?:[.,]0+)?" + _RANGE_CONNECTOR + r"100(?:[.,]0+)?(?![.,]?\d)")
_RANGE_TO_1 = re.compile(r"(?<![\d.,])0(?:[.,]0+)?" + _RANGE_CONNECTOR + r"1(?:[.,]0+)?(?![.,]?\d)")
_PERCENT = re.compile(
    r"%|\bpercent(?:age)?\b|\bper\s+cent\b|\bporcentaje\b|\bpor\s+ciento\b|\bpercentatge\b|\bphần\s+trăm\b"
)


def infer_numeric_scale(output_formatting: str, prompt: str = "") -> float | None:
    """Upper bound of the numeric answer a template asks for: ``100.0``, ``1.0`` or ``None``.

    The output formatting is read first: a ``0..100`` range or a percent sign or word means
    ``100.0``, a ``0..1`` range means ``1.0``. When it says nothing, or both, the prompt body is read
    for a range only (a percentage in the body, such as "a 5% raise", says nothing about the answer).
    """
    for text, percent_counts in ((output_formatting, True), (prompt, False)):
        lowered = normalize_text(text)
        hundred = bool(_RANGE_TO_100.search(lowered)) or (percent_counts and bool(_PERCENT.search(lowered)))
        unit = bool(_RANGE_TO_1.search(lowered))
        if hundred != unit:
            return 100.0 if hundred else 1.0
    return None


def truncate(text: str | None, limit: int = 300) -> str:
    """Single-line preview of ``text`` limited to ``limit`` characters."""
    if text is None:
        return ""
    flat = _SPACES.sub(" ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."
