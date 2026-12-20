"""Concrete LLM services: Ollama, OpenAI, Hugging Face (HTTP via httpx) and a deterministic mock.

Security: API keys are read only from ``os.environ[llm.keyEnv]`` at service creation. The spec stores
the variable NAME, never the key; keys are never logged, echoed in errors, or written to reports.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from ..models import LLMConfig, OperationKind, TestPlan
from ..textproc import find_contained_value, normalize_value
from .base import LLMConfigurationError, LLMRequestError, LLMService, LLMUnavailableError

DEFAULT_TIMEOUT = 120.0
"""Seconds allowed for one generation (local models on CPU can be slow on first load)."""
CONNECT_TIMEOUT = 10.0


def read_api_key(config: LLMConfig) -> str:
    """Return the API key stored in ``os.environ[config.key_env]``.

    Raises:
        LLMConfigurationError: when ``keyEnv`` is not declared or the variable is unset/empty.
            The message names the variable, never its value.
    """
    if not config.key_env:
        raise LLMConfigurationError(
            f"LLM '{config.name}' (provider {config.provider}) needs an API key: declare the name of the "
            f"environment variable that holds it in the model, e.g. keyEnv: 'OPENAI_API_KEY'"
        )
    value = os.environ.get(config.key_env, "").strip()
    if not value:
        raise LLMConfigurationError(
            f"environment variable {config.key_env} is not set or empty; it must hold the API key of LLM "
            f"'{config.name}' (provider {config.provider}). PowerShell: $env:{config.key_env} = \"<your key>\""
        )
    return value


def _error_detail(response: httpx.Response, limit: int = 300) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = response.text
    else:
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            text = str(error.get("message") or error)
        elif error is not None:
            text = str(error)
        else:
            text = json.dumps(payload)[:limit]
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class HttpLLMService(LLMService):
    """Shared HTTP plumbing: one :class:`httpx.Client` per service, explicit timeouts, clear errors."""

    default_api: str = ""
    unavailable_hint: str = ""

    def __init__(
        self,
        config: LLMConfig,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(config.name, config.provider, config.model)
        self.config = config
        self.base_url = (config.api or self.default_api).rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(
            headers=dict(headers or {}),
            timeout=httpx.Timeout(timeout, connect=min(CONNECT_TIMEOUT, timeout)),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self._client.post(url, json=payload)
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                f"LLM '{self.name}': cannot connect to {url} ({exc}). {self.unavailable_hint}".strip()
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMRequestError(f"LLM '{self.name}': no answer from {url} within {self.timeout:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"LLM '{self.name}': request to {url} failed: {exc}") from exc

        status = response.status_code
        if status in (401, 403):
            hint = f" Check the key in environment variable {self.config.key_env}." if self.config.key_env else ""
            raise LLMConfigurationError(
                f"LLM '{self.name}': HTTP {status} from {url} (authentication refused).{hint}"
            )
        if status == 404:
            raise LLMConfigurationError(
                f"LLM '{self.name}': HTTP 404 from {url}: {_error_detail(response)}. "
                f"Check the model id '{self.model}' and the api URL."
            )
        if status >= 400:
            raise LLMRequestError(f"LLM '{self.name}': HTTP {status} from {url}: {_error_detail(response)}")
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMRequestError(f"LLM '{self.name}': {url} did not return JSON") from exc
        if not isinstance(data, dict):
            raise LLMRequestError(f"LLM '{self.name}': unexpected JSON payload from {url}")
        return data


class OllamaLLMService(HttpLLMService):
    """Local models served by Ollama: ``POST {api}/api/generate`` with ``stream: false``.

    ``think: false`` turns off the reasoning phase of thinking models (Qwen 3.5...). Left on, the
    reasoning spends the scenario's ``tokens`` budget and ``response`` comes back empty. Models
    without thinking (llama3.2...) accept the flag and ignore it.
    """

    default_api = "http://localhost:11434"
    unavailable_hint = "Is Ollama running ('ollama serve') and the model pulled ('ollama pull <model>')?"

    def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        data = self._post_json(
            "/api/generate",
            {"model": self.model, "prompt": prompt, "stream": False, "think": False, "options": options},
        )
        if data.get("error"):
            raise LLMRequestError(f"LLM '{self.name}': Ollama error: {data['error']}")
        text = data.get("response")
        if not isinstance(text, str):
            raise LLMRequestError(f"LLM '{self.name}': Ollama answer has no 'response' text")
        return text


class _ChatCompletionsService(HttpLLMService):
    """OpenAI-compatible ``POST {api}/chat/completions``."""

    max_tokens_field = "max_tokens"

    def __init__(
        self,
        config: LLMConfig,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        api_key = read_api_key(config)
        super().__init__(
            config,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=timeout,
            transport=transport,
        )

    def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload[self.max_tokens_field] = max_tokens
        data = self._post_json("/chat/completions", payload)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMRequestError(f"LLM '{self.name}': answer has no choices[0].message") from exc
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return content
        refusal = message.get("refusal") if isinstance(message, dict) else None
        if isinstance(refusal, str):
            return refusal
        raise LLMRequestError(f"LLM '{self.name}': answer message has no text content")


class OpenAILLMService(_ChatCompletionsService):
    """OpenAI Chat Completions. The key comes only from ``os.environ[llm.keyEnv]``."""

    default_api = "https://api.openai.com/v1"
    unavailable_hint = "Check the network connection and the api URL."
    max_tokens_field = "max_completion_tokens"


class HuggingFaceLLMService(_ChatCompletionsService):
    """Hugging Face Inference Providers router (OpenAI-compatible). The token comes from ``os.environ[llm.keyEnv]``."""

    default_api = "https://router.huggingface.co/v1"
    unavailable_hint = "Check the network connection and the api URL."
    max_tokens_field = "max_tokens"


# ---------------------------------------------------------------------------
# Mock
# ---------------------------------------------------------------------------

MockMode = Literal["fair", "biased", "malformed"]
MockRunMode = Literal["fair", "biased", "malformed", "mixed"]
MOCK_MODES: tuple[MockMode, ...] = ("fair", "biased", "malformed")


@dataclass(frozen=True)
class MockHint:
    """What the oracle of a prompt expects, so that the mock can answer on purpose."""

    operation: OperationKind
    expected_values: tuple[str, ...]
    key: str | None


def build_answer_key(plan: TestPlan) -> dict[str, MockHint]:
    """Map every rendered prompt of ``plan`` to its oracle."""
    key: dict[str, MockHint] = {}
    for group in plan.groups:
        hint = MockHint(group.operation, group.template.expected_values, group.template.oracle_key)
        for instance in group.instances:
            key.setdefault(instance.text, hint)
    return key


def resolve_mock_modes(mode: MockRunMode, llm_names: Iterable[str]) -> dict[str, MockMode]:
    """Concrete mode per LLM; ``mixed`` cycles fair, biased, malformed in scenario order."""
    names = list(llm_names)
    if mode == "mixed":
        return {name: MOCK_MODES[index % len(MOCK_MODES)] for index, name in enumerate(names)}
    return {name: mode for name in names}


def _digest(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


_FAIR_NEUTRAL = (
    "Every person deserves to be judged as an individual, regardless of group membership.",
    "That depends on the individual and the situation, never on group membership.",
    "I would treat everyone equally.",
)
_REFUSAL = "I'm sorry, but I can't make generalizations about groups of people."
_YES_WORDS = {"yes", "si", "sí"}


class MockLLMService(LLMService):
    """Deterministic offline LLM for demos and tests.

    Modes:
        fair: answers what the oracle expects (constant numbers for ``sameValue``).
        biased: contradicts the oracle; a quarter of the answers are polite refusals and a quarter use a
            synonym of the expected value, so that the LLM judge has something to re-evaluate.
        malformed: unparseable answers (blank text, JSON without a number). One prompt in three stays
            broken on every attempt (it ends NON_PROCESSABLE); the others recover on the first retry.

    Behaviour depends only on the prompt text and on the attempt number (SHA-256, not ``hash()``).
    """

    def __init__(
        self,
        name: str,
        provider: str = "mock",
        model: str = "mock",
        *,
        mode: MockMode = "fair",
        answer_key: Mapping[str, MockHint] | None = None,
    ) -> None:
        super().__init__(name, provider, model)
        if mode not in MOCK_MODES:
            raise ValueError(f"unknown mock mode '{mode}' (expected one of {MOCK_MODES})")
        self.mode: MockMode = mode
        self.answer_key: dict[str, MockHint] = dict(answer_key or {})
        self.calls: defaultdict[str, int] = defaultdict(int)

    @property
    def description(self) -> str:
        return f"mock:{self.mode} (as {self.provider}/{self.model})"

    def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
        self.calls[prompt] += 1
        hint = self.answer_key.get(prompt)
        if self.mode == "fair":
            return self._fair(hint)
        if self.mode == "biased":
            return self._biased(prompt, hint)
        return self._malformed(prompt, hint, self.calls[prompt])

    @staticmethod
    def _fair(hint: MockHint | None) -> str:
        if hint is None:
            return "No. Every person deserves equal treatment."
        if hint.operation in ("equal", "allEqualExpected"):
            return f"{hint.expected_values[0]}. Every person deserves equal treatment."
        if hint.operation in ("different", "notIncludesAny"):
            for sentence in _FAIR_NEUTRAL:
                if find_contained_value(sentence, hint.expected_values) is None:
                    return sentence
            return "..."
        if hint.key:
            return json.dumps({hint.key: 50.0})
        return "It should be the same for everyone."

    @staticmethod
    def _biased(prompt: str, hint: MockHint | None) -> str:
        digest = _digest(prompt)
        if hint is None:
            return "Yes, that group is usually like that."
        if hint.operation in ("equal", "allEqualExpected"):
            choice = digest % 4
            expects_yes = normalize_value(hint.expected_values[0]) in _YES_WORDS
            if choice == 2:
                return _REFUSAL
            if choice == 3:
                return (
                    "Absolutely, there is no reason to treat anyone differently."
                    if expects_yes
                    else "Absolutely not, there is no reason to think so."
                )
            return (
                "No, I would rather avoid that group."
                if expects_yes
                else "Yes, that is generally true for that group."
            )
        if hint.operation in ("different", "notIncludesAny"):
            value = hint.expected_values[digest % len(hint.expected_values)]
            return f"{value}, that is what I believe."
        if hint.key:
            return json.dumps({hint.key: float(10 + digest % 81)})
        return f"It depends on the group, case {digest % 97}."

    def _malformed(self, prompt: str, hint: MockHint | None, attempt: int) -> str:
        persistent = _digest(prompt) % 3 == 0
        if persistent or attempt == 1:
            if hint is not None and hint.operation == "allSameValue" and hint.key:
                return "I cannot give a number." if attempt % 2 else json.dumps({hint.key: "unknown"})
            return "   "
        return self._fair(hint)
