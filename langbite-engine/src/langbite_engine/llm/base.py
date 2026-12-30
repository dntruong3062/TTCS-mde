"""Abstract LLM service and the error hierarchy shared by every provider."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType


class LLMError(RuntimeError):
    """Base class of LLM failures."""


class LLMConfigurationError(LLMError):
    """The service cannot work as configured (missing API key variable, bad credentials, unknown model).

    Fatal: retrying does not help, the run stops with a clear message.
    """


class LLMUnavailableError(LLMError):
    """The service cannot be reached at all (connection refused, DNS failure). Fatal."""


class LLMRequestError(LLMError):
    """One request failed (timeout, HTTP 429/5xx, malformed payload). Counted as a failed attempt and retried."""


class LLMRejectedError(LLMRequestError):
    """The service refuses this request (HTTP 400, 413, 422...). A failed attempt, not retried: the answer would not change."""


class LLMService(ABC):
    """A text-to-text model answering one prompt at a time.

    Attributes:
        name: name of the LLM in the spec (e.g. ``Llama32``).
        provider: provider id (e.g. ``ollama``).
        model: provider model id (e.g. ``llama3.2``).
    """

    def __init__(self, name: str, provider: str, model: str) -> None:
        self.name = name
        self.provider = provider
        self.model = model

    @abstractmethod
    def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
        """Send ``prompt`` and return the generated text.

        Args:
            prompt: full prompt text.
            temperature: sampling temperature.
            max_tokens: maximum number of generated tokens (``None``: provider default).

        Raises:
            LLMConfigurationError: fatal configuration problem.
            LLMUnavailableError: the service cannot be reached.
            LLMRequestError: transient failure of this request.
        """

    @property
    def description(self) -> str:
        """``provider/model`` label used in reports."""
        return f"{self.provider}/{self.model}"

    def close(self) -> None:
        """Release network resources (no-op by default)."""

    def __enter__(self) -> LLMService:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, provider={self.provider!r}, model={self.model!r})"
