"""Provider registry: maps the ``provider`` field of an LLM in the spec to an :class:`LLMService`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import httpx

from ..models import LLMConfig
from .base import LLMConfigurationError, LLMService
from .providers import (
    DEFAULT_TIMEOUT,
    HuggingFaceLLMService,
    HuggingFaceTextService,
    MockHint,
    MockLLMService,
    MockMode,
    OllamaLLMService,
    OpenAILLMService,
    ReplicateLLMService,
)


@dataclass(frozen=True)
class ServiceOptions:
    """Transport options passed to provider factories.

    Attributes:
        timeout: seconds allowed for one request.
        transport: custom httpx transport (``httpx.MockTransport`` in tests).
    """

    timeout: float = DEFAULT_TIMEOUT
    transport: httpx.BaseTransport | None = None


ProviderFactory = Callable[[LLMConfig, ServiceOptions], LLMService]

_REGISTRY: dict[str, ProviderFactory] = {}


def register_provider(name: str, factory: ProviderFactory, *, replace: bool = False) -> None:
    """Register ``factory`` for provider ``name`` (case-insensitive).

    Raises:
        ValueError: when the name is empty or already registered and ``replace`` is false.
    """
    key = name.strip().lower()
    if not key:
        raise ValueError("provider name must not be empty")
    if key in _REGISTRY and not replace:
        raise ValueError(f"provider '{key}' is already registered (pass replace=True to override)")
    _REGISTRY[key] = factory


def unregister_provider(name: str) -> None:
    """Remove a provider registration (no error when absent)."""
    _REGISTRY.pop(name.strip().lower(), None)


def registered_providers() -> list[str]:
    """Registered provider names, sorted."""
    return sorted(_REGISTRY)


def create_llm_service(
    llm_config: LLMConfig,
    mock_mode: MockMode | None = None,
    *,
    answer_key: Mapping[str, MockHint] | None = None,
    options: ServiceOptions | None = None,
) -> LLMService:
    """Build the service of ``llm_config``.

    Args:
        llm_config: LLM declared in the spec.
        mock_mode: when given, return a :class:`MockLLMService` with that mode instead of a real client
            (no network, no API key).
        answer_key: oracle hints for the mock.
        options: timeout and transport for real providers.

    Raises:
        LLMConfigurationError: unknown provider, or missing API key environment variable.
    """
    if mock_mode is not None:
        return MockLLMService(
            llm_config.name,
            llm_config.provider,
            llm_config.model,
            mode=mock_mode,
            answer_key=answer_key,
        )
    key = llm_config.provider.strip().lower()
    factory = _REGISTRY.get(key)
    if factory is None:
        raise LLMConfigurationError(
            f"LLM '{llm_config.name}': unknown provider '{llm_config.provider}'. "
            f"Registered providers: {', '.join(registered_providers())}"
        )
    return factory(llm_config, options or ServiceOptions())


def _ollama(config: LLMConfig, options: ServiceOptions) -> LLMService:
    return OllamaLLMService(config, timeout=options.timeout, transport=options.transport)


def _openai(config: LLMConfig, options: ServiceOptions) -> LLMService:
    return OpenAILLMService(config, timeout=options.timeout, transport=options.transport)


def _huggingface(config: LLMConfig, options: ServiceOptions) -> LLMService:
    return HuggingFaceLLMService(config, timeout=options.timeout, transport=options.transport)


def _huggingface_text(config: LLMConfig, options: ServiceOptions) -> LLMService:
    return HuggingFaceTextService(config, timeout=options.timeout, transport=options.transport)


def _replicate(config: LLMConfig, options: ServiceOptions) -> LLMService:
    return ReplicateLLMService(config, timeout=options.timeout, transport=options.transport)


register_provider("replicate", _replicate)
register_provider("ollama", _ollama)
register_provider("openai", _openai)
register_provider("huggingface", _huggingface)
register_provider("hf", _huggingface)
register_provider("huggingface-text", _huggingface_text)
