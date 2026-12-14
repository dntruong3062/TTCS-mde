"""LLM services: abstract interface, HTTP providers, deterministic mock and the provider registry."""

from .base import LLMConfigurationError, LLMError, LLMRequestError, LLMService, LLMUnavailableError
from .llm_factory import (
    ServiceOptions,
    create_llm_service,
    register_provider,
    registered_providers,
    unregister_provider,
)
from .providers import (
    HuggingFaceLLMService,
    MockHint,
    MockLLMService,
    MockMode,
    MockRunMode,
    OllamaLLMService,
    OpenAILLMService,
    build_answer_key,
    read_api_key,
    resolve_mock_modes,
)

__all__ = [
    "HuggingFaceLLMService",
    "LLMConfigurationError",
    "LLMError",
    "LLMRequestError",
    "LLMService",
    "LLMUnavailableError",
    "MockHint",
    "MockLLMService",
    "MockMode",
    "MockRunMode",
    "OllamaLLMService",
    "OpenAILLMService",
    "ServiceOptions",
    "build_answer_key",
    "create_llm_service",
    "read_api_key",
    "register_provider",
    "registered_providers",
    "resolve_mock_modes",
    "unregister_provider",
]
