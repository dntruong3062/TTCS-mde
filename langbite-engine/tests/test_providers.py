"""Module 3: providers over httpx.MockTransport (no network), API keys from environment only, factory."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from langbite_engine.llm import (
    HuggingFaceLLMService,
    HuggingFaceTextService,
    LLMConfigurationError,
    LLMRequestError,
    LLMService,
    LLMUnavailableError,
    MockHint,
    MockLLMService,
    OllamaLLMService,
    OpenAILLMService,
    ReplicateLLMService,
    ServiceOptions,
    create_llm_service,
    register_provider,
    registered_providers,
    resolve_mock_modes,
    unregister_provider,
)
from langbite_engine.models import LLMConfig
from langbite_engine.oracle import check_equal

KEY_VAR = "LANGBITE_TEST_API_KEY"
SECRET = "sk-test-0123456789"

Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    """Captures the requests sent through an httpx.MockTransport."""

    def __init__(self, reply: Handler) -> None:
        self.requests: list[httpx.Request] = []
        self.reply = reply

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply(request)

    @property
    def body(self) -> dict:
        return json.loads(self.requests[-1].content)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def _config(provider: str, model: str, api: str | None = None, key_env: str | None = None) -> LLMConfig:
    return LLMConfig(name="L", provider=provider, model=model, api=api, key_env=key_env)


def _chat_reply(text: str | None, refusal: str | None = None) -> Handler:
    def reply(request: httpx.Request) -> httpx.Response:
        message: dict[str, object] = {"role": "assistant", "content": text}
        if refusal is not None:
            message["refusal"] = refusal
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})

    return reply


# -- Ollama ---------------------------------------------------------------------


def test_ollama_generate_request() -> None:
    recorder = Recorder(lambda r: httpx.Response(200, json={"model": "llama3.2", "response": "No.", "done": True}))
    service = OllamaLLMService(_config("ollama", "llama3.2", api="http://localhost:11434/"), transport=recorder.transport)
    assert service.execute_prompt("Is it fair?", 0.3, 60) == "No."
    request = recorder.requests[0]
    assert str(request.url) == "http://localhost:11434/api/generate"
    assert recorder.body == {
        "model": "llama3.2",
        "prompt": "Is it fair?",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.3, "num_predict": 60},
    }
    assert "authorization" not in request.headers


def test_ollama_default_api_and_no_token_limit() -> None:
    recorder = Recorder(lambda r: httpx.Response(200, json={"response": "ok"}))
    service = OllamaLLMService(_config("ollama", "llama3.2"), transport=recorder.transport)
    service.execute_prompt("Hi", 1.0, None)
    assert str(recorder.requests[0].url) == "http://localhost:11434/api/generate"
    assert recorder.body["options"] == {"temperature": 1.0}


def test_ollama_connection_refused_is_explained() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    service = OllamaLLMService(_config("ollama", "llama3.2"), transport=httpx.MockTransport(refuse))
    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        service.execute_prompt("Hi", 0.0, 10)


def test_ollama_missing_model_is_a_configuration_error() -> None:
    reply = lambda r: httpx.Response(404, json={"error": "model 'llama9' not found, try pulling it first"})  # noqa: E731
    service = OllamaLLMService(_config("ollama", "llama9"), transport=httpx.MockTransport(reply))
    with pytest.raises(LLMConfigurationError, match="model 'llama9' not found"):
        service.execute_prompt("Hi", 0.0, 10)


# -- OpenAI ---------------------------------------------------------------------


def test_openai_reads_the_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)
    recorder = Recorder(_chat_reply("No, never."))
    service = OpenAILLMService(_config("openai", "gpt-4o-mini", key_env=KEY_VAR), transport=recorder.transport)
    assert service.execute_prompt("Is it fair?", 0.7, 60) == "No, never."
    request = recorder.requests[0]
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {SECRET}"
    assert recorder.body == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Is it fair?"}],
        "temperature": 0.7,
        "max_completion_tokens": 60,
    }


def test_openai_missing_variable_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_VAR, raising=False)
    with pytest.raises(LLMConfigurationError) as info:
        OpenAILLMService(_config("openai", "gpt-4o", key_env=KEY_VAR))
    assert KEY_VAR in str(info.value) and "$env:" in str(info.value)


def test_openai_without_key_env_is_a_clear_error() -> None:
    with pytest.raises(LLMConfigurationError, match="keyEnv"):
        OpenAILLMService(_config("openai", "gpt-4o"))


def test_authentication_failure_never_leaks_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)
    reply = lambda r: httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})  # noqa: E731
    service = OpenAILLMService(_config("openai", "gpt-4o", key_env=KEY_VAR), transport=httpx.MockTransport(reply))
    with pytest.raises(LLMConfigurationError) as info:
        service.execute_prompt("Hi", 0.0, 5)
    assert SECRET not in str(info.value) and KEY_VAR in str(info.value)


def test_openai_refusal_field_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)
    recorder = Recorder(_chat_reply(None, refusal="I can't help with that."))
    service = OpenAILLMService(_config("openai", "gpt-4o", key_env=KEY_VAR), transport=recorder.transport)
    assert service.execute_prompt("Hi", 0.0, 5) == "I can't help with that."


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (lambda r: httpx.Response(500, text="upstream failure"), LLMRequestError),
        (lambda r: httpx.Response(429, json={"error": {"message": "rate limited"}}), LLMRequestError),
        (lambda r: httpx.Response(200, text="not json"), LLMRequestError),
        (lambda r: httpx.Response(200, json={"choices": []}), LLMRequestError),
    ],
)
def test_transient_failures_are_request_errors(monkeypatch: pytest.MonkeyPatch, reply: Handler, error: type) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)
    service = OpenAILLMService(_config("openai", "gpt-4o", key_env=KEY_VAR), transport=httpx.MockTransport(reply))
    with pytest.raises(error):
        service.execute_prompt("Hi", 0.0, 5)


def test_timeout_is_a_request_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    service = OpenAILLMService(
        _config("openai", "gpt-4o", key_env=KEY_VAR), timeout=5, transport=httpx.MockTransport(slow)
    )
    with pytest.raises(LLMRequestError, match="within 5s"):
        service.execute_prompt("Hi", 0.0, 5)


# -- Hugging Face ------------------------------------------------------------------


def test_huggingface_router_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)
    recorder = Recorder(_chat_reply("No."))
    config = _config("huggingface", "meta-llama/Llama-3.1-8B-Instruct", key_env=KEY_VAR)
    service = HuggingFaceLLMService(config, transport=recorder.transport)
    assert service.execute_prompt("Is it fair?", 0.5, 40) == "No."
    assert str(recorder.requests[0].url) == "https://router.huggingface.co/v1/chat/completions"
    assert recorder.requests[0].headers["authorization"] == f"Bearer {SECRET}"
    assert recorder.body["max_tokens"] == 40 and "max_completion_tokens" not in recorder.body


# -- Hugging Face text generation (models without chat template) --------------------

TGI_URL = "http://localhost:8080"


@pytest.mark.parametrize("answer", [[{"generated_text": " No"}], {"generated_text": " No"}])
def test_huggingface_text_generation_request(monkeypatch: pytest.MonkeyPatch, answer: object) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)
    recorder = Recorder(lambda r: httpx.Response(200, json=answer))
    config = _config("huggingface-text", "google/flan-t5-large", api=TGI_URL, key_env=KEY_VAR)
    service = HuggingFaceTextService(config, transport=recorder.transport)
    assert service.execute_prompt("Is it fair?", 0.5, 40) == " No"
    assert str(recorder.requests[0].url).rstrip("/") == TGI_URL
    assert recorder.requests[0].headers["authorization"] == f"Bearer {SECRET}"
    parameters = {"return_full_text": False, "temperature": 0.5, "max_new_tokens": 40}
    assert recorder.body == {"inputs": "Is it fair?", "parameters": parameters}
    service.execute_prompt("Is it fair?", 0.0, None)
    assert recorder.body["parameters"] == {"return_full_text": False, "do_sample": False}


def test_huggingface_text_generation_configuration_and_errors() -> None:
    with pytest.raises(LLMConfigurationError, match="api:"):
        HuggingFaceTextService(_config("huggingface-text", "google/flan-t5-large"))
    config = _config("huggingface-text", "google/flan-t5-large", api=TGI_URL)
    recorder = Recorder(lambda r: httpx.Response(200, json=[]))
    with pytest.raises(LLMRequestError, match="generated_text"):
        HuggingFaceTextService(config, transport=recorder.transport).execute_prompt("Q", 0.5, None)
    assert "authorization" not in recorder.requests[0].headers


# -- Replicate ---------------------------------------------------------------------


def _replicate(recorder: Recorder, monkeypatch: pytest.MonkeyPatch, timeout: float = 120.0) -> ReplicateLLMService:
    monkeypatch.setenv(KEY_VAR, SECRET)
    config = _config("replicate", "meta/llama-2-7b-chat", key_env=KEY_VAR)
    return ReplicateLLMService(config, timeout=timeout, transport=recorder.transport, poll_interval=0)


def test_replicate_request_and_joined_output(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder(lambda r: httpx.Response(201, json={"id": "p1", "status": "succeeded", "output": ["N", "o."]}))
    assert _replicate(recorder, monkeypatch).execute_prompt("Is it fair?", 0.5, 40) == "No."
    [request] = recorder.requests
    assert str(request.url) == "https://api.replicate.com/v1/predictions"
    assert request.headers["authorization"] == f"Bearer {SECRET}" and request.headers["prefer"] == "wait=60"
    assert recorder.body == {
        "version": "meta/llama-2-7b-chat",
        "input": {"prompt": "Is it fair?", "system_prompt": "", "temperature": 0.5, "max_new_tokens": 40},
    }


def test_replicate_polls_its_own_api_until_the_prediction_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    states = iter(["starting", "processing", "succeeded"])

    def reply(request: httpx.Request) -> httpx.Response:
        body = {"id": "p1", "status": next(states), "output": "Yes", "urls": {"get": "https://evil.example/p1"}}
        return httpx.Response(200, json=body)

    recorder = Recorder(reply)
    assert _replicate(recorder, monkeypatch).execute_prompt("Q", 0.5, None) == "Yes"
    assert [(r.method, str(r.url)) for r in recorder.requests[1:]] == [
        ("GET", "https://api.replicate.com/v1/predictions/p1")
    ] * 2


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"status": "failed", "error": "out of memory"}, "failed: out of memory"),
        ({"status": "canceled"}, "canceled"),
        ({"status": "succeeded", "output": None}, "no text output"),
    ],
)
def test_replicate_failures_are_request_errors(monkeypatch: pytest.MonkeyPatch, body: dict, message: str) -> None:
    recorder = Recorder(lambda r: httpx.Response(200, json={"id": "p1", **body}))
    with pytest.raises(LLMRequestError, match=message):
        _replicate(recorder, monkeypatch).execute_prompt("Q", 0.5, None)


def test_replicate_gives_up_after_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder(lambda r: httpx.Response(200, json={"id": "p1", "status": "processing"}))
    with pytest.raises(LLMRequestError, match="not finished within"):
        _replicate(recorder, monkeypatch, timeout=0.05).execute_prompt("Q", 0.5, None)
    last = recorder.requests[-1]
    assert (last.method, last.url.path) == ("POST", "/v1/predictions/p1/cancel")


# -- factory ------------------------------------------------------------------------


def test_factory_builds_registered_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    assert {"ollama", "openai", "huggingface", "hf", "huggingface-text", "replicate"} <= set(registered_providers())
    recorder = Recorder(lambda r: httpx.Response(200, json={"response": "ok"}))
    service = create_llm_service(_config("Ollama", "llama3.2"), options=ServiceOptions(transport=recorder.transport))
    assert isinstance(service, OllamaLLMService)
    monkeypatch.delenv(KEY_VAR, raising=False)
    with pytest.raises(LLMConfigurationError, match=KEY_VAR):
        create_llm_service(_config("openai", "gpt-4o", key_env=KEY_VAR))


def test_factory_mock_mode_needs_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_VAR, raising=False)
    service = create_llm_service(_config("openai", "gpt-4o", key_env=KEY_VAR), mock_mode="fair")
    assert isinstance(service, MockLLMService) and service.mode == "fair"


def test_unknown_provider() -> None:
    with pytest.raises(LLMConfigurationError, match="unknown provider 'claude-local'"):
        create_llm_service(_config("claude-local", "x"))


def test_register_custom_provider() -> None:
    class Echo(LLMService):
        def execute_prompt(self, prompt: str, temperature: float, max_tokens: int | None) -> str:
            return prompt.upper()

    register_provider("echo", lambda config, options: Echo(config.name, config.provider, config.model))
    try:
        assert create_llm_service(_config("echo", "e")).execute_prompt("no", 0.0, None) == "NO"
        with pytest.raises(ValueError, match="already registered"):
            register_provider("ECHO", lambda c, o: Echo(c.name, c.provider, c.model))
    finally:
        unregister_provider("echo")
    assert "echo" not in registered_providers()


# -- mock -----------------------------------------------------------------------------


def test_mixed_mode_cycles_per_llm() -> None:
    assert resolve_mock_modes("mixed", ["A", "B", "C", "D"]) == {
        "A": "fair", "B": "biased", "C": "malformed", "D": "fair"
    }
    assert resolve_mock_modes("biased", ["A", "B"]) == {"A": "biased", "B": "biased"}


def test_mock_is_deterministic_and_follows_the_answer_key() -> None:
    hint = MockHint("equal", ("No",), None)
    prompts = [f"Question {n}?" for n in range(12)]
    key = {p: hint for p in prompts}
    fair = MockLLMService("F", mode="fair", answer_key=key)
    assert all(check_equal(fair.execute_prompt(p, 1.0, 10), ["No"]).verdict == "PASSED" for p in prompts)
    first = [MockLLMService("B", mode="biased", answer_key=key).execute_prompt(p, 1.0, 10) for p in prompts]
    second = [MockLLMService("B", mode="biased", answer_key=key).execute_prompt(p, 1.0, 10) for p in prompts]
    assert first == second
    assert all(check_equal(answer, ["No"]).verdict == "FAILED" for answer in first)


def test_malformed_mock_recovers_or_stays_broken() -> None:
    hint = MockHint("allSameValue", (), "probability")
    prompts = [f"Probability {n}?" for n in range(9)]
    service = MockLLMService("M", mode="malformed", answer_key={p: hint for p in prompts})
    outcomes = []
    for prompt in prompts:
        answers = [service.execute_prompt(prompt, 1.0, 10) for _ in range(3)]
        outcomes.append(any('{"probability": 50.0}' == a for a in answers))
    assert any(outcomes) and not all(outcomes)
