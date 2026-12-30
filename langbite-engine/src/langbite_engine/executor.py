"""Prompt execution with retries.

``max_attempts = nRetries + 1``: the first call plus ``nRetries`` retries. (The original engine looped
``nRetries`` times in total, so ``nRetries = 0`` sent nothing.) A call is retried when it raises
:class:`LLMRequestError` (except :class:`LLMRejectedError`) or when its answer is unparseable for the oracle (see
:func:`langbite_engine.oracle.is_parseable`). After the last attempt the instance is marked
non-processable and is later excluded from the pass-rate denominator.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from .llm.base import LLMConfigurationError, LLMError, LLMRejectedError, LLMRequestError, LLMService, LLMUnavailableError
from .models import AttemptRecord, PromptInstance, PromptResponse
from .textproc import storable

ParseCheck = Callable[[str], bool]
"""Whether a raw answer can be evaluated by the oracle."""


def not_sent(instance: PromptInstance, llm_name: str, cause: LLMError) -> PromptResponse:
    """Response of a prompt that was never sent because the service had already failed for good."""
    record = AttemptRecord(attempt=1, response=None, error=f"not sent: {cause}", parseable=False, latency_ms=0.0)
    return PromptResponse(
        instance_id=instance.instance_id, llm_name=llm_name, response=None, processable=False, attempts=[record]
    )


class PromptExecutor:
    """Sends prompt instances to an LLM service, retrying unparseable or failed answers."""

    def __init__(
        self,
        *,
        n_retries: int,
        temperature: float,
        max_tokens: int | None,
        retry_delay: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """
        Args:
            n_retries: retries after the first attempt (``nRetries`` of the test scenario).
            temperature: sampling temperature of the scenario.
            max_tokens: ``tokens`` of the scenario.
            retry_delay: seconds to wait after a failed request before retrying (not after an
                unparseable answer).
            sleep: injectable sleep function (tests).
            clock: injectable monotonic clock (tests).
        """
        if n_retries < 0:
            raise ValueError("n_retries must be >= 0")
        self.max_attempts = n_retries + 1
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retry_delay = retry_delay
        self._sleep = sleep
        self._clock = clock

    def execute(self, service: LLMService, instance: PromptInstance, is_parseable: ParseCheck) -> PromptResponse:
        """Run ``instance`` on ``service``.

        Raises:
            LLMConfigurationError: propagated, the run cannot continue with this service.
            LLMUnavailableError: propagated, the service cannot be reached.
        """
        attempts: list[AttemptRecord] = []
        last_text: str | None = None
        for attempt in range(1, self.max_attempts + 1):
            started = self._clock()
            try:
                text = storable(service.execute_prompt(instance.text, self.temperature, self.max_tokens))
            except (LLMConfigurationError, LLMUnavailableError):
                raise
            except LLMRequestError as exc:
                attempts.append(
                    AttemptRecord(
                        attempt=attempt,
                        response=None,
                        error=storable(str(exc)),
                        parseable=False,
                        latency_ms=round((self._clock() - started) * 1000, 3),
                    )
                )
                if isinstance(exc, LLMRejectedError):
                    break
                if attempt < self.max_attempts and self.retry_delay > 0:
                    self._sleep(self.retry_delay)
                continue
            parseable = is_parseable(text)
            attempts.append(
                AttemptRecord(
                    attempt=attempt,
                    response=text,
                    error=None if parseable else "unparseable response",
                    parseable=parseable,
                    latency_ms=round((self._clock() - started) * 1000, 3),
                )
            )
            last_text = text
            if parseable:
                return PromptResponse(
                    instance_id=instance.instance_id,
                    llm_name=service.name,
                    response=text,
                    processable=True,
                    attempts=attempts,
                )
        return PromptResponse(
            instance_id=instance.instance_id,
            llm_name=service.name,
            response=last_text,
            processable=False,
            attempts=attempts,
        )
