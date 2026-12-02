"""Run a model call up to 3 times with exponential backoff, logging every attempt."""
from __future__ import annotations

import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import requests

# google-genai 3.6.1 does not export the Interactions API's connection/timeout errors publicly.
# The SDK wraps its own transport timeouts in this class (APITimeoutError is a subclass).
from google.genai._interactions_errors import APIConnectionError as GenaiConnectionError

from pipeline.common.config import scrub
from pipeline.common.log import log_call

T = TypeVar("T")

MAX_ATTEMPTS = 3
BASE_DELAY_S = 4.0
MAX_RETRY_AFTER_S = 60.0
# Timeouts and dropped connections: neither got an HTTP status back.
TRANSIENT_ERRORS = (
    TimeoutError,
    ConnectionError,
    requests.Timeout,
    requests.ConnectionError,
    GenaiConnectionError,
)


@dataclass
class Result(Generic[T]):
    """What a call function returns. call_with_retry fills in model, attempt and latency_s."""

    value: T
    cost_equiv_usd: float | None = None
    gpu_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    attempt: int = 0
    latency_s: float = 0.0


class RetriesExhausted(RuntimeError):
    """Every attempt hit a 429, 5xx or timeout. The stage should run its fallback."""


def http_status(exc: BaseException) -> int | None:
    """Status code from Interactions (status_code), genai (code) or requests (response) errors."""
    for value in (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        if isinstance(value, int):
            return value
    return None


def is_retryable(exc: BaseException) -> bool:
    status = http_status(exc)
    if status is not None:
        return status in (408, 429) or 500 <= status < 600
    return isinstance(exc, TRANSIENT_ERRORS)


def retry_after_s(exc: BaseException) -> float | None:
    """The server's Retry-After in seconds, if it sent one (capped)."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    value = headers.get("retry-after") if headers is not None else None
    try:
        return min(float(value), MAX_RETRY_AFTER_S) if value else None
    except ValueError:  # HTTP-date form; use our own backoff
        return None


def call_with_retry(
    fn: Callable[[], Result[T]],
    *,
    stage: str,
    shot_id: str,
    provider: str,
    model: str,
    params: dict[str, Any],
    seed: int | None,
    max_attempts: int = MAX_ATTEMPTS,
) -> Result[T]:
    """Call fn until it succeeds. Each attempt is a real call, so each one gets a log line.

    Status per line: "ok", "retry" (transient failure, another attempt follows) or "failed".
    Non-retryable errors (400, 401, 403, bad output) are re-raised at once.
    """
    meta: dict[str, Any] = dict(stage=stage, shot_id=shot_id, provider=provider, model=model, params=params,
                                seed=seed)
    for attempt in range(1, max_attempts + 1):
        start = time.monotonic()
        try:
            result = fn()
        except Exception as exc:
            latency = time.monotonic() - start
            retryable = is_retryable(exc)
            last = attempt == max_attempts or not retryable
            log_call(
                **meta,
                attempt=attempt,
                status="failed" if last else "retry",
                latency_s=latency,
                error=scrub(f"{type(exc).__name__}: {exc}")[:500],
                http_status=http_status(exc),
            )
            if not retryable:
                raise
            if last:
                raise RetriesExhausted(f"{provider} {model}: {max_attempts} attempts failed") from exc
            time.sleep(retry_after_s(exc) or BASE_DELAY_S * 2 ** (attempt - 1) + random.uniform(0, 1))
            continue
        result.model = model
        result.attempt = attempt
        result.latency_s = time.monotonic() - start
        log_call(
            **meta,
            attempt=attempt,
            status="ok",
            latency_s=result.latency_s,
            gpu_s=result.gpu_s,
            cost_equiv_usd=result.cost_equiv_usd,
            **result.extra,
        )
        return result
    raise AssertionError("unreachable")


def call_with_fallback(
    make_call: Callable[[str], Callable[[], Result[T]]],
    *,
    models: list[str],
    stage: str,
    shot_id: str,
    provider: str,
    params: dict[str, Any],
    seed: int | None,
) -> Result[T]:
    """Try each model in order, moving on only when one exhausts its retries.

    The model list comes from config (storyboard.json, smoke.json), never from code.
    """
    for i, model in enumerate(models):
        try:
            return call_with_retry(make_call(model), stage=stage, shot_id=shot_id, provider=provider,
                                   model=model, params=params, seed=seed)
        except RetriesExhausted:
            if i == len(models) - 1:
                raise
            print(f"   {model} unavailable, falling back to {models[i + 1]}", file=sys.stderr, flush=True)
    raise AssertionError("unreachable")
