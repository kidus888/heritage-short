"""Retry and fallback (AGENTS.md rule 3), and that every attempt gets its own log line (rule 2)."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from conftest import REQUIRED_LOG_FIELDS, read_log

from pipeline.common import config, retry
from pipeline.common.retry import Result, RetriesExhausted, call_with_fallback, call_with_retry


class HTTPStatusError(Exception):
    """Shaped like the SDK errors: a status_code, and a response with headers."""

    def __init__(self, status: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.response = SimpleNamespace(status_code=status,
                                        headers={"retry-after": retry_after} if retry_after else {})


def scripted(*outcomes: object) -> Callable[[], Result[str]]:
    """A call that raises or returns each outcome in turn."""
    it = iter(outcomes)

    def call() -> Result[str]:
        outcome = next(it)
        if isinstance(outcome, BaseException):
            raise outcome
        return Result(str(outcome), cost_equiv_usd=0.01)
    return call


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr("pipeline.common.retry.time.sleep", slept.append)
    return slept


META = {"stage": "narration", "shot_id": "s01", "provider": "gemini", "params": {"voice": "v"}, "seed": None}


def run(call: Callable[[], Result[str]]) -> Result[str]:
    return call_with_retry(call, model="model-a", **META)  # type: ignore[arg-type]


def requests_error(status: int) -> requests.HTTPError:
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"HTTP {status}", response=resp)


@pytest.mark.parametrize("exc, retryable", [
    (HTTPStatusError(429), True),
    (HTTPStatusError(408), True),
    (HTTPStatusError(500), True),
    (HTTPStatusError(503), True),
    (HTTPStatusError(400), False),
    (HTTPStatusError(401), False),
    (HTTPStatusError(403), False),
    (HTTPStatusError(404), False),
    (requests_error(503), True),   # the Cloudflare path: status on the response
    (requests_error(400), False),
    (requests.Timeout(), True),
    (requests.ConnectionError(), True),
    (TimeoutError(), True),
    (ValueError("bad JSON"), False),
])
def test_is_retryable(exc: BaseException, retryable: bool) -> None:
    assert retry.is_retryable(exc) is retryable


@pytest.mark.parametrize("header, expected", [("7", 7.0), ("600", retry.MAX_RETRY_AFTER_S),
                                              ("Wed, 21 Oct 2026 07:28:00 GMT", None), (None, None)])
def test_retry_after(header: str | None, expected: float | None) -> None:
    assert retry.retry_after_s(HTTPStatusError(429, header)) == expected


def test_transient_errors_are_retried_then_succeed(runs_log: Path, sleeps: list[float]) -> None:
    r = run(scripted(HTTPStatusError(429), HTTPStatusError(503), "ok"))
    assert (r.value, r.model, r.attempt) == ("ok", "model-a", 3)
    lines = read_log(runs_log)
    assert [(x["attempt"], x["status"]) for x in lines] == [(1, "retry"), (2, "retry"), (3, "ok")]
    assert [x["http_status"] for x in lines[:2]] == [429, 503]
    assert lines[2]["cost_equiv_usd"] == 0.01
    # Exponential backoff with up to 1 s of jitter: about 4 s, then about 8 s.
    assert len(sleeps) == 2
    assert 4 <= sleeps[0] <= 5 and 8 <= sleeps[1] <= 9


def test_retry_after_header_sets_the_wait(sleeps: list[float]) -> None:
    run(scripted(HTTPStatusError(429, "2"), "ok"))
    assert sleeps == [2.0]


def test_non_retryable_error_fails_at_once(runs_log: Path, sleeps: list[float]) -> None:
    err = HTTPStatusError(400)
    with pytest.raises(HTTPStatusError) as caught:
        run(scripted(err, "never reached"))
    assert caught.value is err
    lines = read_log(runs_log)
    assert [(x["attempt"], x["status"], x["http_status"]) for x in lines] == [(1, "failed", 400)]
    assert sleeps == []


def test_three_transient_failures_exhaust_the_retries(runs_log: Path, sleeps: list[float]) -> None:
    last = HTTPStatusError(503)
    with pytest.raises(RetriesExhausted) as caught:
        run(scripted(HTTPStatusError(503), HTTPStatusError(503), last))
    assert caught.value.__cause__ is last
    assert [x["status"] for x in read_log(runs_log)] == ["retry", "retry", "failed"]
    assert len(sleeps) == 2  # no wait after the last attempt


def test_every_line_has_the_required_fields(runs_log: Path, sleeps: list[float]) -> None:
    run(scripted(HTTPStatusError(429), "ok"))
    for line in read_log(runs_log):
        assert set(REQUIRED_LOG_FIELDS) <= set(line)


def test_secrets_are_scrubbed_from_logged_errors(monkeypatch: pytest.MonkeyPatch, runs_log: Path) -> None:
    monkeypatch.setattr(config, "_SECRETS", {"GEMINI_API_KEY": "sk-test-0123456789"})
    with pytest.raises(ValueError):
        run(scripted(ValueError("rejected key sk-test-0123456789")))
    text = runs_log.read_text(encoding="utf-8")
    assert "sk-test-0123456789" not in text
    assert "[redacted]" in text


def by_model(**scripts: Callable[[], Result[str]]) -> Callable[[str], Callable[[], Result[str]]]:
    return lambda model: scripts[model]


def fallback(make_call: Callable[[str], Callable[[], Result[str]]], models: list[str]) -> Result[str]:
    return call_with_fallback(make_call, models=models, **META)  # type: ignore[arg-type]


def test_fallback_model_takes_over_when_retries_run_out(runs_log: Path, sleeps: list[float]) -> None:
    calls = by_model(a=scripted(*[HTTPStatusError(503)] * 3), b=scripted("from b"))
    r = fallback(calls, ["a", "b"])
    assert (r.value, r.model, r.attempt) == ("from b", "b", 1)
    assert [(x["model"], x["status"]) for x in read_log(runs_log)] == [
        ("a", "retry"), ("a", "retry"), ("a", "failed"), ("b", "ok")]


def test_fallback_does_not_hide_a_non_retryable_error(sleeps: list[float]) -> None:
    calls = by_model(a=scripted(HTTPStatusError(401)), b=scripted("never reached"))
    with pytest.raises(HTTPStatusError):
        fallback(calls, ["a", "b"])


def test_fallback_raises_when_every_model_is_exhausted(sleeps: list[float]) -> None:
    calls = by_model(a=scripted(*[HTTPStatusError(503)] * 3), b=scripted(*[HTTPStatusError(429)] * 3))
    with pytest.raises(RetriesExhausted):
        fallback(calls, ["a", "b"])
