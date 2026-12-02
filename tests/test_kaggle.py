"""kaggle.py: waiting for a job and fetching its outputs survive network blips; a push is never repeated."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pipeline.common import config, kaggle

SLUG = "heritage-short-wan"


def st(state: str) -> str:
    """What `kaggle kernels status` prints."""
    return f'{SLUG} has status "KernelWorkerStatus.{state.upper()}"'


BLIP = kaggle.KaggleError("kaggle kernels status failed (1): ConnectionResetError: connection reset by peer")


class FakeCLI:
    """Answers each `kaggle kernels <command>` from a script of outputs and errors."""

    def __init__(self, **scripts: list[Any]) -> None:
        self.scripts = {cmd: list(outcomes) for cmd, outcomes in scripts.items()}
        self.calls: list[str] = []

    def __call__(self, *args: str, timeout: float = 300) -> str:
        cmd = args[1]
        self.calls.append(cmd)
        outcome = self.scripts[cmd].pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return str(outcome)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A fake clock: sleeping moves it on, and nothing actually waits."""
    now = SimpleNamespace(t=0.0)
    monkeypatch.setattr(kaggle, "time", SimpleNamespace(monotonic=lambda: now.t,
                                                        sleep=lambda s: setattr(now, "t", now.t + s)))
    return now


@pytest.fixture(autouse=True)
def fake_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "secret", lambda name: f"<{name}>")


def finish(cli: FakeCLI, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **kw: Any) -> kaggle.Job:
    monkeypatch.setattr(kaggle, "cli", cli)
    return kaggle.finish(SLUG, accelerator="NvidiaTeslaT4", started=0.0, timeout_s=kw.pop("timeout_s", 3600),
                         output_dir=tmp_path / "out", **kw)


def test_a_failed_status_check_does_not_abandon_the_job(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli = FakeCLI(status=[st("running"), BLIP, st("running"), st("complete")], output=["done"])
    job = finish(cli, monkeypatch, tmp_path)
    assert job.status == "complete"
    assert cli.calls == ["status"] * 4 + ["output"]
    assert "status check failed (1/10)" in capsys.readouterr().err


def test_only_failures_in_a_row_count(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    almost = [BLIP] * (kaggle.MAX_POLL_ERRORS - 1)
    cli = FakeCLI(status=[*almost, st("running"), *almost, st("complete")], output=["done"])
    assert finish(cli, monkeypatch, tmp_path).status == "complete"


def test_gives_up_after_too_many_failures_in_a_row(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                   tmp_path: Path) -> None:
    cli = FakeCLI(status=[st("running"), *[BLIP] * kaggle.MAX_POLL_ERRORS])
    with pytest.raises(kaggle.KaggleError, match="--attach"):
        finish(cli, monkeypatch, tmp_path)
    assert cli.calls == ["status"] * (1 + kaggle.MAX_POLL_ERRORS)  # and no download


def test_a_permanent_error_is_not_retried(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    denied = kaggle.KaggleError("kaggle kernels status failed (1): 401 Client Error: Unauthorized")
    cli = FakeCLI(status=[denied, st("complete")])
    with pytest.raises(kaggle.KaggleError, match="401"):
        finish(cli, monkeypatch, tmp_path)
    assert cli.calls == ["status"]


def test_a_failed_download_is_tried_again(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    cli = FakeCLI(status=[st("complete")], output=[kaggle.KaggleTimeout("no answer in 900 s"), "done"])
    assert finish(cli, monkeypatch, tmp_path).status == "complete"
    assert cli.calls == ["status", "output", "output"]


def test_download_gives_up_and_says_how_to_resume(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                                  tmp_path: Path) -> None:
    cli = FakeCLI(status=[st("complete")], output=[BLIP] * kaggle.DOWNLOAD_ATTEMPTS)
    with pytest.raises(kaggle.KaggleError, match="--attach"):
        finish(cli, monkeypatch, tmp_path)
    assert cli.calls.count("output") == kaggle.DOWNLOAD_ATTEMPTS


def test_a_failed_job_still_downloads_its_log(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
    cli = FakeCLI(status=[st("error")], output=["done"])
    with pytest.raises(kaggle.KaggleError, match="ended with status error"):
        finish(cli, monkeypatch, tmp_path)
    assert cli.calls == ["status", "output"]


def test_the_wait_has_an_overall_limit(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                      tmp_path: Path) -> None:
    cli = FakeCLI(status=[st("running")] * 100)
    with pytest.raises(kaggle.KaggleError, match="still running after 660 s"):
        finish(cli, monkeypatch, tmp_path, timeout_s=60)


def test_still_queued_counts_as_refused(clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
                                        tmp_path: Path) -> None:
    cli = FakeCLI(status=[st("queued")] * 10)
    with pytest.raises(kaggle.AcceleratorRefused, match="still queued"):
        finish(cli, monkeypatch, tmp_path, queue_timeout_s=60)


def test_a_cli_timeout_becomes_kaggle_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*args: Any, **kw: Any) -> None:
        raise subprocess.TimeoutExpired(cmd="kaggle", timeout=kw["timeout"])
    monkeypatch.setattr(kaggle.subprocess, "run", hang)
    with pytest.raises(kaggle.KaggleTimeout, match="no answer in 300 s"):
        kaggle.cli("kernels", "status", f"user/{SLUG}")


def run_script(cli: FakeCLI, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> kaggle.Job:
    monkeypatch.setattr(kaggle, "cli", cli)
    script = tmp_path / "job.py"
    script.write_text("print('hello')\n", encoding="utf-8")
    return kaggle.run_script(script, slug=SLUG, accelerator="NvidiaTeslaT4", timeout_s=600, internet=True,
                             output_dir=tmp_path / "out")


def test_a_push_that_timed_out_is_never_called_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Refused would let smoke_gpu push again on the next accelerator, while the first job may be running.
    cli = FakeCLI(push=[kaggle.KaggleTimeout("kaggle kernels gave no answer in 300 s")])
    with pytest.raises(kaggle.KaggleTimeout) as caught:
        run_script(cli, monkeypatch, tmp_path)
    assert not isinstance(caught.value, kaggle.AcceleratorRefused)
    assert cli.calls == ["push"]


def test_a_push_error_is_a_refusal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cli = FakeCLI(push=[kaggle.KaggleError("kaggle kernels push failed (1): 400 Bad Request")])
    with pytest.raises(kaggle.AcceleratorRefused):
        run_script(cli, monkeypatch, tmp_path)
