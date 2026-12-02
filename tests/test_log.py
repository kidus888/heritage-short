"""log.py: every line says which command and which code made it, and matches schema/runs.schema.json."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from pipeline.common import log

from conftest import log_errors, read_log

CALL: dict[str, Any] = dict(stage="narration", shot_id="s01", provider="google", model="m", params={}, seed=None,
                            attempt=1, status="ok", latency_s=1.0)


def test_each_line_says_which_command_and_code_made_it(runs_log: Path) -> None:
    log.log_call(**CALL)
    log.log_call(**{**CALL, "shot_id": "s02"})
    first, second = read_log(runs_log)  # read_log also checks both against the schema
    assert first["run_id"] == second["run_id"] == log.RUN_ID  # one command, one id
    assert first["git_sha"] == log.code_version()["git_sha"]
    assert isinstance(first["git_dirty"], bool)


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for name in ("pipeline/stage.py", "kaggle_jobs/job.py", "storyboard.json"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("v1\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-q", "-m", "one", "--no-verify")
    return tmp_path


def version(repo: Path) -> dict[str, Any]:
    return log.code_version.__wrapped__(repo)  # uncached: each test changes the repo


def test_a_clean_checkout(repo: Path) -> None:
    v = version(repo)
    assert len(v["git_sha"]) == 40 and v["git_dirty"] is False


@pytest.mark.parametrize("change", ["pipeline/stage.py", "kaggle_jobs/new_job.py"])
def test_uncommitted_code_is_flagged(repo: Path, change: str) -> None:
    (repo / change).write_text("v2\n", encoding="utf-8")  # an edit, or a file not yet added
    assert version(repo)["git_dirty"] is True


def test_storyboard_edits_are_not_code(repo: Path) -> None:
    # The cache key already covers the storyboard; git_dirty is about what the key cannot see.
    (repo / "storyboard.json").write_text("v2\n", encoding="utf-8")
    assert version(repo)["git_dirty"] is False


def test_outside_a_checkout_both_are_null(tmp_path: Path) -> None:
    assert version(tmp_path) == {"git_sha": None, "git_dirty": None}


GOOD: dict[str, Any] = {**CALL, "ts": "2026-12-02T12:00:00+00:00", "gpu_s": None, "cost_equiv_usd": None,
                        "run_id": "20261202T120000Z-a1b2c3", "git_sha": "0" * 40, "git_dirty": False,
                        "output": "outputs/narration/s01-12345678.wav"}


def test_a_good_line_passes() -> None:
    assert log_errors(GOOD) == []


@pytest.mark.parametrize("change", [
    {"prompt": "the narration text"},                          # rule 5: prompts are never logged
    {"output": "/home/someone/heritage-short/outputs/x.wav"},  # an absolute path names the user
    {"outputs": ["~/outputs/x.wav"]},
    {"stage": "narate"},
    {"status": "done"},
    {"attempt": 4},
    {"latency_s": -1},
    {"ts": "2026-12-02 12:00:00"},
    {"git_sha": "abc"},
    {"error": "x" * 501},
])
def test_the_schema_rejects(change: dict[str, Any]) -> None:
    assert log_errors({**GOOD, **change})


@pytest.mark.parametrize("field", ["ts", "stage", "attempt", "status", "latency_s", "gpu_s", "cost_equiv_usd"])
def test_each_agents_md_field_is_required(field: str) -> None:
    assert log_errors({k: v for k, v in GOOD.items() if k != field})
