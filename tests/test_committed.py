"""The committed repo itself: a fresh clone rebuilds the film from outputs/ with no keys.

These read the real storyboard.json, outputs/ and runs.jsonl, and write nothing.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from pipeline import keyframes, music, narration, shots
from pipeline.common import config, storyboard

from conftest import REQUIRED_LOG_FIELDS


@pytest.fixture
def read_only_storyboard(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kw: Any) -> None:
        raise AssertionError("storyboard.json would change: duration_s no longer matches the committed WAVs")
    monkeypatch.setattr(storyboard, "save", refuse)


def test_model_stages_are_all_cache_hits(read_only_storyboard: None, runs_log: Path) -> None:
    # No keys are loaded (see conftest), so any cache miss fails with MissingSecret instead of calling.
    assert narration.run(None, retake=False) == 0
    assert keyframes.run(None, None) == 0
    assert music.generate(storyboard.load(), attach=False) == 0
    assert not runs_log.exists(), "a cache hit must not write to runs.jsonl"


def test_every_input_of_the_final_film_is_committed(committed_doc: dict[str, Any]) -> None:
    doc = committed_doc
    for shot in doc["shots"]:
        assert narration.wav_path(doc, shot).exists(), shot["id"]
        assert keyframes.keyframe_path(doc, shot) is not None, shot["id"]
        if shot["id"] in shots.params(doc)["wan_shots"]:
            assert shots.wan_raw(doc, shot).exists(), shot["id"]
    assert music.chosen(doc) is not None


def committed_log() -> list[dict[str, Any]]:
    return [json.loads(line) for line in config.RUNS_LOG.read_text(encoding="utf-8").splitlines()]


def test_runs_log_lines_follow_agents_md() -> None:
    rows = committed_log()
    assert rows
    for i, r in enumerate(rows, start=1):
        missing = [f for f in REQUIRED_LOG_FIELDS if f not in r]
        assert not missing, f"runs.jsonl line {i} lacks {missing}"
        assert r["status"] in ("ok", "retry", "failed"), i
        assert 1 <= r["attempt"] <= 3, i
        assert r["latency_s"] >= 0, i
        assert datetime.fromisoformat(r["ts"]).tzinfo is not None, i


def test_runs_log_never_holds_a_prompt() -> None:
    # Prompts can carry family details (AGENTS.md rule 5), so log.py never writes them.
    for i, r in enumerate(committed_log(), start=1):
        assert "prompt" not in r, f"runs.jsonl line {i}"
