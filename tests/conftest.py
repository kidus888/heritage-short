"""Shared fixtures.

Every test runs offline: config.secret raises and runs.jsonl points at a temp file, so no test can
reach a provider, spend quota, or add a line to the real log.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from pipeline.common import config, log, storyboard

# The fields AGENTS.md requires on every runs.jsonl line, including those written before run_id and git_sha existed.
REQUIRED_LOG_FIELDS = ("ts", "stage", "shot_id", "provider", "model", "params", "seed", "attempt",
                       "status", "latency_s", "gpu_s", "cost_equiv_usd")


@pytest.fixture(autouse=True)
def runs_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No secrets and a throwaway runs.jsonl for every test. Returns the log's path."""
    def no_secret(name: str) -> str:
        raise config.MissingSecret(f"tests never call providers ({name} was requested)")

    monkeypatch.setattr(config, "secret", no_secret)
    monkeypatch.setattr(config, "_SECRETS", {})
    path = tmp_path / "runs.jsonl"
    monkeypatch.setattr(log, "RUNS_LOG", path)
    return path


LOG_SCHEMA_DOC: dict[str, Any] = json.loads((config.ROOT / "schema" / "runs.schema.json").read_text(encoding="utf-8"))
LOG_SCHEMA = Draft202012Validator(LOG_SCHEMA_DOC)


def log_errors(line: dict[str, Any]) -> list[str]:
    """Why a runs.jsonl line breaks schema/runs.schema.json; empty if it does not."""
    return [f"{'/'.join(map(str, e.absolute_path)) or 'line'}: {e.message}" for e in LOG_SCHEMA.iter_errors(line)]


def read_log(path: Path) -> list[dict[str, Any]]:
    """The lines a test wrote. Each must match the schema, so every test that logs also checks the format."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        assert not log_errors(row), log_errors(row)
    return rows


@pytest.fixture(scope="session")
def committed_doc() -> dict[str, Any]:
    return json.loads(storyboard.STORYBOARD.read_text(encoding="utf-8"))


@pytest.fixture
def doc(committed_doc: dict[str, Any]) -> dict[str, Any]:
    """A copy of the committed storyboard that a test may change."""
    return copy.deepcopy(committed_doc)
