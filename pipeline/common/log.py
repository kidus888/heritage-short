"""Append one JSON line per real model call to runs.jsonl. Cache hits never call this.

Each line has the AGENTS.md fields, then where it came from: run_id (one per command, so the attempts
of one `make narration` group together), git_sha and git_dirty (the code's commit, and whether
pipeline/ or kaggle_jobs/ had uncommitted changes, which the cache key cannot see). schema/runs.schema.json
describes a line; the tests check every committed line against it.
"""
from __future__ import annotations

import functools
import json
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.common.config import ROOT, RUNS_LOG, scrub

# The code that decides what a stage makes. Edits here are invisible to the cache key, so they are flagged.
CODE_PATHS = ("pipeline", "kaggle_jobs")
RUN_ID = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


@functools.cache
def code_version(repo: Path = ROOT) -> dict[str, Any]:
    """git_sha of HEAD and git_dirty for CODE_PATHS (untracked files count). Both None outside a git checkout."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                              timeout=10).stdout
    try:
        sha = git("rev-parse", "HEAD").strip()
        changes = git("status", "--porcelain", "--untracked-files=normal", "--", *CODE_PATHS)
    except (OSError, subprocess.SubprocessError):  # no git, not a checkout, or no commit yet
        return {"git_sha": None, "git_dirty": None}
    return {"git_sha": sha, "git_dirty": bool(changes.strip())}


def log_call(
    *,
    stage: str,
    shot_id: str,
    provider: str,
    model: str,
    params: dict[str, Any],
    seed: int | None,
    attempt: int,
    status: str,
    latency_s: float,
    gpu_s: float | None = None,
    cost_equiv_usd: float | None = None,
    **extra: Any,
) -> None:
    """Write the AGENTS.md fields, where the call came from, then any extras (output path, error, tokens).

    Prompts are deliberately not logged: they can carry family details.
    """
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "shot_id": shot_id,
        "provider": provider,
        "model": model,
        "params": params,
        "seed": seed,
        "attempt": attempt,
        "status": status,
        "latency_s": round(latency_s, 3),
        "gpu_s": gpu_s,
        "cost_equiv_usd": cost_equiv_usd,
        "run_id": RUN_ID,
        **code_version(),
        **extra,
    }
    line = scrub(json.dumps(record, ensure_ascii=False, default=str))
    with RUNS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
