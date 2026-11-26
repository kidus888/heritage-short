"""Append one JSON line per real model call to runs.jsonl. Cache hits never call this."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pipeline.common.config import RUNS_LOG, scrub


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
    """Write the AGENTS.md fields, then any extras (output path, error, token counts).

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
        **extra,
    }
    line = scrub(json.dumps(record, ensure_ascii=False, default=str))
    with RUNS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
