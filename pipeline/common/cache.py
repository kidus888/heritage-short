"""Content-addressed outputs: outputs/<stage>/<shot_id>-<hash8>.<ext>."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pipeline.common.config import OUTPUTS


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_key(
    stage: str,
    model: str,
    prompt: str,
    seed: int | None,
    params: dict[str, Any],
    upstream: Iterable[Path] = (),
    version: int = 0,
) -> str:
    """SHA-256 over the inputs that decide an output. Upstream order matters (reference image slots).

    version is for what the inputs cannot show: the code that makes the output. Bump it when a code
    change alters the output, so the old file stops counting as a cache hit. Version 0 adds nothing,
    so every key made before versions existed is unchanged. tests/test_cache_versions.py fails when
    that code changes, as a reminder.
    """
    payload: dict[str, Any] = {
        "stage": stage,
        "model": model,
        "prompt": prompt,
        "seed": seed,
        "params": params,
        "upstream": [file_sha256(p) for p in upstream],
    }
    if version:
        payload["version"] = version
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def output_path(stage: str, shot_id: str, key: str, ext: str) -> Path:
    return OUTPUTS / stage / f"{shot_id}-{key[:8]}.{ext}"


def write_atomic(path: Path, data: bytes) -> None:
    """Write via a temp file so a crash never leaves a partial file that looks like a cache hit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
