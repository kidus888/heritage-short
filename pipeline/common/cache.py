"""Content-addressed outputs: outputs/<stage>/<shot_id>-<hash8>.<ext>."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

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
) -> str:
    """SHA-256 over the inputs that decide an output. Upstream order matters (reference image slots)."""
    payload = {
        "stage": stage,
        "model": model,
        "prompt": prompt,
        "seed": seed,
        "params": params,
        "upstream": [file_sha256(p) for p in upstream],
    }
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
