"""Cloudflare Workers AI: one FLUX.2 request. Wrap it in call_with_retry / call_with_fallback.

API shape (multipart form even for a prompt-only request; up to 4 reference images named
input_image_0..3, each at most 512x512; the reply is JSON with a base64 image):
https://developers.cloudflare.com/changelog/post/2026-01-15-flux-2-klein-4b-workers-ai/
"""
from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests

from pipeline.common import config

RUN_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
TIMEOUT_S = 120
MAX_REFERENCES = 4
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def image_ext(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise ValueError(f"unrecognised image bytes: {data[:12]!r}")


def flux(model: str, fields: dict[str, Any], references: Sequence[Path] = ()) -> bytes:
    """One FLUX.2 call. fields: prompt, seed, width, height, ... ; references in slot order."""
    if len(references) > MAX_REFERENCES:
        raise ValueError(f"{len(references)} reference images; the API takes at most {MAX_REFERENCES}")
    url = RUN_URL.format(account=config.secret("CLOUDFLARE_ACCOUNT_ID"), model=model)
    headers = {"Authorization": f"Bearer {config.secret('CLOUDFLARE_API_TOKEN')}"}
    files: dict[str, tuple[str | None, Any] | tuple[str, bytes, str]] = {
        name: (None, str(value)) for name, value in fields.items()
    }
    for i, path in enumerate(references):
        files[f"input_image_{i}"] = (path.name, path.read_bytes(), MIME[path.suffix.lower()])
    resp = requests.post(url, headers=headers, files=files, timeout=TIMEOUT_S)
    if not resp.ok:
        raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:300]}", response=resp)
    body = resp.json()
    if body.get("success") is False:
        raise ValueError(f"Cloudflare errors: {body.get('errors')}")
    return base64.b64decode(body.get("result", body)["image"])
