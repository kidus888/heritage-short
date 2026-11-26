"""One logged call each to Gemini text, Gemini TTS and Cloudflare FLUX.

Run with `make smoke` or `python -m pipeline.smoke_test [--only text|tts|image]`. Prompts,
models and params come from smoke.json. Unlike the stages, this always calls the providers
(no cache skip): its job is to prove that keys, quotas and request shapes still work.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any, Callable

import requests

from pipeline.common import config, gemini
from pipeline.common.cache import cache_key, output_path, write_atomic
from pipeline.common.retry import Result, call_with_fallback, call_with_retry

STAGE = "smoke"
TIMEOUT_S = 120
CLOUDFLARE_RUN_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"


def load_settings() -> dict[str, Any]:
    return json.loads((config.ROOT / "smoke.json").read_text(encoding="utf-8"))


def relative(path: Path) -> str:
    return str(path.relative_to(config.ROOT))


def smoke_text(cfg: dict[str, Any]) -> Result[str]:
    client = gemini.client()
    models = [cfg["model"], *cfg.get("fallback_models", [])]
    key = cache_key(STAGE, "|".join(models), cfg["prompt"], cfg["seed"], cfg["params"])
    out = output_path(STAGE, "text", key, "txt")

    def make_call(model: str) -> Callable[[], Result[str]]:
        def call() -> Result[str]:
            r = gemini.generate_text(client, model, cfg["prompt"], params=cfg["params"], seed=cfg["seed"])
            write_atomic(out, (r.value + "\n").encode("utf-8"))
            r.extra["output"] = relative(out)
            return r
        return call

    return call_with_fallback(make_call, models=models, stage=STAGE, shot_id="text",
                              provider=cfg["provider"], params=cfg["params"], seed=cfg["seed"])


def smoke_tts(cfg: dict[str, Any]) -> Result[str]:
    client = gemini.client()
    params = cfg["params"]
    key = cache_key(STAGE, cfg["model"], cfg["prompt"], cfg["seed"], params)
    out = output_path(STAGE, "tts", key, "wav")

    def call() -> Result[str]:
        r = gemini.generate_speech(client, cfg["model"], cfg["prompt"], voice=params["voice"],
                                   style=params["style"], mime_type=params["mime_type"])
        write_atomic(out, r.value)
        summary = f"{r.extra['audio_s']:.2f} s, {r.extra.pop('format')}"
        return Result(summary, r.cost_equiv_usd, extra={**r.extra, "output": relative(out)})

    return call_with_retry(call, stage=STAGE, shot_id="tts", provider=cfg["provider"],
                           model=cfg["model"], params=params, seed=cfg["seed"])


def image_ext(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise ValueError(f"unrecognised image bytes: {data[:12]!r}")


def smoke_image(cfg: dict[str, Any]) -> Result[str]:
    params = cfg["params"]
    url = CLOUDFLARE_RUN_URL.format(account=config.secret("CLOUDFLARE_ACCOUNT_ID"), model=cfg["model"])
    headers = {"Authorization": f"Bearer {config.secret('CLOUDFLARE_API_TOKEN')}"}
    # FLUX.2 models take multipart form data even for a prompt-only request.
    form = {"prompt": cfg["prompt"], "seed": cfg["seed"], **params}
    files = {name: (None, str(value)) for name, value in form.items()}
    key = cache_key(STAGE, cfg["model"], cfg["prompt"], cfg["seed"], params)

    def call() -> Result[str]:
        resp = requests.post(url, headers=headers, files=files, timeout=TIMEOUT_S)
        if not resp.ok:
            raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:300]}", response=resp)
        body = resp.json()
        if body.get("success") is False:
            raise ValueError(f"Cloudflare errors: {body.get('errors')}")
        image = base64.b64decode(body.get("result", body)["image"])
        out = output_path(STAGE, "image", key, image_ext(image))
        write_atomic(out, image)
        cost = config.flux_klein_cost(params["width"], params["height"])
        return Result(f"{params['width']}x{params['height']}, {len(image) // 1024} KiB", cost,
                      extra={"output": relative(out), "bytes": len(image)})

    return call_with_retry(call, stage=STAGE, shot_id="image", provider=cfg["provider"],
                           model=cfg["model"], params=params, seed=cfg["seed"])


def main() -> int:
    parser = argparse.ArgumentParser(description="One logged call per provider.")
    parser.add_argument("--only", choices=["text", "tts", "image"], help="run a single check")
    args = parser.parse_args()
    settings = load_settings()
    checks: list[tuple[str, Callable[[dict[str, Any]], Result[str]], dict[str, Any]]] = [
        ("text", smoke_text, settings["text"]),
        ("tts", smoke_tts, settings["tts"]),
        ("image", smoke_image, settings["image"]),
    ]
    if args.only:
        checks = [c for c in checks if c[0] == args.only]
    failed = 0
    for name, run, cfg in checks:
        print(f"-> {name}: {cfg['model']}", flush=True)
        try:
            r = run(cfg)
        except Exception as exc:
            failed += 1
            cause = f" (cause: {type(exc.__cause__).__name__}: {exc.__cause__})" if exc.__cause__ else ""
            print(config.scrub(f"   FAIL {type(exc).__name__}: {exc}{cause}")[:600])
            continue
        cost = "n/a" if r.cost_equiv_usd is None else f"${r.cost_equiv_usd:.6f}"
        print(f"   ok   {r.model}, attempt {r.attempt}, {r.latency_s:.1f} s, {cost}, {r.extra['output']}")
        print(f"        {r.value}")
    print(f"{len(checks) - failed}/{len(checks)} providers ok; log: {relative(config.RUNS_LOG)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
