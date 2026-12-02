"""Repo paths, secrets from .env, and the price table behind cost_equiv_usd."""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
RUNS_LOG = ROOT / "runs.jsonl"
ENV_FILE = ROOT / ".env"

# Read .env directly instead of os.environ, so keys can only ever come from that file.
_SECRETS: dict[str, str] = {k: v.strip() for k, v in dotenv_values(ENV_FILE).items() if v and v.strip()}


def rel(path: Path) -> str:
    """A path inside the repo as printed and logged: relative, so no home folder ends up in runs.jsonl."""
    return str(path.relative_to(ROOT))


class MissingSecret(RuntimeError):
    pass


def secret(name: str) -> str:
    """Return a key from .env. The error names the variable, never a value."""
    if name not in _SECRETS:
        raise MissingSecret(f"{name} is not set in {ENV_FILE} (see .env.example)")
    return _SECRETS[name]


def has_secret(name: str) -> bool:
    """Whether .env sets this key. For make doctor, which reports names only."""
    return name in _SECRETS


def scrub(text: str) -> str:
    """Replace any loaded secret value in text, for log lines and printed errors."""
    for value in _SECRETS.values():
        text = text.replace(value, "[redacted]")
    return text


# Paid Standard-tier list prices, i.e. what a call would cost without the free tier.
# Each model maps effective-from date -> rates; the latest date not after today applies.
# Checked 2026-11-25 against https://ai.google.dev/gemini-api/docs/pricing
# and https://developers.cloudflare.com/workers-ai/platform/pricing/
GEMINI_USD_PER_MTOK: dict[str, dict[date, tuple[float, float]]] = {
    # (input, output); text output includes thinking tokens, TTS output is audio tokens (25/s)
    "gemini-3.8-flash": {date(2026, 1, 1): (0.75, 3.75), date(2027, 1, 1): (1.50, 7.50)},
    "gemini-3.6-flash": {date(2026, 1, 1): (0.75, 3.75), date(2027, 1, 1): (1.50, 7.50)},
    "gemini-3.8-flash-tts": {date(2026, 1, 1): (0.50, 9.00), date(2027, 1, 1): (1.00, 18.00)},
}
# Workers AI FLUX.2 [klein] 4B bills per 512x512 tile: 26.05 neurons per output tile and
# 5.37 per reference-image tile (references must be under 512x512, so one tile each).
# 10,000 neurons/day are free (reset 00:00 UTC); beyond that $0.011 per 1,000 on Workers Paid.
# Assumes partial tiles round up.
FLUX_USD_PER_OUTPUT_TILE = 0.000287
FLUX_USD_PER_INPUT_TILE = 0.000059
CLOUDFLARE_USD_PER_NEURON = 0.011 / 1000

# Kaggle GPUs are free (weekly quota). Cost-equivalent = session hours x GPUs x a public on-demand
# per-GPU rate on Google Cloud (cloud.google.com/compute/gpus-pricing, checked 2026-11-26):
# T4 $0.35/h. No GPU-only L4 rate was listed; $0.56 is the L4 virtual-workstation rate, so it is
# approximate. GPU only: the VM's CPU and RAM are not counted. Keys match the CUDA device name.
GPU_USD_PER_HOUR = {"T4": 0.35, "L4": 0.56}


def gpu_cost(gpu_names: list[str], seconds: float) -> float | None:
    rates = [next((r for k, r in GPU_USD_PER_HOUR.items() if k in name), None) for name in gpu_names]
    if not rates or None in rates:
        return None
    return round(sum(rates) * seconds / 3600, 6)  # type: ignore[arg-type]


def gemini_cost(model: str, input_tokens: int, output_tokens: int, today: date | None = None) -> float | None:
    table = GEMINI_USD_PER_MTOK.get(model)
    if table is None:
        return None
    today = today or date.today()
    in_rate, out_rate = table[max(d for d in table if d <= today)]
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1e6, 6)


def flux_klein_cost(width: int, height: int, input_images: int = 0) -> float:
    output_tiles = math.ceil(width / 512) * math.ceil(height / 512)
    return round(output_tiles * FLUX_USD_PER_OUTPUT_TILE + input_images * FLUX_USD_PER_INPUT_TILE, 6)
