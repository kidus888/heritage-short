"""Amharic voice-over: one WAV per shot from Gemini TTS. The measured length sets each shot's duration.

  python -m pipeline.narration                        every shot (cached shots cost nothing)
  python -m pipeline.narration --shot s03             one shot
  python -m pipeline.narration --shot s03 --retake    a new take; the old WAV moves to outputs/narration/rejected/

Text comes from shots[].narration.am; model, voice and style from models.narration in storyboard.json.
Writes shots[].duration_s back into storyboard.json.
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from google import genai

from pipeline.common import config, gemini, storyboard
from pipeline.common.cache import cache_key, output_path, write_atomic
from pipeline.common.retry import Result, call_with_fallback

STAGE = "narration"
# A shot lasts for its line plus a breath before the next one. Gemini's WAVs already end with
# about 0.25 s of silence, so the gap between lines comes out at roughly 1 s.
TAIL_S = 0.8
MIN_SHOT_S = 3.0
TARGET_S = (60, 90)
# The free tier allows 3 TTS requests a minute (429 "limit: 3 requests per minute" on 2026-11-25);
# spacing the calls avoids rejected attempts, which may also count toward the 10-a-day quota.
MIN_INTERVAL_S = 21.0


def models(task: dict[str, Any]) -> list[str]:
    return [task["model"], *task["fallback_models"]]


def wav_path(doc: dict[str, Any], shot: dict[str, Any]) -> Path:
    """Where this shot's narration lives. assemble.py and radio.py find it the same way."""
    task = doc["models"]["narration"]
    key = cache_key(STAGE, "|".join(models(task)), shot["narration"]["am"], None, task["params"])
    return output_path(STAGE, shot["id"], key, "wav")


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def synthesize(client: genai.Client, doc: dict[str, Any], shot: dict[str, Any], out: Path) -> None:
    task = doc["models"]["narration"]
    text = shot["narration"]["am"]

    def make_call(model: str) -> Callable[[], Result[bytes]]:
        def call() -> Result[bytes]:
            # Unknown keys in params raise a TypeError here instead of being silently ignored.
            r = gemini.generate_speech(client, model, text, **task["params"])
            write_atomic(out, r.value)
            r.extra["output"] = str(out.relative_to(config.ROOT))
            r.extra["syllables"] = storyboard.syllables(text)
            return r
        return call

    r = call_with_fallback(make_call, models=models(task), stage=STAGE, shot_id=shot["id"],
                           provider=task["provider"], params=task["params"], seed=None)
    cost = "n/a" if r.cost_equiv_usd is None else f"${r.cost_equiv_usd:.6f}"
    print(f"{shot['id']}  called {r.model}: attempt {r.attempt}, {r.latency_s:.1f} s, {cost} "
          f"-> {out.relative_to(config.ROOT)}")


def reject(out: Path) -> Path:
    """Move a take aside so --retake never loses it."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = out.parent / "rejected" / f"{out.stem}-{stamp}{out.suffix}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.rename(dest)
    return dest


def report(doc: dict[str, Any]) -> None:
    print("\nshot  audio_s  shot_s  syllables  syll/s")
    voiced = 0
    for shot in doc["shots"]:
        path = wav_path(doc, shot)
        n = storyboard.syllables(shot["narration"]["am"])
        if not path.exists() or shot["duration_s"] is None:
            print(f"{shot['id']}   {'-':>6}  {'-':>6}  {n:>9}  {'-':>6}")
            continue
        audio = wav_seconds(path)
        voiced += 1
        print(f"{shot['id']}   {audio:6.2f}  {shot['duration_s']:6.2f}  {n:>9}  {n / audio:6.2f}")
    if voiced < len(doc["shots"]):
        print(f"{len(doc['shots']) - voiced} shot(s) not voiced yet")
        return
    shots_s = sum(s["duration_s"] for s in doc["shots"])
    total = shots_s + doc["end_card"]["duration_s"]
    verdict = "within" if TARGET_S[0] <= total <= TARGET_S[1] else "OUTSIDE"
    print(f"shots {shots_s:.1f} s + end card {doc['end_card']['duration_s']} s = {total:.1f} s "
          f"({verdict} the {TARGET_S[0]}-{TARGET_S[1]} s target)")


def run(shot_id: str | None, retake: bool) -> int:
    doc = storyboard.load()
    shots = [s for s in doc["shots"] if shot_id is None or s["id"] == shot_id]
    if not shots:
        print(f"no shot {shot_id} in {storyboard.STORYBOARD.name}")
        return 1
    before = [s["duration_s"] for s in doc["shots"]]
    client: genai.Client | None = None  # created only when needed, so a cached run needs no .env
    failed: list[str] = []
    last_call = 0.0
    for shot in shots:
        out = wav_path(doc, shot)
        if out.exists() and not retake:
            print(f"{shot['id']}  cache hit: {out.relative_to(config.ROOT)}")
        else:
            old = reject(out) if out.exists() else None
            try:
                client = client or gemini.client()
                wait = last_call + MIN_INTERVAL_S - time.monotonic()
                if last_call and wait > 0:
                    time.sleep(wait)
                last_call = time.monotonic()
                synthesize(client, doc, shot, out)
            except Exception as exc:  # the full error is already in runs.jsonl
                if old is not None:
                    old.rename(out)  # keep the previous take
                cause = f" (cause: {type(exc.__cause__).__name__}: {exc.__cause__})" if exc.__cause__ else ""
                print(config.scrub(f"{shot['id']}  FAIL {type(exc).__name__}: {exc}{cause}")[:500])
                failed.append(shot["id"])
                if not out.exists():
                    shot["duration_s"] = None  # the old duration belonged to other text
                continue
            if old is not None:
                print(f"{shot['id']}  previous take kept as {old.relative_to(config.ROOT)}")
        shot["duration_s"] = round(max(MIN_SHOT_S, wav_seconds(out) + TAIL_S), 2)
    if [s["duration_s"] for s in doc["shots"]] != before:
        storyboard.save(doc)
        print(f"updated duration_s in {storyboard.STORYBOARD.name}")
    report(doc)
    if failed:
        print(f"failed: {', '.join(failed)}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="One Amharic narration WAV per shot (Gemini TTS).")
    parser.add_argument("--shot", help="only this shot, e.g. s03")
    parser.add_argument("--retake", action="store_true", help="new take even if cached (needs --shot)")
    args = parser.parse_args()
    if args.retake and not args.shot:
        parser.error("--retake needs --shot")
    try:
        return run(args.shot, args.retake)
    except storyboard.InvalidStoryboard as exc:
        print(exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
