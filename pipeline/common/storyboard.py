"""Load, check and save storyboard.json, the only interface between stages."""
from __future__ import annotations

import json
import re
from itertools import pairwise
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from pipeline.common.cache import write_atomic
from pipeline.common.config import ROOT

STORYBOARD = ROOT / "storyboard.json"
SCHEMA = ROOT / "schema" / "storyboard.schema.json"

ETHIOPIC = re.compile(r"[ሀ-፿]")
TAG = re.compile(r"<[^>]+>")
# Measured from the first narration run (Gemini TTS, voice Sulafat, 2026-11-25): 4.3-5.4 Ethiopic
# syllables per second, mean 5.05. A word budget fails for Amharic: 133 words came out at 109 s.
SYLLABLES_PER_S = 5.05
# About 50-75 s of speech, which with pauses, lead-in and end card makes a 60-90 s film.
SYLLABLE_BUDGET = (250, 380)
# A cue is at most two lines of about 42 characters; assemble.py splits a shot's line into
# at most two cues, so longer lines would flash past too fast to read.
SUBTITLE_MAX_CHARS = 2 * 84


class InvalidStoryboard(ValueError):
    pass


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA.read_text(encoding="utf-8"))


def spoken(text: str) -> str:
    """Narration without <tags>."""
    return TAG.sub(" ", text)


def syllables(text: str) -> int:
    """Ethiopic letters in the spoken text. Each one is a syllable (consonant + vowel), so this
    tracks speaking time better than words, which run long in Amharic."""
    return sum(1 for c in spoken(text) if c.isalpha() and ETHIOPIC.match(c))


def narration_syllables(doc: dict[str, Any]) -> int:
    return sum(syllables(s["narration"]["am"]) for s in doc["shots"])


def schema_errors(doc: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(load_schema())
    return [
        f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
        for e in sorted(validator.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path)))
    ]


def check(doc: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (errors, warnings): schema errors first, then rules a schema cannot express."""
    errors = schema_errors(doc)
    if errors:  # structure is broken; the checks below assume it is not
        return errors, []
    warnings: list[str] = []
    shots = doc["shots"]
    ids = [s["id"] for s in shots]
    expected = [f"s{i:02d}" for i in range(1, len(shots) + 1)]
    if ids != expected:
        errors.append(f"shot ids must run {expected[0]}..{expected[-1]} in order, got {ids}")
    known = {c["id"] for c in doc["meta"]["characters"]}
    for s in shots:
        unknown = sorted(set(s["characters"]) - known)
        if unknown:
            errors.append(f"{s['id']}: unknown characters {unknown}")
        am = spoken(s["narration"]["am"])
        foreign = sorted({c for c in am if c.isalpha() and not ETHIOPIC.match(c)})
        if not ETHIOPIC.search(am):
            errors.append(f"{s['id']}: narration.am has no Ethiopic script")
        elif foreign:  # TTS would read these as another language, or garble them
            errors.append(f"{s['id']}: narration.am has non-Ethiopic letters {''.join(foreign)}")
        if len(s["narration"]["en"]) > SUBTITLE_MAX_CHARS:
            warnings.append(f"{s['id']}: subtitle is {len(s['narration']['en'])} chars (> {SUBTITLE_MAX_CHARS})")
    for prev, cur in pairwise(shots):
        if prev["fallback"] == cur["fallback"]:
            warnings.append(f"{prev['id']}/{cur['id']}: same Ken Burns fallback twice in a row")
    if shots[0]["shot_size"] not in ("extreme wide", "wide"):
        warnings.append("s01 is not a wide establishing shot")
    n = narration_syllables(doc)
    if not SYLLABLE_BUDGET[0] <= n <= SYLLABLE_BUDGET[1]:
        warnings.append(f"{n} Amharic syllables (~{n / SYLLABLES_PER_S:.0f} s of speech); "
                        f"budget is {SYLLABLE_BUDGET[0]}-{SYLLABLE_BUDGET[1]}")
    return errors, warnings


def load(path: Path = STORYBOARD, *, rules: bool = True) -> dict[str, Any]:
    """Read and check the storyboard; stages call this before doing anything.

    rules=False checks only the schema: for `script translate`, which repairs narration errors.
    """
    doc = json.loads(path.read_text(encoding="utf-8"))
    errors = check(doc)[0] if rules else schema_errors(doc)
    if errors:
        raise InvalidStoryboard(f"{path.name} is invalid (run make validate):\n  " + "\n  ".join(errors))
    return doc


def save(doc: dict[str, Any], path: Path = STORYBOARD) -> None:
    write_atomic(path, (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
