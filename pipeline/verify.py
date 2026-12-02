"""`make verify`: check the delivered films against the brief. Local FFmpeg only, no model calls.

  python -m pipeline.verify

Checks the films of the current storyboard (the paths assemble.py writes, so a stale film never
passes): the real score, not the placeholder drone; the .srt; for each of 16:9 and 9:16, a length of
60-90 s that matches the plan, H.264 at the right size and frame rate, AAC 48 kHz stereo, and
-14 LUFS +-1 with a true peak at most -1 dBTP, measured on the delivered file. Exits 1 if any fails.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from pipeline import assemble, narration
from pipeline.common import storyboard
from pipeline.common.cache import output_path

# One video frame (1/24 s) plus one AAC frame (1024/48000 s) is about 0.06 s of container rounding.
LENGTH_TOLERANCE_S = 0.1
LOUDNESS_TOLERANCE_LU = 1.0


@dataclass
class Check:
    film: str
    name: str
    ok: bool
    detail: str


def probe(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    info: dict[str, Any] = json.loads(proc.stdout)
    return info


def frame_rate(text: str) -> Fraction:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):  # ffprobe reports "0/0" when it does not know
        return Fraction(0)


def stream_checks(film: str, info: dict[str, Any], *, size: tuple[int, int], fps: int,
                  planned_s: float) -> list[Check]:
    """Length, picture and sound of one film, from ffprobe's JSON."""
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    length = float(info.get("format", {}).get("duration", 0.0))
    lo, hi = narration.TARGET_S
    checks = [Check(film, "length", lo <= length <= hi and abs(length - planned_s) <= LENGTH_TOLERANCE_S,
                    f"{length:.2f} s (planned {planned_s:.2f} s; brief {lo}-{hi} s)")]
    if video is None:
        checks.append(Check(film, "video", False, "no video stream"))
    else:
        got = (video.get("codec_name"), video.get("width"), video.get("height"), frame_rate(video.get("r_frame_rate", "")))
        checks.append(Check(film, "video", got == ("h264", size[0], size[1], fps),
                            f"{got[0]} {got[1]}x{got[2]} at {float(got[3]):g} fps "
                            f"(want h264 {size[0]}x{size[1]} at {fps} fps)"))
    if audio is None:
        checks.append(Check(film, "audio", False, "no audio stream"))
    else:
        got_a = (audio.get("codec_name"), str(audio.get("sample_rate")), audio.get("channels"))
        checks.append(Check(film, "audio", got_a == ("aac", str(assemble.SAMPLE_RATE), 2),
                            f"{got_a[0]} {got_a[1]} Hz, {got_a[2]} ch (want aac {assemble.SAMPLE_RATE} Hz, 2 ch)"))
    return checks


def loudness_checks(film: str, loud: dict[str, float]) -> list[Check]:
    """Integrated loudness and true peak of one film, from assemble.measure()."""
    target, peak = assemble.TARGET["I"], assemble.TARGET["TP"]
    return [
        Check(film, "loudness", abs(loud["I"] - target) <= LOUDNESS_TOLERANCE_LU,
              f"{loud['I']} LUFS (want {target} +-{LOUDNESS_TOLERANCE_LU:g})"),
        Check(film, "true peak", loud["true_peak"] <= peak, f"{loud['true_peak']} dBTP (max {peak})"),
    ]


def run() -> int:
    doc = storyboard.load()
    p = assemble.plan(doc)
    planned = assemble.total_s(doc)
    srt = output_path(assemble.STAGE, "subtitles", p.key, "srt")
    checks = [
        Check("both", "score", p.score is not None,
              assemble.rel(p.score) if p.score else "placeholder drone: no score yet (run make music)"),
        Check("both", "subtitles", srt.exists(), assemble.rel(srt) + ("" if srt.exists() else " missing")),
    ]
    for name, path in p.films.items():
        if not path.exists():
            checks.append(Check(name, "file", False, f"{assemble.rel(path)} missing: run make assemble"))
            continue
        checks.append(Check(name, "file", True, assemble.rel(path)))
        size = assemble.FORMATS[name]["size"]
        checks += stream_checks(name, probe(path), size=size, fps=doc["meta"]["fps"], planned_s=planned)  # type: ignore[arg-type]
        checks += loudness_checks(name, assemble.measure(path))
    for c in checks:
        print(f"{'ok' if c.ok else 'FAIL':<5} {c.film:<5} {c.name:<10} {c.detail}")
    failed = [c for c in checks if not c.ok]
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


def main() -> int:
    try:
        return run()
    except (storyboard.InvalidStoryboard, FileNotFoundError, ValueError, RuntimeError,
            subprocess.CalledProcessError) as exc:
        print(f"FAIL {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
