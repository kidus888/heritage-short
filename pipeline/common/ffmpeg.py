"""FFmpeg and ffprobe for every stage: commands as argument lists (never shell strings), run from the repo root.

  write(args, out)    make one file, through a temporary file so a failed run leaves nothing at out
  run(args)           run ffmpeg and return its log, where filters such as ebur128 report
  duration(path)      container length in seconds
  loudness(path)      EBU R128 integrated loudness and range; with true_peak, the delivery checks too
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from pipeline.common import config

LOG_TAIL = 1200  # characters of FFmpeg's log kept in an error


class FFmpegError(RuntimeError):
    """ffmpeg or ffprobe exited with an error."""


def run(args: list[str], *, quiet: bool = False) -> str:
    """Run ffmpeg from the repo root (subtitle paths are relative to it) and return its log (stderr).

    quiet keeps only errors in the log, for runs whose log nobody reads.
    """
    cmd = ["ffmpeg", "-hide_banner", "-nostats", *(["-loglevel", "error"] if quiet else []), "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=config.ROOT)
    if proc.returncode != 0:
        raise FFmpegError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[-LOG_TAIL:]}")
    return proc.stderr


def write(args: list[str], out: Path) -> Path:
    """Run ffmpeg with args and out as the last argument, writing through tmp-<name> and renaming at the end.

    A failed or interrupted run leaves no file at out, so the cache never mistakes half a file for a hit.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp-" + out.name)  # keeps the extension, from which ffmpeg picks the format
    try:
        run([*args, str(tmp)], quiet=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    return out


def probe(path: Path, entries: str) -> dict[str, Any]:
    """ffprobe's JSON for -show_entries, e.g. "format=duration" or "stream=codec_name,width"."""
    proc = subprocess.run(["ffprobe", "-v", "error", "-show_entries", entries, "-of", "json", str(path)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {path.name} ({proc.returncode}): {proc.stderr.strip()[-LOG_TAIL:]}")
    info: dict[str, Any] = json.loads(proc.stdout)
    return info


def duration(path: Path) -> float:
    """Container length in seconds."""
    return float(probe(path, "format=duration")["format"]["duration"])


def loudness(path: Path, *, true_peak: bool = False) -> dict[str, float]:
    """EBU R128 summary from FFmpeg's ebur128 filter: "I" (integrated, LUFS) and "LRA" (LU).

    With true_peak, also "true_peak" (dBTP) and "max_short_term" (the loudest 3 s window, LUFS).
    """
    log = run(["-i", str(path), "-af", "ebur128=peak=true" if true_peak else "ebur128", "-f", "null", "-"])
    if "Summary:" not in log:
        raise FFmpegError(f"ebur128 printed no summary for {path.name}")
    frames, summary = log[:log.rindex("Summary:")], log[log.rindex("Summary:"):]

    def get(label: str) -> float:
        match = re.search(rf"{label}:\s+(-?[\d.]+)", summary)
        if match is None:
            raise FFmpegError(f"no {label} in the ebur128 summary for {path.name}")
        return float(match.group(1))

    out = {"I": get("I"), "LRA": get("LRA")}
    if true_peak:
        # Per-frame short-term values; -70 LUFS and below is ebur128's silence floor.
        shorts = [float(x) for x in re.findall(r"\bS:\s*(-?[\d.]+)", frames) if float(x) > -70]
        out |= {"true_peak": get("Peak"), "max_short_term": max(shorts, default=-70.0)}
    return out
