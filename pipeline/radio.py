"""`make radio`: the narration over a placeholder drone on black, timed by shots[].duration_s.

A listening check for pacing and Amharic delivery before any picture exists. Local FFmpeg
only: no model calls, so nothing goes to runs.jsonl. Output: outputs/radio/radio-<hash8>.mp4.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from pipeline import narration
from pipeline.common import config, storyboard
from pipeline.common.cache import cache_key, output_path

STAGE = "radio"
SAMPLE_RATE = 48000
LEAD_IN_S = 1.0  # black and music before the first line
# Stand-in score until music.py exists: a quiet A minor drone (A2, E3, A3) with a slow swell.
DRONE = "0.30*sin(2*PI*110*t)+0.20*sin(2*PI*164.81*t)+0.12*sin(2*PI*220*t)"
MUSIC_GAIN = 0.1
# Music ducks under the voice: the FFmpeg cookbook's "natural" preset, as planned for assemble.py.
DUCK = "threshold=0.02:ratio=6:attack=300:release=1500"


def filtergraph(durations: list[float], total: float) -> str:
    n = len(durations)
    voice = [
        f"[{i}:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=mono,"
        f"apad=whole_dur={d},atrim=duration={d}[v{i}]"
        for i, d in enumerate(durations)
    ]
    lead_ms = int(LEAD_IN_S * 1000)
    return ";".join([
        *voice,
        "".join(f"[v{i}]" for i in range(n))
        + f"concat=n={n}:v=0:a=1,adelay={lead_ms},apad=whole_dur={total}[voice]",
        f"[{n}:a]tremolo=f=0.1:d=0.3,afade=t=in:d=3,afade=t=out:st={total - 3}:d=3,"
        f"volume={MUSIC_GAIN}[music]",
        "[voice]asplit=2[vo][sc]",
        f"[music][sc]sidechaincompress={DUCK}[ducked]",
        f"[vo][ducked]amix=inputs=2:normalize=0,loudnorm=I=-14:TP=-1,aresample={SAMPLE_RATE}[out]",
    ])


def command(wavs: list[Path], graph: str, total: float, out: Path) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for wav in wavs:
        cmd += ["-i", str(wav)]
    cmd += [
        "-f", "lavfi", "-i", f"aevalsrc=exprs={DRONE}:s={SAMPLE_RATE}:d={total}",
        "-f", "lavfi", "-i", f"color=c=black:s=1280x720:r=24:d={total}",
        "-filter_complex", graph,
        "-map", f"{len(wavs) + 1}:v", "-map", "[out]",
        "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ac", "2",
        "-t", f"{total}", "-movflags", "+faststart", "-f", "mp4", str(out),
    ]
    return cmd


def main() -> int:
    try:
        doc = storyboard.load()
    except storyboard.InvalidStoryboard as exc:
        print(exc)
        return 1
    wavs: list[Path] = []
    durations: list[float] = []
    for shot in doc["shots"]:
        wav = narration.wav_path(doc, shot)
        if not wav.exists() or shot["duration_s"] is None:
            print(f"{shot['id']}: no narration for its current text; run make narration")
            return 1
        wavs.append(wav)
        durations.append(shot["duration_s"])
    total = round(LEAD_IN_S + sum(durations) + doc["end_card"]["duration_s"], 2)
    graph = filtergraph(durations, total)
    out = output_path(STAGE, "radio", cache_key(STAGE, "ffmpeg", graph, None, {}, upstream=wavs), "mp4")
    rel = out.relative_to(config.ROOT)
    if out.exists():
        print(f"cache hit: {rel} ({total:.1f} s)")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    result = subprocess.run(command(wavs, graph, total, tmp), capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        print(f"ffmpeg failed ({result.returncode}):\n{result.stderr.strip()[-1500:]}")
        return 1
    os.replace(tmp, out)
    print(f"wrote {rel}: {total:.1f} s ({LEAD_IN_S:g} s lead-in + {len(wavs)} shots + "
          f"{doc['end_card']['duration_s']:g} s end card)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
