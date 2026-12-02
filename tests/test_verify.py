"""verify.py: the checks on the delivered films."""
from __future__ import annotations

import copy
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from pipeline import verify

# ffprobe's answer for the committed 16:9 film.
GOOD: dict[str, Any] = {
    "format": {"duration": "81.667000"},
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 720, "r_frame_rate": "24/1"},
        {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2},
    ],
}


def failed(info: dict[str, Any], planned_s: float = 81.667) -> list[str]:
    checks = verify.stream_checks("16x9", info, size=(1280, 720), fps=24, planned_s=planned_s)
    return [c.name for c in checks if not c.ok]


def changed(path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    info = copy.deepcopy(GOOD)
    node = info
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return info


def test_a_good_film_passes() -> None:
    assert failed(GOOD) == []


@pytest.mark.parametrize("path, value, check", [
    (("format", "duration"), "95.0", "length"),         # over the 60-90 s brief
    (("format", "duration"), "82.2", "length"),         # not what assemble planned
    (("streams", 0, "width"), 1920, "video"),
    (("streams", 0, "r_frame_rate"), "25/1", "video"),
    (("streams", 0, "r_frame_rate"), "0/0", "video"),   # unknown rate: a failure, not a crash
    (("streams", 0, "codec_name"), "hevc", "video"),
    (("streams", 1, "sample_rate"), "44100", "audio"),
    (("streams", 1, "channels"), 1, "audio"),
])
def test_each_problem_fails_its_check(path: tuple[Any, ...], value: Any, check: str) -> None:
    assert failed(changed(path, value)) == [check]


def test_container_rounding_is_tolerated() -> None:
    assert failed(changed(("format", "duration"), "81.700"), planned_s=81.667) == []


def test_missing_streams_fail() -> None:
    assert failed({"format": {"duration": "81.667"}, "streams": []}) == ["video", "audio"]


@pytest.mark.parametrize("loud, bad", [
    ({"I": -14.1, "true_peak": -1.2}, []),
    ({"I": -13.0, "true_peak": -1.2}, []),            # the edge of +-1 LU
    ({"I": -15.5, "true_peak": -1.2}, ["loudness"]),
    ({"I": -14.0, "true_peak": -0.8}, ["true peak"]),  # FAILURES.md #18
])
def test_loudness(loud: dict[str, float], bad: list[str]) -> None:
    assert [c.name for c in verify.loudness_checks("16x9", loud) if not c.ok] == bad


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
def test_probe_reads_a_real_file(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=24:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
                    "-ac", "2", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(clip)],
                   check=True)
    # Right picture and sound; only the length is outside the brief.
    assert failed(verify.probe(clip), planned_s=2.0) == ["length"]
