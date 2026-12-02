"""common/ffmpeg.py, on tiny files FFmpeg generates itself (lavfi), so no committed media is needed."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pipeline.common import ffmpeg

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")

TONE = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3"]


def tone(tmp_path: Path) -> Path:
    return ffmpeg.write([*TONE, "-c:a", "pcm_s16le"], tmp_path / "tone.wav")


def test_write_makes_the_file_and_leaves_no_temporary(tmp_path: Path) -> None:
    out = tone(tmp_path)
    assert out == tmp_path / "tone.wav" and out.stat().st_size > 0
    assert [p.name for p in tmp_path.iterdir()] == ["tone.wav"]


def test_a_failed_write_leaves_nothing_behind(tmp_path: Path) -> None:
    # FFmpeg has already created the file when the header fails (PCM in an MP3 file): an empty tmp-bad.mp3.
    out = tmp_path / "sub" / "bad.mp3"
    with pytest.raises(ffmpeg.FFmpegError, match="ffmpeg failed"):
        ffmpeg.write([*TONE, "-c:a", "pcm_s16le", "-f", "mp3"], out)
    assert list(out.parent.iterdir()) == []  # neither bad.mp3 nor tmp-bad.mp3: the cache cannot mistake it


def test_duration(tmp_path: Path) -> None:
    assert ffmpeg.duration(tone(tmp_path)) == pytest.approx(3.0, abs=0.01)


def test_probe_of_a_missing_file_is_an_ffmpeg_error(tmp_path: Path) -> None:
    with pytest.raises(ffmpeg.FFmpegError, match="ffprobe failed on nothing.wav"):
        ffmpeg.probe(tmp_path / "nothing.wav", "format=duration")


def test_loudness(tmp_path: Path) -> None:
    path = tone(tmp_path)
    plain = ffmpeg.loudness(path)
    assert set(plain) == {"I", "LRA"}
    assert -25 < plain["I"] < -10  # FFmpeg's sine source is at 1/8 full scale
    full = ffmpeg.loudness(path, true_peak=True)
    assert full["I"] == plain["I"]
    assert -20 < full["true_peak"] < -15  # 1/8 full scale is -18 dBTP
    assert full["max_short_term"] >= full["I"] - 1
