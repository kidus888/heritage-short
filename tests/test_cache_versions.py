"""A reminder to bump a cache version when local code changes what it makes.

The cache key covers the storyboard and every input file, but not the code that turns them into an
output. Each output made by local code (FFmpeg) is pinned here to a fingerprint of that code. When the
code changes, this test fails and asks: does the output change?
  - yes: bump the version constant, so the old file is no longer a cache hit and gets re-made;
  - no (a refactor, a comment): leave the version and only update the fingerprint.
Model outputs (narration, keyframes, Wan clips, the score) are not here: re-making them costs quota.
"""
from __future__ import annotations

import hashlib
import inspect
from typing import Any

import pytest

from pipeline import assemble, keyframes, radio, shots
from pipeline.common import ffmpeg

RUNNER = [ffmpeg.run, ffmpeg.write]

# name: (where the version lives, current version, the code behind the output, its fingerprint)
PINNED: dict[str, tuple[str, int, list[Any], str]] = {
    "Ken Burns clips": ("shots.KEN_BURNS_VERSION", shots.KEN_BURNS_VERSION,
                        [shots.ken_burns_filter, shots.ken_burns, shots.ENCODE, *RUNNER], "1af46785a929"),
    "Wan clips retimed": ("shots.RETIME_VERSION", shots.RETIME_VERSION,
                          [shots.wan_fitted, shots.ENCODE, ffmpeg.duration, ffmpeg.probe, *RUNNER], "1a25c31a398f"),
    "contact sheet": ("keyframes.CONTACT_SHEET_VERSION", keyframes.CONTACT_SHEET_VERSION,
                      [keyframes.contact_sheet, *RUNNER], "1f6c03e7d59b"),
    "radio cut": ("radio.CACHE_VERSION", radio.CACHE_VERSION, [radio.command, radio.main, *RUNNER], "223b79506e7b"),
    "films": ("assemble.CACHE_VERSION", assemble.CACHE_VERSION,
              [assemble.timeline, assemble.total_s, assemble.voice_track, assemble.mix, assemble.render,
               assemble.srt, ffmpeg.loudness, *RUNNER], "87854d0272c3"),
}


def fingerprint(parts: list[Any]) -> str:
    text = "\n".join(inspect.getsource(p) if callable(p) else repr(p) for p in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@pytest.mark.parametrize("name", PINNED)
def test_code_behind_each_output_is_pinned(name: str) -> None:
    where, version, parts, pinned = PINNED[name]
    now = fingerprint(parts)
    assert now == pinned, (
        f"The code behind the {name} changed. If it changes the output, bump {where} to {version + 1}. "
        f"Either way, set this entry's fingerprint to {now!r} in tests/test_cache_versions.py.")
