"""assemble.py's timeline, music envelope and subtitles. Uses the committed storyboard and narration WAVs."""
from __future__ import annotations

import re
from typing import Any

import pytest

from pipeline import assemble, shots
from pipeline.radio import LEAD_IN_S

Doc = dict[str, Any]


def at(expr: str, t: float) -> float:
    """Evaluate one of envelope()'s FFmpeg expressions at time t."""
    env = {"if_": lambda cond, a, b: a if cond else b, "lt": lambda x, y: x < y, "t": t}
    return float(eval(expr.replace("if(", "if_("), {"__builtins__": {}}, env))  # noqa: S307 (our own expression)


def test_envelope_is_piecewise_linear_through_the_points() -> None:
    expr = assemble.envelope([(0.0, 0.0), (2.0, 1.0), (4.0, 1.0), (5.0, 0.0)])
    for t, gain in [(0, 0), (1, 0.5), (2, 1), (3, 1), (4.5, 0.5), (5, 0), (9, 0)]:
        assert at(expr, t) == pytest.approx(gain, abs=1e-3), t


def test_envelope_skips_zero_length_segments() -> None:
    expr = assemble.envelope([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (2.0, 1.0)])
    assert "/0.000" not in expr  # no division by a zero-length segment
    assert at(expr, 1.5) == pytest.approx(1.0)


@pytest.mark.parametrize("seconds, stamp", [(0, "0:00:00.00"), (3723.456, "1:02:03.46"), (59.999, "0:01:00.00")])
def test_ass_time(seconds: float, stamp: str) -> None:
    assert assemble.ass_time(seconds) == stamp


def test_timeline_is_contiguous_and_frame_exact(doc: Doc) -> None:
    tl = assemble.timeline(doc)
    assert tl[0][1] == LEAD_IN_S
    for (shot, start, length), (_, nxt, _) in zip(tl, tl[1:]):
        assert nxt == pytest.approx(start + length)
        assert length == shots.frames(doc, shot) / doc["meta"]["fps"]


def test_film_length_is_shots_plus_card_and_credits(doc: Doc) -> None:
    shot, start, length = assemble.timeline(doc)[-1]
    credits = assemble.CREDITS_S if doc["end_card"].get("credits") else 0.0
    expected = start + length + doc["end_card"]["duration_s"] + credits
    assert assemble.total_s(doc) == pytest.approx(expected, abs=0.0005)  # total_s rounds to milliseconds
    assert 60 <= assemble.total_s(doc) <= 90  # the brief


def test_music_starts_and_ends_silent(doc: Doc) -> None:
    points = assemble.music_points(doc)
    assert points[0] == (0.0, 0.0)
    assert points[-1] == (assemble.total_s(doc), 0.0)
    times = [t for t, _ in points]
    assert times == sorted(times)


@pytest.mark.parametrize("fmt", list(assemble.FORMATS))
def test_cues_fit_and_never_overlap(doc: Doc, fmt: str) -> None:
    chars = assemble.FORMATS[fmt]["chars"]
    cues = assemble.cues(doc, chars)  # type: ignore[arg-type]
    shot, start, length = assemble.timeline(doc)[-1]
    for a, b, text in cues:
        assert a < b
        lines = text.split("\n")
        assert len(lines) <= 2 and all(len(line) <= chars for line in lines), text
    for (_, end, _), (nxt, _, _) in zip(cues, cues[1:]):
        assert end <= nxt + 1e-9
    assert cues[0][0] >= LEAD_IN_S
    assert cues[-1][1] <= start + length  # the last line is off screen before the end card


def test_srt_is_numbered_and_well_formed(doc: Doc) -> None:
    blocks = assemble.srt(doc).strip().split("\n\n")
    stamp = r"\d\d:\d\d:\d\d,\d\d\d"
    for i, block in enumerate(blocks, start=1):
        number, times, *text = block.split("\n")
        assert number == str(i)
        assert re.fullmatch(f"{stamp} --> {stamp}", times)
        assert text


def test_ass_has_every_cue_plus_the_end_card(doc: Doc) -> None:
    fmt = assemble.FORMATS["16x9"]
    text = assemble.ass(doc, fmt)
    dialogues = [line for line in text.splitlines() if line.startswith("Dialogue:")]
    extra = 2 if doc["end_card"].get("credits") else 1
    assert len(dialogues) == len(assemble.cues(doc, fmt["chars"])) + extra  # type: ignore[arg-type]
    assert f"PlayResX: {fmt['size'][0]}" in text  # type: ignore[index]
