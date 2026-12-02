"""storyboard.check: the schema plus the rules a schema cannot express (make validate)."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pipeline.common import storyboard

Doc = dict[str, Any]


def test_committed_storyboard_has_no_errors(doc: Doc) -> None:
    errors, _ = storyboard.check(doc)
    assert errors == []


def test_syllables_count_ethiopic_letters_only() -> None:
    assert storyboard.syllables("ሰላም") == 3
    assert storyboard.syllables("ሰላም። ነው፣") == 5      # Ethiopic punctuation is not a syllable
    assert storyboard.syllables("ሰላም <break time='1s'/> ነው") == 5  # tags are not spoken


def test_spoken_drops_tags() -> None:
    assert "<" not in storyboard.spoken("ሰላም <pause> ነው")


def swap_first_two_ids(d: Doc) -> None:
    d["shots"][0]["id"], d["shots"][1]["id"] = d["shots"][1]["id"], d["shots"][0]["id"]


def unknown_character(d: Doc) -> None:
    d["shots"][1]["characters"].append("uncle")


def latin_in_amharic(d: Doc) -> None:
    d["shots"][2]["narration"]["am"] += " ok"


def hebrew_in_amharic(d: Doc) -> None:  # FAILURES.md #3
    d["shots"][2]["narration"]["am"] += " שלום"


def no_ethiopic(d: Doc) -> None:
    d["shots"][2]["narration"]["am"] = "123"


@pytest.mark.parametrize("mutate, expected", [
    (swap_first_two_ids, "shot ids must run"),
    (unknown_character, "unknown characters ['uncle']"),
    (latin_in_amharic, "non-Ethiopic letters"),
    (hebrew_in_amharic, "non-Ethiopic letters"),
    (no_ethiopic, "has no Ethiopic script"),
])
def test_rule_errors(doc: Doc, mutate: Callable[[Doc], None], expected: str) -> None:
    mutate(doc)
    errors, _ = storyboard.check(doc)
    assert any(expected in e for e in errors), errors


def test_schema_errors_come_first_and_alone(doc: Doc) -> None:
    del doc["shots"][0]["seed"]
    latin_in_amharic(doc)  # a rule error too, but the rules are skipped while the structure is broken
    errors, warnings = storyboard.check(doc)
    assert errors and all("seed" in e for e in errors)
    assert warnings == []


def long_subtitle(d: Doc) -> None:
    d["shots"][0]["narration"]["en"] = "word " * 40


def same_move_twice(d: Doc) -> None:
    d["shots"][1]["fallback"] = d["shots"][0]["fallback"]


def close_opening(d: Doc) -> None:
    d["shots"][0]["shot_size"] = "close-up"


def too_much_narration(d: Doc) -> None:
    d["shots"][0]["narration"]["am"] = "ሰላም " * 150


@pytest.mark.parametrize("mutate, expected", [
    (long_subtitle, "s01: subtitle is"),
    (same_move_twice, "s01/s02: same Ken Burns fallback"),
    (close_opening, "s01 is not a wide establishing shot"),
    (too_much_narration, "Amharic syllables"),
])
def test_rule_warnings(doc: Doc, mutate: Callable[[Doc], None], expected: str) -> None:
    _, before = storyboard.check(doc)
    mutate(doc)
    errors, warnings = storyboard.check(doc)
    assert errors == []
    new = [w for w in warnings if w not in before]
    assert any(expected in w for w in new), new


def test_load_refuses_an_invalid_storyboard(doc: Doc, tmp_path: Path) -> None:
    latin_in_amharic(doc)
    path = tmp_path / "storyboard.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(storyboard.InvalidStoryboard, match="non-Ethiopic"):
        storyboard.load(path)
    # `script translate` repairs narration, so it loads with the schema check only.
    assert storyboard.load(path, rules=False)["shots"][2]["narration"]["am"].endswith(" ok")


def test_save_round_trips_amharic(doc: Doc, tmp_path: Path) -> None:
    path = tmp_path / "storyboard.json"
    storyboard.save(doc, path)
    text = path.read_text(encoding="utf-8")
    assert doc["shots"][0]["narration"]["am"] in text  # stored as Ethiopic, not \u escapes
    assert json.loads(text) == doc
