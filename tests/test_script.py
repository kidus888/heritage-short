"""script.py: the schema sent to Gemini, and merging its draft with the code-filled fields."""
from __future__ import annotations

from typing import Any

from pipeline import script
from pipeline.common import storyboard


def walk(node: dict[str, Any], path: str = "") -> list[tuple[str, dict[str, Any]]]:
    """Every schema node with its path. Property names are not keywords, so they are not checked."""
    out = [(path, node)]
    for name, sub in node.get("properties", {}).items():
        out += walk(sub, f"{path}.{name}")
    if "items" in node:
        out += walk(node["items"], f"{path}[]")
    return out


def test_draft_schema_sends_no_keyword_gemini_rejects() -> None:
    # FAILURES.md #2: constrained decoding refused the full schema ("too many states").
    schema, _ = script.draft_schema(storyboard.load_schema())
    for path, node in walk(schema):
        assert not set(node) & script.NOT_SENT, path
        assert "$ref" not in node, path


def test_draft_schema_leaves_out_the_code_filled_fields() -> None:
    schema, _ = script.draft_schema(storyboard.load_schema())
    props = schema["properties"]
    assert "models" not in props
    for section, fields in [("meta", script.CODE_FILLED["meta"]), ("music", script.CODE_FILLED["music"]),
                            ("end_card", script.CODE_FILLED["end_card"])]:
        assert not set(fields) & set(props[section]["properties"]), section
        assert not set(fields) & set(props[section]["required"]), section
    shot = props["shots"]["items"]
    assert not set(script.CODE_FILLED["shot"]) & set(shot["properties"])


def test_field_notes_come_from_the_schema_descriptions() -> None:
    _, notes = script.draft_schema(storyboard.load_schema())
    lines = notes.splitlines()
    assert lines and all(line.startswith("- ") for line in lines)


def test_assemble_fills_ids_seeds_and_defaults(committed_doc: dict[str, Any]) -> None:
    cfg = script.load_config()
    # What the model writes: the storyboard without the code-filled fields.
    written = {
        "meta": {k: v for k, v in committed_doc["meta"].items() if k not in script.CODE_FILLED["meta"]},
        "shots": [{k: v for k, v in s.items() if k not in ("id", *script.CODE_FILLED["shot"])}
                  for s in committed_doc["shots"]],
        "music": {k: v for k, v in committed_doc["music"].items() if k not in script.CODE_FILLED["music"]},
        "end_card": {k: v for k, v in committed_doc["end_card"].items()
                     if k not in script.CODE_FILLED["end_card"]},
    }
    doc = script.assemble(written, cfg)
    n = len(doc["shots"])
    assert [s["id"] for s in doc["shots"]] == [f"s{i:02d}" for i in range(1, n + 1)]
    assert [s["seed"] for s in doc["shots"]] == [cfg["shot_seed_base"] + i for i in range(1, n + 1)]
    assert all(s["duration_s"] is None for s in doc["shots"])  # narration.py measures them
    assert doc["models"] == cfg["storyboard_defaults"]["models"]
    assert storyboard.schema_errors(doc) == []
