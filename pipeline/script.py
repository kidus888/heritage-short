"""Story notes -> storyboard draft, and per-shot Amharic re-translation. Gemini Flash.

  python -m pipeline.script draft [--force]     notes -> storyboard.json (one call, cached)
  python -m pipeline.script translate --shot s03  English line -> Amharic for one shot

Instructions, models and seeds come from story/script.json (this stage creates storyboard.json,
so its own settings cannot live there) and from storyboard.json's models.translate.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Callable

from pipeline.common import config, gemini, storyboard
from pipeline.common.cache import cache_key, output_path, write_atomic
from pipeline.common.retry import Result, call_with_fallback

STAGE = "script"
SCRIPT_CONFIG = config.ROOT / "story" / "script.json"

# Storyboard fields filled from story/script.json, not written by the model.
CODE_FILLED = {
    "meta": ["languages", "fps", "aspect_ratios", "provenance"],
    "shot": ["seed", "duration_s"],
    "music": ["instrumental", "seed"],
    "end_card": ["duration_s"],
}


def relative(path: Path) -> str:
    return str(path.relative_to(config.ROOT))


def load_config() -> dict[str, Any]:
    return json.loads(SCRIPT_CONFIG.read_text(encoding="utf-8"))


# Schema keywords not sent to Gemini. Its constrained decoding rejects schemas with much text,
# array length limits or number bounds ("too many states"); make validate enforces them instead.
NOT_SENT = {"$schema", "$id", "$defs", "title", "description", "pattern", "const", "uniqueItems",
            "minItems", "maxItems", "minimum", "maximum", "minLength", "maxLength"}


def draft_schema(full: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The part of the storyboard the model writes: (schema for Gemini, field notes for the prompt).

    The field notes are the schema's descriptions, so the guidance and the contract stay in one file.
    """
    defs = full.get("$defs", {})

    def resolve(node: dict[str, Any]) -> dict[str, Any]:
        while "$ref" in node:
            node = defs[node["$ref"].rsplit("/", 1)[-1]]
        return copy.deepcopy(node)

    def drop(obj: dict[str, Any], keys: list[str]) -> None:
        for key in keys:
            obj["properties"].pop(key)
            obj["required"].remove(key)

    schema = resolve(full)
    drop(schema, ["models"])
    props = schema["properties"]
    props["shots"]["items"] = resolve(props["shots"]["items"])
    drop(props["meta"], CODE_FILLED["meta"])
    drop(props["shots"]["items"], CODE_FILLED["shot"])
    drop(props["music"], CODE_FILLED["music"])
    drop(props["end_card"], CODE_FILLED["end_card"])

    notes: list[str] = []

    def strip(node: dict[str, Any], path: str) -> dict[str, Any]:
        node = resolve(node)
        if path and "description" in node:
            notes.append(f"- {path}: {node['description']}")
        out = {k: v for k, v in node.items() if k not in NOT_SENT and k not in ("properties", "items")}
        if "properties" in node:
            out["properties"] = {name: strip(sub, f"{path}.{name}" if path else name)
                                 for name, sub in node["properties"].items()}
        if "items" in node:
            out["items"] = strip(node["items"], f"{path}[]")
        return out

    return strip(schema, ""), "\n".join(notes)


def assemble(written: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge the model's draft with the code-filled defaults into a full storyboard."""
    defaults = cfg["storyboard_defaults"]
    shots = [
        {**shot, "id": f"s{i:02d}", "seed": cfg["shot_seed_base"] + i, "duration_s": None}
        for i, shot in enumerate(written["shots"], start=1)
    ]
    return {
        "meta": {**written["meta"], **defaults["meta"]},
        "models": defaults["models"],
        "shots": shots,
        "music": {**written["music"], **defaults["music"]},
        "end_card": {**written["end_card"], **defaults["end_card"]},
    }


def run_text(task: dict[str, Any], prompt: str, *, shot_id: str, out: Path,
             system: str, json_schema: dict[str, Any] | None = None) -> None:
    """One cached-by-caller Gemini call with model fallback; writes the reply to out."""
    client = gemini.client()
    models = [task["model"], *task["fallback_models"]]

    def make_call(model: str) -> Callable[[], Result[str]]:
        def call() -> Result[str]:
            r = gemini.generate_text(client, model, prompt, params=task["params"], seed=task.get("seed"),
                                     system_instruction=system, json_schema=json_schema)
            text = r.value
            if json_schema is not None:  # fail fast (no retry) on malformed JSON
                text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
            write_atomic(out, (text + "\n").encode("utf-8"))
            r.extra["output"] = relative(out)
            return r
        return call

    r = call_with_fallback(make_call, models=models, stage=STAGE, shot_id=shot_id,
                           provider=task["provider"], params=task["params"], seed=task.get("seed"))
    cost = "n/a" if r.cost_equiv_usd is None else f"${r.cost_equiv_usd:.6f}"
    print(f"called {r.model}: attempt {r.attempt}, {r.latency_s:.1f} s, {cost} -> {relative(out)}")


def draft(force: bool) -> int:
    cfg = load_config()
    task = cfg["draft"]
    notes_path = config.ROOT / cfg["notes"]
    instructions = "\n".join(task["instructions"])
    models = [task["model"], *task["fallback_models"]]
    key = cache_key(STAGE, "|".join(models), instructions, task["seed"], task["params"],
                    upstream=[notes_path, storyboard.SCHEMA])
    out = output_path(STAGE, "draft", key, "json")
    if out.exists():
        print(f"cache hit: {relative(out)}")
    else:
        schema, field_notes = draft_schema(storyboard.load_schema())
        prompt = "Story notes:\n\n" + notes_path.read_text(encoding="utf-8")
        run_text(task, prompt, shot_id="draft", out=out, json_schema=schema,
                 system=f"{instructions}\n\nField notes\n{field_notes}")

    doc = assemble(json.loads(out.read_text(encoding="utf-8")), cfg)
    errors, warnings = storyboard.check(doc)
    for w in warnings:
        print(f"warn  {w}")
    for e in errors:
        print(f"error {e}")
    target = storyboard.STORYBOARD
    if target.exists() and not force:
        print(f"{target.name} exists and was not overwritten (use --force). Draft: {relative(out)}")
        return 1 if errors else 0
    storyboard.save(doc, target)
    print(f"wrote {target.name}: {len(doc['shots'])} shots, {storyboard.narration_syllables(doc)} Amharic syllables"
          + (f", {len(errors)} error(s) to fix" if errors else ""))
    return 1 if errors else 0


def translate(shot_id: str) -> int:
    cfg = load_config()
    doc = storyboard.load(rules=False)  # this command fixes narration errors, so tolerate them
    task = doc["models"]["translate"]
    shot = next((s for s in doc["shots"] if s["id"] == shot_id), None)
    if shot is None:
        print(f"no shot {shot_id} in {storyboard.STORYBOARD.name}")
        return 1
    instructions = "\n".join(cfg["translate"]["instructions"])
    context = "\n".join(f"{s['id']}: {s['narration']['en']}" for s in doc["shots"])
    prompt = (f"Film: {doc['meta']['title']}\n\nAll subtitle lines, for context:\n{context}\n\n"
              f"Translate {shot_id}:\n{shot['narration']['en']}")
    task = {**task, "seed": shot["seed"]}
    key = cache_key(STAGE, "|".join([task["model"], *task["fallback_models"]]),
                    instructions + "\n\n" + prompt, task["seed"], task["params"])
    out = output_path(STAGE, shot_id, key, "txt")
    if out.exists():
        print(f"cache hit: {relative(out)}")
    else:
        run_text(task, prompt, shot_id=shot_id, out=out, system=instructions)
    new = out.read_text(encoding="utf-8").strip()
    old = shot["narration"]["am"]
    if new == old:
        print(f"{shot_id}: Amharic unchanged")
        return 0
    shot["narration"]["am"] = new
    storyboard.save(doc)
    print(f"{shot_id} en: {shot['narration']['en']}\n{shot_id} am: {old}\n   -> {new}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Story notes -> storyboard, and per-shot translation.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_draft = sub.add_parser("draft", help="draft storyboard.json from the story notes")
    p_draft.add_argument("--force", action="store_true", help="overwrite an existing storyboard.json")
    p_tr = sub.add_parser("translate", help="re-translate one shot's English line into Amharic")
    p_tr.add_argument("--shot", required=True, help="shot id, e.g. s03")
    args = parser.parse_args()
    try:
        if args.command == "draft":
            return draft(args.force)
        return translate(args.shot)
    except Exception as exc:  # the full error is already in runs.jsonl
        cause = f" (cause: {type(exc.__cause__).__name__}: {exc.__cause__})" if exc.__cause__ else ""
        print(config.scrub(f"FAIL {type(exc).__name__}: {exc}{cause}")[:800])
        return 1


if __name__ == "__main__":
    sys.exit(main())
