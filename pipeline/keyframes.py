"""Keyframes: one reference image per character first, then one keyframe per shot. FLUX.2 on Cloudflare.

  python -m pipeline.keyframes                     references, every keyframe, then a contact sheet
  python -m pipeline.keyframes --shot s03          one keyframe (and the references it needs)
  python -m pipeline.keyframes --ref grandmother   one character reference

Prompt templates, sizes and reference seeds live in models.keyframes.params; each keyframe uses
its shot's seed. For a different image, change the seed in storyboard.json: the old file stays
in outputs/keyframes/ under its own hash.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from pipeline.common import cloudflare, config, storyboard
from pipeline.common.cache import cache_key, output_path, write_atomic
from pipeline.common.retry import Result, call_with_fallback

STAGE = "keyframes"
IMAGE_EXTS = {".jpg", ".png", ".webp"}
CELL_W, CELL_H, COLS = 640, 352, 3  # contact sheet: keyframes at half size, three per row


def task(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["models"]["keyframes"]


def models(doc: dict[str, Any]) -> list[str]:
    return [task(doc)["model"], *task(doc)["fallback_models"]]


def rel(path: Path) -> str:
    return str(path.relative_to(config.ROOT))


def tidy(text: str) -> str:
    return " ".join(text.split())


def find(name: str, key: str) -> Path | None:
    """The cached image for this key. The extension is whatever the API returned."""
    hits = [p for p in (config.OUTPUTS / STAGE).glob(f"{name}-{key[:8]}.*") if p.suffix in IMAGE_EXTS]
    return hits[0] if hits else None


# A request is (name, prompt, seed, size fields, reference images); its cache key follows from it.
Request = tuple[str, str, int, dict[str, Any], list[Path]]


def key_of(doc: dict[str, Any], req: Request) -> str:
    _, prompt, seed, fields, refs = req
    return cache_key(STAGE, "|".join(models(doc)), prompt, seed, fields, upstream=refs)


def ref_request(doc: dict[str, Any], cid: str) -> Request:
    p = task(doc)["params"]["reference"]
    meta = doc["meta"]
    desc = next(c["description"] for c in meta["characters"] if c["id"] == cid)
    prompt = tidy(p["prompt"].format(description=desc, lighting=meta["lighting"], style=meta["style_block"]))
    return f"ref_{cid}", prompt, p["seeds"][cid], {"width": p["width"], "height": p["height"]}, []


def ref_path(doc: dict[str, Any], cid: str) -> Path | None:
    return find(f"ref_{cid}", key_of(doc, ref_request(doc, cid)))


def reference_ids(doc: dict[str, Any], shot: dict[str, Any]) -> list[str]:
    """Characters whose reference image goes with this shot (none in shots too wide to see faces)."""
    if shot["shot_size"] in task(doc)["params"]["no_references_for"]:
        return []
    return list(shot["characters"])


def shot_request(doc: dict[str, Any], shot: dict[str, Any], refs: list[Path]) -> Request:
    p = task(doc)["params"]
    meta = doc["meta"]
    desc = {c["id"]: c["description"] for c in meta["characters"]}
    cast = ""
    if shot["characters"]:
        template = p["cast_with_references"] if refs else p["cast_without_references"]
        cast = template.format(descriptions=" ".join(desc[c] for c in shot["characters"]))
    prompt = tidy(p["prompt"].format(image_prompt=shot["image_prompt"], cast=cast,
                                     lighting=meta["lighting"], style=meta["style_block"]))
    return shot["id"], prompt, shot["seed"], {"width": p["width"], "height": p["height"]}, refs


def keyframe_path(doc: dict[str, Any], shot: dict[str, Any]) -> Path | None:
    """This shot's keyframe for the current storyboard, or None. shots.py finds it the same way."""
    refs = [ref_path(doc, c) for c in reference_ids(doc, shot)]
    if any(r is None for r in refs):
        return None
    return find(shot["id"], key_of(doc, shot_request(doc, shot, refs)))  # type: ignore[arg-type]


def generate(doc: dict[str, Any], req: Request) -> tuple[Path, float]:
    name, prompt, seed, fields, refs = req
    key = key_of(doc, req)
    cached = find(name, key)
    if cached is not None:
        print(f"{name:<18} cache hit: {rel(cached)}")
        return cached, 0.0
    t = task(doc)

    def make_call(model: str) -> Callable[[], Result[Path]]:
        def call() -> Result[Path]:
            image = cloudflare.flux(model, {"prompt": prompt, "seed": seed, **fields}, refs)
            out = output_path(STAGE, name, key, cloudflare.image_ext(image))
            write_atomic(out, image)
            cost = config.flux_klein_cost(fields["width"], fields["height"], len(refs))
            return Result(out, cost, extra={"output": rel(out), "bytes": len(image),
                                            "references": [rel(r) for r in refs]})
        return call

    r = call_with_fallback(make_call, models=models(doc), stage=STAGE, shot_id=name,
                           provider=t["provider"], params=fields, seed=seed)
    cost = r.cost_equiv_usd or 0.0
    print(f"{name:<18} called {r.model}: attempt {r.attempt}, {r.latency_s:.1f} s, ${cost:.6f}, "
          f"{len(refs)} ref(s) -> {rel(r.value)}")
    return r.value, cost


def contact_sheet(refs: list[Path], frames: list[Path]) -> Path:
    """References on the top row, then keyframes three per row, each with the 9:16 centre crop outlined."""
    key = cache_key(STAGE, "ffmpeg", f"contact {CELL_W}x{CELL_H}x{COLS}", None, {}, upstream=refs + frames)
    out = output_path(STAGE, "contact", key, "jpg")
    if out.exists():
        return out
    filters, layout = [], []
    for i in range(len(refs)):
        filters.append(f"[{i}:v]scale={CELL_H}:{CELL_H},setsar=1,format=yuv420p[c{i}]")
        layout.append(f"{i * CELL_H}_0")
    for j in range(len(frames)):
        k = len(refs) + j
        filters.append(f"[{k}:v]scale={CELL_W}:{CELL_H},setsar=1,"
                       f"drawbox=x=(iw-ih*9/16)/2:y=0:w=ih*9/16:h=ih:color=white@0.8:t=2,format=yuv420p[c{k}]")
        layout.append(f"{(j % COLS) * CELL_W}_{CELL_H * (1 + j // COLS)}")
    n = len(refs) + len(frames)
    filters.append("".join(f"[c{i}]" for i in range(n))
                   + f"xstack=inputs={n}:layout={'|'.join(layout)}:fill=black,format=yuvj420p[out]")
    tmp = out.with_name("tmp-" + out.name)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for path in refs + frames:
        cmd += ["-i", str(path)]
    cmd += ["-filter_complex", ";".join(filters), "-map", "[out]", "-frames:v", "1", "-update", "1",
            "-q:v", "3", str(tmp)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed ({result.returncode}): {result.stderr.strip()[-800:]}")
    tmp.replace(out)
    return out


def run(only_shot: str | None, only_ref: str | None) -> int:
    doc = storyboard.load()
    shots = [s for s in doc["shots"] if only_shot is None or s["id"] == only_shot]
    if only_ref is not None:
        shots = []
    if not shots and only_ref is None:
        print(f"no shot {only_shot} in {storyboard.STORYBOARD.name}")
        return 1
    every = [c["id"] for c in doc["meta"]["characters"]]
    if only_ref is not None:
        if only_ref not in every:
            print(f"no character {only_ref}; characters are {', '.join(every)}")
            return 1
        wanted = [only_ref]
    elif only_shot is not None:
        wanted = reference_ids(doc, shots[0])
    else:
        wanted = every

    spent, failed = 0.0, []
    refs: dict[str, Path] = {}
    for cid in wanted:
        try:
            refs[cid], cost = generate(doc, ref_request(doc, cid))
            spent += cost
        except Exception as exc:  # the full error is already in runs.jsonl
            print(config.scrub(f"ref_{cid:<14} FAIL {type(exc).__name__}: {exc}")[:500])
            failed.append(f"ref_{cid}")
    frames: list[Path] = []
    for shot in shots:
        need = reference_ids(doc, shot)
        missing = [c for c in need if c not in refs]
        if missing:
            print(f"{shot['id']:<18} skipped: no reference for {', '.join(missing)}")
            failed.append(shot["id"])
            continue
        try:
            path, cost = generate(doc, shot_request(doc, shot, [refs[c] for c in need]))
            frames.append(path)
            spent += cost
        except Exception as exc:
            print(config.scrub(f"{shot['id']:<18} FAIL {type(exc).__name__}: {exc}")[:500])
            failed.append(shot["id"])

    if spent:
        print(f"spent ${spent:.6f} (~{spent / config.CLOUDFLARE_USD_PER_NEURON:.0f} neurons of the "
              f"10,000 free per day)")
    if only_shot is None and only_ref is None and not failed:
        sheet = contact_sheet([refs[c] for c in every], frames)
        print(f"contact sheet: {rel(sheet)}\n  top row: {', '.join(every)}; then "
              f"{shots[0]['id']}-{shots[-1]['id']} left to right; white box = 9:16 crop")
    if failed:
        print(f"failed: {', '.join(failed)}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Character references, then one keyframe per shot (FLUX.2).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--shot", help="only this shot, e.g. s03")
    group.add_argument("--ref", help="only this character's reference, e.g. grandmother")
    args = parser.parse_args()
    try:
        return run(args.shot, args.ref)
    except storyboard.InvalidStoryboard as exc:
        print(exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
