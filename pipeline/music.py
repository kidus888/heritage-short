"""Score: ACE-Step 1.5 candidates on Kaggle from the storyboard's music section.

  python -m pipeline.music            make the candidates (cached), list them
  python -m pipeline.music --attach   wait for a job an earlier run already pushed

Caption, BPM, key, metre and seed come from storyboard.json `music`; model settings, code and
weight revisions from models.music.params. Pick a candidate by setting models.music.params.chosen
(1, 2 or 3); assemble.py uses candidate 1 until you do. One runs.jsonl line per Kaggle job.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from pipeline.common import config, ffmpeg, kaggle, storyboard
from pipeline.common.cache import cache_key, output_path
from pipeline.common.log import log_call

STAGE = "music"
RUNNER = config.ROOT / "kaggle_jobs" / "music.py"


def params(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["models"]["music"]["params"]


def duration_s(doc: dict[str, Any]) -> int:
    """Long enough to cover every shot, the end card and some lead-in and fade."""
    shots = [s["duration_s"] for s in doc["shots"]]
    if None in shots:
        raise ValueError("some shots have no duration_s: run make narration first")
    return math.ceil(sum(shots) + doc["end_card"]["duration_s"] + params(doc)["extra_s"])


def job(doc: dict[str, Any]) -> dict[str, Any]:
    p, m = params(doc), doc["music"]
    return {
        "music": {k: m[k] for k in ("caption", "bpm", "keyscale", "timesignature")},
        "seeds": [m["seed"] + i for i in range(p["batch_size"])],
        "duration": duration_s(doc),
        "inference_steps": p["inference_steps"],
        "config_path": p["config_path"],
    }


def candidates(doc: dict[str, Any]) -> list[Path]:
    """Paths of every candidate for the current storyboard (they may not exist yet)."""
    p, j = params(doc), job(doc)
    key = cache_key(STAGE, doc["models"]["music"]["model"], j["music"]["caption"], doc["music"]["seed"],
                    {**{k: v for k, v in j.items() if k != "music"}, **{k: j["music"][k] for k in ("bpm", "keyscale",
                     "timesignature")}, "code": p["code"], "weights": p["weights"]})
    return [output_path(STAGE, f"score_{i}", key, "wav") for i in range(1, p["batch_size"] + 1)]


def chosen(doc: dict[str, Any]) -> Path | None:
    """The candidate assemble.py should use: models.music.params.chosen, else the first."""
    paths = candidates(doc)
    pick = params(doc).get("chosen") or 1
    path = paths[pick - 1]
    return path if path.exists() else None


def generate(doc: dict[str, Any], attach: bool) -> int:
    p, task = params(doc), doc["models"]["music"]
    paths = candidates(doc)
    if all(path.exists() for path in paths):
        print("cache hit: " + ", ".join(config.rel(path) for path in paths))
        return 0
    payload = {"code": p["code"], "weights": p["weights"], "job": job(doc)}
    script_text = kaggle.job_script(RUNNER, payload)
    job_dir = kaggle.job_dir(STAGE, "music", script_text)
    print(f"ACE-Step job: {payload['job']['duration']} s x {p['batch_size']} candidates; "
          f"files in {config.rel(job_dir)}", flush=True)
    outcome = kaggle.run_job(script_text, filename=RUNNER.name, settings=p["kaggle"], output_dir=job_dir,
                             attach=attach)
    report, wall_s, job_error = outcome.report, outcome.wall_s, outcome.error
    log_params = {key: payload["job"][key] for key in ("duration", "inference_steps", "seeds")}
    common = dict(stage=STAGE, shot_id="score", provider=task["provider"], model=task["model"],
                  params=log_params, seed=doc["music"]["seed"], attempt=1)
    made = [job_dir / c["file"] for c in report.get("candidates", [])]
    if report.get("status") != "ok" or len(made) != len(paths) or not all(m.exists() for m in made):
        error = report.get("error") or job_error or "no candidates returned"
        log_call(**common, status="failed", latency_s=wall_s or 0.0, gpu_s=None, cost_equiv_usd=None,
                 error=config.scrub(str(error))[:500], job_wall_s=wall_s)
        print(f"FAILED: {error}"[:800])
        return 1
    for src, dest in zip(made, paths, strict=True):
        dest.parent.mkdir(parents=True, exist_ok=True)
        src.replace(dest)
    gpu_s = report.get("generate_s", 0.0) + report.get("load_s", 0.0)
    log_call(**common, status="ok", latency_s=gpu_s, gpu_s=gpu_s,
             cost_equiv_usd=config.gpu_cost([report.get("gpu", "")], gpu_s), outputs=[config.rel(d) for d in paths],
             generate_s=report.get("generate_s"), load_s=report.get("load_s"), setup=report.get("setup"),
             job_wall_s=wall_s, device=report.get("gpu"))
    print(f"ok on {report.get('gpu')}: generate {report.get('generate_s')} s, load {report.get('load_s')} s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ACE-Step 1.5 score candidates on Kaggle.")
    parser.add_argument("--attach", action="store_true", help="wait for the job an earlier run already pushed")
    args = parser.parse_args()
    try:
        doc = storyboard.load()
        code = generate(doc, args.attach)
        pick = params(doc).get("chosen")
        for i, path in enumerate(candidates(doc), start=1):
            if path.exists():
                mark = "  <- chosen" if pick == i else ""
                loud = ffmpeg.loudness(path)
                print(f"  {i}: {config.rel(path)}  {ffmpeg.duration(path):.1f} s  "
                      f"I: {loud['I']:.1f} LUFS  LRA: {loud['LRA']:.1f} LU{mark}")
    except (storyboard.InvalidStoryboard, ValueError, kaggle.KaggleError, ffmpeg.FFmpegError) as exc:
        print(f"FAIL {type(exc).__name__}: {exc}")
        return 1
    if pick is None:
        print("set models.music.params.chosen in storyboard.json to pick one (assemble uses 1 until then)")
    return code


if __name__ == "__main__":
    sys.exit(main())
