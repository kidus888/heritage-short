"""Shots: one video clip per shot, exactly as long as its narration (shots[].duration_s).

  python -m pipeline.shots                 Ken Burns clip for every shot, plus any Wan clips already made
  python -m pipeline.shots --shot s03      one shot
  python -m pipeline.shots wan             Wan 2.2 on Kaggle for models.shots.params.wan_shots, then fit them

Every shot gets a Ken Burns clip: FFmpeg zoompan over its keyframe, moving as shot.fallback says.
Shots listed in wan_shots use their Wan clip instead once it exists; it is slowed to the shot length.
Settings (sizes, steps, negative prompt, code and weight revisions) live in models.shots.params.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from pipeline import keyframes
from pipeline.common import config, kaggle, storyboard
from pipeline.common.cache import cache_key, output_path
from pipeline.common.log import log_call

STAGE = "shots"
RUNNER = config.ROOT / "kaggle_jobs" / "wan_shots.py"
WAN_KEYS = ("size", "frame_num", "sample_steps", "fallback_max_area", "dtype", "prompt",
            "negative_prompt", "code", "weights")


def params(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["models"]["shots"]["params"]


def size(doc: dict[str, Any]) -> tuple[int, int]:
    w, h = params(doc)["size"].split("*")
    return int(w), int(h)


def rel(path: Path) -> str:
    return str(path.relative_to(config.ROOT))


def frames(doc: dict[str, Any], shot: dict[str, Any]) -> int:
    if shot["duration_s"] is None:
        raise ValueError(f"{shot['id']} has no duration_s: run make narration first")
    return round(shot["duration_s"] * doc["meta"]["fps"])


def keyframe(doc: dict[str, Any], shot: dict[str, Any]) -> Path:
    path = keyframes.keyframe_path(doc, shot)
    if path is None:
        raise FileNotFoundError(f"{shot['id']} has no keyframe for the current storyboard: run make keyframes")
    return path


def ffmpeg(args: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp-" + out.name)
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args, str(tmp)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[-800:]}")
    tmp.replace(out)


ENCODE = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-an"]


# --- Ken Burns ---------------------------------------------------------------------------------

def ken_burns_filter(doc: dict[str, Any], shot: dict[str, Any]) -> str:
    kb = params(doc)["ken_burns"]
    w, h = size(doc)
    n, z = frames(doc, shot), kb["zoom"]
    t = f"(on/{n - 1})"
    e = f"({t}*{t}*(3-2*{t}))"  # smoothstep: the move eases in and out
    cx, cy = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    zoom, x, y = {
        "push_in": (f"1+{z - 1:.4f}*{e}", cx, cy),
        "pull_out": (f"{z}-{z - 1:.4f}*{e}", cx, cy),
        "pan_left": (f"{z}", f"(iw-iw/zoom)*(1-{e})", cy),
        "pan_right": (f"{z}", f"(iw-iw/zoom)*{e}", cy),
    }[shot["fallback"]]
    # Upscaling first keeps zoompan's whole-pixel crop steps below one output pixel (no jitter).
    return (f"scale={w * kb['upscale']}:{h * kb['upscale']}:flags=lanczos,"
            f"zoompan=z='{zoom}':x='{x}':y='{y}':d={n}:s={w}x{h}:fps={doc['meta']['fps']},format=yuv420p")


def ken_burns(doc: dict[str, Any], shot: dict[str, Any]) -> Path:
    src = keyframe(doc, shot)
    vf = ken_burns_filter(doc, shot)
    out = output_path(STAGE, f"{shot['id']}_kb", cache_key(STAGE, "ffmpeg zoompan", vf, None, {}, upstream=[src]), "mp4")
    if not out.exists():
        ffmpeg(["-i", str(src), "-vf", vf, "-frames:v", str(frames(doc, shot)), "-r", str(doc["meta"]["fps"]),
                *ENCODE], out)
    return out


# --- Wan ---------------------------------------------------------------------------------------

def wan_prompt(doc: dict[str, Any], shot: dict[str, Any]) -> str:
    return params(doc)["prompt"].format(motion_prompt=shot["motion_prompt"], style=doc["meta"]["style_block"])


def wan_raw(doc: dict[str, Any], shot: dict[str, Any]) -> Path:
    """Where Wan's own clip for the current storyboard lives (it may not exist yet)."""
    p = params(doc)
    key = cache_key(STAGE, doc["models"]["shots"]["model"], wan_prompt(doc, shot), shot["seed"],
                    {k: p[k] for k in WAN_KEYS}, upstream=[keyframe(doc, shot)])
    return output_path(STAGE, f"{shot['id']}_wan", key, "mp4")


def seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def wan_fitted(doc: dict[str, Any], shot: dict[str, Any], raw: Path) -> Path:
    """Wan's ~5 s clip slowed to the shot length, with blended in-between frames."""
    w, h = size(doc)
    fps, n = doc["meta"]["fps"], frames(doc, shot)
    factor = (n / fps) / seconds(raw)
    # Wan's fallback size (960x512) is wider than the film (1280x704): cover the frame and crop
    # the sides, so the picture is not squeezed.
    vf = (f"setpts={factor:.5f}*PTS,framerate=fps={fps},"
          f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},"
          f"tpad=stop_mode=clone:stop_duration=1,format=yuv420p")
    out = output_path(STAGE, f"{shot['id']}_wanfit", cache_key(STAGE, "ffmpeg retime", vf, None, {}, upstream=[raw]),
                      "mp4")
    if not out.exists():
        ffmpeg(["-i", str(raw), "-vf", vf, "-frames:v", str(n), "-r", str(fps), *ENCODE], out)
    return out


def final_clip(doc: dict[str, Any], shot: dict[str, Any]) -> tuple[Path, str]:
    """The clip assemble.py uses for this shot, and where it came from."""
    if shot["id"] in params(doc)["wan_shots"]:
        raw = wan_raw(doc, shot)
        if raw.exists():
            return wan_fitted(doc, shot, raw), "wan"
    return ken_burns(doc, shot), "ken burns"


# Kaggle rejected a ~2 MB job script (400 on SaveKernel, 2026-11-26), so the keyframes travel as
# smaller JPEGs. The cache key still uses the original keyframe; this re-encode is deterministic.
PAYLOAD_JPEG_QUALITY = 4  # ffmpeg -q:v, 2 (best) .. 31


def payload_jpeg(path: Path) -> bytes:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
                           "-q:v", str(PAYLOAD_JPEG_QUALITY), "-f", "mjpeg", "pipe:1"], capture_output=True, check=True)
    return proc.stdout


def run_wan(doc: dict[str, Any], only: str | None, attach: bool = False) -> int:
    p, task = params(doc), doc["models"]["shots"]
    targets = [s for s in doc["shots"] if s["id"] in p["wan_shots"] and only in (None, s["id"])]
    pending = [s for s in targets if not wan_raw(doc, s).exists()]
    for s in targets:
        if s not in pending:
            print(f"{s['id']}  cache hit: {rel(wan_raw(doc, s))}")
    if not pending:
        return 0
    k = p["kaggle"]
    payload = {
        "code": p["code"], "weights": p["weights"],
        "params": {key: p[key] for key in ("size", "frame_num", "sample_steps", "fallback_max_area", "negative_prompt")},
        "budget_s": k["timeout_s"] - 900,
        "shots": [{"id": s["id"], "prompt": wan_prompt(doc, s), "seed": s["seed"],
                   "image_b64": base64.b64encode(payload_jpeg(keyframe(doc, s))).decode()} for s in pending],
    }
    # repr() of the JSON text is a valid Python string literal, so the images are base64-encoded once.
    script_text = RUNNER.read_text(encoding="utf-8").replace(
        "PAYLOAD = {}  # __PAYLOAD__", f"PAYLOAD = json.loads({json.dumps(payload)!r})")
    job_dir = config.OUTPUTS / STAGE / "kaggle" / f"wan-{hashlib.sha256(script_text.encode()).hexdigest()[:8]}"
    print(f"Wan job for {', '.join(s['id'] for s in pending)} ({len(script_text) // 1024} KiB script); "
          f"files in {rel(job_dir)}", flush=True)

    job_error, wall_s = None, None
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / RUNNER.name
        script.write_text(script_text, encoding="utf-8")
        try:
            if attach:  # the job was pushed by an earlier run: wait for it instead of pushing a copy
                job = kaggle.finish(k["slug"], accelerator=k["accelerator"], started=time.monotonic(),
                                    timeout_s=k["timeout_s"], output_dir=job_dir)
            else:
                job = kaggle.run_script(script, slug=k["slug"], accelerator=k["accelerator"],
                                        timeout_s=k["timeout_s"], internet=True, output_dir=job_dir,
                                        queue_timeout_s=k.get("queue_timeout_s"))
            wall_s = job.wall_s
        except kaggle.KaggleError as exc:
            job_error = config.scrub(str(exc))
            print(f"job failed: {job_error}"[:800])
    result_file = job_dir / "result.json"
    report = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
    if report.get("error"):
        print(f"job error: {report['error']}")

    failed = 0
    for s in pending:
        entry = report.get("shots", {}).get(s["id"], {})
        clip = job_dir / f"{s['id']}.mp4"
        common = dict(stage=STAGE, shot_id=s["id"], provider=task["provider"], model=task["model"],
                      params={key: p[key] for key in ("size", "frame_num", "sample_steps", "dtype")}, seed=s["seed"])
        if entry.get("status") == "ok" and clip.exists():
            raw = wan_raw(doc, s)
            raw.parent.mkdir(parents=True, exist_ok=True)
            clip.replace(raw)
            gpu_s = entry["seconds"]
            # One GPU did the work; the second T4 in the session sat idle and is not counted.
            log_call(**common, attempt=entry.get("attempt", 1), status="ok", latency_s=gpu_s, gpu_s=gpu_s,
                     cost_equiv_usd=config.gpu_cost([report.get("gpu", "Tesla T4")], gpu_s), output=rel(raw),
                     frame_num=entry.get("frame_num"), max_area=entry.get("max_area"),
                     peak_vram_gb=entry.get("peak_vram_gb"), job_wall_s=wall_s, setup=report.get("setup"))
            print(f"{s['id']}  ok: {gpu_s:.0f} s on the GPU, peak {entry.get('peak_vram_gb')} GB -> {rel(raw)}")
        else:
            failed += 1
            errors = [a.get("error") for a in entry.get("attempts", []) if a.get("error")]
            error = "; ".join(errors) or entry.get("status") or report.get("error") or job_error or "no result"
            log_call(**common, attempt=max(1, len(entry.get("attempts", []))), status="failed",
                     latency_s=sum(a.get("seconds", 0) for a in entry.get("attempts", [])), gpu_s=None,
                     cost_equiv_usd=None, error=config.scrub(str(error))[:500], job_wall_s=wall_s)
            print(f"{s['id']}  FAILED ({str(error)[:300]}); it keeps its Ken Burns clip")
    return 1 if failed else 0


def run(only: str | None) -> int:
    doc = storyboard.load()
    shots = [s for s in doc["shots"] if only in (None, s["id"])]
    if not shots:
        print(f"no shot {only} in {storyboard.STORYBOARD.name}")
        return 1
    print("shot  source      seconds  clip")
    for shot in shots:
        ken_burns(doc, shot)  # always made: it is every shot's fallback
        clip, source = final_clip(doc, shot)
        print(f"{shot['id']}   {source:<10}  {frames(doc, shot) / doc['meta']['fps']:7.2f}  {rel(clip)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="One clip per shot: Ken Burns locally, Wan 2.2 on Kaggle.")
    parser.add_argument("command", nargs="?", choices=["wan"], help="run the Wan shots on Kaggle")
    parser.add_argument("--shot", help="only this shot, e.g. s03")
    parser.add_argument("--attach", action="store_true",
                        help="with wan: wait for the job an earlier run already pushed instead of pushing again")
    args = parser.parse_args()
    try:
        if args.command == "wan":
            code = run_wan(storyboard.load(), args.shot, attach=args.attach)
            return run(args.shot) or code
        return run(args.shot)
    except (storyboard.InvalidStoryboard, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"FAIL {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
