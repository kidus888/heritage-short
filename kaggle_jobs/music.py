"""Runs ON KAGGLE (pushed by `python -m pipeline.music`): ACE-Step 1.5 score candidates.

pipeline/music.py replaces the PAYLOAD line with the music settings from storyboard.json.
ACE-Step needs Python 3.11-3.12 and the Kaggle image is 3.13, so uv builds a 3.11 environment
from ACE-Step's own uv.lock (--frozen). Weights come from a pinned Hugging Face revision.
The 5 Hz language model is not used: caption, BPM, key, metre and length are given.
Writes /kaggle/working/result.json and score-<n>.wav per candidate.
"""
import json
import os
import subprocess
import sys
import time
import traceback

PAYLOAD = {}  # __PAYLOAD__

UV = "uv==0.13.7"
STARTED = time.time()
WORK = "/kaggle/working"
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"
REPO = os.path.join(TMP, "ACE-Step-1.5")
report = {"setup": {}}

GEN = r'''
import json, os, shutil, sys, time
import torch
from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music

P = json.load(open(sys.argv[1]))
out = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__}
t = time.time()
dit = AceStepHandler()
msg, ok = dit.initialize_service(project_root=P["repo"], config_path=P["config_path"],
                                 device="cuda" if torch.cuda.is_available() else "cpu")
if not ok:
    raise RuntimeError(f"initialize_service failed: {msg}")
out["load_s"] = round(time.time() - t, 1)
m = P["music"]
params = GenerationParams(caption=m["caption"], lyrics="[Instrumental]", instrumental=True, bpm=m["bpm"],
                          keyscale=m["keyscale"], timesignature=m["timesignature"], duration=P["duration"],
                          inference_steps=P["inference_steps"], thinking=False, use_cot_metas=False,
                          use_cot_caption=False, use_cot_language=False)
config = GenerationConfig(batch_size=len(P["seeds"]), use_random_seed=False, seeds=P["seeds"], audio_format="wav")
t = time.time()
result = generate_music(dit, None, params, config, save_dir=P["save_dir"])
out["generate_s"] = round(time.time() - t, 1)
if not result.success:
    raise RuntimeError(f"generate_music failed: {result.error}")
out["candidates"] = []
for i, audio in enumerate(result.audios, start=1):
    dest = os.path.join(P["work"], f"score-{i}.wav")
    shutil.copy(audio["path"], dest)
    out["candidates"].append({"file": os.path.basename(dest), "seed": audio["params"].get("seed")})
json.dump(out, open(os.path.join(P["work"], "generate.json"), "w"), indent=2)
'''


def save():
    report["elapsed_s"] = round(time.time() - STARTED, 1)
    with open(os.path.join(WORK, "result.json"), "w") as f:
        json.dump(report, f, indent=2)


def log(msg):
    print(f"[{time.time() - STARTED:7.0f} s] {msg}", flush=True)


def step(name, fn):
    t = time.time()
    fn()
    report["setup"][name + "_s"] = round(time.time() - t, 1)
    log(f"{name} done in {time.time() - t:.0f} s")
    save()


def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def clone():
    run(["git", "clone", "-q", PAYLOAD["code"]["repo"], REPO])
    run(["git", "-C", REPO, "checkout", "-q", PAYLOAD["code"]["commit"]])


def environment():
    run([sys.executable, "-m", "pip", "install", "-q", UV])
    run(["uv", "sync", "--frozen", "--python", "3.11"], cwd=REPO)


def weights():
    from huggingface_hub import snapshot_download
    w = PAYLOAD["weights"]
    snapshot_download(w["repo"], revision=w["revision"], local_dir=os.path.join(REPO, "checkpoints"),
                      allow_patterns=[f"{folder}/*" for folder in w["folders"]])


def generate():
    job = {**PAYLOAD["job"], "repo": REPO, "work": WORK, "save_dir": os.path.join(TMP, "acestep-out")}
    with open(os.path.join(TMP, "job.json"), "w") as f:
        json.dump(job, f)
    with open(os.path.join(REPO, "heritage_gen.py"), "w") as f:
        f.write(GEN)
    run(["uv", "run", "--frozen", "--no-sync", "python", "heritage_gen.py", os.path.join(TMP, "job.json")], cwd=REPO)
    with open(os.path.join(WORK, "generate.json")) as f:
        report.update(json.load(f))


try:
    step("clone", clone)
    step("environment", environment)
    step("weights", weights)
    step("generate", generate)
    report["status"] = "ok"
except Exception as exc:
    report["status"] = "failed"
    report["error"] = f"{type(exc).__name__}: {exc}"[:800]
    report["traceback"] = traceback.format_exc()[-3000:]
    save()
    raise
save()
log("finished")
