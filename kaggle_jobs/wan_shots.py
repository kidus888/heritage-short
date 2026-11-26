"""Runs ON KAGGLE (pushed by `python -m pipeline.shots wan`): Wan2.2 TI2V-5B image-to-video on one T4.

pipeline/shots.py replaces the PAYLOAD line with the shots (keyframe, prompt, seed) and the settings
from storyboard.json. Changes from upstream, all at runtime, because the T4 (sm 7.5) has no
flash-attn and runs bf16 ten times slower than fp16 (measured by make smoke-gpu):
  - attention goes through PyTorch's scaled_dot_product_attention in fp16, with the text padding mask;
  - the DiT is loaded and run in fp16 (loading as fp16 also keeps CPU RAM under Kaggle's ~34 GB);
  - wan/__init__.py imports only the TI2V pipeline (the others need decord, peft, ...);
  - the negative prompt is ours: upstream's rejects "painting" and "style", which is our look.
Writes /kaggle/working/result.json and one <shot>.mp4 per finished shot.
"""
import base64
import contextlib
import gc
import io
import json
import os
import subprocess
import sys
import time
import traceback

PAYLOAD = {}  # __PAYLOAD__

PIP = ["easydict==1.14", "ftfy==6.3.1", "imageio-ffmpeg==0.8.1", "einops==0.8.2"]
PIP_IF_MISSING = {"diffusers": "diffusers==0.43.0"}

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
STARTED = time.time()
WORK = "/kaggle/working"
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"
REPO = os.path.join(TMP, "Wan2.2")
CKPT = os.path.join(TMP, "Wan2.2-TI2V-5B")
report = {"setup": {}, "shots": {}}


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


def clone():
    code = PAYLOAD["code"]
    subprocess.run(["git", "clone", "-q", code["repo"], REPO], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "-q", code["commit"]], check=True)
    with open(os.path.join(REPO, "wan", "__init__.py"), "w") as f:
        f.write("from . import configs, distributed, modules\nfrom .textimage2video import WanTI2V\n")


def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP], check=True)
    for module, spec in PIP_IF_MISSING.items():
        try:
            __import__(module)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec], check=True)


def download():
    from huggingface_hub import snapshot_download
    w = PAYLOAD["weights"]
    snapshot_download(w["repo"], revision=w["revision"], local_dir=CKPT,
                      allow_patterns=["*.safetensors", "*.json", "*.pth", "google/umt5-xxl/*"])


def load():
    global torch, pipe, cfg, save_video
    sys.path.insert(0, REPO)
    import torch
    import torch.nn.functional as F
    import wan
    import wan.modules.model as wan_model
    from wan.configs import WAN_CONFIGS
    from wan.utils.utils import save_video

    def sdpa(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None,
             causal=False, window_size=(-1, -1), deterministic=False, dtype=None, version=None):
        out_dtype = q.dtype
        q, k, v = (t.transpose(1, 2).to(torch.float16) for t in (q, k, v))  # [B, heads, L, C]
        mask = None
        if k_lens is not None and int(k_lens.min()) < k.size(2):  # ignore the text padding
            keep = torch.arange(k.size(2), device=k.device)[None, :] < k_lens.to(k.device)[:, None]
            mask = keep[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p,
                                             is_causal=causal, scale=softmax_scale)
        return out.transpose(1, 2).contiguous().to(out_dtype)

    wan_model.flash_attention = sdpa
    original = wan_model.WanModel.from_pretrained.__func__
    wan_model.WanModel.from_pretrained = classmethod(
        lambda cls, *a, **kw: original(cls, *a, **{**kw, "torch_dtype": torch.float16}))

    cfg = WAN_CONFIGS["ti2v-5B"]
    cfg.param_dtype = torch.float16
    cfg.sample_neg_prompt = PAYLOAD["params"]["negative_prompt"]
    pipe = wan.WanTI2V(config=cfg, checkpoint_dir=CKPT, device_id=0, rank=0,
                       t5_cpu=True, convert_model_dtype=True)
    report["gpu"] = torch.cuda.get_device_name(0)

    # First run (2026-11-26): out of memory before step 1 with the fp16 DiT (~10 GB) and the fp32
    # VAE (~2.8 GB) on one 15 GB T4. The VAE only encodes the keyframe and decodes the result,
    # so it lives on the session's second T4 (or the CPU) and tensors cross over at those points.
    vae_dev = torch.device("cuda:1") if torch.cuda.device_count() > 1 else torch.device("cpu")
    vae = pipe.vae
    vae.model.to(vae_dev)
    vae.scale = [s.to(vae_dev) for s in vae.scale]
    vae.device = vae_dev
    encode, decode = vae.encode, vae.decode

    def encode_elsewhere(videos):
        with torch.cuda.device(vae_dev) if vae_dev.type == "cuda" else contextlib.nullcontext():
            out = encode([v.to(vae_dev) for v in videos])
        return [z.to("cuda:0") for z in out]

    def decode_elsewhere(zs):
        with torch.cuda.device(vae_dev) if vae_dev.type == "cuda" else contextlib.nullcontext():
            out = decode([z.to(vae_dev) for z in zs])
        return [v.cpu() for v in out]  # save_video works on CPU tensors

    vae.encode, vae.decode = encode_elsewhere, decode_elsewhere
    report["vae_device"] = str(vae_dev)


def generate(shot):
    from PIL import Image
    p = PAYLOAD["params"]
    img = Image.open(io.BytesIO(base64.b64decode(shot["image_b64"]))).convert("RGB")
    w, h = (int(x) for x in p["size"].split("*"))
    attempts = [{"frame_num": p["frame_num"], "max_area": w * h},
                {"frame_num": p["frame_num"], "max_area": p["fallback_max_area"]}]
    entry = {"status": "failed", "attempts": []}
    report["shots"][shot["id"]] = entry
    for i, a in enumerate(attempts, start=1):
        spent = time.time() - STARTED
        last = max([x.get("seconds", 0) for x in report["shots"].values() if x.get("status") == "ok"] or [0])
        if spent + last > PAYLOAD["budget_s"]:
            entry["status"] = "skipped: out of time"
            break
        log(f"{shot['id']} attempt {i}: {a}")
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        try:
            video = pipe.generate(shot["prompt"], img=img, size=(w, h), max_area=a["max_area"],
                                  frame_num=a["frame_num"], shift=cfg.sample_shift, sample_solver="unipc",
                                  sampling_steps=p["sample_steps"], guide_scale=cfg.sample_guide_scale,
                                  seed=shot["seed"], offload_model=True)
            record = {**a, "seconds": round(time.time() - t, 1),
                      "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            if not torch.isfinite(video).all():
                record["error"] = "non-finite values in the output (fp16 overflow?)"
                entry["attempts"].append(record)
                break
            save_video(tensor=video[None], save_file=os.path.join(WORK, f"{shot['id']}.mp4"),
                       fps=cfg.sample_fps, nrow=1, normalize=True, value_range=(-1, 1))
            entry.update(record, status="ok", attempt=i, shape=list(video.shape))
            entry["attempts"].append(record)
            break
        except torch.cuda.OutOfMemoryError as exc:
            entry["attempts"].append({**a, "seconds": round(time.time() - t, 1), "error": f"OOM: {exc}"[:400],
                                      "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
            log(f"{shot['id']} out of memory; trying a smaller frame size")
            del exc
            pipe.model.cpu()  # an OOM mid-sampling leaves the DiT and its activations on the GPU
        except Exception as exc:
            entry["attempts"].append({**a, "seconds": round(time.time() - t, 1),
                                      "error": f"{type(exc).__name__}: {exc}"[:400],
                                      "traceback": traceback.format_exc()[-1500:]})
            break
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            save()
    log(f"{shot['id']}: {entry['status']}")


try:
    step("clone", clone)
    step("install", install)
    step("download", download)
    step("load", load)
    for shot in PAYLOAD["shots"]:
        generate(shot)
except Exception as exc:
    report["error"] = f"{type(exc).__name__}: {exc}"[:800]
    report["traceback"] = traceback.format_exc()[-3000:]
    save()
    raise
save()
log("finished")
