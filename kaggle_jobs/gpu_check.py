"""Runs ON KAGGLE (pushed by `make smoke-gpu`): report what this GPU session can do for Wan 2.2.

Writes /kaggle/working/result.json. Uses only what the Kaggle image already has (torch, stdlib).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B"
started = time.time()
result: dict = {"python": sys.version.split()[0]}


def tflops(dtype, n: int = 4096, reps: int = 20) -> float:
    import torch
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    a @ a  # warm-up
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        a @ a
    torch.cuda.synchronize()
    return round(reps * 2 * n ** 3 / (time.time() - t) / 1e12, 1)


try:
    import torch
    result["torch"] = torch.__version__
    result["cuda"] = torch.version.cuda
    result["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        result["gpus"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1),
                "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
            }
            for i in range(torch.cuda.device_count())
        ]
        result["bf16_supported"] = torch.cuda.is_bf16_supported()
        result["fp16_tflops"] = tflops(torch.float16)
        try:
            result["bf16_tflops"] = tflops(torch.bfloat16)
        except Exception as exc:  # T4 and P100 have no native bf16
            result["bf16_error"] = f"{type(exc).__name__}: {exc}"[:300]
except Exception as exc:
    result["torch_error"] = f"{type(exc).__name__}: {exc}"[:300]

try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    result["nvidia_smi"] = smi.stdout.strip() or smi.stderr.strip()[:300]
except FileNotFoundError:  # no NVIDIA driver in this session: it is running without a GPU
    result["nvidia_smi"] = "not found"
result["env_accelerator"] = {k: v for k, v in os.environ.items()
                             if k.startswith(("KAGGLE_", "CUDA", "NVIDIA", "TPU")) and "TOKEN" not in k and "KEY" not in k}
result["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
result["cpus"] = os.cpu_count()
for path in ("/kaggle/working", "/kaggle/tmp", "/tmp"):
    if os.path.exists(path):
        result[f"disk_free_gb {path}"] = round(shutil.disk_usage(path).free / 1e9, 1)

# Internet and the size of the Wan weights download.
try:
    url = f"https://huggingface.co/api/models/{WAN_REPO}?blobs=true"
    with urllib.request.urlopen(url, timeout=30) as resp:
        info = json.load(resp)
    files = info.get("siblings", [])
    result["huggingface_reachable"] = True
    result["wan_repo_files"] = len(files)
    result["wan_repo_gb"] = round(sum(f.get("size") or 0 for f in files) / 1e9, 1)
except Exception as exc:
    result["huggingface_reachable"] = False
    result["huggingface_error"] = f"{type(exc).__name__}: {exc}"[:300]

result["elapsed_s"] = round(time.time() - started, 1)
with open("/kaggle/working/result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
