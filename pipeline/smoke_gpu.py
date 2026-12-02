"""`make smoke-gpu`: one tiny Kaggle GPU job that reports what the session can do for Wan 2.2.

Tries the accelerators in smoke.json "gpu" (model, then fallback_models) until Kaggle accepts one.
Cached like a stage, since GPU time is quota: --force runs it again.
Output: outputs/smoke/gpu-<hash8>.json (the job's report) and outputs/smoke/gpu-<hash8>/ (its files and log).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from pipeline.common import config, kaggle
from pipeline.common.cache import cache_key, output_path, write_atomic
from pipeline.common.retry import Result, call_with_retry

STAGE = "smoke"


def summary(report: dict[str, Any]) -> str:
    gpus = ", ".join(f"{g['name']} {g['vram_gb']} GB (sm {g['compute_capability']})" for g in report.get("gpus", []))
    return "\n".join([
        f"  accelerator   {report.get('accelerator')}  ({report.get('kernel_id', '').split('/')[-1]})",
        f"  gpus          {gpus or 'none: ' + str(report.get('nvidia_smi') or report.get('torch_error'))}",
        f"  bf16          {report.get('bf16_supported')}  fp16 {report.get('fp16_tflops')} TFLOPS, "
        f"bf16 {report.get('bf16_tflops', report.get('bf16_error'))}",
        f"  torch / cuda  {report.get('torch')} / {report.get('cuda')}",
        f"  ram / cpus    {report.get('ram_gb')} GB / {report.get('cpus')}",
        "  disk free     " + ", ".join(f"{k.split(' ', 1)[1]} {v} GB" for k, v in report.items()
                                       if k.startswith("disk_free_gb")),
        f"  huggingface   {report.get('huggingface_reachable')}; Wan2.2-TI2V-5B repo "
        f"{report.get('wan_repo_gb')} GB in {report.get('wan_repo_files')} files",
        f"  timing        job {report.get('elapsed_s')} s, push-to-done {report.get('wall_s')} s",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description="One tiny Kaggle GPU job.")
    parser.add_argument("--force", action="store_true", help="run again even if a cached report exists")
    args = parser.parse_args()
    cfg = json.loads((config.ROOT / "smoke.json").read_text(encoding="utf-8"))["gpu"]
    script = config.ROOT / cfg["prompt"]
    accelerators = [cfg["model"], *cfg["fallback_models"]]
    params = cfg["params"]
    key = cache_key(STAGE, "|".join(accelerators), script.read_text(encoding="utf-8"), None, params)
    out = output_path(STAGE, "gpu", key, "json")
    if out.exists() and not args.force:
        print(f"cache hit: {config.rel(out)}")
        print(summary(json.loads(out.read_text(encoding="utf-8"))))
        return 0

    for accelerator in accelerators:
        print(f"-> {accelerator}", flush=True)

        def call(accelerator: str = accelerator) -> Result[dict[str, Any]]:  # bound now, not when called
            # The job's own outputs and log, kept per accelerator even when it fails.
            files = out.parent / f"{out.stem}-{accelerator}"
            # One job name per accelerator, so a push never collides with a job still queued elsewhere.
            job = kaggle.run_script(script, slug=f"{params['slug']}-{accelerator.lower()}",
                                    accelerator=accelerator, timeout_s=params["timeout_s"],
                                    internet=params["internet"], output_dir=files,
                                    queue_timeout_s=params.get("queue_timeout_s"))
            report = json.loads((files / "result.json").read_text(encoding="utf-8"))
            # Only the job name: the full id starts with the Kaggle username, which stays out of the repo.
            report.update(accelerator=accelerator, kernel_id=job.kernel_id.split("/")[-1], wall_s=round(job.wall_s, 1))
            if not report.get("gpus"):
                # Kaggle accepted the push but ran on CPU (seen on 2026-11-26 with NvidiaL4X1).
                print(summary(report))
                raise kaggle.AcceleratorRefused(
                    f"{accelerator}: the job ran without a GPU (torch {report.get('torch')}, "
                    f"internet {report.get('huggingface_reachable')})")
            write_atomic(out, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
            names = [g["name"] for g in report.get("gpus", [])]
            # gpu_s is push-to-done wall time: an upper bound on the GPU session (it includes queueing).
            return Result(report, config.gpu_cost(names, job.wall_s), gpu_s=round(job.wall_s, 1),
                          extra={"output": config.rel(out), "gpus": names,
                                 "job_s": report.get("elapsed_s")})

        try:
            r = call_with_retry(call, stage=STAGE, shot_id="gpu", provider=cfg["provider"], model=accelerator,
                                params=params, seed=None)
        except kaggle.AcceleratorRefused as exc:
            print(f"   refused: {exc}"[:700])
            continue
        except Exception as exc:  # the full error is in runs.jsonl
            print(config.scrub(f"FAIL {type(exc).__name__}: {exc}")[:900])
            return 1
        cost = "n/a" if r.cost_equiv_usd is None else f"${r.cost_equiv_usd:.4f}"
        print(f"ok: {config.rel(out)} (cost-equivalent {cost})")
        print(summary(r.value))
        return 0
    print("no accelerator accepted the job")
    return 1


if __name__ == "__main__":
    sys.exit(main())
