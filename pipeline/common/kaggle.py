"""Run one script as a private Kaggle job on a chosen accelerator and fetch its output files.

Uses the pinned Kaggle CLI (docs: https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels.md).
KAGGLE_API_TOKEN and KAGGLE_USERNAME come from .env and go only into the CLI's environment.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from pipeline.common import config

CLI = Path(sys.executable).with_name("kaggle")
POLL_S = 30
FINISHED = {"complete"}
FAILED = {"error", "cancelacknowledged", "cancelrequested"}


class KaggleError(RuntimeError):
    """The CLI or the job failed. Not retried: a rerun could spend GPU quota twice."""


class AcceleratorRefused(KaggleError):
    """Kaggle would not start the job on this accelerator."""


@dataclass
class Job:
    kernel_id: str
    accelerator: str
    status: str
    wall_s: float
    output_dir: Path


def cli(*args: str, timeout: float = 300) -> str:
    env = {**os.environ,
           "KAGGLE_API_TOKEN": config.secret("KAGGLE_API_TOKEN"),
           "KAGGLE_USERNAME": config.secret("KAGGLE_USERNAME")}
    proc = subprocess.run([str(CLI), *args], env=env, capture_output=True, text=True, timeout=timeout)
    out = config.scrub((proc.stdout + proc.stderr).strip())
    if proc.returncode != 0:
        raise KaggleError(f"kaggle {' '.join(args[:2])} failed ({proc.returncode}): {out[-600:]}")
    return out


def status(kernel_id: str) -> str:
    out = cli("kernels", "status", kernel_id)
    match = re.search(r'status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', out)
    if not match:
        raise KaggleError(f"could not read the job status from: {out[-300:]}")
    return match.group(1).lower()


def run_script(script: Path, *, slug: str, accelerator: str, timeout_s: int, internet: bool,
               output_dir: Path, queue_timeout_s: int | None = None) -> Job:
    """Push script as a private GPU job, wait for it to finish, download its outputs to output_dir.

    A job still queued after queue_timeout_s counts as refused (no such GPU free). The CLI cannot
    cancel it, so it may still run later on Kaggle.
    """
    kernel_id = f"{config.secret('KAGGLE_USERNAME')}/{slug}"
    meta = {
        "id": kernel_id,
        "title": slug,
        "code_file": script.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true" if internet else "false",
        "machine_shape": accelerator,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(script, Path(tmp) / script.name)
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        try:
            pushed = cli("kernels", "push", "-p", tmp, "--accelerator", accelerator, "-t", str(timeout_s))
        except KaggleError as exc:
            raise AcceleratorRefused(str(exc)) from exc
    if re.search(r"\berror\b|not (allowed|available|permitted)|invalid", pushed, re.IGNORECASE):
        raise AcceleratorRefused(pushed[-600:])
    print(f"   pushed {slug} on {accelerator}", file=sys.stderr, flush=True)
    return finish(slug, accelerator=accelerator, started=started, timeout_s=timeout_s,
                  output_dir=output_dir, queue_timeout_s=queue_timeout_s)


def finish(slug: str, *, accelerator: str, started: float, timeout_s: int, output_dir: Path,
           queue_timeout_s: int | None = None) -> Job:
    """Wait for the latest run of an already-pushed job, then download its outputs.

    Also used on its own to re-attach to a job pushed by an earlier, interrupted run.
    """
    kernel_id = f"{config.secret('KAGGLE_USERNAME')}/{slug}"
    last = ""
    while True:
        state = status(kernel_id)
        if state != last:
            print(f"   {time.monotonic() - started:5.0f} s  {state}", file=sys.stderr, flush=True)
            last = state
        if state in FINISHED or state in FAILED:
            break
        if state == "queued" and queue_timeout_s is not None and time.monotonic() - started > queue_timeout_s:
            raise AcceleratorRefused(f"{slug} still queued for {accelerator} after {queue_timeout_s} s "
                                     "(it may still run later on Kaggle)")
        if time.monotonic() - started > timeout_s + 600:  # allow for queueing and setup
            raise KaggleError(f"{slug} still {state} after {timeout_s + 600} s")
        time.sleep(POLL_S)
    wall_s = time.monotonic() - started

    output_dir.mkdir(parents=True, exist_ok=True)
    cli("kernels", "output", kernel_id, "-p", str(output_dir), "-o", timeout=900)
    if state in FAILED:
        raise KaggleError(f"{slug} ended with status {state}; log in {output_dir}")
    return Job(kernel_id, accelerator, state, wall_s, output_dir)
