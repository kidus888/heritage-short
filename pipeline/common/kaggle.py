"""Run one script as a private Kaggle job on a chosen accelerator and fetch its output files.

Uses the pinned Kaggle CLI (docs: https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels.md).
KAGGLE_API_TOKEN and KAGGLE_USERNAME come from .env and go only into the CLI's environment.

Pushing a job is never retried: a second push could spend GPU quota twice. Checking a job's status
and downloading its outputs cost nothing, so a failed check or download is tried again: one network
blip must not abandon a job that keeps running on Kaggle.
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
# Status checks that may fail in a row (about 5 minutes at POLL_S) before the wait is given up.
MAX_POLL_ERRORS = 10
DOWNLOAD_ATTEMPTS = 3
# Errors that another try cannot fix: bad credentials, or no such job.
PERMANENT = re.compile(r"\b(401|403|404)\b")
ATTACH_HINT = "the job may still be running on Kaggle: rerun the stage with --attach"


class KaggleError(RuntimeError):
    """The CLI or the job failed."""


class KaggleTimeout(KaggleError):
    """A CLI command took too long. After a push, the job may have started anyway."""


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
    try:
        proc = subprocess.run([str(CLI), *args], env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise KaggleTimeout(f"kaggle {' '.join(args[:2])} gave no answer in {timeout:g} s") from exc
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
        except KaggleTimeout:
            # The push may have gone through. Never call it refused: a fallback would start a second job.
            raise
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
    last, errors = "", 0
    while True:
        try:
            state = status(kernel_id)
            errors = 0
        except KaggleError as exc:
            errors += 1
            if PERMANENT.search(str(exc)):
                raise
            if errors >= MAX_POLL_ERRORS:
                raise KaggleError(f"{slug}: {errors} status checks in a row failed, the last with: {exc}; "
                                  f"{ATTACH_HINT}") from exc
            print(f"   status check failed ({errors}/{MAX_POLL_ERRORS}), trying again: {str(exc)[-200:]}",
                  file=sys.stderr, flush=True)
            state = last  # unknown this time round; keep waiting on what we knew
        if state != last:
            print(f"   {time.monotonic() - started:5.0f} s  {state}", file=sys.stderr, flush=True)
            last = state
        if state in FINISHED or state in FAILED:
            break
        if state == "queued" and queue_timeout_s is not None and time.monotonic() - started > queue_timeout_s:
            raise AcceleratorRefused(f"{slug} still queued for {accelerator} after {queue_timeout_s} s "
                                     "(it may still run later on Kaggle)")
        if time.monotonic() - started > timeout_s + 600:  # allow for queueing and setup
            raise KaggleError(f"{slug} still {state or 'unknown'} after {timeout_s + 600} s; {ATTACH_HINT}")
        time.sleep(POLL_S)
    wall_s = time.monotonic() - started

    download(kernel_id, output_dir)
    if state in FAILED:
        raise KaggleError(f"{slug} ended with status {state}; log in {output_dir}")
    return Job(kernel_id, accelerator, state, wall_s, output_dir)


def download(kernel_id: str, output_dir: Path) -> None:
    """Fetch a finished job's output files. They stay on Kaggle, so a failed download is tried again."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            cli("kernels", "output", kernel_id, "-p", str(output_dir), "-o", timeout=900)
            return
        except KaggleError as exc:
            if attempt == DOWNLOAD_ATTEMPTS or PERMANENT.search(str(exc)):
                raise KaggleError(f"outputs not downloaded after {attempt} attempt(s): {exc}; they stay on "
                                  "Kaggle: rerun the stage with --attach") from exc
            print(f"   download failed ({attempt}/{DOWNLOAD_ATTEMPTS}), trying again: {str(exc)[-200:]}",
                  file=sys.stderr, flush=True)
            time.sleep(POLL_S * attempt)
