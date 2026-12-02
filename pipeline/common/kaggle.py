"""Run one script as a private Kaggle job on a chosen accelerator and fetch its output files.

Uses the pinned Kaggle CLI (docs: https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels.md).
KAGGLE_API_TOKEN and KAGGLE_USERNAME come from .env and go only into the CLI's environment.

Pushing a job is never retried: a second push could spend GPU quota twice. Checking a job's status
and downloading its outputs cost nothing, so a failed check or download is tried again: one network
blip must not abandon a job that keeps running on Kaggle.

shots.py (Wan) and music.py (ACE-Step) send their settings inside the job script: job_script() puts
them on the runner's PAYLOAD line, run_job() pushes it (or re-attaches) and reads back result.json.
"""
from __future__ import annotations

import hashlib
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
from typing import Any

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
# The line in kaggle_jobs/*.py that job_script() replaces with the settings.
PAYLOAD_LINE = "PAYLOAD = {}  # __PAYLOAD__"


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
    meta: dict[str, Any] = {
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


# --- jobs that carry their settings in the script (shots.py, music.py) ----------------------------

@dataclass
class Outcome:
    """What a payload job left behind. A Kaggle failure is kept here, not raised, so the stage can log it."""
    report: dict[str, Any]  # the job's result.json, or {} if none came back
    wall_s: float | None    # push to finish; None if the job failed on Kaggle's side
    error: str | None       # why the job failed (secrets scrubbed); None if it finished


def job_script(runner: Path, payload: dict[str, Any]) -> str:
    """The runner script with its PAYLOAD line replaced by the settings.

    repr() of the JSON text is a valid Python string literal, so images in the payload are base64-encoded once.
    """
    text = runner.read_text(encoding="utf-8")
    if text.count(PAYLOAD_LINE) != 1:
        raise KaggleError(f"{runner.name} needs exactly one line {PAYLOAD_LINE!r} for the settings")
    return text.replace(PAYLOAD_LINE, f"PAYLOAD = json.loads({json.dumps(payload)!r})")


def job_dir(stage: str, name: str, script_text: str) -> Path:
    """Where a job's files are downloaded: named after the script's hash, so a changed job gets a new folder."""
    return config.OUTPUTS / stage / "kaggle" / f"{name}-{hashlib.sha256(script_text.encode()).hexdigest()[:8]}"


def run_job(script_text: str, *, filename: str, settings: dict[str, Any], output_dir: Path,
            attach: bool) -> Outcome:
    """Push the script as a job, or with attach wait for the copy an earlier run pushed, then read result.json.

    settings is the stage's models.<stage>.params.kaggle: slug, accelerator, timeout_s, queue_timeout_s.
    Payload jobs clone their code and download their weights, so they always have internet.
    """
    wall_s: float | None = None
    error: str | None = None
    try:
        if attach:  # never push a copy: wait for the job that is already there
            job = finish(settings["slug"], accelerator=settings["accelerator"], started=time.monotonic(),
                         timeout_s=settings["timeout_s"], output_dir=output_dir)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / filename
                script.write_text(script_text, encoding="utf-8")
                job = run_script(script, slug=settings["slug"], accelerator=settings["accelerator"],
                                 timeout_s=settings["timeout_s"], internet=True, output_dir=output_dir,
                                 queue_timeout_s=settings.get("queue_timeout_s"))
        wall_s = job.wall_s
    except KaggleError as exc:
        error = config.scrub(str(exc))
        print(f"job failed: {error}"[:800])
    result = output_dir / "result.json"
    report = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
    return Outcome(report, wall_s, error)
