# Heritage Short: The Road to Dessie Market

A 60–90 second family-story film (Amharic narration, English subtitles, original score) made entirely
by a code pipeline. `storyboard.json` is the only interface between stages; every model call is
cached and logged, so a fresh clone rebuilds the film from `outputs/` without calling any model.

## Quick start

```sh
make install        # uv creates .venv with Python 3.11 and the pinned requirements.txt
make film           # doctor -> validate -> narration -> keyframes -> shots -> music -> assemble -> verify
```

With `outputs/` from the repo, `make film` makes no model calls: no keys, no GPU, no network, and
`runs.jsonl` gains no lines. Every model output is committed; the FFmpeg-only clips (Ken Burns and
the retimed Wan clips) are rebuilt locally in a minute or two, and if your FFmpeg encodes them
differently, the films are re-rendered too (about 4 minutes). The finished films are committed in
`outputs/assemble/` (16:9 and 9:16, plus `.srt`).

Requirements: [uv](https://docs.astral.sh/uv/) and FFmpeg built with libass and libx264 (tested with FFmpeg 9.0).
`make doctor` checks both, and every FFmpeg filter the pipeline uses, in a second.

## Regenerating (needs keys)

Copy `.env.example` to `.env` and fill it in. Keys are read only from `.env` and never logged.

| Variable | Used by | Where to get it |
|---|---|---|
| `GEMINI_API_KEY` | script, narration | Google AI Studio |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | keyframes | Cloudflare dashboard, token allowed to run Workers AI |
| `KAGGLE_API_TOKEN`, `KAGGLE_USERNAME` | shots (Wan), music | kaggle.com/settings/api; the account must be phone-verified for GPU and internet |

Edit `storyboard.json`, run `make validate`, then `make film`: only the stages whose inputs changed run again.

## Stages

| Command | Does | Runs on |
|---|---|---|
| `make smoke` / `make smoke-gpu` | one logged call per provider / one tiny Kaggle GPU job | Gemini, Cloudflare / Kaggle |
| `make draft` | story notes (`story/notes.md`) → first `storyboard.json` (never overwrites) | Gemini Flash |
| `make validate` | schema (`schema/storyboard.schema.json`) plus rules such as the syllable budget | local |
| `make narration` | one Amharic WAV per shot; the measured length sets each shot's `duration_s` | Gemini TTS |
| `make radio` | narration over a placeholder drone on black, to check pacing | FFmpeg |
| `make keyframes` | one reference image per character, then one keyframe per shot, plus a contact sheet | FLUX.2 [klein] 4B on Cloudflare Workers AI |
| `make shots` | a Ken Burns clip (FFmpeg `zoompan`) for every shot; the Wan clip where one exists | FFmpeg |
| `make shots-wan` | image-to-video for the shots in `models.shots.params.wan_shots` | Wan 2.2 TI2V-5B on a Kaggle T4 |
| `make music` | three score candidates; pick one with `models.music.params.chosen` | ACE-Step 1.5 on a Kaggle T4 |
| `make assemble` | cut, music cues and ducking, subtitles, end card, −14 LUFS, 16:9 and 9:16 | FFmpeg |
| `make verify` | checks the films against the brief: 60–90 s, size, codecs, −14 LUFS ±1, true peak ≤ −1 dBTP; fails `make film` if not | FFmpeg |
| `make costs` | rebuild the tables in COSTS.md from `runs.jsonl` | local |
| `make doctor` | checks FFmpeg (filters, encoders, libass), the font and Python; lists which `.env` keys are set, by name | local |

Each stage also runs alone, e.g. `python -m pipeline.narration --shot s03`.

## Tests and CI

`make check` runs `make validate`, ruff, mypy (strict; settings in `pyproject.toml`), `make privacy` and
the tests (`tests/`). The tests run offline with no keys,
never touch `runs.jsonl`, and include the promise above: on the committed `outputs/`, every model stage
is a cache hit. On every push, GitHub Actions (`.github/workflows/ci.yml`) runs `make check`, then
`make film` on a fresh runner with no `.env` and fails if `runs.jsonl` changed.

**Privacy.** `make hooks` turns on a pre-commit check (`.githooks/pre-commit`) that blocks a commit adding
any `.env` value, any term listed in `.private-terms` (git-ignored; see `.private-terms.example`), an `.env`
or credentials file, an oversized file, or a non-no-reply author email. `make privacy` runs the same check
on every tracked file. It prints key names and term line numbers, never the values.

## How it works

The full design is in [ARCHITECTURE.md](ARCHITECTURE.md); measured costs and free-tier limits are in
[COSTS.md](COSTS.md). In short:


- **Contract.** Prompts, seeds, model ids and parameters (including code and weight revisions for the
  Kaggle jobs) live in `storyboard.json`, never in the scripts.
- **Cache.** Output path `outputs/<stage>/<name>-<hash8>.<ext>`, where the hash covers stage, model,
  prompt, seed, parameters and the hashes of upstream files, plus a code version for outputs that local
  FFmpeg code makes (bumped when that code changes them). If the file exists, the call is skipped.
  Gemini TTS and FLUX are not bit-for-bit reproducible even with a seed, so the cache is what makes reruns identical.
- **Log.** Every real model call appends one line to `runs.jsonl`: time, stage, shot, provider, model,
  params, seed, attempt, status, latency, GPU seconds and a cost equivalent (list prices; Kaggle GPU time
  priced at Google Cloud on-demand rates), plus the command's `run_id` and the code's `git_sha` (and whether
  it had uncommitted changes). `schema/runs.schema.json` describes a line. Cache hits write nothing.
- **Retries.** Up to 3 attempts with exponential backoff on 429, 5xx and timeouts, then the stage's
  fallback (a second Gemini model; Ken Burns for a failed Wan shot). Kaggle jobs are not pushed twice,
  to avoid spending GPU quota twice; checking a job's status and downloading its outputs cost nothing,
  so those are retried.
- **Kaggle jobs.** `kaggle_jobs/*.py` run on Kaggle; the pipeline embeds the settings, pushes the job as
  a private kernel, waits, and downloads the results into `outputs/<stage>/kaggle/`.

## Repository layout

```
storyboard.json            the contract (validated by make validate)
schema/                    JSON Schemas for it and for a runs.jsonl line
story/                     story notes and the draft settings (script.json)
pipeline/                  one script per stage; shared helpers in pipeline/common/
tests/                     offline tests (make test); CI in .github/workflows/ci.yml
kaggle_jobs/               scripts that run on Kaggle GPUs
assets/fonts/              Abyssinica SIL (SIL Open Font License), for Amharic text in the film
outputs/                   every model output and the final films, committed (FFmpeg-only clips are rebuilt)
runs.jsonl                 one line per model call
ARCHITECTURE.md            how the pipeline fits together
COSTS.md                   latency, GPU time and list-price cost, generated from runs.jsonl
smoke.json                 settings for make smoke and make smoke-gpu
```

## Models and licences

| Model | Licence |
|---|---|
| Gemini Flash, Gemini TTS (Google) | Gemini API terms |
| FLUX.2 [klein] 4B (Black Forest Labs) | Apache 2.0 |
| Wan 2.2 TI2V-5B (Alibaba) | Apache 2.0 |
| ACE-Step 1.5 | MIT |
| Abyssinica SIL font | SIL Open Font License 1.1 |

Private family details (full names, addresses) are kept out of every prompt sent to an external API.

**This repository's licences:** the code is MIT ([LICENSE](LICENSE)); the film and generated media in
`outputs/` are CC BY-NC 4.0 ([LICENSE-media.md](LICENSE-media.md)). The font and the models keep their own licences.
