# Heritage Short: instructions for coding agents

## What this project is
A 60–90 second family-story film (Amharic narration, English subtitles, original score)
generated entirely by a code pipeline. The pipeline and its written evidence are graded,
not just the film. A stranger must be able to clone the repo and run `make film`.

## The contract
- `storyboard.json` is the ONLY interface between stages.
- It is validated against `schema/storyboard.schema.json` before any stage runs (`make validate`).
- Prompts, seeds and model parameters live in `storyboard.json`, never hard-coded in scripts.

## Stages (one script each in `pipeline/`)
| Script | Does | Runs on |
|---|---|---|
| `script.py` | story notes -> storyboard draft, translation | Gemini Flash (API) |
| `narration.py` | one WAV per shot; measured length sets shot duration | Gemini TTS (API) |
| `keyframes.py` | reference sheet first, then one keyframe per shot | FLUX on Cloudflare Workers AI |
| `shots.py` | image-to-video per shot; Ken Burns fallback (FFmpeg `zoompan`) | Wan 2.2 TI2V-5B on Kaggle |
| `music.py` | score candidates from the music cues | ACE-Step 1.5 on Kaggle/Colab |
| `assemble.py` | cut, duck music under voice, burn subtitles, loudnorm -14 LUFS, end card, 16:9 + 9:16 | FFmpeg (local) |

`make film` order: doctor -> validate -> narration -> keyframes -> shots -> music -> assemble -> verify.
`doctor` checks FFmpeg, the font and Python first; `verify` checks the films against the brief last.
Each stage also runs alone: `python -m pipeline.<stage> [--shot s03]`.

## Rules every stage follows
1. **Cache.** Key = SHA-256 of (stage, model, prompt, seed, params, hashes of upstream files,
   version). Output path: `outputs/<stage>/<shot_id>-<hash8>.<ext>`. If the file exists, skip the call.
   Outputs made by local FFmpeg code have a version constant (e.g. `assemble.CACHE_VERSION`): bump it
   when a code change alters that output. Version 0 adds nothing to the key.
   `tests/test_cache_versions.py` fails when that code changes, as a reminder.
2. **Log.** Every real model call appends one JSON line to `runs.jsonl` through
   `pipeline/common/log.py`: ts, stage, shot_id, provider, model, params, seed, attempt,
   status, latency_s, gpu_s, cost_equiv_usd, then run_id (one per command), git_sha and
   git_dirty (uncommitted changes in `pipeline/` or `kaggle_jobs/`). Lines from before
   2 Dec 2026 lack the last three. `schema/runs.schema.json` describes a line.
   Cache hits write nothing, so a rerun after one edit adds exactly one line.
3. **Retry.** Up to 3 attempts with exponential backoff on 429, 5xx and timeouts,
   then the stage's fallback.
4. **Secrets.** Keys come only from `.env` (python-dotenv). Never print, log or commit them.
5. **Privacy.** Keep private family details (full names, addresses) out of prompts sent to external APIs.

## Code style
- Python 3.11, small readable scripts, type hints, no frameworks. Pinned `requirements.txt`.
- Shared helpers live in `pipeline/common/` (config, log, cache, retry, storyboard loader).
- Look up current model IDs and API request shapes in the official docs. Do not guess them.
- Build FFmpeg commands as argument lists, not shell strings.

## How to work with me
- Before writing a new stage, outline the plan in a few lines and wait for my OK.
- After a change, run the relevant make target and show me the output.
- When something fails, tell me what broke and what you tried, so I can record it.
- You may suggest entries for DESIGN.md, EXPERIMENTS.md and FAILURES.md, but I write them myself.

## Commands
- `make smoke`: one call per provider, logged
- `make validate`: schema check of `storyboard.json`
- `make radio`: narration over placeholder music on black
- `make film`: the whole pipeline, both aspect ratios