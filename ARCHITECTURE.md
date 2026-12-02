# Architecture

The film is built by six stage scripts that never call each other. Each one reads `storyboard.json`,
makes or reuses its outputs in `outputs/<stage>/`, and logs every real model call to `runs.jsonl`.
`make film` runs them in order; each also runs alone (`python -m pipeline.<stage> [--shot s03]`).

```mermaid
flowchart LR
    notes["story/notes.md"] -->|"script.py: Gemini Flash"| SB[("storyboard.json")]
    SB --> N["narration.py<br/>Gemini TTS"]
    N -->|"WAV per shot"| NW["outputs/narration"]
    N -.->|"writes duration_s per shot"| SB
    SB --> K["keyframes.py<br/>FLUX.2 klein 4B on Cloudflare"]
    K -->|"character refs, then keyframes"| KF["outputs/keyframes"]
    KF --> S["shots.py"]
    S -->|"FFmpeg zoompan, every shot"| KB["Ken Burns clips"]
    S -->|"make shots-wan: Kaggle T4"| W["Wan 2.2 clips"]
    SB --> M["music.py<br/>ACE-Step 1.5 on Kaggle T4"]
    M --> MU["outputs/music<br/>3 candidates"]
    NW --> A["assemble.py<br/>FFmpeg"]
    KB --> A
    W --> A
    MU --> A
    A --> F["outputs/assemble<br/>16:9 and 9:16 MP4, SRT"]
```

## The contract: `storyboard.json`

The storyboard is the only interface between stages. The stages share no state besides it and the
files the cache names. It is checked against `schema/storyboard.schema.json` and some extra rules
(`make validate`) every time a stage loads it.

| Section | Holds | Written by |
|---|---|---|
| `meta` | title, style block, lighting, negative style, characters (id + visual description), fps, aspect ratios, provenance | draft, then by hand |
| `models` | for each stage: provider, model id, fallback models and all parameters (sizes, steps, voice, prompt templates, negative prompts, code commits and weight revisions for the Kaggle jobs, which music candidate is chosen) | draft (`story/script.json` defaults), then by hand |
| `shots[]` | id, beat, the reason for the shot, framing and camera, characters, image and motion prompts, Amharic narration and English subtitle, music cue, Ken Burns fallback move, seed, `duration_s` | draft and hand edits; `duration_s` is written by `narration.py` |
| `music` | caption, BPM, key, metre, seed | draft, then by hand |
| `end_card` | Amharic and English closing line, duration, credits | by hand |

**Rules beyond the schema** (`pipeline/common/storyboard.py`). These are errors:
- shot ids must run s01, s02, … in order;
- characters must be ones `meta` defines;
- the Amharic narration must be Ethiopic script only, because TTS misreads stray Latin letters.

These are warnings:
- a subtitle longer than two full lines (168 characters);
- the same Ken Burns move twice in a row;
- an opening shot that isn't wide;
- a total outside the narration budget of **250–380 Ethiopic syllables**. Gemini TTS read about 5.05
  syllables per second, and the budget was set in syllables because a word-count budget made the first
  narration 109 s long.

**No hard-coded settings.** Prompts, seeds and model parameters live in the storyboard. The scripts hold
only the pipeline's own mechanics, such as FFmpeg filter shapes, loudness targets and retry counts.
The one exception is `script.py`: it creates the storyboard, so its own settings live in
`story/script.json`.

## Stages

| Stage | Reads | Calls | Writes | Fallback |
|---|---|---|---|---|
| `script.py draft` | `story/notes.md`, `story/script.json`, the schema | Gemini 3.8 Flash, falling back to 3.6 Flash; structured JSON output | the first `storyboard.json` (never overwrites one) | the next model in the list |
| `script.py translate --shot` | one shot's English line | Gemini 3.6 Flash, falling back to 3.8 | that shot's `narration.am` | the next model |
| `narration.py` | `narration.am`, voice and style | Gemini TTS (voice Sulafat), 21 s apart for the 3-requests-per-minute limit | one WAV per shot; `duration_s` = speech + 0.8 s (at least 3 s) | `--retake` moves a bad take to `outputs/narration/rejected/` |
| `keyframes.py` | characters, style, lighting, shot prompts | FLUX.2 [klein] 4B on Workers AI | a 512×512 reference per character, then a 1280×704 keyframe per shot with up to 4 references; a contact sheet | none: change the seed or the prompt |
| `shots.py` | keyframes, `duration_s`, `fallback` | none: FFmpeg | a Ken Burns clip for every shot (zoompan with smoothstep easing, on a frame scaled up 4× so it doesn't jitter) | is itself the fallback |
| `shots.py wan` | keyframes and motion prompts of `wan_shots` | Wan 2.2 TI2V-5B on a Kaggle T4 | a raw 5 s clip per shot, then a clip slowed to the shot length (frame blending, cover-crop to 1280×704) | Ken Burns stays in the cut for any shot without a Wan clip |
| `music.py` | `music`, shot durations | ACE-Step 1.5 turbo on a Kaggle T4 | 3 candidates (seeds 7, 8, 9) | none: the score is picked by hand with `models.music.params.chosen` |
| `assemble.py` | everything above | none: FFmpeg | the 16:9 and 9:16 films, `.srt`, `.ass` | a placeholder drone if no score exists yet |

Two helper commands cost no model calls: `make radio` (narration over a drone on black, to check pacing
before any picture) and `make costs` (rebuilds the tables in COSTS.md).

## Shared code (`pipeline/common/`)

| Module | Job |
|---|---|
| `config.py` | Repo paths, secrets from `.env` (python-dotenv), the list-price table behind `cost_equiv_usd`, `scrub()`, which removes any secret value from text before it is printed or logged, and `rel()`, the repo-relative path every stage prints and logs |
| `storyboard.py` | load (schema check plus rules), save atomically, count syllables |
| `cache.py` | `cache_key()`, `output_path()`, `write_atomic()` |
| `log.py` | `log_call()`: one JSON line per real call |
| `retry.py` | `call_with_retry()` (3 attempts, exponential backoff) and `call_with_fallback()` (next model) |
| `gemini.py`, `cloudflare.py`, `kaggle.py` | one request per function, wrapped by `retry.py`. The request shapes come from the providers' docs, linked in each module |
| `kaggle.py` (payload jobs) | `job_script()` puts a stage's settings on the runner's `PAYLOAD` line, `job_dir()` names the download folder after the script's hash, `run_job()` pushes or re-attaches and reads `result.json`. Used by `shots.py` and `music.py` |
| `ffmpeg.py` | FFmpeg and ffprobe for the stages: `write()` (through a temporary file, so a failed run leaves no file for the cache to mistake), `run()`, `duration()`, `loudness()` (EBU R128, with true peak for the delivery checks) |

## Cache

```
key  = SHA-256( stage, model, prompt, seed, params, SHA-256 of every upstream file )
path = outputs/<stage>/<name>-<first 8 hex of key>.<ext>
```

- **If the file exists, the call is skipped and nothing is logged.**
- Files are written to a temporary name and then renamed, so a crash never leaves a partial file that
  looks like a cache hit.
- Old outputs are never overwritten: a new prompt gives a new hash and a new file, and reverting the
  edit finds the old file again.
- **Code versions.** The key cannot see the code that turns the inputs into an output. Each output made
  by local code has a version constant that goes into its key: `shots.KEN_BURNS_VERSION`,
  `shots.RETIME_VERSION`, `keyframes.CONTACT_SHEET_VERSION`, `radio.CACHE_VERSION` and
  `assemble.CACHE_VERSION` (the films). Version 0 adds nothing, so older keys are unchanged; bumping it
  re-makes that output and nothing else. `tests/test_cache_versions.py` pins a fingerprint of the code
  behind each one and fails when it changes, asking whether the output changes too. Model outputs have
  no version: re-making them costs quota. `git_dirty` in `runs.jsonl` covers the other half: output made
  from uncommitted code.

**Upstream hashes chain the stages together.**
- A keyframe's key includes the hashes of its reference images.
- A Ken Burns or Wan clip's key includes its keyframe's hash.
- The film's key includes every clip, every narration WAV, the chosen score and all assembly settings.

Changing one input regenerates exactly what depends on it:

| Edit | Model calls | Rebuilt locally |
|---|---|---|
| one keyframe prompt or seed | 1 FLUX call | that shot's Ken Burns clip, both films |
| one Amharic line | 1 TTS call | that shot's clip (new length), both films |
| a character description | 1 reference plus every keyframe that uses that character | their clips, both films |
| music caption or seed | 1 Kaggle job (3 candidates) | both films |
| subtitle text, mix levels, fonts | none | both films |

Two consequences to know:
- **Music is keyed on the film's length, rounded up to a whole second.** A narration edit that moves the
  total across a whole second also starts a new music job.
- **Wan isn't part of `make film`, because one job takes about 1.5 hours of Kaggle time.** If a Wan shot's
  keyframe changes, the cut uses that shot's Ken Burns clip until `make shots-wan` runs again.

Gemini TTS and FLUX are not bit-for-bit reproducible even with a fixed seed. The cache, not the seed, is
what makes a rerun identical.

## Log (`runs.jsonl`)

There is one line per real request, including failed attempts:
- `ts`, `stage`, `shot_id`, `provider`, `model`, `params`, `seed`
- `attempt` and `status`: `ok`, `retry` (another attempt follows) or `failed`
- `latency_s`, `gpu_s`, `cost_equiv_usd`
- `run_id`: one per command, so the attempts and fallbacks of one `make narration` group together
- `git_sha` and `git_dirty`: the commit of the code, and whether `pipeline/` or `kaggle_jobs/` had
  uncommitted changes. The cache key covers the storyboard and the input files but not the code, so
  `git_dirty: true` marks an output that the committed code may not reproduce.

Extras where they apply: the output path, the error, token counts, audio length, peak VRAM, Kaggle setup
times. `schema/runs.schema.json` describes a line: the AGENTS.md fields are required; `run_id`, `git_sha`
and `git_dirty` are optional because lines before 2 Dec 2026 lack them. It also rejects a `prompt` field and
absolute output paths, which would show the home folder. The tests check every committed line, and every
line the tests write, against it.

Prompts are deliberately not logged, because they can carry family details. Every line passes through
`scrub()`. Cache hits write nothing, so an edit to one shot adds exactly one line. COSTS.md is built from
this file.

## Retries and fallbacks

- Up to 3 attempts on 429, 5xx, timeouts and dropped connections. The wait doubles from 4 s, plus up to
  1 s of random jitter, and honours the provider's retry-after hint up to 60 s.
- Other errors (400, 401, 403, a bad response) fail at once.
- When retries run out, `call_with_fallback()` tries the next model listed in the storyboard. This was
  needed: on 25 Nov Gemini 3.8 Flash returned 503 to every request and 3.6 Flash answered.
- For video, the fallback is Ken Burns.
- Kaggle jobs are not pushed again automatically, so a failure can't spend GPU quota twice. A push that
  times out is never treated as refused, because the job may have started. While a job runs, up to 10
  failed status checks in a row are tolerated (about 5 minutes); a failed output download is tried
  3 times. A job that is still queued or running can be picked up again with `--attach`.

## Kaggle jobs

`kaggle_jobs/*.py` are plain scripts that run on Kaggle.
1. The stage takes the settings from the storyboard and embeds them, plus any keyframes, into the
   script's `PAYLOAD` line.
2. It pushes the script as a private kernel (`kaggle kernels push`, with the accelerator and internet
   access set).
3. It polls the job's status, downloads the output into `outputs/<stage>/kaggle/<job>/`, and logs one
   runs.jsonl line per output.

The job directory keeps the job's own report (`result.json`, with setup and generation times and every
attempt) and the Kaggle log. Code and weights are pinned: a Git commit for the code, a Hugging Face
revision for the weights, both in `storyboard.json`.

**Wan 2.2 TI2V-5B on one 15 GB T4** needed four changes, made at runtime in the job, not in a fork:
- **Attention:** fp16 `scaled_dot_product_attention` with the text padding mask. The T4 has no
  flash-attention, and bf16 is emulated about 10× slower than fp16 (measured by `make smoke-gpu`).
- **Model:** fp16 weights. Loading them as fp16 also keeps CPU RAM under Kaggle's limit.
- **VAE:** on the session's second T4. With it on the same GPU as the DiT, the first job ran out of
  memory before step 1.
- **Negative prompt:** ours. Upstream's penalises "painting" and "style", which is our look.

Even then, 1280×704 needs more than 15 GB. Each shot first tries that size, then falls back to 960×512
(`fallback_max_area`, peak 14.28 GB, about 30 minutes per clip).

**ACE-Step 1.5** needs Python 3.11–3.12, but the Kaggle image is 3.13. The job therefore builds a 3.11
environment with `uv sync --frozen` from ACE-Step's own lock file, and runs the DiT alone: caption, BPM,
key, metre and length are given, so the 5 Hz language model is skipped.

## Assembly

- **Picture.**
  - A 1 s black lead-in, then the clips with hard cuts, then the end card and credits on black.
  - 0.5 s fades in and out.
  - English subtitles are burned in with libass, using the bundled Abyssinica SIL font so Amharic and
    English render the same on every machine. Each line is split into cues of at most two lines, timed
    across the measured speech.
  - 16:9 crops 1252×704 and scales to 1280×720. 9:16 crops the centre 396×704 and scales to 720×1280,
    with larger subtitles placed higher.
- **Sound.**
  - Narration starts at each shot's start. Voice and score are first normalised to −16 and −20 LUFS.
  - The score enters at the first shot whose cue isn't `none`. It follows a volume envelope drawn from
    the per-shot cues (enter 0.5, hold 0.5, build 0.7, peak 0.85, resolve 0.5, out 0.3).
  - It ducks under the voice through `sidechaincompress` with a 300 ms attack and 1.5 s release.
  - A two-pass `loudnorm` brings the mix to −14 LUFS integrated, aiming at −1.5 dBTP. The AAC encode
    adds up to about 0.3 dB, so the check runs on the finished MP4s and requires −1.0 dBTP.

## Secrets and privacy

- **Keys** are read only from `.env` and passed only to the client or, for Kaggle, to the CLI's
  environment. They are never printed or logged; `scrub()` replaces any secret value, the Kaggle username
  included, in printed errors and log lines.
- **Job names** are stored without the username.
- **Prompts** sent to external APIs describe characters by role ("a young Ethiopian mother") and never
  use full names or addresses.

## What is committed, and the clean-clone test

- **Committed:** every model output (narration, references, keyframes, raw Wan clips, music
  candidates), the Kaggle job reports, `runs.jsonl` and the final films.
- **Rebuilt, not committed:** the FFmpeg-only clips (Ken Burns, retimed Wan clips, radio previews).
  `make film` rebuilds them without keys.
- **Test on 2026-11-26:** a fresh clone with no `.env` ran `make film` in about 2 minutes.
  - It made no model calls; `runs.jsonl` stayed at 86 lines.
  - The rebuilt clips were byte-identical, so both films were cache hits.
  - With a different FFmpeg build the clips may encode differently. The films are then re-rendered,
    which takes about 4 minutes and still makes no model calls.

## Known limitations

- **Wan runs outside `make film`, and only on 2 of 9 shots.** The T4 can't hold 1280×704, so those
  clips are 960×512 upscaled.
- **The music key depends on the film's total length**, as described under Cache.
- **TTS and FLUX outputs can only be reproduced from the cache**, not by calling the model again.
- **Subtitle timing** is proportional to text length within each line, not aligned word by word.
