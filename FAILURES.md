# Failures

Each entry gives the symptom, the cause, what was tried, the fix that stuck and where the evidence
is. They are in the order they happened.

---

### 1. Gemini 3.8 Flash unavailable for a whole day

- **When:** 25 Nov, 10:10–12:54 UTC (smoke test, draft, translation).
- **Symptom:** `503 … gemini-3.8-flash is currently experiencing high demand`. 20 of 21 attempts
  returned it, and the last returned `429 … limit: 20 requests per day on Free Tier`.
- **Tried:** reruns with backoff (2 s, then 4 s) over almost three hours.
- **Fix:** `call_with_fallback()` moves to the next model in the storyboard once retries run out.
  Gemini 3.6 Flash answered, and became the main translation model.
- **Evidence:** the runs.jsonl lines with `"model": "gemini-3.8-flash"`.

### 2. The storyboard draft rejected: schema too complex

- **When:** 25 Nov 12:49 UTC, `make draft`.
- **Symptom:** `400 … The specified schema produces a constraint that has too many states for serving`.
- **Cause:** the full storyboard JSON Schema, with descriptions, limits and nested objects, was sent as
  Gemini's response schema.
- **Fix:** Gemini now gets only types, enums and required fields. The field descriptions go into the
  prompt as notes, and the limits are enforced afterwards by `make validate`. The next attempt
  (12:51 UTC) succeeded.

### 3. Hebrew letters inside the Amharic narration

- **When:** 25 Nov, after the draft.
- **Symptom:** s03's Amharic line contained Hebrew letters. TTS would have read them as another
  language, or garbled them.
- **Fix:**
  - `make validate` now rejects any non-Ethiopic letter in `narration.am`.
  - `script.py translate --shot` can repair a storyboard that fails that check.
  - For s03, the author chose a hand-written line over Gemini's re-translation.

### 4. The first narration ran 109 s

- **When:** 25 Nov 15:03 UTC, `make narration`.
- **Symptom:** nine WAVs totalling 99.3 s of speech, giving 109 s of shots, over the 90 s limit.
- **Cause:** the budget was in words (130–220). Amharic words are long, and 133 words came to 501
  syllables.
- **Fix:** a syllable budget (250–380) in `make validate`, and every line shortened to 324 syllables in
  total. The quota allowed only one more full recording, so the new text was finished before any TTS
  call. See EXPERIMENTS.md #2.

### 5. TTS rate limits: 3 a minute, 10 a day

- **When:** 25 Nov 15:03–15:06 UTC.
- **Symptom:** 429s on s07 and s09 (`limit: 3 requests per minute`, then `limit: 10 requests per day`).
  The retries recovered both.
- **Fix:** `narration.py` waits 21 s between calls. On 26 Nov there were no 429s. Narration edits are now
  batched, because a full re-voice uses 9 of the day's 10 requests. See EXPERIMENTS.md #3.

### 6. Silence check measured the wrong files

- **When:** during the narration pause check.
- **Symptom:** an FFmpeg `silencedetect` loop over the narration WAVs found nothing.
- **Cause:** every shot had two WAVs (the old take and the new one), so the glob passed two files where
  the command expected one.
- **Fix:** measured the current WAV of each shot, taking the paths from the storyboard with Python.

### 7. Keyframes off-brief: borrowed backgrounds, wrong places, scribbles

- **When:** 25 Nov 16:41 UTC (first set), then two fix rounds on 26 Nov.
- **Symptoms:**
  - s04, s06 and s07 sat on the references' plain cream background;
  - s05 looked Mediterranean, and s06's buyer wore a polo shirt;
  - s01's houses looked European, and its figures were too large for an extreme wide shot;
  - s07 had garbled "writing", and the boy didn't match his reference;
  - s04 and s06 had small signature-like scribbles.
- **Fix:** named settings in every prompt, concrete Ethiopian details, no references for the
  extreme-wide shot, a closed book in s07, and the grandmother listed in s07. These took two rounds and
  about 1,500 neurons. See EXPERIMENTS.md #6–#9.
- **Still visible:** a scribble in s06, and an extra hand at the edge of s07.

### 8. The Kaggle CLI wouldn't start

- **When:** 25 Nov, first Kaggle setup.
- **Symptom:** the pinned `kaggle==2.2.5` failed on import.
- **Cause:** it imports `six` without declaring it as a dependency.
- **Fix:** `six==1.17.0` was added to `requirements.in`, with a comment, and requirements were locked
  again.

### 9. The GPU check job crashed

- **When:** 26 Nov 09:35 UTC, `make smoke-gpu`.
- **Symptom:** `KaggleError: …/heritage-short-gpu-check ended with status error`.
- **Cause:** the job called `nvidia-smi`, which wasn't on that machine.
- **Fix:** the probe is wrapped in try/except and reports what it can.

### 10. Kaggle ran GPU jobs on CPU, without internet

- **When:** 26 Nov 09:37–09:41 UTC.
- **Symptom:** jobs requested on L4 ×1, L4 and T4 were accepted and finished, but with `torch …+cpu`,
  no GPUs and no internet. One was logged as `ok` (09:37) before the check below existed. Its 70 s are
  not GPU time, and COSTS.md excludes them.
- **Cause:** the Kaggle account wasn't phone-verified. Kaggle gives no error; it silently downgrades.
- **Fix:** the author verified the account by phone, and the T4 ×2 run at 10:06 UTC found both GPUs.
  `smoke_gpu.py` now treats "ran without a GPU" as a refusal and moves to the next accelerator.

### 11. The L4 never left the queue

- **When:** 26 Nov, `make smoke-gpu`.
- **Symptom:** a job on `NvidiaL4X1` stayed queued, and the run waited on it.
- **Fix:** T4 ×2 is tried first. The smoke test gives up on an accelerator after 5 minutes in the queue,
  and each accelerator gets its own job name, so a new push never collides with a job still queued
  elsewhere.

### 12. The Kaggle username showed up in output and reports

- **When:** 26 Nov.
- **Symptom:** the full kernel id (`username/slug`) appeared in a progress line and in the GPU reports in
  `outputs/smoke/`.
- **Fix:**
  - only the job name is printed and stored;
  - the existing reports were redacted;
  - `scrub()` removes the username from log lines, as it does for keys.

  Before every commit, the files were checked against all `.env` values.

### 13. Pushing the Wan job was rejected: script too big

- **When:** 26 Nov 10:20 UTC, `make shots-wan`.
- **Symptom:** `kaggle kernels push failed (1): 400 Client Error: Bad Request` for both shots.
- **Cause:** the keyframes are embedded in the job script, which made it about 2.8 MB.
- **Fix:** keyframes travel as JPEG at quality 4, which brings the script to about 510 KiB, and Kaggle
  accepted it. The cache key still uses the original keyframe file.

### 14. A queued job abandoned while it was still alive

- **When:** 26 Nov 10:33 UTC.
- **Symptom:** `heritage-short-wan still queued for NvidiaTeslaT4 after 600 s`, logged as failed for s02
  and s05. The job itself stayed queued on Kaggle, then ran.
- **Fix:**
  - `kaggle.finish()` and `python -m pipeline.shots wan --attach` pick up a job that is already pushed;
  - Wan and music jobs have no queue timeout (`queue_timeout_s: null`).

  The two `failed` lines at 10:33 belong to the job that finished at 11:04.

### 15. Two commands writing the same files

- **When:** 26 Nov.
- **Symptom:** a `make shots` run started while the Wan job's collection step was also building clips.
  The two collided on a temporary file rename.
- **Effect:** harmless. The write is atomic, and the rerun was a cache hit.
- **Fix:** don't run a stage alongside a Kaggle collection step for the same stage.

### 16. Wan 2.2 out of GPU memory on the T4

- **When:** 26 Nov 11:04 UTC (job `wan-3d677aed`, 1,251 s of session time).
- **Symptoms:**
  - at 1280×704: `CUDA out of memory. Tried to allocate 1.88 GiB … 13.03 GiB is allocated by PyTorch`
    at step 0;
  - the 960×512 retry also ran out, because the first attempt's tensors were still on the GPU (14.3 GB).
- **Cause:** the fp16 DiT (about 10 GB) and the fp32 VAE (about 2.8 GB) on one 15 GB T4, plus a
  1.88 GiB time embedding.
- **Fix** (job `wan-3f419952`):
  - the VAE runs on the session's second T4;
  - the DiT is moved to the CPU after an out-of-memory error, so the retry starts clean.

  1280×704 still ran out (peak 15.31 GB). 960×512 worked for both shots: peak 14.28 GB, about 30 minutes
  each. See EXPERIMENTS.md #11.
- **Lost:** about 21 minutes of T4 session time, priced at $0.12 (COSTS.md).

### 17. Wan clips squeezed horizontally

- **When:** 26 Nov, after the Wan job.
- **Symptom:** the 960×512 clips were scaled straight to 1280×704, squeezing the picture by about 3%.
- **Fix:** scale to cover the frame and crop 20 px from each side.

### 18. The delivered films went over the true-peak limit

- **When:** 26 Nov, `make assemble`.
- **Symptom:** the mix was normalised to −1.0 dBTP, but the encoded MP4s measured −0.8 dBTP.
- **Cause:** AAC encoding overshoots the PCM mix.
- **Fix:** loudnorm aims at −1.5 dBTP, and the loudness check now measures the delivered files: −1.2 dBTP.
  See EXPERIMENTS.md #14.

### 19. Looking for Wan's code in the wrong repository

- **When:** 26 Nov, while pinning versions.
- **Symptom:** the GitHub API returned 404 for `Wan-AI/Wan2.2`.
- **Cause:** the weights are on Hugging Face under `Wan-AI`, but the code is on GitHub under
  `Wan-Video/Wan2.2`.
- **Fix:** the storyboard pins both separately: a code commit and a weights revision.

### 20. Publishing: SSH key refused, private email in commits

- **When:** 26 Nov, first push.
- **Symptoms:**
  - `git push` failed with `Permission denied (publickey)`, because the laptop's key wasn't on the
    GitHub account;
  - the local commits carried a personal email, which a public repo would publish.
- **Fix:**
  - the author added the public key to GitHub;
  - before the first push, the commits' author email was rewritten to the account's GitHub no-reply
    address;
  - rebuildable test videos were removed from the history, so the public repo holds only model outputs
    and the final films.
