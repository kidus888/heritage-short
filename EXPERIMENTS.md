# Experiments


Each entry has a hypothesis, the change, the result with its evidence, and what was decided. Where no
control was run, the entry says so.

---

### 1. FLUX.2 [klein] 4B instead of 9B for images

- **Date and stage:** 25 Nov, smoke test and keyframes.
- **Hypothesis:** 9B would give better images, but the free allowance (10,000 neurons a day) has to cover
  about 70 images over two days.
- **Change:** compared the two on Cloudflare's published prices.
  - 9B costs about 1,364 neurons per image, so about 7 free images a day.
  - 4B costs about 104 neurons for 1024×576, so about 96 a day.
  - Licences: 4B is Apache 2.0, while 9B is under the FLUX non-commercial licence.
- **Result:** 4B made the smoke-test image in 8.0 s (runs.jsonl, 25 Nov 10:10 UTC).
  - In production, a 1280×704 keyframe with references averaged 164 neurons and 10 s (COSTS.md), and
    a 512×512 reference 26 neurons.
  - The busiest day used 1,771 neurons, 18% of the allowance.
  - No side-by-side quality comparison with 9B was run, because that would have used a day's budget.
- **Decision:** 4B for everything. The spare budget paid for three rounds of prompt fixes (#5–#8).

### 2. A narration budget in syllables, not words

- **Date and stage:** 25 Nov, narration.
- **Hypothesis:** the plan's budget of 130–220 words gives 60–90 s of Amharic speech.
- **Change:** voiced the 9-shot draft (133 Amharic words, within the budget) and measured every WAV.
- **Result:** 501 Ethiopic syllables became 99.3 s of speech and 109 s of shots, over the 90 s limit.
  - The measured pace was 4.3–5.4 syllables per second (mean 5.05).
  - Amharic words are long (an Ethiopic letter is a whole syllable), so a word count hides most of the
    length.
- **Decision:** `make validate` now budgets 250–380 syllables, about 50–75 s of speech.
  - The lines were cut to 324 syllables, keeping every beat. Recorded again on 26 Nov, they gave
    68.0 s of speech, 75.2 s of shots and an 81.7 s film.
  - The second recording was a little slower (4.77 syllables per second, range 3.9–5.4), partly
    because of the pause tags (#4).

### 3. Spacing TTS requests 21 s apart

- **Date and stage:** 25–26 Nov, narration.
- **Hypothesis:** 9 TTS calls back to back will fit the free tier.
- **Result, first run** (25 Nov 15:03–15:06 UTC): calls about 4 s apart got 429 "limit: 3 requests per
  minute" on s07 and s09. s09 needed three attempts, and one 429 cited "10 requests per day".
- **Change:** `narration.py` waits at least 21 s between calls.
- **Result, second run** (26 Nov 09:29–09:32 UTC): 9 of 9 succeeded on the first attempt, with no 429s.
- **Decision:** keep the spacing, and batch narration edits. A full re-voice uses 9 of the day's 10
  requests.

### 4. Pause tags inside Amharic text

- **Date and stage:** 25–26 Nov, narration.
- **Hypothesis:** Gemini TTS honours English `<short pause>` and `<long pause>` tags inside Amharic text
  instead of reading them aloud.
- **Change:** tags placed at sentence breaks in s04, s05, s06, s07 (long) and s09. The validator strips
  them before checking for non-Ethiopic letters.
- **Result:** the tags were silent, never spoken. The measured gaps were 0.5–1.05 s for a long pause and
  0.4–0.8 s for a short one (s07's long pause is about 1.0 s on the radio cut).
- **Decision:** use tags for timing. Delivery ("warm, calm and unhurried storytelling") goes in the
  separate style field, not in the text.

### 5. Character reference images for consistency

- **Date and stage:** 25 Nov, keyframes.
- **Hypothesis:** conditioning every keyframe on per-character reference images (FLUX.2 klein accepts
  up to 4 as `input_image_0..3`) keeps the grandmother, the boy and the donkey consistent across 9 shots.
- **Change:**
  1. Made one 512×512 full-figure reference per character on a plain background (seeds 301–303).
  2. Sent the references of every character in a shot alongside its prompt.
- **Result:** on the contact sheet, clothes, hair and build stayed consistent across shots. Each
  reference adds about 5 neurons per image. No text-only control was run.
- **Side effect:** see #6.

### 6. Naming the setting, so the references' background doesn't leak

- **Date and stage:** 25–26 Nov, keyframes.
- **Observation** (first set, 25 Nov 16:41 UTC): s04, s06 and s07 sat on the references' plain cream
  background. Their prompts never said where the scene happens, so FLUX copied the reference.
- **Change:** every shot prompt names its setting, for example "on the steep, dusty mountain path with
  eucalyptus trees".
- **Result** (fix round 1, 26 Nov 09:29 UTC): s04 now stands on the mountain path, with the mother's hand
  on the boy's shoulder. Settings appear in all three shots.
- **Takeaway:** a reference image carries its background with it unless the prompt replaces it.

### 7. Concrete Ethiopian details instead of generic place words

- **Date and stage:** 25–26 Nov, keyframes.
- **Observation** (first set): "mountain town" gave s05 a Mediterranean market with white buildings and
  striped awnings, and s06's buyer wore a modern polo shirt.
- **Fix round 1** added tin-roofed stalls and people in white shawls. s05 was fixed, but s01's village
  houses came out European and s06's buyer still didn't look Ethiopian.
- **Fix round 2** (26 Nov 10:50 UTC) named round thatched huts among eucalyptus for s01, and an older
  bearded man in a white shawl for s06. Both were fixed.
- **Takeaway:** generic words such as "village", "market" and "buyer" default to Western or
  Mediterranean imagery. Name local materials, clothing and plants.
- **Still visible:** a small signature-like scribble in a corner of s06.

### 8. No references and no character text for the extreme-wide shot

- **Date and stage:** 25–26 Nov, keyframes.
- **Observation:** s01 was meant as an extreme wide shot, but the figures came out mid-sized. The full
  character descriptions were in the prompt even though no reference images were sent.
- **Change:** `no_references_for: ["extreme wide"]` and an empty `cast_without_references`. The figures
  are described only by the shot prompt.
- **Result:** the round-1 review raised only s01's houses (#7), not the size of the figures.

### 9. Avoiding text in images, and using a reference only when its character is listed

- **Date and stage:** 26 Nov, keyframes.
- **Observation** (fix round 1): s07, the exercise book, had garbled scribbled "writing" on the page, and
  the boy no longer matched his reference.
- **Change:** the book is closed, and the grandmother was added to s07's characters so her reference is
  sent too. The hand in the frame is hers.
- **Result** (fix round 2): no garbled writing; the boy matches his reference, and the hand comes from her
  white shawl.
- **Quirk:** a second shawled figure's hand appears on the right.
- **Takeaway:** image models can't write, so keep text out of the frame (the same reason s09 shows a pencil
  on a notebook rather than handwriting). References only apply to characters the shot lists.

### 10. fp16 instead of bf16 for Wan 2.2 on a T4

- **Date and stage:** 26 Nov, `make smoke-gpu` and shots.
- **Hypothesis:** Wan's default bf16 will be slow on the T4.
- **Change:** a tiny Kaggle job measured matrix-multiply throughput.
- **Result:** on the T4 (sm 7.5), fp16 ran at 22.9 TFLOPS and bf16 at 2.3, because bf16 is emulated.
  - Wan was run in fp16, with PyTorch's `scaled_dot_product_attention` in place of flash-attention.
  - Both clips came out with finite values (checked in the job), at about 59 s per denoising step at
    960×512 with 121 frames.
- **Decision:** fp16 for Wan on T4s. There is no bf16 baseline, since at 10× the cost it would not have
  finished in the time available.

### 11. Where the VAE lives, and which frame size fits in 15 GB

- **Date and stage:** 26 Nov, shots (Kaggle jobs `wan-3d677aed`, `wan-3f419952`).
- **Job 1:** the VAE was on the same T4 as the fp16 DiT.
  - At 1280×704 it ran out of memory at step 0 (13.03 GB in use, asking for 1.88 GiB more).
  - The 960×512 retry then also ran out (14.3 GB still held from the first attempt).
- **Job 2:**
  - the VAE was moved to the session's second T4;
  - the DiT is moved to the CPU after an out-of-memory error so the retry starts clean.

  Result: 1280×704 still ran out of memory (peak 15.31 GB). 960×512 succeeded for both shots, with a
  peak of 14.28 GB, in 1,781 s and 1,787 s.
- **Takeaway:** Wan 2.2 TI2V-5B at 1280×704 needs more than a T4's 15 GB even in fp16 with the VAE moved
  elsewhere. 960×512 is the practical ceiling, and the job now tries the large size, then the fallback.

### 12. Fitting a 5 s Wan clip to an 8 s shot

- **Date and stage:** 26 Nov, shots.
- **Hypothesis:** slowing Wan's 121 frames (5.04 s) to the narration's 8.0–8.4 s with frame blending looks
  acceptable.
- **Change:** `setpts` and `framerate` (blended in-between frames). At first the 960×512 picture was
  scaled straight to 1280×704; it is now scaled to cover the frame and cropped.
- **Result:**
  - Direct scaling squeezed the picture by about 3%, because 960×512 is wider than 1280×704. The cover
    crop removes 20 px from each side instead.
  - Blended frames are slightly soft, but with no double images (checked on consecutive frames of s02).
- **Decision:** keep both clips.

### 13. Music: three seeds of one caption with Ethiopian instruments

- **Date and stage:** 26 Nov, music (Kaggle job `music-bf616d75`).
- **Hypothesis:** a caption that names the krar, with acoustic guitar and wooden flute at 72 BPM in
  A minor, gives a score that sits under Amharic narration.
- **Change:** ACE-Step 1.5 turbo, DiT only (8 steps), 86 s, seeds 7, 8 and 9 in one batch.
- **Result:** generating all three took 24.8 s on the T4 after a 35.2 s model load.

  | Candidate | Loudness | Loudness range |
  |---:|---:|---:|
  | 1 | −18.8 LUFS | 8.9 LU |
  | 2 | −17.0 LUFS | 6.1 LU |
  | 3 | −17.1 LUFS | 5.4 LU |

  Each was previewed in the full film mix, with ducking and cues.
- **Decision:** the author chose candidate 2 by ear. The plan's control, the same caption without
  Ethiopian instruments, was not run.

### 14. True-peak headroom for the AAC encode

- **Date and stage:** 26 Nov, assemble.
- **Hypothesis:** normalising the mix to −1.0 dBTP keeps the delivered MP4 under −1.0 dBTP.
- **Result:** both encoded films measured −0.8 dBTP, because AAC adds about 0.2 dB of overshoot.
- **Change:** loudnorm aims at −1.5 dBTP (`LOUDNORM_TP`), and the check now measures the delivered MP4s.
- **Result:** −14.1 LUFS and −1.2 dBTP in both formats.

### 15. Which Gemini text model answers on the free tier

- **Date and stage:** 25 Nov, smoke test and script.
- **Observation:** Gemini 3.8 Flash answered none of 21 requests across 7 runs (20 returned 503
  "experiencing high demand", 1 returned 429 with a 20-requests-per-day limit). Gemini 3.6 Flash answered
  3 of 4: the smoke test, the storyboard draft (32 s, 3,113 output tokens) and a translation. The
  fourth failed with a 400 caused by our schema, not by availability (FAILURES.md #2).
- **Decision:** 3.6 Flash is the main model for translation, with 3.8 as the fallback. The draft keeps 3.8
  first and falls back automatically.
