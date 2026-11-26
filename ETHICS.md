# Ethics: consent, provenance, labelling and licences

## 1. Consent record

**TO FILL IN (author).** The film tells a story about the author's grandmother and father, so consent comes
from them or, if they cannot give it, from the family.

| Item | Record |
|---|---|
| Whose story | The author's grandmother (and the author's father as a boy) |
| Who gave consent, and their relationship to the author | |
| Date and how it was given (in person, phone, message; kept where?) | |
| What they agreed to: telling this story publicly (GitHub, a public post) | |
| What they agreed to: an illustrated depiction, not a likeness or photograph | |
| What they agreed to: a synthetic Amharic voice narrating as the grandchild (no voice cloning) | |
| What they agreed to: AI-generated images, video and music | |
| Anything they asked to leave out or change | |

## 2. Where the story came from

Honesty about this matters, because the film speaks in the first person ("my grandmother…").

- **Title and subject:** the author gave the title, *The Road to Dessie Market*, and said it is about
  their grandmother.
- **Details:** the coding agent (Claude) wrote the story notes (`story/notes.md`) from that title on
  25 Nov 2026, and the author accepted them as written. They cover the donkey with butter and eggs, the
  half-day walk with the boy, the exercise book bought instead of cloth, and the father becoming the
  first in the family to read and write. `story/notes.md` and `meta.provenance` in the storyboard both
  record that **these details had not been checked with family**.
- **Script:** Gemini drafted the storyboard from the notes. The coding agent wrote the shortened Amharic
  and English narration and the s03 line, and the author approved them.

**TO FILL IN (author):** one of these:
- (a) the details were checked with family, by whom, and what changed; or
- (b) the details were not checked, and the film and post present the story as *inspired by* the
  grandmother's journey rather than as a record of it.

## 3. Likeness, voice and privacy

- **No real likeness.**
  - The people are hand-painted-style illustrations, drawn from three text descriptions by role ("a young
    Ethiopian mother in her early thirties…", "an eight-year-old Ethiopian boy…").
  - No photographs of family members were used as inputs.
  - The only reference images are the model's own character sheets.
- **No voice cloning.**
  - The narration uses a stock Gemini TTS voice (Sulafat).
  - The narrator is the grandchild, not the grandmother, so a synthetic voice never speaks *as* her.
- **Private details stay out of the pipeline.**
  - Prompts sent to external APIs use roles, not names, and give no address. The only place named is the
    city of Dessie.
  - Prompts aren't written to `runs.jsonl`, because they can carry family details.
  - API keys and the Kaggle username are removed from every log line and printed error (`scrub()` in
    `pipeline/common/config.py`).
  - Commits use the author's GitHub no-reply email.

## 4. AI labelling

- **In the film:** the end card's last lines (from `end_card.credits` in the storyboard) read:
  - Made with generative AI tools
  - Script and translation: Gemini · Voice: Gemini TTS
  - Images: FLUX.2 [klein] 4B · Motion: Wan 2.2 and FFmpeg
  - Music: ACE-Step 1.5

  **Gap:** the credits don't mention that the coding agent (Claude) wrote the story notes and the
  narration (section 2). Adding a line such as "Story and narration text: drafted with Claude" to
  `end_card.credits` and running `make assemble` would fix it. That re-renders the film locally (about
  4 minutes, no model calls) and gives the film files new names.
- **In the repository:** the README and ARCHITECTURE.md say that every asset is generated, and `runs.jsonl`
  records every model call.
- **In the public post:** **TO DO (author):** turn on the platform's AI-content label when posting, and
  say in the caption that the film was made with AI tools.

## 5. Cultural representation

The first images defaulted to non-Ethiopian settings: a Mediterranean market, European houses, a buyer in
a polo shirt. Prompts were rewritten twice with concrete local details: tin-roofed stalls, white shawls,
round thatched huts, eucalyptus (EXPERIMENTS.md #7). The images are still an outsider model's
interpretation of a 1950s–60s highland market, not a historical record. Known imperfections are listed in
FAILURES.md #7.

## 6. Licences

| What | Used for | Licence | Source |
|---|---|---|---|
| Gemini 3.6 / 3.8 Flash (Google) | storyboard draft, translation | Gemini API Terms of Service (via Google AI Studio, free tier) | ai.google.dev |
| Gemini 3.8 Flash TTS (Google) | Amharic narration | Gemini API Terms of Service | ai.google.dev |
| FLUX.2 [klein] 4B (Black Forest Labs) | character references, keyframes | Apache 2.0 (the 9B model is non-commercial only, one reason it was not used) | huggingface.co/black-forest-labs/FLUX.2-klein-4B; run on Cloudflare Workers AI |
| Wan 2.2 TI2V-5B (Alibaba) | image-to-video for s02 and s05 | Apache 2.0 (weights and code) | huggingface.co/Wan-AI/Wan2.2-TI2V-5B, github.com/Wan-Video/Wan2.2 |
| ACE-Step 1.5 | the score | MIT (weights and code) | huggingface.co/ACE-Step/Ace-Step1.5, github.com/ACE-Step/ACE-Step-1.5 |
| Abyssinica SIL | Amharic and English text in the film | SIL Open Font License 1.1, licence bundled in `assets/fonts/` | software.sil.org |
| FFmpeg | Ken Burns, retiming, mixing, subtitles, encoding | LGPL/GPL; the system's FFmpeg is called, not redistributed | ffmpeg.org |
| Python packages | the pipeline | open-source licences, pinned in `requirements.txt` | PyPI |

The licences of FLUX.2 klein 4B, Wan 2.2 and ACE-Step 1.5 were checked on their Hugging Face and GitHub
pages on 2026-11-26. Each model runs on the provider's platform under that platform's terms (Cloudflare,
Kaggle).
