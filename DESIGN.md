# Design

## Brief

- **Audience:** family, including relatives abroad, watching on a phone. The 9:16 cut is the main
  version; 16:9 is for larger screens.
- **Feeling at the end:** gratitude.
- **Narrator:** the grandchild, in the first person ("my grandmother…"). A synthetic voice speaking
  *as* the grandmother would come close to impersonating her; the grandchild telling her story does not.
- **How might we** help relatives abroad feel what one walk to Dessie market meant to our family, in
  90 seconds on a phone?
- **Story** (`story/notes.md`): before dawn on market day, a young mother walks from her village in the
  hills outside Dessie with a donkey loaded with butter and eggs, and her small son beside her. At the
  market she sells everything. Instead of cloth for herself, she buys him an exercise book and a pencil.
  He becomes the first in the family to read and write. *Provenance: see ETHICS.md.*

## Decisions and why

| Decision | Choice | Why |
|---|---|---|
| Length | 81.7 s: 75.2 s of shots, 1 s lead-in, end card and credits | Inside 60–90 s with room for the dedication |
| Shape of the story | One person, one road, one turning point (s07, the exercise book) | Fewer characters and places means fewer consistency failures |
| Look | One fixed style block on every prompt: warm hand-painted gouache, amber and terracotta, painterly. Light always "warm, low golden sunlight from the left" | Illustration, not photorealism, avoids anyone's real likeness. One light direction keeps cuts from jumping |
| Characters | Three text descriptions by role (grandmother as a young mother in her thirties, father as an eight-year-old boy, the donkey), each rendered once as a reference image | The same description and reference on every shot keeps faces and clothes consistent; no names are sent to any model |
| Framing | Keyframes at 1280×704 with the subject centred; the contact sheet draws the 9:16 crop so every shot is checked for the vertical version | The phone version is the main one |
| Language | Amharic narration (Gemini TTS, voice Sulafat, style "warm, calm and unhurried storytelling"), English subtitles burned in | The family's language first; subtitles for relatives who read English more easily |
| Narration length | A budget of 250–380 Ethiopic syllables, checked by `make validate` | A word budget gave 109 s. Amharic's pace is better measured in syllables (EXPERIMENTS.md #2) |
| Shot length | Set by each line's measured speech plus 0.8 s | Pictures follow the voice, not the other way round |
| Motion | Ken Burns on every shot, varied direction from shot to shot. Wan 2.2 video on s02 (the walk) and s05 (the market crowd) | One Wan clip costs about 100 keyframes in GPU time (COSTS.md). These are the two shots whose action is movement |
| Music | Instrumental: krar, acoustic guitar and wooden flute; 72 BPM, A minor. It enters at s02 after a voice-only opening, builds through the market, peaks at s07, then resolves | The opening line lands in silence; the score follows the story's arc and always stays under the voice |
| Mix | Voice over music with sidechain ducking, −14 LUFS, true peak under −1 dBTP | Phone speakers and platform loudness targets |
| Subtitles | At most two lines; 42 characters per line on 16:9, 28 on 9:16, placed higher on 9:16 | Stays clear of phone UI in the vertical safe area |
| Ending | The dedication in Amharic and English ("Dedicated to those who walked before us so we could learn to write."), then the AI credits | Ends on the feeling, then says plainly how it was made |

## Shot list

| Shot | Beat | Framing and camera | Music cue | Motion | Reason |
|---|---|---|---|---|---|
| s01 | Dawn breaks over the highland hills as the journey begins | extreme wide, high angle, slow push in | none | Ken Burns push in | Establishes the vastness of the landscape and the long road ahead |
| s02 | The grandmother leads the packed donkey alongside her young son | wide, eye level, slow tracking | enter | **Wan** | Shows the quiet bond and early-morning determination of mother and child |
| s03 | Walking past tall eucalyptus trees and terraced fields | wide, low angle, slow pan right | hold | Ken Burns pan left | The passage of time and the effort of the journey |
| s04 | The grandmother encourages her tired son | medium, eye level, slow push in | hold | Ken Burns push in | Maternal warmth and perseverance |
| s05 | Arrival at the Dessie market | wide, high angle, slow tilt up | build | **Wan** | Introduces the destination after the long walk |
| s06 | Selling all the butter and eggs | medium close-up, over the shoulder | build | Ken Burns pan left | The reward for the morning's labour |
| s07 | She buys an exercise book and pencil instead of cloth | close-up, eye level, slow push in | peak | Ken Burns push in | The turning point: her son's future over her own needs |
| s08 | Walking home, the boy holds his new book proudly | medium, eye level, slow tracking | resolve | Ken Burns pan right | The first spark of literacy |
| s09 | Today: a pencil on an open notebook at the grandchild's desk | medium close-up, over the shoulder, slow pull out | out | Ken Burns pull out | Connects her sacrifice to the storyteller's gratitude |

## How the storyboard changed

Before git was set up, changes were made in the session; after that, each one is in the git history.

1. **First draft** (25 Nov). Gemini Flash turned the story notes into a 9-shot storyboard
   (`outputs/script/draft-74bc8329.json`).
2. **Edits 1–7** (25 Nov, approved by the author):
   1. the grandmother is a woman in her thirties, not "elderly", because she is a young mother in this story;
   2. s09 shows a pencil on an open notebook instead of handwriting, which image models garble;
   3. one light direction, "from the left", and s08's "late afternoon" dropped;
   4. the music key changed to A minor;
   5. s07's Ken Burns move changed so that s06 and s07 don't repeat the same move;
   6. s01 says "her village" in both languages (the Amharic had said "my father's village"), and the donkey carries baskets in every shot;
   7. Gemini 3.6 Flash became the main text model while 3.8 was down.
3. **s03's Amharic** (25 Nov). The draft's line contained Hebrew letters. The author chose a hand-written
   replacement over Gemini's re-translation.
4. **Narration cut** (25 Nov). The first recording ran 109 s. Every line was shortened, from 501 to
   324 syllables, keeping each beat; recorded again on 26 Nov, the shots run 75.2 s.
5. **Keyframe prompts, two rounds** (25–26 Nov):
   - every shot now names its setting, because without one FLUX copied the plain background of the
     reference images;
   - Ethiopian specifics were added: tin-roofed stalls and white shawls at the market, round thatched
     huts in the village, an older man in a white shawl as the buyer;
   - s01 is drawn without character references so the figures stay small in the landscape;
   - s07 shows a closed book and includes the grandmother, so her reference image is used.

   Details are in EXPERIMENTS.md #5–8.
6. **Wan shots** (26 Nov). s02 and s05 use Wan video. In s05 a passer-by crosses the foreground for
   about 2.5 s. It was kept, because it shows the "crowds and colours" the narration describes.
7. **Score** (26 Nov). Candidate 2 of 3 was chosen after listening to all three in the film mix.

## User tests

The plan calls for two tests with three or more people each, asking:
- What was it about?
- What did you feel at the end?
- Where did your attention drift?
- Which words sounded wrong?

### Test 1: radio cut (voice only)

- **Date, people:** 30 Nov 2026. Three friends, different people from Test 2, none of whom had seen
  the film. Each listened only to the voice-only radio cut (the Amharic narration over the
  placeholder drone, `outputs/radio/radio-10ec7498.mp4`, sent as an MP3) and answered in writing.
  The plan puts this test before any pictures are made; here it ran after the film was finished.
- **What they said** (answers to question 4, which words sounded wrong, are not included here):

  | | Friend 1 | Friend 2 | Friend 3 |
  |---|---|---|---|
  | What was it about? | A grandmother's sacrifice to support her *grandson's* education | A grandmother selling her goods to buy school supplies for her *grandson* | The importance of family sacrifice and education |
  | What did you feel at the end? | Happy and emotional | Touched by her love and kindness | Inspired and emotional |
  | Where did your attention drift? | During the slower parts of the journey | During the market description | A little during the middle narration |

  **What this tells us:**
  - **The story and the feeling work by voice alone.** All three understood the
    sacrifice-for-education story and ended moved, without any pictures.
  - **The relationship is unclear in the Amharic itself.** Two of three heard the boy as her
    *grandson*, as in Test 2. So the problem isn't only the English subtitle: the narration never
    says plainly that he is her son.
  - **The middle drags.** Listeners drifted during the journey and the market (s02–s05), the same
    stretch where Test 2's viewers drifted.
- **What changed:** nothing in this version of the film. Test 1 confirms Test 2's next steps and
  changes one of them: making clear that the boy is her son needs the Amharic line for s02 to change,
  not only its subtitle. That is one new narration call, plus a new music job if the film's length
  changes.

### Test 2: near-final cut (the 9:16 film)

- **Date, people:** 30 Nov 2026. Three friends, all Amharic speakers. Each watched the 9:16 film
  (`film_9x16-6489f05b.mp4`) on their own phone and answered the four questions in writing.
  The film was already finished when this test ran.
- **What they said:**

  | | Friend 1 | Friend 2 | Friend 3 |
  |---|---|---|---|
  | What was it about? | A hardworking grandmother who sacrificed to support her *grandson's* education | A grandmother who sold her goods to buy school supplies for her *grandson* | Love, family sacrifice and the importance of education |
  | What did you feel at the end? | Emotional and touched; reminded of what grandparents sacrifice | Happy and inspired; a small sacrifice meant so much to the child | Emotional and grateful for the sacrifices people make for our future |
  | Where did your attention drift? | A little during the walking scenes, which felt slow | During some narration, which was slower than the pictures | Slightly in the middle, while the grandmother walks the road |
  | Which words sounded wrong? | "Fruit of her sweat"; suggested "fruits of her hard work" | "Were the fruit of her sweat" | "Fruit of her sweat"; suggested "the result of her hard work" |

  **What this tells us:**
  - **The feeling landed.** All three ended moved, grateful or inspired, which is the gratitude the
    brief aimed for.
  - **The relationship didn't.** Two of three read the boy as her *grandson*. He is her son, the
    narrator's father, and the s02 subtitle ("took my father, then a small boy") did not make that
    clear enough.
  - **One subtitle reads as a literal translation.** All three flagged s06's "the coins in her hand
    were the fruit of her sweat", a word-for-word rendering of the Amharic idiom.
  - **The walk drags.** All three drifted during the walking shots (s02–s04).
- **What changed:** nothing in this version of the film. Three changes are recorded as next steps:
  1. s06's subtitle: "the fruit of her sweat" → "the reward for her hard work";
  2. s02's subtitle: "took my father" → "took her son, my father", so the boy's relationship is clear;
  3. a tighter walk (s02–s04). Shot lengths follow the Amharic voice, so this means shorter narration
     lines, a new recording and a new music job.

  The two subtitle fixes change no model output (the Amharic stays the same); only the film is
  re-rendered.
