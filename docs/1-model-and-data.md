# Model and data

What the separator is, what it was trained on, and how the model in the app was chosen.
Written from the project's 37 internal step reports (Spanish, kept in the research repo), 3 to 20 December 2026.

## 1. In one picture

```
 public models, judged by ear ─► KJ Mel-Band RoFormer (MIT, 384 × 6)            base
                                        │
                     fine-tuning on Kaggle (2 × T4), 7 sessions
                                        │
   s1  s2  s3        s4             s6          s5                 s7a  7b-E  7b-T
   ↪   ✅  ❌        ↪              ↪           ✅ in the app       ❌    ❌    ❌
       │            codec aug.     more data,  instrumental head,
       │            EMA, bleed/    loss trunc. slow trunk, from
       │            full loss      stacked     s6 step 500
       ▼                           vocals
   "Lead only" mode                                  ✅ = kept  ↪ = superseded  ❌ = dropped
```

## 2. Base model

The Mel-Band RoFormer splits the spectrogram into 60 overlapping mel bands, turns each band into a token and runs
6 layers of two transformers: one across time (each band looks at its 801 frames), one across frequency (each frame
looks at its 60 bands). There are no convolutions. It outputs complex masks.

Several public separators were compared by listening on the user's rap songs (report 07): KJ's model came first,
ahead of deux, becruily, viperx and unwa, and its MIT license makes it a clean base. Everything after is a fine-tune
of it.

## 3. Data

| Source | Use | Notes |
|---|---|---|
| MoisesDB (Kaggle mirror) | stems of real songs, about 17 rap songs | CC BY-NC-SA: non-commercial, private research |
| MUSDB18-HQ | stems, 8 rap songs | research license |
| Cambridge-MT | 13 songs (session 3), 52 (round 6) | educational use, with the user's OK |
| FMA hip-hop beats (archive.org) | 186 instrumentals to mix with vocals | Creative Commons |
| Official instrumental + acapella pairs (YouTube) | real rap, real production | private, research only; 10 pairs dropped for vocals in the instrumental |
| ccMixter | — | dropped: HTTP 403 on every route; the API was not used |
| Looperman | — | dropped: its license forbids AI training |

There were only about 25 rap songs with real stems (≈ 1.5 h). The training mixer multiplies them: 50 % of examples
keep a song's own vocals and beat, 50 % cross the vocals of one song with the beat of another, plus gain, channel
swap and polarity augmentations (report 02). Artists never cross between train, validation and test.

Evaluation always used separate data: a test split, 58 short clips, and 6 full private songs for blind listening. None of their artists were used in training.

## 4. Metrics and the rule

```
 d = instrumental estimate − true instrumental, per time-frequency cell (dB)

 bleedless = 100 / (1 + mean of d where d > 0)    what is left over: vocals you can still hear
 fullness  = 100 / (1 + mean of −d where d < 0)   what is missing: holes, the "robotic" sound
```

Higher is better for both. They pull against each other: removing more vocals usually removes some beat too.
The user's priority, set on 13 December: **leaked vocals are worse than losing fullness**. From then on a change
passes only if bleedless goes up and fullness drops by no more than 0.1, in every condition (wav, Opus, AAC).
Above the metrics, the user's blind listening decides.

## 5. Training sessions

| Session | Idea | Result |
|---|---|---|
| s1 | lead vocals only | +0.77 dB, mostly from the labeling policy; superseded |
| s2 | two outputs: lead + backing | the backing head never learned (0.00 dB); the lead head (+1.44 dB) became **Lead only** |
| s3 | all vocals, one output | gain ≈ 0 over KJ; dropped |
| s4 | codec augmentation in the mix (AAC/Opus/MP3), EMA, a differentiable bleed/full loss | failed the metric rule; preferred 6/6 by ear over the old Max mode |
| s6 | more data, loss truncation, stacked vocals | only step 500 passed the rule |
| **s5** | second head that predicts a **correction** to `mix − vocals`; trunk trained 10× slower; starts from s6 step 500 | the old rule rejected it (fullness −0.77 on AAC); **first by blind listening (4 of 6 songs, never last)** → approved, in the app |
| s7a | s5 + anchor on the trunk, layer-wise rates, effects and varispeed | 8 h, 3202 steps: only step 250 passes (+0.02 / −0.01) |
| 7b-E | s7a recipe + EARS speech data | does not pass |
| 7b-T | s7a recipe + autotune, talkbox, vocoder | gains bleedless only with large fullness losses |

The instrumental of s5 is `mix − vocals + correction`. The correction head starts at zero, so step 0 is exactly the
previous model; the correction ends up around −44 dB, a small fix rather than a second separator.

s5 against s4 on the rap test songs (median):

| | wav | Opus | AAC |
|---|---|---|---|
| bleedless | −0.1 | +4.6 | +7.1 |
| fullness | −1.6 | −1.0 | −2.0 |

This is the same trade (more vocals removed, less body) that every session showed. The user chose it by ear, and
that choice is why the rule now protects fullness while asking for more bleedless.

## 6. Why the later sessions did not replace s5

s7a anchored the trunk and still slid along the same bleed↔full line from step 500. The 7b sessions added rare vocal
types (speech, autotune, talkbox, vocoder) and stayed on that line too (reports 33, 34). A proposal to harvest real
rap beats from FMA with s5 (G8) was written and dry-run, then paused on 20 December.

## 7. The rap problem, in brief

What makes rap hard for a general separator, and what was done about each part:

| Problem | What was tried | Outcome |
|---|---|---|
| Few rap songs with real stems (≈ 25, 1.5 h) | a mixer that crosses vocals and beats; FMA hip-hop beats; official instrumental + acapella pairs | the data behind every session |
| Vocal chops and samples inside the beat, which belong to the instrumental | a label rule in the training mixer: an extra vocal sample is always instrumental (report 02). At inference, using the loop's repetition to refill holes or to find leaks (reports 26, 28) | repetition at inference failed: 0 of 13 refill settings passed; as a leak detector it was close to chance (in 60 s only 3–31 % of frames have no vocals to copy from) |
| Backing vocals, doubles and ad-libs | the labeling policy as a switch (s2); stacked vocals in training (s6) | two modes: **All vocals** and **Lead only** |
| Autotune, talkbox, vocoder | 7b-T: autotune on the vocal stems (30 % of examples); talkbox and vocoder voices added to the beat as negatives (15 %) | more bleedless only with large fullness losses; not used |
| Vocal effects (reverb, delay, saturation) and spoken word | s7a effects; 7b-E with the EARS speech set | neither passed the rule |
| YouTube codecs, the largest measured defect (Opus cost the base model 11.4 bleedless on three raps) | codec augmentation in training (s4, s5); the app averages the m4a and Opus streams | s5 + averaging, in the app |
| Vocals still leaking after all that | **Cleanup**: a detector picks which cells to cut, with a veto where the beat would lose body | in the app, Strong by default |

The common thread: most fixes moved the model along the same bleed↔full line (more vocals removed, less beat).
The two that helped the user's ear were the s5 correction head and a cut that chooses *where* to act.

## 8. Paused, pending and released

- Distillation to a smaller student (4 blocks): paused by the user's choice.
- Weights: on [Hugging Face](https://huggingface.co/guille0307/rapsep) since 21 December, under CC BY-NC-SA 4.0
  because MoisesDB is CC BY-NC-SA. Final per-mode metrics: [3-quality-experiments.md](3-quality-experiments.md) §7.
