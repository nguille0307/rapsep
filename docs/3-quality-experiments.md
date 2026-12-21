# Quality experiments

Everything tried to remove more leaked vocals **without retraining**, what failed, why, and the one thing that
worked: the Cleanup detector. Metrics and the rule are defined in [1-model-and-data.md](1-model-and-data.md) §4.

## 1. The finding that shaped everything

Almost every change that runs on the CPU after training moves the result **along the same line**: more vocals
removed (bleedless up) means less body (fullness down), in the same proportion.

```
 fullness
    ▲
    │ ●  fp32
    │    ●  weight interpolation, extrapolation (24 combos)
    │       ●  ensembles (min / avg)          everything lands on one line
    │          ●  over-subtraction             = the same trade, nothing new
    │             ●  hard mask
    │                ●
    │                         ★ Cleanup: leaves the line (it chooses WHERE to act)
    └──────────────────────────────────────────────────► bleedless
```

Interpolating weights, crossing trunk and head, fp32, mask exponents, ensembles, over-subtraction: each only slides
along it (reports 24–28). Only a change that **chooses where to act**, cell by cell, got off it.

## 2. Dropped, by family

| Family | Tried | Why it failed |
|---|---|---|
| Masks | hard mask (p 1.5 / 2), min-spectrogram | +1.7 bleedless but −2.8 / −4.1 fullness: the "robotic" sound |
| Test-time augmentation | polarity, L↔R, ×4, second pass | +0.06…+0.2 bleedless for 2–4× the time; second pass changes nothing |
| Simple post-processing | floor, smoothing, vocal gate, bass handling, multichannel Wiener | inaudible (−28 dB or less) or more vocals |
| Bigger systems | "Ultra": KJ + another model, karaoke → KJ | 2–4× the time; lost blind against Max (7 of 9) |
| Codec restoration | Apollo | dropped by the user |
| Weights | interpolate / extrapolate trunk and head (24 combos) | all on the line; 3 pass by the letter with +0.04…+0.06, under the noise (not heard); TIES/DARE not run |
| Precision | fp32 only in the heads, or only in the last layer | on the line or null, at 1.2–1.3× the time (whole-model and trunk fp32: see §6) |
| Chunking | 11 s chunks | −0.55 bleedless, 1.6× the time |
| Over-subtraction | subtract γ × vocals in magnitude | 2.7 fullness lost per +0.1 γ |
| Per-band mixing | s5, with another model (B) in 6–17 kHz | better metrics (+0.07 / +0.26) but lost 4–2 blind: more leaked vocals |
| Leak detectors v0 | repetition, mid/side, disagreement, internal probes, harmonic comb | precision ≤ 0.15 (0.2 needed) |
| Detector extras | regressor of dB, gradient boosting, refill holes with repetition | slide on the line or worse |
| Richer detector features (v4–v7) | cheaper, chunk disagreement, all features | better average precision, but at equal fullness +0.03…+0.06 on YouTube (noise) and worse on wav |

## 3. What worked: the Cleanup detector

```
 per cell of a 512-band mel spectrogram, both channels:

   23 features ─► StandardScaler ─► MLP 64 × 32 ─► p(excess) · p(normal) · p(deficit)
   (levels of instrumental, vocals and mix; harmonic comb of the vocals; band and its context)

   gain (dB) = − 18 × (p(excess) − 0.1) / 0.9      where p(excess) > 0.1
               0                                     where p(deficit) ≥ 0.3   (veto: never dig a hole)
```

It is trained to find cells where the instrumental still has **more** energy than the true one (leaked vocals) and
to leave alone the cells that are already missing energy. Two detectors exist: one for YouTube audio (averaged
m4a + Opus) and one for local files.

Results against plain s5 (mean over the clips):

| Setting | Δ bleedless | Δ fullness | Passes the metric rule? | Blind listening |
|---|---|---|---|---|
| **Strong** (threshold 0.1, up to 18 dB, pure bins; 58 clips) | +0.870 YouTube · +0.522 wav | −0.324 · −0.389 | no | **first in 5 of 6 songs** → default |
| Light (threshold 0.4, 12 dB, mel mapping; 45 clips) | +0.410 · +0.089 | −0.085 · −0.067 | yes | — |

Strong breaks the metric rule and the user still preferred it by ear, so it is the default and the amount is a
knob (Strong, Light, Off). The file detector (wav) has not been judged by ear yet.

## 4. How a candidate was judged

```
 1. metrics on the 58 clips, per condition (YouTube average, wav)    → the rule: Δbleed > 0, Δfull ≥ −0.1
 2. blind listening on 6 full private songs, randomized names      → the user ranks without knowing which is which
 3. the key is revealed only after the ranking
```

Listening overruled the metrics three times, always toward fewer leaked vocals: s4 (preferred 6/6 over Max), s5
(approved), and Cleanup Strong (default).

## 5. Decisions log

| Date | Decision |
|---|---|
| Dec 7 | KJ chosen by ear among public models |
| Dec 9 | fast engine approved ("pretty much the same") |
| Dec 10 | m4a + Opus averaging by default; Ultra mode dropped |
| Dec 13 | s5 approved by ear; new priority: leaked vocals are worse than lost fullness |
| Dec 15 | Cleanup with the high threshold, first in 5 of 6; amount becomes a knob |
| Dec 16 | new detector features: no |
| Dec 17–18 | s7a, 7b-E, 7b-T trained; none passes |
| Dec 20 | app frozen as is; RAM fix and command line |

## 6. Open

- Listen to the file (wav) detector and to Max lite.
- s7a step 250 passes on Kaggle validation by a hair; not yet measured on CPU or heard.
- fp32 for the whole model (+0.17 / +0.34 bleedless, −0.04 / −0.11 fullness, fails wav by 0.013, 2.35× the time) and
  for the trunk only (+0.04 / +0.07, under the noise, 2.03×): left to the user's decision.
- G8 (harvesting real rap beats with s5) is written and paused.

## 7. Final numbers per mode

Measured on 21 December with the app's own code, on the 45 clips of 60 s whose artists the model never saw in
training (7 of them rap), both as a file (wav) and as a YouTube link arrives (m4a + Opus averaged). Cleanup uses
detectors trained without the clip's artist (5 folds by artist), because the shipped detector saw these clips.
Δ = mean change on the same clips against **All vocals, Normal, no Cleanup**, whose absolute values are
bleedless 45.70 / fullness 33.89 (file) and 34.37 / 26.14 (link).

| Mode | file Δbleed / Δfull | link Δbleed / Δfull | rap, link | s per min of audio |
|---|---|---|---|---|
| All, Normal | 0 / 0 | 0 / 0 | 0 / 0 | 58 |
| All, Normal + Cleanup Strong *(default)* | +0.51 / −0.38 | +0.85 / −0.32 | +0.77 / −0.27 | 58 + 7 |
| All, Normal + Cleanup Light | +0.08 / −0.06 | +0.40 / −0.08 | +0.49 / −0.06 | 58 + 7 |
| All, Max | +0.10 / +0.17 | +0.07 / +0.07 | +0.40 / +0.07 | 90 |
| All, Max + Cleanup Strong | +0.62 / −0.22 | +0.94 / −0.26 | +1.20 / −0.20 | 90 + 7 |
| All, Max + Cleanup Light | +0.18 / +0.10 | +0.48 / −0.02 | +0.92 / +0.01 | 90 + 7 |
| All, Max lite (beta) | −0.06 / +0.04 | −0.03 / +0.01 | +0.49 / −0.11 | 76 |
| All, Classic (KJ's public model, first engine) | +1.30 / −4.08 | −0.39 / −2.09 | −1.58 / −2.28 | 122 |
| Lead only, Normal ¹ | +2.91 / −4.33 | +0.16 / −3.96 | −2.09 / −5.56 | 48 |

¹ Lead only keeps the backing vocals, so it is scored against beat + backing vocals: not comparable with the rows above.
Times: Ryzen AI 5 340, 11 threads.

Against the project's rule (bleedless up and fullness down by at most 0.1, in both conditions), Max, Max + Light
and Normal + Light pass. Cleanup Strong does not pass it: it removes the most vocals and was picked by blind
listening (first in 5 of 6 songs), which is why it is the default.
