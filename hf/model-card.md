---
license: cc-by-nc-sa-4.0
library_name: onnx
pipeline_tag: audio-to-audio
base_model: KimberleyJSN/melbandroformer
tags:
  - music-source-separation
  - vocal-removal
  - mel-band-roformer
  - onnx
  - int8
  - rap
  - hip-hop
---

# rapsep

Vocal remover tuned for rap and hip-hop, exported to int8 ONNX for CPU. Weights for the
[rapsep app](https://github.com/nguille0307/rapsep).

**[Try it in your browser](https://guille0307-rapsep.static.hf.space)** ([Space](https://huggingface.co/spaces/guille0307/rapsep)): a before/after, and
8 to 22 seconds of your own song separated on your computer. Nothing is uploaded.

The app also has a web demo for whole songs (local or on
[Google Colab](https://colab.research.google.com/github/nguille0307/rapsep/blob/main/demo/colab.ipynb)) that
downloads these files by itself.

## Files

| File | Mode in the app | Notes |
|---|---|---|
| `sin_voz_s5_rapido_qkv_int8_8s.onnx` | All vocals, Fast (default) | model **s5**: vocal mask + a second head that corrects the instrumental |
| `sin_voz_int8_8s.onnx` | All vocals, Classic | KJ's public model quantized to int8, no fine-tuning (MIT) |
| `con_coros_rapido_qkv_int8_8s.onnx` | Lead only, Fast | session 2 fine-tune: removes the lead vocal, keeps backing vocals |
| `con_coros_int8_8s.onnx` | Lead only, Classic | same weights, first engine |
| `detector_prom.npz`, `detector_wav.npz` | Cleanup | small MLP (23 → 64 → 32 → 3) as plain arrays, no pickle; `prom` for links, `wav` for files |

All models take one 8 s stereo chunk at 44.1 kHz as a complex STFT (n_fft 2048, hop 441):
input `espectro` (1, 2050, 801, 2), output `mascara` (complex masks). The app does the STFT, the chunking and the
crossfade (`rapsep/motor.py`, `rapsep/espectro.py`). For s5 the instrumental is `mix − vocals + correction`.

## Model

Mel-Band RoFormer by Kimberley Jensen (MIT), 60 mel bands, 6 layers × (time + frequency transformer), dim 384.
Fine-tuned on Kaggle (2 × T4) for rap; s5 was picked by blind listening (first in 4 of 6 songs, never last).
Dynamic int8 quantization, fused RoPE / RMSNorm / attention for ONNX Runtime on CPU.

## Metrics

bleedless = vocals left in the instrumental, fullness = beat that went missing (both 0–100, higher is better;
definitions in the app's docs).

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

## Training data and license

Stems from MoisesDB (CC BY-NC-SA 4.0), MUSDB18-HQ (research use), Cambridge-MT (educational use),
Creative Commons hip-hop beats from the Free Music Archive, and official instrumental + acapella pairs used for
private research only. No audio is distributed here.

Because the training data includes non-commercial, share-alike material, these weights are released under
**CC BY-NC-SA 4.0**: non-commercial use, with attribution, under the same license. The base model is MIT.
The app's code (GitHub) is Apache 2.0; that license covers the code, not these weights.

## Limits

- Tuned and judged on rap; other genres were measured but not tuned for.
- Leaked vocals remain in places, and removing more costs beat ("fullness"); the Cleanup trades a little of one
  for the other.
- Tested on Windows 11 with ONNX Runtime 1.32 on CPU.
