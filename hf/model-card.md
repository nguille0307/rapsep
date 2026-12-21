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
[rapsep app](https://github.com/nguille0307/rapsep), which also has a small web demo (local or on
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

METRICS_PLACEHOLDER

## Training data and license

Stems from MoisesDB (CC BY-NC-SA 4.0), MUSDB18-HQ (research use), Cambridge-MT (educational use),
Creative Commons hip-hop beats from the Free Music Archive, and official instrumental + acapella pairs used for
private research only. No audio is distributed here.

Because the training data includes non-commercial, share-alike material, these weights are released under
**CC BY-NC-SA 4.0**: non-commercial use, with attribution, under the same license. The base model is MIT.

## Limits

- Tuned and judged on rap; other genres were measured but not tuned for.
- Leaked vocals remain in places, and removing more costs beat ("fullness"); the Cleanup trades a little of one
  for the other.
- Tested on Windows 11 with ONNX Runtime 1.32 on CPU.
