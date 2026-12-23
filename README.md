# rapsep

Removes the vocals from a song and keeps the beat, on your CPU. Tuned for rap and hip-hop.

![rapsep: from song to instrumental](docs/demo/demo.gif)

**[Try it in your browser](https://guille0307-rapsep.static.hf.space)**: hear a before/after, or separate a few seconds of your own song.
Nothing to install, nothing uploaded.

- **Local.** No GPU, no cloud. One song in about its own length on a laptop CPU (Ryzen AI 5 340, Normal quality).
- **Rap-tuned model.** A Mel-Band RoFormer fine-tuned on rap, with a second head that corrects the instrumental.
- **Cleanup.** A small detector attenuates vocals that leak into the beat (Strong, Light or Off).
- **YouTube links or files.** Links are downloaded as m4a and Opus and averaged, which cancels part of the codec damage.
- **Two outputs.** `instrumental.wav` and `vocals.wav` (float32, 44.1 kHz) in `Downloads\rapsep`.

## Install (Windows)

1. Python 3.12, then in this folder:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Weights: download them from **[Hugging Face](https://huggingface.co/guille0307/rapsep)** and put the files in a
   `models` folder next to this README:

   ```
   models/
     sin_voz_s5_rapido_qkv_int8_8s.onnx     All vocals, Fast (the default)
     sin_voz_int8_8s.onnx                   All vocals, Classic
     con_coros_rapido_qkv_int8_8s.onnx      Lead only, Fast
     con_coros_int8_8s.onnx                 Lead only, Classic
     detector_prom.npz, detector_wav.npz    Cleanup
   ```

   Another folder works too: set `RAPSEP_MODELOS` (models) and `RAPSEP_CORTE` (detectors).

3. Optional: add this folder to your `PATH` so `rapsep` works from any terminal.

## Use

```text
rapsep                          open the prompt: paste links or paths, one per line
rapsep <link or file> -s        separate once, print the two paths, exit
rapsep tui                      full-screen app (player, A/B between tracks)
```

| Option | |
|---|---|
| `-s` `-l` `-o` | Cleanup Strong (default), Light, Off (Cleanup runs with All vocals + Fast) |
| `-a` `-L` | All vocals (default), Lead only (keeps backing vocals) |
| `-n` `-m` `-ml` | Normal (default), Max (two passes, slower), Max lite (beta) |
| `--fast` `--classic` | Fast (default; model s5 in All vocals) or Classic (the first engine and model, kept for comparison) |
| `--avg` `--m4a` `--opus` | how links are downloaded |
| `-h` `q` `-st` `-x` `-O` | help, quit, status, cancel, open the output folder |

The model stays loaded while songs are queued and is released when the queue is empty (RAM goes back to about 1.3 GB).

## Web demos

**[In your browser](https://guille0307-rapsep.static.hf.space)** (hosted on Hugging Face): a before/after player, and a box that separates
8 to 22 seconds of your own file on your computer. It needs about 1.5 GB of free memory and downloads the model once
(435 MB). On phones it is experimental and separates 8 seconds. It runs the same model as the app, without Cleanup.
Source: [demo/web](demo/web).

**On your machine**, for whole songs: a small page with the same engine (a link or a file in, two WAVs out):

```powershell
.venv\Scripts\python -m pip install -r demo\requirements.txt
.venv\Scripts\python demo\app.py
```

It downloads the weights from Hugging Face by itself if `models` is empty. To try it without installing anything,
open [demo/colab.ipynb in Google Colab](https://colab.research.google.com/github/nguille0307/rapsep/blob/main/demo/colab.ipynb)
(free CPU, slower).

## How it works

Song → 8 s chunks → STFT → Mel-Band RoFormer (int8, ONNX Runtime) → vocal mask + correction → instrumental =
mix − vocals + correction → Cleanup → WAV. The interactive version of the animation is
[docs/demo/animation.html](docs/demo/animation.html).

What was built, tried and dropped, and why:

- [Model and data](docs/1-model-and-data.md): base model, datasets, training sessions, how the winner was picked.
- [App and CPU](docs/2-app-and-cpu.md): the inference engine, speed and RAM work, the app and the command line.
- [Quality experiments](docs/3-quality-experiments.md): everything tried without retraining, the Cleanup detector,
  and the final bleedless/fullness of every mode.

## Status

Work in progress, tested only on Windows 11 with Python 3.12.

- **Code:** [Apache License 2.0](LICENSE).
- **Weights:** [CC BY-NC-SA 4.0](https://huggingface.co/guille0307/rapsep) (non-commercial), because the training
  data includes non-commercial datasets (see the model doc).

Built on the Mel-Band RoFormer by Kimberley Jensen (MIT) and
[ZFTurbo's Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training).
