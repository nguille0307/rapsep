# App and CPU

How the model runs on a laptop CPU, how it got fast enough, and how the app around it evolved.
Machine for every number here: AMD Ryzen AI 5 340 (6 cores, 12 threads), 15 GB RAM, Windows 11, no CUDA.

## 1. In one picture

```
 link ─► yt-dlp: m4a + Opus ─► PyAV decode ─► align (FFT) ─► average ─┐
 file ─► PyAV decode ─────────────────────────────────────────────────┤  44.1 kHz stereo
                                                                      ▼
        8 s chunks, 1 s crossfade (Normal hop 7 s · Max hop 4 s), padding chunks skipped
                                                                      ▼
        STFT (torch) ─► ONNX Runtime, int8, 11 threads ─► vocal mask + correction ─► iSTFT
                                                                      ▼
        instrumental = mix − vocals + correction ─► Cleanup detector ─► 2 WAVs (float32)
                                                                      ▼
        queue empty ─► model released, arena shrunk ─► ≈ 1.3 GB RAM
```

## 2. Speed: from 7× slower than the song to about its own length

| Step | What | Effect | Report |
|---|---|---|---|
| ONNX Runtime on CPU, STFT outside the graph | export the network only | runs anywhere ORT runs | 04 |
| Dynamic int8, per channel | 4× smaller weights | fp32 ran 4.9–7× slower than the song; int8 ≈ 2× | 04 |
| Fused RoPE, RMSNorm, attention; MultiHeadAttention on the time axis | graph surgery, same weights | 1.35× + 5 % | 12 |
| Fast engine: 8 s chunks with a flat 1 s crossfade instead of Hann windows | fewer passes | Max 2.8–3× faster; approved by ear | 12 |
| q/k/v without Split, skip padding chunks, arena without memory pattern | output identical bit for bit | Max on 60 s of audio: 115 → 84 s | 21 |

Today, with model s5: Normal ≈ 0.93× the song length, Max ≈ 1.54×, Cleanup adds ≈ 0.12× (report 30).

### Tiled engine (24 December, report 41)

ONNX Runtime splits every operation across the 11 threads and waits for the slowest one, hundreds of times per chunk.
Each transformer looks along a single axis, so its rows are independent. `rapsep/mosaico.py` cuts the same model into
74 small ones (prefix, 12 transformers, 60 mask heads, suffix) and gives each thread whole pieces: 2 bands or 8 frames.

| 22 s of audio, alternated runs, one process each | Time | Peak RAM |
|---|---|---|
| Whole model | 29.5 · 29.6 s | 4.06 GB |
| Tiles | 22.2 · 21.8 s | 1.91 GB |

- **RAM:** the 74 sessions share one arena. With one arena each, the peak was 4.9 GB, with identical output and speed.
- **The output is not identical to the whole model:** dynamic int8 picks one scale per tensor, so each tile gets its own.
  The instrumental differs by −38 dB on average, and tiles are slightly closer to fp32 (40.9 against 38.2 dB). In a blind
  test the user heard no difference in 6 of 6 real pairs (nor in 2 identical control pairs).
- **Scope:** All vocals + Fast (model s5). It needs `onnx`; without it the app warns and runs the whole model.
  `RAPSEP_MOSAICO=0` turns it off. The times in the rest of this document are from the whole model.

Almost all the cost is attention and matrix products inside the 6 transformer layers. These were tried and
**dropped**, each measured:

| Tried | Why it was dropped |
|---|---|
| DirectML on the Radeon 840M (fp16) | NaN outputs; the user closed it |
| Ryzen AI NPU (two toolchains, Quark included) | does not compile or gives wrong output |
| OpenVINO | 0.19–0.45× the speed of ORT |
| Static int8, bf16, int4 / MatMulNBits | slower, or lossy |
| 4 s or 2 s chunks | lose 0.1–1.9 dB |
| GQA, QAttention, SkipSimplifiedLayerNorm, FastGelu, windowed attention, batching the 60 masks, other thread counts | no gain or a different output |

## 3. Where the compute goes

Profiled on 21 December with ONNX Runtime's profiler: the app model (s5, int8, Fast engine), one 8 s chunk,
5 runs after 2 warm-ups, same session options as the app. The graph is sequential, so each node of the optimized
graph was assigned to a block by its position. The profiler adds overhead: read the shares, not the milliseconds.

```
 block (× 6 layers each)          share of model time                    parameters
 time transformer   attention     ████████████████████  38.1 %             5.9 M
                    feed-forward  █████████             16.6 %             7.1 M
 freq. transformer  attention     ███████               13.4 %             5.4 M
                    feed-forward  █████████             16.8 %             7.1 M
 mask heads (2 × 60 MLPs)         ████████              14.3 %           403.7 M   (≈ 92 % of the 441 MB file)
 band split (60 linear layers)    ▏                      0.8 %             3.1 M
```

By operator: int8 matrix products 49.1 % (all the linear layers), the attention core on the time axis 27.6 %
(softmax(QKᵀ)V over 801 frames, in fp32, for 60 bands × 8 heads), the same on the frequency axis 3.0 % (60 tokens),
then GELU 4.4 %, RMSNorm 3.5 %, residual adds 3.1 %, RoPE 3.0 %, transposes 1.8 %, the rest under 2 % each.

The whole app on a 60 s clip (Normal + Cleanup Strong, audio already decoded):

```
 ONNX model   53.5 s  ██████████████████████████████████████  87 %
 Cleanup       6.9 s  █████                                   11 %   (4.5 s of it computing the 23 features)
 iSTFT + STFT  0.8 s  ▌                                        1 %
```

Two small fixes around the Cleanup (report 40), both with identical output:

- The first `librosa.pyin` call of a process spends most of its time importing (`librosa.core.pitch`,
  `librosa.sequence`, `scipy.stats`). The app now imports them in a background thread while the model runs.
  One song per new process, as `rapsep <file>` does: 68.9 s → 65.9 s (mean of 2). `RAPSEP_PRECALENTAR=0` turns it off.
- The first time estimate now includes the Cleanup (≈ 0.13 × the song length); before, it left it out.

What this points at, **not tested yet**: the time-axis attention is the single largest item; the two heads hold
almost all the weights (file size, load time, RAM) but only 14 % of the time; the linear layers are already int8.
Windowed attention, GQA and shorter chunks were already tried and dropped (table above).

## 4. RAM

ONNX Runtime keeps its memory arena after a run, and the app kept the model loaded. After one song the app sat at
5.4 GB doing nothing (report 36). Two changes, measured on the same 60 s song in separate processes:

```
                     time (mean)   peak      RAM after the song
 before               58.0 s       5.39 GB   5.38 GB
 after                56.8 s       5.39 GB   1.31 GB      output identical bit for bit
```

- The **last** chunk of each song runs with `memory.enable_memory_arena_shrinkage`, which returns the arena.
  Shrinking after every chunk cost ≈ 7 % of time, so it was dropped.
- When the queue is empty the model is released. Loading it again costs ≈ 6 s.

Both can be switched off with `RAPSEP_ENCOGER=0` and `RAPSEP_SOLTAR=0`.

## 5. The app

```
 dec 06  C++ TUI (FTXUI)          ─► kept as a fallback; compiler removed to free disk
 dec 08  Python + Textual          ─► dashboard design chosen by the user, UI in English
 dec 10  YouTube links             ─► m4a + Opus averaged by default (cleaner by ear)
 dec 16  model s5 + Cleanup knob   ─► Strong by default
 dec 20  command line + RAM fix    ─► `rapsep` prompt, one-shot mode, `rapsep tui`
```

**Why Python for the app.** The C++ app worked, but each change needed a rebuild with a 5 GB toolchain, and the
model, STFT and decoding already lived in Python. Textual gives a full-screen terminal UI, and
the heavy work is in ONNX Runtime either way.

**YouTube.** Each codec damages the audio differently. Downloading the same video as AAC (m4a) and Opus, aligning
them by cross-correlation and averaging cancels part of that damage, and the user preferred it by ear (reports 10,
13). yt-dlp only asks for metadata and audio; sites that ask for a sign-in or a bot check are reported, not bypassed.

**One core, two interfaces.** `rapsep/nucleo.py` holds the queue and the worker thread. The full-screen app
(`app.py`) and the command line (`cli.py`) are thin layers on top of it, so both separate exactly the same way.

```
 rapsep.cmd ─► cli.py ──┬─ prompt / one shot ─┐
                        └─ tui ─► app.py ─────┤
                                              ▼
                               nucleo.Cola (queue + worker)
                                              ▼
                       motor.py (decode, chunks, ONNX)  ·  corte.py (Cleanup)
```

## 6. Files

| File | Role |
|---|---|
| `rapsep/cli.py` | prompt, one-shot mode, option parsing |
| `rapsep/app.py` | full-screen Textual app |
| `rapsep/nucleo.py` | queue, worker, job states, model release |
| `rapsep/motor.py` | decoding, YouTube download, chunking, ONNX session |
| `rapsep/espectro.py` | STFT / iSTFT in the layout the model expects |
| `rapsep/corte.py` | Cleanup: 23 features per cell, a small MLP (plain arrays in `.npz`, no pickle), attenuation |
| `tests/test_cli.py` | parser, commands, queue release (no weights needed) |

Code comments are in Spanish (the working language of the project); the interface and these docs are in English.
