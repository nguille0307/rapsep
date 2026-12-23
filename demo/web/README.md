---
title: rapsep
emoji: 🎤
colorFrom: indigo
colorTo: pink
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-sa-4.0
short_description: Take the vocals out of a rap song, in your browser
models:
  - guille0307/rapsep
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# rapsep demo

A before/after player, and a box to separate 8 to 22 seconds of your own song inside your browser. Nothing is uploaded.
On phones it is experimental: 8 seconds at a time.

- **Engine:** the s5 int8 weights of [guille0307/rapsep](https://huggingface.co/guille0307/rapsep), split into small
  ONNX files (`model/`) that are loaded and released in turn to save memory, run by ONNX Runtime Web (`ort/`, MIT). The app's last step,
  Cleanup, is not in this page.
- **Example clips** (`example/`): 20 s of "Etxepare RAP. Linguae Vasconum Primitiae" by Imanol Epelde
  ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Etxepare._Etxepare_RAP._Linguae_Vasconum_Primitiae.ogg)),
  separated with the desktop app. The original and these three clips are CC BY-SA 4.0.
- **Weights:** CC BY-NC-SA 4.0, non-commercial.
- **Code and full app:** [github.com/nguille0307/rapsep](https://github.com/nguille0307/rapsep) (Apache 2.0; this page is
  in `demo/web`).
