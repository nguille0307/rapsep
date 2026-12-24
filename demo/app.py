"""rapsep web demo: a YouTube link or an audio file in, the instrumental and the vocals out.

Runs on your machine (or in Google Colab, see colab.ipynb) with the same engine as the app: rapsep/motor.py and
rapsep/corte.py, model s5, Normal quality, Cleanup. Weights: the `models` folder next to the README if it has them,
otherwise they are downloaded once from Hugging Face (guille0307/rapsep).

    python demo/app.py            open http://127.0.0.1:7860
    python demo/app.py --share    also print a temporary public gradio.live link (needed in Colab)

RAPSEP_DEMO_MAX_S limits how many seconds are separated per request (0 = whole song, the default).
"""
import os
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
REPO = "guille0307/rapsep"
PESOS = ["sin_voz_s5_rapido_qkv_int8_8s.onnx", "con_coros_rapido_qkv_int8_8s.onnx",
         "detector_prom.npz", "detector_wav.npz"]

if not os.environ.get("RAPSEP_MODELOS") and not all((RAIZ / "models" / p).exists() for p in PESOS):
    from huggingface_hub import hf_hub_download
    carpeta = Path(hf_hub_download(REPO, PESOS[0])).parent
    for p in PESOS[1:]:
        hf_hub_download(REPO, p)
    os.environ["RAPSEP_MODELOS"] = os.environ["RAPSEP_CORTE"] = str(carpeta)

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from rapsep import corte, motor  # noqa: E402

SR = motor.SR
MAX_S = int(os.environ.get("RAPSEP_DEMO_MAX_S", "0"))


def nucleos() -> int:
    """CPUs this process may use: the cgroup quota in containers (Colab), else all but one."""
    try:
        cuota, periodo = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if cuota != "max":
            return max(1, int(int(cuota) / int(periodo)))
    except (OSError, ValueError):
        pass
    return max(1, (os.cpu_count() or 2) - 1)


_separadores: dict = {}


def separador(modo: str):
    if modo not in _separadores:
        _separadores[modo] = motor.Separador(modo, hilos=nucleos(), rapido=True, mosaico=False)   # tiles: not tested with 2 cores
    return _separadores[modo]


def separar(link, archivo, modo_txt, limpieza_txt, inicio, progress=gr.Progress()):
    link = (link or "").strip()
    if link:
        if not motor.es_link(link):
            raise gr.Error("That does not look like a link.")
        progress(0, desc="Downloading")
        try:
            nombre = motor.info_link(link).titulo
            x, _ = motor.bajar_promedio(link, lambda f: progress(f, desc="Downloading"))
        except Exception as e:
            raise gr.Error(f"Could not download the link: {e}")
        fuente = "prom"
    elif archivo:
        try:
            x = motor.decodificar(Path(archivo))
        except Exception:
            raise gr.Error("Could not read that file as audio.")
        nombre, fuente = Path(archivo).stem, "wav"
    else:
        raise gr.Error("Paste a link or upload a file.")
    total = x.shape[1] / SR
    i0 = int(max(0.0, min(float(inicio or 0), max(0.0, total - 1))) * SR)
    x = np.ascontiguousarray(x[:, i0: i0 + MAX_S * SR] if MAX_S else x[:, i0:])
    if x.shape[1] < SR:
        raise gr.Error("The audio is shorter than one second.")
    modo = "all" if modo_txt.startswith("All") else "lead"
    sep = separador(modo)
    limpieza = {"Strong": "alto", "Light": "suave"}.get(limpieza_txt)
    if limpieza and sep.correccion:
        corte.precalentar()                  # pyin's imports load while the model runs (rapsep/corte.py)
    progress(0, desc="Separating")
    voz, inst = sep.separar(x, 2, lambda h, n: progress(h / n * 0.85, desc="Separating"), con_inst=True)
    if limpieza and sep.correccion:
        progress(0.85, desc="Cleanup")
        inst = corte.cortar(x, voz, inst, limpieza, fuente)
    salida = Path(tempfile.mkdtemp(prefix="rapsep-"))
    base = motor.nombre_seguro(nombre)
    nombres = ("instrumental", "vocals") if modo == "all" else ("instrumental (with backing vocals)", "lead vocals")
    fi, fv = salida / f"{base} - {nombres[0]}.wav", salida / f"{base} - {nombres[1]}.wav"
    sf.write(fi, inst.T, SR, subtype="FLOAT")
    sf.write(fv, voz.T, SR, subtype="FLOAT")
    nota = f"Separated {x.shape[1] / SR:.0f} s"
    if i0:
        nota += f" starting at {i0 / SR:.0f} s"
    if MAX_S and total - i0 / SR > MAX_S:
        nota += f" (limit {MAX_S} s per request)"
    return str(fi), str(fv), nota + "."


with gr.Blocks(title="rapsep", delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        "# rapsep\n"
        "Removes the vocals and keeps the beat. Mel-Band RoFormer fine-tuned on rap, int8 on CPU. "
        "[App](https://github.com/nguille0307/rapsep) · [Weights and metrics](https://huggingface.co/guille0307/rapsep)"
    )
    with gr.Row():
        with gr.Column():
            link = gr.Textbox(label="YouTube link", placeholder="https://www.youtube.com/watch?v=…")
            archivo = gr.Audio(label="…or an audio file", type="filepath", sources=["upload"])
            inicio = gr.Number(label="Start at (seconds)", value=0, minimum=0, precision=0)
            modo = gr.Radio(["All vocals", "Lead only (keeps backing vocals)"], value="All vocals", label="Remove")
            limpieza = gr.Radio(["Strong", "Light", "Off"], value="Strong", label="Cleanup (All vocals only)")
            boton = gr.Button("Separate", variant="primary")
        with gr.Column():
            inst = gr.Audio(label="Instrumental", type="filepath", interactive=False)
            voz = gr.Audio(label="Vocals", type="filepath", interactive=False)
            estado = gr.Markdown()
    boton.click(separar, [link, archivo, modo, limpieza, inicio], [inst, voz, estado])

demo.queue(default_concurrency_limit=1, max_size=8)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv, max_file_size="200mb")
