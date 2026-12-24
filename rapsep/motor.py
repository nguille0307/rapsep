"""Motor de la app de Python (informe 09): link o archivo → voz e instrumental.

    link ─► yt-dlp (solo audio, sin FFmpeg) ─┐
    archivo ─────────────────────────────────┴─► PyAV: 44.1 kHz estéreo float32
        ─► trozos de 8 s con solape (2 o 4) y ventana Hann ─► STFT ─► ONNX int8 (arena apagado) ─► iSTFT
        ─► voz;  instrumental = mezcla − voz  ─► WAV float32 en Descargas\\rapsep

Es lo mismo que hace `rapsep.exe` (informe 06): mismo .onnx, mismo troceo, misma STFT (rapsep.espectro),
11 hilos; arena sin patrón que se achica tras cada trozo (informes 21 y 36). La UI no importa nada de acá hasta que hace falta: torch tarda
en cargar y la ventana tiene que abrir al instante.
"""
from __future__ import annotations

import os
import re
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 44100
RAIZ = Path(__file__).resolve().parents[1]
_DATOS = Path.home() / "rapsep-data"     # disposición de la máquina de desarrollo


def _con_onnx(*rutas: Path) -> Path:
    """La primera carpeta que tiene algún .onnx; si ninguna tiene, la primera."""
    return next((r for r in rutas if r.is_dir() and any(r.glob("*.onnx"))), rutas[0])


# Pesos: RAPSEP_MODELOS, o models/ junto al código (README → Weights), o la carpeta de datos de desarrollo
MODELOS = Path(os.environ["RAPSEP_MODELOS"]) if os.environ.get("RAPSEP_MODELOS") else \
    _con_onnx(RAIZ / "models", _DATOS / "models" / "onnx" / "app")
ARCHIVO = {"all": "sin_voz_int8_8s.onnx", "lead": "con_coros_int8_8s.onnx"}
RTF = {2: 2.8, 4: 5.4}            # medidos con la app C++ (informes 06 y 07): tiempo / duración de la canción
# Motor rápido (informe 12, aprobado por oído 2026-12-09): MISMOS pesos, exportados con RoPE/RMSNorm/atención
# fusionados + MultiHeadAttention en el eje tiempo; y trozos con borde plano y fundido de 1 s en vez de Hann.
#   Normal: salto 7 s (≈ 1 pasada por momento)  ·  Max (m3): salto 4 s (2 pasadas parejas por momento)
ARCHIVO_RAPIDO = {"all": "sin_voz_rapido_int8_8s.onnx", "lead": "con_coros_rapido_int8_8s.onnx"}
# Informe 21 (aprobado 2026-12-12): los mismos ONNX con q/k/v en tres matmuls sin Split (`rapsep.cirugia`): salida
# idéntica bit a bit, ≈ 4 % más rápidos. Si el archivo no está, o con RAPSEP_QKV=0, se usa el de arriba (reversible).
ARCHIVO_RAPIDO_QKV = {"all": "sin_voz_rapido_qkv_int8_8s.onnx", "lead": "con_coros_rapido_qkv_int8_8s.onnx"}
USAR_QKV = os.environ.get("RAPSEP_QKV", "1") != "0"
# Informe 30 (2026-12-16): la s5 (aprobada 2026-12-13, informe 22) en el modo All vocals del motor rápido. Mismo
# .onnx con el que se hicieron todas las pruebas de los informes 24–28 (2 salidas: voz y corrección; la marca de
# metadatos activa instrumental = x − voz + corrección). Lead only y el motor clásico siguen con su modelo.
# RAPSEP_S5=0 → vuelve al modelo de antes (reversible).
ARCHIVO_S5 = {"all": "sin_voz_s5_rapido_qkv_int8_8s.onnx"}
USAR_S5 = os.environ.get("RAPSEP_S5", "1") != "0"
# Informe 20/21: los trozos que caen ENTEROS en el relleno (antes del inicio o después del final) se calculaban y se
# recortaban; saltarlos no cambia ni una muestra. False = como antes.
SALTAR_RELLENO = os.environ.get("RAPSEP_SALTAR_RELLENO", "1") != "0"
# Informe 21 (2026-12-12): arena de ORT prendido pero SIN "memory pattern" (el patrón es lo que inflaba la RAM).
# Misma salida bit a bit; RAPSEP_ARENA=0 vuelve a lo de antes (sin arena, con patrón).
ARENA = os.environ.get("RAPSEP_ARENA", "1") != "0"
# Informe 36 (2026-12-20): la arena nunca devolvía memoria y la app quedaba con ≈ 5.4 GB tras separar. Con esto la
# arena se achica en el ÚLTIMO trozo de cada canción (5.38 → 1.31 GB quieta, salida idéntica). Achicarla en cada
# trozo costaba ≈ 7 % de tiempo; solo al final, nada. RAPSEP_ENCOGER=0 vuelve a lo de antes.
ENCOGER = os.environ.get("RAPSEP_ENCOGER", "1") != "0"
# Informe 41 (aprobado a ciegas el 2026-12-24, 6 de 6 pares sin diferencia): la s5 se ejecuta en mosaicos (mosaico.py):
# mismos pesos, más rápido y con menos de la mitad de la RAM. Solo All vocals + Fast. Si no se puede (falta `onnx`, otro
# modelo), se usa el modelo entero como antes. RAPSEP_MOSAICO=0 → vuelve a lo de antes (reversible).
USAR_MOSAICO = os.environ.get("RAPSEP_MOSAICO", "1") != "0"
RTF_RAPIDO = {2: 0.76, 3: 1.07, 4: 1.32}   # 6 min medidos (informe 21); 3 = estimado por trozos (13/16 de Max)
SALTO_RAPIDO_S = {2: 7, 3: 5, 4: 4}   # 3 = "Max lite" (beta, informe 21 §9.3: fullness −0.3, sin escucha)
FUNDIDO_S = 1
MARCA_SALIDAS = "rapsep_salidas"     # metadato del .onnx (sesión 5): "voz,correccion" → cabeza de instrumental
SALIDA = Path.home() / "Downloads" / "rapsep"
# Descargas temporales de los links (se borran al terminar)
CACHE = Path(os.environ["RAPSEP_CACHE"]) if os.environ.get("RAPSEP_CACHE") else \
    (_DATOS / "app_cache" if (_DATOS / "app_cache").is_dir() else Path(tempfile.gettempdir()) / "rapsep")


def es_link(texto: str) -> bool:
    return bool(re.match(r"^https?://", texto.strip(), re.I))


@dataclass
class Info:
    titulo: str
    artista: str
    duracion: float          # segundos (0 si no se sabe todavía)
    fuente: str              # "YouTube", "archivo", ...


# ----------------------------------------------------------------------------------------- entrada
def info_link(url: str) -> Info:
    """Solo metadatos (nada se descarga). Lanza yt_dlp.utils.DownloadError si el sitio se niega."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True}) as y:
        i = y.extract_info(url, download=False)
    return Info(i.get("track") or i.get("title") or url, i.get("artist") or i.get("uploader") or "",
                float(i.get("duration") or 0), i.get("extractor_key") or "link")


# Qué audio pedir en un link (informe 10). En YouTube: m4a = formato 140 (AAC 128k, corta en 16 kHz); Opus = 251
# (lo que bajaba antes "bestaudio"). Al oído del usuario el m4a separa más limpio; las métricas dicen lo contrario,
# por eso es una opción. Si el sitio no tiene ese formato, se usa el mejor audio que haya.
FORMATOS = {"m4a": "bestaudio[ext=m4a]/bestaudio/best", "opus": "bestaudio[acodec=opus]/bestaudio/best"}
# "prom" (bajar_promedio): los dos de arriba, alineados y promediados; las descargas se borran.


def bajar(url: str, progreso=None, formato: str = "m4a") -> Path:
    """Descarga SOLO el audio, tal cual lo sirve el sitio (m4a/webm), sin convertir: no hace falta FFmpeg
    porque PyAV lo decodifica después. Si el sitio pide iniciar sesión o verificar que no somos un bot,
    yt-dlp falla y se informa: la app no intenta saltarse eso. `formato`: "m4a" u "opus" (ver FORMATOS)."""
    import yt_dlp
    CACHE.mkdir(parents=True, exist_ok=True)

    def gancho(d):
        if progreso and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            progreso(d.get("downloaded_bytes", 0) / total if total else 0.0)

    opciones = {"format": FORMATOS[formato], "outtmpl": str(CACHE / "%(id)s.%(ext)s"), "quiet": True,
                "no_warnings": True, "noplaylist": True, "noprogress": True, "progress_hooks": [gancho]}
    with yt_dlp.YoutubeDL(opciones) as y:
        i = y.extract_info(url, download=True)
    return Path(i["requested_downloads"][0]["filepath"])


def alinear(ref: np.ndarray, otro: np.ndarray, max_s: float = 1.0) -> tuple[np.ndarray, int, float]:
    """`otro` corrido y escalado para coincidir con `ref` (mismo largo que ref). Devuelve (alineado, desfase en
    muestras, SNR en dB entre los dos ya alineados). El desfase sale de la correlación por FFT en mono; los
    decodificadores de m4a y Opus difieren en unos pocos ms (en una canción de prueba: 1600 muestras)."""
    ma, mb = ref.mean(0).astype(np.float64), otro.mean(0).astype(np.float64)
    n = 1 << int(np.ceil(np.log2(len(ma) + len(mb))))
    cc = np.fft.irfft(np.fft.rfft(mb, n) * np.conj(np.fft.rfft(ma, n)), n)
    lim = int(max_s * SR)
    cand = np.concatenate([np.arange(0, lim), np.arange(n - lim, n)])
    k = int(cand[np.argmax(cc[cand])])
    d = k if k < n // 2 else k - n                                       # otro[:, t + d] ≈ ref[:, t]
    y = np.zeros_like(ref)
    t0, t1 = max(0, -d), min(ref.shape[1], otro.shape[1] - d)
    y[:, t0:t1] = otro[:, t0 + d: t1 + d]
    g = float((y * ref).sum() / max((y * y).sum(), 1e-12))
    y = (g * y).astype(np.float32)
    snr = float(10 * np.log10((ref ** 2).sum() / max(((ref - y) ** 2).sum(), 1e-12)))
    return y, d, snr


SNR_MINIMO_DB = 12.0     # m4a vs Opus del mismo video, alineados: ≈ 21 dB. Mucho menos = no es el mismo audio


def bajar_promedio(url: str, progreso=None) -> tuple[np.ndarray, str]:
    """Pedido del usuario (2026-12-10, informe 13 prueba 3): baja m4a Y Opus del mismo link, los alinea, los
    promedia y BORRA las dos descargas (solo queda lo que separe la app). Cada códec rompe distinto: donde los
    errores difieren, el promedio los cancela en parte. Devuelve (mezcla (2, T), etiqueta). Si el sitio no tiene
    los dos formatos o no se alinean (SNR < SNR_MINIMO_DB), usa solo el m4a y lo dice en la etiqueta."""
    rutas = []
    try:
        for j, fmt in enumerate(("m4a", "opus")):
            r = bajar(url, (lambda f, j=j: progreso((j + f) / 2)) if progreso else None, fmt)
            if r not in rutas:
                rutas.append(r)
        a = decodificar(rutas[0])
        if len(rutas) < 2:
            return a, f"{rutas[0].suffix.lstrip('.')} (only one format available)"
        b, _, snr = alinear(a, decodificar(rutas[1]))
        if snr < SNR_MINIMO_DB:
            return a, f"m4a (Opus didn't match: {snr:.0f} dB)"
        return (a + b) / 2, "m4a+Opus avg"
    finally:
        for r in rutas:
            r.unlink(missing_ok=True)


def decodificar(ruta: Path) -> np.ndarray:
    """Cualquier formato que entienda FFmpeg (incluido en PyAV) → (2, T) float32 a 44.1 kHz."""
    import av
    with av.open(str(ruta)) as c:
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=SR)
        trozos = [f.to_ndarray() for fr in c.decode(audio=0) for f in rs.resample(fr)]
        trozos += [f.to_ndarray() for f in rs.resample(None)]           # lo que quedó en el resampler
    return np.ascontiguousarray(np.concatenate(trozos, axis=1), dtype=np.float32)


# ----------------------------------------------------------------------------------------- separación
class Separador:
    """Una sesión de ONNX Runtime por modelo. El largo del trozo lo dice el .onnx (como en la app C++)."""

    def __init__(self, modo: str, hilos: int | None = None, rapido: bool = False, mosaico: bool = USAR_MOSAICO):
        import onnxruntime as ort
        import torch
        torch.set_num_threads(2)                                         # la STFT es poca cosa; los núcleos, para ORT
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = ARENA          # sin arena: RAM ≈10 → ≈5.6 GB (informe 04) …
        so.enable_mem_pattern = not ARENA        # … pero lo que inflaba era el patrón: arena sin patrón ≈ +0.2 GB, −14 %
        so.intra_op_num_threads = hilos or max(1, (os.cpu_count() or 2) - 1)
        so.inter_op_num_threads = 1
        self.rapido = rapido
        archivo = (ARCHIVO_RAPIDO if rapido else ARCHIVO)[modo]
        if rapido and USAR_QKV and (MODELOS / ARCHIVO_RAPIDO_QKV[modo]).exists():
            archivo = ARCHIVO_RAPIDO_QKV[modo]
        if rapido and USAR_S5 and modo in ARCHIVO_S5 and (MODELOS / ARCHIVO_S5[modo]).exists():
            archivo = ARCHIVO_S5[modo]
        self.archivo = archivo
        if not (MODELOS / archivo).exists():
            falta = (ARCHIVO_S5.get(modo) or ARCHIVO_RAPIDO_QKV[modo]) if rapido else archivo
            raise FileNotFoundError(f"model not found: {MODELOS / falta}. Download the weights (README → Weights).")
        self.sesion = None
        if mosaico and archivo == ARCHIVO_S5.get(modo):
            self.sesion = self._en_mosaico(MODELOS / archivo, so.intra_op_num_threads)
        self.mosaico = self.sesion is not None
        if self.mosaico:
            self.entrada, self.trozo, self.correccion = self.sesion.entrada, self.sesion.trozo, True
        else:
            self._entero(ort, so, archivo)
        self.run_normal, self.run_fin = ort.RunOptions(), ort.RunOptions()
        if ENCOGER and ARENA:
            self.run_fin.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")

    @staticmethod
    def _en_mosaico(ruta: Path, hilos: int):
        try:
            from rapsep.mosaico import Mosaico
            return Mosaico(str(ruta), hilos)
        except Exception as e:                                           # noqa: BLE001  (se avisa y sigue el entero)
            import warnings
            warnings.warn(f"tiled engine not available ({type(e).__name__}: {e}); using the whole model", stacklevel=3)
            return None

    def _entero(self, ort, so, archivo: str):
        self.sesion = ort.InferenceSession(str(MODELOS / archivo), so, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name
        cuadros = self.sesion.get_inputs()[0].shape[2]                   # (1, 2F, cuadros, 2), cuadros = 1 + trozo/hop
        self.trozo = (cuadros - 1) * 441
        # Sesión 5 (informe 13): un modelo con cabeza de instrumental lo declara en los metadatos del .onnx
        # (`rapsep.inferencia.marcar_salidas`). Sus salidas son [voz, corrección] e instrumental = mezcla − voz + corrección.
        # Los modelos de hoy no tienen la marca: todo sigue igual.
        meta = self.sesion.get_modelmeta().custom_metadata_map
        self.correccion = meta.get(MARCA_SALIDAS) == "voz,correccion"

    def separar(self, x: np.ndarray, solape: int = 2, progreso=None, cancelar: threading.Event | None = None,
                con_inst: bool = False):
        """x (2, T) → voz (2, T), o (voz, instrumental) con `con_inst`. Troceo con solape y suma ponderada;
        None si se canceló. Clásico: ventana Hann, salto trozo/solape. Rápido: borde plano con fundido lineal de
        1 s, salto 7 s / 4 s. Instrumental = x − voz, o x − voz + corrección si el modelo tiene la cabeza."""
        import torch
        from rapsep.espectro import istft, stft
        N = self.trozo
        if self.rapido:
            paso, f = SALTO_RAPIDO_S[solape] * SR, FUNDIDO_S * SR
            ven = torch.ones(N)
            ven[:f], ven[-f:] = torch.linspace(0, 1, f), torch.linspace(1, 0, f)
        else:
            paso, ven = N // solape, torch.hann_window(N, periodic=True)
        T = x.shape[1]
        xp = np.pad(x, ((0, 0), (N, N + (-(T + 2 * N) % paso))))
        S = 2 if self.correccion else 1                                  # salidas que se usan: voz [, corrección]
        acum, peso = torch.zeros(S, 2, xp.shape[1]), torch.zeros(xp.shape[1])
        inicios = range(0, xp.shape[1] - N + 1, paso)
        if SALTAR_RELLENO:      # la salida se recorta a [N, N + T): un trozo que no toca esa zona no aporta nada
            inicios = [i for i in inicios if N < i + N and i < N + T]
        for k, i in enumerate(inicios):
            if cancelar is not None and cancelar.is_set():
                return None
            esp = stft(torch.from_numpy(xp[None, :, i: i + N].copy()))
            ro = self.run_fin if k == len(inicios) - 1 else self.run_normal    # el último devuelve la arena
            m = torch.from_numpy(self.sesion.run(None, {self.entrada: esp.numpy()}, ro)[0])
            acum[..., i: i + N] += istft(esp, m, N)[0, :S] * ven
            peso[i: i + N] += ven
            if progreso:
                progreso(k + 1, len(inicios))
        out = (acum / peso.clamp(min=1e-4))[..., N: N + T].numpy()
        voz = out[0]
        if not con_inst:
            return voz
        return voz, (x - voz + out[1]) if self.correccion else (x - voz)


def nombre_seguro(texto: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", texto).strip(" .")[:120] or "cancion"


def guardar(nombre: str, mezcla: np.ndarray, voz: np.ndarray, modo: str,
            inst: np.ndarray | None = None) -> tuple[Path, Path]:
    """WAV float32 (sin recortar: la resta puede pasar de 1.0 apenas). Devuelve (instrumental, voz).
    `inst`: el instrumental ya armado (modelos con cabeza); si no, mezcla − voz."""
    import soundfile as sf
    SALIDA.mkdir(parents=True, exist_ok=True)
    base = nombre_seguro(nombre)
    sufijo = ("instrumental", "vocals") if modo == "all" else ("instrumental (with backing vocals)", "lead vocals")
    fi, fv = SALIDA / f"{base} - {sufijo[0]}.wav", SALIDA / f"{base} - {sufijo[1]}.wav"
    sf.write(fi, (mezcla - voz if inst is None else inst).T, SR, subtype="FLOAT")
    sf.write(fv, voz.T, SR, subtype="FLOAT")
    return fi, fv
