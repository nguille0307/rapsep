"""Corte de voz colada (informe 28 §9, aprobado al oído 2026-12-15; en la app desde el informe 30).

    x, voz, corrección (salida de la s5) ─► I0 = x − voz + corrección
        ─► STFT 4096/1024 (la rejilla de la métrica) ─► 512 bandas mel × cuadros × 2 canales
        ─► 23 rasgos por celda (niveles de I0, voz y mezcla; m0 = voz/(voz+I0); peine armónico de la voz con pyin;
           banda; lado; contexto ±2 bandas ±3 cuadros)
        ─► detector MLP 64×32, 3 clases ─► p(exceso de voz), p(déficit)
        ─► atenuación por celda (con veto: p(déficit) ≥ 0.3 → no se toca) ─► bins ─► iSTFT ─► I1

Intensidades (perilla de la app):
    "alto"  = abs_suave τ0.1, hasta 18 dB, bins puros  → la aprobada (1.ª en 5 de 6 canciones, informe 28 §9.10)
    "suave" = abs τ0.4, 12 dB, mapeo mel               → la que pasa la regla de métricas (informe 28 §9.3)
Detector: "prom" para links (el escuchado); "wav" para archivos locales (mismo método, no escuchado).
Todo es copia fiel de docs/informes/evidencia/28-inventos/{piloto,corte_v3}.py y 26-f0/f0.py: mismo orden de
rasgos (guardado junto al detector), mismas operaciones; solo se predice por bloques de cuadros para no llenar la RAM.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR, NFFT, HOP, NMEL = 44100, 4096, 1024, 512
_RAIZ, _DATOS = Path(__file__).resolve().parents[1], Path.home() / "rapsep-data"
# Detectores: RAPSEP_CORTE, o models/ junto al código (README → Weights), o la carpeta de datos de desarrollo
DETECTORES = Path(os.environ["RAPSEP_CORTE"]) if os.environ.get("RAPSEP_CORTE") else \
    next((r for r in (_RAIZ / "models", _DATOS / "models" / "corte")
          if (r / "detector_prom.npz").exists() or (r / "detector_prom.pkl").exists()), _RAIZ / "models")
INTENSIDADES = {          # operador, τ, dB, mapeo a bins
    "alto": ("abs_suave", 0.1, 18.0, "puro"),
    "suave": ("abs", 0.4, 12.0, "mel"),
}
VETO = 0.3
GAMMA = 1.0               # no se usa sin pasadas extra; se deja por fidelidad con piloto.py
_cache: dict = {}
# Informe 41 §5: pyin en paralelo con las STFT y el MLP por bloques en HILOS; misma salida bit a bit, ≈ 1.8× más rápido.
HILOS, BLOQUE = min(8, os.cpu_count() or 1), 300
# Tiempo del corte / duración de la canción (informe 41: 4.4–5.3 s por minuto de rap), para la ETA.
RTF_CORTE = 0.08
# Informe 40 (O1): la primera llamada a librosa.pyin de cada proceso tarda 4–10 s más, y casi todo son imports
# (librosa.core.pitch, librosa.sequence, scipy.stats). precalentar() los hace en un hilo mientras separa el modelo
# (ORT usa 11 hilos y suelta el GIL). No calcula nada: la salida no cambia. RAPSEP_PRECALENTAR=0 lo apaga.
PRECALENTAR = os.environ.get("RAPSEP_PRECALENTAR", "1") != "0"
_hilo_imports: threading.Thread | None = None


def _importar():
    import librosa.core.pitch  # noqa: F401
    import librosa.sequence  # noqa: F401


def precalentar() -> threading.Thread | None:
    """Arranca (una sola vez por proceso) el hilo que importa lo que usa pyin. Devuelve el hilo, o None si está apagado."""
    global _hilo_imports
    if PRECALENTAR and _hilo_imports is None:
        _hilo_imports = threading.Thread(target=_importar, name="rapsep-precalentar", daemon=True)
        _hilo_imports.start()
    return _hilo_imports


def _mel():
    if "mel" not in _cache:
        import librosa
        import torch
        _cache["mel"] = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NMEL))
        _cache["ven"] = torch.hann_window(NFFT)
    return _cache["mel"], _cache["ven"]


def _stft(a):
    import torch
    _, ven = _mel()
    return torch.stft(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)), NFFT, HOP, window=ven,
                      return_complex=True, pad_mode="constant")


def _istft(S, n):
    import torch
    _, ven = _mel()
    return torch.istft(S, NFFT, HOP, window=ven, length=n).numpy()


def _db(m):
    import torch
    return 20 * torch.log10(m.clamp(min=1e-10))


def _hay(nombre: str) -> bool:
    return (DETECTORES / f"detector_{nombre}.npz").exists() or (DETECTORES / f"detector_{nombre}.pkl").exists()


def detector(nombre: str) -> dict:
    """detector_<nombre>.npz (solo arreglos: escalador + MLP 23→64→32→3, sin pickle) o, si no está, el .pkl de sklearn."""
    if nombre not in _cache:
        npz = DETECTORES / f"detector_{nombre}.npz"
        if npz.exists():
            with np.load(npz, allow_pickle=False) as z:
                _cache[nombre] = {k: z[k] for k in z.files} | {"rasgos": [str(k) for k in z["rasgos"]]}
        else:
            import pickle
            with open(DETECTORES / f"detector_{nombre}.pkl", "rb") as f:
                _cache[nombre] = pickle.load(f)
    return _cache[nombre]


def _proba(det: dict, M: np.ndarray) -> np.ndarray:
    """predict_proba del MLP. Con el .npz repite las mismas operaciones que sklearn (StandardScaler + MLP relu/softmax)."""
    if "mlp" in det:
        return det["mlp"].predict_proba(det["sc"].transform(M))
    h = M.copy()
    h -= det["media"]
    h /= det["escala"]
    for i in range(3):
        h = h @ det[f"W{i}"]
        h += det[f"b{i}"]
        if i < 2:
            np.maximum(h, 0, out=h)
    h = h - h.max(axis=1)[:, None]
    np.exp(h, out=h)
    h /= h.sum(axis=1)[:, None]
    return h


def disponible() -> bool:
    return _hay("prom")


def rasgos(x: np.ndarray, v: np.ndarray, c: np.ndarray) -> tuple[dict, object]:
    """Los 23 rasgos por celda (2 canales × 512 bandas × cuadros). Devuelve (rasgos, S0 = STFT de I0)."""
    import librosa
    import torch
    MEL, _ = _mel()
    melmag = lambda S: MEL @ S.abs()
    i0 = x - v + c
    with ThreadPoolExecutor(1) as ex:                          # pyin no depende de las STFT: corre a la vez
        tono = ex.submit(librosa.pyin, v.mean(0), fmin=70, fmax=500, sr=SR, frame_length=NFFT, hop_length=HOP)
        Xdb, mV = _db(melmag(_stft(x))), melmag(_stft(v))      # un espectro por vez: el pico de RAM no sube
        S0 = _stft(i0)
        A0 = S0.abs()
        E = MEL @ A0
        Edb = _db(E)
        Edb = torch.maximum(Edb, Edb.max() - 80)               # top_db 80 sobre todo, como la métrica
        Vdb = _db(mV)
        d = Edb
        T = d.shape[-1]
        suav = lambda a: torch.nn.functional.avg_pool1d(a.reshape(-1, 1, T), 21, 1, 10, count_include_pad=False).reshape(a.shape)
        m0 = mV / (mV + E + 1e-9)
        r = {"m0": m0, "m0_ctx": suav(m0), "dB_I": Edb, "dB_V": Vdb, "dB_X": Xdb,
             "dB_I_ctx": suav(Edb), "dB_V_ctx": suav(Vdb),
             "banda": (torch.arange(d.shape[1], dtype=torch.float32)[:, None] / d.shape[1]).expand_as(d),
             "lado": (_db(melmag(_stft((i0[0] - i0[1])[None] / 2))) - Edb).expand_as(d)}
        fr = np.fft.rfftfreq(NFFT, 1 / SR)
        n4 = int(np.searchsorted(fr, 4600.0))                  # el peine llega a 4 kHz + medio armónico: arriba es siempre 0
        A0 = A0[:, :n4].clone()
        Idb = _db(A0).numpy().transpose(2, 0, 1).copy()        # (cuadro, canal, bin): cada cuadro queda contiguo
        del A0
        f0, _, pv = tono.result()
    f0 = np.pad(np.nan_to_num(f0[:T]), (0, max(0, T - len(f0[:T])))); pv = np.pad(np.nan_to_num(pv[:T]), (0, max(0, T - len(pv[:T]))))
    cerca = np.zeros((len(fr), T), np.float32); contr = np.zeros((len(fr), T), np.float32)
    bins: dict = {}                                             # pyin cuantiza f0: los mismos valores se repiten mucho
    for tt in np.nonzero(f0 > 0)[0]:                            # peine armónico de la voz
        f = f0[tt]
        if f not in bins:
            h = f * np.arange(1, int(4000 // f) + 1)
            fi = np.nonzero(np.abs(fr[:n4, None] - h[None]).min(1) <= 25)[0]
            sh = max(int(round(f / 2 / fr[1])), 1)
            bins[f] = fi, np.clip(fi - sh, 0, len(fr) - 1), np.clip(fi + sh, 0, len(fr) - 1)
        fi, lo, hi = bins[f]
        cerca[fi, tt] = pv[tt]
        cm = Idb[tt][:, fi].mean(0) - 0.5 * (Idb[tt][:, lo].mean(0) + Idb[tt][:, hi].mean(0))
        contr[fi, tt] = np.maximum(cm, 0) * pv[tt]
    del Idb
    W = (MEL / MEL.sum(1, keepdim=True).clamp(min=1e-9)).float()
    r["peine_cerca"] = (W @ torch.from_numpy(cerca)).expand_as(d)
    r["peine_contr"] = (W @ torch.from_numpy(contr)).expand_as(d)
    for k in ("dB_I", "dB_V", "m0"):                            # contexto ±2 bandas, ±3 cuadros
        a = r[k]
        for nombre, desp, eje in (("b+2", 2, 1), ("b-2", -2, 1), ("t+3", 3, 2), ("t-3", -3, 2)):
            r[f"{k}_{nombre}"] = torch.roll(a, desp, dims=eje)
    return r, S0


def probabilidades(r: dict, det: dict, bloque: int = BLOQUE) -> tuple[np.ndarray, np.ndarray]:
    """p(exceso), p(déficit) por celda, prediciendo por bloques de cuadros en hilos (misma salida que de una vez)."""
    forma = tuple(r["m0"].shape)
    T = forma[-1]
    exc, dfc = np.empty(forma, np.float32), np.empty(forma, np.float32)

    def uno(t0):
        sl = slice(t0, min(T, t0 + bloque))
        M = np.stack([r[k][..., sl].contiguous().flatten().numpy() for k in det["rasgos"]], 1)
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=-100.0).astype(np.float32)
        p = _proba(det, M)
        n = (sl.stop - sl.start)
        exc[..., sl] = p[:, 1].reshape(forma[:-1] + (n,))
        dfc[..., sl] = p[:, 2].reshape(forma[:-1] + (n,))

    with ThreadPoolExecutor(HILOS) as ex:
        list(ex.map(uno, range(0, T, bloque)))
    return exc, dfc


def atenuacion(exc, dfc, op: str, tau: float, a: float) -> np.ndarray:
    if op == "abs":
        return np.where((exc >= tau) & (dfc < VETO), a, 0.0)
    return np.where(dfc < VETO, a * np.clip((exc - tau) / (1 - tau), 0, 1), 0.0)   # abs_suave


def a_bins(att, modo: str):
    import torch
    MEL, _ = _mel()
    att = torch.from_numpy(att.astype(np.float32))
    if modo == "mel":
        Wb = (MEL / MEL.sum(0, keepdim=True).clamp(min=1e-9)).T.float()
        return Wb @ att
    sop = (MEL > 0).T.float()                                  # puro: bins cuyas bandas están todas marcadas
    marca = (att > 0).float()
    ok = ((sop @ (1 - marca)) == 0) & ((sop @ marca) > 0)
    return torch.where(ok, (sop @ att) / (sop.sum(1, keepdim=True)).clamp(min=1), torch.zeros(()))


def cortar(x: np.ndarray, voz: np.ndarray, inst: np.ndarray, intensidad: str = "alto", fuente: str = "prom",
           progreso=None) -> np.ndarray:
    """Instrumental de la s5 → instrumental con el corte. `fuente`: "prom" (links) o "wav" (archivos)."""
    op, tau, a, modo = INTENSIDADES[intensidad]
    det = detector(fuente if _hay(fuente) else "prom")
    c = inst - (x - voz)
    if progreso:
        progreso(0.1)
    r, S0 = rasgos(x, voz, c)
    if progreso:
        progreso(0.6)
    exc, dfc = probabilidades(r, det)
    del r
    # El set que el usuario aprobó guardó las probabilidades en float16 (corte_v3.py). Redondear igual hace que la
    # app dé exactamente eso (≤ 1 paso de 24 bits); sin redondear la diferencia es ≤ 4e-4 (verificar_f16.py, inf. 30).
    exc, dfc = exc.astype(np.float16).astype(np.float32), dfc.astype(np.float16).astype(np.float32)
    if progreso:
        progreso(0.9)
    g = a_bins(atenuacion(exc, dfc, op, tau, a), modo)
    out = _istft(S0 * 10 ** (-g / 20), x.shape[1]).astype(np.float32)
    if progreso:
        progreso(1.0)
    return out
