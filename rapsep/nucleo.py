"""Núcleo sin interfaz de la app (informe 36, F2): la cola de canciones y el trabajador que la recorre.

    interfaz (app.py Textual · cli.py línea de comandos)
        │ nuevo_trabajo() valida y arma el Trabajo · Cola.encolar() · Cola.cancelar()
        ▼
    Cola ── hilo trabajador, UNA canción a la vez (dos separaciones no entran en 15 GB):
        link → info + bajar (yt-dlp) ─┐
        archivo ──────────────────────┴► decodificar ► cargar modelo (si hace falta) ► separar ► Cleanup ► guardar
        └► avisar(t) en cada cambio (como mucho 5 por segundo, salvo cambios de estado)
        └► cola vacía → suelta el modelo (informe 36: la app retenía ≈ 5.8 GB quieta)

Antes esto vivía dentro de app.py; se sacó tal cual para que la línea de comandos use exactamente el mismo camino.
"""
from __future__ import annotations

import gc
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rapsep import corte, motor

# RAPSEP_SOLTAR=0: el modelo queda cargado entre canciones como antes (más RAM, sin la recarga de ≈ 6 s)
SOLTAR = os.environ.get("RAPSEP_SOLTAR", "1") != "0"


@dataclass
class Trabajo:
    fuente: str
    modo: str                    # "all" | "lead"
    solape: int                  # 2 normal | 3 max lite (beta, solo Fast) | 4 max
    formato: str = "prom"        # links: "m4a" | "opus" (motor.FORMATOS) | "prom" (motor.bajar_promedio, por defecto
                                 # desde 2026-12-10: aprobado por oído, informe 13)
    rapido: bool = True          # motor rápido (informe 12); False = el de antes, Hann
    limpieza: str = "alto"       # corte de voz colada (informe 30): "alto" (aprobado 5/6) · "suave" · "off"
    nombre: str = ""
    artista: str = ""
    duracion: float = 0.0
    estado: str = "queued"       # queued · info · downloading · decoding · loading · separating · cleaning · saving · done · error · cancelled
    frac: float = 0.0
    hechos: int = 0
    total: int = 0
    eta: float | None = None
    t0: float = 0.0
    error: str = ""
    salida: tuple[Path, Path] | None = None

    @property
    def terminado(self) -> bool:
        return self.estado in ("done", "error", "cancelled")


def nuevo_trabajo(fuente: str, modo: str = "all", solape: int = 2, formato: str = "prom", rapido: bool = True,
                  limpieza: str = "alto") -> tuple[Trabajo, list[str]]:
    """Valida y arma un Trabajo. Devuelve (trabajo, avisos en inglés para mostrar). ValueError si no hay fuente o el
    archivo no existe. Mismas reglas que tenía la app: Cleanup solo con All vocals + Fast, Max lite solo con Fast."""
    fuente = fuente.strip().strip('"').strip("'")
    if not fuente:
        raise ValueError("Paste a link or a file path first.")
    if not motor.es_link(fuente) and not Path(fuente).is_file():
        raise ValueError(f"Can't find that file: {fuente}")
    avisos = []
    if limpieza != "off" and (modo != "all" or not rapido):
        avisos.append("Cleanup works only with All vocals + Fast: skipped for this one.")
        limpieza = "off"
    if solape == 3 and not rapido:
        avisos.append("Max lite is only for the Fast engine: using Max.")
        solape = 4
    elif solape == 3:
        avisos.append("Max lite (beta): ~20 % quicker than Max, may lose a little fullness. Not checked by ear yet.")
    t = Trabajo(fuente, modo, solape, formato, rapido=rapido, limpieza=limpieza,
                nombre=fuente if motor.es_link(fuente) else Path(fuente).stem)
    return t, avisos


class Cola:
    """Cola + hilo trabajador. `avisar(t)` se llama desde el hilo trabajador: la interfaz decide cómo pasarlo a su
    propio hilo (Textual: call_from_thread; la CLI solo lee el estado)."""

    def __init__(self, avisar: Callable[[Trabajo], None] | None = None, soltar: bool = SOLTAR):
        self.avisar = avisar or (lambda t: None)
        self.soltar_al_vaciar = soltar
        self.q: queue.Queue[Trabajo] = queue.Queue()
        self.trabajos: list[Trabajo] = []
        self.en_curso: Trabajo | None = None
        self.cancelar_evt = threading.Event()
        self.separadores: dict[tuple[str, bool], motor.Separador] = {}     # (modo, rápido): uno a la vez
        self._ultimo_aviso = 0.0
        self._hilo: threading.Thread | None = None

    def iniciar(self):
        if self._hilo is None:
            self._hilo = threading.Thread(target=self._trabajador, daemon=True)
            self._hilo.start()
        return self

    def encolar(self, t: Trabajo):
        self.trabajos.append(t)
        self.q.put(t)

    def cancelar(self) -> bool:
        """Cancela la canción en curso (al terminar el trozo que está haciendo). False si no había nada."""
        if self.en_curso is None:
            return False
        self.cancelar_evt.set()
        return True

    def ocupada(self) -> bool:
        return self.en_curso is not None or not self.q.empty()

    def soltar(self):
        """Suelta el modelo: con la cola vacía la app vuelve a ≈ 1 GB (informe 36)."""
        self.separadores.clear()
        gc.collect()

    # ------------------------------------------------------------------------------------------ hilo trabajador
    def _trabajador(self):
        while True:
            t = self.q.get()
            self.en_curso = t
            self.cancelar_evt.clear()
            self.procesar(t)
            self.en_curso = None
            if self.soltar_al_vaciar and self.q.empty():
                self.soltar()
            self.avisar(t)
            self.q.task_done()

    def _avisar(self, t: Trabajo, forzar=False):
        ahora = time.monotonic()
        if forzar or ahora - self._ultimo_aviso > 0.2:                     # la UI no necesita más de 5 por segundo
            self._ultimo_aviso = ahora
            self.avisar(t)

    def procesar(self, t: Trabajo):
        try:
            if motor.es_link(t.fuente):
                t.estado = "info"
                self._avisar(t, True)
                info = motor.info_link(t.fuente)
                t.nombre, t.artista, t.duracion = info.titulo, info.artista, info.duracion
                t.estado = "downloading"
                self._avisar(t, True)

                def bajando(f):
                    t.frac = f
                    self._avisar(t)
                if t.formato == "prom":                                    # baja los dos, promedia, borra las descargas
                    x, t.formato = motor.bajar_promedio(t.fuente, bajando)
                    ruta = None
                else:
                    ruta = motor.bajar(t.fuente, bajando, t.formato)
                    suf = ruta.suffix.lower()                              # lo que bajó de verdad (puede no haber m4a)
                    t.formato = {".m4a": "m4a", ".webm": "opus", ".opus": "opus"}.get(suf, suf.lstrip("."))
            else:
                ruta = Path(t.fuente)
            t.estado, t.frac = "decoding", 0.0
            self._avisar(t, True)
            if ruta is not None:
                x = motor.decodificar(ruta)
            t.duracion = x.shape[1] / motor.SR
            if self.cancelar_evt.is_set():
                t.estado = "cancelled"
                return
            clave = (t.modo, t.rapido)
            if clave not in self.separadores:
                t.estado = "loading"
                self._avisar(t, True)
                self.separadores.clear()             # un solo modelo en RAM a la vez
                gc.collect()
                self.separadores[clave] = motor.Separador(t.modo, rapido=t.rapido)
            sep = self.separadores[clave]
            limpiar = t.limpieza != "off" and sep.correccion and corte.disponible()
            if limpiar:
                corte.precalentar()                                        # informe 40 O1: imports de pyin, en paralelo
            # Informe 40 O3: la ETA suma el corte (≈ 0.13× la duración), que antes no contaba.
            resto_corte = corte.RTF_CORTE * t.duracion if limpiar else 0.0
            rtf = (motor.RTF_RAPIDO if t.rapido else motor.RTF)[t.solape]
            t.estado, t.t0, t.eta = "separating", time.monotonic(), rtf * t.duracion + resto_corte
            self._avisar(t, True)

            def avance(h, n):
                t.hechos, t.total, t.frac = h, n, h / n
                t.eta = (time.monotonic() - t.t0) / h * (n - h) + resto_corte
                self._avisar(t)
            r = sep.separar(x, t.solape, avance, self.cancelar_evt, con_inst=True)
            if r is None:
                t.estado = "cancelled"
                return
            voz, inst = r
            if limpiar:
                t.estado, t.frac, t.eta = "cleaning", 0.0, resto_corte     # informe 30: corte de voz colada
                self._avisar(t, True)
                t1 = time.monotonic()

                def limpiando(f):
                    t.frac = f
                    t.eta = (time.monotonic() - t1) / f * (1 - f) if f > 0 else resto_corte
                    self._avisar(t)
                inst = corte.cortar(x, voz, inst, t.limpieza, "prom" if motor.es_link(t.fuente) else "wav", limpiando)
            t.estado = "saving"
            self._avisar(t, True)
            t.salida = motor.guardar(t.nombre, x, voz, t.modo, inst)
            t.estado, t.frac = "done", 1.0
            t.eta = time.monotonic() - t.t0                               # al terminar: lo que tardó
        except Exception as e:                                            # noqa: BLE001  (se muestra, no se esconde)
            t.estado = "error"
            msg = str(e)
            if "Sign in" in msg or "not a bot" in msg:
                t.error = "The site asked for a sign-in or a bot check. rapsep doesn't get around that."
            elif "Unsupported URL" in msg:
                t.error = "That link isn't supported."
            else:
                t.error = f"{type(e).__name__}: {msg}"[:300]
