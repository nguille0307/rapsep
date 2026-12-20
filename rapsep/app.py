"""rapsep · app de terminal en Python (informe 09). Diseño "A2 · Dashboard" aprobado por el usuario (2026-12-08),
interfaz en inglés. Uso:  rapsep tui   (o python rapsep/app.py)

    ┌ barra: rapsep · cpu · int8 · 8 s · RAM ───────────────────────────────────────────────┐
    │ New (link/archivo, modo, calidad)   │ Now (canción en curso, barra, trozo, tiempo que falta) │
    │ Queue (todas las canciones)         │ Listen (original / instrumental / vocals, A/B)         │
    └ teclas ───────────────────────────────────────────────────────────────────────────────┘
    ancho ≥ 96: ondas de 2 líneas · 72–95: ondas de 1 línea · < 72: pestañas + "Now" fijo abajo

Hilos: la interfaz (Textual) nunca espera. Un único hilo trabajador hace la cola en orden (bajar → decodificar →
separar → guardar) porque dos separaciones a la vez no entran en 15 GB. El audio suena en el hilo de sounddevice.
Un vigía (otro hilo) mira cada segundo la salida de sonido de Windows y, si cambia, el audio se muda a la nueva.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from rich.text import Text  # noqa: E402
from textual import on  # noqa: E402
from textual.app import App, ComposeResult  # noqa: E402
from textual.binding import Binding  # noqa: E402
from textual.containers import Horizontal, Vertical  # noqa: E402
from textual.widget import Widget  # noqa: E402
from textual.widgets import (Button, Footer, Input, Label, ListItem, ListView, RadioButton,  # noqa: E402
                             RadioSet, Static, Tab, Tabs)

from rapsep import motor  # noqa: E402
from rapsep.nucleo import Cola, Trabajo, nuevo_trabajo  # noqa: E402

PISTAS = ("original", "instrumental", "vocals")


def mmss(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}"


def minutos(s: float) -> str:
    return f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"


# ------------------------------------------------------------------------------------------------ estado
class Reproductor:
    """Tres pistas alineadas y UNA posición: cambiar de pista no corta ni salta (A/B real)."""

    def __init__(self):
        self.pistas: dict[str, np.ndarray] = {}
        self.actual, self.pos, self.sonando = "instrumental", 0, False
        self.lock, self.stream = threading.Lock(), None
        self.salida = ""                                                  # nombre de la salida de sonido en uso

    @property
    def largo(self) -> int:
        return len(self.pistas["original"]) if self.pistas else 0

    def cargar(self, inst: np.ndarray, voz: np.ndarray):
        with self.lock:                                                   # instrumental + voz = mezcla, exacto
            self.pistas = {"original": inst + voz, "instrumental": inst, "vocals": voz}
            self.pos, self.sonando = 0, False
        if self.stream is None:
            self.abrir()

    def abrir(self):
        """(Re)abre el flujo en la salida que Windows usa AHORA. PortAudio arma su lista de aparatos una sola vez
        (al importarse), así que unos audífonos conectados después no existirían para él: por eso se reinicia
        (≈ 0.15 s) antes de abrir. La posición y play/pausa no se tocan: la canción sigue donde iba."""
        import sounddevice as sd
        self.cerrar()
        if sd._initialized:
            sd._terminate()
        sd._initialize()
        self.stream = sd.OutputStream(samplerate=motor.SR, channels=2, dtype="float32", blocksize=2048,
                                      callback=self._llenar)
        self.stream.start()
        self.salida = sd.query_devices(self.stream.device)["name"]       # MME corta el nombre a 31 letras…
        for api in sd.query_hostapis():                                   # …WASAPI lo da entero
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                self.salida = sd.query_devices(api["default_output_device"])["name"]

    def cerrar(self):
        s, self.stream, self.salida = self.stream, None, ""
        if s is not None:
            try:
                s.abort()                                                 # parar sin esperar al búfer…
                s.close()                                                 # …y recién ahí cerrar (si no, se cuelga)
            except Exception:                                             # noqa: BLE001  el aparato ya no está
                pass

    def _llenar(self, out, frames, _t, _status):                          # hilo de audio: corto y sin esperas largas
        with self.lock:
            x = self.pistas.get(self.actual)
            if not self.sonando or x is None:
                out.fill(0)
                return
            n = max(0, min(frames, len(x) - self.pos))
            np.clip(x[self.pos: self.pos + n], -1, 1, out=out[:n])
            out[n:] = 0
            self.pos += n
            if n < frames:
                self.sonando, self.pos = False, 0

    def mover(self, segundos: float):
        with self.lock:
            self.pos = int(np.clip(self.pos + segundos * motor.SR, 0, max(0, self.largo - 1)))

    def ir(self, frac: float):
        with self.lock:
            self.pos = int(np.clip(frac, 0, 1) * max(0, self.largo - 1))


def lector_salida_windows():
    """Devuelve una función que pregunta a Windows cuál es la salida de sonido por defecto (la misma del ícono de
    volumen) y da un id único por aparato, o None si no hay ninguna. Core Audio por ctypes: no instala nada.
    Usarla siempre desde el mismo hilo (el que la creó)."""
    import ctypes
    from ctypes import HRESULT, POINTER, WINFUNCTYPE, byref, c_int, c_void_p

    class GUID(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    def guid(texto):
        g = GUID()
        ctypes.oledll.ole32.CLSIDFromString(texto, byref(g))
        return g

    def metodo(obj, i, *tipos):                       # método i de la tabla virtual de un objeto COM
        tabla = ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0]
        return WINFUNCTYPE(HRESULT, c_void_p, *tipos)(tabla[i])

    ole = ctypes.windll.ole32
    ole.CoInitializeEx(None, 0)                       # COM multihilo, solo en este hilo
    enum = c_void_p()                                 # IMMDeviceEnumerator
    ctypes.oledll.ole32.CoCreateInstance(byref(guid("{BCDE0395-E52F-467C-8E3D-C4579291692E}")), None, 1,
                                         byref(guid("{A95664D2-9614-4F35-A746-DE8DB63617E6}")), byref(enum))

    def leer() -> str | None:
        disp, texto = c_void_p(), c_void_p()
        try:                                          # GetDefaultAudioEndpoint(eRender, eConsole)
            metodo(enum, 4, c_int, c_int, POINTER(c_void_p))(enum, 0, 0, byref(disp))
        except OSError:
            return None                               # no hay ninguna salida activa
        try:
            metodo(disp, 5, POINTER(c_void_p))(disp, byref(texto))       # IMMDevice::GetId
            return ctypes.wstring_at(texto.value)
        except OSError:
            return None
        finally:
            ole.CoTaskMemFree(texto)
            metodo(disp, 2)(disp)                                         # Release
    return leer


def vigilar_salida(avisar, parar: threading.Event, leer=None, cada: float = 1.0):
    """Hilo aparte: cada segundo mira la salida por defecto de Windows; si cambia a otra (audífonos conectados o
    desconectados, o elegidos en el ícono de volumen), llama a avisar(). Si Windows no responde, la app sigue
    igual: solo pierde este seguimiento."""
    try:
        leer = leer or lector_salida_windows()
        ultimo = leer()
        while not parar.wait(cada):
            ahora = leer()
            if ahora != ultimo:
                ultimo = ahora
                if ahora is not None:                 # sin ninguna salida no hay dónde abrir: esperar a la próxima
                    avisar()
    except Exception:                                 # noqa: BLE001
        return


# ------------------------------------------------------------------------------------------------ widgets
class Barra(Widget):
    """Barra de progreso de una línea, como en el boceto: ━━━━ acento ━━━━ apagado   61 %."""
    COMPONENT_CLASSES = {"barra--hecho", "barra--resto", "barra--pct"}
    DEFAULT_CSS = """
    Barra { height: 1; width: 1fr; }
    Barra > .barra--hecho { color: $accent; }
    Barra > .barra--resto { color: $foreground 15%; }
    Barra > .barra--pct { text-style: bold; }
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.frac = 0.0

    def poner(self, frac: float):
        self.frac = float(np.clip(frac, 0, 1))
        self.refresh()

    def render(self):
        w = max(1, self.size.width - 7)
        k = round(w * self.frac)
        t = Text("━" * k, style=self.get_component_rich_style("barra--hecho"))
        t.append("━" * (w - k), style=self.get_component_rich_style("barra--resto"))
        t.append(f"{self.frac * 100:5.0f} %", style=self.get_component_rich_style("barra--pct"))
        return t


class Onda(Widget):
    """Forma de onda con bloques ▁▂▃▄▅▆▇█ (1 o 2 líneas). Lo ya escuchado va en color; click = ir ahí."""
    COMPONENT_CLASSES = {"onda--sonado", "onda--sonado-activo", "onda--resto"}
    DEFAULT_CSS = """
    Onda { height: 1; width: 1fr; }
    Onda > .onda--sonado { color: $foreground 60%; }
    Onda > .onda--sonado-activo { color: $accent; }
    Onda > .onda--resto { color: $foreground 25%; }
    """
    BLOQUES = " ▁▂▃▄▅▆▇█"

    def __init__(self, pista: str, **kw):
        super().__init__(**kw)
        self.pista = pista

    def render(self):
        app: RapsepApp = self.app  # type: ignore[assignment]
        rep, w, h = app.rep, self.size.width, max(1, self.size.height)
        if not rep.pistas or w <= 0:
            return Text("·" * w, style=self.get_component_rich_style("onda--resto"))
        env = app.envolvente(self.pista, w)
        corte = int(w * rep.pos / max(1, rep.largo))
        st_on = self.get_component_rich_style("onda--sonado-activo" if rep.actual == self.pista else "onda--sonado")
        st_off = self.get_component_rich_style("onda--resto")
        lineas = []
        for fila in range(h):                                             # fila 0 = arriba
            base = (h - 1 - fila) * 8
            s = "".join(self.BLOQUES[int(np.clip(round(v * 8 * h) - base, 0, 8))] for v in env)
            lineas.append(Text(s[:corte], style=st_on) + Text(s[corte:], style=st_off))
        return Text("\n").join(lineas)

    def on_click(self, event):
        app: RapsepApp = self.app  # type: ignore[assignment]
        if app.rep.pistas and self.size.width:
            app.rep.actual = self.pista
            app.rep.ir(event.x / self.size.width)
            app.refrescar_escucha()


class Cabezal(Widget):
    """La línea bajo las ondas: ▲ en la posición actual + tiempo."""
    DEFAULT_CSS = "Cabezal { height: 1; width: 1fr; color: $text-muted; }"

    def render(self):
        app: RapsepApp = self.app  # type: ignore[assignment]
        rep = app.rep
        if not rep.pistas:
            return ""
        ancho_onda = max(1, self.size.width - 15)
        col = 15 + min(ancho_onda - 1, int(ancho_onda * rep.pos / max(1, rep.largo)))
        t = Text(" " * col)
        t.append("▲ ", style=app.estilo_acento)
        t.append(f"{mmss(rep.pos / motor.SR)} / {mmss(rep.largo / motor.SR)}")
        return t


# ------------------------------------------------------------------------------------------------ app
class RapsepApp(App):
    TITLE = "rapsep"
    CSS = """
    Screen { layout: vertical; }
    #barra { height: 1; background: $boost; }
    #marca { width: 1fr; padding: 0 1; }
    #info { width: auto; padding: 0 1; color: $text-muted; }
    #tabs { display: none; }
    #main { height: 1fr; }
    #left { width: 30; height: 1fr; }
    #right { width: 1fr; height: 1fr; }
    .card { border: round $foreground 25%; border-title-color: $foreground; border-title-style: bold;
            padding: 0 1; height: auto; }
    .card:focus-within { border: round $accent 70%; }
    #listen { border-title-color: $accent; border-subtitle-color: $text-muted; }
    #queue { height: 1fr; }
    #listen { height: 1fr; }
    .fila { height: auto; }
    .etq { width: 8; color: $text-muted; }
    RadioSet { border: none; padding: 0; background: transparent; width: 1fr; }
    RadioSet:focus { border: none; }
    #fuente { margin: 0 0 1 0; }
    #ayuda { margin: 1 0 0 0; width: 1fr; }
    #acciones { height: auto; align-horizontal: right; margin-top: 1; }
    #separar { min-width: 14; }
    #cola { height: auto; max-height: 100%; background: transparent; }
    #cola > ListItem { padding: 0; background: transparent; }
    #cola > ListItem.-highlight { background: $accent 20%; }
    .q-nombre { width: 1fr; text-wrap: nowrap; text-overflow: ellipsis; }
    .q-estado { width: auto; color: $text-muted; padding-left: 1; }
    .vacio { color: $text-muted; }
    .meta { color: $text-muted; }
    #now-fila { height: 1; }
    #now-trozo { width: 1fr; color: $text-muted; }
    #now-eta { width: auto; color: $warning; }
    .pista { height: auto; }
    .lbl-pista { width: 15; height: 100%; content-align-vertical: bottom; color: $text-muted; }
    .lbl-pista.-actual { color: $accent; text-style: bold; }
    #transporte { height: 1; margin-top: 1; }
    #controles { width: 1fr; }
    #carpeta { width: auto; color: $text-muted; }
    #now-mini { display: none; dock: bottom; }
    #mini-fila { height: 1; }
    #mini-nombre { width: auto; max-width: 24; color: $accent; margin-right: 1; }
    Screen.wide #left { width: 34; }
    Screen.wide Onda { height: 2; }
    Screen.wide.tall Onda { height: 3; }
    Screen.narrow #tabs { display: block; }
    Screen.narrow #main { layout: vertical; overflow-y: auto; }
    Screen.narrow #left, Screen.narrow #right { width: 1fr; height: auto; }
    Screen.narrow .card { display: none; }
    Screen.narrow .card.-visible { display: block; }
    Screen.narrow #queue, Screen.narrow #listen { height: auto; }
    Screen.narrow #now { display: none; }
    Screen.narrow #now-mini { display: block; }
    """
    BINDINGS = [
        Binding("n", "nuevo", "New"),
        Binding("space", "play", "Play/pause"),
        Binding("1", "pista(0)", "1·2·3 Track"),
        Binding("2", "pista(1)", show=False),
        Binding("3", "pista(2)", show=False),
        Binding("left", "mover(-10)", "−10 s"),
        Binding("right", "mover(10)", "+10 s"),
        Binding("o", "carpeta", "Folder"),
        Binding("x", "cancelar", "Cancel job"),
        Binding("[", "panel(-1)", "Panel", show=False),
        Binding("]", "panel(1)", show=False),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self):
        super().__init__()
        self.rep = Reproductor()
        self.trabajos: list[Trabajo] = []
        self.filas: dict[int, tuple[Label, Label]] = {}
        self.cola = Cola(self._aviso_trabajo)                             # núcleo sin interfaz (informe 36)
        self.escuchando: Trabajo | None = None
        self._env: dict[tuple[str, int], np.ndarray] = {}
        self.panel = 2                                                    # en pestañas: 0 New · 1 Queue · 2 Listen

    # -------------------------------------------------------------------------------- composición
    def compose(self) -> ComposeResult:
        with Horizontal(id="barra"):
            yield Static("[b]rapsep[/b]  [dim]voice separator[/dim]", id="marca")
            yield Static("", id="info")
        yield Tabs(Tab("New", id="t-new"), Tab("Queue", id="t-queue"), Tab("Listen", id="t-listen"), id="tabs")
        with Horizontal(id="main"):
            with Vertical(id="left"):
                with Vertical(id="new", classes="card"):
                    yield Input(placeholder="Paste a link or a file path", id="fuente", compact=True)
                    with Horizontal(classes="fila"):
                        yield Label("Mode", classes="etq")
                        with RadioSet(id="modo", compact=True):
                            yield RadioButton("All vocals", value=True)
                            yield RadioButton("Lead only")
                    with Horizontal(classes="fila"):
                        yield Label("Quality", classes="etq")
                        with RadioSet(id="calidad", compact=True):
                            yield RadioButton("Normal", value=True)
                            yield RadioButton("Max")
                            yield RadioButton("Max lite ⚠", tooltip="Beta: ~20 % quicker than Max (hop 5 s). May lose a little fullness; not checked by ear yet. Fast engine only.")
                    with Horizontal(classes="fila"):
                        yield Label("Engine", classes="etq")
                        with RadioSet(id="motor", compact=True):
                            yield RadioButton("Fast", value=True)
                            yield RadioButton("Classic")
                    with Horizontal(classes="fila"):
                        yield Label("Links", classes="etq")
                        with RadioSet(id="formato", compact=True):
                            yield RadioButton("m4a + Opus avg", value=True)
                            yield RadioButton("m4a")
                            yield RadioButton("Opus")
                    with Horizontal(classes="fila"):
                        yield Label("Cleanup", classes="etq")
                        with RadioSet(id="limpieza", compact=True):
                            yield RadioButton("Strong", value=True, tooltip="Removes vocal leftovers the model missed. Approved by ear (best in 5 of 6 songs). All vocals + Fast only.")
                            yield RadioButton("Light", tooltip="Gentler cleanup: barely audible, keeps every bit of fullness.")
                            yield RadioButton("Off")
                    yield Label("Lead only keeps backing vocals. Max is cleaner, about 2× slower. "
                                "Fast: same sound, ~2.5–3× quicker (Normal ≈ 0.8× song length, Max ≈ 1.3×); "
                                "Max lite ⚠ (beta, Fast only): ~20 % quicker than Max, may lose a little fullness, not checked by ear yet; "
                                "Classic: the previous engine. Links: avg downloads m4a and Opus, averages them and deletes both. "
                                "Cleanup removes vocal leftovers after separating (All vocals + Fast only, adds ~0.15× song length).", id="ayuda", classes="vacio")
                    with Horizontal(id="acciones"):
                        yield Button("Separate ⏎", id="separar", variant="primary", compact=True)
                with Vertical(id="queue", classes="card"):
                    yield Label("Nothing queued yet. Paste a link above.", id="cola-vacia", classes="vacio")
                    yield ListView(id="cola")
            with Vertical(id="right"):
                with Vertical(id="now", classes="card"):
                    yield Label("Idle. Separations run one at a time.", id="now-meta", classes="meta")
                    yield Label("", id="now-modo", classes="meta")
                    yield Barra(id="now-barra")
                    with Horizontal(id="now-fila"):
                        yield Label("", id="now-trozo")
                        yield Label("", id="now-eta")
                with Vertical(id="listen", classes="card"):
                    yield Label("Finished songs show up here. Pick one in the queue to listen.",
                                id="listen-vacio", classes="vacio")
                    for p in PISTAS:
                        with Horizontal(classes="pista"):
                            yield Label(f"  {p}", id=f"lbl-{p}", classes="lbl-pista")
                            yield Onda(p, id=f"onda-{p}")
                    yield Cabezal(id="cabezal")
                    with Horizontal(id="transporte"):
                        yield Label("◀◀ 10 s   ▶ play   10 s ▶▶", id="controles")
                        yield Label("o folder", id="carpeta")
        with Vertical(id="now-mini", classes="card"):
            with Horizontal(id="mini-fila"):
                yield Label("idle", id="mini-nombre")
                yield Barra(id="mini-barra")
            yield Label("", id="mini-estado", classes="meta")
        yield Footer()

    def on_mount(self):
        for nombre in ("tokyo-night", "nord"):
            if nombre in self.available_themes:
                self.theme = nombre
                break
        self.query_one("#new").border_title = "New"
        self.query_one("#queue").border_title = "Queue"
        self.query_one("#now").border_title = "Now"
        self.query_one("#now-mini").border_title = "Now"
        self.query_one("#listen").border_title = "Listen"
        self._ancho(self.size.width)
        self.refrescar_escucha()
        self.set_interval(1.0, self._info)
        self.set_interval(0.25, self._tic)
        self._info()
        self.cola.iniciar()
        self.parar_vigia = threading.Event()
        threading.Thread(target=vigilar_salida, args=(self._aviso_salida, self.parar_vigia), daemon=True).start()
        self.query_one("#cola", ListView).focus()          # así la barra de teclas se ve; "n" va a la caja del link

    @property
    def estilo_acento(self) -> str:
        return self.current_theme.accent or "cyan"

    # -------------------------------------------------------------------------------- responsivo
    def on_resize(self, event):
        self._ancho(event.size.width)

    def _ancho(self, w: int):
        self.screen.set_class(w < 72, "narrow")
        self.screen.set_class(w >= 96, "wide")
        self.screen.set_class(self.size.height >= 34, "tall")
        self._env.clear()
        self._mostrar_panel()

    def _mostrar_panel(self):
        for i, cid in enumerate(("new", "queue", "listen")):
            self.query_one(f"#{cid}").set_class(i == self.panel, "-visible")

    @on(Tabs.TabActivated)
    def _tab(self, ev: Tabs.TabActivated):
        self.panel = {"t-new": 0, "t-queue": 1, "t-listen": 2}[ev.tab.id]
        self._mostrar_panel()

    def action_panel(self, d: int):
        self.query_one("#tabs", Tabs).active = ("t-new", "t-queue", "t-listen")[(self.panel + d) % 3]

    # -------------------------------------------------------------------------------- barra superior
    def _info(self):
        import psutil
        rss = psutil.Process().memory_info().rss / 2**30
        total = psutil.virtual_memory().total / 2**30
        largo = self.size.width >= 72
        self.query_one("#info", Static).update(
            (f"cpu · int8 · 8 s · " if largo else "") + f"RAM {rss:.1f} / {total:.0f} GB")

    def _tic(self):
        if self.rep.sonando:
            self.refrescar_escucha()

    # -------------------------------------------------------------------------------- nueva canción
    @on(Input.Submitted, "#fuente")
    @on(Button.Pressed, "#separar")
    def _separar(self, _ev=None):
        entrada = self.query_one("#fuente", Input)
        fuente = entrada.value.strip().strip('"')
        modo = ("all", "lead")[self.query_one("#modo", RadioSet).pressed_index]
        solape = (2, 4, 3)[self.query_one("#calidad", RadioSet).pressed_index]
        formato = ("prom", "m4a", "opus")[self.query_one("#formato", RadioSet).pressed_index]
        rapido = self.query_one("#motor", RadioSet).pressed_index == 0
        limpieza = ("alto", "suave", "off")[self.query_one("#limpieza", RadioSet).pressed_index]
        try:
            t, avisos = nuevo_trabajo(fuente, modo, solape, formato, rapido, limpieza)
        except ValueError as e:
            self.notify(str(e), severity="warning" if not fuente else "error")
            return
        for a in avisos:
            self.notify(a, severity="warning")
        self.agregar_fila(t)
        self.cola.encolar(t)
        entrada.value = ""
        self.notify(f"Queued: {t.nombre[:60]}")

    def agregar_fila(self, t: Trabajo):
        self.trabajos.append(t)
        nombre, estado = Label("", classes="q-nombre"), Label("", classes="q-estado")
        self.filas[id(t)] = (nombre, estado)
        self.query_one("#cola", ListView).append(ListItem(Horizontal(nombre, estado, classes="fila")))
        self.query_one("#cola-vacia").display = False
        self._fila(t)

    def action_nuevo(self):
        if self.screen.has_class("narrow"):
            self.query_one("#tabs", Tabs).active = "t-new"
        self.query_one("#fuente", Input).focus()

    # -------------------------------------------------------------------------------- cola
    ICONO = {"queued": ("○", "dim"), "done": ("✓", "$success"), "error": ("✗", "$error"), "cancelled": ("–", "dim")}

    def _estado_txt(self, t: Trabajo) -> str:
        if t.estado == "queued":
            return "queued"
        if t.estado == "downloading":
            return f"downloading {t.frac * 100:.0f} %"
        if t.estado == "separating":
            eta = f" · {minutos(t.eta)}" if t.eta is not None else ""
            return f"{t.frac * 100:.0f} %{eta}"
        if t.estado == "done":
            return mmss(t.duracion)
        if t.estado == "error":
            return "failed"
        return {"info": "looking up", "decoding": "decoding", "loading": "loading model", "cleaning": "cleaning up",
                "saving": "saving",
                "cancelled": "cancelled"}.get(t.estado, t.estado)

    def _fila(self, t: Trabajo):
        nombre, estado = self.filas[id(t)]
        icono, color = self.ICONO.get(t.estado, ("●", "$accent"))
        activo = t.estado not in self.ICONO
        nombre.update(f"[{color}]{icono}[/]  " + (f"[$accent]{t.nombre}[/]" if activo else t.nombre))
        estado.update(self._estado_txt(t))

    @on(ListView.Selected, "#cola")
    def _elegir(self, ev: ListView.Selected):
        t = self.trabajos[ev.list_view.index or 0]
        if t.estado == "done":
            self._escuchar(t)
        elif t.estado == "error":
            self.notify(t.error, severity="error", timeout=8)
        else:
            self.notify("Still working on that one.")

    # -------------------------------------------------------------------------------- trabajador (nucleo.Cola)
    def _aviso_trabajo(self, t: Trabajo):                                 # hilo trabajador → hilo de la interfaz
        try:
            self.call_from_thread(self._refrescar, t)
        except Exception:                                                 # noqa: BLE001  la app se está cerrando
            pass

    # -------------------------------------------------------------------------------- refresco (hilo de la UI)
    def _refrescar(self, t: Trabajo):
        self._fila(t)
        activo = t if t.estado not in ("done", "error", "cancelled") else None
        meta, modo = self.query_one("#now-meta", Label), self.query_one("#now-modo", Label)
        trozo, eta = self.query_one("#now-trozo", Label), self.query_one("#now-eta", Label)
        barra, mini_b = self.query_one("#now-barra", Barra), self.query_one("#mini-barra", Barra)
        mini_n, mini_e = self.query_one("#mini-nombre", Label), self.query_one("#mini-estado", Label)
        now = self.query_one("#now")
        if activo is None:
            now.border_title = "Now"
            fin = {"done": f"Done: {t.nombre} in {minutos(t.eta or 0)}", "error": f"Failed: {t.error}",
                   "cancelled": f"Cancelled: {t.nombre}"}[t.estado]
            meta.update(fin)
            for w in (modo, trozo, eta):
                w.update("")
            barra.poner(1.0 if t.estado == "done" else 0.0)
            mini_b.poner(barra.frac)
            mini_n.update("idle")
            mini_e.update(fin)
            if t.estado == "done" and self.escuchando is None:
                self._escuchar(t)
            elif t.estado == "done":
                self.notify(f"Done: {t.nombre}")
            return
        now.border_title = f"Now · {t.nombre}"
        dur = f" · {mmss(t.duracion)}" if t.duracion else ""
        meta.update(f"{t.artista}{dur}" if t.artista else f"{t.fuente[:60]}{dur}")
        modo.update(("all vocals" if t.modo == "all" else "lead only") + {2: " · normal", 3: " · max lite (beta)", 4: " · max"}[t.solape]
                    + (" · fast" if t.rapido else " · classic") + (f" · {t.formato}" if motor.es_link(t.fuente) else "")
                    + {"alto": " · cleanup strong", "suave": " · cleanup light", "off": ""}[t.limpieza])
        frac = t.frac if t.estado in ("downloading", "separating", "cleaning") else 0.0
        barra.poner(frac)
        mini_b.poner(frac)
        if t.estado == "separating":
            trozo.update(f"chunk {t.hechos} of {t.total}" if t.total else "starting")
            eta.update(f"~{minutos(t.eta)} left" if t.eta is not None else "")
        else:
            trozo.update(self._estado_txt(t))
            eta.update("")
        mini_n.update(t.nombre[:24])
        mini_e.update(f"chunk {t.hechos} of {t.total} · ~{minutos(t.eta)} left" if t.estado == "separating" and t.total
                      else self._estado_txt(t))

    # -------------------------------------------------------------------------------- escuchar
    def _escuchar(self, t: Trabajo):
        import soundfile as sf
        inst = sf.read(t.salida[0], dtype="float32", always_2d=True)[0]
        voz = sf.read(t.salida[1], dtype="float32", always_2d=True)[0]
        try:
            self.rep.cargar(inst, voz)
        except Exception as e:                                            # noqa: BLE001  sin salida de audio:
            self.notify(f"No audio output: {e}. Space retries.", severity="error")   # las ondas se ven igual
        self.escuchando = t
        self._env.clear()
        self.query_one("#listen").border_title = f"Listen · {t.nombre}"
        self.refrescar_escucha()

    def envolvente(self, pista: str, w: int) -> np.ndarray:
        clave = (pista, w)
        if clave not in self._env:
            x = np.abs(self.rep.pistas[pista]).max(axis=1)
            n = len(x) // w * w
            pico = np.abs(self.rep.pistas["original"]).max() or 1.0          # misma escala para las 3 pistas
            self._env[clave] = np.sqrt(x[:n].reshape(w, -1).max(axis=1) / pico)   # raíz: se ven las partes suaves
        return self._env[clave]

    def refrescar_escucha(self):
        hay = bool(self.rep.pistas)
        self.query_one("#listen-vacio").display = not hay
        for p in PISTAS:
            lbl = self.query_one(f"#lbl-{p}", Label)
            lbl.update(("▶ " if self.rep.actual == p else "  ") + p)
            lbl.set_class(self.rep.actual == p, "-actual")
            lbl.display = hay
            onda = self.query_one(f"#onda-{p}")
            onda.display = hay
            onda.refresh()
        self.query_one("#cabezal").display = hay
        self.query_one("#cabezal").refresh()
        self.query_one("#transporte").display = hay
        self.query_one("#controles", Label).update(
            "◀◀ 10 s   " + ("‖ pause" if self.rep.sonando else "▶ play") + "   10 s ▶▶")
        self.query_one("#listen").border_subtitle = f"♪ {self.rep.salida}" if hay and self.rep.salida else ""

    # -------------------------------------------------------------------------------- salida de sonido
    def _aviso_salida(self):                                              # hilo del vigía → hilo de la interfaz
        try:
            self.call_from_thread(self._cambiar_salida)
        except Exception:                                                 # noqa: BLE001  la app se está cerrando
            pass

    def _cambiar_salida(self, avisar: bool = True):
        if not self.rep.pistas:
            return                                    # nada cargado: al cargar se abre en la salida de ese momento
        try:
            self.rep.abrir()
            if avisar:
                self.notify(f"Sound now goes to {self.rep.salida}")
        except Exception as e:                                            # noqa: BLE001
            self.notify(f"No audio output: {e}", severity="error")
        self.refrescar_escucha()

    def action_play(self):
        if self.rep.pistas:
            if self.rep.stream is None:               # la salida falló antes: reintentar al dar play
                self._cambiar_salida(avisar=False)
            self.rep.sonando = not self.rep.sonando
            self.refrescar_escucha()

    def action_pista(self, i: int):
        if self.rep.pistas:
            self.rep.actual = PISTAS[i]
            self.refrescar_escucha()

    def action_mover(self, s: int):
        if self.rep.pistas:
            self.rep.mover(s)
            self.refrescar_escucha()

    def action_carpeta(self):
        motor.SALIDA.mkdir(parents=True, exist_ok=True)
        os.startfile(motor.SALIDA)                                        # noqa: S606  (Windows: abre el Explorador)

    def action_cancelar(self):
        if self.cola.cancelar():
            self.notify("Cancelling after the current chunk…")


def main():
    RapsepApp().run()


if __name__ == "__main__":
    main()
