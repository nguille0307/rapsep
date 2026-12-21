"""rapsep · línea de comandos (informe 36, F2). Interfaz en inglés, como la app.

    rapsep                         → intérprete: pegás un link o una ruta y separa; -h ayuda, q sale
    rapsep <link|archivo> [-m -s]  → separa una vez, imprime las rutas y sale (código 0 bien, 1 error, 130 cancelado)
    rapsep -m -l                   → intérprete arrancando con esos ajustes
    rapsep tui                     → la app de pantalla completa (Textual, app.py)

Usa el mismo núcleo que la app (nucleo.Cola): bajar → decodificar → separar → Cleanup → guardar, y suelta el modelo
cuando no queda nada en la cola. Una canción a la vez y en primer plano (como un comando de bash): Ctrl+C cancela la
canción en curso; varias líneas pegadas de golpe se hacen en orden.
"""
from __future__ import annotations

import os
import shlex
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.text import Text  # noqa: E402

from rapsep import motor  # noqa: E402
from rapsep.nucleo import Cola, Trabajo, nuevo_trabajo  # noqa: E402

VERSION = "1.0"


@dataclass
class Ajustes:
    modo: str = "all"            # all | lead
    solape: int = 2              # 2 normal · 4 max · 3 max lite
    rapido: bool = True          # Fast | Classic
    formato: str = "prom"        # links: prom (m4a + Opus avg) | m4a | opus
    limpieza: str = "alto"       # alto (Strong) | suave (Light) | off

    def texto(self) -> str:
        return " · ".join([
            "All vocals" if self.modo == "all" else "Lead only",
            {2: "Normal", 4: "Max", 3: "Max lite ⚠"}[self.solape],
            "Fast" if self.rapido else "Classic",
            {"prom": "links m4a+Opus avg", "m4a": "links m4a", "opus": "links Opus"}[self.formato],
            "Cleanup " + {"alto": "Strong", "suave": "Light", "off": "Off"}[self.limpieza]])


# opción → (campo, valor). Cortas con "-", largas con "--" (estilo bash); mayúsculas y minúsculas cuentan (-l ≠ -L).
OPCIONES = {
    "-s": ("limpieza", "alto"), "--strong": ("limpieza", "alto"),
    "-l": ("limpieza", "suave"), "--light": ("limpieza", "suave"),
    "-o": ("limpieza", "off"), "--off": ("limpieza", "off"),
    "-a": ("modo", "all"), "--all": ("modo", "all"),
    "-L": ("modo", "lead"), "--lead": ("modo", "lead"),
    "-n": ("solape", 2), "--normal": ("solape", 2),
    "-m": ("solape", 4), "--max": ("solape", 4),
    "-ml": ("solape", 3), "--max-lite": ("solape", 3),
    "--fast": ("rapido", True), "--classic": ("rapido", False),
    "--avg": ("formato", "prom"), "--m4a": ("formato", "m4a"), "--opus": ("formato", "opus"),
}
# comandos sueltos (solos en la línea)
COMANDOS = {
    "ayuda": ("-h", "--help", "help", "?", "-help"),
    "salir": ("q", "-q", "exit", "-exit", "--exit", "quit", "--quit"),
    "estado": ("-st", "status", "--status"),
    "cancelar": ("-x", "cancel", "--cancel"),
    "carpeta": ("-O", "open", "--open"),
    "version": ("-v", "--version", "version"),
}
URL_OPC = ("-u", "--url", "-url", "-f", "--file")   # "-u <link>": la fuente explícita (pegarla sola también sirve)

AYUDA = f"""rapsep {VERSION} · voice / instrumental separator (CPU)

  Paste a YouTube link or a file path and press Enter. Options can go on the same line, before or after it.
  An option given alone changes the setting for everything that follows.

  Cleanup     -s --strong (default)   -l --light   -o --off
  Mode        -a --all (default)      -L --lead    (lead only: keeps backing vocals)
  Quality     -n --normal (default)   -m --max     -ml --max-lite (beta)
  Engine      --fast (default)        --classic
  Links       --avg (m4a + Opus averaged, default)   --m4a   --opus
  Source      -u --url <link>         (or just paste it)

  -st status    settings and finished songs        -x cancel   cancel the song in progress (or Ctrl+C)
  -O open       open the output folder             -h help     this help
  q exit        quit                               tui         full-screen app

  One shot:   rapsep <link or file> [options]      prints the two output paths and exits
  Output:     {motor.SALIDA}
"""


class ErrorEntrada(ValueError):
    pass


def leer_linea(linea: str, base: Ajustes) -> tuple[str | None, str | None, Ajustes]:
    """Una línea → (comando, fuente, ajustes). comando ∈ COMANDOS o None; fuente = link/ruta o None.
    Pegar una ruta de Windows con espacios sin comillas funciona: lo que no es opción se junta como fuente."""
    linea = linea.strip()
    if not linea:
        return None, None, base
    for cmd, alias in COMANDOS.items():
        if linea in alias:
            return cmd, None, base
    if linea == "tui":
        return "tui", None, base
    try:
        partes = shlex.split(linea, posix=False)          # posix=False: las \ de Windows quedan como están
    except ValueError as e:
        raise ErrorEntrada(f"Can't read that line: {e}") from None
    aj, resto, i = replace(base), [], 0
    while i < len(partes):
        p = partes[i]
        if p in OPCIONES:
            campo, valor = OPCIONES[p]
            setattr(aj, campo, valor)
        elif p in URL_OPC:
            if i + 1 >= len(partes):
                raise ErrorEntrada(f"{p} needs a link or a file after it.")
            i += 1
            resto.append(partes[i])
        elif p.startswith("-") and not Path(p).exists() and not motor.es_link(p):
            raise ErrorEntrada(f"Unknown option {p}. Type -h for help.")
        else:
            resto.append(p)
        i += 1
    fuente = " ".join(r.strip('"').strip("'") for r in resto) or None
    return None, fuente, aj


# ---------------------------------------------------------------------------------------------- salida en pantalla
# Colores de la animación demo (docs/demo, paleta PICO-8): cada etapa con su color y su barra, como en la escena 10.
TINTA, GRIS, LILA, AMARILLO = "#fff1e8", "#c2c3c7", "#83769c", "#ffec27"
AZUL, VERDE, ROSA, NARANJA, ROJO, DURAZNO, PISTA = ("#29adff", "#00e436", "#ff77a8", "#ffa300", "#ff004d", "#ffccaa",
                                                    "#1d2b53")
CON = Console(highlight=False, soft_wrap=True)       # sin terminal (redirigido) rich imprime texto plano
COLOR_ETAPA = {"downloading": DURAZNO, "separating": AZUL, "cleaning": VERDE}
GIRO = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def mmss(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}"


ESTADOS = {"queued": "queued", "info": "looking up", "downloading": "downloading", "decoding": "decoding",
           "loading": "loading model", "separating": "separating", "cleaning": "cleaning up", "saving": "saving"}


def linea_progreso(t: Trabajo, ancho: int) -> str:
    """Una línea de texto plano (salida redirigida a un archivo o a otro programa)."""
    nombre = (t.nombre or t.fuente)[:40]
    txt = ESTADOS.get(t.estado, t.estado)
    if t.estado in COLOR_ETAPA:
        n = 20
        llenos = int(round(t.frac * n))
        barra = "█" * llenos + "░" * (n - llenos)
        extra = ""
        if t.estado == "separating" and t.total:
            extra = f" · chunk {t.hechos}/{t.total}" + (f" · ~{mmss(t.eta)} left" if t.eta is not None else "")
        txt = f"{txt:<12} {barra} {t.frac * 100:3.0f} %{extra}"
    return f"  {nombre} · {txt}"[: max(20, ancho - 1)]


def barra(frac: float, color: str, n: int = 24) -> Text:
    llenos = int(round(max(0.0, min(1.0, frac)) * n))
    return Text("█" * llenos, style=color) + Text("█" * (n - llenos), style=PISTA)


def linea_etapa(t: Trabajo, estado: str, frac: float, tic: int = 0, final: bool = False) -> Text:
    """La línea de una etapa: barra de color si tiene avance (bajar, separar, limpiar), si no un giro."""
    nombre = ESTADOS.get(estado, estado)
    if estado not in COLOR_ETAPA:
        return Text("    ") + Text(GIRO[tic % len(GIRO)] + " ", style=AMARILLO) + Text(nombre + "…", style=GRIS)
    ln = Text("    ") + Text(f"{nombre:<13}", style=GRIS) + barra(frac, COLOR_ETAPA[estado]) + \
        Text(f" {frac * 100:3.0f} %", style=GRIS)
    if estado == "separating" and t.total:
        ln += Text(f"   {t.hechos}/{t.total} chunks", style=LILA)
        if not final and t.eta is not None:
            ln += Text(f" · ~{mmss(t.eta)} left", style=LILA)
    return ln


def ram_gb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    m = psutil.Process().memory_info()
    return getattr(m, "private", m.rss) / 1e9            # Windows: memoria comprometida (lo que mide el informe 36)


def aviso(msg: str, color: str = NARANJA):
    CON.print(Text(f"  ! {msg}", style=color))


def separar(cola: Cola, t: Trabajo, avisos: list[str]) -> int:
    """Encola, muestra el avance y espera. Devuelve el código de salida (0, 1 o 130)."""
    for a in avisos:
        aviso(a)
    cola.encolar(t)
    if CON.is_terminal:
        _avance_color(cola, t)
    else:
        _avance_plano(cola, t)
    cola.q.join()                                        # espera a que el trabajador suelte el modelo
    nombre = t.nombre or t.fuente
    codigo = 1
    if t.estado == "done":
        inst, voz = t.salida
        CON.print(Text("    ✓ done", style=f"bold {VERDE}") +
                  Text(f"  {mmss(t.duracion)} of audio in {mmss(t.eta or 0)}", style=LILA))
        CON.print(Text("    instrumental  ", style=AZUL) + Text(str(inst), style=TINTA))
        CON.print(Text("    vocals        ", style=ROSA) + Text(str(voz), style=TINTA))
        codigo = 0
    elif t.estado == "cancelled":
        CON.print(Text(f"    – cancelled: {nombre}", style=NARANJA))
        codigo = 130
    else:
        CON.print(Text(f"    ✗ {nombre}: {t.error}", style=ROJO))
    if not cola.separadores:                             # el trabajador ya soltó el modelo (cola vacía)
        gb = ram_gb()
        CON.print(Text("    model released" + (f" · RAM {gb:.1f} GB" if gb is not None else ""), style=NARANJA))
    return codigo


def _avance_color(cola: Cola, t: Trabajo):
    """Terminal: cada etapa con barra queda escrita al terminar (como en la demo); la actual se redibuja abajo."""
    ant, frac_ant, tic, titulo, cancelado = None, 0.0, 0, False, False

    def cerrar(e_nuevo: str):
        if ant in COLOR_ETAPA and e_nuevo != ant:        # la etapa terminó: queda su barra (llena si salió bien)
            fin = frac_ant if e_nuevo in ("cancelled", "error") else 1.0
            CON.print(linea_etapa(t, ant, fin, final=True))

    with Live(Text(""), console=CON, transient=True, refresh_per_second=12) as vivo:
        while True:
            try:
                while not t.terminado:
                    e = t.estado
                    if not titulo and e not in ("queued", "info"):
                        titulo = True
                        CON.print(Text("  ▸ ", style=AMARILLO) + Text(t.nombre or t.fuente, style=f"bold {TINTA}"))
                    cerrar(e)
                    ant, frac_ant = e, t.frac
                    vivo.update(linea_etapa(t, e, t.frac, tic))
                    tic += 1
                    time.sleep(0.1)
                break
            except KeyboardInterrupt:                     # Ctrl+C: cancela la canción, no cierra rapsep
                if cancelado:
                    raise
                cancelado = True
                cola.cancelar()
                CON.print(Text("    cancelling after the current chunk… (Ctrl+C again to quit)", style=NARANJA))
        if not titulo:
            CON.print(Text("  ▸ ", style=AMARILLO) + Text(t.nombre or t.fuente, style=f"bold {TINTA}"))
        cerrar(t.estado)


def _avance_plano(cola: Cola, t: Trabajo):
    """Redirigido: una línea por estado y cada 10 %."""
    clave_ant, cancelado = None, False
    while True:
        try:
            while not t.terminado:
                if (t.estado, int(t.frac * 10)) != clave_ant:
                    clave_ant = (t.estado, int(t.frac * 10))
                    print(linea_progreso(t, 200), flush=True)
                time.sleep(0.2)
            break
        except KeyboardInterrupt:
            if cancelado:
                raise
            cancelado = True
            cola.cancelar()
            print("  cancelling after the current chunk… (Ctrl+C again to quit)", flush=True)


def mostrar_ayuda():
    for i, ln in enumerate(AYUDA.splitlines()):
        txt = Text(ln, style=f"bold {TINTA}" if i == 0 else GRIS)
        if i:
            txt.highlight_regex(r"(?<![\w-])(--?[A-Za-z][\w-]*|q|tui)(?![\w-])", AMARILLO)
            txt.highlight_regex(r"\(default\)", VERDE)
        CON.print(txt)


def mostrar_estado(cola: Cola, aj: Ajustes):
    CON.print(Text("  settings  ", style=GRIS) + Text(aj.texto(), style=TINTA))
    CON.print(Text("  output    ", style=GRIS) + Text(str(motor.SALIDA), style=TINTA))
    hechos = [t for t in cola.trabajos if t.terminado]
    if not hechos:
        CON.print(Text("  no songs yet", style=LILA))
    for t in hechos[-10:]:
        marca, color = {"done": ("✓", VERDE), "error": ("✗", ROJO), "cancelled": ("–", NARANJA)}[t.estado]
        ln = Text(f"  {marca} ", style=color) + Text((t.nombre or t.fuente)[:60], style=TINTA)
        if t.salida:
            ln += Text(f"  → {t.salida[0].name}", style=AZUL)
        CON.print(ln)


def abrir_carpeta():
    motor.SALIDA.mkdir(parents=True, exist_ok=True)
    os.startfile(motor.SALIDA)                            # noqa: S606  (Windows: abre el Explorador)


def cabecera(aj: Ajustes):
    """La barra de título de la demo: tinta oscura sobre gris claro, después los ajustes."""
    ancho = min(CON.width, 78)
    CON.print(Text(f" rapsep {VERSION}  vocals out, beat stays ".ljust(ancho), style=f"bold #000000 on {GRIS}"))
    CON.print(Text(f" {aj.texto()}", style=GRIS) + Text("    h help · q quit", style=LILA))


def interprete(aj: Ajustes) -> int:
    cola = Cola().iniciar()
    cabecera(aj)
    codigo = 0
    while True:
        try:
            linea = CON.input(Text("rapsep> ", style=f"bold {AMARILLO}"))
        except EOFError:                                  # fin de la entrada (Ctrl+Z ⏎ o un archivo redirigido)
            CON.print()
            return codigo
        except KeyboardInterrupt:
            CON.print(Text("\n  type q to quit", style=LILA))
            continue
        try:
            cmd, fuente, nuevos = leer_linea(linea, aj)
        except ErrorEntrada as e:
            aviso(str(e), ROJO)
            continue
        if cmd == "salir":
            return codigo
        if cmd == "ayuda" or linea.strip() == "h":
            mostrar_ayuda()
        elif cmd == "version":
            CON.print(f"rapsep {VERSION}")
        elif cmd == "estado":
            mostrar_estado(cola, aj)
        elif cmd == "cancelar":
            CON.print(Text("  nothing is running", style=LILA))  # en primer plano, lo que corre se cancela con Ctrl+C
        elif cmd == "carpeta":
            abrir_carpeta()
        elif cmd == "tui":
            CON.print(Text("  type q here, then run:  rapsep tui", style=LILA))
        elif fuente is None:
            if nuevos != aj:
                aj = nuevos
                CON.print(Text(f"  {aj.texto()}", style=LILA))
        else:
            try:
                t, avisos = nuevo_trabajo(fuente, nuevos.modo, nuevos.solape, nuevos.formato, nuevos.rapido,
                                          nuevos.limpieza)
            except ValueError as e:
                aviso(str(e), ROJO)
                continue
            try:
                codigo = separar(cola, t, avisos)
            except KeyboardInterrupt:
                CON.print(Text("\n  bye", style=LILA))
                return 130


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for flujo in (sys.stdout, sys.stderr):                # consola vieja o salida redirigida: nunca morir por un "█"
        try:
            flujo.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    if argv[:1] == ["tui"]:
        from rapsep import app
        app.main()
        return 0
    linea = " ".join(f'"{a}"' if " " in a and not a.startswith('"') else a for a in argv)
    try:
        cmd, fuente, aj = leer_linea(linea, Ajustes())
    except ErrorEntrada as e:
        print(f"rapsep: {e}", file=sys.stderr)
        return 2
    if cmd == "ayuda" or argv[:1] == ["h"]:
        mostrar_ayuda()
        return 0
    if cmd == "version":
        print(f"rapsep {VERSION}")
        return 0
    if cmd == "carpeta":
        abrir_carpeta()
        return 0
    if cmd in ("salir", "estado", "cancelar"):
        return 0
    if fuente is None:
        return interprete(aj)
    try:
        t, avisos = nuevo_trabajo(fuente, aj.modo, aj.solape, aj.formato, aj.rapido, aj.limpieza)
    except ValueError as e:
        print(f"rapsep: {e}", file=sys.stderr)
        return 1
    try:
        return separar(Cola().iniciar(), t, avisos)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
