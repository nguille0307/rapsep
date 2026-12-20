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
import shutil
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
def mmss(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}"


ESTADOS = {"queued": "queued", "info": "looking up", "downloading": "downloading", "decoding": "decoding",
           "loading": "loading model", "separating": "separating", "cleaning": "cleaning up", "saving": "saving"}


def linea_progreso(t: Trabajo, ancho: int) -> str:
    nombre = (t.nombre or t.fuente)[:40]
    txt = ESTADOS.get(t.estado, t.estado)
    if t.estado in ("downloading", "separating", "cleaning"):
        n = 20
        llenos = int(round(t.frac * n))
        barra = "█" * llenos + "░" * (n - llenos)
        extra = ""
        if t.estado == "separating" and t.total:
            extra = f" · chunk {t.hechos}/{t.total}" + (f" · ~{mmss(t.eta)} left" if t.eta is not None else "")
        txt = f"{txt:<12} {barra} {t.frac * 100:3.0f} %{extra}"
    return f"  {nombre} · {txt}"[: max(20, ancho - 1)]


def separar(cola: Cola, t: Trabajo, avisos: list[str]) -> int:
    """Encola, muestra el progreso en una línea y espera. Devuelve el código de salida (0, 1 o 130)."""
    for a in avisos:
        print(f"  ! {a}")
    cola.encolar(t)
    tty = sys.stdout.isatty()
    ultimo, clave_ant, cancelado = "", None, False
    while True:
        try:
            while not t.terminado:
                ancho = shutil.get_terminal_size((100, 20)).columns
                ln = linea_progreso(t, ancho)
                if tty:
                    print("\r" + ln.ljust(len(ultimo)), end="", flush=True)
                    ultimo = ln
                elif (t.estado, int(t.frac * 10)) != clave_ant:   # redirigido: una línea por estado y cada 10 %
                    clave_ant = (t.estado, int(t.frac * 10))
                    print(ln, flush=True)
                time.sleep(0.2)
            break
        except KeyboardInterrupt:                         # Ctrl+C: cancela la canción, no cierra rapsep
            if not cancelado:
                cancelado = True
                cola.cancelar()
                print("\n  cancelling after the current chunk… (Ctrl+C again to quit)", flush=True)
            else:
                raise
    cola.q.join()                                        # espera a que el trabajador suelte el modelo
    if tty:
        print("\r" + " " * len(ultimo) + "\r", end="")
    nombre = t.nombre or t.fuente
    if t.estado == "done":
        inst, voz = t.salida
        print(f"  ✓ {nombre} · {mmss(t.duracion)} of audio in {mmss(t.eta or 0)}")
        print(f"    instrumental  {inst}")
        print(f"    vocals        {voz}")
        return 0
    if t.estado == "cancelled":
        print(f"  – cancelled: {nombre}")
        return 130
    print(f"  ✗ {nombre}: {t.error}")
    return 1


def mostrar_estado(cola: Cola, aj: Ajustes):
    print(f"  settings  {aj.texto()}")
    print(f"  output    {motor.SALIDA}")
    hechos = [t for t in cola.trabajos if t.terminado]
    if not hechos:
        print("  no songs yet")
    for t in hechos[-10:]:
        marca = {"done": "✓", "error": "✗", "cancelled": "–"}[t.estado]
        print(f"  {marca} {(t.nombre or t.fuente)[:60]}" + (f"  → {t.salida[0].name}" if t.salida else ""))


def abrir_carpeta():
    motor.SALIDA.mkdir(parents=True, exist_ok=True)
    os.startfile(motor.SALIDA)                            # noqa: S606  (Windows: abre el Explorador)


def interprete(aj: Ajustes) -> int:
    cola = Cola().iniciar()
    print(f"rapsep {VERSION} · {aj.texto()}   (h = help, q = quit)")
    codigo = 0
    while True:
        try:
            linea = input("rapsep> ")
        except EOFError:                                  # fin de la entrada (Ctrl+Z ⏎ o un archivo redirigido)
            print()
            return codigo
        except KeyboardInterrupt:
            print("\n  (type q to quit)")
            continue
        try:
            cmd, fuente, nuevos = leer_linea(linea, aj)
        except ErrorEntrada as e:
            print(f"  ! {e}")
            continue
        if cmd == "salir":
            return codigo
        if cmd == "ayuda" or linea.strip() == "h":
            print(AYUDA)
        elif cmd == "version":
            print(f"rapsep {VERSION}")
        elif cmd == "estado":
            mostrar_estado(cola, aj)
        elif cmd == "cancelar":
            print("  nothing is running")                 # en primer plano, lo que corre se cancela con Ctrl+C
        elif cmd == "carpeta":
            abrir_carpeta()
        elif cmd == "tui":
            print("  type q here, then run:  rapsep tui")
        elif fuente is None:
            if nuevos != aj:
                aj = nuevos
                print(f"  {aj.texto()}")
        else:
            try:
                t, avisos = nuevo_trabajo(fuente, nuevos.modo, nuevos.solape, nuevos.formato, nuevos.rapido,
                                          nuevos.limpieza)
            except ValueError as e:
                print(f"  ! {e}")
                continue
            try:
                codigo = separar(cola, t, avisos)
            except KeyboardInterrupt:
                print("\n  bye")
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
        print(AYUDA)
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
