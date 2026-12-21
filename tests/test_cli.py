"""Informe 36, F2: lector de comandos de la CLI y núcleo sin interfaz (sin modelo: no separa nada)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rapsep import cli, nucleo  # noqa: E402
from rapsep.cli import Ajustes, ErrorEntrada, leer_linea  # noqa: E402

LINK = "https://www.youtube.com/watch?v=abc123"


def test_comandos_sueltos():
    for linea, cmd in [("-h", "ayuda"), ("--help", "ayuda"), ("?", "ayuda"), ("q", "salir"), ("-exit", "salir"),
                       ("exit", "salir"), ("-st", "estado"), ("-x", "cancelar"), ("open", "carpeta"), ("tui", "tui")]:
        assert leer_linea(linea, Ajustes())[0] == cmd, linea


def test_link_pegado_solo_usa_los_ajustes():
    cmd, fuente, aj = leer_linea(LINK, Ajustes())
    assert cmd is None and fuente == LINK and aj == Ajustes()


def test_opciones_antes_y_despues_del_link():
    _, fuente, aj = leer_linea(f"-m {LINK} -l", Ajustes())
    assert fuente == LINK and aj.solape == 4 and aj.limpieza == "suave"
    _, fuente, aj = leer_linea(f"--url {LINK} -L --classic --opus -o", Ajustes())
    assert fuente == LINK and (aj.modo, aj.rapido, aj.formato, aj.limpieza) == ("lead", False, "opus", "off")


def test_mayusculas_importan():
    assert leer_linea("-l", Ajustes())[2].limpieza == "suave"
    assert leer_linea("-L", Ajustes())[2].modo == "lead"


def test_opcion_sola_cambia_ajustes_sin_fuente():
    cmd, fuente, aj = leer_linea("-ml -o", Ajustes())
    assert cmd is None and fuente is None and aj.solape == 3 and aj.limpieza == "off"


def test_no_toca_los_ajustes_base():
    base = Ajustes()
    leer_linea("-m -o", base)
    assert base == Ajustes()


def test_ruta_con_espacios_sin_comillas(tmp_path):
    f = tmp_path / "mi tema (en vivo).wav"
    f.write_bytes(b"")
    _, fuente, aj = leer_linea(f"{f} -m", Ajustes())
    assert fuente == str(f) and aj.solape == 4
    _, fuente, _ = leer_linea(f'"{f}"', Ajustes())
    assert fuente == str(f)


def test_opcion_desconocida_y_url_sin_valor():
    with pytest.raises(ErrorEntrada):
        leer_linea("-zz", Ajustes())
    with pytest.raises(ErrorEntrada):
        leer_linea("-u", Ajustes())


def test_main_ayuda_y_errores(capsys):
    assert cli.main(["-h"]) == 0 and "Cleanup" in capsys.readouterr().out
    assert cli.main(["--zz"]) == 2
    assert cli.main([r"C:\no\existe.wav"]) == 1


def test_nuevo_trabajo_reglas(tmp_path):
    f = tmp_path / "x.wav"
    f.write_bytes(b"")
    t, avisos = nucleo.nuevo_trabajo(str(f), modo="lead", limpieza="alto")
    assert t.limpieza == "off" and avisos                      # Cleanup solo con All vocals + Fast
    t, avisos = nucleo.nuevo_trabajo(str(f), solape=3, rapido=False)
    assert t.solape == 4                                       # Max lite solo con Fast
    t, avisos = nucleo.nuevo_trabajo(f'"{f}"')
    assert t.nombre == "x" and not avisos
    with pytest.raises(ValueError):
        nucleo.nuevo_trabajo("  ")


def test_cola_suelta_el_modelo_al_vaciarse(monkeypatch, tmp_path):
    """El trabajador procesa en orden, avisa y suelta el separador cuando no queda nada (informe 36 §1.3 B)."""
    hechos = []

    class Falso:
        def procesar(self, t):
            hechos.append(t.fuente)
            cola.separadores[("all", True)] = object()
            t.estado = "done"
    cola = nucleo.Cola()
    monkeypatch.setattr(cola, "procesar", Falso().procesar)
    cola.iniciar()
    f = tmp_path / "a.wav"
    f.write_bytes(b"")
    for _ in range(3):
        cola.encolar(nucleo.nuevo_trabajo(str(f))[0])
    cola.q.join()
    assert len(hechos) == 3 and cola.separadores == {} and not cola.ocupada()


def test_precalentar_una_vez_y_se_puede_apagar(monkeypatch):
    """Informe 40 O1: un solo hilo de imports por proceso; RAPSEP_PRECALENTAR=0 lo apaga."""
    from rapsep import corte
    monkeypatch.setattr(corte, "_hilo_imports", None)
    monkeypatch.setattr(corte, "PRECALENTAR", False)
    assert corte.precalentar() is None
    monkeypatch.setattr(corte, "PRECALENTAR", True)
    h = corte.precalentar()
    assert h is not None and corte.precalentar() is h
    h.join(120)
    assert not h.is_alive()
