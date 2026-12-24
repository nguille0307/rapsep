"""El modelo s5 ejecutado en mosaicos (informe 41): mismos pesos, más rápido y con menos de la mitad de la RAM.

    ONNX entero:  op1 [11 hilos] ▏espera▕ op2 [11 hilos] ▏espera▕ …      cada operación espera al hilo más lento
    mosaico:      prefijo ─► 12 transformers en pedazos de 2 bandas u 8 cuadros, un hilo por pedazo
                          ─► 60 cabezas, una tarea por banda ─► sufijo

Se puede partir porque cada transformer mira un solo eje: en el eje tiempo las 60 bandas son independientes, y en el eje
bandas lo son los cuadros. La salida NO es idéntica a la del modelo entero (int8 dinámico: cada pedazo tiene su propia
escala; ≈ −38 dB de diferencia): el usuario no la distinguió a ciegas en 6 de 6 pares (2026-12-24, informe 41 §9).
`motor.Separador` decide cuándo usarlo; `run` tiene la misma firma que InferenceSession.run.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

FILAS_T, FILAS_F = 2, 8          # bandas por pedazo en el eje tiempo, cuadros por pedazo en el eje bandas


_arena_lista = False


def _sesion(modelo, hilos: int) -> ort.InferenceSession:
    """Las 74 sesiones comparten UNA arena. Con una arena propia cada una se queda con su pico: 4.9 GB en vez de 1.9,
    con la misma velocidad y salida idéntica (informe 41 §10)."""
    global _arena_lista
    if not _arena_lista:
        cpu = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
        ort.create_and_register_allocator(cpu, ort.OrtArenaCfg({"arena_extend_strategy": 1}))    # crecer solo lo pedido
        _arena_lista = True
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = hilos, 1
    so.enable_cpu_mem_arena, so.enable_mem_pattern = True, False
    so.log_severity_level = 3
    so.add_session_config_entry("session.use_env_allocators", "1")
    return ort.InferenceSession(modelo.SerializeToString(), so, providers=["CPUExecutionProvider"])


def _modelo(m, nodos, entradas, salidas, iniciales):
    f = lambda nombre: helper.make_tensor_value_info(nombre, TensorProto.FLOAT, None)
    g = helper.make_graph(nodos, "pedazo", [e if isinstance(e, onnx.ValueInfoProto) else f(e) for e in entradas],
                          [f(s) for s in salidas], iniciales)
    return helper.make_model(g, opset_imports=m.opset_import, ir_version=m.ir_version)


class Mosaico:
    def __init__(self, ruta: str, hilos: int):
        m = onnx.load(ruta)
        g, nodos = m.graph, list(m.graph.node)
        init = {i.name: i for i in g.initializer}
        prod = {o: k for k, n in enumerate(nodos) for o in n.output}

        def atras(salidas, corte=()):
            """Índices de los nodos que hacen falta para `salidas`, sin pasar de los tensores de `corte`."""
            vistos, pila = set(), [prod[s] for s in salidas]
            while pila:
                k = pila.pop()
                if k not in vistos:
                    vistos.add(k)
                    pila += [prod[x] for x in nodos[k].input if x in prod and x not in corte]
            return sorted(vistos)

        def sub(ids, entradas, salidas):
            usados = {x for k in ids for x in nodos[k].input if x in init}
            return _modelo(m, [nodos[k] for k in ids], entradas, salidas, [init[x] for x in usados])

        # Los 12 transformers: de su primera RMSNorm a la última (par = eje tiempo, impar = eje bandas)
        norm = [k for k, n in enumerate(nodos) if n.op_type == "RMSNormalization"]
        tramos = []
        for k, n in enumerate(nodos):
            if n.op_type in ("MultiHeadAttention", "Attention"):
                tramos.append((max(j for j in norm if j < k), [j for j in norm if j > k][1]))
        if len(tramos) != 12:
            raise ValueError("unexpected model graph")
        rope = sorted({n.input[i] for n in nodos if n.op_type == "RotaryEmbedding" for i in (1, 2)} - set(init))
        senos = dict(zip(rope, _sesion(sub(atras(rope), [], rope), 1).run(None, {})))

        def transformer(i0, i1):
            """Nodos i0..i1 con lote libre: los Reshape llevan −1 en la 1.ª dimensión y las posiciones entran como dato."""
            propios = [onnx.NodeProto.FromString(nodos[k].SerializeToString()) for k in range(i0, i1 + 1)]
            dentro, ini, ent = {o for n in propios for o in n.output}, {}, {}
            for n in propios:
                if n.op_type == "RotaryEmbedding":
                    n.input[3] = "pos"
                for j, x in enumerate(n.input):
                    if not x or x in dentro:
                        continue
                    if x == "pos":
                        ent[x] = helper.make_tensor_value_info("pos", TensorProto.INT64, [None, None])
                    elif x in init:
                        t = init[x]
                        if n.op_type == "Reshape" and j == 1:
                            forma = numpy_helper.to_array(t).copy()
                            forma[0] = -1
                            t = numpy_helper.from_array(forma, x + "_libre")
                            n.input[1] = t.name
                        ini[t.name] = t
                    elif x in senos:
                        ini[x] = numpy_helper.from_array(senos[x], x)
                    else:
                        ent[x] = x
            return _modelo(m, propios, list(ent.values()), [propios[-1].output[0]], list(ini.values()))

        x0, self.entrada, salida = nodos[tramos[0][0]].input[0], g.input[0].name, g.output[0].name
        self.prefijo = _sesion(sub(atras([x0]), [self.entrada], [x0]), hilos)
        self.transformers = [(nodos[a].input[0], _sesion(transformer(a, b), 1)) for a, b in tramos]

        fin = next(k for k, n in enumerate(nodos) if n.op_type == "Reshape" and n.input[0] == nodos[tramos[-1][1]].output[0])
        cuerpo = nodos[fin].output[0]                                       # (1, cuadros, bandas, dim)
        juntas = [n for k, n in enumerate(nodos) if k > fin and n.op_type == "Concat" and len(n.input) == 60]
        if len(juntas) != 2:
            raise ValueError("unexpected model graph")                      # solo la s5: voz y corrección
        self.cabezas = []
        for pares in zip(juntas[0].input, juntas[1].input):                 # las 2 MLP de una banda
            ids = atras(pares, {cuerpo})
            corte = [k for k in ids if nodos[k].op_type == "Slice" and nodos[k].input[0] == cuerpo]
            if len(corte) != 1:
                raise ValueError("unexpected model graph")
            ent = nodos[corte[0]].output[0]
            self.cabezas.append((ent, _sesion(sub([k for k in ids if k != corte[0]], [ent], list(pares)), 1)))
        self.juntas = [n.output[0] for n in juntas]
        self.eje = next(a.i for a in juntas[0].attribute if a.name == "axis")
        self.sufijo = _sesion(sub(atras([salida], set(self.juntas)), self.juntas, [salida]), hilos)
        self.trozo = (g.input[0].type.tensor_type.shape.dim[2].dim_value - 1) * 441      # muestras: cuadros = 1 + trozo/hop
        self.hilos = ThreadPoolExecutor(hilos, thread_name_prefix="mosaico")
        self._pos: dict = {}

    def _posiciones(self, filas, largo):
        if (filas, largo) not in self._pos:
            self._pos[filas, largo] = np.broadcast_to(np.arange(largo, dtype=np.int64), (filas, largo)).copy()
        return self._pos[filas, largo]

    def run(self, _salidas, datos, opciones=None):
        """`opciones`: las del último trozo achican la arena; van en el sufijo, que es lo último que corre."""
        x = self.prefijo.run(None, {self.entrada: datos[self.entrada]})[0]  # siempre (bandas, cuadros, dim)
        bandas, cuadros, _ = x.shape
        for k, (ent, s) in enumerate(self.transformers):
            y = np.empty_like(x)
            if k % 2 == 0:
                def pedazo(i, ent=ent, s=s, x=x, y=y):
                    j = min(i + FILAS_T, bandas)
                    y[i:j] = s.run(None, {ent: x[i:j], "pos": self._posiciones(j - i, cuadros)})[0]
                trabajo = range(0, bandas, FILAS_T)
            else:
                def pedazo(i, ent=ent, s=s, x=x, y=y):
                    j = min(i + FILAS_F, cuadros)
                    z = np.ascontiguousarray(x[:, i:j].transpose(1, 0, 2))
                    y[:, i:j] = s.run(None, {ent: z, "pos": self._posiciones(j - i, bandas)})[0].transpose(1, 0, 2)
                trabajo = range(0, cuadros, FILAS_F)
            list(self.hilos.map(pedazo, trabajo))                           # list(): si un pedazo falla, el error sale acá
            x = y
        r = list(self.hilos.map(lambda b: self.cabezas[b][1].run(None, {self.cabezas[b][0]: x[b][None, :, None, :]}),
                                range(bandas)))
        return self.sufijo.run(None, {self.juntas[h]: np.concatenate([q[h] for q in r], self.eje) for h in (0, 1)},
                               opciones)
