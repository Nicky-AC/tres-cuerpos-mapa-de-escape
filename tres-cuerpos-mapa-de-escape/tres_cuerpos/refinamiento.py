"""Mapa de escapes por refinamiento adaptativo (quadtree), nivel por nivel.

Regla: cada celda evalúa sus 4 esquinas y su centro (solo los puntos dentro de la
región). Si todos dan el mismo resultado, la celda es 'uniforme'; si difieren, se
subdivide en 4. En el nivel máximo, una celda no uniforme queda como
'maxima_profundidad'.

Reanudable: las celdas hijas se insertan como pendientes (estado NULL) en la misma
transacción en que se clasifica la madre, y las simulaciones se guardan por lotes.
Al reiniciar se retoma desde las celdas pendientes; los puntos ya simulados salen de
la caché. Subir el nivel máximo en una corrida posterior reabre las celdas
'maxima_profundidad' y sigue desde ahí.

Uso:
    python -m tres_cuerpos.refinamiento --nivel-max 6
"""
from __future__ import annotations

import argparse
import logging
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import bd, malla
from .paralelo import simular_puntos
from .simulacion import Parametros

log = logging.getLogger(__name__)


@dataclass
class ConfigRefinamiento:
    nivel_inicial: int = 3
    nivel_max: int = 10
    masas: tuple[float, float, float] = (1.0, 1.0, 1.0)
    params: Parametros = field(default_factory=Parametros)
    procesos: int | None = None
    ruta_bd: str = str(bd.RUTA_POR_DEFECTO)


def _sembrar(conn, cfg: ConfigRefinamiento) -> None:
    k = cfg.nivel_inicial
    nx, ny = malla.dimensiones(k)
    ci, cj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    ci, cj = ci.ravel(), cj.ravel()
    ok = malla.celda_intersecta(k, ci, cj)
    _insertar_celdas(conn, cfg, k, ci[ok], cj[ok], [None] * int(ok.sum()))
    conn.commit()


def _insertar_celdas(conn, cfg, nivel, ci, cj, padres) -> None:
    s = malla.lado(nivel)
    conn.executemany(
        "INSERT OR IGNORE INTO celdas (parent_id, nivel, x_min, y_min, tamano, m1, m2, m3, "
        "config, ci, cj) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(p, nivel, int(a) * s, int(b) * s, s, *cfg.masas, cfg.params.clave(), int(a), int(b))
         for a, b, p in zip(ci, cj, padres)])


def _clasificar(vals: list[int], es_ultimo: bool):
    """(estado, resultado_dominante) según los resultados de los puntos evaluados."""
    dominante = Counter(vals).most_common(1)[0][0] if vals else None
    # con menos de 2 puntos no hay evidencia de uniformidad: se subdivide
    # (pasa en astillas de celda junto al borde circular)
    if len(vals) >= 2 and len(set(vals)) == 1:
        return "uniforme", dominante
    return ("maxima_profundidad" if es_ultimo else "subdividida"), dominante


def procesar_nivel(conn, cfg: ConfigRefinamiento, k: int) -> dict | None:
    config = cfg.params.clave()
    filas = conn.execute(
        "SELECT id, ci, cj FROM celdas WHERE m1 = ? AND m2 = ? AND m3 = ? AND config = ? "
        "AND nivel = ? AND (estado IS NULL OR (estado = 'maxima_profundidad' AND ? < ?))",
        (*cfg.masas, config, k, k, cfg.nivel_max)).fetchall()
    if not filas:
        return None
    t0 = time.perf_counter()
    ids = np.array([f[0] for f in filas])
    ci = np.array([f[1] for f in filas], dtype=np.int64)
    cj = np.array([f[2] for f in filas], dtype=np.int64)
    log.info("Nivel %d: %d celdas por clasificar", k, len(ids))

    pts = malla.puntos_celdas(k, ci, cj)                     # (n, 5, 2)
    validos = malla.dentro(pts[..., 0], pts[..., 1])         # (n, 5)
    res = simular_puntos(conn, pts[validos], cfg.masas, cfg.params, origen="arbol",
                         nivel=k, procesos=cfg.procesos)

    es_ultimo = k >= cfg.nivel_max
    updates, hijos_ci, hijos_cj, hijos_padre = [], [], [], []
    conteo = Counter()
    for n in range(len(ids)):
        vals = [res[(int(i), int(j))] for (i, j), v in zip(pts[n], validos[n]) if v]
        estado, dom = _clasificar(vals, es_ultimo)
        conteo[estado] += 1
        updates.append((estado, dom, len(vals), len(set(vals)), int(ids[n])))
        if estado == "subdividida":
            for a, b in malla.hijos(int(ci[n]), int(cj[n])):
                hijos_ci.append(a); hijos_cj.append(b); hijos_padre.append(int(ids[n]))
    hijos_ci = np.array(hijos_ci, dtype=np.int64)
    hijos_cj = np.array(hijos_cj, dtype=np.int64)
    ok = malla.celda_intersecta(k + 1, hijos_ci, hijos_cj) if len(hijos_ci) else np.array([], bool)

    with conn:  # una transacción: clasificación del nivel + hijos pendientes
        conn.executemany("UPDATE celdas SET estado = ?, resultado_dominante = ?, n_puntos = ?, "
                         "n_distintos = ? WHERE id = ?", updates)
        if ok.any():
            _insertar_celdas(conn, cfg, k + 1, hijos_ci[ok], hijos_cj[ok],
                             [p for p, o in zip(hijos_padre, ok) if o])
    resumen = {"nivel": k, "celdas": len(ids), **conteo, "hijas": int(ok.sum()),
               "segundos": round(time.perf_counter() - t0, 1)}
    log.info("Nivel %d listo: %s", k, resumen)
    return resumen


def construir(cfg: ConfigRefinamiento) -> list[dict]:
    conn = bd.conectar(cfg.ruta_bd)
    try:
        _sembrar(conn, cfg)
        resumenes = []
        for k in range(cfg.nivel_inicial, cfg.nivel_max + 1):
            r = procesar_nivel(conn, cfg, k)
            if r:
                resumenes.append(r)
        return resumenes
    finally:
        conn.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nivel-inicial", type=int, default=3)
    ap.add_argument("--nivel-max", type=int, default=10)
    ap.add_argument("--masas", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    ap.add_argument("--t-max", type=float, default=Parametros.t_max)
    ap.add_argument("--tol", type=float, default=Parametros.tol)
    ap.add_argument("--procesos", type=int, default=None)
    ap.add_argument("--bd", default=str(bd.RUTA_POR_DEFECTO))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.nivel_max >= malla.LREF:
        ap.error(f"--nivel-max debe ser menor que LREF={malla.LREF}")
    cfg = ConfigRefinamiento(a.nivel_inicial, a.nivel_max, tuple(a.masas),
                             Parametros(t_max=a.t_max, tol=a.tol), a.procesos, a.bd)
    construir(cfg)


if __name__ == "__main__":
    main()
