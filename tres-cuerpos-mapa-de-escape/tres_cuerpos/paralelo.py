"""Simulación en paralelo de puntos de la malla, con caché en la base de datos.

Un único proceso (el principal) escribe en SQLite: los trabajadores solo simulan y
devuelven resultados. SQLite tolera mal varios escritores simultáneos, y así cada
lote guardado queda confirmado (commit) y la corrida es reanudable.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import time

import numpy as np

from . import bd, malla
from .simulacion import Parametros, simular

log = logging.getLogger(__name__)


def _trabajo(args):
    i, j, masas, p = args
    x, y = malla.coordenadas(i, j)
    t0 = time.perf_counter()
    r = simular(float(x), float(y), masas, p)
    r["segundos"] = time.perf_counter() - t0
    return i, j, float(x), float(y), r


def _calentar():
    simular(0.2, 0.5)  # compila numba o carga su caché en disco


def procesos_por_defecto() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def simular_puntos(conn, ij: np.ndarray, masas, p: Parametros, origen: str,
                   nivel: int | None = None, procesos: int | None = None,
                   lote: int = 500) -> dict[tuple[int, int], int]:
    """Devuelve {(i, j): resultado} para los puntos ij, simulando solo los que faltan."""
    ij = np.unique(np.asarray(ij, dtype=np.int64).reshape(-1, 2), axis=0)
    config = p.clave()
    resultados = bd.buscar_simulados(conn, masas, config, ij)
    faltan = [(int(i), int(j)) for i, j in ij if (int(i), int(j)) not in resultados]
    log.info("  %d puntos: %d en caché, %d por simular", len(ij), len(resultados), len(faltan))
    if not faltan:
        return resultados

    procesos = procesos or procesos_por_defecto()
    tareas = [(i, j, tuple(masas), p) for i, j in faltan]
    pendientes: list[dict] = []
    t0 = time.perf_counter()
    ultimo_aviso = t0

    def volcar():
        bd.guardar_simulaciones(conn, pendientes)
        conn.commit()
        pendientes.clear()

    ctx = mp.get_context("spawn")
    with ctx.Pool(procesos, initializer=_calentar) as pool:
        try:
            for n, (i, j, x, y, r) in enumerate(
                    pool.imap_unordered(_trabajo, tareas, chunksize=8), start=1):
                resultados[(i, j)] = r["resultado"]
                pendientes.append({
                    "x": x, "y": y, "m1": masas[0], "m2": masas[1], "m3": masas[2],
                    "config": config, "origen": origen, "i_malla": i, "j_malla": j,
                    "nivel_creacion": nivel, **r})
                if len(pendientes) >= lote:
                    volcar()
                ahora = time.perf_counter()
                if ahora - ultimo_aviso > 30:
                    ritmo = n / (ahora - t0)
                    log.info("  %d/%d simulados (%.0f/s, faltan ~%.0f s)", n, len(tareas),
                             ritmo, (len(tareas) - n) / ritmo)
                    ultimo_aviso = ahora
        finally:
            # también ante Ctrl+C: lo ya simulado queda guardado
            if pendientes:
                volcar()
    log.info("  %d simulaciones en %.1f s", len(tareas), time.perf_counter() - t0)
    return resultados
