"""Validación del árbol contra una malla uniforme del nivel máximo.

Simula todas las esquinas de la malla uniforme del nivel k (lo que ya esté en la base
sale de la caché) y, para cada punto que cae dentro de una hoja 'uniforme' de nivel
menor, compara su resultado con el de la hoja. La fracción de discrepancias mide
cuánta estructura se le escapa a la prueba de 5 puntos.

Uso:
    python -m tres_cuerpos.validacion --nivel 6
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from . import bd, malla
from .arbol import ubicar_hojas
from .paralelo import simular_puntos
from .simulacion import Parametros
from .visualizacion import RESULTADOS

log = logging.getLogger(__name__)


def validar(conn, masas, p: Parametros, nivel: int, procesos=None) -> dict:
    celdas = bd.leer_celdas(conn, masas, p.clave())
    S = malla.lado_ref(nivel)
    nx, ny = malla.dimensiones(nivel)
    I, J = np.meshgrid(np.arange(nx + 1) * S, np.arange(ny + 1) * S, indexing="ij")
    I, J = I.ravel(), J.ravel()
    ok = malla.dentro(I, J)
    I, J = I[ok], J[ok]
    res = simular_puntos(conn, np.stack([I, J], 1), masas, p, origen="validacion",
                         nivel=nivel, procesos=procesos)
    hoja = ubicar_hojas(celdas, I, J)
    r = np.array([res[(int(a), int(b))] for a, b in zip(I, J)])
    uni = (hoja["estado"] == "uniforme").to_numpy() & (hoja["nivel"] < nivel).to_numpy()
    distinto = r[uni] != hoja.loc[uni, "resultado_dominante"].to_numpy()
    por_nivel = {}
    for k in sorted(hoja.loc[uni, "nivel"].unique()):
        m = hoja.loc[uni, "nivel"].to_numpy() == k
        por_nivel[int(k)] = {"puntos": int(m.sum()), "discrepancias": int(distinto[m].sum())}
    return {"nivel_malla": nivel, "puntos_malla": int(len(I)),
            "puntos_en_hojas_uniformes": int(uni.sum()),
            "discrepancias": int(distinto.sum()),
            "fraccion_discrepante": float(distinto.mean()) if uni.any() else float("nan"),
            "por_nivel_de_hoja": por_nivel}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nivel", type=int, required=True, help="nivel de la malla uniforme de control")
    ap.add_argument("--masas", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    ap.add_argument("--t-max", type=float, default=Parametros.t_max)
    ap.add_argument("--tol", type=float, default=Parametros.tol)
    ap.add_argument("--bd", default=str(bd.RUTA_POR_DEFECTO))
    ap.add_argument("--salida", default=str(RESULTADOS))
    ap.add_argument("--procesos", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    conn = bd.conectar(a.bd)
    r = validar(conn, tuple(a.masas), Parametros(t_max=a.t_max, tol=a.tol), a.nivel, a.procesos)
    conn.close()
    ruta = Path(a.salida) / f"validacion_nivel{a.nivel}.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(r, indent=2), encoding="utf-8")
    log.info("%s", r)


if __name__ == "__main__":
    main()
