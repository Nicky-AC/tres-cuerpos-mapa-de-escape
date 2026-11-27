"""Dataset para modelos de predicción (etapa posterior: aquí solo se deja preparado).

Una fila por simulación en la malla, con las condiciones iniciales, las masas, el
resultado y el tiempo de escape, más el contexto de la hoja del árbol que la contiene.
Columnas pensadas como objetivos:
- `resultado`: qué cuerpo escapa (clasificación).
- `incierto` / `frac_distintos_hoja` / `nivel_hoja`: "incertidumbre local". Un punto en
  una hoja mixta (n_distintos >= 2) está en la frontera a la resolución del árbol;
  `frac_distintos_hoja` es la fracción de los otros puntos evaluados de su hoja que
  dan un resultado distinto al suyo.

Uso:
    python -m tres_cuerpos.exportar                 # Parquet
    python -m tres_cuerpos.exportar --formato csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import bd, malla
from .arbol import ubicar_hojas
from .simulacion import NOMBRES_RESULTADO, Parametros
from .visualizacion import RESULTADOS

log = logging.getLogger(__name__)


def construir_dataset(conn, masas, config: str) -> pd.DataFrame:
    sims = bd.leer_simulaciones(conn, masas, config)
    sims = sims[sims["i_malla"].notna()].reset_index(drop=True)
    celdas = bd.leer_celdas(conn, masas, config)
    i = sims["i_malla"].to_numpy(np.int64)
    j = sims["j_malla"].to_numpy(np.int64)
    hoja = ubicar_hojas(celdas, i, j)

    # fracción de los otros puntos evaluados de la hoja con resultado distinto
    res = {(a, b): r for a, b, r in zip(i, j, sims["resultado"])}
    frac = np.full(len(sims), np.nan)
    ok = hoja["nivel"].notna().to_numpy()
    if ok.any():
        niv = hoja.loc[ok, "nivel"].to_numpy(int)
        pts = np.concatenate([malla.puntos_celdas(int(k), hoja.loc[ok, "ci"].to_numpy(int)[niv == k],
                                                  hoja.loc[ok, "cj"].to_numpy(int)[niv == k])
                              for k in np.unique(niv)])
        orden = np.concatenate([np.nonzero(niv == k)[0] for k in np.unique(niv)])
        filas = np.nonzero(ok)[0][orden]
        for fila, p5 in zip(filas, pts):
            propio = sims.at[fila, "resultado"]
            otros = [res[(int(a), int(b))] for a, b in p5
                     if (int(a), int(b)) in res and (int(a), int(b)) != (i[fila], j[fila])]
            if otros:
                frac[fila] = np.mean([o != propio for o in otros])

    ds = pd.DataFrame({
        "x": sims["x"], "y": sims["y"],
        "i_malla": i, "j_malla": j,
        "m1": sims["m1"], "m2": sims["m2"], "m3": sims["m3"],
        "resultado": sims["resultado"].astype(int),
        "resultado_nombre": sims["resultado"].map(NOMBRES_RESULTADO),
        "t_escape": sims["t_escape"],
        "t_final": sims["t_final"],
        "error_energia": sims["error_energia"],
        "r_min": sims["r_min"],
        "origen": sims["origen"],
        "nivel_creacion": sims["nivel_creacion"].astype("Int64"),
        "nivel_hoja": hoja["nivel"].astype("Int64"),
        "estado_hoja": hoja["estado"],
        "n_distintos_hoja": hoja["n_distintos"].astype("Int64"),
        "frac_distintos_hoja": frac,
        "incierto": (hoja["n_distintos"] >= 2).astype("boolean").where(hoja["nivel"].notna()),
        "config": config,
    })
    return ds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masas", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    ap.add_argument("--t-max", type=float, default=Parametros.t_max)
    ap.add_argument("--tol", type=float, default=Parametros.tol)
    ap.add_argument("--bd", default=str(bd.RUTA_POR_DEFECTO))
    ap.add_argument("--salida", default=str(RESULTADOS / "dataset_escapes"))
    ap.add_argument("--formato", choices=["parquet", "csv"], default="parquet")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    conn = bd.conectar(a.bd)
    ds = construir_dataset(conn, tuple(a.masas), Parametros(t_max=a.t_max, tol=a.tol).clave())
    conn.close()
    ruta = Path(a.salida + "." + a.formato)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if a.formato == "parquet":
        ds.to_parquet(ruta, index=False)
    else:
        ds.to_csv(ruta, index=False)
    log.info("%d filas -> %s", len(ds), ruta)
    log.info("resultados: %s", ds["resultado_nombre"].value_counts().to_dict())
    log.info("incierto: %s", ds["incierto"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
