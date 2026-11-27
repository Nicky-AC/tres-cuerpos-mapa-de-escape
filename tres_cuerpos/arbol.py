"""Consultas sobre el árbol de celdas ya construido."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import malla


def ubicar_hojas(celdas: pd.DataFrame, i: np.ndarray, j: np.ndarray) -> pd.DataFrame:
    """Hoja del árbol que contiene cada punto (i, j) de la malla de referencia.

    Una hoja es una celda que no se subdividió ('uniforme' o 'maxima_profundidad').
    Se busca del nivel más profundo al más grueso; un punto sobre un borde queda en
    la celda de arriba a la derecha (división entera). Devuelve un DataFrame alineado
    con los puntos, con las columnas de la hoja (NaN si el punto no cae en ninguna).
    """
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    hojas = celdas[celdas["estado"].isin(["uniforme", "maxima_profundidad"])]
    out = pd.DataFrame(index=np.arange(len(i)))
    cols = ["id", "nivel", "estado", "resultado_dominante", "n_puntos", "n_distintos", "ci", "cj"]
    for c in cols:
        out[c] = np.nan
    out["estado"] = out["estado"].astype(object)
    pendiente = np.ones(len(i), dtype=bool)
    for k in sorted(hojas["nivel"].unique(), reverse=True):
        S = malla.lado_ref(int(k))
        h = hojas[hojas["nivel"] == k].set_index(["ci", "cj"])
        idx = np.nonzero(pendiente)[0]
        claves = pd.MultiIndex.from_arrays([i[idx] // S, j[idx] // S], names=["ci", "cj"])
        encontrados = claves.isin(h.index)
        if not encontrados.any():
            continue
        sel = idx[encontrados]
        filas = h.loc[claves[encontrados]]
        for c in cols:
            if c in ("ci", "cj"):
                out.loc[sel, c] = filas.index.get_level_values(c).to_numpy()
            else:
                out.loc[sel, c] = filas[c].to_numpy()
        pendiente[sel] = False
    return out
