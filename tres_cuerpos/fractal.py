"""Dimensión fractal de la frontera entre resultados, por tres caminos.

1. Árbol: N(k) = celdas de nivel k cuyos puntos dan resultados distintos. Como el lado
   se reduce a la mitad en cada nivel, N(k) ~ 2^(k D): D es la pendiente de log2 N(k)
   contra k. Solo cuentan las celdas con n_distintos >= 2; las astillas junto al borde
   circular que se subdividen por tener menos de 2 puntos no son frontera.
2. Conteo de cajas sobre el mapa rasterizado del árbol (a la resolución del nivel
   máximo). No es independiente del árbol: usa los mismos datos.
3. Exponente de incertidumbre (Grebogi, McDonald, Ott y Yorke, 1983): fracción f(ε)
   de puntos al azar cuyo resultado cambia al moverlos ±ε en x. f(ε) ~ ε^α y
   D = 2 - α. Este sí usa simulaciones propias, independientes del árbol; los ε son
   potencias de 2 para que los puntos caigan en la malla de referencia y se cacheen.

Uso:
    python -m tres_cuerpos.fractal
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import bd, malla
from .paralelo import simular_puntos
from .simulacion import Parametros
from .visualizacion import (FUERA, HAIRLINE, RESULTADOS, SUPERFICIE, TENUE, TINTA,
                            TINTA_2, rasterizar)

log = logging.getLogger(__name__)
SERIE = "#2a78d6"   # datos
AJUSTE = "#eb6834"  # recta ajustada


def ajuste_lineal(x, y) -> dict:
    x = np.asarray(x, float); y = np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    (m, b), res, *_ = np.linalg.lstsq(A, y, rcond=None)
    n = len(x)
    if n > 2:
        s2 = float(np.sum((y - (m * x + b)) ** 2) / (n - 2))
        err = float(np.sqrt(s2 / np.sum((x - x.mean()) ** 2)))
    else:
        err = float("nan")
    ss = np.sum((y - y.mean()) ** 2)
    r2 = float(1 - np.sum((y - (m * x + b)) ** 2) / ss) if ss > 0 else float("nan")
    return {"pendiente": float(m), "intercepto": float(b), "error": err, "r2": r2, "n": n}


# ---------------------------------------------------------------- 1. árbol

def dimension_arbol(df, k_min: int | None = None, k_max: int | None = None) -> dict:
    N = df[df["n_distintos"] >= 2].groupby("nivel").size()
    total = df.groupby("nivel").size()
    ks = np.array(N.index, dtype=int)
    k_min = ks.min() if k_min is None else k_min
    k_max = ks.max() if k_max is None else k_max
    usar = (ks >= k_min) & (ks <= k_max)
    fit = ajuste_lineal(ks[usar], np.log2(N.to_numpy()[usar]))
    return {"metodo": "árbol N(k)", "D": fit["pendiente"], "error": fit["error"], "ajuste": fit,
            "k": ks.tolist(), "N": N.astype(int).tolist(),
            "celdas_evaluadas": total.reindex(ks).astype(int).tolist(),
            "rango": [int(k_min), int(k_max)]}


# ---------------------------------------------------------------- 2. cajas

def dimension_cajas(df, R: int | None = None) -> dict:
    R = R or int(df["nivel"].max())
    img = rasterizar(df, int(df["nivel"].max()), R, lineas=False)
    dentro = img != FUERA
    frontera = np.zeros_like(dentro)
    dif_x = (img[:, 1:] != img[:, :-1]) & dentro[:, 1:] & dentro[:, :-1]
    dif_y = (img[1:, :] != img[:-1, :]) & dentro[1:, :] & dentro[:-1, :]
    frontera[:, :-1] |= dif_x; frontera[:, 1:] |= dif_x
    frontera[:-1, :] |= dif_y; frontera[1:, :] |= dif_y
    tamanos, cuentas = [], []
    for s in range(0, R - 1):
        b = 1 << s
        ny, nx = frontera.shape[0] // b, frontera.shape[1] // b
        cajas = frontera[:ny * b, :nx * b].reshape(ny, b, nx, b).any(axis=(1, 3))
        tamanos.append(b * malla.lado(R)); cuentas.append(int(cajas.sum()))
    eps = np.array(tamanos); N = np.array(cuentas)
    ok = N > 0
    fit = ajuste_lineal(np.log2(1 / eps[ok]), np.log2(N[ok]))
    return {"metodo": "conteo de cajas", "D": fit["pendiente"], "error": fit["error"],
            "ajuste": fit, "eps": eps.tolist(), "N": N.tolist(), "resolucion": R}


# ---------------------------------------------------------------- 3. incertidumbre

def dimension_incertidumbre(conn, masas, p: Parametros, n: int = 400,
                            exponentes=range(4, 23, 2), semilla: int = 0,
                            procesos: int | None = None) -> dict:
    rng = np.random.default_rng(semilla)
    base = []
    while len(base) < n:
        i = int(rng.integers(1, 1 << malla.LREF))
        j = int(rng.integers(1, 1 << (malla.LREF + 1)))
        if malla.dentro(i, j):
            base.append((i, j))
    base = np.array(base, dtype=np.int64)
    pert = {}
    todos = [base]
    for e in exponentes:
        d = 1 << (malla.LREF - e)
        izq = base.copy(); izq[:, 0] -= d
        der = base.copy(); der[:, 0] += d
        pert[e] = (d, izq, der)
        todos += [izq, der]
    todos = np.concatenate(todos)
    todos = todos[malla.dentro(todos[:, 0], todos[:, 1])]
    res = simular_puntos(conn, todos, masas, p, origen="incertidumbre", procesos=procesos)

    eps, f, nvalidos = [], [], []
    for e, (d, izq, der) in pert.items():
        inc, tot = 0, 0
        for b, a, c in zip(base, izq, der):
            ka, kb, kc = (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (int(c[0]), int(c[1]))
            if ka not in res or kc not in res:
                continue  # la perturbación sale de la región
            tot += 1
            inc += res[ka] != res[kb] or res[kc] != res[kb]
        eps.append(d * malla.H); f.append(inc / tot); nvalidos.append(tot)
    eps = np.array(eps); f = np.array(f); nvalidos = np.array(nvalidos)
    ok = f > 0
    fit = ajuste_lineal(np.log10(eps[ok]), np.log10(f[ok]))
    alfa = fit["pendiente"]
    return {"metodo": "exponente de incertidumbre", "D": 2 - alfa, "error": fit["error"],
            "alfa": alfa, "ajuste": fit, "eps": eps.tolist(), "f": f.tolist(),
            "f_error": np.sqrt(f * (1 - f) / nvalidos).tolist(), "n": nvalidos.tolist()}


# ---------------------------------------------------------------- gráficas

def _ejes(ax):
    ax.set_facecolor(SUPERFICIE)
    ax.grid(True, color=HAIRLINE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=TENUE, labelsize=8)


def graficar(arbol: dict, cajas: dict, inc: dict | None, salida: Path) -> Path:
    n = 3 if inc else 2
    fig, axs = plt.subplots(1, n, figsize=(4.6 * n, 4.4), facecolor=SUPERFICIE)
    # árbol
    ax = axs[0]; _ejes(ax)
    k = np.array(arbol["k"]); y = np.log2(arbol["N"])
    a = arbol["ajuste"]; lo, hi = arbol["rango"]
    ax.plot(k, np.log2(arbol["celdas_evaluadas"]), color=TENUE, lw=1.2,
            label="techo: todas las celdas evaluadas")
    ax.plot(k, y, "o", color=SERIE, ms=7, mec=SUPERFICIE, mew=2, label="log₂ N(k)")
    kk = np.linspace(lo, hi, 50)
    ax.plot(kk, a["pendiente"] * kk + a["intercepto"], color=AJUSTE, lw=2, label="ajuste")
    ax.set_xlabel("nivel k", color=TINTA_2); ax.set_ylabel("log₂ N(k)", color=TINTA_2)
    ax.set_xticks(k)
    ax.set_title(f"Árbol: D = {arbol['D']:.3f} ± {arbol['error']:.3f}", color=TINTA, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TINTA_2)
    # cajas
    ax = axs[1]; _ejes(ax)
    x = np.log2(1 / np.array(cajas["eps"])); y = np.log2(np.maximum(cajas["N"], 1))
    a = cajas["ajuste"]
    ax.plot(x, y, "o", color=SERIE, ms=7, mec=SUPERFICIE, mew=2, label="log₂ N(ε)")
    ax.plot(x, a["pendiente"] * x + a["intercepto"], color=AJUSTE, lw=2, label="ajuste")
    ax.set_xlabel("log₂ (1/ε)", color=TINTA_2); ax.set_ylabel("log₂ cajas con frontera", color=TINTA_2)
    ax.set_title(f"Cajas: D = {cajas['D']:.3f} ± {cajas['error']:.3f}", color=TINTA, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TINTA_2)
    # incertidumbre
    if inc:
        ax = axs[2]; _ejes(ax)
        e = np.array(inc["eps"]); f = np.array(inc["f"]); fe = np.array(inc["f_error"])
        a = inc["ajuste"]
        ax.errorbar(e, f, yerr=fe, fmt="o", color=SERIE, ms=7, mec=SUPERFICIE, mew=2,
                    elinewidth=1, capsize=0, label="f(ε)")
        ax.plot(e, 10 ** (a["pendiente"] * np.log10(e) + a["intercepto"]), color=AJUSTE, lw=2,
                label=f"ajuste, α = {inc['alfa']:.3f}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("ε", color=TINTA_2); ax.set_ylabel("fracción de puntos inciertos", color=TINTA_2)
        ax.set_title(f"Incertidumbre: D = 2 − α = {inc['D']:.3f}", color=TINTA, loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8, labelcolor=TINTA_2)
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=160, facecolor=SUPERFICIE)
    plt.close(fig)
    return salida


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masas", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    ap.add_argument("--t-max", type=float, default=Parametros.t_max)
    ap.add_argument("--tol", type=float, default=Parametros.tol)
    ap.add_argument("--bd", default=str(bd.RUTA_POR_DEFECTO))
    ap.add_argument("--salida", default=str(RESULTADOS))
    ap.add_argument("--k-min", type=int, default=None, help="primer nivel del ajuste del árbol")
    ap.add_argument("--k-max", type=int, default=None, help="último nivel del ajuste del árbol")
    ap.add_argument("--n-incertidumbre", type=int, default=400,
                    help="puntos al azar para el exponente de incertidumbre (0 = omitir)")
    ap.add_argument("--procesos", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    masas = tuple(a.masas)
    p = Parametros(t_max=a.t_max, tol=a.tol)
    conn = bd.conectar(a.bd)
    df = bd.leer_celdas(conn, masas, p.clave())
    if df.empty:
        raise SystemExit("No hay celdas: corre primero el refinamiento.")
    df = bd.agregar_resultado_centro(conn, df, masas, p.clave())
    arbol = dimension_arbol(df, a.k_min, a.k_max)
    cajas = dimension_cajas(df)
    inc = (dimension_incertidumbre(conn, masas, p, a.n_incertidumbre, procesos=a.procesos)
           if a.n_incertidumbre > 0 else None)
    conn.close()
    out = Path(a.salida)
    ruta = graficar(arbol, cajas, inc, out / "dimension_fractal.png")
    resumen = {"arbol": arbol, "cajas": cajas, "incertidumbre": inc}
    (out / "dimension_fractal.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    for r in (arbol, cajas, inc):
        if r:
            log.info("%-28s D = %.3f ± %.3f", r["metodo"], r["D"], r["error"])
    log.info("gráfica: %s", ruta)


if __name__ == "__main__":
    main()
