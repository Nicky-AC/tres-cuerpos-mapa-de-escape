"""Trayectorias divergentes: un punto (x, y) y 8 vecinos a distancia ε.

- Los 8 vecinos están en un anillo de radio ε alrededor del punto, a 45° entre sí,
  para muestrear todas las direcciones de perturbación por igual.
- Cada trayectoria se integra con paso físico <= dt_max y se remuestrea a tiempos
  comunes con interpolación de Hermite cúbica (posición con su velocidad, velocidad
  con su aceleración). Así la separación de ~1e-6 no queda tapada por el error de
  interpolar pasos distintos de cada trayectoria.
- Separación: distancia en el espacio de configuración (las 6 coordenadas de los tres
  cuerpos). Las velocidades se excluyen porque en un encuentro cercano se disparan y
  dominarían la norma sin que las órbitas se hayan separado.
- Exponente de Lyapunov de tiempo finito: pendiente de ln d(t) desde t = 0 hasta que d
  alcanza d_sat (después la separación satura en el tamaño del sistema). En caída
  libre el crecimiento es a saltos (en cada encuentro cercano), así que λ es un
  promedio sobre la ventana, no una tasa constante.

Uso:
    python -m tres_cuerpos.divergencia --x 0.2 --y 0.5
    python -m tres_cuerpos.divergencia --celda 1234 --eps 1e-6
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
from matplotlib import animation
from PIL import Image

from . import bd
from .fractal import AJUSTE, _ejes
from .simulacion import NOMBRES_RESULTADO, Parametros, aceleraciones, simular_trayectoria
from .visualizacion import (COLOR_CUERPO, HAIRLINE, RESULTADOS, SUPERFICIE, TENUE, TINTA,
                            TINTA_2)

log = logging.getLogger(__name__)


def vecinos(x: float, y: float, eps: float, n: int = 8) -> list[tuple[float, float]]:
    ang = 2 * np.pi * np.arange(n) / n
    return [(x, y)] + [(x + eps * np.cos(a), y + eps * np.sin(a)) for a in ang]


def interpolar(tr: dict, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posiciones y velocidades (len(t), 3, 2) por Hermite cúbica; se congela al final."""
    T, Q, V = tr["t"], tr["q"], tr["v"]
    A = aceleraciones(Q, tr["masas"])
    tc = np.clip(t, T[0], T[-1])
    i = np.clip(np.searchsorted(T, tc) - 1, 0, len(T) - 2)
    h = (T[i + 1] - T[i])[:, None, None]
    s = ((tc - T[i]) / (T[i + 1] - T[i]))[:, None, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    q = h00 * Q[i] + h10 * h * V[i] + h01 * Q[i + 1] + h11 * h * V[i + 1]
    v = h00 * V[i] + h10 * h * A[i] + h01 * V[i + 1] + h11 * h * A[i + 1]
    return q, v


def simular_conjunto(x, y, eps, masas, p: Parametros, t_extra=5.0, dt_max=0.01) -> list[dict]:
    trs = []
    for n, (xi, yi) in enumerate(vecinos(x, y, eps)):
        tr = simular_trayectoria(xi, yi, masas, p, t_extra=t_extra, dt_max=dt_max)
        tr["x0"], tr["y0"] = xi, yi
        log.info("  trayectoria %d: %s en t = %.2f (%d pasos)", n,
                 NOMBRES_RESULTADO[tr["resultado"]], tr["t_escape"] or tr["t_final"], tr["pasos"])
        trs.append(tr)
    return trs


def separaciones(trs: list[dict], dt: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """(t, d) con d de forma (8, len(t)): distancia de cada vecino a la referencia.

    Llega hasta el final de la referencia; cada vecino vale NaN después de su propio final.
    """
    t = np.arange(0.0, trs[0]["t"][-1], dt)
    q0, _ = interpolar(trs[0], t)
    d = []
    for tr in trs[1:]:
        di = np.linalg.norm((interpolar(tr, t)[0] - q0).reshape(len(t), -1), axis=1)
        di[t > tr["t"][-1]] = np.nan
        d.append(di)
    return t, np.array(d)


def lyapunov(t: np.ndarray, d: np.ndarray, eps: float, d_sat: float = 1e-2) -> dict:
    """Ajuste de ln d(t) contra t desde t = 0 hasta que d cruza d_sat, por vecino."""
    lams, t_sats = [], []
    for di in d:
        cruza = np.nonzero(di >= d_sat)[0]
        fin = cruza[0] if len(cruza) else int(np.sum(~np.isnan(di)))
        if fin < 10:
            continue
        m, b = np.polyfit(t[1:fin], np.log(np.maximum(di[1:fin], 1e-300)), 1)
        lams.append(m); t_sats.append(t[fin - 1])
    ln_medio = np.nanmean(np.log(np.maximum(d, 1e-300)), axis=0)
    cruza = np.nonzero(ln_medio >= np.log(d_sat))[0]
    fin = cruza[0] if len(cruza) else len(t)
    m, b = np.polyfit(t[1:fin], ln_medio[1:fin], 1)
    return {"lambda_media": float(m), "intercepto": float(b), "t_saturacion": float(t[fin - 1]),
            "lambda_por_vecino": [float(v) for v in lams],
            "lambda_desv": float(np.std(lams)) if lams else float("nan"),
            "t_sat_por_vecino": [float(v) for v in t_sats], "d_sat": d_sat, "eps": eps,
            "tiempo_lyapunov": float(1 / m) if m > 0 else float("inf")}


def graficar_separacion(t, d, ly: dict, trs, salida: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SUPERFICIE)
    _ejes(ax)
    for n, di in enumerate(d):
        ax.plot(t, di, color="#86b6ef", lw=1, label="vecino (8)" if n == 0 else None)
    ax.plot(t, np.exp(np.nanmean(np.log(np.maximum(d, 1e-300)), axis=0)), color="#184f95", lw=2,
            label="media geométrica")
    tt = np.linspace(0, ly["t_saturacion"], 50)
    ax.plot(tt, np.exp(ly["lambda_media"] * tt + ly["intercepto"]), color=AJUSTE, lw=2,
            label=f"ajuste: λ ≈ {ly['lambda_media']:.2f}  (1/λ ≈ {ly['tiempo_lyapunov']:.1f})")
    ax.axhline(ly["d_sat"], color=TENUE, lw=1)
    ax.text(t[-1], ly["d_sat"] * 1.4, "d_sat", color=TENUE, fontsize=8, ha="right")
    ax.set_yscale("log")
    if trs[0]["t_escape"]:
        ax.axvline(trs[0]["t_escape"], color="#c3c2b7", lw=1.5)
        ax.text(trs[0]["t_escape"], 0.97, "escape de la referencia ", color=TENUE, fontsize=8,
                ha="right", va="top", transform=ax.get_xaxis_transform())
    ax.set_xlabel("t", color=TINTA_2); ax.set_ylabel("separación en posiciones", color=TINTA_2)
    destinos = ", ".join(f"{NOMBRES_RESULTADO[k]}: {v}" for k, v in
                         sorted(_contar(trs).items(), key=lambda kv: -kv[1]))
    ax.set_title(f"Separación de 8 vecinos a ε = {ly['eps']:g} de ({trs[0]['x0']:.4f}, {trs[0]['y0']:.4f})\n"
                 f"Destinos de las 9 trayectorias: {destinos}", color=TINTA, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=TINTA_2, loc="lower right")
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=160, facecolor=SUPERFICIE)
    plt.close(fig)
    return salida


def _contar(trs):
    c = {}
    for tr in trs:
        c[tr["resultado"]] = c.get(tr["resultado"], 0) + 1
    return c


def animar(trs, t_sep, d, ly, salida: Path, n_cuadros: int = 240, cola: float = 3.0,
           mp4: bool = True) -> list[Path]:
    t_fin = max(tr["t"][-1] for tr in trs)
    # un tercio de los cuadros para el tramo donde las trayectorias se separan
    t1 = min(t_fin, max(3 * ly["t_saturacion"], 10.0))
    n1 = n_cuadros // 3
    tiempos = np.concatenate([np.linspace(0, t1, n1, endpoint=False),
                              np.linspace(t1, t_fin, n_cuadros - n1)])
    # malla densa para las colas de las órbitas
    tt = np.linspace(0, t_fin, n_cuadros * 12)
    Q = [interpolar(tr, tt)[0] for tr in trs]
    cm = np.average(trs[0]["q"][0], axis=0, weights=trs[0]["masas"])
    # encuadre: fase de interacción de la trayectoria central, antes de su escape (las
    # vecinas que tardan en escapar pasan mucho tiempo en expulsiones lejanas y lo inflarían)
    fase = Q[0][tt <= (trs[0]["t_escape"] or trs[0]["t_final"])].reshape(-1, 2)
    ext = np.percentile(np.abs(fase - cm), 95)
    lim = float(np.clip(ext * 1.4, 0.6, 3.0))

    fig = plt.figure(figsize=(10, 5), facecolor=SUPERFICIE)
    ax = fig.add_axes([0.04, 0.1, 0.44, 0.8]); ax2 = fig.add_axes([0.58, 0.14, 0.39, 0.72])
    lineas, puntos = [], []
    for n, _ in enumerate(trs):
        ref = n == 0
        for b in range(3):
            ln, = ax.plot([], [], color=COLOR_CUERPO[b + 1], lw=1.6 if ref else 0.7,
                          alpha=1.0 if ref else 0.45, zorder=3 if ref else 2)
            pt, = ax.plot([], [], "o", color=COLOR_CUERPO[b + 1], ms=7 if ref else 4,
                          mec=SUPERFICIE, mew=1.5 if ref else 0.5, zorder=4 if ref else 2,
                          alpha=1.0 if ref else 0.6)
            lineas.append(ln); puntos.append(pt)
    ax.set_xlim(cm[0] - lim, cm[0] + lim); ax.set_ylim(cm[1] - lim, cm[1] + lim)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(HAIRLINE)
    for b in range(3):
        ax.plot([], [], "o", color=COLOR_CUERPO[b + 1], label=f"cuerpo {b + 1}")
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=TINTA_2)
    titulo = ax.set_title("", color=TINTA, loc="left", fontsize=10)

    _ejes(ax2)
    ax2.set_yscale("log")
    for di in d:
        ax2.plot(t_sep, di, color="#86b6ef", lw=0.8)
    ax2.axhline(ly["d_sat"], color=TENUE, lw=1)
    ax2.set_xlim(0, t_sep[-1] * 1.02)  # la separación existe mientras dura la referencia
    ax2.set_xlabel("t", color=TINTA_2); ax2.set_ylabel("separación en posiciones", color=TINTA_2)
    ax2.set_title(f"λ ≈ {ly['lambda_media']:.2f} (ajuste hasta d = {ly['d_sat']:g})",
                  color=TINTA, loc="left", fontsize=10)
    cursor = ax2.axvline(0, color=TINTA_2, lw=1)

    def dibujar(tk):
        m = (tt <= tk) & (tt >= tk - cola)
        k = 0
        for q in Q:
            for b in range(3):
                lineas[k].set_data(q[m, b, 0], q[m, b, 1])
                j = min(np.searchsorted(tt, tk), len(tt) - 1)
                puntos[k].set_data([q[j, b, 0]], [q[j, b, 1]])
                k += 1
        cursor.set_xdata([tk, tk])
        escapados = [tr for tr in trs if tr["t_escape"] and tr["t_escape"] <= tk]
        titulo.set_text(f"t = {tk:6.2f}   ·   9 trayectorias, ε = {ly['eps']:g} (trazo grueso: punto central)\n"
                        f"ya escaparon: {len(escapados)} de 9")

    salida.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for tk in tiempos:
        dibujar(tk)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    rutas = [Path(str(salida) + ".gif")]
    frames[0].save(rutas[0], save_all=True, append_images=frames[1:], duration=50, loop=0)
    if mp4 and animation.writers.is_available("ffmpeg"):
        anim = animation.FuncAnimation(fig, lambda tk: dibujar(tk), frames=tiempos)
        anim.save(str(salida) + ".mp4", writer=animation.FFMpegWriter(fps=20))
        rutas.append(Path(str(salida) + ".mp4"))
    elif mp4:
        log.warning("ffmpeg no está disponible: se omite el MP4")
    plt.close(fig)
    return rutas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--x", type=float)
    g.add_argument("--celda", type=int, help="id de una celda: se usa su centro")
    ap.add_argument("--y", type=float)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--d-sat", type=float, default=1e-2)
    ap.add_argument("--t-extra", type=float, default=5.0, help="tiempo que se sigue tras el escape")
    ap.add_argument("--masas", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    ap.add_argument("--t-max", type=float, default=Parametros.t_max)
    ap.add_argument("--tol", type=float, default=Parametros.tol)
    ap.add_argument("--bd", default=str(bd.RUTA_POR_DEFECTO))
    ap.add_argument("--salida", default=str(RESULTADOS / "divergencia"))
    ap.add_argument("--sin-animacion", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.celda is not None:
        conn = bd.conectar(a.bd)
        fila = conn.execute("SELECT x_min, y_min, tamano FROM celdas WHERE id = ?", (a.celda,)).fetchone()
        conn.close()
        if not fila:
            raise SystemExit(f"No existe la celda {a.celda}")
        x, y = fila[0] + fila[2] / 2, fila[1] + fila[2] / 2
    else:
        if a.y is None:
            ap.error("--x requiere --y")
        x, y = a.x, a.y
    p = Parametros(t_max=a.t_max, tol=a.tol)
    log.info("Punto (%.6f, %.6f), ε = %g", x, y, a.eps)
    trs = simular_conjunto(x, y, a.eps, tuple(a.masas), p, t_extra=a.t_extra)
    t, d = separaciones(trs)
    ly = lyapunov(t, d, a.eps, a.d_sat)
    # sin puntos en el nombre: Path.with_suffix los tomaría como extensión
    base = f"x{x:.4f}_y{y:.4f}_eps{a.eps:g}".replace(".", "p")
    base = Path(a.salida) / base
    log.info("λ ≈ %.3f (desv. entre vecinos %.3f), saturación en t ≈ %.1f",
             ly["lambda_media"], ly["lambda_desv"], ly["t_saturacion"])
    log.info("separación: %s", graficar_separacion(t, d, ly, trs, Path(str(base) + "_separacion.png")))
    resumen = {"x": x, "y": y, **ly,
               "trayectorias": [{"x0": tr["x0"], "y0": tr["y0"], "resultado": tr["resultado"],
                                 "t_escape": tr["t_escape"], "error_energia": tr["error_energia"]}
                                for tr in trs]}
    Path(str(base) + ".json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    if not a.sin_animacion:
        for r in animar(trs, t, d, ly, Path(str(base) + "_trayectorias")):
            log.info("animación: %s", r)


if __name__ == "__main__":
    main()
