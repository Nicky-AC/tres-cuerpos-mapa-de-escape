"""Árbol del caos animado: copias perturbadas de un sistema, vistas mientras se separan.

Cada copia mueve x1 (la x del cuerpo 1) una cantidad p. Mientras los cuerpos se
mueven, el rastro del cuerpo 1 de cada copia queda dibujado, así que las ramas del
"árbol" aparecen en el momento en que las copias se separan. Una bifurcación se
marca con un anillo blanco cuando la copia se aleja de la original más que `umbral`
(distancia entre las posiciones de los tres cuerpos).

Se usa el integrador del proyecto (sin suavizar la gravedad), así que las ramas no
coinciden exactamente con las de un integrador que limite la distancia mínima.

Uso:
    python -m tres_cuerpos.arbol_caos                         # las dos configuraciones lado a lado
    python -m tres_cuerpos.arbol_caos --sistemas pitagorico   # Burrau real, masas 3-4-5
    python -m tres_cuerpos.arbol_caos --cuerpos 1 2 3         # ramas de los tres cuerpos
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from PIL import Image

from .divergencia import interpolar
from .simulacion import Parametros, simular_trayectoria_q0
from .visualizacion import RESULTADOS

log = logging.getLogger(__name__)

SISTEMAS = {
    "config1": {
        "titulo": "Configuración 1",
        "q0": [1.0, 2.0, -2.0, -1.0, 1.0, -1.0],
        "masas": (1.0, 1.0, 1.0),
        "perturbaciones": [0, 1e-4, -1e-4, 5e-4, -5e-4, 1e-3, -1e-3],
        "t_fin": 18.0,
    },
    "config2": {
        "titulo": "Configuración 2",
        "q0": [1.0, 3.0, -2.0, -1.0, 1.0, -1.0],
        "masas": (1.0, 1.0, 1.0),
        "perturbaciones": [0, 1e-3, -1e-3, 5e-3, -5e-3, 1e-2, -1e-2],
        "t_fin": 35.0,
    },
    # El problema pitagórico (Burrau) de verdad: mismas posiciones que config2, masas 3, 4, 5
    "pitagorico": {
        "titulo": "Problema pitagórico (masas 3, 4, 5)",
        "q0": [1.0, 3.0, -2.0, -1.0, 1.0, -1.0],
        "masas": (3.0, 4.0, 5.0),
        "perturbaciones": [0, 1e-4, -1e-4, 5e-4, -5e-4, 1e-3, -1e-3],
        "t_fin": 70.0,
    },
}

# Colores del script original: uno por perturbación, el primero es la trayectoria sin perturbar
NEON = ["#FF00FF", "#00FFFF", "#00FF00", "#FFFF00", "#FF5500", "#5555FF", "#FF0055"]
FONDO = "#000000"
TEXTO = "#e8e8e8"
TEXTO_2 = "#9a9a9a"


def simular_sistema(s: dict, tol: float = 1e-11, dt_max: float = 0.01) -> list[dict]:
    # Sin corte por colisión: la regularización atraviesa los encuentros casi frontales.
    # En config1 los cuerpos 1 y 3 parten alineados en x = 1 y pasan a ~1e-12 en t ≈ 4.1;
    # con el corte por defecto esas copias se detenían y parecían "bifurcar".
    p = Parametros(t_max=s["t_fin"], tol=tol, r_colision=0.0)
    trs = []
    for dp in s["perturbaciones"]:
        q0 = np.array(s["q0"], dtype=float)
        q0[0] += dp
        tr = simular_trayectoria_q0(q0, s["masas"], p, t_extra=np.inf, dt_max=dt_max)
        tr["perturbacion"] = dp
        trs.append(tr)
    return trs


def preparar(s: dict, trs: list[dict], n_tiempos: int, umbral: float, cuerpos: list[int]) -> dict:
    """Remuestrea todas las copias a una malla de tiempo común y ubica las bifurcaciones.

    La separación se mide solo en los cuerpos cuyas ramas se dibujan: así una
    bifurcación marcada coincide con una rama que se abre a la vista (un par ligado
    puede desfasarse en su giro sin que el trazo cambie).
    """
    t = np.linspace(0, s["t_fin"], n_tiempos)
    Q = np.array([interpolar(tr, t)[0] for tr in trs])           # (copias, tiempos, 3, 2)
    Qs = Q[:, :, [c - 1 for c in cuerpos]]
    d = np.linalg.norm((Qs - Qs[:1]).reshape(len(trs), len(t), -1), axis=2)
    bif = []
    for n in range(1, len(trs)):
        k = np.nonzero(d[n] > umbral)[0]
        bif.append(None if len(k) == 0 else int(k[0]))
    return {"t": t, "Q": Q, "bif": bif, "s": s, "trs": trs}


def _limites(Q: np.ndarray, cuerpos: list[int], margen: float = 0.08):
    pts = Q[:, :, [c - 1 for c in cuerpos], :].reshape(-1, 2)
    lo = np.percentile(pts, 0.5, axis=0)
    hi = np.percentile(pts, 99.5, axis=0)
    c = (lo + hi) / 2
    r = max(hi - lo) / 2 * (1 + margen) + 1e-9
    return (c[0] - r, c[0] + r), (c[1] - r, c[1] + r)


class Panel:
    """Un sistema dibujado en unos ejes: ramas, cuerpos, bifurcaciones y reloj."""

    def __init__(self, ax, datos: dict, cuerpos: list[int], cola_corta: float = 1.5):
        self.ax, self.d, self.cuerpos = ax, datos, cuerpos
        s, t, Q = datos["s"], datos["t"], datos["Q"]
        self.cola_corta = int(cola_corta / (t[1] - t[0]))
        ax.set_facecolor(FONDO)
        ax.set_xticks([]); ax.set_yticks([])
        for e in ax.spines.values():
            e.set_visible(False)
        xl, yl = _limites(Q, cuerpos)
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal")
        self.ramas, self.halos, self.colas, self.puntos = [], [], [], []
        for n, dp in enumerate(s["perturbaciones"]):
            col = NEON[n % len(NEON)]
            for b in range(3):
                if b + 1 in cuerpos:
                    # rama permanente con halo, como un trazo de neón
                    self.halos.append((n, b, ax.plot([], [], color=col, lw=4.5, alpha=0.10,
                                                     solid_capstyle="round")[0]))
                    self.ramas.append((n, b, ax.plot([], [], color=col, lw=1.3, alpha=0.9,
                                                     solid_capstyle="round")[0]))
                else:
                    # los demás cuerpos dejan solo una estela corta para que se vea el movimiento
                    self.colas.append((n, b, ax.plot([], [], color=col, lw=0.8, alpha=0.35)[0]))
                tam = 7 if b == 0 else 5
                self.puntos.append((n, b, ax.plot([], [], "o", color=col, ms=tam, mec="white",
                                                  mew=0.6 if n == 0 else 0, alpha=0.95,
                                                  zorder=5)[0]))
        self.marcas = ax.scatter([], [], s=90, facecolors="none", edgecolors="white",
                                 linewidths=1.2, zorder=6)
        etiquetas = [f"Δx₁ = {dp:+.0e}" if dp else "original" for dp in s["perturbaciones"]]
        por_fila = 4
        for n, e in enumerate(etiquetas):
            fila, col = divmod(n, por_fila)
            ax.text(col / por_fila, 1.065 - fila * 0.04, "● " + e, transform=ax.transAxes,
                    color=NEON[n % len(NEON)], fontsize=8, va="bottom", family="monospace")
        self.reloj = ax.text(0.98, 0.03, "", transform=ax.transAxes, color=TEXTO_2, fontsize=9,
                             ha="right", family="monospace")
        ax.set_title(s["titulo"], color=TEXTO, fontsize=12, loc="left", pad=40)

    def dibujar(self, k: int):
        t, Q = self.d["t"], self.d["Q"]
        for n, b, ln in self.ramas + self.halos:
            ln.set_data(Q[n, :k + 1, b, 0], Q[n, :k + 1, b, 1])
        i0 = max(0, k - self.cola_corta)
        for n, b, ln in self.colas:
            ln.set_data(Q[n, i0:k + 1, b, 0], Q[n, i0:k + 1, b, 1])
        for n, b, pt in self.puntos:
            pt.set_data([Q[n, k, b, 0]], [Q[n, k, b, 1]])
        vistas = [(n + 1, kb) for n, kb in enumerate(self.d["bif"]) if kb is not None and kb <= k]
        if vistas:
            self.marcas.set_offsets([Q[n, kb, self.cuerpos[0] - 1] for n, kb in vistas])
        else:
            self.marcas.set_offsets(np.empty((0, 2)))
        total = len(self.d["bif"])
        self.reloj.set_text(f"t = {t[k]:5.1f}   bifurcaciones: {len(vistas)}/{total}")


def animar(datos: list[dict], cuerpos: list[int], salida: Path, n_cuadros: int,
           mp4: bool = True) -> list[Path]:
    n = len(datos)
    fig = plt.figure(figsize=(6.4 * n, 7), dpi=90, facecolor=FONDO)
    paneles = []
    for i, dd in enumerate(datos):
        ax = fig.add_axes([0.02 + i / n, 0.04, 1 / n - 0.04, 0.78])
        paneles.append(Panel(ax, dd, cuerpos))
    fig.text(0.02, 0.96, "El árbol del caos: copias con x₁ perturbado, separándose en tiempo real",
             color=TEXTO, fontsize=13)
    n_t = len(datos[0]["t"])
    indices = np.linspace(0, n_t - 1, n_cuadros).round().astype(int)

    def cuadro(k):
        for pnl in paneles:
            # cada sistema avanza en su propio tiempo, de 0 a su t_fin
            pnl.dibujar(min(k, len(pnl.d["t"]) - 1))

    salida.parent.mkdir(parents=True, exist_ok=True)
    imgs = []
    for k in indices:
        cuadro(k)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    rutas = [Path(str(salida) + ".gif")]
    duraciones = [50] * (len(imgs) - 1) + [3000]
    imgs[0].save(rutas[0], save_all=True, append_images=imgs[1:], duration=duraciones, loop=0)
    # el último cuadro es el árbol completo: también como imagen fija en alta resolución
    fig.savefig(str(salida) + ".png", dpi=180, facecolor=FONDO)
    rutas.append(Path(str(salida) + ".png"))
    if mp4 and animation.writers.is_available("ffmpeg"):
        anim = animation.FuncAnimation(fig, cuadro, frames=indices)
        anim.save(str(salida) + ".mp4", writer=animation.FFMpegWriter(fps=20), savefig_kwargs={"facecolor": FONDO})
        rutas.append(Path(str(salida) + ".mp4"))
    elif mp4:
        log.warning("ffmpeg no está disponible: se omite el MP4")
    plt.close(fig)
    return rutas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sistemas", nargs="+", choices=list(SISTEMAS), default=["config1", "config2"])
    ap.add_argument("--cuerpos", type=int, nargs="+", choices=[1, 2, 3], default=[1],
                    help="cuerpos cuyas ramas quedan dibujadas (los demás dejan una estela corta)")
    ap.add_argument("--umbral", type=float, default=0.05,
                    help="separación a partir de la cual se marca una bifurcación")
    ap.add_argument("--cuadros", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--salida", default=str(RESULTADOS / "arbol_caos"))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    n_t = a.cuadros * 10  # malla fina: las ramas se dibujan suaves aunque haya pocos cuadros
    datos = []
    for nombre in a.sistemas:
        s = SISTEMAS[nombre]
        log.info("Simulando %s (%d copias hasta t = %g)", s["titulo"], len(s["perturbaciones"]), s["t_fin"])
        dd = preparar(s, simular_sistema(s, a.tol), n_t, a.umbral, sorted(a.cuerpos))
        for dp, kb in zip(s["perturbaciones"][1:], dd["bif"]):
            log.info("  Δx₁ = %+.0e: %s", dp, "no se separa" if kb is None
                     else f"bifurca en t = {dd['t'][kb]:.2f}")
        datos.append(dd)
    sufijo = "_".join(a.sistemas)
    for r in animar(datos, sorted(a.cuerpos), Path(a.salida) / sufijo, a.cuadros):
        log.info("salida: %s", r)


if __name__ == "__main__":
    main()
