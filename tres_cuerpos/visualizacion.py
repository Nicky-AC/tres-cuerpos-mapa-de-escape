"""Visualización del árbol: animación por niveles, imagen final y JSON para el visor.

Uso:
    python -m tres_cuerpos.visualizacion            # todo, con los valores por defecto
    python -m tres_cuerpos.visualizacion --sin-mp4
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from . import bd, malla
from .simulacion import Parametros

log = logging.getLogger(__name__)
RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"

# Paleta (validada: los tres escapes pasan CVD con todos los pares en modo claro).
# El cuerpo k usa el mismo color en el mapa ("escapa k") y en las trayectorias.
COLOR_CUERPO = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
TENUE = "#898781"
HAIRLINE = "#e1e0d9"

# Códigos del ráster -> índice en el mapa de colores
FUERA, PENDIENTE, LINEA = -10, -20, -30
CLASES = [  # (código, etiqueta, color)
    (FUERA, "fuera de la región", SUPERFICIE),
    (PENDIENTE, "en refinamiento", HAIRLINE),
    (LINEA, "", TENUE),
    (1, "escapa cuerpo 1", COLOR_CUERPO[1]),
    (2, "escapa cuerpo 2", COLOR_CUERPO[2]),
    (3, "escapa cuerpo 3", COLOR_CUERPO[3]),
    (0, "sin resolver (t > t_max)", TINTA_2),
    (-1, "colisión / fallo", TINTA),
    (-2, "colisión / fallo", TINTA),
]
_IDX = {c: n for n, (c, _, _) in enumerate(CLASES)}
CMAP = ListedColormap([c for _, _, c in CLASES])


def _mascara_region(R: int) -> np.ndarray:
    """(ny, nx) True en los píxeles cuyo centro está en la región."""
    nx, ny = malla.dimensiones(R)
    s = malla.lado(R)
    x = (np.arange(nx) + 0.5) * s
    y = (np.arange(ny) + 0.5) * s
    X, Y = np.meshgrid(x, y)
    return (X + 0.5) ** 2 + Y ** 2 <= 1.0


def rasterizar(df, hasta: int, R: int, lineas: bool = True, cruz: bool = True) -> np.ndarray:
    """Ráster (ny, nx) de códigos a resolución de nivel R, estado del árbol en el nivel `hasta`.

    - Celdas uniformes de nivel <= hasta: color de su resultado.
    - Celdas de nivel == hasta que no son uniformes: 'en refinamiento' (si hasta es el
      último nivel del árbol, en cambio, se pintan con su resultado dominante).
    - Con `cruz`, a esas celdas se les dibuja la cruz de la subdivisión.
    Las celdas se pintan de menor a mayor nivel: las hijas tapan a la madre.
    """
    nx, ny = malla.dimensiones(R)
    img = np.full((ny, nx), FUERA, dtype=np.int16)
    ultimo = int(df["nivel"].max())
    for k in range(int(df["nivel"].min()), hasta + 1):
        d = df[df["nivel"] == k]
        if d.empty:
            continue
        cx, cy = malla.dimensiones(k)
        grueso = np.full((cy, cx), np.iinfo(np.int16).min, dtype=np.int16)
        uniforme = (d["estado"] == "uniforme").to_numpy()
        # celdas no uniformes al fondo del árbol: se pintan con su punto central
        # (muestra sin sesgo); si no hay centro evaluado, con la moda
        codigo = d["resultado_dominante"]
        if "resultado_centro" in d:
            codigo = d["resultado_centro"].where(d["estado"] != "uniforme", codigo).fillna(codigo)
        codigo = codigo.fillna(0).astype(int).to_numpy()
        if k == hasta and hasta < ultimo:
            codigo = np.where(uniforme, codigo, PENDIENTE)
        elif k < hasta:
            codigo = np.where(uniforme, codigo, PENDIENTE)  # quedan tapadas por sus hijas
        grueso[d["cj"].to_numpy(), d["ci"].to_numpy()] = codigo
        f = 1 << (R - k)
        fino = np.repeat(np.repeat(grueso, f, axis=0), f, axis=1)
        pintar = fino != np.iinfo(np.int16).min
        img[pintar] = fino[pintar]
        if k == hasta and lineas and f >= 4:
            activas = d[~uniforme]
            for ci, cj in zip(activas["ci"].to_numpy(), activas["cj"].to_numpy()):
                x0, y0 = ci * f, cj * f
                img[y0, x0:x0 + f] = LINEA
                img[y0 + f - 1, x0:x0 + f] = LINEA
                img[y0:y0 + f, x0] = LINEA
                img[y0:y0 + f, x0 + f - 1] = LINEA
                if cruz and hasta < ultimo:
                    img[y0 + f // 2, x0:x0 + f] = LINEA
                    img[y0:y0 + f, x0 + f // 2] = LINEA
    img[~_mascara_region(R)] = FUERA
    return img


def _a_indices(img: np.ndarray) -> np.ndarray:
    out = np.zeros(img.shape, dtype=np.uint8)
    for c, n in _IDX.items():
        out[img == c] = n
    return out


def _leyenda(ax, codigos_presentes, con_pendiente=True):
    vistos, parches = set(), []
    for c, etiqueta, color in CLASES:
        if not etiqueta or c == FUERA or etiqueta in vistos:
            continue
        if c == PENDIENTE and not con_pendiente:
            continue
        if c != PENDIENTE and c not in codigos_presentes:
            continue
        vistos.add(etiqueta)
        parches.append(Patch(facecolor=color, edgecolor=HAIRLINE, label=etiqueta))
    ax.legend(handles=parches, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
              fontsize=9, labelcolor=TINTA_2)


def _estilo_ejes(ax):
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("x", color=TINTA_2); ax.set_ylabel("y", color=TINTA_2)
    ax.tick_params(colors=TENUE, labelsize=8)
    for s in ax.spines.values():
        s.set_color(HAIRLINE)
    # borde circular de la región
    t = np.linspace(0, np.arccos(0.5), 200)
    ax.plot(np.cos(t) - 0.5, np.sin(t), color=TENUE, lw=0.6)


def _conteos(df):
    mixtas = df[(df["n_distintos"] >= 2)]
    return mixtas.groupby("nivel").size().to_dict()


def cuadros(df, R: int, alto_px: int = 900):
    """Genera (imagen RGB, duración ms) para cada cuadro de la animación."""
    niveles = sorted(df["nivel"].unique())
    ultimo = niveles[-1]
    N = _conteos(df)
    codigos = set(df["resultado_dominante"].dropna().astype(int))
    dpi = 100
    fig = plt.figure(figsize=(alto_px * 0.78 / dpi, alto_px / dpi), dpi=dpi, facecolor=SUPERFICIE)
    ax = fig.add_axes([0.1, 0.07, 0.48, 0.86])
    for k in niveles:
        pasos = [(False, 500), (True, 900)] if k < ultimo else [(True, 2500)]
        for clasificado, ms in pasos:
            ax.clear()
            if clasificado:
                img = rasterizar(df, k, R)
                n_uni = int(((df["nivel"] == k) & (df["estado"] == "uniforme")).sum())
                sub = f"{n_uni} uniformes · N({k}) = {N.get(k, 0)} con resultados distintos"
            else:
                # malla del nivel k recién creada, aún sin clasificar
                d = df.copy()
                d.loc[d["nivel"] == k, "estado"] = None
                img = rasterizar(d, k, R, cruz=False)
                sub = f"{int((df['nivel'] == k).sum())} celdas nuevas por evaluar"
            ax.imshow(_a_indices(img), cmap=CMAP, vmin=0, vmax=len(CLASES) - 1, origin="lower",
                      extent=(0, 0.5, 0, 1), interpolation="nearest")
            _estilo_ejes(ax)
            titulo = f"Nivel {k}" if k < ultimo else f"Nivel {k} (profundidad máxima)"
            ax.set_title(f"{titulo}\n{sub}", color=TINTA, fontsize=11, loc="left")
            _leyenda(ax, codigos, con_pendiente=k < ultimo)
            fig.canvas.draw()
            yield np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(), ms
    plt.close(fig)


def animar(df, salida: Path, R: int, mp4: bool = True) -> list[Path]:
    frames = list(cuadros(df, R))
    salida.parent.mkdir(parents=True, exist_ok=True)
    rutas = []
    gif = salida.with_suffix(".gif")
    ims = [Image.fromarray(f) for f, _ in frames]
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=[ms for _, ms in frames],
                loop=0, optimize=True)
    rutas.append(gif)
    if mp4:
        if animation.writers.is_available("ffmpeg"):
            ruta = salida.with_suffix(".mp4")
            fig = plt.figure(figsize=(frames[0][0].shape[1] / 100, frames[0][0].shape[0] / 100), dpi=100)
            ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
            im = ax.imshow(frames[0][0])
            fps = 10
            w = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
            with w.saving(fig, str(ruta), dpi=100):
                for f, ms in frames:
                    im.set_data(f)
                    for _ in range(max(1, round(ms / 1000 * fps))):
                        w.grab_frame()
            plt.close(fig)
            rutas.append(ruta)
        else:
            log.warning("ffmpeg no está disponible: se omite el MP4 (instalar con "
                        "`conda install -c conda-forge ffmpeg`)")
    return rutas


def imagen_final(df, salida: Path, R: int, dpi: int = 200) -> Path:
    """Mapa completo + profundidad de la hoja, lado a lado."""
    ultimo = int(df["nivel"].max())
    img = rasterizar(df, ultimo, R, lineas=False)
    prof = profundidad_hojas(df, R)
    codigos = set(df["resultado_dominante"].dropna().astype(int))
    primero = int(df["nivel"].min())
    fig = plt.figure(figsize=(10, 9.5), facecolor=SUPERFICIE)
    ax = fig.add_axes([0.07, 0.2, 0.36, 0.7])
    ax.imshow(_a_indices(img), cmap=CMAP, vmin=0, vmax=len(CLASES) - 1, origin="lower",
              extent=(0, 0.5, 0, 1), interpolation="nearest")
    _estilo_ejes(ax)
    ax.set_title("Resultado", color=TINTA, loc="left", fontsize=11)
    _leyenda(ax, codigos, con_pendiente=False)
    ax.get_legend().set_bbox_to_anchor((0.0, -0.08))
    ax.get_legend()._loc = 2  # arriba a la izquierda del ancla, bajo el mapa
    ax2 = fig.add_axes([0.53, 0.2, 0.36, 0.7])
    # rampa ordinal de un solo tono: un paso por nivel, de claro (poco refinado) a oscuro
    rampa = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#184f95", "#104281", "#0d366b"]
    n = ultimo - primero + 1
    pasos = [rampa[round(t)] for t in np.linspace(0, len(rampa) - 1, n)]
    niv = np.ma.masked_less(prof, 0)
    im = ax2.imshow(niv, cmap=ListedColormap(pasos), origin="lower", extent=(0, 0.5, 0, 1),
                    interpolation="nearest", vmin=primero - 0.5, vmax=ultimo + 0.5)
    _estilo_ejes(ax2)
    ax2.set_title("Nivel de la hoja", color=TINTA, loc="left", fontsize=11)
    cax = fig.add_axes([0.91, 0.35, 0.015, 0.4])
    cb = fig.colorbar(im, cax=cax, ticks=range(primero, ultimo + 1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TENUE, labelsize=8)
    fig.text(0.07, 0.96, f"Mapa de escapes por refinamiento adaptativo (profundidad máxima {ultimo})",
             color=TINTA, fontsize=12)
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=dpi, facecolor=SUPERFICIE, bbox_inches="tight")
    plt.close(fig)
    # además, el mapa solo a un píxel por celda del nivel máximo (sin ejes)
    Image.fromarray(_rgb(img)[::-1]).save(salida.with_name(salida.stem + "_pixeles.png"))
    return salida


def _rgb(img: np.ndarray) -> np.ndarray:
    tabla = (np.array([matplotlib.colors.to_rgb(c) for _, _, c in CLASES]) * 255).astype(np.uint8)
    return tabla[_a_indices(img)]


def profundidad_hojas(df, R: int) -> np.ndarray:
    """(ny, nx) nivel de la hoja que cubre cada píxel; -1 fuera de la región."""
    nx, ny = malla.dimensiones(R)
    out = np.full((ny, nx), -1, dtype=np.int16)
    hojas = df[df["estado"] != "subdividida"]
    for k, d in hojas.groupby("nivel"):
        f = 1 << (R - int(k))
        for ci, cj in zip(d["ci"].to_numpy(), d["cj"].to_numpy()):
            out[cj * f:(cj + 1) * f, ci * f:(ci + 1) * f] = k
    out[~_mascara_region(R)] = -1
    return out


ESTADOS = {"uniforme": 0, "subdividida": 1, "maxima_profundidad": 2}


def _entero(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)


def exportar_json(df, salida: Path, masas, config: str) -> list[Path]:
    """Árbol compacto para el visor HTML: JSON y el mismo contenido como .js.

    El .js (window.ARBOL = ...) permite abrir el visor con doble clic: los
    navegadores bloquean fetch() de archivos locales, pero no <script src>.
    """
    d = df.dropna(subset=["estado"])
    datos = {
        "nivel_inicial": int(d["nivel"].min()),
        "nivel_max": int(d["nivel"].max()),
        "masas": list(masas),
        "config": config,
        "estados": list(ESTADOS),
        "columnas": ["nivel", "ci", "cj", "estado", "resultado", "n_distintos", "id",
                     "parent_id", "centro"],
        "celdas": [[int(r.nivel), int(r.ci), int(r.cj), ESTADOS[r.estado], _entero(r.resultado_dominante),
                    int(r.n_distintos), int(r.id), _entero(r.parent_id),
                    _entero(getattr(r, "resultado_centro", np.nan))]
                   for r in d.itertuples()],
    }
    salida.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(datos, separators=(",", ":"))
    salida.with_suffix(".json").write_text(texto, encoding="utf-8")
    salida.with_suffix(".js").write_text("window.ARBOL = " + texto + ";\n", encoding="utf-8")
    return [salida.with_suffix(".json"), salida.with_suffix(".js")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masas", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    ap.add_argument("--t-max", type=float, default=Parametros.t_max)
    ap.add_argument("--tol", type=float, default=Parametros.tol)
    ap.add_argument("--bd", default=str(bd.RUTA_POR_DEFECTO))
    ap.add_argument("--salida", default=str(RESULTADOS))
    ap.add_argument("--resolucion", type=int, default=None,
                    help="nivel de resolución del ráster (por defecto max(nivel_max, 9))")
    ap.add_argument("--sin-mp4", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = Parametros(t_max=a.t_max, tol=a.tol).clave()
    conn = bd.conectar(a.bd)
    df = bd.leer_celdas(conn, tuple(a.masas), config)
    if df.empty:
        raise SystemExit("No hay celdas para esas masas/configuración: corre primero el refinamiento.")
    df = bd.agregar_resultado_centro(conn, df, tuple(a.masas), config)
    conn.close()
    ultimo = int(df["nivel"].max())
    R = a.resolucion or max(ultimo, 9)
    out = Path(a.salida)
    for r in animar(df, out / "crecimiento", R, mp4=not a.sin_mp4):
        log.info("animación: %s", r)
    log.info("imagen final: %s", imagen_final(df, out / "mapa_final.png", max(R, ultimo)))
    for r in exportar_json(df, out / "arbol", tuple(a.masas), config):
        log.info("árbol exportado: %s", r)
    visor = out / "visor.html"
    shutil.copyfile(Path(__file__).with_name("visor.html"), visor)
    log.info("visor interactivo (abrir con doble clic): %s", visor)


if __name__ == "__main__":
    main()
