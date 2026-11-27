"""Base de datos SQLite: caché de simulaciones y árbol de celdas.

Clave de una simulación: (m1, m2, m3, config, i_malla, j_malla). `config` es la
clave de los parámetros numéricos (Parametros.clave()), para que un cambio de
t_max o de tolerancia no mezcle resultados.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

RUTA_POR_DEFECTO = Path(__file__).resolve().parent.parent / "datos" / "tres_cuerpos.sqlite"

ESQUEMA = """
CREATE TABLE IF NOT EXISTS simulaciones (
    id              INTEGER PRIMARY KEY,
    x               REAL NOT NULL,
    y               REAL NOT NULL,
    m1              REAL NOT NULL,
    m2              REAL NOT NULL,
    m3              REAL NOT NULL,
    config          TEXT NOT NULL,
    resultado       INTEGER NOT NULL,   -- 1,2,3 cuerpo que escapa; 0 sin resolver; -1 colisión; -2 fallo
    t_escape        REAL,               -- NULL si no escapa
    t_final         REAL,
    error_energia   REAL,
    r_min           REAL,
    pasos           INTEGER,
    segundos        REAL,
    origen          TEXT,               -- 'arbol', 'incertidumbre', 'validacion'
    creado          TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS celdas (
    id                  INTEGER PRIMARY KEY,
    parent_id           INTEGER REFERENCES celdas(id),
    nivel               INTEGER NOT NULL,
    x_min               REAL NOT NULL,
    y_min               REAL NOT NULL,
    tamano              REAL NOT NULL,
    estado              TEXT CHECK (estado IN ('uniforme', 'subdividida', 'maxima_profundidad')),
                                        -- NULL = pendiente de clasificar
    resultado_dominante INTEGER,
    m1                  REAL NOT NULL,
    m2                  REAL NOT NULL,
    m3                  REAL NOT NULL,
    config              TEXT NOT NULL,
    ci                  INTEGER NOT NULL,   -- índice de la celda en su nivel: x_min = ci * tamano
    cj                  INTEGER NOT NULL,
    n_puntos            INTEGER,            -- puntos evaluados (dentro de la región)
    n_distintos         INTEGER             -- resultados distintos entre ellos
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_celdas ON celdas(m1, m2, m3, config, nivel, ci, cj);
CREATE INDEX IF NOT EXISTS ix_celdas_estado ON celdas(m1, m2, m3, config, nivel, estado);
"""

COLUMNAS_NUEVAS_SIM = {"i_malla": "INTEGER", "j_malla": "INTEGER", "nivel_creacion": "INTEGER"}


def conectar(ruta: str | Path = RUTA_POR_DEFECTO) -> sqlite3.Connection:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ruta, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    migrar(conn)
    return conn


def migrar(conn: sqlite3.Connection) -> None:
    """Crea las tablas y agrega a `simulaciones` las columnas de malla si faltan."""
    conn.executescript(ESQUEMA)
    existentes = {r[1] for r in conn.execute("PRAGMA table_info(simulaciones)")}
    for col, tipo in COLUMNAS_NUEVAS_SIM.items():
        if col not in existentes:
            conn.execute(f"ALTER TABLE simulaciones ADD COLUMN {col} {tipo}")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_sim_malla "
                 "ON simulaciones(m1, m2, m3, config, i_malla, j_malla)")
    conn.commit()


def buscar_simulados(conn, masas, config: str, ij: np.ndarray) -> dict[tuple[int, int], int]:
    """Resultados ya guardados para los puntos ij (n, 2). Devuelve {(i, j): resultado}."""
    if len(ij) == 0:
        return {}
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS tmp_ij "
                 "(i INTEGER, j INTEGER, PRIMARY KEY (i, j)) WITHOUT ROWID")
    conn.execute("DELETE FROM tmp_ij")
    conn.executemany("INSERT OR IGNORE INTO tmp_ij VALUES (?, ?)", ij.tolist())
    # CROSS JOIN fija el orden: se recorre tmp_ij y cada punto se busca en el índice
    # único de simulaciones (sin esto SQLite puede elegir el orden inverso)
    filas = conn.execute(
        "SELECT s.i_malla, s.j_malla, s.resultado FROM tmp_ij t CROSS JOIN simulaciones s "
        "ON s.i_malla = t.i AND s.j_malla = t.j "
        "AND s.m1 = ? AND s.m2 = ? AND s.m3 = ? AND s.config = ?",
        (*masas, config)).fetchall()
    conn.execute("DELETE FROM tmp_ij")
    return {(i, j): r for i, j, r in filas}


def guardar_simulaciones(conn, filas: list[dict]) -> None:
    conn.executemany(
        "INSERT OR IGNORE INTO simulaciones (x, y, m1, m2, m3, config, resultado, t_escape, "
        "t_final, error_energia, r_min, pasos, segundos, origen, i_malla, j_malla, nivel_creacion) "
        "VALUES (:x, :y, :m1, :m2, :m3, :config, :resultado, :t_escape, :t_final, "
        ":error_energia, :r_min, :pasos, :segundos, :origen, :i_malla, :j_malla, :nivel_creacion)",
        filas)


def leer_celdas(conn, masas, config: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM celdas WHERE m1 = ? AND m2 = ? AND m3 = ? AND config = ? ORDER BY nivel, id",
        conn, params=(*masas, config))


def agregar_resultado_centro(conn, df: pd.DataFrame, masas, config: str) -> pd.DataFrame:
    """Añade 'resultado_centro': el resultado simulado en el centro de cada celda.

    Para pintar celdas no uniformes es mejor que la moda de sus 5 puntos: las
    esquinas se comparten entre vecinas, así que la moda suaviza el mapa y fabrica
    regiones aparentemente uniformes donde no las hay.
    """
    from . import malla
    S = np.array([malla.lado_ref(int(k)) for k in df["nivel"]], dtype=np.int64)
    ic = df["ci"].to_numpy(np.int64) * S + S // 2
    jc = df["cj"].to_numpy(np.int64) * S + S // 2
    res = buscar_simulados(conn, masas, config, np.stack([ic, jc], axis=1))
    df = df.copy()
    df["resultado_centro"] = [res.get((int(i), int(j)), np.nan) for i, j in zip(ic, jc)]
    return df


def leer_simulaciones(conn, masas, config: str, origen: str | None = None) -> pd.DataFrame:
    sql = "SELECT * FROM simulaciones WHERE m1 = ? AND m2 = ? AND m3 = ? AND config = ?"
    params: tuple = (*masas, config)
    if origen:
        sql += " AND origen = ?"
        params += (origen,)
    return pd.read_sql_query(sql, conn, params=params)
