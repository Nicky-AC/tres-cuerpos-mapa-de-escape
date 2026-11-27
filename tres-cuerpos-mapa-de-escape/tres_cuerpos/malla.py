"""Malla de referencia entera y geometría de la región de Agekian–Anosova.

Todas las coordenadas se expresan como enteros (i, j) sobre una malla fija de
paso H = 0.5 / 2^LREF:  x = i*H,  y = j*H.

- La malla es fija (no depende del nivel máximo de una corrida). Así, lo simulado
  en una prueba a profundidad 6 se reutiliza tal cual al escalar a 10.
- Los centros de celda de nivel k son esquinas de nivel k+1, así que caen en la malla
  mientras k < LREF.
- x e y son racionales diádicos: se representan exactos en punto flotante.

Celdas cuadradas: la caja [0, 0.5] x [0, 1] son dos cuadrados apilados. En el nivel k
el lado es 0.5 / 2^k y hay 2^k x 2^(k+1) celdas (ci, cj).
"""
from __future__ import annotations

import numpy as np

LREF = 24
H = 0.5 / 2 ** LREF


def lado_ref(nivel: int) -> int:
    """Lado de una celda de nivel `nivel`, en unidades de la malla de referencia."""
    return 1 << (LREF - nivel)


def lado(nivel: int) -> float:
    return 0.5 / 2 ** nivel


def dimensiones(nivel: int) -> tuple[int, int]:
    """Número de celdas (en x, en y) de la caja completa en ese nivel."""
    return 1 << nivel, 1 << (nivel + 1)


def coordenadas(i, j):
    return np.asarray(i) * H, np.asarray(j) * H


def dentro(i, j):
    """Punto evaluable: dentro de la región y fuera de los bordes x = 0 e y = 0.

    Los bordes x = 0 (triángulo isósceles, 1 y 2 simétricos) e y = 0 (colineal) son
    subespacios invariantes en los que la dinámica termina en colisión binaria
    exacta. Tienen medida cero, pero como todas las celdas de la columna izquierda
    y de la fila inferior tienen esquinas ahí, evaluarlos pondría una línea
    artificial de subdivisiones a lo largo de esos bordes e inflaría N(k).
    """
    x, y = coordenadas(i, j)
    return (x > 0) & (y > 0) & ((x + 0.5) ** 2 + y ** 2 <= 1.0)


def celda_intersecta(nivel: int, ci, cj):
    """La celda toca el interior de la región.

    El punto de la celda más cercano al centro del disco (-0.5, 0) es su esquina
    inferior izquierda, porque la celda está toda a la derecha y arriba de él.
    """
    s = lado(nivel)
    x0 = np.asarray(ci) * s
    y0 = np.asarray(cj) * s
    return (x0 + 0.5) ** 2 + y0 ** 2 < 1.0


def puntos_celdas(nivel: int, ci: np.ndarray, cj: np.ndarray) -> np.ndarray:
    """(n, 5, 2) índices enteros (i, j) de las 4 esquinas y el centro de cada celda."""
    S = lado_ref(nivel)
    i0 = np.asarray(ci, dtype=np.int64) * S
    j0 = np.asarray(cj, dtype=np.int64) * S
    di = np.array([0, S, 0, S, S // 2], dtype=np.int64)
    dj = np.array([0, 0, S, S, S // 2], dtype=np.int64)
    return np.stack([i0[:, None] + di, j0[:, None] + dj], axis=-1)


def hijos(ci: int, cj: int) -> list[tuple[int, int]]:
    return [(2 * ci, 2 * cj), (2 * ci + 1, 2 * cj), (2 * ci, 2 * cj + 1), (2 * ci + 1, 2 * cj + 1)]


def area_region() -> float:
    """Área de la región (segmento de disco): útil para estimar cuántas celdas hay."""
    u = 0.5
    return np.pi / 4 - (u * np.sqrt(1 - u * u) + np.arcsin(u)) / 2
