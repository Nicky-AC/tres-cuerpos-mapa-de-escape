"""Simulación del problema plano de tres cuerpos en caída libre.

Configuración de Agekian–Anosova (G = 1): el cuerpo 1 parte de (-0.5, 0), el 2 de
(0.5, 0) y el 3 de (x, y), los tres en reposo. La región
x en [0, 0.5], y >= 0, (x + 0.5)^2 + y^2 <= 1 recorre todas las formas de triángulo
salvo semejanza.

Integrador: regularización algorítmica en cadena (AR-CHAIN, Mikkola & Tanikawa 1999;
Mikkola & Aarseth 1993).
- Coordenadas de cadena: el estado son los vectores relativos de los dos pares más
  cercanos, no las posiciones absolutas. Así la separación de un par en encuentro
  cercano conserva precisión relativa completa (con posiciones absolutas ~1, una
  separación de 1e-6 pierde seis cifras al restar).
- Leapfrog del Hamiltoniano logarítmico en tiempo ficticio s (dt/ds = 1/U): reproduce
  la órbita de Kepler incluso en encuentros casi de colisión.
- Extrapolación de Gragg–Bulirsch–Stoer en h^2 sobre ese leapfrog para alcanzar la
  tolerancia pedida.
Todo compilado con numba.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

# Códigos de resultado
SIN_RESOLVER = 0   # no hubo escape antes de t_max
COLISION = -1      # dos cuerpos a menos de r_colision
FALLO = -2         # se agotó max_pasos o el paso colapsó
NOMBRES_RESULTADO = {
    1: "escapa cuerpo 1",
    2: "escapa cuerpo 2",
    3: "escapa cuerpo 3",
    SIN_RESOLVER: "sin resolver",
    COLISION: "colisión",
    FALLO: "fallo numérico",
}


@dataclass(frozen=True)
class Parametros:
    t_max: float = 200.0
    tol: float = 1e-11
    r_escape: float = 5.0
    r_colision: float = 1e-12
    max_pasos: int = 2_000_000

    def clave(self) -> str:
        """Identifica la configuración numérica; forma parte de la clave de caché."""
        return (f"archain;tmax={self.t_max:g};tol={self.tol:g};resc={self.r_escape:g};"
                f"rcol={self.r_colision:g};maxp={self.max_pasos}")


# ----------------------------------------------------------------------------
# Núcleo numérico (numba)
# ----------------------------------------------------------------------------
# Estado de cadena y (9) para el orden o = (c0, c1, c2):
#   A = q[c1] - q[c0]  -> y[0:2]      WA = dA/dt -> y[4:6]
#   B = q[c2] - q[c1]  -> y[2:4]      WB = dB/dt -> y[6:8]
#   t                  -> y[8]
# El par (c0, c2) = A + B es siempre el más separado. El centro de masas está en
# reposo (caída libre), así que las posiciones absolutas se reconstruyen con él.

@njit(cache=True)
def _fuerzas(y, m, o, dW):
    """dW/dt en dW[0:4]; devuelve (U, distancia mínima entre pares)."""
    m0 = m[o[0]]; m1 = m[o[1]]; m2 = m[o[2]]
    ax = y[0]; ay = y[1]; bx = y[2]; by = y[3]
    cx = ax + bx; cy = ay + by
    r01 = math.sqrt(ax * ax + ay * ay)
    r12 = math.sqrt(bx * bx + by * by)
    r02 = math.sqrt(cx * cx + cy * cy)
    f01 = 1.0 / (r01 * r01 * r01)
    f12 = 1.0 / (r12 * r12 * r12)
    f02 = 1.0 / (r02 * r02 * r02)
    a0x = m1 * ax * f01 + m2 * cx * f02
    a0y = m1 * ay * f01 + m2 * cy * f02
    a1x = -m0 * ax * f01 + m2 * bx * f12
    a1y = -m0 * ay * f01 + m2 * by * f12
    a2x = -m0 * cx * f02 - m1 * bx * f12
    a2y = -m0 * cy * f02 - m1 * by * f12
    dW[0] = a1x - a0x; dW[1] = a1y - a0y
    dW[2] = a2x - a1x; dW[3] = a2y - a1y
    U = m0 * m1 / r01 + m1 * m2 / r12 + m0 * m2 / r02
    return U, min(r01, min(r12, r02))


@njit(cache=True)
def _cinetica(y, m, o):
    m0 = m[o[0]]; m1 = m[o[1]]; m2 = m[o[2]]
    M = m0 + m1 + m2
    v0x = -(m1 * y[4] + m2 * (y[4] + y[6])) / M
    v0y = -(m1 * y[5] + m2 * (y[5] + y[7])) / M
    v1x = v0x + y[4]; v1y = v0y + y[5]
    v2x = v1x + y[6]; v2y = v1y + y[7]
    return 0.5 * (m0 * (v0x * v0x + v0y * v0y) + m1 * (v1x * v1x + v1y * v1y)
                  + m2 * (v2x * v2x + v2y * v2y))


@njit(cache=True)
def _energia(y, m, o):
    m0 = m[o[0]]; m1 = m[o[1]]; m2 = m[o[2]]
    r01 = math.hypot(y[0], y[1])
    r12 = math.hypot(y[2], y[3])
    r02 = math.hypot(y[0] + y[2], y[1] + y[3])
    return _cinetica(y, m, o) - (m0 * m1 / r01 + m1 * m2 / r12 + m0 * m2 / r02)


@njit(cache=True)
def _a_absoluto(y, m, o, rcm, qv):
    """Cadena -> posiciones y velocidades absolutas qv[0:6], qv[6:12] por cuerpo."""
    m1 = m[o[1]]; m2 = m[o[2]]
    M = m[0] + m[1] + m[2]
    for d in range(2):
        q0 = rcm[d] - (m1 * y[d] + m2 * (y[d] + y[2 + d])) / M
        v0 = -(m1 * y[4 + d] + m2 * (y[4 + d] + y[6 + d])) / M
        qv[2 * o[0] + d] = q0
        qv[2 * o[1] + d] = q0 + y[d]
        qv[2 * o[2] + d] = q0 + y[d] + y[2 + d]
        qv[6 + 2 * o[0] + d] = v0
        qv[6 + 2 * o[1] + d] = v0 + y[4 + d]
        qv[6 + 2 * o[2] + d] = v0 + y[4 + d] + y[6 + d]


@njit(cache=True)
def _reencadenar(y, o):
    """Si el par (c0, c2) dejó de ser el más separado, reordena la cadena.

    La cadena nueva se arma con sumas y cambios de signo de A y B, sin pasar por
    coordenadas absolutas, para no perder la precisión del par cercano.
    """
    r01 = math.hypot(y[0], y[1])
    r12 = math.hypot(y[2], y[3])
    r02 = math.hypot(y[0] + y[2], y[1] + y[3])
    if r01 > r02 and r01 >= r12:
        # el más separado es (c0, c1): nueva cadena (c0, c2, c1)
        for d in range(2):
            a = y[d]; b = y[2 + d]; wa = y[4 + d]; wb = y[6 + d]
            y[d] = a + b; y[2 + d] = -b; y[4 + d] = wa + wb; y[6 + d] = -wb
        c = o[1]; o[1] = o[2]; o[2] = c
    elif r12 > r02 and r12 > r01:
        # el más separado es (c1, c2): nueva cadena (c1, c0, c2)
        for d in range(2):
            a = y[d]; b = y[2 + d]; wa = y[4 + d]; wb = y[6 + d]
            y[d] = -a; y[2 + d] = a + b; y[4 + d] = -wa; y[6 + d] = wa + wb
        c = o[0]; o[0] = o[1]; o[1] = c


@njit(cache=True)
def _escape(qv, m, r_esc):
    """Cuerpo (1..3) que escapa, o 0 (qv: posiciones y velocidades absolutas).

    El cuerpo k escapa si, respecto al centro de masas del par restante:
    está a más de r_esc y de 3 veces la separación del par, se aleja, su energía
    de dos cuerpos (par tratado como masa puntual) es positiva y el par está ligado.
    """
    for k in range(3):
        i = (k + 1) % 3
        j = (k + 2) % 3
        Mb = m[i] + m[j]
        rx = qv[2 * k] - (m[i] * qv[2 * i] + m[j] * qv[2 * j]) / Mb
        ry = qv[2 * k + 1] - (m[i] * qv[2 * i + 1] + m[j] * qv[2 * j + 1]) / Mb
        r = math.hypot(rx, ry)
        if r < r_esc:
            continue
        bx = qv[2 * i] - qv[2 * j]
        by = qv[2 * i + 1] - qv[2 * j + 1]
        rb = math.hypot(bx, by)
        if r < 3.0 * rb:
            continue
        vx = qv[6 + 2 * k] - (m[i] * qv[6 + 2 * i] + m[j] * qv[6 + 2 * j]) / Mb
        vy = qv[6 + 2 * k + 1] - (m[i] * qv[6 + 2 * i + 1] + m[j] * qv[6 + 2 * j + 1]) / Mb
        if rx * vx + ry * vy <= 0.0:
            continue
        mu = m[k] * Mb / (m[k] + Mb)
        if 0.5 * mu * (vx * vx + vy * vy) - m[k] * Mb / r <= 0.0:
            continue
        bvx = qv[6 + 2 * i] - qv[6 + 2 * j]
        bvy = qv[6 + 2 * i + 1] - qv[6 + 2 * j + 1]
        mub = m[i] * m[j] / Mb
        if 0.5 * mub * (bvx * bvx + bvy * bvy) - m[i] * m[j] / rb >= 0.0:
            continue
        return k + 1
    return 0


@njit(cache=True)
def _leapfrog(y0, m, o, Be, H, n, out, dW):
    """n subpasos DKD del leapfrog logarítmico sobre un paso H en tiempo ficticio.

    Deriva: dt = h/(T + Be), posiciones += W dt.   Golpe: dt = h/U, W += dW dt.
    Devuelve la distancia mínima vista en los subpasos.
    """
    h = H / n
    for k in range(9):
        out[k] = y0[k]
    dt = 0.5 * h / (_cinetica(out, m, o) + Be)
    for k in range(4):
        out[k] += dt * out[4 + k]
    out[8] += dt
    rmin = 1e300
    for s in range(n):
        U, r = _fuerzas(out, m, o, dW)
        if r < rmin:
            rmin = r
        dt = h / U
        for k in range(4):
            out[4 + k] += dt * dW[k]
        f = 0.5 if s == n - 1 else 1.0
        dt = f * h / (_cinetica(out, m, o) + Be)
        for k in range(4):
            out[k] += dt * out[4 + k]
        out[8] += dt
    return rmin


KMAX = 8  # niveles de extrapolación; secuencia de subpasos 2, 4, ..., 16


@njit(cache=True)
def _norma2(y, i):
    return math.hypot(y[i], y[i + 1])


@njit(cache=True)
def _paso_gbs(y, m, o, Be, H, tol, ynew, filas, fila_prev, dW):
    """Un paso GBS. Devuelve (nivel k en que convergió o -1, error escalado, rmin).

    El error se escala por vector (tol * |A|, tol * |WA|, ...): precisión relativa
    en cada separación, que es lo que importa en un encuentro cercano.
    """
    err = 1e300
    rmin = 1e300
    for k in range(KMAX):
        nk = 2 * (k + 1)
        rmin = _leapfrog(y, m, o, Be, H, nk, filas[0], dW)
        # Neville: filas[j] = T[k, j]; fila_prev[j] = T[k-1, j]
        for j in range(1, k + 1):
            ratio = (nk / (2.0 * (k + 1 - j))) ** 2
            for c in range(9):
                filas[j, c] = filas[j - 1, c] + (filas[j - 1, c] - fila_prev[j - 1, c]) / (ratio - 1.0)
        if k >= 2:
            e = 0.0
            for g in range(4):
                i = 2 * g
                sc = tol * (max(_norma2(y, i), _norma2(filas[k], i)) + 1e-300)
                for c in range(i, i + 2):
                    d = (filas[k, c] - fila_prev[k - 1, c]) / sc
                    e += d * d
            sc = tol * max(1.0, abs(filas[k, 8]))
            d = (filas[k, 8] - fila_prev[k - 1, 8]) / sc
            e += d * d
            err = math.sqrt(e / 9.0)
            if err <= 1.0:
                for c in range(9):
                    ynew[c] = filas[k, c]
                return k, err, rmin
        for j in range(k + 1):
            for c in range(9):
                fila_prev[j, c] = filas[j, c]
    return -1, err, rmin


@njit(cache=True)
def _integrar(q0, v0, m, t_max, tol, r_esc, r_col, max_pasos, t_extra, dt_max, buf):
    """Integra hasta escape, colisión, t_max o fallo.

    q0, v0: posiciones y velocidades absolutas iniciales (6,) con v0 = 0.
    t_extra > 0: sigue integrando t_extra unidades tras el escape (para animar).
    dt_max: limita el paso físico (para trayectorias densas); inf para clasificar.
    Si buf tiene más de una fila, guarda cada paso aceptado (t, q[0:6], v[0:6]).

    Devuelve (resultado, t_escape, t_final, error_energia, r_min, pasos, n_guardados).
    """
    M = m[0] + m[1] + m[2]
    rcm = np.zeros(2)
    for i in range(3):
        rcm[0] += m[i] * q0[2 * i] / M
        rcm[1] += m[i] * q0[2 * i + 1] / M
    # cadena inicial: se excluye el par más separado
    o = np.array([0, 1, 2])
    y = np.zeros(9)
    for d in range(2):
        y[d] = q0[2 + d] - q0[d]
        y[2 + d] = q0[4 + d] - q0[2 + d]
        y[4 + d] = v0[2 + d] - v0[d]
        y[6 + d] = v0[4 + d] - v0[2 + d]
    _reencadenar(y, o)
    _reencadenar(y, o)

    ynew = np.empty(9)
    filas = np.empty((KMAX, 9))
    fila_prev = np.empty((KMAX, 9))
    dW = np.empty(4)
    qv = np.empty(12)
    E0 = _energia(y, m, o)
    Be = -E0  # caída libre: E0 < 0, así que T + Be > 0 siempre
    U0, rmin_global = _fuerzas(y, m, o, dW)
    registrar = buf.shape[0] > 1
    ng = 0
    if registrar:
        _a_absoluto(y, m, o, rcm, qv)
        buf[0, 0] = y[8]
        buf[0, 1:13] = qv
        ng = 1
    if rmin_global < r_col:
        return COLISION, np.nan, y[8], 0.0, rmin_global, 0, ng

    H = 0.05 * U0  # paso inicial en s (dt ~ 0.05)
    resultado = SIN_RESOLVER
    t_escape = np.nan
    t_fin = t_max
    pasos = 0
    while True:
        if pasos >= max_pasos or H < 1e-14:
            if resultado <= 0:
                resultado = FALLO
            break
        pasos += 1
        if dt_max < np.inf:
            Hlim = dt_max * (_cinetica(y, m, o) + Be)
            if H > Hlim:
                H = Hlim
        k, err, rmin = _paso_gbs(y, m, o, Be, H, tol, ynew, filas, fila_prev, dW)
        if k < 0:
            H *= 0.3
            continue
        for c in range(9):
            y[c] = ynew[c]
        _reencadenar(y, o)
        if rmin < rmin_global:
            rmin_global = rmin
        _a_absoluto(y, m, o, rcm, qv)
        if registrar and ng < buf.shape[0]:
            buf[ng, 0] = y[8]
            buf[ng, 1:13] = qv
            ng += 1
        # controlador: T[k-1,k-1] tiene orden 2k; se apunta a converger en k ~ 4-5
        fac = 0.94 * (0.65 / max(err, 1e-10)) ** (1.0 / (2 * k + 1))
        if k >= 6:
            fac = min(fac, 0.9)
        elif k <= 3:
            fac = max(fac, 1.3)
        H *= min(4.0, max(0.25, fac))

        if rmin < r_col:
            if resultado <= 0:
                resultado = COLISION
            break
        if resultado > 0:
            if y[8] >= t_fin:
                break
            continue
        if y[8] >= t_max:
            break
        c = _escape(qv, m, r_esc)
        if c > 0:
            resultado = c
            t_escape = y[8]
            t_fin = min(y[8] + t_extra, t_max)
            if t_extra <= 0.0:
                break
    err_E = abs((_energia(y, m, o) - E0) / E0)
    return resultado, t_escape, y[8], err_E, rmin_global, pasos, ng


# ----------------------------------------------------------------------------
# API de Python
# ----------------------------------------------------------------------------

def posiciones_iniciales(x: float, y: float) -> np.ndarray:
    return np.array([-0.5, 0.0, 0.5, 0.0, x, y])


_BUF_VACIO = np.zeros((1, 13))
_V0 = np.zeros(6)


def _empaquetar(r) -> dict:
    return {
        "resultado": int(r[0]),
        "t_escape": None if math.isnan(r[1]) else float(r[1]),
        "t_final": float(r[2]),
        "error_energia": float(r[3]),
        "r_min": float(r[4]),
        "pasos": int(r[5]),
    }


def simular(x: float, y: float, masas=(1.0, 1.0, 1.0), p: Parametros = Parametros()) -> dict:
    """Simula un punto (x, y) y devuelve el resultado sin guardar la trayectoria."""
    m = np.asarray(masas, dtype=float)
    r = _integrar(posiciones_iniciales(x, y), _V0, m, p.t_max, p.tol, p.r_escape,
                  p.r_colision, p.max_pasos, 0.0, np.inf, _BUF_VACIO)
    return _empaquetar(r)


def simular_trayectoria(x: float, y: float, masas=(1.0, 1.0, 1.0),
                        p: Parametros = Parametros(), t_extra: float = 5.0,
                        dt_max: float = 0.01, capacidad: int = 2_000_000) -> dict:
    """Como `simular`, pero guarda un estado cada paso (paso físico <= dt_max).

    Devuelve además 't' (n,), 'q' (n, 3, 2) posiciones y 'v' (n, 3, 2) velocidades.
    Tras un escape sigue `t_extra` unidades de tiempo para que se vea la salida.
    """
    return simular_trayectoria_q0(posiciones_iniciales(x, y), masas, p, t_extra, dt_max, capacidad)


def simular_trayectoria_q0(q0, masas=(1.0, 1.0, 1.0), p: Parametros = Parametros(),
                           t_extra: float = 5.0, dt_max: float = 0.01,
                           capacidad: int = 2_000_000) -> dict:
    """Trayectoria desde posiciones arbitrarias q0 (x1, y1, x2, y2, x3, y3), en reposo.

    Con t_extra = inf integra hasta p.t_max aunque haya escape (horizonte fijo).
    """
    m = np.asarray(masas, dtype=float)
    buf = np.empty((capacidad, 13))
    r = _integrar(np.asarray(q0, dtype=float), _V0, m, p.t_max, p.tol, p.r_escape,
                  p.r_colision, p.max_pasos, t_extra, dt_max, buf)
    ng = int(r[6])
    datos = buf[:ng]
    out = _empaquetar(r)
    out.update({
        "truncada": ng == capacidad,
        "t": datos[:, 0].copy(),
        "q": datos[:, 1:7].reshape(-1, 3, 2).copy(),
        "v": datos[:, 7:13].reshape(-1, 3, 2).copy(),
        "masas": m,
    })
    return out


def aceleraciones(q: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Aceleraciones físicas para posiciones q (..., 3, 2)."""
    a = np.zeros_like(q)
    for i in range(3):
        for j in range(3):
            if i != j:
                d = q[..., j, :] - q[..., i, :]
                r3 = np.sum(d * d, axis=-1, keepdims=True) ** 1.5
                a[..., i, :] += m[j] * d / r3
    return a
