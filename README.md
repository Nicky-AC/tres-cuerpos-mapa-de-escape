# Tres cuerpos en caída libre: mapa de escapes por refinamiento adaptativo

**EN:** A map of which body escapes in the planar free-fall three-body problem, over the
Agekian–Anosova region. It is built level by level with an adaptive quadtree, using a
regularized integrator (AR-CHAIN with Gragg–Bulirsch–Stoer extrapolation), a SQLite cache
that makes the refinement resumable, and three independent estimates of the fractal
dimension of the basin boundary (D ≈ 1.9). The sensitivity found is genuine chaos, not
numerical error.

**ES:** Mapa de qué cuerpo escapa en el problema plano de tres cuerpos en caída libre,
sobre la región de Agekian–Anosova, construido nivel por nivel con un árbol cuaternario
(quadtree), más análisis de dimensión fractal, trayectorias divergentes y un dataset para
modelos de predicción.

![Crecimiento del mapa](resultados/crecimiento.gif)

![Mapa final](resultados/mapa_final.png)

## Instalación

Sirve cualquier entorno de Python 3 con estos paquetes: `numpy`, `numba`, `matplotlib`,
`pandas`, `pillow` y `pyarrow` (están en `requirements.txt`).

Con conda:

```bash
conda create -n ciencia_datos python=3.12 numpy numba matplotlib pandas pillow pyarrow
conda activate ciencia_datos
```

O con `pip`, dentro de un entorno virtual:

```bash
pip install -r requirements.txt
```

El MP4 necesita `ffmpeg`; sin él se generan solo los GIF. Todos los comandos se corren
desde esta carpeta.

Prueba rápida (menos de un segundo): `python -m tres_cuerpos.refinamiento --nivel-max 3`.
Con niveles bajos, la dimensión fractal puede salir con `± nan` porque hay pocos niveles
para ajustar la pendiente; con `--nivel-max 6` da los valores de la tabla de resultados.

## Uso

| Paso | Comando | Salida |
|---|---|---|
| Construir el árbol | `python -m tres_cuerpos.refinamiento --nivel-max 6` | `datos/tres_cuerpos.sqlite` |
| Animación, mapa final, JSON y visor | `python -m tres_cuerpos.visualizacion` | `resultados/crecimiento.gif`, `mapa_final.png`, `arbol.json`, `visor.html` |
| Dimensión fractal | `python -m tres_cuerpos.fractal` | `resultados/dimension_fractal.png` y `.json` |
| Validación contra malla uniforme | `python -m tres_cuerpos.validacion --nivel 6` | `resultados/validacion_nivel6.json` |
| Trayectorias divergentes | `python -m tres_cuerpos.divergencia --x 0.2 --y 0.5` (o `--celda ID`) | `resultados/divergencia/` |
| Dataset | `python -m tres_cuerpos.exportar` (o `--formato csv`) | `resultados/dataset_escapes.parquet` |
| Árbol del caos animado | `python -m tres_cuerpos.arbol_caos` (o `--sistemas pitagorico`, `--cuerpos 1 2 3`) | `resultados/arbol_caos/` |

`arbol_caos` usa el estilo de los scripts originales (fondo negro, un color neón por
perturbación de x₁), pero animado. Los cuerpos se mueven y la rama del cuerpo 1 de cada
copia queda dibujada. Un anillo blanco marca el punto donde esa copia se separa de la
original más que `--umbral` (0.05). Por defecto pone las dos configuraciones de los
scripts lado a lado; `pitagorico` es el problema de Burrau real, con masas 3, 4 y 5.
En esta vista no hay corte por colisión. En la configuración 1, los cuerpos 1 y 3 parten
alineados en x = 1 y pasan a ~1e-12 uno del otro en t ≈ 4.1. La regularización atraviesa
ese encuentro con error de energía ~1e-10, mientras que el corte detenía esas copias.

Todos aceptan `--masas m1 m2 m3`, `--t-max`, `--tol` y `--bd`. Cada combinación de masas
y parámetros numéricos es un árbol y una caché aparte en la misma base.

El refinamiento es **reanudable**: si se interrumpe, se vuelve a lanzar el mismo comando
y sigue donde iba. Para escalar, se relanza con un `--nivel-max` mayor: reabre las celdas
de profundidad máxima y reutiliza todo lo ya simulado.

El visor (`resultados/visor.html`) se abre con doble clic: carga `arbol.js`, que está a su
lado, y también puede abrir cualquier `arbol.json` con el botón "Otro árbol".

## Módulos

- `simulacion.py`: integrador y criterio de escape.
- `malla.py`: malla entera de referencia y geometría de la región.
- `bd.py`: esquema SQLite y caché.
- `paralelo.py`: simulación en paralelo con caché.
- `refinamiento.py`: el quadtree.
- `visualizacion.py`, `visor.html`: gráficos y visor.
- `fractal.py`, `validacion.py`, `divergencia.py`, `exportar.py`, `arbol.py`: análisis.

## Decisiones

**Integrador: regularización algorítmica en cadena (AR-CHAIN) con extrapolación GBS.**
Un Runge–Kutta adaptativo en coordenadas absolutas dio errores de energía de hasta 1e-3 y
16 % de "colisiones" falsas. En caída libre los encuentros cercanos son constantes, y con
posiciones del orden de 1 una separación de 1e-6 pierde seis cifras al restar. La cadena
integra los vectores relativos de los dos pares más cercanos (precisión relativa en cada
separación). El leapfrog logarítmico (dt/ds = 1/U) atraviesa los encuentros sin
singularidad y la extrapolación de Gragg–Bulirsch–Stoer da la tolerancia. Resultado: error
de energía mediano de 8e-12 a unas 680 simulaciones por segundo con 11 procesos.
Los únicos errores grandes son las colisiones reales (junto al cuerpo 2, donde el cuerpo 3
parte en reposo muy cerca y cae en línea recta hacia él).

**Criterio de escape.** Un cuerpo escapa cuando, respecto al centro de masas del par
restante, está a más de 5 unidades y de 3 veces la separación del par, se aleja, tiene
energía positiva y el par está ligado. Sin escape antes de t_max = 200 queda como
"sin resolver".

**Celdas cuadradas.** La caja [0, 0.5] × [0, 1] son dos cuadrados apilados: en el nivel k
el lado es 0.5/2^k y hay 2^k × 2^(k+1) celdas (el nivel 3 tiene 8 × 16).

**Malla entera fija (LREF = 24), no la del nivel máximo.** Los puntos se indexan como
x = i·H, y = j·H con H = 0.5/2^24. Los centros de celda del nivel máximo no caen en la
malla de ese nivel, y una malla que dependiera del nivel máximo invalidaría la caché al
escalar. Con la malla fija, lo simulado a profundidad 6 se reutiliza a profundidad 10.
Las coordenadas son racionales diádicos, exactos en punto flotante.

**Los bordes x = 0 e y = 0 no se evalúan.** Son configuraciones isósceles y colineales,
subespacios invariantes que terminan en colisión binaria exacta. Tienen medida cero, pero
todas las celdas de la columna izquierda y de la fila inferior tienen esquinas ahí:
evaluarlos pondría una línea artificial de subdivisiones en esos bordes e inflaría N(k).

**Celdas con menos de 2 puntos dentro de la región se subdividen** (astillas junto al
borde circular): un punto solo no es evidencia de uniformidad. Esas celdas no cuentan en
N(k), que solo cuenta celdas con `n_distintos >= 2`.

**Reanudación.** Las celdas hijas se insertan como pendientes (estado NULL) en la misma
transacción que clasifica a la madre. Las simulaciones se guardan en lotes de 500. Un
único proceso escribe en SQLite; los trabajadores solo simulan.

**Clave de caché:** (m1, m2, m3, config, i_malla, j_malla), donde `config` codifica t_max,
tolerancia, radio de escape, etc. Cambiar un parámetro numérico no mezcla resultados.

**Pintar las celdas no uniformes con su punto central, no con la moda.** Las esquinas se
comparten entre vecinas, así que la moda de los 5 puntos suaviza el mapa y fabrica zonas
aparentemente uniformes. En la base se guarda `resultado_dominante` (la moda), como se
pidió; el centro se usa solo para dibujar.

**Separación en posiciones, no en el espacio de fases completo.** En un encuentro cercano
las velocidades se disparan y dominarían la norma sin que las órbitas se hayan separado.

## Resultados de la prueba a profundidad 6

| | nivel 3 | nivel 4 | nivel 5 | nivel 6 |
|---|---|---|---|---|
| celdas evaluadas | 88 | 313 | 1 159 | 4 427 |
| uniformes | 6 | 15 | 38 | 122 |
| N(k), resultados distintos | 75 | 285 | 1 100 | 4 265 |

8 905 simulaciones en ~30 s.

Dimensión de la frontera:

| método | D |
|---|---|
| árbol, pendiente de log2 N(k) | 1.944 ± 0.005 |
| conteo de cajas | 1.886 ± 0.011 |
| exponente de incertidumbre, 2 − α (α = 0.030) | 1.970 ± 0.002 |

**Lo más importante: la frontera es un fractal "gordo" (D ≈ 2).** Mover un punto 1e-12
cambia el resultado en ~36 % de los puntos al azar, y esa fracción no baja al afinar la
tolerancia de 1e-10 a 1e-14. Es caos del sistema, no error numérico: en doble precisión
el resultado de esos puntos no es reproducible. En consecuencia:

- El árbol subdivide ~96 % de las celdas en cada nivel. Pasa lo mismo en el nivel 7
  (590 uniformes de 17 131), así que casi no ahorra simulaciones frente a una malla
  uniforme.
- La pendiente de N(k) está cerca de su techo geométrico, 2. La gráfica lo muestra con la
  línea de "todas las celdas evaluadas".
- **La prueba de 5 puntos declara uniformes celdas que no lo son.** Al comparar con la
  malla uniforme del nivel 6, el 39 % de los puntos dentro de hojas "uniformes" dan otro
  resultado: 50 % en las hojas de nivel 3, 41 % en las de nivel 4 y 15 % en las de nivel 5.
  En un mapa tan mezclado, 5 puntos coinciden por azar con cierta frecuencia.

Trayectorias divergentes en (0.0117, 0.2461) con ε = 1e-6: la separación llega a 1e-2 en
t ≈ 2.4, con λ ≈ 3.2 (tiempo de Lyapunov ≈ 0.3). Las 9 trayectorias terminan en los tres
destinos posibles: 4 con escape del cuerpo 1, 3 del cuerpo 2 y 2 del cuerpo 3.

## Estimación para profundidad 10

Las celdas crecen ~3.9× por nivel. Serían ~2 millones de simulaciones: **~50 minutos** con
11 procesos, una base de ~1 GB y un `arbol.json` de ~60 MB. Si la carpeta se sincroniza con un servicio en la nube, conviene pasar `--bd` a una ruta fuera de ella: sincronizar un SQLite de 1 GB mientras se escribe puede bloquearlo.
