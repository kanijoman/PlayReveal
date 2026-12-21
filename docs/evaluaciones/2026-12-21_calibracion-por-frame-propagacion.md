# Calibración por frame (#20): línea base de propagación y banco de reproyección

Primera mitad de #20 («primero medir ambos»): el banco que puntúa la homografía fotograma a fotograma y una línea base **sin entrenar** que arrastra una calibración manual con características de imagen. La otra opción (un modelo de keypoints de cancha entrenado) no se ha construido: se decide con estas cifras y con lo que falta medir (abajo).

## Qué se mide
- **Verdad de referencia**: los puntos de pista anotados en el banco (`keypoints.json`). El error es la distancia en metros entre cada punto proyectado con la homografía predicha y su posición real en la pista (`reprojection_scores`, el mismo de `scripts/evaluate.py`).
- **Ancla**: un fotograma con cuatro o más puntos de los que se ajusta la homografía, lo que haría una persona con el flujo manual. Cuatro puntos solo valen si ninguna terna cae sobre una recta en la pista (cada triángulo ≥ 1 m², `CourtTrackingConfig.anchor_min_triangle_m2`): con tres en una línea el ajuste devuelve una matriz libre a lo largo de ella.
- **Propagación** (`playreveal/court/propagation.py`): movimiento de cámara entre fotogramas consecutivos como homografía de píxeles (≤ 800 esquinas de Shi-Tomasi, flujo óptico LK con comprobación ida y vuelta, RANSAC a 3 px; los jugadores quedan como atípicos), encadenado desde el ancla hacia delante y hacia atrás hasta un corte de plano (correlación de histogramas < 0,6) o un movimiento sin respaldo (< 25 aciertos o < 50 % de los seguidos). Se analiza a 640 px de ancho.
- **Lo que se puntúa**: los fotogramas anotados que no son ancla (el ancla da el residuo del ajuste, no el error del método). Un fotograma al que la cadena no llega queda **sin homografía** y no cuenta como acierto. Si en un plano no hay ancla posible, no se predice nada: es el hueco que hoy cubriría el flujo manual.
- Orden: `python scripts/predict_calibration.py --out data/bench/predictions/calibracion-propagacion`, luego `scripts/evaluate.py --predictions …`. El script imprime el error de cada fotograma con su distancia al ancla.

## Resultado (21/12/2026)

| Clip | Ancla (puntos) | Puntuados | Error medio / p90 (m) | Velocidad (lectura y propagación) |
|---|---|---|---|---|
| `bfl-zamora-1` | fotograma 1 (12) | 16 | **0,31 / 0,61** | 116 fps |
| `zamora-domusa-1` | fotograma 71 (9) | 11 | **1,36 / 1,96** | 118 fps |
| `domusa-caceres-1` | ninguna válida | 0 de 20 | — | — |

- **`bfl-zamora-1`**: una sola ancla calibra los 351 fotogramas (cámara que gira y hace zoom, sin cortes); el error crece despacio con la distancia (0,13 m a 76 fotogramas, 0,3-0,5 m a 150-336), con puntos sueltos peores (0,63 m a 186 fotogramas con solo 2 puntos medidos).
- **`zamora-domusa-1`**: la deriva es visible: 0,40 m a 10 fotogramas del ancla, 1,1 m a 30-40, 1,7-1,8 m a 80-100 y 2,0 m a 423. Los jugadores ocupan más imagen que en el otro clip y no se enmascaran.
- **`domusa-caceres-1`** (el único con planos, cortes y repeticiones): sin resultado. Sus 20 fotogramas anotados tienen cuatro puntos, tres de ellos sobre la misma línea de fondo, así que ninguno es ancla; y sus coordenadas son la misma figura desplazada rígidamente de un fotograma a otro (los cuatro puntos se mueven exactamente igual), es decir, interpolada y no medida en cada fotograma. La primera ejecución, antes de exigir cuatro puntos bien repartidos, dio 5-11 m de error: el ajuste degenerado, no la propagación.
- **Tiempo**: decodificar y propagar a 640 px va a 116-118 fps en esta máquina (solo CPU), con margen sobre el presupuesto de 30 fps de extremo a extremo (#16); no incluye detección ni seguimiento.

## Lo que esta medida no dice
- **Nada sobre emisión.** Los dos clips medidos son de una cámara continua; la propagación solo se ha probado con cortes sintéticos (tests). No hay un clip con planos, cortes y repeticiones que tenga anclas válidas.
- Solo 27 fotogramas puntuados en dos partidos. La deriva de `zamora-domusa-1` frente a `bfl-zamora-1` muestra que la cifra depende mucho del clip.
- Las anclas salen de la propia anotación del banco. En el producto saldrían de puntos manuales (con su error de clic) o de un modelo de keypoints, que es justo lo que queda por comparar.
- La cadena puede derivar sin avisarlo: el criterio de parada es de acuerdo entre características, no de error medido en pista.

## Para decidir el modelo de keypoints entrenado
1. Un criterio de aceptación del error de reproyección (metros medios y p90) que fije el usuario: sin él no hay cifra que cumplir. Con 0,3-1,4 m la propagación sirve para zonas grandes (zona, cuarto de pista) pero no para distancias y velocidades finas.
2. Un clip de emisión anotado con cinco o más puntos repartidos **medidos** fotograma a fotograma (#160; `scripts/cvat_bench.py court-propagate` deja un borrador propagado en CVAT para corregir con zoom, con las anclas del plano medidas a mano en `<bench_dir>/court-anchors/`), para medir cortes, repeticiones y planos cerrados, donde la propagación no tiene de qué agarrarse.
3. Si el entrenamiento hace falta, datos: sin ellos el modelo no existe (hoy hay 3 clips con puntos, uno inservible).
