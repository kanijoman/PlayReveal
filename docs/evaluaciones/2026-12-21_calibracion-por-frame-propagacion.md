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
| `zamora-domusa-1` | fotograma 71 (9) | 11 | **1,36 / 1,96** (0,62 / 1,04 con la máscara de #164 y la verdad reanotada) | 118 fps |
| `domusa-caceres-1` | fotogramas 331 (9) y 569 (8) | 15 de 17 | **0,26 / 0,56** | 136 fps |

- **`bfl-zamora-1`**: una sola ancla calibra los 351 fotogramas (cámara que gira y hace zoom, sin cortes); el error crece despacio con la distancia (0,13 m a 76 fotogramas, 0,3-0,5 m a 150-336), con puntos sueltos peores (0,63 m a 186 fotogramas con solo 2 puntos medidos).
- **`zamora-domusa-1`**: la deriva es visible: 0,40 m a 10 fotogramas del ancla, 1,1 m a 30-40, 1,7-1,8 m a 80-100 y 2,0 m a 423. Los jugadores ocupan más imagen que en el otro clip y no se enmascaran.
- **`domusa-caceres-1`** (el único con planos, cortes y repeticiones): la primera versión de sus puntos no servía (cuatro puntos, tres sobre la misma línea de fondo, desplazados rígidamente y con el ápice del arco mal etiquetado, #160). Se reanotó con un borrador propagado en CVAT que corrigió una persona: 17 fotogramas con 8-9 nodos medidos, de los que movió en media 17 px (p90 30 px, máximo 61 px) respecto al borrador. El método elige dos anclas (fotograma 331 con 9 puntos y 569 con 8): la cadena se detiene en las seis marcas de corte alrededor de la repetición, como debe, y el segundo plano necesita su propia ancla. Error en el primer plano de juego: 0,09 m a 20 fotogramas del ancla, 0,18 m a 50, 0,28 m a 90, 0,37 m a 250 y 0,42 m a 330; en el segundo plano, 0,13-0,19 m a 16-67 fotogramas. La deriva es lineal, de ≈ 1,3 mm por fotograma (≈ 4 cm por segundo).
- **Tiempo**: decodificar y propagar a 640 px va a 116-118 fps en esta máquina (solo CPU; 136 fps en `domusa-caceres-1`), con margen sobre el presupuesto de 30 fps de extremo a extremo (#16); no incluye detección ni seguimiento.

## Máscara de rótulos fijos (#164, 21/12/2026)

Diagnóstico de `zamora-domusa-1`: el logo y la barra de marcador no se mueven con la cámara y, con movimientos por fotograma menores que el umbral de RANSAC (3 px), pasan por inliers del movimiento de la pista: el ajuste se sesga hacia «sin movimiento» y la cadena se retrasa. `static_overlay_mask` los excluye (desviación típica de gris < 4 sobre 60 fotogramas repartidos por el clip, apertura 5 px y dilatación 9 px; ≈ 6 % del fotograma). Enmascarar con el polígono de la pista proyectado fue **peor** (≈ 210 esquinas útiles frente a ≈ 650).

| Clip | Antes (media / p90, m) | Con máscara |
|---|---|---|
| `bfl-zamora-1` | 0,31 / 0,61 | 0,32 / 0,63 (sin cambio: cámara sin rótulos) |
| `zamora-domusa-1` | 1,36 / 1,96 | **0,63 / 1,04** (0,21 m a 10 fotogramas del ancla, 0,86 a 90, 1,09 a 423) |
| `domusa-caceres-1` | 0,26 / 0,56 | 0,26 / 0,56 (sin cambio) |

- Sigue por encima de 50 cm a partir de ≈ 50 fotogramas del ancla en `zamora-domusa-1`: faltan los jugadores (ocupan mucha imagen) y el paralaje de las gradas.
- **Verdad de `zamora-domusa-1` reanotada (21/12/2026).** La de los fotogramas 91-151 no era fiable: dejando un punto fuera y recalculando, los puntos de 91, 101 y 111 se contradecían en hasta 1,2-1,8 m y las figuras de 121-151 eran idénticas salvo un desplazamiento rígido (interpoladas, no medidas). Se reanotaron los siete fotogramas con un borrador propagado en CVAT (ancla 71): la persona movió los nodos 25 px de media en 91-121 y 42-57 px en 131-151 (hasta 95 px), es decir, la corrección crece con la distancia al ancla como debe una deriva; el fotograma 91 se movió como una sola figura (desplazamiento rígido idéntico de 24,8 px), los demás nodo a nodo. La verdad es ahora consistente (dejando un punto fuera, ≤ 0,46 m en todos los fotogramas). El error medido apenas cambia (0,62 / 1,04 m; 0,32 m a 20 fotogramas, 0,45 a 50, 0,83 a 80, 1,09 a 423): la deriva es real y no ruido de anotación. Cruza los 50 cm hacia los 55 fotogramas del ancla, con una pendiente de ≈ 0,9 cm por fotograma hasta ≈ 100 fotogramas; a 423 sigue en 1,09 m (se frena).

## Registro contra fotogramas clave (#168, 21/12/2026)

Diagnóstico: con la máscara de #164 el error de `zamora-domusa-1` sigue creciendo ≈ 0,9 cm por fotograma porque cada paso del flujo óptico arrastra un sesgo pequeño y la cadena los suma. Una cámara de emisión solo gira, inclina y hace zoom, de modo que dos fotogramas cualesquiera del plano se relacionan por una homografía **aunque la escena no sea plana** (por eso enmascarar con el polígono de la pista no ayudaba: las gradas y los paneles también valen). Se registra cada fotograma con características locales (cociente de Lowe 0,75 y RANSAC a 3 px) contra el ancla y los tres últimos fotogramas clave, y se queda con el emparejamiento de más inliers; un fotograma pasa a ser clave cuando su mejor emparejamiento baja de 150 inliers. Si ninguno sirve (desenfoque, poco solape), el flujo óptico desde el fotograma anterior lo recoge y, mientras dure ese tramo, el error se acumula paso a paso como en la cadena anterior; los fotogramas así colocados no pasan a ser claves para no heredar su error. No se ha ajustado nada al banco.

| Clip | Cadena de flujo + máscara (media / p90, m) | SIFT (media / p90, m; fps) | ORB (media / p90, m; fps) |
|---|---|---|---|
| `bfl-zamora-1` | 0,32 / 0,63 | **0,14 / 0,28** (38 fps) | 0,15 / 0,27 (56 fps) |
| `zamora-domusa-1` | 0,63 / 1,04 | **0,10 / 0,23** (30 fps) | 0,14 / 0,35 (50 fps) |
| `domusa-caceres-1` | 0,26 / 0,56 | **0,12 / 0,20** (36 fps) | 0,15 / 0,28 (77 fps) |

- **El error ya no crece con la distancia al ancla**: en el registro directo SIFT, `zamora-domusa-1` queda en 0,03-0,12 m desde 10 hasta 423 fotogramas (un punto a 0,23 m: la anotación del fotograma 161 es la menos consistente) y `domusa-caceres-1` en 0,10-0,16 m desde 18 hasta 330. Los 15 fotogramas de `domusa-caceres-1` pasan de 0,09 m a 20 fotogramas y 0,42 m a 330 a una banda plana en 0,10-0,16 m. Los números del experimento previo (registro directo al ancla, sin claves) y los de la implementación coinciden: 0,15 / 0,10 / 0,12 m.
- **Suelo de la medida**: ≈ 10 cm es la precisión de la verdad anotada (el error ya no baja con anclas más cercanas); los 0-10 cm aspirados no se pueden medir con ella.
- **Suavidad**: la segunda diferencia de la posición en pista de un punto fijo de la imagen es de 5-7 mm de mediana y ≤ 4 cm en p90 (máximo 13 cm), frente a 3-5 mm y ≤ 3 cm de la cadena de flujo: sin saltos que estropeen velocidades.
- **Coste**: extraer SIFT cuesta ≈ 25 ms por fotograma a 640 px (casi independiente del número de características; emparejar, 2-3 ms); ORB, ≈ 8 ms. Con la lectura, 30-38 fps (SIFT) y 50-77 fps (ORB), CPU. La etapa sola cabe en el presupuesto de ≤ duración del partido, pero con la detección (34 fps) hace falta solapar etapas (#61). SIFT es el valor por defecto (`CourtTrackingConfig.feature_detector`, variable `PLAYREVEAL_COURT_FEATURE_DETECTOR`). Licencia (anotada por DECISIONS, 21/12/2026): SIFT y ORB vienen con OpenCV 5.1, Apache 2.0 (SIFT estuvo patentado hasta 2020).
- **Alternativas medidas y descartadas**: máscara de la pista proyectada (peor), ORB (válido pero con p90 hasta 0,35 m).
- **No cubierto**: planos con poco solape entre el ancla y el fotograma (la cámara cruza la pista); el criterio de fotograma clave está pensado para eso (con características el error solo se acumula por salto de clave; en un tramo de flujo de recurso, paso a paso) pero ningún clip del banco lo ejerce. Un test sintético lo ejerce: la cámara acaba a 390 px a la derecha y 520 px por debajo de la vista del ancla y el fotograma 129 queda a menos de 10 cm.

## Lo que esta medida no dice
- **Poca emisión**: un solo clip con una repetición (dos planos de juego en directo, ambos de la misma cámara y el mismo lado de la pista); no hay planos cerrados de juego, cambios de cámara entre dos vistas distintas del mismo lado ni zoom fuerte con los jugadores ocupando la imagen.
- Solo 42 fotogramas puntuados en tres partidos. La deriva de `zamora-domusa-1` (1,4 m) frente a los otros dos (0,3 m) muestra que la cifra depende mucho del clip.
- La verdad de `domusa-caceres-1` parte de un borrador del propio método. La persona movió los nodos 17 px de media (hasta 61), y el borrador anclado en el fotograma 1 se había desviado hasta 30 px hacia el final del primer plano, así que la corrección fue real; aun así, un nodo aceptado sin mirar favorecería al método y el error de 0,26 m podría estar algo subestimado. Para descartarlo haría falta reanotar a ciegas algún fotograma.
- Las anclas salen de la propia anotación del banco. En el producto saldrían de puntos manuales (con su error de clic) o de un modelo de keypoints, que es justo lo que queda por comparar.
- La cadena puede derivar sin avisarlo: el criterio de parada es de acuerdo entre características, no de error medido en pista.

## Para decidir el modelo de keypoints entrenado
1. **Criterio fijado por el usuario (DECISIONS, 21/12/2026): ≤ 50 cm como límite y centímetros (0-10) como aspiración.** Con la cadena de flujo (antes de #168), 30 de los 43 fotogramas puntuados (70 %) quedan por debajo de 50 cm (14 de 17 en `bfl-zamora-1`, 1 de 11 en `zamora-domusa-1`, 15 de 15 en `domusa-caceres-1`), 11 (26 %) por debajo de 25 cm y 2 (5 %) por debajo de 10 cm. El límite se cumple en dos clips de tres y a unos 10 s de la última ancla. Los 0-10 cm no se pueden medir con esta verdad de referencia: 1 píxel son 1,5-5 cm y la anotación manual tiene ±2-3 píxeles, de modo que el ruido de la propia verdad ya ocupa ese rango.
2. Más clips de emisión con puntos medidos (`scripts/cvat_bench.py court-propagate` deja un borrador propagado en CVAT; las anclas del plano se miden a mano en `<bench_dir>/court-anchors/`), sobre todo planos cerrados y zoom, donde la propagación no tiene de qué agarrarse.
3. Si el entrenamiento hace falta, datos: hoy hay 3 clips con puntos y 42 fotogramas puntuados, pocos para entrenar o validar un modelo de keypoints.
