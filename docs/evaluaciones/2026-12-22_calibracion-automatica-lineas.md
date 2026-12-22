# Calibración automática de la pista: modelo de puntos con DeepSportRadar y ajuste a las líneas por clase (#170)

Medida del 22/12/2026, commit `ed90fa3` (rama `feat/170-ancla-automatica-pista`). Pregunta: ¿se puede calibrar cada fotograma de la emisión **sin ningún punto manual**, en pabellones que los modelos no han visto, por debajo de 0,5 m? Es el requisito fijado por el usuario (DECISIONS, 22/12/2026): cientos de pabellones, cualquier encuentro y una posición de cámara distinta en cada uno.

## Datos
- **Entrenamiento**: [DeepSportRadar Basketball Instants](https://github.com/gabriel-vanzandycke/deepsport) (15 pabellones de la LNB, cámaras calibradas, CC BY-NC-ND 4.0; la licencia no condiciona, DECISIONS 21/12/2026). Nantes y Poitiers quedan fuera para la prueba. Con 4 poses sintéticas de cámara por imagen salen 3390 imágenes de entrenamiento (`scripts/deepsport_court_dataset.py`).
- **Prueba**:
  - los 3 clips anotados del banco (`bfl-zamora-1`, `zamora-domusa-1`, `domusa-caceres-1`): pabellones españoles que ningún modelo ha visto;
  - las 50 imágenes de Nantes y Poitiers.
  - El error es el de reproyección de los puntos de pista anotados, en metros.

## Qué se hizo
1. **Modelo de puntos** (experimento D): YOLOv8n-pose con los 25 puntos FIBA (`scripts/train_court_keypoints.py`). Las poses sintéticas cubren cámaras que DeepSportRadar no tiene: alturas desde 2,5 m, cualquier lateral y zoom.
2. **Fusión por plano**: los puntos de un fotograma de cada 5 se llevan al fotograma central del plano con el registro por fotogramas clave (#168) y se ajustan juntos con RANSAC de 0,5 m.
3. **Ajuste a las líneas**:
   - Desde la homografía fusionada, la plantilla FIBA se ajusta contra mapas de distancia de las líneas detectadas en el fotograma central.
   - Se probó primero sin clases y después con un U-Net ResNet34 que asigna a cada píxel una de 7 clases de línea sin lado (`scripts/train_court_lines.py`, 25 épocas, mIoU de validación 0,686).
   - Parámetros del ajuste: 8 parámetros (las cuatro esquinas de la pista en la imagen), mínimos cuadrados robustos, de grueso a fino, y 11 arranques.
4. **Producto**:
   - `playreveal/court/line_fit.py` (#172), `court_models.py` (#173) y `auto_anchor.py` (#175);
   - medido con `scripts/predict_calibration.py --auto`, que no usa ningún punto anotado: no hay anclas y se puntúan todos los fotogramas anotados.

## Resultado
| Etapa | `bfl-zamora-1` | `zamora-domusa-1` | `domusa-caceres-1` | Nantes / Poitiers |
|---|---|---|---|---|
| Modelo de puntos, por fotograma | 2,84 m (mediana 1,77) | 1,30 m | 0,62 m | 0,47 / 0,31 m |
| Fusión por plano | 1,48 m | 0,75 m | 0,65 m | — |
| + líneas sin clase (laboratorio) | 0,88 m (19 % < 0,5 m) | 0,18 m | 0,22 m (88 %) | — |
| **+ líneas por clase, producto (media / p90)** | **0,18 / 0,27 m** | **0,26 / 0,52 m** | **0,13 / 0,23 m** | 0,12 m (laboratorio, un fotograma) |
| Referencia: anclas manuales + registro (#168) | 0,14 / 0,28 m | 0,10 / 0,23 m | 0,12 / 0,20 m | — |

- **Medias por debajo de 0,5 m, el límite aún no por fotograma**: la media queda < 0,5 m en los 3 pabellones no vistos y en los 2 de DeepSportRadar, sin intervención. Pero el p90 de `zamora-domusa-1` es 0,52 m: el límite de 50 cm (DECISIONS) no se cumple todavía en todos los fotogramas (#177). Se calibran todos los fotogramas (352, 494 y 636), los 7 planos de `domusa-caceres-1` incluidos.
- **Las clases de línea son la clave en pabellones polideportivos**. Sin ellas, las líneas de balonmano de `bfl-zamora-1` (área de portería, banda de 20 m) atraen la plantilla, y el ajuste solo corrige arranques a ~1 m. Con ellas cada punto solo ve las líneas de su clase, y el alcance sube a 2-3 m.
- **La convención de DeepSportRadar** mide `y` hacia la cámara (`y_nuestra = 15 − y_ds`). Sin convertirla, los primeros experimentos (A–C) daban 6-10 m constantes; queda como test de regresión de los scripts.
- **La confusión de lado** (≈ 22 m en el informe de 21/12) casi desaparece con muchos pabellones y poses: queda un solo fotograma, el 337 de `bfl-zamora-1` (19 m). La fusión por plano lo absorbe: ese fotograma queda en 0,28 m en el producto. No hizo falta el lado como dato aparte (opción 2 de #170).
- **Coste**: 7-9 fps con los dos modelos y el registro en la RTX 5070 Laptop (lectura incluida). El entrenamiento tarda ≈ 1 h (puntos) más ≈ 55 min (líneas).

## Lo que no dice
- **El banco es pequeño**: tres pabellones españoles y planos de juego abiertos. No se han medido planos cerrados, cámaras bajas, pistas menores de 28 × 15 ni pabellones muy distintos. El usuario está descargando clips de 15-20 pabellones nuevos.
- **No hay control de calidad**:
  - La puntuación absoluta de encaje no sirve: en laboratorio, un umbral de 0,5 deja pasar 9 malas de 592 y rechaza 8 buenas, y en `zamora-domusa-1` va de 0,47 a 0,63 con calibraciones buenas.
  - La coherencia entre ajustes del mismo plano no se puede validar sin fallos en el banco (#176).
- **Planos largos con barrido**: las líneas solo se ajustan en el fotograma central. En `zamora-domusa-1` (494 fotogramas en un plano) el error crece lejos del centro, y ajustar en varios fotogramas no mejora en todos los clips (#177).
- **El banco de referencia por pabellón** (opción 3 de #170) no se ha medido: el banco no tiene dos partidos del mismo pabellón.

## Decisión
- **La calibración por fotograma es automática**: modelo de puntos fusionado por plano y ajuste a las líneas por clase (DECISIONS, 22/12/2026). Las anclas manuales quedan para anotar el banco, no para el producto.
- **Pendientes antes de llevarla al pipeline**: el control de calidad (#176) y los planos largos (#177), ambos medidos sobre el banco ampliado.
