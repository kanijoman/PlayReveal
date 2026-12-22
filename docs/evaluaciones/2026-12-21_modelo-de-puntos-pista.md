# Modelo de puntos de la pista para obtener las anclas sin intervención manual (#20)

Medida del 21/12/2026. Pregunta: ¿puede un modelo de puntos entrenado con los clips del banco dar la calibración (o, al menos, las anclas) sin puntos manuales?

## Qué se hizo
- **Etiquetas automáticas**: el registro por fotogramas clave (#168) calibra cada fotograma en directo de los tres clips con un error de ≈ 0,1 m; con esa homografía se proyectan los 25 puntos de `playreveal/court/landmarks.py` a cada fotograma. Un fotograma de cada tres: 82 imágenes de `bfl-zamora-1`, 165 de `zamora-domusa-1` y 139 de `domusa-caceres-1` (386, sin anotar nada a mano más allá de las anclas ya medidas).
- **Modelo**: YOLOv8n-pose (Ultralytics, AGPL; la licencia no condiciona, DECISIONS 21/12/2026) con 25 puntos, 960 px, sin mosaico, color agresivo (`hsv_h` 0,2, `hsv_s` 0,8), inversión horizontal con intercambio de puntos izquierda ↔ derecha.
- **Medida**: homografía por RANSAC (0,5 m) con los puntos de confianza ≥ 0,3-0,5, y el mismo error de reproyección sobre los fotogramas anotados del banco que el resto de calibraciones.

## Resultado
| Prueba | Entrenamiento | Fotogramas colocados | Error |
|---|---|---|---|
| Un partido fuera (60 épocas, ×3) | los otros dos | **0 de 12, 0 de 17, 0 de 18** | sin detección útil |
| Mismo pabellón, otro momento (150 épocas) | los tres clips sin los fotogramas a ≤ 15 de uno anotado (136 imágenes) | 18/18, 12/12, 12/17 | media 21 / 18 / 6,4 m; mediana 18 / 22 / 0,31 m |

- **Dejando un partido fuera no sirve**: tres pabellones distintos (suelo morado, madera clara y suelo verde con calle amarilla) no dejan generalizar a un cuarto; en `zamora-domusa-1` ni siquiera se detecta la pista.
- **Con el mismo pabellón funciona solo donde la vista ya se ha visto**: en `domusa-caceres-1` ocho fotogramas quedan en **0,13-0,43 m**, a la altura del registro (0,12 m): las etiquetas automáticas valen. En el resto fallan por dos causas: (1) la confusión izquierda/derecha (error ≈ 22 m: media pista se parece a la otra media y el modelo etiqueta el lado contrario, la imagen espejo del punto: error 2·|x − 14|), que la inversión horizontal con intercambio de etiquetas no ayuda a resolver; (2) poses de cámara que el entrenamiento no cubre (hasta 4 m con el lado bien).
- **Coste**: ≈ 7 s por época de 386 imágenes en la RTX 5070 portátil (YOLOv8n, 960 px). Con `workers` > 0 el entrenamiento se bloquea en Windows: usar `workers=0`.

## Lo que no dice
- Con tres pabellones y una pose de cámara casi fija por plano, el límite es la **diversidad** (pabellones y poses), no la cantidad de fotogramas ni el etiquetado: no se ha probado con más datos.
- La confusión de lado no se ha medido sin la inversión horizontal ni con un modelo que decida el lado aparte.
- YOLOv8n a 60-150 épocas es un primer punto de referencia, no el mejor modelo posible.

## Para decidir
1. **Preentrenar con un conjunto de muchos pabellones**: [DeepSportRadar Basketball Instants](https://github.com/gabriel-vanzandycke/deepsport) (15 pabellones, 37 partidos de la LNB, cámaras calibradas, descarga desde Kaggle con token propio, licencia CC BY-NC-ND 4.0 según su repositorio: la licencia no condiciona) y afinar con las etiquetas automáticas de los clips del banco. Los datasets de Roboflow (`basketball-court-detection-2`, 33 puntos de pista NBA) tienen otra geometría de pista.
2. **Banco de referencia por pabellón**: una vez medido un ancla por pabellón, emparejar con SIFT (#168) los fotogramas nuevos contra fotogramas calibrados del mismo pabellón; no necesita entrenamiento, pero el banco no tiene dos partidos del mismo pabellón para medirlo.
3. **El lado como un dato aparte** (un bit por plano: quién ataca qué canasta, o un punto asimétrico), en lugar de dejarlo al detector de puntos.
