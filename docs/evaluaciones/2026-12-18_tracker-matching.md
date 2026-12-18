# Seguimiento: el umbral de asociación de ByteTrack era un coste, no un IoU (#96)

Medido sobre los dos clips revisados del banco con la verdad corregida del 17/12 (`bfl-zamora-1`, 244 fotogramas puntuados; `domusa-caceres-1`, 417), `yolov8n.pt` COCO (AGPL: solo experimentación) y ByteTrack de supervision 0.30.9. Dos partidos distintos; ningún clip se usa para entrenar. Mismas predicciones de detección: solo cambia el tracker.

## Qué estaba mal
`tracker_iou_threshold = 0,4` se pasaba como `minimum_matching_threshold`, que en ByteTrack es un **coste máximo** `1 − IoU·confianza` (valor por defecto de la librería, 0,8). Con 0,4 un par solo continuaba si `IoU·confianza > 0,6`: una caja quieta con confianza < 0,6 nunca continuaba su track y recibía un id nuevo. Además ByteTrack abre tracks desde `track_activation_threshold + 0,1` (0,55 con 0,45), mientras el detector entrega desde 0,45.

## Cambio
- `tracker_matching_threshold = 0,8` (coste máximo, valor de la librería); el campo `tracker_iou_threshold` desaparece.
- El tracker pasa a la librería `track_activation_threshold − 0,1`, de modo que el valor configurado (0,45) es el que abre un track.

## Resultado

| Clip | | HOTA | DetA | AssA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|---|---|---|
| bfl-zamora-1 | antes (17/12) | 0.044 | 0.031 | 0.063 | 0.026 | -0.060 | 6 |
| bfl-zamora-1 | tras #96 | 0.280 | 0.230 | 0.346 | 0.332 | 0.121 | 29 |
| domusa-caceres-1 | antes (17/12) | 0.199 | 0.271 | 0.150 | 0.220 | 0.287 | 62 |
| domusa-caceres-1 | tras #96 | 0.413 | 0.487 | 0.354 | 0.519 | 0.559 | 52 |

- **Antes**: [línea base del 17/12](2026-12-17_linea-base.md) (commit 741d638, predicciones no regeneradas). **Tras**: árbol de trabajo de este cambio, sin los arreglos del balón (#97) ni del mapeo de clases (#112); el balón sigue en 0/0.
- **Lectura**: DetA sube porque las detecciones de 0,45 a 0,55 ya llegan a track y porque los tracks dejan de romperse; AssA se multiplica por 2-5. Los cambios de identidad de `bfl-zamora-1` suben de 6 a 29 porque ahora hay muchos más tracks puntuados (antes casi no había predicción que cambiase de id), no porque el seguimiento empeore: IDF1 pasa de 0,026 a 0,332. Con dos clips no se elige modelo; la mejora es del cableado, no de un modelo nuevo.
- **Decisión**: la cifra a batir en la fase 2 pasa a ser el par **(0,280 | 0,413)**, que sustituye a (0,044 | 0,199). La migración a `trackers` (#25) debe conservar esta semántica y reproducir estas cifras.
- **Con el resto del lote** (#97 balón una vez por fotograma, #112 nombres de clase exactos, #103 fallos de inferencia contados, #104 interpolación del balón): repetido sobre los mismos clips, las cifras de personas son idénticas a las de «tras #96» y el balón sigue en 0/0 (COCO no lo detecta en estos clips, ni con ni sin los falsos positivos de bate y guante). Esos arreglos protegen la medición del balón de cuando un candidato lo detecte; no mueven la línea base actual.
