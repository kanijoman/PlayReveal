# Evaluación en el banco: pipeline actual (YOLOv8n COCO + ByteTrack), verdad corregida

Frames: los puntuados (solo juego en directo si el clip tiene planos anotados). Reproyección: error en metros (frames evaluados/anotados). — = sin verdad o sin predicción.

## Partido bfl-zamora

| Clip | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Balón R/P | Reproy. media/p90 (m) | Eventos F1 | fps | VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bfl-zamora-1 | 244 | 0.044 | 0.031 | 0.063 | 0.026 | -0.060 | 6 | 0.000/0.000 | —/— (0/16) | — | 35.0 | 40 |

## Partido domusa-caceres

| Clip | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Balón R/P | Reproy. media/p90 (m) | Eventos F1 | fps | VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domusa-caceres-1 | 417 | 0.199 | 0.271 | 0.150 | 0.220 | 0.287 | 62 | 0.000/0.000 | —/— (0/20) | — | 60.6 | 50 |

## Sin evaluar

- bfl-zamora-2: sin anotar
- bfl-zamora-3: sin anotar
- bfl-zamora-4: sin anotar
- bfl-zamora-5: sin anotar
- zamora-domusa-1: sin anotar

## Contexto y decisión
- **Candidato**: el mismo que la [línea base del 16/12](2026-12-16_linea-base.md) (`yolov8n.pt` COCO, AGPL: solo experimentación, + ByteTrack, cámara fija sin calibración, commit 741d638). Las predicciones (`data/bench/predictions/linea-base`, no versionadas) **no se han vuelto a generar**: cambia la verdad de referencia, no el candidato.
- **Qué cambió en la verdad** (revisión de código del 17/12, lote «integridad del banco»):
  - `bfl-zamora-1`: la emisión está atascada en 1-65 y hay una pausa con el icono en pantalla en 310-352 (tramos confirmados a mano en el vídeo; el detector de `scripts/bench.py` da 1-65, 310-330 y 332-352). Con `segments.json` vacío se puntuaban como juego: ahora son `other` y se puntúan 244 de 352 fotogramas.
  - `domusa-caceres-1`: `links.json` guardaba los ids posicionales del export de CVAT (`3+65`, `62+66`) y la reimportación, tras borrar 4 tracks en CVAT, los desplazó: los enlaces dejaron de aplicarse sin avisar. El informe del 16/12 los daba por aplicados, pero sus cifras se reproducen exactamente con la anotación sin unir. Ahora son `3+61` (Domusa #21) y `58+62` (Domusa #12), con la huella de cada track para reconocerlos aunque CVAT vuelva a renumerar.
- **Efecto frente al 16/12**:

| Clip | | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|---|---|---|---|
| bfl-zamora-1 | 16/12 | 352 | 0.104 | 0.077 | 0.143 | 0.127 | 0.004 | 11 |
| bfl-zamora-1 | 17/12 | 244 | 0.044 | 0.031 | 0.063 | 0.026 | -0.060 | 6 |
| domusa-caceres-1 | 16/12 | 417 | 0.215 | 0.271 | 0.175 | 0.240 | 0.288 | 60 |
| domusa-caceres-1 | 17/12 | 417 | 0.199 | 0.271 | 0.150 | 0.220 | 0.287 | 62 |

- **Lectura**: la cifra de `bfl-zamora-1` salía en buena parte de repetir tres imágenes unas 110 veces: sobre el juego real el detector COCO apenas puntúa en cámara fija (HOTA 0,044). `domusa-caceres-1` baja de 0,215 a 0,199 solo por aplicar los enlaces (puntuar las mismas predicciones sobre la anotación anterior da otra vez las cifras del 16/12): tras la repetición el jugador vuelve a ser la misma identidad y el seguimiento abre un track nuevo, que ahora cuenta como fallo de asociación. El balón sigue en 0/0 y la reproyección sin evaluar, como el 16/12.
- **Decisión**: la cifra a batir en la fase 2 pasa a ser el par (0,044 | 0,199), que sustituye a (0,104 | 0,215) del 16/12. Con solo dos clips no se eligen modelos. Se repite con cada clip revisado.
