# Evaluación en el banco: pipeline actual (YOLOv8n COCO + ByteTrack)

Frames: los puntuados (solo juego en directo si el clip tiene planos anotados). Reproyección: error en metros (frames evaluados/anotados). — = sin verdad o sin predicción.

## Partido bfl-zamora

| Clip | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Balón R/P | Reproy. media/p90 (m) | Eventos F1 | fps | VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bfl-zamora-1 | 352 | 0.104 | 0.077 | 0.143 | 0.127 | 0.004 | 11 | 0.000/0.000 | —/— (0/18) | — | 35.0 | 40 |

## Sin evaluar

- bfl-zamora-2: sin anotar
- bfl-zamora-3: sin anotar
- bfl-zamora-4: sin anotar
- bfl-zamora-5: sin anotar
- zamora-domusa-1: sin anotar
- domusa-caceres-1: sin anotar

## Contexto y decisión
- **Commit**: 094c5ea. **Candidato**: pipeline actual con `yolov8n.pt` (COCO, AGPL: solo experimentación; `models/basketball.pt` no existe) + ByteTrack, cámara fija sin calibración. Predicciones en `data/bench/predictions/linea-base` (no versionadas).
- **Datos**: banco de 7 clips (3339 fotogramas, 3 partidos). Solo `bfl-zamora-1` está revisado y anotado por completo; el resto tiene borradores de SAM pendientes de corrección, así que **la línea base cubre 1 de 7 clips y 1 de 3 partidos** y no es representativa de la emisión (los dos clips de emisión no tienen verdad).
- **Lectura**: HOTA 0,104 (DetA 0,077, AssA 0,143), IDF1 0,127, 11 cambios de identidad; balón 0/0 (COCO `sports ball` no detecta ni un balón en el clip); reproyección sin evaluar (0 de 18 fotogramas anotados con predicción: sin calibración automática).
- **Decisión**: esta es la cifra a batir en la fase 2 (comparativa A/B/C de detector y seguimiento). Hasta anotar el resto de clips no se eligen modelos con ella; se repite con cada clip revisado, y con el detector afinado la reproyección y el balón tendrán sentido.
