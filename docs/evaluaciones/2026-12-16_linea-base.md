# Evaluación en el banco: pipeline actual (YOLOv8n COCO + ByteTrack)

Frames: los puntuados (solo juego en directo si el clip tiene planos anotados). Reproyección: error en metros (frames evaluados/anotados). — = sin verdad o sin predicción.

## Partido bfl-zamora

| Clip | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Balón R/P | Reproy. media/p90 (m) | Eventos F1 | fps | VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bfl-zamora-1 | 352 | 0.104 | 0.077 | 0.143 | 0.127 | 0.004 | 11 | 0.000/0.000 | —/— (0/18) | — | 35.0 | 40 |

## Partido domusa-caceres

| Clip | Frames | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Balón R/P | Reproy. media/p90 (m) | Eventos F1 | fps | VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domusa-caceres-1 | 417 | 0.215 | 0.271 | 0.175 | 0.240 | 0.288 | 60 | 0.000/0.000 | —/— (0/20) | — | 60.6 | 50 |

## Sin evaluar

- bfl-zamora-2: sin anotar
- bfl-zamora-3: sin anotar
- bfl-zamora-4: sin anotar
- bfl-zamora-5: sin anotar
- zamora-domusa-1: sin anotar

## Contexto y decisión
- **Commit**: 741d638. **Candidato**: el mismo que la [línea base del 15/12](2026-12-15_linea-base.md) (`yolov8n.pt` COCO, AGPL: solo experimentación, + ByteTrack, cámara fija sin calibración). Predicciones en `data/bench/predictions/linea-base` (no versionadas).
- **Datos**: ahora hay **2 de 7 clips y 2 de 3 partidos** con verdad revisada. `domusa-caceres-1` es el primer clip de emisión: 636 fotogramas, de los que se puntúan 417 (directo 1-349 y 569-636; repetición 371-546 y cortinillas 350-370 y 547-568 excluidas con `segments.json`). Los tracks de jugadores que vuelven tras la repetición se unieron con enlaces de identidad (`links.json`: 3+65 Domusa #21, 62+66 Domusa #12).
- **Lectura**: en emisión el detector COCO rinde más que en cámara fija: HOTA 0,215 (DetA 0,271, AssA 0,175), IDF1 0,240, MOTA 0,288, frente a HOTA 0,104 de `bfl-zamora-1`; sigue habiendo 60 cambios de identidad en 417 fotogramas, y el balón 0/0 (COCO no lo detecta). Reproyección sin evaluar: 0 de 20 fotogramas anotados con predicción (sin calibración por frame; las 20 anotaciones de pista no se pueden puntuar todavía).
- **Decisión**: la cifra a batir en la fase 2 pasa a ser el par (0,104 | 0,215); con solo dos clips no se eligen modelos. Se repite con cada clip revisado.
