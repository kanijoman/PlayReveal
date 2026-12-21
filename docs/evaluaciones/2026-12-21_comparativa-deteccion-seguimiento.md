# Comparativa de detección y seguimiento: RF-DETR frente a YOLOv8n, y SAM 2.1 / SAM 3 frente al presupuesto de tiempo (#16)

Medido sobre los tres clips revisados del banco: `bfl-zamora-1` (244 fotogramas puntuados), `zamora-domusa-1` (494) y `domusa-caceres-1` (417); tres partidos distintos, mismo protocolo de `scripts/evaluate.py` que la línea base (HOTA/IDF1 de personas, balón por fotograma). Commit de la rama `feat/16-comparativa-deteccion-seguimiento` sobre `main` del 21/12/2026. Predicciones en `data/bench/predictions/comparativa/<candidato>/` (fuera de git; se regeneran con `scripts/predict_pipeline.py --backend … --clips …`).

## Presupuesto fijado antes de medir
Procesar un partido de 40 min en **≤ 40 min** en la RTX 5070 Laptop de 8 GB: a 30 fps son 72 000 fotogramas, es decir ≥ 30 fps de extremo a extremo (decodificación, detección, tracking y señales). Un candidato que no lo cumple queda fuera del producto aunque su calidad sea alta; puede seguir sirviendo de profesor para anotar o destilar (#21).

## Candidatos
- **YOLOv8n COCO** (línea base; AGPL, solo experimentación) con ByteTrack.
- **A**: RF-DETR Nano/Small/Base/Medium/Large (Apache 2.0, checkpoints COCO preentrenados, sin afinar) con el mismo ByteTrack y los mismos umbrales (confianza 0,45).
- **B**: RF-DETR inicia y SAM 2.1 (Apache 2.0, `sam2.1-hiera-small`) propaga máscaras. **Solo medida su velocidad** (ver más abajo).
- **C**: SAM 3 solo con prompts de texto (la pre-anotación cruda de `scripts/preannotate_sam.py`, sin correcciones). Licencia SAM License: solo anotar y entrenar.

## Resultado de A frente a la línea base

| Candidato | HOTA (`bfl-zamora-1` \| `zamora-domusa-1` \| `domusa-caceres-1`) | HOTA medio | DetA medio | AssA medio | IDF1 medio | IDSW (suma) | fps (clips 2-3) | VRAM pico (MiB) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 0,264 \| 0,321 \| 0,414 | 0,333 | 0,414 | 0,289 | 0,394 | 161 | 73,1 | 45 |
| RF-DETR Nano | 0,343 \| 0,339 \| 0,420 | 0,367 | 0,484 | 0,295 | 0,420 | 209 | 43,0 | 174 |
| RF-DETR Small | 0,413 \| 0,419 \| 0,434 | 0,422 | 0,517 | 0,357 | 0,469 | 187 | 39,6 | 197 |
| RF-DETR Base | 0,421 \| 0,421 \| 0,435 | 0,426 | 0,527 | 0,356 | 0,465 | 199 | 34,8 | 218 |
| RF-DETR Medium | 0,427 \| 0,452 \| 0,442 | 0,440 | 0,537 | 0,374 | 0,496 | 220 | 35,1 | 215 |
| RF-DETR Large | 0,437 \| 0,454 \| 0,445 | 0,445 | 0,527 | 0,390 | 0,488 | 199 | 33,0 | 242 |

La cifra a batir de la línea base (`2026-12-18_detector-fotograma-original.md`, HOTA 0,264 \| 0,414 en los dos primeros clips revisados) se reproduce exactamente (0,264 en `bfl-zamora-1`, 0,414 en `domusa-caceres-1`).

- Todos los tamaños de RF-DETR superan a YOLOv8n en HOTA en los tres partidos (+0,03 a +0,11 de HOTA medio según el tamaño) y mejoran DetA (+0,07 a +0,12) e IDF1 (+0,03 a +0,10). Medium y Large son mejores que Small en los tres clips, sin excepción; Large mejora a Medium en +0,005 de HOTA medio, dentro del ruido de tres clips.
- El número de cambios de ID **no mejora** (161 → 187-220): el tracker no ha cambiado y la mejora viene de la detección (DetA), no de la asociación (AssA sube porque hay más cajas bien encontradas, no porque el tracker aguante más).
- Tiempo: los cinco tamaños cumplen el presupuesto (≥ 30 fps en el pipeline completo); a 33-35 fps (Medium, Large) un partido de 40 min tarda unos 34-36 min, con poco margen. La medición es de extremo a extremo con la GPU compartida con otras aplicaciones (≈ 2,4 GB ocupados antes de empezar) y excluye el primer clip de cada tanda (incluye la carga del modelo).
- **Balón**: ningún candidato lo resuelve. Recall 0,00 (YOLOv8n no emite ninguna predicción de balón: «—» de precisión) y 0,00-0,13 con RF-DETR, con precisión alta cuando acierta (0,33-0,97). El balón necesita un detector propio afinado (#21), no un tamaño mayor.
- VRAM pico = máximo de memoria asignada por PyTorch (sin el contexto CUDA).

## B y C frente al presupuesto

| Candidato | Velocidad medida | Un partido de 40 min a 30 fps (72 000 fotogramas) | Memoria | ¿Cumple ≤ 40 min? |
|---|---|---|---|---|
| A: RF-DETR Medium | 35 fps de extremo a extremo | ≈ 34 min | 215 MiB pico de PyTorch | sí |
| B: RF-DETR + SAM 2.1 small | **1,97 fps** (60 fotogramas de `zamora-domusa-1`, 9 personas sembradas por RF-DETR Small en el fotograma 1, bf16, estado en CPU; sin resiembra) | ≈ 10 h | 1,1 GiB | no (×15) |
| C: SAM 3 solo | **0,4-0,5 fps** (1,9-2,9 s por fotograma, en esta misma máquina y con estos clips: 1 003 s para 352 fotogramas, 952 s para 494 y 1 307 s para 636) | ≈ 40 h | 3,4 GiB asignados en tramos de 40 fotogramas | no (×60) |

Ni muestreando a 10 fps entran (B ≈ 3,4 h, C ≈ 13 h). **B y C quedan fuera del producto** por tiempo, sea cual sea su calidad. SAM 3 en producción exigiría además una excepción de licencia en DECISIONS, que no se pide.

### Calidad de B y C: lo que no se puede concluir
- **B no se midió en calidad**: el spike mide solo velocidad y memoria. Una evaluación honesta exige resembrar por detector cada pocos fotogramas y filtrar trayectorias, y como ya no cabe en el presupuesto no se ha construido.
- **La puntuación de C no es comparable con la de A**: la verdad de referencia de los tres clips se creó corrigiendo a mano **esa misma pre-anotación de SAM 3**. Puntuada contra ella (HOTA 0,58 \| 0,86 \| 0,52; recall de balón 0,71 \| 1,00 \| 1,00) mide cuánto de su salida sobrevivió a la corrección, no su acierto sobre el vídeo. Se cita solo como techo sesgado y como evidencia de que SAM 3 es un buen profesor para anotar (#21), no como candidato.

## Límites de la medida
- Tres clips y 1 155 fotogramas puntuados: las diferencias de ±0,02 de HOTA entre Small, Base, Medium y Large no son concluyentes; la de YOLOv8n a cualquier RF-DETR sí (consistente en los tres partidos).
- Mismo tracker y mismos umbrales para todos: no se afinó el umbral de confianza por detector (RF-DETR podría preferir otro).
- Ambos usan checkpoints COCO: no distinguen árbitro de jugador. Se compara contra YOLOv8n, el más pequeño de su familia; no se probó un YOLO mayor (AGPL: no sería producto).
- La extracción de colores de equipo sigue usando el detector YOLO: `pipeline/color_extraction.py` construye el suyo sin pasar por la factoría (a unificar en el issue de adopción).

## Decisión
- **Detector candidato a producto: RF-DETR Medium** (Apache 2.0; +0,11 de HOTA medio sobre la línea base y dentro del presupuesto). Small es la alternativa si se necesita margen de tiempo (+0,09; 39,6 fps). La adopción como detector por defecto queda para un issue aparte, porque exige unificar la extracción de colores con la factoría y decidir qué hace el balón (`ball_model_path` solo existe para YOLO).
- **B y C no se adoptan** (presupuesto de tiempo); C sigue como herramienta de pre-anotación del banco, como hasta ahora.
- Siguiente medición que haría falta: RF-DETR afinado con el balón y los árbitros (#21) y un tracker con apariencia (#25), porque los cambios de ID no han mejorado.
