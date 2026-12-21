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
| RF-DETR Nano | 0,398 \| 0,411 \| 0,426 | 0,412 | 0,502 | 0,350 | 0,483 | 200 | 38,6 | 174 |
| RF-DETR Small | 0,428 \| 0,448 \| 0,443 | 0,440 | 0,538 | 0,371 | 0,493 | 191 | 34,5 | 197 |
| RF-DETR Base | 0,443 \| 0,446 \| 0,433 | 0,441 | 0,556 | 0,364 | 0,488 | 191 | 31,8 | 218 |
| RF-DETR Medium | 0,441 \| 0,424 \| 0,423 | 0,429 | 0,554 | 0,348 | 0,473 | 207 | 32,2 | 215 |
| RF-DETR Large | 0,438 \| 0,432 \| 0,446 | 0,439 | 0,538 | 0,373 | 0,472 | 201 | 30,0 | 242 |

Los fotogramas se pasan a RF-DETR en RGB. La primera tanda de la rama los pasaba en BGR (lo detectó la revisión de #159) y se repitió entera; las cifras de este informe son las de la repetición.

La cifra a batir de la línea base (`2026-12-18_detector-fotograma-original.md`, HOTA 0,264 \| 0,414 en los dos primeros clips revisados) se reproduce exactamente (0,264 en `bfl-zamora-1`, 0,414 en `domusa-caceres-1`).

- Todos los tamaños de RF-DETR superan a YOLOv8n en HOTA en los tres partidos (+0,08 a +0,11 de HOTA medio según el tamaño) y mejoran DetA (+0,09 a +0,14) e IDF1 (+0,08 a +0,10). Entre Small, Base, Medium y Large no hay orden estable: el HOTA medio queda entre 0,429 y 0,441 y el mejor tamaño cambia según el clip. Solo Nano se queda claramente atrás (0,412).
- El número de cambios de ID **no mejora** (161 → 191-207): el tracker no ha cambiado y la mejora viene de la detección (DetA), no de la asociación (AssA sube porque hay más cajas bien encontradas, no porque el tracker aguante más).
- Tiempo: Nano, Small, Base y Medium superan los 30 fps del pipeline medido (un partido de 40 min tarda ≈ 35 min con Small y ≈ 37 con Medium); Large (30,0 fps ≈ 40 min) no tiene margen. Lo medido es el pipeline de `scripts/predict_pipeline.py` **sin homografía** (sin proyección a pista, con emparejado por proximidad y sin el posprocesado calibrado): los fps no prueban que el análisis completo y calibrado quepa en el presupuesto, solo que el detector y el tracker no lo agotan. La medición usa la GPU compartida con otras aplicaciones (≈ 2,4 GB ocupados antes de empezar) y excluye el primer clip de cada tanda (incluye la carga del modelo).
- **Balón**: ningún candidato lo resuelve. Recall 0,00 (YOLOv8n no emite ninguna predicción de balón: «—» de precisión); con RF-DETR Small-Large 0,03-0,07 en `bfl-zamora-1` y 0,20-0,39 en los otros dos clips, con precisión alta cuando acierta (0,86-0,98 salvo Base en `bfl-zamora-1`, 0,21), y Nano 0,00-0,11. Es una mejora real pero insuficiente para estadísticas de balón: necesita un detector propio afinado (#21) más que un tamaño mayor.
- VRAM pico = máximo de memoria asignada por PyTorch (sin el contexto CUDA).

## B y C frente al presupuesto

| Candidato | Velocidad medida | Un partido de 40 min a 30 fps (72 000 fotogramas) | Memoria | ¿Cumple ≤ 40 min? |
|---|---|---|---|---|
| A: RF-DETR Small | 34,5 fps (pipeline sin homografía) | ≈ 35 min | 197 MiB pico de PyTorch | sí |
| B: RF-DETR + SAM 2.1 small | **1,97 fps** (60 fotogramas de `zamora-domusa-1`, 9 personas sembradas por RF-DETR Small en el fotograma 1, bf16, estado en CPU; sin resiembra) | ≈ 10 h | 1,1 GiB | no (×15) |
| C: SAM 3 solo | **0,4-0,5 fps** (1,9-2,9 s por fotograma, en esta misma máquina y con estos clips: 1 003 s para 352 fotogramas, 952 s para 494 y 1 307 s para 636) | ≈ 40 h | 3,4 GiB asignados en tramos de 40 fotogramas | no (×60) |

Ni muestreando a 10 fps entran (B ≈ 3,4 h, C ≈ 13 h). **B y C quedan fuera del producto** por tiempo, sea cual sea su calidad. SAM 3 en producción exigiría además una excepción de licencia en DECISIONS, que no se pide.

### Calidad de B y C: lo que no se puede concluir
- **B no se midió en calidad**: el spike mide solo velocidad y memoria. Una evaluación honesta exige resembrar por detector cada pocos fotogramas y filtrar trayectorias, y como ya no cabe en el presupuesto no se ha construido.
- **La puntuación de C no es comparable con la de A**: la verdad de referencia de los tres clips se creó corrigiendo a mano **esa misma pre-anotación de SAM 3**. Puntuada contra ella (HOTA 0,58 \| 0,86 \| 0,52; recall de balón 0,71 \| 1,00 \| 1,00) mide cuánto de su salida sobrevivió a la corrección, no su acierto sobre el vídeo. Se cita solo como techo sesgado y como evidencia de que SAM 3 es un buen profesor para anotar (#21), no como candidato.

## Límites de la medida
- Tres clips y 1 155 fotogramas puntuados: las diferencias de ±0,01-0,02 de HOTA entre Small, Base, Medium y Large no son concluyentes; la de YOLOv8n a cualquier RF-DETR sí (consistente en los tres partidos).
- Mismo tracker y mismos umbrales para todos: no se afinó el umbral de confianza por detector (RF-DETR podría preferir otro). El tracker es ByteTrack **sin apariencia** (no hay ReID); su evaluación sigue pendiente (#25).
- B y C se midieron con SAM 3 de `transformers` (`facebook/sam3`) y SAM 2.1 small; SAM 3.1 (Object Multiplex) no se evaluó.
- Ambos usan checkpoints COCO: no distinguen árbitro de jugador. Se compara contra YOLOv8n, el más pequeño de su familia; no se probó un YOLO mayor (AGPL: no sería producto).
- La extracción de colores de equipo sigue usando el detector YOLO: `pipeline/color_extraction.py` construye el suyo sin pasar por la factoría (a unificar en el issue de adopción).

## Decisión
- **Detector candidato a producto: RF-DETR Small** (Apache 2.0; +0,11 de HOTA medio sobre la línea base, igual que Base, Medium y Large dentro del ruido, y el más rápido de ellos a 34,5 fps; es también el tamaño por defecto de la configuración). Base y Medium quedan como alternativas sin ventaja medida; Large no deja margen de tiempo. La adopción como detector por defecto queda para un issue aparte, porque exige unificar la extracción de colores con la factoría y decidir qué hace el balón (`ball_model_path` solo existe para YOLO).
- **B y C no se adoptan** (presupuesto de tiempo); C sigue como herramienta de pre-anotación del banco, como hasta ahora.
- Siguiente medición que haría falta: RF-DETR afinado con el balón y los árbitros (#21) y un tracker con apariencia (#25), porque los cambios de ID no han mejorado.
