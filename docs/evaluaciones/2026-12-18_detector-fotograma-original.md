# Detector sobre el fotograma original y decodificación sin los fotogramas descartados (#114)

Medido sobre los dos clips revisados del banco (`bfl-zamora-1`, 244 fotogramas puntuados; `domusa-caceres-1`, 417), `yolov8n.pt` COCO (AGPL: solo experimentación) y la misma verdad de referencia que [la medición del tracker](2026-12-18_tracker-matching.md). Dos partidos distintos.

## Cambio
- El detector local recibe el fotograma original (`predict(frame, imgsz=640)`). Antes se redimensionaba a 1280×720 sin conservar la proporción y Ultralytics volvía a hacer su letterbox; los dos clips medidos (`bfl-zamora-1`, 1794×944, y `domusa-caceres-1`, 1796×940) se aplastaban un 6-7 %. Las cajas vuelven en píxeles originales y ya no se reescalan.
- El redimensionado de `ProcessedFrame` pasa a ser perezoso: solo lo paga el detector serverless.
- El lector usa `grab()` para los fotogramas que el muestreo descarta y `retrieve()` solo para los que entrega.

## Resultado

| Clip | | HOTA | DetA | AssA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|---|---|---|
| bfl-zamora-1 | antes (lote 2) | 0.280 | 0.230 | 0.346 | 0.332 | 0.121 | 29 |
| bfl-zamora-1 | tras #114 | 0.264 | 0.222 | 0.322 | 0.312 | 0.124 | 35 |
| domusa-caceres-1 | antes (lote 2) | 0.413 | 0.487 | 0.354 | 0.519 | 0.559 | 52 |
| domusa-caceres-1 | tras #114 | 0.414 | 0.498 | 0.347 | 0.515 | 0.577 | 50 |

Tiempo por fotograma (`scripts/profile_pipeline.py`, mismos dos clips, misma máquina, `main` frente a la rama):

| Etapa | antes (ms) | tras #114 (ms) |
|---|---:|---:|
| preprocesado | 1,36 | 0,01 |
| detección (modelo) | 8,03 | 8,11 |
| decodificación | 3,42 | 3,40 |
| total | 14,60 | 13,08 |

## Lectura y decisión
- **Rendimiento**: el preprocesado desaparece (−1,35 ms por fotograma, −10 % del total; factor de tiempo real 2,29 → 2,56). La decodificación no cambia porque estos clips se procesan a su fps nativo (paso 1): la ganancia de `grab()` solo aparece con emisión a 50 fps procesada a 25, que el banco no incluye todavía.
- **Calidad**: mixta y pequeña. `domusa-caceres-1` no cambia (HOTA +0,001); `bfl-zamora-1` (1794×944, cerca de 1,9:1, no 16:9; `domusa-caceres-1`, 1796×940, tampoco lo es) baja 0,016 de HOTA (AssA −0,024, 6 cambios de identidad más). La ejecución es determinista (repetir da cifras idénticas), así que la diferencia es real, pero con 244 fotogramas de un clip no distingue un efecto de una variación de la entrada.
- **Decisión**: se mantiene el cambio, por la corrección (un vídeo vertical se deformaría ×3) y por el tiempo, y la cifra a batir en la fase 2 pasa a ser el par **(0,264 | 0,414)**, el del pipeline actual. Se repite con el tercer clip revisado: si `bfl-zamora` sigue por debajo, se evalúa `detector_imgsz` (por ejemplo 800) junto con la comparativa de #16, no aquí.
