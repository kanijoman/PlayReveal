# Arquitectura (para Claude)
Estado vigente del código. La dirección futura está en [ROADMAP.md](ROADMAP.md) y el detalle de percepción en [VISION.md](VISION.md).

## Mapa del documento
- Visión general -> capas y flujo de una partida.
- Paquetes `playreveal/` -> qué hace cada uno (tabla).
- API -> routers y endpoints.
- Persistencia -> SQLite, tablas, migraciones, ficheros de salida.
- Configuración y entorno -> `Phase1Config`, variables `PLAYREVEAL_*`.
- Frontend -> estructura (detalle en UI.md).
- Arquitectura objetivo -> hacia dónde va (resumen; fases en ROADMAP).

## Visión general
`frontend/` (React, Vite :5173) → API FastAPI (`playreveal/api`, :8000) → dominio (`playreveal/<etapa>`) → SQLite (`playreveal.db`) + ficheros en `outputs/<game_id>/`.
Flujo de una partida: crear partida (subir vídeo) → calibrar (puntos de control a mano o perfil guardado → homografía) → extraer colores y asignar equipos → lanzar análisis (`Phase1Pipeline` en `BackgroundTasks`) → informe (calidad, línea temporal, CSV).
El pipeline procesa frame a frame: `VideoReader` → `FramePreprocessor` → `PlayerDetector` → `MultiObjectTracker` → `CourtCoordinateTransformer` → `SignalDerivator` → `EnrichedTrackRecord` en memoria → interpolación del balón y filtro de tracks cortos → `TrackExporter` (JSON + CSV) → `VideoQualityAnalyzer`.

## Paquetes `playreveal/`
| Paquete | Responsabilidad | Ficheros clave |
|---|---|---|
| `playreveal/ingestion` | lectura del vídeo con muestreo a `target_fps` (`effective_fps` y `effective_total_frames` describen el flujo que se procesa; `frames_delivered` y `missing_ratio` dicen lo que se leyó de verdad, y un contenedor sin fps falla con `VideoReadError` en vez de suponer 25; `grab()` avanza sin decodificar los fotogramas que el muestreo descarta y `retrieve()` solo convierte los entregados) y `ProcessedFrame` (el redimensionado a `target_frame_size` es perezoso: solo lo paga el detector serverless) | `video_reader.py`, `preprocessor.py` |
| `playreveal/detection` | inferencia YOLO (modelo principal + modelo de balón opcional) o Roboflow serverless; mapeo de clases por nombre exacto (`class_names.py`, tabla compartida por ambos detectores: «baseball bat» o «football helmet» no son balón) | `detector.py`, `class_names.py`, `failures.py`, `models.py` |
| `playreveal/tracking` | identidades entre frames con ByteTrack de supervision | `tracker.py`, `play_filter.py`, `ball_state.py`, `models.py` |
| `playreveal/court` | modelo de cancha FIBA (28 × 15 m, origen esquina inferior izquierda), puntos de referencia FIBA con nombre, homografía desde puntos de control, transformación píxel → metros | `models.py`, `landmarks.py`, `homography.py`, `coordinates.py` |
| `playreveal/signals` | velocidad, aceleración, rumbo, parado; pares por proximidad | `derivator.py` |
| `playreveal/identification` | color de camiseta (HSV), clustering de equipos (KMeans) y sugerencia de etiqueta con fashion-CLIP | `color_extractor.py`, `team_clusterer.py`, `hsv.py` (matemática circular del tono), `models.py` |
| `playreveal/export` | modelos de salida (`EnrichedTrackRecord`, `GameTimeline`) y exportación JSON/CSV | `models.py`, `track_exporter.py` |
| `playreveal/metrics` | informe de calidad (detecciones por frame, cambios de ID, visibilidad del balón) | `quality.py` |
| `playreveal/pipeline` | orquestación de la fase 1, interpolación del balón, filtro de tracks cortos, color dominante de las camisetas de un vídeo (muestreo por saltos, sin BD ni HTTP) | `phase1.py`, `color_extraction.py` |
| `playreveal/evaluation` | banco de evaluación: manifiesto de clips (sumas de control, partido, derechos), anotaciones de verdad de referencia, formato de predicciones de un candidato, métricas (HOTA/IDF1/MOTA con `trackers`, balón, reproyección, eventos), informe, adaptador de la línea temporal del pipeline a predicciones, escrituras atómicas de los ficheros del banco (todos o ninguno), detección de tramos de vídeo congelado (pausas, emisión atascada) que los segmentos aún puntuarían como directo, pre-anotación con SAM 3, puente con CVAT (plantilla de la pista y borrador de sus puntos) avisos de coherencia de las anotaciones (atributos y nodos de pista desviados) (también más árbitros o jugadores a la vez de los que admite el reglamento, cajas de persona duplicadas y roles que los atributos contradicen) sugerencias de fusión de tracks cortados y enlaces de identidad (tracks que son la misma persona, aplicados al importar y reconocidos por la firma de su primera caja porque CVAT renumera los ids); los avisos y sugerencias solo leen las anotaciones, nunca las modifican y perfilado por etapa del pipeline (tiempos, GPU, cuota de Python frente al presupuesto de tiempo real); el pipeline no depende de él | `bench.py`, `annotations.py`, `predictions.py`, `metrics.py`, `report.py`, `pipeline_adapter.py`, `preannotation.py`, `sam_runner.py`, `cvat.py`, `cvat_template.py`, `court_draft.py`, `cvat_court.py`, `court_check.py`, `consistency.py`, `merge_hints.py`, `links.py`, `atomic.py`, `errors.py`, `frozen.py`, `profiling.py` |
| `playreveal/visualization` | vista cenital y overlay de depuración | `bird_eye_view.py`, `debug_overlay.py` |
| `playreveal/db` | modelos SQLAlchemy y sesión | `models.py`, `session.py` |
| `playreveal/api` | aplicación FastAPI, dependencias, esquemas Pydantic, routers y la tarea en segundo plano de la extracción de colores | `main.py`, `schemas.py`, `extraction_task.py`, `routers/` |
| `playreveal/utils` | serialización y fallbacks numpy etiquetados | `serialization.py`, `numpy_fallbacks.py` |

## API
Prefijos en cada router (`playreveal/api/routers/`); todos los endpoints son síncronos salvo la subida de vídeo.
| Router | Prefijo | Endpoints |
|---|---|---|
| `games` | `/games` | `POST` (multipart: vídeo + nombre + equipo analizado + nombres; `def`, no bloquea el bucle; el fichero debe abrirse como vídeo o 422, y si falla algo —413 incluido— no queda la carpeta de la partida), `GET`, `GET /{id}`, `DELETE /{id}` (409 con análisis o extracción en curso; mueve la carpeta a `.deleting-*` antes de borrar la fila, y si los ficheros están en uso responde 409 y la partida queda intacta) |
| `calibration` | `/games/{id}/calibration` | `GET /frames` (candidatos; 422 si no se puede leer ninguno), `GET /frame`, `POST /control-points` (homografía con RANSAC en metros, `reprojection_error` = peor error al dejar un punto fuera, `validated`, `outlier_indices` y vista cenital), `DELETE`, `POST /apply-profile/{profile_id}` (422 si la resolución del perfil no es la del vídeo) |
| `calibration_profiles` | `/calibration-profiles` | `GET`, `POST`, `DELETE /{id}` (perfiles de calibración reutilizables por pabellón) |
| `teams` | `/games/{id}/teams` | `POST /extract` (202, `BackgroundTasks`), `POST /extract-cancel`, `GET /extract-status` (`IDLE`, `RUNNING`, `DONE`, `ERROR` o `CANCELLED`, más `extraction_error`), `GET` (`extraction_run_id` + clusters + sugerencia; sin `extraction_run_id` mientras corre una extracción, porque aún tiene los clusters de la anterior), `POST /assign` (exige el `extraction_run_id` visto: si hubo otra extracción responde 409 y no cambia nada) |
| `analysis` | `/games/{id}/analysis` | `POST /start` (202, `BackgroundTasks`), `GET /status`, `GET /report`, `GET /quality-report` |

### Máquina de estados de la partida
`playreveal/api/transitions.py` es la única tabla de movimientos: `Action` → estados desde los que se permite. `UPLOADED → TEAM_ASSIGNMENT` (calibrar) `→ READY` (todos los clusters asignados) `→ ANALYZING → DONE | FAILED`; `FAILED` se reintenta. Cada endpoint que cambia el estado llama a `claim(...)`, un único `UPDATE … WHERE status IN (…)` cuyo `rowcount` decide, de modo que dos peticiones simultáneas no pasan la misma comprobación (404 si no existe, 409 con `detail` legible si el estado no lo permite). Salvo `FAILED`, `ANALYZING` bloquea todo (calibrar, asignar, extraer, borrar) y una extracción en curso bloquea analizar, asignar, borrar la calibración y borrar la partida. Asignar toma el bloqueo de escritura antes de leer los clusters, de modo que el estado destino (`READY` o `TEAM_ASSIGNMENT`) se calcula sobre datos que nadie más puede cambiar; una cancelación pedida justo antes de publicar gana en el mismo `UPDATE`.
- **Calibración manual** (`playreveal/court/homography.py`, `Phase1Config.calibration`): RANSAC con umbral `ransac_threshold_m` (0,3 m, en metros de pista) marca los clics que no casan; `validated` lo decide el backend: error dejando cada punto fuera ≤ `max_leave_one_out_error_m` (0,5 m) y ≥ 5 puntos (con 4 el ajuste es exacto y no se puede verificar). Ambos umbrales son provisionales hasta afinarlos con los keypoints de pista del banco.
- **Pasos del análisis**: `analysis_current_step` es una clave de `playreveal/pipeline/steps.py` (`AnalysisStep`), nunca texto; la web la traduce. Las fechas (`created_at`) salen en UTC con zona (`UtcDatetime`).
- **Extracción de colores**: `start_extraction` genera un `extraction_run_id`; la tarea solo escribe mientras `game.extraction_run_id` sea el suyo (cancelar y relanzar deja a la anterior sin publicar nada). Volver a extraer en `READY`/`DONE` está permitido y **descarta el análisis** (borra `timeline_path`, informe de calidad y campos de análisis, estado `TEAM_ASSIGNMENT`); la web pide confirmación. Los clusters se reemplazan en una transacción y `(game_id, cluster_index)` es único (índice creado por `init_db`, que primero deduplica).
- **Fallos de extracción**: ninguna excepción se disfraza de éxito. Un fallo (`ExtractionError`, `ModelLoadError` o inesperado) deja `extraction_status="ERROR"` con `extraction_error` legible y conserva los clusters anteriores y el análisis; no hay clusters de relleno negros.
- **Reinicio del servidor**: el `lifespan` llama a `reconcile_interrupted`: `ANALYZING` huérfano pasa a `FAILED` (`analysis_errors`) y una extracción `RUNNING` a `ERROR` (`extraction_error`).
- **Calibración**: la vista previa se calcula antes de persistir; si falla, no se guarda nada.
- No existe el estado `CALIBRATING` (nunca se asignaba).

## Persistencia
- **SQLite** `playreveal.db` (ignorado por git); `playreveal/db/session.py:init_db` hace `create_all` y aplica `ALTER TABLE` a mano para columnas añadidas (deuda: Alembic, épica de la fase 2).
- Tablas (`playreveal/db/models.py`): `game_sessions` (estado, progreso de análisis y de extracción, rutas de salida, nombres de equipo), `team_clusters` (color dominante HSV en JSON, etiqueta, miniaturas), `control_point_sets` (puntos, homografía, error, `validated`, `frame_width`/`frame_height`: la homografía está en píxeles de esa resolución), `calibration_profiles` (con su resolución; `NULL` en los anteriores a #123).
- **Ficheros**: vídeos subidos y `outputs/<game_id>/` con `timeline.json`, CSV, informe de calidad y miniaturas (todo ignorado por git).

## Configuración y entorno
- `playreveal/config.py`: `Phase1Config` inmutable con todos los umbrales (modelo, fps objetivo, tamaño de frame, ByteTrack, calidad, señales, equipos, almacenamiento, banco); `get_config()` la crea una vez y lee `.env`. Los umbrales que dependen del fps van en **segundos** (`ball_interp_max_gap_s`, `signal_max_gap_s`, `BallContactConfig`, `PlayFilterConfig`) y `seconds_to_frames(s, fps)` los convierte sin redondear hacia arriba; `JerseyColorConfig` reúne los umbrales de selección de píxeles del color de camiseta. Cada campo tiene que leerse fuera de `config.py`: `tests/test_config_fields_used.py` (AST) falla con un campo sin uso, y el camino es cablearlo o borrarlo. `EvaluationConfig`: umbrales de las métricas del banco (IoU, radio del balón, tolerancia de eventos). `PreannotationConfig`: modelo SAM 3, prompts → clase, tamaño de tramo, IoU de empalme de ids, topes de objetos y de VRAM, tamaño máximo por clase, tolerancia de fotogramas clave para CVAT y los umbrales de los avisos al importar (`court_node_deviation_px`, `merge_max_gap_frames`, `merge_max_shift_heights`, `duplicate_iou`, `duplicate_min_frames`, `duplicate_min_share`, `max_referees_on_court`, `max_players_on_court`, `max_balls_on_court`).
- Variables: `PLAYREVEAL_MODEL_PATH`, `PLAYREVEAL_BALL_MODEL_PATH`, `PLAYREVEAL_BENCH_DIR` (banco de evaluación, por defecto `data/bench`), `PLAYREVEAL_CALIBRATION_RANSAC_M` y `PLAYREVEAL_CALIBRATION_MAX_ERROR_M` (umbrales de la calibración manual), `PLAYREVEAL_DROP_OUT_OF_PLAY` (`false` desactiva el filtro de personas fuera de juego) y `PLAYREVEAL_PLAY_MARGIN_M` (margen de la pista en metros), `PLAYREVEAL_BALL_MIN_CONTACT_S`/`PLAYREVEAL_BALL_GAP_S`/`PLAYREVEAL_BALL_MARGIN_FRAC` (contacto del balón con el portador), `ROBOFLOW_MODEL_ID` + `ROBOFLOW_API_KEY` (detector serverless opcional); `ROBOFLOW_*` también para descargar el dataset (`scripts/download_models.py`). Ejemplo en `.env.example`.
- Dispositivo automático: `cuda` > `mps` > `cpu`.

## Frontend
`frontend/src`: `pages/` (Dashboard, NewGame, GameDetail, Calibrate, TeamAssign, Analyze, Report), `components/` (Layout, FramePicker, CourtPointPicker), `court/` (catálogo de puntos de referencia), `lib/` (lógica pura con test: geometría del canvas, veredicto de calibración, etiquetas de enums), `api/` (cliente Axios con interceptor de `detail`, hooks TanStack Query, tipos), `i18n/` (es/en). Detalle en [UI.md](UI.md).

## Arquitectura objetivo
Procesamiento por lotes y por etapas reejecutables con artefactos Parquet: ingesta (fichero/URL → MP4 CFR) → planos y repeticiones → detección → calibración por frame → tracking → equipos → dorsales → marcador + alineación con el PBP oficial → métricas → eventos → táctica → paquete de salida versionado. Worker con cola persistente en lugar de `BackgroundTasks`; su interfaz es la frontera de un worker en la nube. Integración con BasketLab por contratos (entrada: plantilla, PBP, SHOTCHART; salida: paquete). Fases y épicas en [ROADMAP.md](ROADMAP.md); contratos en [DATA_FORMATS.md](DATA_FORMATS.md).
