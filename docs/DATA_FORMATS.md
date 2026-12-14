# Formatos de datos (para Claude)
Formatos que produce y consume PlayReveal: la línea temporal actual, el modelo de cancha, y los contratos con BasketLab (entrada y salida).

## Mapa del documento
- Coordenadas de cancha -> sistema de referencia y unidades.
- Línea temporal actual (`timeline.json` y CSV) -> campos y límites.
- Informe de calidad -> campos.
- Contrato de entrada desde BasketLab -> documento de partido FEB/FBCYL (plantilla, PBP, SHOTCHART).
- Contrato de salida (paquete de vídeo) -> diseño previsto.
- Banco de evaluación -> formato de anotaciones (previsto, fase 1).

## Coordenadas de cancha
- Pista FIBA de 28 m × 15 m (`COURT_LENGTH_M`, `COURT_WIDTH_M` en `playreveal/court/models.py`).
- `CourtPoint(x_m, y_m)`: origen en la esquina inferior izquierda de la vista cenital; x a lo largo, y a lo ancho, en metros.
- Una posición sin calibración es `(0.0, 0.0)` y todo registro cuenta como dentro de pista: no confundir con una posición real.

## Línea temporal actual (`timeline.json` y CSV)
`GameTimeline` (`playreveal/export/models.py`): `video_path`, `processed_at` (UTC), `fps`, `total_frames`, `records[]`, `proximity_records[]`. `fps` y `total_frames` son los del flujo **procesado** (remuestreado a `target_fps`), igual que `frame_idx`: el tiempo de un registro es `frame_idx / fps`, no el del vídeo original.
- `EnrichedTrackRecord`: `track_id` (−1 = balón inyectado), `frame_idx`, `timestamp_ms`, `bbox` (píxeles del frame original), `court_pos`, `confidence` (0,5 en registros de balón interpolados), `track_state`, `detection_class` (`PLAYER`/`BALL`), `velocity_ms`, `acceleration_ms2`, `heading_deg`, `is_stationary`, `is_in_court`.
- `ProximityRecord`: `track_id_a`, `track_id_b`, `frame_idx`, `timestamp_ms`, `distance_m` (pares a ≤ `proximity_max_distance_m`).
- CSV: una fila por registro con `court_x_m`, `court_y_m` y los campos escalares.
- **Límites**: un solo fichero en memoria (no escala a un partido completo); sin identidad de jugador ni equipo por registro; los registros de balón en vuelo tienen posición falsa (VISION).

## Informe de calidad
`QualityReport` (`playreveal/metrics/quality.py`): `total_frames`, `avg_detections_per_frame`, `frames_below_min_players`, `track_id_switch_count`, `ball_visibility_ratio`, `avg_track_confidence`, `lost_track_ratio`; `is_acceptable(config)` aplica los umbrales de `Phase1Config`. Solo cuenta registros dentro de pista.

## Contrato de entrada desde BasketLab
PlayReveal **lee** el documento de partido que BasketLab ya almacena; la referencia de campos es `docs/DATA_FORMATS.md` del repositorio BasketLab (secciones FEB y FBCYL). Lo que se usa:
- **FEB**: `HEADER` (equipos, fecha), `BOXSCORE.PLAYER[]` (`id`, `no` = dorsal, `name`, `min` en **segundos**), `PLAYBYPLAY.LINES` (cuarto, tiempo **restante**, equipo, jugador, tipo de evento; las asistencias son una línea que sigue a la canasta), `SHOTCHART.SHOTS[]` (`m` acierto, `t` tiempo restante, `x`/`y` en % de la pista completa 0-100, `team`, `player` = dorsal, `quarter`). Periodos de 10 min y prórrogas de 5.
- **FBCYL**: `stats.teams[].players[]` (`dorsal`, `inOutsList` con precisión de 1 minuto), `moves[]` (`period`, `min`/`sec` = tiempo **restante**), tiros con coordenadas.
- El adaptador (fase 3) convierte ambos a un modelo interno único (eventos con periodo, reloj restante en segundos, equipo, dorsal, tipo; plantilla; tiros con x/y en metros) y se prueba con documentos reales capturados como fixtures. Cualquier cambio de BasketLab en estos campos rompe el contrato: se fija con vectores de prueba.

## Contrato de salida (paquete de vídeo, previsto en la fase 4)
- Directorio versionado con `manifest.json` (versión de esquema, partido FEB/FBCYL enlazado, vídeo de origen y su hash, versiones de modelos, cobertura por etapa) y tablas Parquet: tracks por frame (con identidad resuelta), eventos anclados al vídeo, métricas por jugador (con cobertura), posesiones y etiquetas tácticas.
- BasketLab lo consumirá sin depender del código de PlayReveal: el esquema y unos vectores de contrato son la interfaz.

## Banco de evaluación (previsto en la fase 1)
- Vídeos y anotaciones fuera de git, con un manifiesto versionado (origen, derechos de uso, partido FEB, sumas de control).
- Tracks en formato MOT con dorsal y equipo; keypoints de cancha sobre la plantilla FIBA; intervalos de plano y repetición; balón y aro por frame; PBP oficial del partido.
- Separación por partido entre entrenamiento y evaluación.
