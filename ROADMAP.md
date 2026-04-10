# PlayReveal — Roadmap

> Última actualización: 2026-04-10
> Stack: Python 3.11 · FastAPI · SQLAlchemy/SQLite · React 18 · Vite · TailwindCSS · TanStack Query v5 · YOLOv8 · ByteTrack

---

## Estado general

| Ola | Objetivo | Estado |
|-----|----------|--------|
| Ola 1 — MVP Pipeline | Trayectorias fiables + UI end-to-end | 🟡 En progreso |
| Ola 1.5 — Calidad de tracking | Reducir ID switches + visibilidad de balón | 🔲 Pendiente |
| Ola 2 — Calibración automática | YOLO keypoints de cancha | 🔲 Pendiente |
| Ola 3 — Detección de eventos | Pase, intercepción, posesión | 🔲 Pendiente |
| Ola 4 — Motor táctico | Patrones, zonas, heat-maps | 🔲 Pendiente |
| Ola 5 — Plataforma | Multi-usuario, exportación avanzada, nube | 🔲 Pendiente |

---

## Ola 1 — MVP Pipeline

**Objetivo**: producir un fichero `timeline.json` con trayectorias anotadas en coordenadas de cancha por frame, accesible desde la UI end-to-end.

### Flujo de usuario completo

```
[NewGame] → upload vídeo + nombre de partida + nombres de equipos
     ↓
[Calibrate] → seleccionar puntos de control → preview homografía
     ↓
[TeamAssign] → extraer colores → asignar equipo a cada cluster
     ↓
[Analyze] → lanzar pipeline → barra de progreso
     ↓
[Report] → métricas de calidad + timeline + exportar CSV
```

---

### Funcionalidades implementadas ✅

| Área | Detalle |
|------|---------|
| `POST /games` | Subida de vídeo, validación MIME, límite 4 GB |
| `GET /games`, `GET /games/{id}` | Lista y detalle con clusters y calibración |
| `DELETE /games/{id}` | Borrado de partida |
| `GET /games/{id}/calibration/frames` | 6 thumbnails distribuidos al 5–95 % |
| `GET /games/{id}/calibration/frame` | Frame full-res JPEG |
| `POST /games/{id}/calibration/control-points` | Homografía, preview bird's-eye, error de reproyección |
| `DELETE /games/{id}/calibration` | Reseteo de calibración |
| Calibration profiles (bonus) | Guardar/aplicar/borrar perfiles reutilizables |
| `POST /games/{id}/teams/extract` | Extracción de colores (202 + background task) |
| `GET /games/{id}/teams/extract-status` | Polling de progreso de extracción |
| `GET /games/{id}/teams` | Lista de clusters con HSV y thumbnails |
| `POST /games/{id}/teams/assign` | Asignación de etiquetas por cluster |
| `POST /games/{id}/analysis/start` | Lanza `Phase1Pipeline` |
| `GET /games/{id}/analysis/status` | Polling de estado (0–100 %) |
| `Phase1Pipeline.run()` | VideoReader → Detector → Tracker → SignalDerivator → Exporter |
| `JerseyColorExtractor` | Prioridad: white > dark > cromático (KMeans k=2) |
| `TeamClusterer` | KMeans k=3 en espacio HSV |
| Frontend: Dashboard, NewGame, Calibrate, TeamAssign, Analyze | Implementados con i18n es/en |
| i18n completo | Tipo inferido de `es`; `en` con claves idénticas |

---

### Bugs críticos pendientes 🔴

#### BUG-01: Pipeline ignora la homografía de la BD

- **Síntoma**: el análisis produce trayectorias en píxeles (court_x=0, court_y=0) aunque el usuario haya calibrado la cancha.
- **Causa**: `Phase1Pipeline._load_transformer()` lee `cfg.homography_points_path` (fichero de config global), no el `ControlPointSet` de la partida concreta en la BD.
- **Estado**: ✅ RESUELTO (2026-04-09)
- **Fix**:
  1. Añadir parámetro `homography_matrix: np.ndarray | None = None` a `Phase1Pipeline.run()`.
  2. En `_load_transformer`, usar la matriz inyectada si no es `None`.
  3. En `analysis.py:_run_pipeline_task`, cargar `game.control_point_set.homography_matrix_json`, deserializarlo y pasarlo al pipeline.
- **Test de regresión**: `TestHomographyInjectedIntoPipeline` en `tests/unit/test_calibration_regression.py`.

#### BUG-02: Quality report no llega a la UI

- **Síntoma**: `Report.tsx` muestra "—" para todas las métricas de calidad.
- **Causa**: `AnalysisStatusResponse` no incluye `quality_report`; el fichero `quality_report.json` se guarda en disco pero no hay endpoint que lo sirva.
- **Estado**: ✅ RESUELTO (2026-04-09)
- **Fix**:
  1. Añadir `GET /games/{id}/analysis/quality-report` que lea `game.quality_report_path` y devuelva el JSON.
  2. En `Report.tsx`, hacer un `useQuery` separado contra el nuevo endpoint vía `getQualityReport(id)`.
- **Test de regresión**: `TestQualityReportEndpoint` en `tests/unit/test_calibration_regression.py`.

---

### Feature: nombres de equipo ✅ (2026-04-09)

Añadir `team_a_name` / `team_b_name` para que las etiquetas sean descriptivas en toda la UI.

| Capa | Cambio |
|------|--------|
| `playreveal/db/models.py` | `team_a_name: Mapped[str \| None]`, `team_b_name: Mapped[str \| None]` en `GameSession` |
| `playreveal/db/session.py` | `init_db()`: `ALTER TABLE ... ADD COLUMN` con `try/except` por columna para idempotencia |
| `playreveal/api/schemas.py` | Campos opcionales en `CreateGameRequest`, `GameResponse`, `GameDetailResponse` |
| `playreveal/api/routers/games.py` | Mapear campos en POST y GET |
| `frontend/src/api/types.ts` | `team_a_name?: string`, `team_b_name?: string` en `GameResponse`/`GameDetailResponse` |
| `frontend/src/i18n/translations.ts` | Claves `teamAName`, `teamBName`, `teamANamePlaceholder`, `teamBNamePlaceholder` en `es` y `en` |
| `frontend/src/pages/NewGame.tsx` | Dos inputs opcionales de texto (tras el nombre de partida) |
| `frontend/src/pages/TeamAssign.tsx` | Etiquetar clusters con `game.team_a_name ?? t("teamA")` |
| `frontend/src/pages/Dashboard.tsx` | Mostrar nombres de equipo bajo el nombre de partida |

---

### Funcionalidades pendientes (spec Ola 1) 🟡

#### Report page — incompleta

El spec pedía: timeline scrollable, event list, clip player, exportación.

| Elemento | Estado |
|----------|--------|
| Métricas de calidad | ✅ Resuelto (BUG-02) |
| Lista de eventos con timestamps del `timeline.json` | ✅ Track browser + proximidad (2026-04-10) |
| Reproductor de vídeo vinculado a timestamps | ✅ HTML5 video + seek on click (2026-04-10) |
| Botón exportar CSV (`tracks.csv`) | ✅ Enlace de descarga (2026-04-10) |

#### Progress tracking real

`_run_pipeline_task` actualiza el progreso de 0 → 100 en pasos reales: carga (5%), detección frame a frame (5–80%), exportación (88%), calidad (95%), completado (100%). Umbral de throttle: commit cada 5 puntos.

---

### Deuda técnica 🟢

| # | Problema | Ficheros afectados |
|---|----------|--------------------|
| DRY-01 | `_parse_hsv` duplicado en `games.py` y `teams.py` | → extraer a `playreveal/utils/serialization.py` |
| DRY-02 | `_kmeans_numpy` fallback dentro del router `teams.py` | → mover a `playreveal/utils/numpy_fallbacks.py` |
| CONV-01 | `cv2` importado a nivel de módulo en `calibration.py` | `playreveal/api/routers/calibration.py` |
| CONV-02 | `Analyze.tsx`: mutación `startAnalysis` sin `onError` | `frontend/src/pages/Analyze.tsx` |
| CONV-03 | `Dashboard.tsx`: mutación `deleteGame` sin `onError` | `frontend/src/pages/Dashboard.tsx` |

---

### Mejoras de baja prioridad 🔵

#### VIDEO-01: Transcodificación automática a MP4

- **Motivación**: el navegador solo puede reproducir H.264/MP4 y WebM de forma nativa. Archivos `.ts` (MPEG-TS) o `.mkv` no son reproducibles en la UI sin conversión previa.
- **Recomendación actual**: subir siempre archivos en `.mp4` o `.webm`. El pipeline los procesa y la UI los reproduce correctamente.
- **Implementación futura** (cuando sea necesario): llamar a `ffmpeg` vía `subprocess` en `_save_video` para transcodificar cualquier formato a H.264/AAC MP4. Requiere `ffmpeg` instalado en el sistema (`shutil.which("ffmpeg")` al arrancar para detectar disponibilidad). ~20 líneas en `playreveal/api/routers/games.py`.
- **Estado**: ⏸ Pospuesto — sin prioridad mientras se use MP4 como formato de entrada.

---

### Criterios de aceptación de Ola 1

- [ ] `pytest tests/ -q --no-cov` — todos los tests pasan
- [ ] `npm run build` en `frontend/` — sin errores de tipos
- [ ] Flujo end-to-end: crear partida con nombres de equipo → calibrar → asignar colores → analizar → ver métricas reales
- [ ] `timeline.json` contiene `court_x` / `court_y` con valores reales cuando se ha calibrado (no 0.0/0.0)
- [ ] `Report.tsx` muestra `total_frames`, `avg_detections_per_frame`, etc. con valores reales

---

## Ola 1.5 — Calidad de tracking y equipos

**Objetivo**: reducir el ID switching excesivo, mejorar la visibilidad del balón y automatizar la asignación de equipos.

**Motivación**: análisis realizados con vídeos cortos muestran ~1.2 switches/frame y visibilidad de balón del 1%. Con GPU disponible en el entorno de desarrollo, las técnicas de referencia del repositorio [abdullahtarek/basketball_analysis](https://github.com/abdullahtarek/basketball_analysis) son viables con coste de inferencia bajo.

### TRACK-02 — Tuning de ByteTrack ⚡ Quick win

- **Problema**: `track_activation_threshold=0.25` activa tracks tentative ruidosos; `lost_track_buffer=30` (1.2 s) es insuficiente para re-enlazar tras oclusión.
- **Fix**: subir umbrales en `playreveal/tracking/tracker.py` + `Phase1Config`:
  - `track_activation_threshold`: 0.25 → 0.45
  - `lost_track_buffer`: 30 → 60 (2.4 s a 25 fps)
  - `minimum_matching_threshold`: 0.3 → 0.4
- **Impacto estimado**: reducción 40–60% en ID switches.
- **Esfuerzo**: 30 min. Sin nueva dependencia.
- **Ficheros**: `playreveal/tracking/tracker.py`, `playreveal/config.py`

### TRACK-01 — Interpolación de posiciones del balón ⚡ Quick win

- **Problema**: visibilidad del balón del 1% porque YOLO genérico no detecta el balón en la mayoría de frames.
- **Técnica** (inspirada en `BallTracker.interpolate_ball_positions()`): tras el loop de detección, aplicar `pandas.Series.interpolate(method='linear')` sobre la secuencia de `court_pos` de tracks con `detection_class=BALL`, con filtro de velocidad máxima para eliminar falsos positivos.
- **Impacto estimado**: visibilidad del balón 1% → 60–80%.
- **Esfuerzo**: ~2 h. pandas ya disponible vía ultralytics; sin nueva dependencia.
- **Ficheros**: `playreveal/pipeline/phase1.py`, `playreveal/export/models.py`

### TEAM-01 — Auto-etiquetado de clusters con CLIP

- **Problema**: el usuario debe asignar manualmente etiquetas a los clusters de color (paso tedioso y propenso a error).
- **Técnica**: usar `patrickjohncyh/fashion-clip` (CLIP fine-tuneado en ropa) para clasificar cada cluster contra texto libre como `"white jersey"`, `"dark blue jersey"`, `"referee black and white"`. Con GPU local (~3–5 ms/crop) es viable en el paso de extracción de colores.
- **Flujo propuesto**: KMeans extrae clusters → CLIP sugiere etiqueta → UI muestra sugerencia pre-rellenada → usuario confirma o corrige.
- **Impacto**: eliminación del trabajo manual en ~80% de los casos.
- **Esfuerzo**: ½ día. Dependencia nueva: `transformers` (torch ya disponible vía ultralytics).
- **Ficheros**: `playreveal/identification/team_clusterer.py`, `playreveal/api/routers/teams.py`, `frontend/src/pages/TeamAssign.tsx`

### TRACK-03 — Re-identificación por apariencia (ReID)

- **Problema**: ByteTrack pierde tracks en oclusiones y asigna nuevos IDs — causa raíz del ID switching.
- **Técnica**: cuando ByteTrack emite un track nuevo, comparar su embedding de apariencia (OSNet / torchreid) contra los últimos embeddings conocidos. Si distancia coseno < umbral, heredar el ID anterior.
- **Impacto**: eliminación casi total del ID switching para vídeos de partido; crucial para vídeos cortos de sistema concreto.
- **Esfuerzo**: 3–5 días. Dependencia nueva: `torchreid` o `fastreid`.
- **Prerrequisito**: validar TRACK-02 primero; necesita vídeos reales de partido para calibrar umbrales de distancia coseno.
- **Ficheros**: `playreveal/tracking/tracker.py`, `playreveal/tracking/reid.py` (nuevo)

### Criterios de aceptación de Ola 1.5

- [ ] ID switches en vídeo de referencia reducidos ≥ 40% respecto a la línea base
- [ ] Visibilidad del balón ≥ 50% tras interpolación
- [ ] CLIP sugiere etiqueta correcta en ≥ 80% de los clusters en el dataset de prueba
- [ ] `pytest tests/ -q --no-cov` — todos los tests pasan

---

## Ola 2 — Calibración automática con YOLO keypoints

**Objetivo**: eliminar el paso manual de selección de puntos de control entrenando un modelo YOLO sobre keypoints de líneas de cancha.

**Motivación**: la calibración manual es el mayor punto de fricción del flujo. Un detector de keypoints entrenado sobre vídeos de baloncesto puede identificar automáticamente las intersecciones de líneas (esquinas, línea de tres, círculo central) y calcular la homografía sin intervención del usuario. Inspirado en repositorios como [Build-an-AI-ML-NBA-Basketball-Analysis-system](https://github.com/chikkalanagarupesh/Build-an-AI-ML-NBA-Basketball-Analysis-system-with-YOLO-OpenCV-and-Python) que implementan `court_keypoint_detector/` usando YOLO entrenado sobre keypoints de cancha.

### Componentes

| Componente | Detalle |
|------------|---------|
| Dataset | Anotar intersecciones de líneas en `models/roboflow_dataset/`. Exportar en formato YOLO Pose. |
| Entrenamiento | Fine-tune `YOLOv8-pose` con keypoints de cancha. Script en `scripts/train_court_keypoints.py`. |
| Inferencia | Nueva clase `CourtKeypointDetector` en `playreveal/court/keypoint_detector.py`. Método `detect(frame_bgr) -> list[CourtKeypoint]`. |
| Correspondencia | Mapeo automático keypoint → coordenada real usando template NBA (28.65 m × 15.24 m). |
| Fallback | Si confianza < `min_keypoints=6` con `confidence > 0.7`, redirigir al flujo manual. |
| API | `POST /games/{id}/calibration/auto` — retorna `HomographyPreviewResponse` como el flujo manual. |
| UI | Botón "Calibrar automáticamente" en `Calibrate.tsx`; resultado editable. |

### Criterios de aceptación de Ola 2

- [ ] `CourtKeypointDetector.detect()` retorna ≥ 6 keypoints con error < 3 px en el vídeo de prueba
- [ ] Botón auto-calibrar funciona end-to-end en la UI
- [ ] Fallback al flujo manual se activa cuando los keypoints son insuficientes
- [ ] Tests unitarios en `tests/unit/test_court_keypoint_detector.py`

---

## Ola 3 — Detección de eventos del juego

**Objetivo**: detectar automáticamente eventos clave (posesión, pase, intercepción, tiro) a partir de trayectorias y señales derivadas.

### Eventos a detectar

| Evento | Señal requerida | Módulo |
|--------|----------------|--------|
| Posesión de balón | Proximidad jugador–pelota < umbral | `playreveal/events/possession.py` |
| Pase | Transferencia de posesión entre jugadores del mismo equipo | `playreveal/events/pass_detector.py` |
| Intercepción | Transferencia de posesión entre equipos distintos | `playreveal/events/interception_detector.py` |
| Tiro | Proyección de pelota hacia el aro + desaceleración brusca | `playreveal/events/shot_detector.py` |
| Fuera de banda | Jugador fuera de `CourtBounds` | `playreveal/events/out_of_bounds.py` |

### Componentes nuevos

- `playreveal/events/` — módulo de eventos; cada detector es independiente (SRP).
- `GameTimeline` extendido con lista de `GameEvent(type, frame_idx, timestamp_s, player_ids, team_label)`.
- `GET /games/{id}/analysis/events` — endpoint paginado.
- `Report.tsx`: lista de eventos con filtros por tipo y equipo; clic en evento salta al segundo en el video player.

### Criterios de aceptación de Ola 3

- [ ] Detectores de posesión y pase funcionan con el vídeo de prueba
- [ ] Lista de eventos en `Report.tsx` muestra timestamps, tipo y equipo
- [ ] Tests en `tests/unit/test_event_detectors.py`

---

## Ola 4 — Motor táctico y visualización

**Objetivo**: inferir patrones tácticos (zonas de presión, formaciones, rotaciones defensivas) y visualizarlos.

### Funcionalidades

| Funcionalidad | Detalle |
|--------------|---------|
| Heat-maps de posición | Acumulación de posiciones por zona, normalizado por tiempo de posesión |
| Formaciones | Clasificación de la disposición media de los 5 jugadores (e.g. "1-4", "2-3") |
| Zonas de presión defensiva | Detectar colapso defensivo hacia el lado del balón |
| Shot chart | Mapa de tiros con resultado (depende de Ola 3) |
| Export avanzado | PDF con resumen táctico + bird's-eye con heat-maps |

### Módulos nuevos

- `playreveal/tactics/` — patrones tácticos.
- `playreveal/visualization/heatmap.py` — heat-maps PNG desde posiciones.
- `GET /games/{id}/tactics/heatmap?team=TEAM_A` — imagen PNG.
- `Report.tsx`: tab "Táctica" con heat-map interactivo.

---

## Ola 5 — Plataforma y escalabilidad

**Objetivo**: convertir el MVP local en una plataforma multiusuario.

| Funcionalidad | Detalle |
|--------------|---------|
| Autenticación | JWT + OAuth (Google). FastAPI-Users o equivalente. |
| Multi-tenancy | `user_id` FK en `GameSession`; aislamiento de datos por usuario. |
| Storage en nube | S3 / GCS para vídeos y outputs; presigned URLs. |
| Cola de tareas | Celery + Redis reemplaza `BackgroundTasks`; workers escalables. |
| PostgreSQL | Migrar de SQLite; Alembic para migraciones. |
| CI/CD | GitHub Actions: lint + test + build Docker en cada PR; deploy automático. |
| API pública | Documentación OpenAPI publicada; versionado de endpoints. |
