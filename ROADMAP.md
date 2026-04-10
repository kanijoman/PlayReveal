# PlayReveal — Roadmap

> Última actualización: 2026-04-10
> Stack: Python 3.11 · FastAPI · SQLAlchemy/SQLite · React 18 · Vite · TailwindCSS · TanStack Query v5 · YOLOv8 · ByteTrack

---

## Estado general

| Ola | Objetivo | Estado |
|-----|----------|--------|
| Ola 1 — MVP Pipeline | Trayectorias fiables + UI end-to-end | ✅ Completada |
| Ola 1.5 — Calidad de tracking y detección | Reducir ID switches, filtrar FP, mejorar balón | 🟡 En progreso |
| Ola 2 — Calibración automática + modelo mejorado | YOLO keypoints de cancha + dataset ball | 🔲 Pendiente |
| Ola 3 — Detección de eventos | Pase, intercepción, posesión | 🔲 Pendiente |
| Ola 4 — Motor táctico | Patrones, zonas, heat-maps | 🔲 Pendiente |
| Ola 5 — Plataforma | Multi-usuario, exportación avanzada, nube | 🔲 Pendiente |

---

## Ola 1 — MVP Pipeline

**Objetivo**: producir un fichero `timeline.json` con trayectorias anotadas en coordenadas de cancha por frame, accesible desde la UI end-to-end.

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

**Funcionalidades completadas** (API, pipeline, frontend y tests): games CRUD, calibration flow, calibration profiles, team extraction + clustering + assignment, Phase1Pipeline (detection→tracking→signals→export), quality metrics, analysis progress polling, Report page completa (métricas, track browser, video player con seek, CSV export), i18n es/en, team names feature.

### Deuda técnica pendiente

| # | Problema | Ficheros afectados |
|---|----------|--------------------|
| ~~DRY-02~~ | ~~`_kmeans_numpy` definida en el router `teams.py`~~ | ✅ Resuelto |
| MODEL-01 | `models/basketball.pt` no existe — smoke tests usan `yolov8n.pt` con 0% ball visibility | Ejecutar `scripts/download_models.py` (fine-tune sobre Roboflow v7) |
| VIDEO-01 | Transcodificación automática a MP4 (`.mkv`, `.ts` no reproducibles en navegador) | ⏸ Pospuesto — funciona con MP4/WebM como entrada |

### Criterios de aceptación de Ola 1

- [x] `pytest tests/ -q --no-cov` — todos los tests pasan (150 passed, 4 skipped · 2026-04-10)
- [x] `npm run build` en `frontend/` — sin errores de tipos (151 modules · 2026-04-10)
- [x] Smoke tests con vídeo real (`tests/smoke/test_phase1_smoke.py`) — pipeline completo sobre LIGA FEMENINA 2 Jornada 23 (2026-04-10)
- [x] Cobertura de tests ≥ 80% (`--cov-fail-under=80`) — **82.7%** (1510 líneas cubiertas · 2026-04-10)
- [ ] Flujo end-to-end manual: crear partida → calibrar → asignar colores → analizar → ver métricas reales
- [ ] `timeline.json` contiene `court_x` / `court_y` con valores reales (no 0.0/0.0) cuando se ha calibrado
- [ ] `Report.tsx` muestra `total_frames`, `avg_detections_per_frame`, etc. con valores reales
- [ ] MODEL-01: `models/basketball.pt` generado y smoke test valida `ball_visibility_ratio > 0`

---

## Ola 1.5 — Calidad de tracking y detección

**Objetivo**: reducir el ID switching excesivo, filtrar detecciones espurias (público, banquillo), mejorar la visibilidad del balón y automatizar la asignación de equipos.

**Motivación**: análisis realizados con vídeos cortos muestran ~1.2 switches/frame y visibilidad de balón del 1%. Sin filtrado geométrico, el público y el banquillo contaminan las métricas y el clustering de equipo. Con GPU disponible en el entorno de desarrollo, las técnicas de referencia del repositorio [abdullahtarek/basketball_analysis](https://github.com/abdullahtarek/basketball_analysis) son viables con coste de inferencia bajo.

**Línea base** (vídeo LIGA FEMENINA 2, 157 frames, `yolov8n.pt`): `track_id_switch_count`: 191 · `ball_visibility_ratio`: 1.27%

### TRACK-02 — Tuning de ByteTrack ✅ Completado

- **Problema**: `track_activation_threshold=0.25` activa tracks tentative ruidosos; `lost_track_buffer=30` (1.2 s) es insuficiente para re-enlazar tras oclusión.
- **Fix aplicado**: umbrales en `playreveal/tracking/tracker.py` + `Phase1Config`:
  - `track_activation_threshold`: 0.25 → 0.45
  - `lost_track_buffer`: 30 → 60 (2.4 s a 25 fps)
  - `minimum_matching_threshold`: 0.3 → 0.4
- **Resultado real**: ID switches 191 → 45 (−76%, objetivo era ≥ 40%).
- **Ficheros**: `playreveal/tracking/tracker.py`, `playreveal/config.py`

### TRACK-01 — Interpolación de posiciones del balón ✅ Completado

- **Problema**: visibilidad del balón del 1% porque YOLO genérico no detecta el balón en la mayoría de frames.
- **Técnica aplicada**: función pura `interpolate_ball_positions()` en `phase1.py` que aplica interpolación lineal entre detecciones reales del balón, con filtro de velocidad máxima (20 m/s) y gap máximo (60 frames).
- **Resultado**: test unitario valida visibilidad 2% → 51% en datos sintéticos. Con `basketball.pt` entrenado el smoke test validará ≥ 50%.
- **Dependencia nueva**: `pandas>=2.0` añadida a `pyproject.toml`.
- **Ficheros**: `playreveal/pipeline/phase1.py`

### DETECT-01 — Marcado court-boundary ✅ Completado

- **Problema**: tracks del público, banquillo y entrenadores contaminaban métricas y clustering de equipo.
- **Técnica aplicada**: nuevo campo `is_in_court: bool` en `EnrichedTrackRecord`. Cuando hay homografía, se calcula comparando `court_pos` contra `COURT_LENGTH_M × COURT_WIDTH_M`. Sin homografía, `True` por defecto. `VideoQualityAnalyzer` usa solo registros `is_in_court=True` para `avg_detections_per_frame` y `track_id_switch_count`. Los registros fuera de cancha **se conservan** en el timeline para que Ola 3 detecte el evento “fuera de banda”.
- **Ficheros**: `playreveal/export/models.py`, `playreveal/pipeline/phase1.py`, `playreveal/metrics/quality.py`

### DETECT-02 — Filtro de tracks cortos ✅ Completado

- **Problema**: tracks con < 10 apariciones son casi siempre ruido (persona que cruza el plano de cámara, reflejo).
- **Técnica aplicada**: nueva función pura `filter_short_tracks(records, min_track_frames)` en `phase1.py`. Nuevo campo `min_track_frames: int = 10` en `Phase1Config`. El filtro se aplica tras `interpolate_ball_positions()` antes de construir el `GameTimeline`.
- **Ficheros**: `playreveal/config.py`, `playreveal/pipeline/phase1.py`

### TEAM-01 — Auto-etiquetado de clusters con CLIP

- **Problema**: el usuario debe asignar manualmente etiquetas a los clusters de color.
- **Técnica**: usar `patrickjohncyh/fashion-clip` para clasificar cada cluster contra texto libre (`"white jersey"`, `"dark blue jersey"`, etc.). KMeans extrae clusters → CLIP sugiere etiqueta → UI muestra sugerencia pre-rellenada → usuario confirma o corrige.
- **Impacto**: eliminación del trabajo manual en ~80% de los casos.
- **Esfuerzo**: ½ día. Dependencia nueva: `transformers`.
- **Ficheros**: `playreveal/identification/team_clusterer.py`, `playreveal/api/routers/teams.py`, `frontend/src/pages/TeamAssign.tsx`

### TRACK-03 — Re-identificación por apariencia (ReID)

- **Problema**: ByteTrack pierde tracks en oclusiones — causa raíz residual del ID switching post-TRACK-02.
- **Técnica**: cuando ByteTrack emite un track nuevo, comparar su embedding de apariencia (OSNet / torchreid) contra los últimos embeddings conocidos. Si distancia coseno < umbral, heredar el ID anterior.
- **Esfuerzo**: 3–5 días. Dependencia nueva: `torchreid` o `fastreid`.
- **Prerrequisito**: opcional — evaluar primero si los switches post-TRACK-02 son ≤ 0.3/frame en vídeos > 500 frames.
- **Ficheros**: `playreveal/tracking/tracker.py`, `playreveal/tracking/reid.py` (nuevo)

### Criterios de aceptación de Ola 1.5

- [x] TRACK-02: ID switches reducidos ≥ 40% (− 76%: 191 → 45 · 2026-04-10)
- [x] DETECT-01: `is_in_court` calculado; `VideoQualityAnalyzer` excluye detecciones fuera de cancha
- [x] DETECT-02: `filter_short_tracks` elimina tracks con < `min_track_frames` apariciones
- [x] TRACK-01: `interpolate_ball_positions` implementada y validada con datos sintéticos (2% → 51%)
- [ ] MODEL-01 (deuda Ola 1): `basketball.pt` entrenado; smoke test valida `ball_visibility_ratio ≥ 0.50`
- [ ] TEAM-01: CLIP sugiere etiqueta correcta en ≥ 80% de clusters
- [ ] TRACK-03 (opcional): ≤ 0.3 switches/frame en vídeo > 500 frames
- [ ] `pytest tests/ -q --no-cov` — todos los tests pasan

---

## Ola 2 — Calibración automática + modelo mejorado

**Objetivo**: eliminar el paso manual de selección de puntos de control entrenando un modelo YOLO sobre keypoints de líneas de cancha, y mejorar simultáneamente el modelo de detección del balón ampliando el dataset Roboflow.

**Motivación**: la calibración manual es el mayor punto de fricción del flujo. La sesión de labeling en Roboflow se aprovecha para añadir ~300 anotaciones de balón ocluido/borroso (20% del esfuerzo, alto impacto en `ball_visibility_ratio`).

### Componentes

| Componente | Detalle |
|------------|---------|
| Dataset keypoints | Anotar intersecciones de líneas en `models/roboflow_dataset/`. Exportar en formato YOLO Pose. |
| Dataset balón | En la misma sesión de labeling, añadir ~300 anotaciones de balón ocluido, borroso y pequeño (mejora `basketball.pt`). |
| Entrenamiento | Fine-tune `YOLOv8-pose` con keypoints de cancha. Script en `scripts/train_court_keypoints.py`. |
| Inferencia | Nueva clase `CourtKeypointDetector` en `playreveal/court/keypoint_detector.py`. Método `detect(frame_bgr) -> list[CourtKeypoint]`. |
| Correspondencia | Mapeo automático keypoint → coordenada real usando template FIBA (28 m × 15 m). |
| Fallback | Si confianza < `min_keypoints=6` con `confidence > 0.7`, redirigir al flujo manual. |
| API | `POST /games/{id}/calibration/auto` — retorna `HomographyPreviewResponse` como el flujo manual. |
| UI | Botón "Calibrar automáticamente" en `Calibrate.tsx`; resultado editable. |

### Criterios de aceptación de Ola 2

- [ ] `CourtKeypointDetector.detect()` retorna ≥ 6 keypoints con error < 3 px en el vídeo de prueba
- [ ] `basketball.pt` mejorado: `ball_visibility_ratio ≥ 0.50` en smoke test sin interpolación
- [ ] Botón auto-calibrar funciona end-to-end en la UI
- [ ] Fallback al flujo manual se activa cuando los keypoints son insuficientes
- [ ] Tests unitarios en `tests/unit/test_court_keypoint_detector.py`

---

## Ola 3 — Detección de eventos del juego

**Objetivo**: detectar automáticamente eventos clave (posesión, pase, intercepción, tiro) a partir de trayectorias y señales derivadas.

**Prerrequisito**: `ball_visibility_ratio ≥ 30%` en el vídeo de referencia para los eventos que dependen del balón (posesión, pase, intercepción, tiro). El evento “fuera de banda” ya está disponible en el timeline gracias al campo `is_in_court=False` añadido en DETECT-01.

### Eventos a detectar

| Evento | Señal requerida | Módulo | Notas |
|--------|----------------|--------|-------|
| Posesión de balón | Proximidad jugador–pelota < umbral | `playreveal/events/possession.py` | Requiere ball visibility ≥ 30% |
| Pase | Transferencia de posesión entre jugadores del mismo equipo | `playreveal/events/pass_detector.py` | Requiere ball visibility ≥ 30% |
| Intercepción | Transferencia de posesión entre equipos distintos | `playreveal/events/interception_detector.py` | Requiere ball visibility ≥ 30% |
| Tiro | Proyección de pelota hacia el aro + desaceleración brusca | `playreveal/events/shot_detector.py` | Requiere ball visibility ≥ 30% |
| Fuera de banda | `is_in_court=False` en `EnrichedTrackRecord` (disponible desde DETECT-01) | `playreveal/events/out_of_bounds.py` | Sin prerequisito adicional |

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
