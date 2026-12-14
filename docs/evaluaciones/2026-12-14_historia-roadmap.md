# Historia: roadmap de las Olas 1 a 5 (abril de 2026)

> Copia íntegra del `ROADMAP.md` de la raíz tal como estaba el 27/04/2026, conservada como historia en la toma de control del 14/12/2026. Ya no es vigente: la hoja de ruta actual está en [ROADMAP.md](../ROADMAP.md) y la auditoría en [2026-12-14_auditoria-toma-de-control.md](2026-12-14_auditoria-toma-de-control.md). Las Olas 2 a 5 se sustituyen por las fases 1 a 7.

> Última actualización: 2026-04-27 (SIGNAL-01 ✅ cerrado: velocidad del balón corregida)
> Stack: Python 3.11 · FastAPI · SQLAlchemy/SQLite · React 18 · Vite · TailwindCSS · TanStack Query v5 · YOLOv8 · ByteTrack

---

## Estado general

| Ola | Objetivo | Estado |
|-----|----------|--------|
| Ola 1 — MVP Pipeline | Trayectorias fiables + UI end-to-end | ✅ Completada |
| Ola 1.5 — Calidad de tracking y detección | Reducir ID switches, filtrar FP, mejorar balón | ✅ Completada |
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
| ~~MODEL-01~~ | ~~`models/basketball.pt` no existe~~  | ✅ Resuelto — `models/basketball_ball.pt` entrenado; `ball_visibility_ratio=89.66%` |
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

### TRACK-02 — Tuning de ByteTrack ✅
✅ ID switches 191 → 45 (−76%). Umbrales ByteTrack ajustados: `activation=0.45`, `lost_buffer=60`, `match=0.4`.

### TRACK-01 — Interpolación de posiciones del balón ✅
✅ `interpolate_ball_positions()` en `phase1.py`: interpolación lineal, max velocity 20 m/s, max gap 60 frames. Visibilidad sintética 2% → 51%. Smoke test real pendiente de `basketball.pt`.

### DETECT-01 — Marcado court-boundary ✅
✅ Campo `is_in_court: bool` en `EnrichedTrackRecord`. Métricas y clustering usan solo registros dentro de cancha. Registros fuera-cancha conservados para Ola 3.

### DETECT-02 — Filtro de tracks cortos ✅
✅ `filter_short_tracks(records, min_track_frames)` elimina tracks con < 10 apariciones. `min_track_frames: int = 10` en `Phase1Config`.

### TEAM-01 — Auto-etiquetado de clusters con CLIP 🟡 Implementado

✅ `TeamClusterer.suggest_label(color)` añadido. Modelo `patrickjohncyh/fashion-clip` (lazy import, `transformers>=4.40`). 4 prompts → `[TEAM_A, TEAM_B, REFEREE, OTHER]`. `GET /games/{id}/teams` devuelve `suggested_label + suggestion_confidence`. UI pre-rellena el dropdown y muestra badge de confianza en púrpura.
- **Pendiente**: validar en partidos reales que la etiqueta sugerida es correcta en ≥ 80% de clusters.
- **Ficheros**: `playreveal/identification/team_clusterer.py`, `playreveal/api/schemas.py`, `playreveal/api/routers/teams.py`, `frontend/src/pages/TeamAssign.tsx`, `frontend/src/api/types.ts`

### TRACK-03 — Re-identificación por apariencia (ReID)

- ByteTrack pierde tracks en oclusiones — causa raíz residual del ID switching post-TRACK-02.
- Técnica: embedding OSNet / torchreid vs últimos embeddings conocidos; herencia de ID si distancia coseno < umbral.
- **Prerrequisito**: opcional — evaluar primero en vídeos > 500 frames.

### Criterios de aceptación de Ola 1.5

- [x] TRACK-02: ID switches reducidos ≥ 40% (− 76%: 191 → 45 · 2026-04-10)
- [x] DETECT-01: `is_in_court` calculado; `VideoQualityAnalyzer` excluye detecciones fuera de cancha
- [x] DETECT-02: `filter_short_tracks` elimina tracks con < `min_track_frames` apariciones
- [x] TRACK-01: `interpolate_ball_positions` implementada y validada con datos sintéticos (2% → 51%)
- [x] TEAM-01: implementado (CLIP fashion-clip, lazy import, UI badge) — precisión ≥ 80% pendiente de validación en partidos reales
- [x] MODEL-01 (deuda Ola 1): `basketball_ball.pt` entrenado (YOLOv8n, 50 épocas, RTX 3070, mAP50=0.993); `ball_visibility_ratio=89.66%` (≥50% ✅ · 2026-04-14)
  - Bug corregido: BALL detections bypassean ByteTrack (`min_hits`); `_BALL_TRACK_ID=-1` inyección directa en records
  - `PLAYREVEAL_BALL_MODEL_PATH=models/basketball_ball.pt` activo en `.env`
- [x] SIGNAL-01: velocidad del balón corregida (2026-04-27). `SignalDerivator` usaba `dt=1/fps` fijo → picos de 64 m/s en reapariciones tras oclusión. Fix: `real_dt = gap_frames / fps`; gaps > `max_gap_frames=10` resetean la velocidad a 0. 158 tests pasan.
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
