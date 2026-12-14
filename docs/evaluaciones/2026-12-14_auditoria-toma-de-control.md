# Auditoría de toma de control (14/12/2026)

Origen: revisión completa del proyecto al retomarlo tras siete meses parado (código, documentación, tests, GitHub, entorno local), contrastada con el estado del arte en visión por computador para deporte a diciembre de 2026. Las cifras son del 14/12/2026 sobre `main` = `80ff87f`.

Decisiones derivadas (14/12/2026), registradas en [DECISIONS.md](../DECISIONS.md):
- Repositorio aparte, producto de la suite BasketLab, integrado por contratos.
- Prioridad: vídeo de emisión tipo FEB TV.
- Solo modelos y librerías permisivos; VLM local; sin APIs externas de LLM (SAM 3.x para anotar y entrenar).
- Cómputo local primero, worker preparado para la nube.
- Modelo de trabajo de BasketLab/AportIQ.

Los hallazgos se convirtieron en issues dentro de épicas (`gh issue list --label epic`). Las referencias `archivo:línea` son las del commit citado.

## Mapa del documento
- Diagnóstico -> stack, código, percepción, tests, documentación, GitHub, entorno.
- Evaluación de viabilidad -> qué es alcanzable y con qué límites, por objetivo del producto.
- Evaluación del stack y modernización -> versiones y modelos actuales.
- Integración con BasketLab -> monorepo frente a repo aparte.
- Hoja de ruta revisada -> fases (sustituye a las Olas 2-5).
- Fuentes.

## Diagnóstico

**Stack real**
- Python 3.11, FastAPI, SQLAlchemy 2 + SQLite, pydantic 2; Ultralytics YOLOv8 (AGPL-3.0), supervision (ByteTrack), OpenCV, scikit-learn, transformers (fashion-CLIP).
- Web: React 18.3, Vite 5.4, TypeScript 5.6, Tailwind 3.4, TanStack Query 5, React Router 7, vitest 2. Es el mismo stack que BasketLab, que tampoco ha pasado a React 19 ni a Tailwind 4.
- Tamaño: 10 commits (08/04-27/04/2026), 116 ficheros versionados, unas 11.700 líneas de Python y TypeScript.

**Código y percepción**
- Pipeline por frame: YOLOv8 → ByteTrack (solo IoU) → homografía → señales → línea temporal. La orquestación está limpia (SRP, configuración inmutable, imports perezosos), pero tiene supuestos que impiden la nueva dirección:
  - Homografía única por vídeo (`playreveal/pipeline/phase1.py:369`): incompatible con la emisión. Tampoco se detectan cortes de plano ni repeticiones.
  - No hay identidad de jugador (ni dorsales ni plantilla). Las estadísticas por jugador, que son el objetivo principal, son imposibles hoy.
  - El balón se proyecta con la homografía del suelo (`playreveal/court/coordinates.py:22`, `foot_point`). En vuelo su posición en cancha es falsa: es la causa de fondo de los picos de velocidad que SIGNAL-01 solo suavizó. Además no pasa por el tracker (`track_id = -1`) y se interpola en línea recta sobre el plano.
  - Toda la línea temporal vive en memoria como objetos pydantic (`phase1.py:194`) y se exporta en un único JSON (`:301`). Un partido de 40 min son unos 60.000 frames y más de 700.000 registros: no escala. Y sin etapas cacheadas, cambiar un paso obliga a reprocesar todo.
  - ByteTrack se crea con `frame_rate=25` fijo (`playreveal/tracking/tracker.py:35`, `:47`). Con vídeo a otro fps, el búfer de pérdida dura un tiempo real distinto del configurado.
- Procesamiento con `BackgroundTasks` dentro de la API (`playreveal/api/routers/analysis.py:104`, también la extracción de colores): sin cola ni reanudación, y un reinicio pierde el trabajo.
- Migraciones con `ALTER TABLE` a mano (`playreveal/db/session.py:29`).
- Equipos por KMeans sobre HSV con sugerencia fashion-CLIP (`playreveal/identification/team_clusterer.py:82`), sin validar en partidos reales.
- Detector Roboflow serverless (`playreveal/detection/detector.py:210`): depende de red y de una clave.

**Medición**
- No hay verdad de referencia. Las métricas de calidad son indirectas (cambios de ID, `ball_visibility_ratio`) y los ajustes de la Ola 1.5 se midieron sobre 157 frames de un solo partido.
- El modelo de balón declaró mAP50 = 0,993 con 50 épocas sobre unas 420 imágenes. Con frames del mismo partido en train y en val, esa cifra apunta a fuga. No mide generalización.

**Tests**
- 158 tests (unitarios, funcionales y 2 smoke con vídeo real), cobertura medida del 82,7 % el 10/04/2026. Resultado en esta máquina: ver «Estado de la suite».
- `tests/unit/test_calibration_regression.py` tiene 2.271 líneas (64 tests), más de cuatro veces el umbral.

**Documentación**
- `README.md` de una línea. `ROADMAP.md` como diario de las olas, con criterios de la Ola 1 sin marcar (el flujo E2E manual con valores reales nunca se validó del todo). `.github/copilot-instructions.md` hacía de CLAUDE.md.
- No había docs de arquitectura, formatos, operaciones ni decisiones.

**GitHub y CI**
- Repositorio público, sin issues, PRs, etiquetas propias ni protección de `main`. Sin ningún workflow de CI.
- `uvicorn.log` (110 KB) y `curl_out.txt` versionados, aunque el log está en `.gitignore`.

**Entorno local**
- Máquina nueva: no había `.venv`. El modelo `basketball_ball.pt` y el dataset de Roboflow se quedaron en el equipo anterior (ignorados por git).
- GPU RTX 5070 Laptop (Blackwell, sm_120, 8 GB). Se instaló torch 2.14.1+cu130 y `torch.cuda.is_available()` devuelve `True`.

## Evaluación de viabilidad
| Objetivo | Viabilidad con emisión FEB TV | Condición o límite |
|---|---|---|
| Vídeo indexado por jugada (cada evento del PBP con su instante) | **Alta** | OCR del marcador de la emisión (reloj, tanteo, periodo) + PBP oficial de BasketLab. Es lo de más valor por esfuerzo |
| Identidad de jugador | **Media-alta** | Dorsales con VLM local, restringidos a la plantilla y a los 5 en pista según los cambios del PBP. Los dorsales no siempre se ven: se vota por track y se resuelve a lo largo del partido |
| Estadísticas físicas (distancia, velocidad, sprints) | **Media** | Solo de quien está en plano y con calibración por frame. Se publican con cobertura (% del tiempo en pista observado) y no se extrapolan sin marcarlo. Con cámara fija sería alta |
| Tiempo con balón, toques | **Media** | Necesita un modelo de posesión jugador-balón y separar balón en mano de balón en vuelo |
| Tiros con posición | **Alta** | Se cruzan con el SHOTCHART oficial, que además valida la calibración |
| PBP automático | **Alta** como enriquecimiento del oficial; **media** solo con visión | La alineación da etiquetas automáticas para entrenar detectores de eventos |
| Sistemas ofensivos y coberturas defensivas | **Media-baja a corto plazo** | Depende de tracks e identidad fiables durante posesiones enteras; la emisión pierde jugadores fuera de plano. Un enfoque realista: búsqueda de posesiones similares y sistemas nombrados por el entrenador con pocos ejemplos |
| Entrada por URL | **Alta técnicamente** | yt-dlp + ffmpeg. Los derechos de uso del vídeo descargado no están resueltos (misma cautela que BasketLab #637) |

Conclusión: el producto es viable si se reorienta. En lugar de reconstruir todo desde la visión, **el vídeo enriquece y valida el PBP oficial**, y se mide desde el principio con un banco anotado. La percepción actual (cámara fija, sin identidad) no sirve para el objetivo y hay que rehacerla. La orquestación, la API y la web se reaprovechan.

## Evaluación del stack y modernización
| Componente | Hoy | Estado del arte (12/2026) | Decisión |
|---|---|---|---|
| Detección | YOLOv8 (AGPL) | RF-DETR (Apache 2.0, ICLR 2026; detección, segmentación y keypoints en preview), YOLO26 (AGPL, 01/2026) | RF-DETR afinado para emisión |
| Segmentación/seguimiento | ByteTrack por IoU | SAM 3 (11/2025) y SAM 3.1 con Object Multiplex (03/2026): detección, segmentación y tracking por prompts de texto; SAM 2.1 (Apache) | comparativa A/B/C; SAM 3.1 para pre-anotar y destilar |
| Calibración | homografía manual única | keypoints de cancha + homografía por frame (patrón de los pipelines de Roboflow y de la literatura de SoccerNet) | keypoints permisivos + RANSAC suavizado |
| Equipos | HSV + KMeans + fashion-CLIP | embeddings SigLIP + UMAP + KMeans (pipeline de baloncesto de Roboflow, 2025) | SigLIP |
| Dorsales | — | VLM pequeños (SmolVLM2, Qwen3-VL 2B/4B/8B, Apache) o clasificadores sobre recortes | VLM local restringido a la plantilla |
| Comprensión de vídeo | — | Qwen3-VL (vídeo largo con marcas de tiempo); datasets que alinean posesiones de emisión con el PBP oficial (PL-NBA, BasketballBench, 2026) | VLM local opcional en táctica; alineación con el PBP como núcleo |
| PyTorch | — | 2.14 con CUDA 13.0 (Blackwell soportado desde la 2.7) | torch cu130 |
| Web | React 18 / Vite 5 / Tailwind 3 | React 19 / Vite 7 / Tailwind 4 disponibles | se mantiene alineado con BasketLab |
Licencias: Ultralytics es AGPL-3.0 y los pesos afinados heredan la licencia, así que usarlo en un servicio comercial obliga a publicar el código o a pagar licencia. SAM 3 usa una licencia propia de Meta, comercial con restricciones. Detalle en [VISION.md](../VISION.md).

## Integración con BasketLab
- **Sinergia**: los partidos de FEB TV son partidos FEB. BasketLab ya tiene su PBP (cuarto y tiempo restante), plantilla con dorsales y SHOTCHART con coordenadas. Es la palanca principal de identidad, verdad de referencia y etiquetas.
- **Monorepo, descartado por ahora**:
  - PlayReveal necesita GPU y PyTorch (gigas de dependencias), que harían más pesado un CI de 10-18 min.
  - Necesita un servicio de procesamiento, cuando BasketLab eliminó su servidor de API (#1199).
  - Compartiría la regla de un solo PR abierto con BasketLab Talent, que tiene prioridad hasta abril de 2027.
- **Elegido**: repositorio aparte con el mismo modelo de trabajo y dos contratos (entrada: documento de partido FEB/FBCYL; salida: paquete de vídeo versionado), con el preset de diseño de BasketLab en la web. La fusión se reevalúa cuando BasketLab consuma la salida (fase 7).

## Hoja de ruta revisada (sustituye a las Olas 2-5 del roadmap anterior)
| Fase | Contenido |
|---|---|
| 0 | Toma de control (este documento, docs, CI, GitHub, entorno) |
| 1 | Banco de evaluación de FEB TV con verdad de referencia y línea base |
| 2 | Modernización de la percepción (comparativa A/B/C, etapas + Parquet + worker, planos, calibración por frame, RF-DETR, SigLIP) |
| 3 | Alineación con el PBP oficial e identidad |
| 4 | Estadísticas por jugador (con cobertura) y paquete de salida |
| 5 | PBP automático |
| 6 | Análisis táctico |
| 7 | Integración en la suite BasketLab |
| Transversal | Ingesta por URL y transcodificación; worker en la nube aplazado |
Detalle y criterios de cierre en [ROADMAP.md](../ROADMAP.md).

## Estado de la suite (14/12/2026, esta máquina)
Primera ejecución en el entorno nuevo, con las versiones más recientes porque `pyproject.toml` no acotaba nada:
- **pytest**: 143 pasan, 15 fallan y 6 se saltan, en 75 s, con cobertura del 80,6 %. Los 15 fallos tienen la misma causa: supervision 0.31 sacó `ByteTrack` al paquete aparte `trackers` (`AttributeError` en `playreveal/tracking/tracker.py:31`).
- **ruff**: 30 errores (orden de imports, anotaciones entre comillas, nombres, un `TeamLabel` sin importar).
- **mypy**: 8 errores (nombres no definidos en anotaciones, stubs de pandas, `type: ignore` sobrantes).
- **eslint**: 2 errores (`catch` vacíos en `frontend/src/i18n/index.tsx`).
- **vitest** (5 tests) y **build** del frontend: en verde.

Corrección en la fase 0, sin cambio de comportamiento: `supervision<0.31` hasta migrar a `trackers` (fase 2), `constraints.txt` con las versiones de un entorno que funciona (también en el CI), y arreglos de lint y tipos. Además se vio que sin pesos el detector devuelve lotes vacíos en silencio (issue en la fase 2).

## Fuentes
- Roboflow, «How to Detect, Track, and Identify Basketball Players with Computer Vision»: https://blog.roboflow.com/identify-basketball-players/
- Roboflow, «How to Build Jersey Number Recognition for Sports»: https://roboflow.com/blog/jersey-number-recognition-for-sports
- RF-DETR, documentación y keypoints: https://rfdetr.roboflow.com/latest/ y https://blog.roboflow.com/real-time-keypoint-detection-with-rf-detr/
- Licencia de YOLO26: https://roboflow.com/model-licenses/yolo26 y https://docs.ultralytics.com
- Meta, SAM 3 y notas de SAM 3.1: https://ai.meta.com/blog/segment-anything-model-3 y https://raw.githubusercontent.com/facebookresearch/sam3/main/RELEASE_SAM3p1.md
- Licencia de SAM 3: https://roboflow.com/model-licenses/segment-anything-3 y https://huggingface.co/facebook/sam3/blob/main/LICENSE
- Qwen3-VL: https://github.com/qwenlm/qwen3-vl
- PL-NBA (arXiv 2608.19646) y «Towards Comprehensive Basketball Understanding» (arXiv 2608.23435), sin verificar en detalle.
- Soporte de Blackwell en PyTorch: https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099
