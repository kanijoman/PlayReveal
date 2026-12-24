# Percepción y modelos (para Claude)
Qué hace hoy cada etapa de visión, con sus umbrales, la dirección acordada para la emisión FEB TV y la política de licencias. Los umbrales viven en `playreveal/config.py` y, los de la pista y la cámara, en `playreveal/config_court.py`; aquí se explican.

## Mapa del documento
- Estado actual por etapa -> detección, tracking, balón, calibración, señales, equipos, calidad.
- Límites conocidos de la percepción actual -> lo que no funciona y por qué.
- Dirección: emisión FEB TV -> etapas objetivo y candidatos de modelo.
- Comparativa de detección y seguimiento -> candidatos A/B/C y criterio.
- Calibración por frame: línea base de propagación -> medida de #20.
- Calibración automática: una cámara por partido -> cómo se encuentra y se sigue sin puntos manuales (#187).
- Modelo de líneas de la pista -> qué ve, a qué tamaño y qué no ve (#173).
- Licencias -> qué se puede usar en el producto y qué solo para experimentar.
- Hardware -> GPU de desarrollo y presupuesto de memoria.
- Rendimiento -> palancas, artefactos de inferencia y perfilado.

## Estado actual por etapa
**Detección** (`playreveal/detection/detector.py`)
- YOLOv8 (Ultralytics) con carga perezosa: modelo principal (`PLAYREVEAL_MODEL_PATH`, COCO por defecto) y modelo de balón opcional (`PLAYREVEAL_BALL_MODEL_PATH`), del que solo se toman las detecciones `BALL`.
- Mapeo de clases por nombre (`player`/`person`/`referee` → `PLAYER`; `ball` → `BALL`); fallback COCO 0/32. Árbitros y jugadores no se distinguen.
- El detector local recibe el **fotograma original** (`predict(frame, imgsz=detector_imgsz)`, 640 por defecto): el letterbox de Ultralytics conserva la proporción y las cajas vuelven en píxeles originales, sin reescalar. Antes se aplastaba a 1280×720 y luego se volvía a escalar (un clip 1794×944 se deformaba un 6 %, uno vertical ×3; #114). El detector de Roboflow sigue recibiendo el fotograma redimensionado.
- `confidence_threshold = 0.45`. Los modelos se cargan antes del primer frame (`PlayerDetector.load()`): unos pesos ausentes o corruptos paran el análisis con `ModelLoadError`. Un fallo de inferencia en un frame devuelve un lote vacío (no rompe el pipeline) pero se cuenta (`FailureTally`, primer error con traceback): el pipeline lo anota en `errors` y, por encima de `max_failed_frame_ratio` (0,1) de los fotogramas, el análisis falla en vez de terminar en DONE con una línea temporal vacía. Una caja degenerada (ancho o alto ≤ 0) se descarta sola, no vacía su fotograma (#103).
- `RfDetrPlayerDetector` (`rfdetr_detector.py`, `detector_backend = "rfdetr"`): RF-DETR Nano-Large (Apache 2.0) con los checkpoints COCO (persona 1, balón 37), mismo contrato que el detector YOLO (`load()` temprano con `ModelLoadError`, `detect()` que no lanza, `FailureTally`). Los pesos se buscan en `rfdetr_weights_dir` y **nunca se descargan durante un análisis** (`scripts/fetch_rfdetr_weights.py --size …` los baja a propósito; dependencia opcional `pip install -e ".[rfdetr]"`). `build_detector` (`factory.py`) elige entre YOLO, RF-DETR y Roboflow. **Medido** (`docs/evaluaciones/2026-12-21_comparativa-deteccion-seguimiento.md`): HOTA medio 0,333 (YOLOv8n) → 0,440 Small (Base, Medium y Large 0,429-0,441, sin diferencia concluyente) en tres partidos y 34,5 fps en el pipeline sin homografía; el balón mejora (recall 0,20-0,39 en dos de los tres clips) pero no basta. Aún no es el detector por defecto: la extracción de colores y `ball_model_path` siguen siendo solo YOLO.
- `RoboflowPlayerDetector`: alternativa por API serverless (necesita red y `ROBOFLOW_API_KEY`).

**Tracking** (`playreveal/tracking/tracker.py`)
- ByteTrack de supervision: `track_activation_threshold = 0.45` (confianza mínima para abrir un track: el tracker pasa a la librería el valor menos 0,1 porque ByteTrack suma 0,1 internamente), `lost_track_buffer = 60`, `minimum_matching_threshold = 0.8` (`tracker_matching_threshold`: **coste máximo** `1 − IoU·confianza`, no un IoU mínimo; con 0,4 una caja quieta por debajo de 0,6 de confianza nunca continuaba, #96), `frame_rate` = fps efectivo del flujo procesado (`VideoReader.effective_fps`). Solo IoU, sin apariencia (sin ReID).
- Medido en LF2 (157 frames, 10/04/2026): cambios de ID 191 → 45 tras el ajuste.

**Balón** (`playreveal/tracking/ball_interpolation.py`)
- No pasa por el tracker (`MultiObjectTracker` descarta las detecciones `BALL`): por frame se une a sus tracks la de mayor confianza con `track_id = -1` (`TrackFrame.with_ball`), un único registro `BALL` por fotograma (#97).
- `interpolate_ball_positions`: interpolación lineal de la posición en pista **y de la caja** entre dos detecciones del mismo plano con posición (sin calibración, o en el aire, no la hay) si el hueco es ≤ `ball_interp_max_gap_s` (2,4 s) y la velocidad implícita ≤ `ball_interp_max_speed_ms` (20 m/s). Los registros llevan `interpolated = true`: no cuentan en la visibilidad del balón ni en las predicciones del banco (#104).
- El modelo de balón anterior (`basketball_ball.pt`, YOLOv8n, 50 épocas, mAP50 = 0,993, visibilidad 89,7 %) no está en esta máquina; su mAP sugiere fuga entre train y val.

**Calibración** (`playreveal/court`)
- **Automática**: una cámara por partido, encontrada en el vídeo sin puntos manuales (sección de abajo).
- **A mano, si la pista no se encuentra**: homografía única por vídeo desde ≥ 4 puntos de control elegidos en un frame (o un perfil guardado por pabellón de la misma resolución), que solo vale mientras la cámara no se mueva. RANSAC en metros descarta el clic que no casa y la calibración se valida con el error dejando un punto fuera (≥ 5 puntos; con 4 no es verificable).
- Posición en cancha = `foot_point` (centro inferior de la caja) proyectado al plano del suelo, sin redondear a píxel y en float64; nadie la tiene por encima del horizonte. Una sola proyección vectorizada por fotograma (`tracks_to_court`) que reutilizan las señales y los pares por proximidad (#111). `is_in_court` marca lo que cae fuera de 28 × 15 m.

**Señales** (`playreveal/signals/derivator.py`)
- Velocidad y aceleración con `dt` real entre apariciones. No tienen velocidad (`null`, no 0; #144) el primer registro de un track, el que sigue a un hueco mayor que `signal_max_gap_s` (0,4 s) o a un corte de plano y el que no tiene posición; el siguiente no calcula aceleración contra ella (#105). Parado si < 0,3 m/s. Pares a menos de 4 m. **Límite**: entre un fotograma y el siguiente manda el temblor de la caja, así que el 4-5 % de las velocidades pasa de 9 m/s y la distancia sale un 50-70 % de más (#194).
- **Tramos** (`VideoCourt.stretches`, `playreveal/court/coordinates.py`): los fotogramas seguidos de un mismo plano en los que se conoce la pista. De un tramo a otro no se mide velocidad, no sigue un contacto del balón ni se rellena su hueco: tras un corte el mismo número puede ir en otra persona, y una repetición vuelve atrás en el tiempo (#20).
- Filtro de tracks con < 10 apariciones (`min_track_frames`).
- **Balón en mano o en vuelo** (`playreveal/tracking/ball_state.py`, solo con calibración; `BallContactConfig`): el balón está en manos de quien contiene su centro en su caja ampliada `margin_frac` (0,1 de su altura) durante al menos `min_contact_s` (0,3 s; huecos de hasta `gap_s` = 0,2 s no cortan el contacto, y un pase que cruza la caja de un defensor en la imagen no cuenta). En mano toma la posición del portador y una velocidad real; si no, `ball_in_flight`: sin posición, sin velocidad y sin interpolación lineal sobre el suelo. Límite: si el balón desaparece durante un pase y sus dos últimas detecciones caen en manos, la interpolación (hueco ≤ `ball_interp_max_gap_s`) puede rellenar el pase sobre el suelo con `ball_in_flight=false`. La trayectoria parabólica con la altura del aro queda para la calibración por frame.
- **Personas en juego** (`playreveal/tracking/play_filter.py`, solo con calibración; `Phase1Config.drop_out_of_play`): por track y en el tiempo, nunca por frame. Un track está en juego mientras una ventana centrada de `PlayFilterConfig.window_s` (3 s) de sus posiciones cae sobre todo dentro de la pista ampliada `margin_m` (2 m); entra por encima de `enter_fraction` (0,6) y sale por debajo de `exit_fraction` (0,3), así un saque de banda o una persecución del balón no lo expulsan y banquillo, mesa y público (fuera de forma sostenida) sí; el balón no se filtra. Los fotogramas en los que no se sabe dónde está siguen al último en que sí, y a quien nunca se ha situado no se le quita. **Medido** con la pista encontrada sola: HOTA medio 0,440 → 0,461 y MOTA 0,56 → 0,67 en los tres clips con personas anotadas (`docs/evaluaciones/2026-12-23_calibracion-en-el-analisis.md`). Pendiente de #70: árbitro frente a entrenador, imágenes publicitarias y cotas 5 + 5 jugadores / `n_referees`.

**Equipos** (`playreveal/identification`)
- Color dominante HSV de la parte superior de la caja (60 %), KMeans con 3 clusters (dos equipos + árbitros/otros) y asignación manual en la UI. El tono H es circular (el rojo cae a ambos lados de 0/179): la media es circular y el KMeans y `predict_team` usan `(S·cos H, S·sen H, V)`; los centros son los centroides del propio KMeans devueltos a (H, S, V), de modo que `predict_team` coincide con la asignación del ajuste (`identification/hsv.py`, compartido con el muestreo de píxeles de reserva de `teams.py`; #107).
- Sugerencia de etiqueta con `patrickjohncyh/fashion-clip` (4 prompts); precisión ≥ 80 % sin validar en partidos reales.

**Calidad** (`playreveal/metrics/quality.py`): detecciones por frame, cambios de ID, `ball_visibility_ratio`, ratio de tracks perdidos. Son métricas indirectas: no hay verdad de referencia.

## Límites conocidos de la percepción actual
- **Pistas que no se encuentran**: sus líneas se ven poco (`claret-tgn-1`, #188) o el encaje no llega al mínimo (#176). El análisis sale sin posiciones, con aviso, o con la homografía marcada a mano, inválida en cuanto la cámara gira o hace zoom.
- **Repeticiones**: se detectan los cortes de plano, pero una repetición cuenta como juego (#19).
- **Velocidades y distancias** dominadas por el temblor de las cajas (#194).
- **Balón en vuelo**: la homografía del suelo solo vale para puntos sobre el suelo; un balón en el aire no tiene posición en cancha. Se marca `ball_in_flight` y no lleva posición ni velocidad; su trayectoria se estimará con la calibración por frame.
- **Sin identidad**: no hay dorsales; las estadísticas por jugador no son posibles.
- **Escala**: todo en memoria y un JSON único; no apto para un partido completo (ver DATA_FORMATS).
- **Emisión**: aunque se resuelva todo lo anterior, solo se observa a quien está en plano; toda métrica física llevará su cobertura.

## Dirección: emisión FEB TV
Etapas objetivo (fases en [ROADMAP.md](ROADMAP.md)), cada una con artefacto Parquet propio:
| Etapa | Candidatos (permisivos) | Nota |
|---|---|---|
| Planos y repeticiones | TransNetV2 o detector propio ligero | solo los planos de juego en directo alimentan tracking y métricas |
| Detección | RF-DETR (Apache 2.0, tamaños Nano-Large) afinado: jugador, árbitro, balón, aro, dorsal | sustituye a YOLOv8 (AGPL) |
| Calibración por frame | hecha: una cámara por partido, buscada con las líneas de la pista (abajo) | a mano si no se encuentra |
| Tracking | ganador de la comparativa A/B/C | ReID por apariencia en oclusiones |
| Equipos | embeddings SigLIP + UMAP + KMeans sobre recortes (mejor con máscara) | sustituye a HSV + fashion-CLIP |
| Dorsales | VLM local (Qwen3-VL-2B o SmolVLM2, Apache) sobre recortes, votación por track, candidatos de la plantilla | la plantilla y los cambios del PBP restringen a 5 por equipo |
| Marcador | OCR local del marcador físico del pabellón (reloj, tanteo, periodo, posesión) cuando se ve, y del rótulo de la emisión como señal auxiliar, que puede desactualizarse (DECISIONS) | ancla el PBP oficial al vídeo |
| Balón 3D aproximado | trayectoria parabólica con la altura conocida del aro (3,05 m) | deja de proyectar el balón en vuelo al suelo |

## Comparativa de detección y seguimiento
Primer issue de la fase 2, medido en el banco de evaluación (fase 1) con: HOTA/IDF1, recall del balón, fps y memoria de vídeo pico en la RTX 5070 de 8 GB, tiempo de un partido de 40 min y licencia. El presupuesto de tiempo se fija antes de medir.
- **A**: RF-DETR + ByteTrack/BoT-SORT con ReID (rápido, permisivo).
- **B**: RF-DETR inicia los tracks y SAM 2.1 (Apache) o SAM 3.1 (Object Multiplex) propaga máscaras; el detector filtra trayectorias.
- **C**: SAM 3.1 solo, con prompts de texto («basketball player», «referee», «basketball», «hoop»).
- **Resultado (21/12/2026, #16):** A supera a la línea base (RF-DETR Small: HOTA medio +0,11) con el mismo ByteTrack sin apariencia (la evaluación de ReID sigue pendiente) y cumple el presupuesto de ≤ 40 min por partido de 40 min en el pipeline medido, sin homografía; con la pista encontrada y seguida también lo cumple: 29,9 fps, 33,5 min por cada 40 de un partido completo (23/12/2026, #189); B (SAM 2.1, ≈ 2 fps) y C (SAM 3 de `transformers`, ≈ 0,5 fps; SAM 3.1 no se evaluó) lo incumplen entre 15 y 60 veces y quedan fuera del producto. C sigue siendo la herramienta de pre-anotación. Detalle y límites en el informe.
- Además, SAM 3.1 como profesor: auto-etiqueta frames de FEB TV para afinar RF-DETR (destilación), siempre con revisión humana del banco.
Resultado en un informe `comparativa-deteccion-seguimiento` de `docs/evaluaciones/`.

## Calibración por frame: registro contra fotogramas clave (#20, #168)
Una cámara de emisión solo gira y hace zoom: dos fotogramas de un plano se relacionan por una homografía aunque la escena no sea plana (gradas y paneles incluidos), así que `playreveal/court/propagation.py` registra cada fotograma **directamente** contra el ancla (puntos manuales) y los últimos fotogramas clave con características locales (`matching.py`: SIFT por defecto, ORB 3 veces más rápido y unos cm peor; ratio de Lowe + RANSAC), en lugar de encadenar el movimiento fotograma a fotograma, que acumula deriva (≈ 0,9 cm por fotograma). Un fotograma pasa a ser clave cuando su mejor emparejamiento baja de `keyframe_min_inliers`; si las características no lo sitúan, el flujo óptico desde el fotograma anterior (esquinas + RANSAC) lo recoge, y la cadena se detiene en cortes de plano o cuando nada tiene respaldo. `static_overlay_mask` (`overlay.py`) excluye de las características los rótulos fijos de la emisión (marcador, logo): son los bordes que siguen en los mismos píxeles en fotogramas de vistas distintas, aunque falten en parte del clip (repeticiones); sin máscara si no hay ocho vistas distintas, porque la cámara apenas se mueve o el clip es corto (#164, #186). Los rótulos que se le escapan los para `match_frames`: si dos fotogramas solo coinciden en que unos pocos puntos no se mueven (menos de `still_min_share` de los de la imagen), eso es un rótulo, y el movimiento de la cámara se busca en los demás puntos (#187). **Medido** en los 13 clips del banco: la máscara cubre el marcador, los logos y el rótulo lateral (3-9 % de la imagen; ninguna en `bfl-zamora-1`, que no tiene) y los enlaces falsos entre fotogramas clave (más de 6 px, a 640 de ancho, de donde los pone el mapa de la cámara) bajan de 3.283 a 13; los buenos suben de 5.436 a 6.134. Sin máscara, `match_frames` por sí solo deja menos de 100 falsos de 2.206 y conserva el 98 % de los buenos. `calibration_bench.py` lo mide sobre el banco. **Medido** (`docs/evaluaciones/2026-12-21_calibracion-por-frame-propagacion.md`): error medio / p90 0,14 / 0,28 m en `bfl-zamora-1` (17 fotogramas puntuados de 351, con una sola ancla), 0,10 / 0,23 m en `zamora-domusa-1` (11 puntuados de 494; 0,12 m a 423 fotogramas del ancla; la cadena de flujo daba 0,62 m y 1,09 m) y 0,12 / 0,20 m en `domusa-caceres-1` (15 puntuados de 636, una ancla por plano; 0,12 m a 330 fotogramas), a 30-38 fps con SIFT (50-77 con ORB, 0,15 / 0,27 / 0,14 / 0,35 / 0,15 / 0,28 m). El error ya no crece con la distancia y queda en el ruido de la verdad anotada (≈ 10 cm). Parte de puntos manuales: es la línea base del banco y lo que propone puntos al anotar; la calibración del producto es la automática.

## Calibración automática: una cámara por partido (#187)
La cámara de la realización está en un trípode: gira y hace zoom, pero no se mueve (DECISIONS, 23/12/2026). `playreveal/camera` la encuentra **una vez** por vídeo, sin puntos manuales, y la sigue en todos los fotogramas. Los umbrales están en `CameraConfig`; las medidas, en píxeles de una imagen de 640 de ancho.

**Encontrarla** (`calibrate_video`), con un fotograma clave cada 2 s, o 150 repartidos en un partido entero:
1. **Enlaces** (`links.py`): todos los pares de fotogramas clave que comparten vista, con SIFT, ratio de Lowe y RANSAC, sin los rótulos (`static_overlay_mask` y `still_min_share`, arriba).
2. **Mapa** (`keyframe_map.py`): el giro y la focal de cada uno, ajustados a la vez con coste robusto. Encadenar enlaces no basta: un enlace falso deja medio clip a cientos de píxeles de su sitio.
3. **Pista** (`court_search.py`): 30.000 cámaras al azar donde puede haber una grada, puntuadas por lo cerca que caen los píxeles de línea de 6 vistas de una línea de su clase en el suelo; las 8 mejores se afinan con 24 vistas.
4. **Todo a la vez** (`calibration.py`): giros, focales, posición y un término radial de lente, ajustados a los enlaces y a las líneas. Cada punto de la plantilla solo lo atraen las líneas de su clase (`line_evidence.py`), y la distancia se mide al centro de la banda etiquetada. La lente se frena hacia cero (`usual_lens`): cualquier línea fuera de su sitio se disfraza de lente y se lleva la cámara consigo, y frenar una lente de verdad mueve la pista 7 cm como mucho.

El **encaje** (`MatchCamera.score`) es la parte de la plantilla a la vista que cae a menos de `line_hit_px` de una línea de su clase. Si no llega a `min_score`, o la cámara sale donde no puede estar (`camera_ranges_m`), falla con `CourtNotFoundError`: el vídeo queda sin calibrar, nunca mal calibrado en silencio. En el banco va de 0,42 a 0,85 en los diez pabellones donde se encuentra la pista, y por azar no pasa de 0,19. Rechaza de más cuando el modelo ve pocas líneas: `limahorta-domusa-1` da 0,19 con la pista a 0,10 m de sus puntos anotados. Bajar el umbral no sirve, porque `adareva-sevilla-1` da 0,18 con la suya a 0,58 m de los suyos (#176).

**Seguirla** (`follow`): un fotograma cada 0,2 s y los dos lados de cada corte se colocan por sus enlaces con los clave que más se les parecen, sin mirar sus líneas, medio tapadas por los jugadores. Los demás se interpolan entre dos muestras seguidas del mismo plano, nunca a través de un corte ni de una muestra que no se pudo colocar: suele ser la cortinilla entre el directo y la repetición, que esconde un salto. **Hay corte** (`is_shot_cut`) cuando dos fotogramas seguidos, reducidos a 32 píxeles de ancho, se parecen poco sin contar el brillo. No vale comparar sus histogramas: los planos de un mismo pabellón tienen los mismos grises, y un rótulo translúcido sobre un plano los cambia (#193). Lo que no enlaza con ningún clave (una cortinilla, un primer plano, otra posición de cámara) queda sin homografía. La homografía de cada fotograma (`image_to_court`) absorbe la lente en la parte del suelo que se ve.

**Medido** en los 13 pabellones del banco, todos con la pista anotada (`docs/evaluaciones/2026-12-23_calibracion-en-el-analisis.md`): 0,07-0,15 m de media en nueve, 0,21 m en `culleredo-gijon-1` y ningún fotograma anotado por encima de 0,27 m; `claret-tgn-1`, `limahorta-domusa-1` y `adareva-sevilla-1` quedan sin calibrar, con aviso. Un partido entero de 141 minutos se calibra en 100 s, a 0,08 m.

**Límites**: vale para una posición de cámara, y los planos de otra quedan sin homografía (no hay ninguno en los 13 clips ni en los dos partidos enteros); entre muestras, la cámara interpolada se separa 0,6 cm de media en un partido (2,9 cm en el 1 % peor), y hasta 35 cm en algún fotograma de los clips capturados de la pantalla, que repiten y se saltan fotogramas (`docs/evaluaciones/2026-12-23_calibracion-en-el-analisis.md`); la pista se supone de 28 × 15 m (#191).

**En el análisis** (`playreveal/pipeline/match_court.py`): se busca antes de detectar a nadie y se sigue en la misma pasada que la detección. Las posiciones salen de la cámara exacta (`to_floor`), no de la homografía del fotograma: así no se pierden los 2,5 cm de media (11 como mucho) que cuesta absorber una lente de verdad. Va antes que los puntos marcados a mano, que son de un solo fotograma, y sin ninguna de las dos el análisis dice a quién se ve y cuándo, no dónde.

## Modelo de líneas de la pista (#170, #173)
`CourtLineModel` (`playreveal/court/court_models.py`) es una U-Net ResNet34 que da la clase de cada píxel entre las 7 de `court_lines.py`: banda, fondo, central, círculo central, zona, círculo de tiro libre y triple, sin lado (a qué lado pertenece una línea lo dice la cámara). Las clases evitan que las líneas de otros deportes y los logos del suelo atraigan la plantilla. Entrenado con DeepSportRadar y poses sintéticas (`docs/evaluaciones/2026-12-22_calibracion-automatica-lineas.md`).

- **Mira el vídeo a 1.920 px** (`line_work_width`), aunque aprendió a 960: las líneas de FEB TV son más finas que las del entrenamiento. Solo pasan por él los fotogramas clave.
- **Dibuja las líneas 1 o 2 filas por debajo de las pintadas** a ese tamaño, en los 13 pabellones del banco. `CourtLineModel` las sube 2 (`line_drop_px`); hay que volver a medirlo con otros pesos (#188).
- **No ve** las líneas amarillas finas de `claret-tgn-1`, y marca mal los centros con varios círculos y las bandas con una franja de color al lado (#188).

## Licencias
La licencia no condiciona la elección (DECISIONS, 21/12/2026): la tabla dice qué habría que sustituir si PlayReveal se productifica.

| Componente | Licencia | Si PlayReveal se productifica |
|---|---|---|
| RF-DETR (Nano-Large), SAM 2.1, SigLIP, Qwen3-VL, SmolVLM2, supervision, trackers (Roboflow; hoy solo su evaluación HOTA/IDF1), OpenCV | Apache 2.0 / MIT / BSD | sin condiciones |
| Ultralytics YOLOv8/YOLO11/YOLO26 | AGPL-3.0 (o licencia comercial) | habría que publicar el código o pagar licencia, o sustituirlo; hoy en el código |
| SAM 3 / SAM 3.1 | SAM License (Meta, propia; comercial con restricciones; leer el texto completo antes de usarla) | hoy se usa para pre-anotar el banco (SAM 3 vía Transformers); en un servicio comercial haría falta revisar sus restricciones |
| fashion-CLIP | MIT | sin condiciones, pero a retirar si SigLIP la supera |
| APIs externas de LLM/VLM | — | no se usan (DECISIONS) |

**Pre-anotación con SAM 3 (medida 14/12/2026, RTX 5070 8 GB, bf16):** ~2,5 s/frame con los 4 prompts; el estado por frame de la sesión crece (~75 MiB/frame en GPU, ~18 MiB/frame con `inference_state_device="cpu"`) y al llenarse la VRAM Windows desborda a memoria compartida (×30 más lento). Por eso el estado va a CPU y el clip se procesa en tramos de `PreannotationConfig.chunk_frames` (40: pico de 3,4 GiB asignados; con 60-120, sumando la caché de PyTorch y otras aplicaciones, se desborda la tarjeta de 8 GB; no queda memoria retenida entre tramos) con sesión nueva cada uno y un tope de `max_objects` (40; un plano con público llega a ~31) objetos seguidos; además PyTorch se limita a `vram_fraction` (0,7) de la tarjeta para que su caché se libere antes de desbordar; los ids se empalman en el frame frontera compartido (Hungarian sobre IoU ≥ `stitch_iou`; el prompt debe coincidir, salvo entre prompts de persona —jugador, árbitro, otra persona—, que se empalman solo por geometría porque una persona no cambia de rol: SAM la etiqueta mal en algún tramo), y la clase de cada objeto se decide por votación sobre todos sus frames (no por el primero que lo ve). En Windows faltan los kernels de NMS, relleno de huecos y limpieza de SAM 3: puede haber cajas duplicadas o espurias (16 «jugadores» en un plano con público): la corrección humana es obligatoria. Calidad observada (bfl-zamora-1): jugadores de pista bien; banquillo, asistentes de mopa, grada e **imágenes de jugadores en la publicidad** salen como «basketball player» y los entrenadores como árbitros (criterio de corrección en DATA_FORMATS; el pipeline tendrá el mismo problema: #70); el prompt «basketball» también encuentra la pista y los carros de balones, por eso las cajas de una clase mayores que `max_side_frac` × alto del frame se descartan (balón: 0,08); si la sesión nueva tarda en volver a detectar un objeto del frame frontera, durante los primeros `stitch_grace_frames` (15, el retardo de arranque de SAM) un id nuevo aún puede heredar el de un objeto de la frontera que nadie continúa (mismo prompt, salvo entre prompts de persona, que también se emparejan entre sí; IoU ≥ `stitch_iou`); pasada esa ventana el objeto recibe id nuevo y se fusiona en CVAT.

Unos pesos afinados heredan la licencia del modelo base: un YOLO afinado sigue siendo AGPL.

## Hardware
Desarrollo en una RTX 5070 Laptop (Blackwell, sm_120, 8 GB): PyTorch ≥ 2.7 con CUDA ≥ 12.8 (instalación en [OPERATIONS.md](OPERATIONS.md)). Presupuesto orientativo: el pipeline completo debe caber en 8 GB a la vez o por etapas secuenciales (una etapa, un modelo en memoria).

## Rendimiento
Lenguaje único Python (DECISIONS). **Medido en seis minutos de un partido entero (23/12/2026, #189)**: 29,9 fps, con la detección en el 63 % del tiempo, seguir la cámara en el 29 % (cerca de la mitad, decodificar) y el seguimiento en el 5 %; la GPU trabaja al 25 %. Desde el 24/12/2026 la detección cuesta 5 ms menos por fotograma (#60): 31,7 fps en un minuto del mismo partido. El tiempo se gana, por orden de impacto esperado:
- **Inferencia optimizada** (#60): lotes de frames, FP16 y motores ONNX Runtime/TensorRT exportados desde el modelo de PyTorch. El motor es un artefacto versionado (manifiesto y suma de control), regenerado al cambiar el modelo y validado por un test de equivalencia (salidas dentro de una tolerancia sobre clips del banco); sin motor, se usa PyTorch.
- **Decodificación por GPU** (#59): NVDEC con los frames y el preprocesado en la GPU, en lugar de OpenCV en CPU.
- **Etapas solapadas** (#61): colas acotadas entre decodificación, inferencia y postprocesado, con orden de frames garantizado.
- **Datos en columnas**: Arrow/Parquet y numpy vectorizado en vez de un objeto Python por detección.
- **Algoritmo**: solo planos de juego en directo; detección a menos fps con interpolación del tracker.
- **Perfilado** (#62): tiempo por etapa, uso de GPU, memoria pico y parte del tiempo en código Python, sobre un partido de 40 min, con un objetivo fijado antes de medir (propuesto: menos que la duración del partido). Una pérdida grande atribuible a Python reabre la decisión de lenguaje.
