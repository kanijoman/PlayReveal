# Formatos de datos (para Claude)
Formatos que produce y consume PlayReveal: la línea temporal actual, el modelo de cancha, y los contratos con BasketLab (entrada y salida).

## Mapa del documento
- Coordenadas de cancha -> sistema de referencia y unidades.
- Línea temporal actual (`timeline.json` y CSV) -> campos y límites.
- Informe de calidad -> campos.
- Contrato de entrada desde BasketLab -> documento de partido FEB/FBCYL (plantilla, PBP, SHOTCHART).
- Contrato de salida (paquete de vídeo) -> diseño previsto.
- Banco de evaluación -> manifiesto, estructura de directorios y formato de anotaciones (esquema 1).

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

## Banco de evaluación
- **Manifiesto** `bench/manifest.json` (en git; `playreveal/evaluation/bench.py`, `schema_version` 1): por clip `id`, `game_id`, `file`, `sha256`, `fps`, `frames`, `width`, `height`, `kind` (`broadcast` = emisión con realización, rótulo y repeticiones; `single_camera` = una cámara que gira, sin realización), `source`, `rights`, `notes`. `scripts/bench.py add` registra un clip y `verify` comprueba ficheros, sumas y anotaciones.
- **Fuera de git** (repositorio público), en `PLAYREVEAL_BENCH_DIR` (por defecto `data/bench/`): `clips/<file>` y `annotations/<clip_id>/`.
- **Anotación de un clip** (`playreveal/evaluation/annotations.py`). Los frames son los del vídeo **original**, contados desde 1 (convención MOT), no el índice remuestreado del pipeline. Solo `tracks.txt` es obligatorio; un JSON ausente significa «sin anotar»:
  - `tracks.txt`: MOT `frame,track_id,x,y,w,h,1,clase,visibilidad` (píxeles; esquina superior izquierda + tamaño). Clases: 1 jugador, 2 árbitro, 3 balón, 4 aro, 5 otra persona (banquillo, público: no puntúa ni como fallo ni como falso positivo). Una clase por track.
  - `tracks.json`: `{"<track_id>": {"team": "A", "jersey": "35", "name": "Marta"}}`. `jersey` es el número de camiseta (solo dígitos; es lo que se cruza con una plantilla) y `name` texto libre (jugadora reconocida sin dorsal visible, o partidos sin plantilla oficial: pretemporada, entrenamientos). Un `jersey` no numérico es un nombre escrito en el campo equivocado: al cargar pasa a `name` si este está vacío.
  - `keypoints.json`: `{"<frame>": {"<landmark_id>": [u, v]}}`, con los ids de `playreveal/court/landmarks.py` (plantilla FIBA en metros).
  - `segments.json`: intervalos inclusivos sin solape `{"start", "end", "kind"}`, con `kind` `live`, `replay`, `transition` (cortinilla) u `other`.
  - `events.json`: `{"frame", "kind"}`.
  - `clock.json`: lecturas del **marcador físico del pabellón** `{"frame", "period", "clock_s"` (tiempo restante)`, "home"?, "away"?, "shot_clock_s"?}`. El rótulo de la emisión no es verdad de referencia ([DECISIONS.md](DECISIONS.md)).
- **Pre-anotación y CVAT**: `scripts/preannotate_sam.py` escribe en `data/bench/preannotations/<clip>/` un borrador (solo cajas, clase según el prompt, sin cajas de balón mayores que `PreannotationConfig.max_side_frac`) y su `cvat.xml`. CVAT usa «CVAT for video 1.1» (`playreveal/evaluation/cvat.py`): etiquetas `player`, `referee`, `ball`, `hoop`, `other_person` (atributos de track `team`, `jersey` y `name` en jugadores y árbitros) y el esqueleto `court`, cuyos nodos son los ids de los puntos de referencia; frames desde 0. Al exportar solo quedan los fotogramas clave necesarios para reconstruir cada caja interpolando dentro de `cvat_keyframe_tolerance_px` (Ramer-Douglas-Peucker por tramo continuo; los extremos de tramo y los cambios de visibilidad siempre quedan): con SAM, de 2,5 a 3 veces menos fotogramas clave a 2 px. Al importar, las cajas entre fotogramas clave se interpolan linealmente (como CVAT), un track sin caja `outside` dura hasta el final y solo los nodos de fotogramas clave cuentan como keypoints. `segments.json`, `events.json` y `clock.json` se editan a mano y la importación los conserva.
- **Predicciones de un candidato** (`playreveal/evaluation/predictions.py`), un directorio por clip con las mismas convenciones (frames del original desde 1): `tracks.txt` (MOT; personas con cualquier clase de persona, balón clase 3), `homographies.json` (`{"<frame>": matriz 3×3 imagen→cancha}`), `events.json` y `run.json` (`wall_s`, `processed_fps`, `vram_peak_mb`).
- **Pipeline actual como candidato**: `scripts/predict_pipeline.py --out data/bench/predictions/<nombre> [--model ...]` procesa cada clip a su fps original y convierte `timeline.json` con `pipeline_adapter.py` (índice remuestreado `i` → frame del original `round(i · fps_clip / fps_línea) + 1`; el balón, con track −1 en el pipeline, pasa a un id fijo).
- **Criterios de anotación** (al corregir en CVAT; SAM confunde justo estos casos):
  | Qué se ve | Etiqueta |
  |---|---|
  | jugadores en pista (los dos equipos), con `team` y `jersey` (solo el número; si no se ve, vacío) y, si se la reconoce, `name`, también cuando salen un momento (saque de banda, pase, carrera por fuera) | `player` |
  | árbitros (2 o 3 según la competición; el uniforme varía) | `referee` |
  | toda persona real que no juega: entrenadores, banquillo, mesa, asistentes de mopa, público, cámaras | `other_person` (distractor: un acierto sobre ella no penaliza ni puntúa) |
  | imágenes de personas (publicidad, pantallas, carteles) | no se anota: una detección ahí es un falso positivo |
  | balón de juego | `ball`; los de carros, calentamiento o fuera de juego no se anotan |
  | aros visibles | `hoop` |
  No se borran las personas reales mal clasificadas: se cambian a `other_person`. Un jugador que entra en un cambio es `other_person` mientras está en el banquillo y `player` desde que entra (track nuevo).
- **Atributos de track** (convenciones al anotar en CVAT; `tracks.json`):
  | Campo | Convención |
  |---|---|
  | `team` | nombre real del equipo, escrito igual en todos los clips del partido (`Zamora`, `B.F. Leon`; sirve para cruzar con la plantilla). Vacío en árbitros |
  | `jersey` | solo el número, sin `#` ni ceros de más; vacío si no se ve (nunca `?`) |
  | `name` en jugadoras | nombre de la jugadora si se conoce (texto libre, también fuera de plantilla); vacío si no. Sin notas ni roles («Defensa X», «cabecera») |
  | `name` en árbitros | `Árbitro 1`, `Árbitro 2`, `Árbitro 3`: la persona, estable en todo el partido y fijada desde el primer clip. No se anota la posición (cabecera/fondo cambia a lo largo del juego; se deriva de la pista con la calibración). Dos tracks de la misma persona llevan el mismo `name` |
  `import` y `download` avisan (`AVISO <clip>: …`, sin bloquear; `playreveal/evaluation/consistency.py`) de un árbitro con `team`, de un `name` de árbitro que no siga `Árbitro N`, de jugadores sin `team` y de más de dos equipos entre los jugadores de un clip. En el esqueleto `court` avisan además de los fotogramas clave con menos de 4 nodos (no sirven para calibrar) y de los nodos a más de `PreannotationConfig.court_node_deviation_px` (20 px; los fotogramas bien anotados de `bfl-zamora-1` quedan por debajo de 13 px y los nodos mal puestos que se encontraron estaban a 30-170 px) de donde los sitúa la homografía de los demás de su fotograma (`court_check.py`: ajuste con todos los nodos que descarta iterativamente el de mayor residuo; con 4 nodos el ajuste es exacto y no se comprueba). Los avisos dan el fotograma con la numeración del banco (desde 1) y la de CVAT (desde 0). `import` y `download` también sugieren (`SUGERENCIA <clip>: …`, solo lectura; `merge_hints.py`) qué tracks cortados parecen una misma persona: misma clase, sin solape en el tiempo, hueco de hasta `PreannotationConfig.merge_max_gap_frames` (150) fotogramas, salto compatible con una carrera (`merge_max_shift_heights`, 0,15 alturas de cuerpo por fotograma) y sin equipo, dorsal o nombre contradictorios; cada track continúa a uno solo y lo continúa uno solo. La sugerencia lista los atributos que hay que volver a rellenar, porque la fusión de CVAT (tecla M) crea un track nuevo que no los hereda; la fusión sigue siendo manual. Un `jersey` no numérico se trata como un nombre escrito en el campo equivocado y pasa a `name` al cargar. Las tareas de CVAT conservan las etiquetas con las que se crearon: `scripts/cvat_bench.py update-labels` añade los atributos que falten.
- **Esqueleto `court` en CVAT** (25 puntos de referencia de la pista, `playreveal/court/landmarks.py`): forma «Skeleton», modo «Track», etiqueta `court`. En las tareas creadas con `cvat_bench.py upload`, la plantilla dibuja la pista con sus líneas rectas entre los nodos (`cvat_template.py`; los arcos no tienen nodo). CVAT no deja cambiar la plantilla de una etiqueta existente (la API lo ignora): las tareas anteriores a ella tienen los nodos sueltos. **Borrador**: se colocan 4 nodos bien repartidos y claramente visibles (no alineados) en un fotograma clave y `scripts/cvat_bench.py court-draft <clip> [--dry-run]` añade los demás en su posición proyectada con la homografía de esos 4 puntos (`court_draft.py`, `cvat_court.py`), solo los que caen dentro de la imagen (un nodo visible en un fotograma clave anterior que ahora cae fuera se cierra con `outside`); después se arrastran los que se desvíen. No mueve nunca un nodo ya colocado ni toca las cajas; vuelve a rellenar los nodos que se dejaron `outside` si caen dentro de la imagen; guarda y recarga CVAT antes y después de ejecutarlo. El borrador solo es fiable cerca de los 4 puntos (revisa los nodos lejanos) y no se propaga entre fotogramas: con cámara móvil hay que colocar 4 puntos en cada fotograma clave. Solo cuentan los nodos de fotogramas clave y solo en juego en directo (repeticiones, primeros planos y transiciones se marcan en `segments.json`). Mide el error de reproyección en metros de la calibración y su cobertura.
- **Métricas** (`scripts/evaluate.py --predictions <dir> --label ... --out docs/evaluaciones/AAAA-MM-DD_slug.md`, umbrales en `EvaluationConfig`): HOTA/DetA/AssA, IDF1, MOTA e IDSW de las personas (jugadores y árbitros; las «otras personas» son distractores; protocolo TrackEval mediante `trackers`); recall y precisión del balón por frame (acierto si el centro cae a menos de 1 × el tamaño del balón real); error de reproyección en metros de los puntos de referencia con la homografía predicha, con su cobertura; F1 de eventos del mismo tipo a ±1 s. Si el clip tiene planos anotados, solo puntúa el juego en directo. El informe agrupa por partido y lista los clips sin anotar o sin predicciones.
- Separación por partido (`game_id`) entre entrenamiento y evaluación.
