# Hoja de ruta, deuda y límites (para Claude)
Contexto estratégico; el backlog es GitHub Issues (épicas con sub-issues). Decisiones: [DECISIONS.md](DECISIONS.md). Auditoría de partida: [2026-12-14_auditoria-toma-de-control.md](evaluaciones/2026-12-14_auditoria-toma-de-control.md).

## Mapa del documento
- Fases -> orden de trabajo acordado el 14/12/2026 y criterio de cierre de cada una.
- Deuda técnica -> ficheros por encima de los umbrales (dividir al tocarlos).
- Límites conocidos -> lo que el producto no hace o hace con restricciones.
- Backlog -> dónde está y cómo consultarlo.
- Hecho -> resumen de lo construido antes de la toma de control.

## Fases
Orden acordado el 14/12/2026; una fase no empieza hasta cerrar su épica salvo acuerdo. Cada épica se llama como su fase (`gh issue list --label epic`).
| Fase | Contenido | Cierre |
|---|---|---|
| 0. Toma de control (**hecha**, 14/12/2026, #57) | Docs al modelo BasketLab, herramientas de PR, CI, GitHub, entorno en la máquina nueva, limpieza | CI verde en `main`, épicas creadas, suite en verde en local |
| 1. Banco de evaluación | Hecho: esquema y manifiesto (`scripts/bench.py`), 28 clips de 24 partidos (21 de ellos solo para la calibración: 10 con la pista anotada en la página `/bench/court` de la web, #179, #183, y 11 de otros tantos pabellones, 5 de ellos anotados, #201) y `scripts/evaluate.py` (HOTA/IDF1, reproyección, balón, F1 de eventos). Falta: anotar los clips (pre-anotación con SAM 3 vía `scripts/preannotate_sam.py` y corrección en CVAT local con `scripts/cvat_bench.py` humana: tracks con dorsal, keypoints de los clips anteriores a #179, balón, aro, planos y repeticiones, marcador físico), PBP oficial, derechos de uso y línea base | informe reproducible de la línea base (hecho el 17/12/2026 sobre los 2 clips revisados con la verdad corregida, `docs/evaluaciones/2026-12-17_linea-base.md`; se repite con cada clip revisado; la cifra a batir es la de `docs/evaluaciones/2026-12-18_detector-fotograma-original.md`, HOTA 0,264 \| 0,414, tras corregir el umbral del tracker y la entrada del detector) |
| 2. Modernización de la percepción | Hecho: comparativa A/B/C de detección y seguimiento, calibración por frame, planos y repeticiones, equipos y árbitros sin pasos a mano (`docs/evaluaciones/2026-12-28_equipos.md`), y un partido entero de una vez, por etapas reanudables con tablas Parquet (`docs/evaluaciones/2026-12-28_partido-completo.md`). Falta: worker con cola; RF-DETR afinado; rendimiento (decodificación por GPU, perfilado) | mejora medida frente a la línea base; un partido de 40 min de principio a fin en local |
| 3. Alineación con el PBP oficial e identidad | Elegir el partido en la web, que trae equipos, equipaciones, plantilla y dorsales (hecho, #220); adaptador de datos de BasketLab, OCR del marcador (el físico del pabellón como verdad; el rótulo de la emisión, auxiliar), alineación vídeo↔PBP, dorsales con VLM local, identidad con plantilla y cambios | > 90 % de eventos anclados en ±1 s; IDF1 con nombre medido |
| 4. Estadísticas por jugador | Balón 3D aproximado, métricas físicas con cobertura, posesión individual, tiros frente al SHOTCHART, paquete de salida versionado | tabla por jugador en el informe y en el paquete |
| 5. PBP automático | Enriquecer el PBP oficial; detectores solo-visión entrenados con etiquetas de la fase 3 | F1 por evento en el banco |
| 6. Análisis táctico | Posesiones, bloqueo directo y coberturas, zona/individual, búsqueda de posesiones similares, sistemas con pocos ejemplos | precisión sobre posesiones etiquetadas por el usuario |
| 7. Integración en la suite | Paquete consumido por BasketLab, preset de diseño (hecho, #51), reevaluar la fusión de repositorios | publicación de prueba leída por BasketLab |
| Transversal | Ingesta por URL (yt-dlp), transcodificación a MP4 CFR; worker en la nube (`deferred`) | — |
Orden razonado: sin banco no se eligen modelos; sin percepción por frame la emisión no funciona; la alineación con el PBP es lo de más valor por esfuerzo y desbloquea identidad y etiquetas; la táctica depende de todo lo anterior.

## Deuda técnica (>500 líneas o por encima de los umbrales; dividir al tocarlos)
| Fichero | Líneas | Problema |
|---|---|---|
| `tests/unit/test_calibration_regression.py` | 871 | regresiones de toda la API en un fichero; partir por área |
| `playreveal/config.py` | 384 | la configuración que no es de la pista, las repeticiones, las señales ni las personas; partir por área como `config_court.py` |
| `playreveal/db/session.py` | — | `ALTER TABLE` a mano en lugar de migraciones |

## Límites conocidos
- **Pistas difíciles**: el análisis calibra solo, una vez por partido (#187, #20), y encuentra la pista en los 13 pabellones del banco, también con un modelo de líneas que no los ha visto (#188), y en otros 11 nuevos (`docs/evaluaciones/2026-12-28_pabellones-nuevos.md`), a 0,08-0,18 m de media en los cinco de peor encaje (#201). Si no la encuentra, sale sin posiciones, con aviso. Se puede marcar a mano sobre un fotograma, pero esa calibración se aplica a todo el vídeo y solo vale si la cámara no se mueve; marcarla para una cámara que gira está pendiente (#195). Las que no miden 28 × 15 m se miden solas (#191); la marcada a mano se da por oficial.
- **Tiempos muertos y descansos cuentan como juego** hasta leer el reloj (#31). Las repeticiones no (#19), salvo las de una jugada que no se vio en directo.
- **Sin identidad de jugador**: no hay estadísticas por jugador hasta la fase 3.
- **Qué club es cada equipo** se propone con el partido elegido por el color de la camiseta: acierta en 22 de 24 partidos (`docs/evaluaciones/2026-12-29_partido-oficial.md`) y se puede intercambiar. En FBCYL no hay equipaciones y se pregunta; sin partido, se escribe a mano.
- **Balón en vuelo** sin posición (`ball_in_flight`); su trayectoria parabólica (#85) espera a la calibración por frame.
- **Analizar la grabación completa de un partido** (141 min) dura 36 minutos, con la CPU llena.
- **Emisión**: solo se observa a quien está en plano; las métricas físicas llevarán cobertura y no se extrapolarán sin marcarlo.
- **Sin pesos propios** (el modelo de balón de abril no se conservó); sin verdad de referencia para medir calidad.
- **Sin entrada por URL**; `.mkv`/`.ts` no se reproducen en el navegador (VIDEO-01).

## Backlog
Fuente única: GitHub Issues. `gh issue list --label epic` para las épicas; `gh api repos/kanijoman/PlayReveal/issues/<N>/sub_issues` para sus hijos. Aquí no se duplica.

## Hecho (resumen)
Construido entre el 08/04 y el 27/04/2026 (Olas 1 y 1.5): pipeline de fase 1 (detección YOLOv8, ByteTrack ajustado, homografía manual con perfiles, señales con `dt` real, interpolación del balón, marca dentro/fuera de pista, filtro de tracks cortos), equipos por color con sugerencia CLIP, API y web de extremo a extremo con i18n, informe de calidad, 158 tests con 82,7 % de cobertura. Historia detallada en [2026-12-14_historia-roadmap.md](evaluaciones/2026-12-14_historia-roadmap.md).
