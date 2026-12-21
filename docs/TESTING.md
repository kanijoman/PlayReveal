# Tests y CI (para Claude)

## Mapa del documento
- Suites y marcas -> qué hay y cómo se ejecuta.
- Fixtures -> qué reutilizar antes de crear estados a mano.
- Checklist de esquinas de vídeo -> cómo planificar los tests de una feature.
- Prueba de rojo -> regla TDD comprobada.
- CI -> jobs de GitHub Actions.
- Cobertura y calidad -> umbrales.
- Antes del PR -> checklist.

## Suites y marcas
| Suite | Ruta | Marca | Necesita |
|---|---|---|---|
| Unitarios | `tests/unit/` | `unit` | nada (modelos mockeados en la frontera) |
| Funcionales | `tests/functional/` | `functional` | nada (módulos reales, vídeo sintético) |
| Smoke | `tests/smoke/` | `smoke` | vídeo real en `tests/fixtures/videos/` (ignorado por git) y pesos; se saltan si faltan |
| Docs y scripts | `tests/test_docs_consistency.py`, `tests/test_pre_pr.py`, `tests/test_red_proof.py`, `tests/test_bench_script.py`, `tests/test_evaluate_script.py`, `tests/test_predict_pipeline_script.py`, `tests/test_preannotation_to_prediction_script.py`, `tests/test_predict_calibration_script.py`, `tests/test_cvat_court_propagate_script.py`, `tests/test_fetch_rfdetr_weights_script.py`, `tests/test_annotation_scripts.py`, `tests/test_cvat_import_script.py`, `tests/test_cvat_court_draft_script.py`, `tests/test_profile_script.py`, `tests/test_download_models_script.py` | — | git (los de `scripts/bench.py`, `scripts/evaluate.py`, `scripts/predict_pipeline.py`, `scripts/preannotation_to_prediction.py`, `scripts/predict_calibration.py`, `scripts/fetch_rfdetr_weights.py`, `scripts/preannotate_sam.py` y `scripts/cvat_bench.py`, `scripts/profile_pipeline.py`: vídeo y anotaciones sintéticos; YOLO, SAM y el cliente de CVAT simulados; `download_models`: `requests` simulado, sin clave en ningún error) |
| Web | `frontend/src/**/__tests__/*.test.ts` | — | `npm ci` |
- Esquinas de los filtros de personas y de las ayudas de anotación: `tests/unit/test_play_filter.py` (salida breve frente a sostenida, suplente que entra, huecos de detección medidos en frames, histéresis mal ordenada, balón intacto, pares de proximidad), `tests/unit/test_evaluation_merge_hints.py` (hueco máximo, solape, cadenas con identidades contradictorias, un sucesor por track) y `tests/unit/test_evaluation_preannotation.py` (empalme tardío dentro y fuera de la ventana de gracia, sin reclamar dos veces, voto de clase por objeto, personas empalmadas entre prompts y nunca con el balón) y `tests/unit/test_evaluation_links.py` y `tests/test_cvat_links_script.py` (enlaces de identidad: atributos completados, no unir si se contradicen, solape, clase distinta, reimportación idempotente, enlace antes de la primera importación, track inexistente; **CVAT renumera los ids**: borrar un track y volver a descargar une los tracks correctos por su firma, y una primera caja editada, un track borrado o dos idénticos avisan en vez de unir mal) y `tests/unit/test_evaluation_consistency.py` (solo el directo cuando hay segmentos, rol que indican los atributos, jugador con nombre de árbitro, árbitro con dorsal, exceso simultáneo por clase con rangos de CVAT, duplicados sin contradicción de atributos, la misma persona en tracks sin enlazar: por equipo y dorsal o por nombre, tres fragmentos en orden, el dorsal solo no basta, tracks que coinciden en el tiempo). `tests/cvat_fakes.py` es el CVAT simulado: exporta como el servidor (con el nombre de la tarea y los tracks renumerados 0..N-1) y deja borrar un track.
- Integridad del banco (#125-#130): `tests/unit/test_evaluation_atomic.py` (todo o nada: un fallo al escribir o al reemplazar deja los ficheros como estaban y sin temporales) y `tests/test_cvat_import_script.py` (las partes manuales salen del import byte a byte; una errata en ellas lo detiene antes de escribir; el export de otro clip, uno más largo o un fichero que no es de CVAT fallan sin escribir y `--force` salta solo la comprobación del nombre y del tamaño) y `tests/unit/test_evaluation_cvat.py` (`export_mismatches`; fotograma clave más allá del clip, también el de cierre `outside`). Los segmentos que dejan fotogramas sin marcar fallan al cargar (`test_evaluation_annotations.py`) y `evaluate.py` los lista sin perder el informe; los eventos solo puntúan en el directo (`tests/unit/test_evaluation_report.py`, `test_evaluation_metrics.py`). Las predicciones se validan (`tests/unit/test_evaluation_predictions.py`: id repetido en un fotograma, cambio de clase, homografía que no es 3×3 finita o de un fotograma anterior al 1, fotograma más allá del clip) y `evaluate.py` las lista sin puntuarlas, también si falta `tracks.txt` (`tests/unit/test_evaluation_errors.py`: el motivo no lleva la ruta). Vídeo congelado (#126): `tests/unit/test_evaluation_frozen.py` (runs de pares quietos, el fotograma repetido cada cinco no es un tramo congelado, el aviso según los segmentos) y `tests/test_bench_script.py` (un vídeo sintético con un tramo quieto: `add` y `verify` avisan con las dos numeraciones hasta que se marca `other`; `verify --no-frozen`; un fichero que no es vídeo o un vídeo con menos fotogramas que el manifiesto avisan de que el escaneo no se completó).
- `pytest` excluye `smoke` por defecto (`addopts` en `pyproject.toml`); `pytest -m smoke` los ejecuta. `regression` marca los tests de un bug concreto.
- Codificación (#110): `tests/test_text_encoding.py` recorre `playreveal/`, `scripts/` y `tests/` con un AST y falla ante un `read_text`, `write_text` u `open` en modo texto sin `encoding=` (en Windows el valor por defecto es cp1252: una ruta o un nombre de otro alfabeto rompía la exportación y el JSON no se leía como UTF-8), exige que cada `main` de `scripts/` llame a `console_output.make_output_safe()` y comprueba en un subproceso con `PYTHONIOENCODING=cp1252` que un nombre fuera de cp1252 se escapa en vez de abortar.
- Configuración (#113): `tests/test_config_fields_used.py` (cada campo de `Phase1Config` y de las configuraciones anidadas se lee fuera de `config.py`) y `tests/unit/test_config_thresholds.py` (`seconds_to_frames`, el hueco de oclusión de las señales a 12,5, 25 y 50 fps y los umbrales del color de camiseta).
- Imports perezosos (#98): `tests/unit/test_lazy_imports.py` importa cada módulo en un subproceso y exige que `torch`, `transformers`, `sklearn`, `cv2`, `ultralytics` y `supervision` no queden cargados (la API arrancaba en 5-20 s). Los tests parchean la librería (`cv2.VideoCapture`, `transformers.CLIPModel.from_pretrained`), no un nombre dentro del módulo bajo prueba.
- Regresiones de la API: `tests/unit/test_calibration_regression.py` (deuda: 2.271 líneas, partir al tocarlo).
- La suite sin smoke tarda ≈ 30 s en local (25 s y 196 tests el 14/12/2026): se ejecuta entera antes del PR.

## Fixtures
- `tests/conftest.py`: frames BGR sintéticos (`synthetic_bgr_frame`, `synthetic_video_frame`), detecciones (`sample_detections`, `sample_detection_batch`), tracking (`sample_track_frame`), calibración (`reference_control_points`, `reference_homography`), `sample_config` (salida en `tmp_path`), `yolo_mock` y `api_client` con **SQLite aislado por test** en `tmp_path` (nunca `playreveal.db`); la fixture `api` (`ApiFacade`) crea partidas en un estado dado (`make_game`, `add_clusters`) y `force_game(game_id, **campos)` fuerza el estado de una partida para probar un endpoint desde cualquier punto de la máquina de estados. `pytest_configure` fija `YOLO_OFFLINE`, `HF_HUB_OFFLINE` y `TRANSFORMERS_OFFLINE` (el job de CI también) y `weights_file` es un fichero de pesos de mentira en `tmp_path` (el detector exige que exista; ningún test depende de un `yolov8n.pt` suelto en el directorio actual) y `sample_config` lo usa; `api_client` simula `suggest_label_safe` en la frontera: ningún test carga fashion-CLIP ni llega a la red; la caché de CLIP se reinicia antes de cada test.
- Construye detecciones, tracks y líneas temporales con los modelos de dominio (`playreveal/*/models.py`), no con dicts: un dict puede describir un estado que el pipeline no produce.
- Modelos de visión: mock en la frontera (`YOLO`, cliente de Roboflow, CLIP); nunca descargar pesos en un test unitario.

## Checklist de esquinas de vídeo
Planificar los tests de una feature por estas esquinas, no por «camino feliz + bordes + errores»:
- **Vacío / cero / None**: frame sin detecciones, vídeo de 0 frames, track de una sola aparición, sin balón en todo el clip, sin calibración (`court_pos` 0/0).
- **Fronteras temporales**: primer y último frame, hueco de oclusión justo en el umbral (`max_gap_frames`, `max_gap_frames + 1`), corte de plano, repetición (frames que no son juego en directo), cambio de periodo.
- **fps**: vídeo a 25, 30, 50 y 60 fps y `target_fps` distinto del original; nada debe suponer 25.
- **Geometría**: punto fuera de la pista, homografía degenerada (puntos colineales → 422), balón en el aire frente a balón en mano, jugador parcialmente fuera de plano.
- **Identidad**: dos jugadores que se cruzan (cambio de ID), mismo dorsal en los dos equipos, árbitro con color parecido a un equipo.
- **Determinismo y orden**: mismo resultado con la misma entrada (semillas fijas en clustering); funciones puras que no mutan la entrada; orden de registros estable.
- **Idempotencia**: reanudar una etapa o reprocesar no duplica registros ni artefactos.
- **Datos oficiales** (fase 3): reloj restante frente a transcurrido, reloj parado, evento sin reloj, PBP con correcciones posteriores, FEB y FBCYL.
Sin tests de constantes o defaults sueltos (una tabla `parametrize`); texto exacto solo en mensajes críticos de error de la API.

## Prueba de rojo
`.venv\Scripts\python.exe scripts/red_proof.py [--base origin/main] [--strict]` (el pytest de la base corre con el intérprete del `.venv`, que tiene las dependencias; con otro Python un test que ya pasa daba «RED» por un `cv2` ausente) copia los tests nuevos o modificados de la rama (pytest en `tests/`, vitest en `frontend/src`) sobre un worktree temporal de la base y comprueba que al menos uno falla. Solo cuenta como rojo un test que falla o un fichero cambiado que no se puede importar porque la base no tiene la funcionalidad; un `conftest.py` que no carga, una dependencia de terceros ausente, un fallo interno de pytest o todos los tests saltados dan «SIN EJECUTAR» con el motivo (#135). Los ficheros de test renombrados también se miran. Compara **commits** (commitea antes). Un cambio solo de documentación no la necesita. El CI la repite como job informativo; `pre_pr.py` avisa si no hay rojo según el código de salida de `red_proof.py --strict`, y también si el propio script falla.

## CI
`.github/workflows/ci.yml` en cada PR y push a `main`, con `concurrency` (un push nuevo cancela el anterior):
- **backend**: Python 3.11, torch de CPU y versiones fijadas por `constraints.txt`, `ruff check`, `mypy playreveal/`, `pytest -q` (sin smoke, con cobertura ≥ 80 %) y, en PRs, la prueba de rojo (informativa, `continue-on-error`).
- **frontend**: `npm ci`, `npm run lint`, `npm test`, `npm run build` (incluye `tsc -b`). La web se prueba en node (sin jsdom, #120 sigue abierto): la lógica va en módulos puros de `src/lib/` y `src/court/` con su test, y `src/i18n/__tests__` vigila la paridad es/en y el texto literal en JSX.

Los checks requeridos por el ruleset de `main` son los jobs `backend` y `frontend` (ver OPERATIONS).

## Cobertura y calidad
- Cobertura ≥ 80 % (`--cov-fail-under=80` en `pyproject.toml`); medida el 14/12/2026: 83,2 %.
- ruff (`E, W, F, C, N, I, UP`, longitud 100, complejidad ≤ 10), mypy estricto, pre-commit con longitud de fichero (300 código / 500 tests) y complejidad (`scripts/check_file_length.py`, `scripts/check_complexity.py`).

## Antes del PR
`python scripts/pre_pr.py` bloquea si: estás en `main`, la rama no contiene `origin/main`, hay otro PR abierto, `ruff` falla o `tests/test_docs_consistency.py` falla. Avisa de cambios sin commit y de la prueba de rojo. Después: suite sin smoke, `npm run build` si tocaste la web.
