# PlayReveal — contexto para Claude
Doc solo para Claude: terso, sin duplicar el código. Humanos: [README.md](README.md).

## Identidad
Análisis de vídeo de baloncesto (fichero o URL) → estadísticas por jugador (también las que la oficial no da: distancia, velocidad, tiempo con balón), PBP automático y análisis táctico (sistemas ofensivos y defensivos). **Producto de la suite BasketLab en repo aparte**, integrado por contratos: entran plantilla, PBP y SHOTCHART de FEB/FBCYL desde BasketLab; sale un paquete de vídeo versionado.
**Stack:** Python 3.11 · PyTorch (CUDA ≥ 12.8, RTX 5070 Laptop 8 GB) · RF-DETR + ByteTrack (supervision) · FastAPI + SQLAlchemy/SQLite · React 18 + Vite 5 + TypeScript + Tailwind 3 + TanStack Query v5.
**Estado (29/12/2026):** analiza de una vez la grabación entera de un partido, y sigue donde se quedó si se corta (detección, tracking, pista encontrada sola una vez por partido, equipos y árbitros separados solos, repeticiones aparte, señales, informe de calidad), sin pasos a mano; el partido oficial se puede elegir por competición y equipo y pone nombre a los equipos; un vídeo del ordenador se analiza sin copiarlo; sin identidad de jugador. Fase actual: 2, modernización de la percepción en **emisión tipo FEB TV** (ver [docs/ROADMAP.md](docs/ROADMAP.md)).

## Mapa de documentación (leer cuando…)
| Doc | Léelo cuando |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | toques paquetes de `playreveal/`, API, BD, worker, config/env |
| [docs/VISION.md](docs/VISION.md) | toques detección, tracking, calibración, equipos, modelos o sus licencias |
| [docs/DATA_FORMATS.md](docs/DATA_FORMATS.md) | toques la línea temporal, artefactos, el paquete de salida o el contrato con BasketLab |
| [docs/TESTING.md](docs/TESTING.md) | escribes/ejecutas tests, CI, cobertura, checklist de esquinas de vídeo |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | entorno local, GPU, pesos de modelos, servidores de desarrollo, GitHub, CodeRabbit |
| [docs/UI.md](docs/UI.md) | toques la web: flujo de páginas, i18n, convenciones de componentes |
| [docs/ROADMAP.md](docs/ROADMAP.md) | fases, épicas, deuda técnica, límites conocidos |
| [docs/DECISIONS.md](docs/DECISIONS.md) | dudas si algo ya está decidido (no re-debatir): razón, fecha y excepciones |

Los docs no se leen enteros: `grep -n '^#' docs/X.md` da el índice (cada uno empieza con `## Mapa del documento`) y se lee solo la sección. La historia vive en `docs/evaluaciones/` (`AAAA-MM-DD_slug.md`): al documentar, el doc dice lo que **es**.

## ❌ TDD ES OBLIGATORIO — NUNCA SALTAR ESTE PASO
> **Si modificas código sin haber escrito antes el test que falla → PARA. Escribe el test primero.**

1. `tests/unit/test_<feature>.py` (o el fichero existente del módulo): test que describe el comportamiento.
2. Ejecutarlo y confirmar **rojo**. 3. Mínimo código para pasar → **verde**. Refactor con el test en verde.
4. **Prueba de rojo**: los tests nuevos (pytest y vitest) deben fallar contra la base: `.venv\Scripts\python.exe scripts/red_proof.py` (compara **commits**: commitea antes; el CI la repite como job informativo).
5. Estado de test **alcanzable**: detecciones, tracks y líneas temporales construidas con `tests/tables.py`, los modelos de dominio (`playreveal/*/models.py`) y las fixtures de `tests/conftest.py`, no dicts inventados que el pipeline no puede producir.
**Bug → test de regresión** (`test_<síntoma>_regression` o clase con docstring que describe síntoma y arreglo) que reproduce el fallo exacto y va en el mismo commit. No existe «fix pequeño» sin test.

## Reglas de implementación
- **Infer > ask**; **busca patrones** antes de crear; **adapta > duplica** (80 % de coincidencia ⇒ extiende); **DRY/SOLID**: el router orquesta, el dominio calcula, la BD persiste; dependencias inyectadas por config/factoría.
- **Library-first**: librería mantenida antes que código propio (supervision, scikit-learn, polars, OpenCV). Un fallback propio solo como emergencia y etiquetado.
- **Licencias**: no son criterio de elección (21/12/2026: el producto probablemente no se productifique); se anotan en el informe de cada medida y en VISION. Sin APIs externas de LLM; VLM solo local.
- **Medir antes de cambiar**: un cambio de modelo o algoritmo se justifica con el banco de evaluación (`docs/evaluaciones/`), separado por partido (sin fuga train/val).
- **Código, docstrings y comentarios en inglés; docs y textos de UI en español** (la UI es bilingüe es/en con `useT()`).
- **Preguntar solo por**: umbrales de negocio o de calidad, alcance ambiguo, decisiones de producto o de licencia.
- **Todo proceso largo muestra progreso** (hecho/total, transcurrido y estimado): `tqdm` en scripts, `progress_cb` en pipeline y API; nunca solo una línea al final.
- **Esperas largas (CI, instalaciones, procesado de vídeo)**: `Monitor` o `run_in_background` con latido cada 5 min y un mensaje al usuario por evento (estado, qué falta, fallos). Nunca `sleep` en primer plano.
- **Testing tras features**: guiado por el **checklist de esquinas de docs/TESTING.md** (corte de plano, repetición, oclusión, balón ausente, fps variable, sin calibración, vacío/None/cero, determinismo); sin tests de constantes sueltas (una tabla `parametrize`); mocks solo en fronteras (modelo, red, disco de vídeo).

| Tocas… | Ejecuta (PowerShell) |
|---|---|
| `playreveal/<paquete>` | `.venv\Scripts\python.exe -m pytest --no-cov tests/unit/test_<paquete>*.py` y los tests funcionales que lo usan |
| `playreveal/api` | lo anterior + `tests/unit/test_calibration_regression.py tests/functional` |
| `frontend/` | `cd frontend; npx vitest run <ruta>; npm run build` |
| docs o `CLAUDE.md` | `.venv\Scripts\python.exe -m pytest --no-cov tests/test_docs_consistency.py` |
| `scripts/` | `.venv\Scripts\python.exe -m pytest --no-cov tests/test_pre_pr.py tests/test_red_proof.py tests/test_bench_script.py tests/test_evaluate_script.py tests/test_predict_pipeline_script.py tests/test_annotation_scripts.py tests/test_court_floor_scripts.py tests/test_court_samples_scripts.py tests/test_court_pictures_scripts.py tests/test_court_training_scripts.py tests/test_looks_scripts.py` |
La suite completa sin smoke tarda 3-4 min (≈ 1 min en partes a la vez, docs/TESTING.md): ejecútala antes del PR (`pytest -q --no-cov`).

## Calidad (antes de escribir y cada ~100 líneas)
| Comprobación | Umbral | Acción |
|---|---|---|
| Líneas del archivo | >300 aviso · >500 **parar** (tests: 500) | extraer módulo/helper **ahora** |
| Longitud de función | >40 | dividir antes de seguir |
| Complejidad ciclomática | >10 (ruff `C901`) | dividir |
| Duplicación | similar existente | reutilizar/extraer helper |
| Anidación / condicionales | >3 niveles o >5 | refactorizar |
**Refactor ANTES, no después.** Si el archivo ya supera límites (lista en ROADMAP «Deuda»), no añadas código sin avisar: *"Antes de implementar X, [archivo] tiene [problema]. ¿Procedo con 1) refactor + feature (recomendado) 2) solo feature (deuda) 3) solo refactor?"*

## Backlog = GitHub Issues
**Antes de proponer o elegir tarea**: `gh issue list --state open --label bug --json number,title,createdAt`, luego `--label epic` y `--search "created:>=AAAA-MM-DD"` desde la última vez; `gh issue view N` de los candidatos. Prioridad: `bug` > bloqueantes del trabajo en curso > `prioridad:alta` > resto; avisa de issues nuevos. Referencia el issue en rama/commit/PR (`Closes #N`). **Épicas** (`epic`, sub-issues nativos, etiquetas `area:*`): una funcionalidad no está resuelta hasta cerrar sus sub-issues; no saltes de épica sin cerrar la activa (salvo acuerdo; `deferred` para lo aplazado). Hallazgo nuevo → **issue** (con `archivo:línea`, efecto y corrección), no una nota en docs.

## Flujo git
1. Antes de crear rama: `git fetch && git checkout main && git merge --ff-only origin/main`. Rama `tipo/<issue>-<slug>` (`feat`, `fix`, `test`, `refactor`, `docs`, `ci`). `main` protegido (ruleset): solo PRs; se integra con **merge commit**.
2. **Un bloque de funcionalidad = un único PR**, agrupado por naturaleza (misma épica/área/ficheros), con **un commit por issue** (`Closes #N` en cada uno; Conventional Commits en español: `fix(tracking): …`) con su ciclo TDD y la sincronización de docs; propón el bloque antes de empezar y ábrelo al terminarlo. Pocos PRs, completos (~8-12 issues como máximo).
3. No mezcles naturalezas: bug urgente o cambio de CI van aparte; un cambio de reglas o docs viaja **dentro** del PR del bloque como un commit más.
4. **Nunca abras un PR mientras haya otro abierto** (cualquiera): prepara la rama y espera; `pre_pr.py` lo bloquea.
5. **Checklist previa al PR**: `python scripts/pre_pr.py`: rama ≠ main, rebase sobre `origin/main`, ningún otro PR abierto, ruff, docs; avisa de árbol sucio y prueba de rojo.
6. **Commit, push y PR sin preguntar si no hay ningún PR abierto**. Pie: `Co-Authored-By: Claude …`. PR de complejidad media/alta (lógica nueva, varias capas, contratos): **un** `@coderabbitai review` al completarlo, vigilado con `Monitor`; aplica lo pertinente sin más rondas. Nunca en docs, tests, config o arreglos pequeños; si hay límite de cuota, se integra sin revisión.
7. Fallo de CI ajeno al código (red, runner): `gh run rerun --failed` y una línea al usuario. Un fallo real se arregla en el mismo PR.

## Tras integrar un PR: limpieza obligatoria (antes de seguir)
1. **Git**: `git fetch --prune`, ff de `main`, borrar ramas locales integradas; comprobar `git branch -r` y `gh pr list`.
2. **Issues**: cerrar resueltos, comentar parciales (`Refs #N`), actualizar épicas y ROADMAP si cambió el estado, crear issues para hallazgos o trabajo diferido, revisar duplicados y los nuevos del usuario.
3. **CI en `main`**: `gh run list --branch main`; un fallo = arreglo o issue.
4. Resumir al usuario (ramas, issues, CI) y proponer la siguiente tarea.

## Definición de hecho (sincronizar docs — obligatorio)
Antes del commit/PR, actualiza (y borra lo que ya no sea cierto) los docs afectados; `tests/test_docs_consistency.py` lo hace cumplir en parte (paquetes y routers sin documentar, enlaces y rutas rotos).
| Si cambias… | actualiza |
|---|---|
| paquete de `playreveal/`, router, BD, worker, config/env | docs/ARCHITECTURE.md |
| modelo, etapa de percepción, umbral de detección/tracking, licencia | docs/VISION.md |
| línea temporal, artefacto, paquete de salida, contrato con BasketLab | docs/DATA_FORMATS.md |
| tests, CI, cobertura, fixtures | docs/TESTING.md |
| entorno, GPU, pesos, servidores, GitHub | docs/OPERATIONS.md |
| páginas, i18n, componentes | docs/UI.md |
| fase, épica, deuda, límite conocido | docs/ROADMAP.md |
| decisión, regla de trabajo, comando | docs/DECISIONS.md / este archivo (≤ 170 líneas; el detalle va a docs/) |

## Patrones obligatorios
- **Pipeline**: el orquestador solo secuencia (`playreveal/pipeline/phase1.py`); la lógica vive en el paquete de su etapa; funciones puras para transformar registros (no mutan la entrada).
- **Config**: todo umbral en `playreveal/config.py` (`Phase1Config`, inmutable; los de la pista y la cámara, en `playreveal/config_court.py`; los de las repeticiones, en `playreveal/config_broadcast.py`; los de las señales, en `playreveal/config_signals.py`; los de quién es quién, en `playreveal/config_people.py`; los de los partidos oficiales, en `playreveal/config_matches.py`); nada de números mágicos en el dominio; overrides por env `PLAYREVEAL_*`.
- **Imports perezosos** de `cv2`, `torch`, `ultralytics`, `sklearn`, `transformers` dentro de las funciones de routers y modelos (coste de importación y ABI).
- **API**: endpoints síncronos (`def`) salvo que de verdad esperen algo; todo error de frontera como `HTTPException` con `detail` legible, nunca un 500 sin capturar.
- **BD**: tests con SQLite aislado por test (fixture `api_client` en `tests/conftest.py`), nunca `playreveal.db`.
- **Texto**: todo `read_text`/`write_text`/`open` en modo texto lleva `encoding="utf-8"` (test AST, #110); cada `main` de `scripts/` empieza con `make_output_safe()` (`scripts/console_output.py`).
- **Web**: textos con `useT()` y clave en `es` y `en` en el mismo commit; tipos en `frontend/src/api/types.ts` espejo de `playreveal/api/schemas.py`; sin `any`; todo `useMutation` con `onError` visible.

## Pitfalls
| ❌ No | ✅ Sí |
|---|---|
| suponer una homografía válida para todo el vídeo | calibración por frame en emisión (VISION) |
| proyectar el balón en vuelo con la homografía del suelo | solo vale con el balón en contacto o en mano (VISION, límite conocido) |
| `frame_rate=25` o fps supuestos | fps efectivos del flujo procesado (`VideoReader.effective_fps`): `frame_idx` cuenta frames remuestreados |
| reloj de FEB como tiempo transcurrido | es tiempo **restante** del periodo (DATA_FORMATS) |
| medir un modelo con frames del partido de entrenamiento | separación por partido |
| Python global | `.venv\Scripts\python.exe` |
| `bash -c` con heredoc largo en Windows | escribir el script a un fichero y ejecutarlo |
| `git stash` para la prueba de rojo | `git show main:fichero` o `scripts/red_proof.py` |

## Decisiones tomadas (no re-debatir; detalle en [docs/DECISIONS.md](docs/DECISIONS.md))
- **Repo aparte, producto de la suite BasketLab, integrado por contratos** (14/12/2026); fusión reevaluada cuando BasketLab consuma la salida.
- **Emisión tipo FEB TV primero** (14/12/2026): calibración por frame, planos y repeticiones; cámara fija después.
- **Una sola calibración por partido** (23/12/2026): la cámara gira y hace zoom, pero no se mueve; automática y solo con las líneas de la pista (#187).
- **El modelo de líneas se juzga en pabellones que no ha visto** (24/12/2026, #188); uno nuevo se anota y se le enseña solo si su pista no sale en su sitio, porque no mejora los demás (28/12/2026, #201).
- **Una repetición se reconoce porque enseña lo que ya salió**, no por el marcador; queda en la línea temporal, sin posiciones (27/12/2026, #19).
- **Los equipos y los árbitros los separa el análisis**, por cómo visten y dónde están; nadie los marca antes (28/12/2026, #22, #219).
- **El partido oficial se elige, nunca es obligatorio, y sale del archivo de BasketLab** (29/12/2026, #220).
- **La web lleva el diseño de BasketLab, copiado, y un vídeo del ordenador no se copia ni se borra** (29/12/2026, #51, #223).
- **VLM local, sin APIs externas de LLM** (14/12/2026); la licencia de modelos no condiciona la elección (21/12/2026).
- **Cómputo local primero, worker preparado para la nube** (14/12/2026).
- **Python como lenguaje único**; rendimiento por GPU (lotes y media precisión; sin motores exportados mientras no compensen, #60) y datos en columnas; Rust solo en puntos calientes medidos; se reabre con el perfilado (#62) (14/12/2026).
- **Modelo de trabajo de BasketLab/AportIQ, merge commit, CodeRabbit bajo demanda, un PR abierto a la vez** (14/12/2026).

## Comandos
```powershell
.venv\Scripts\python.exe -m pytest -q --no-cov                       # suite sin smoke (unit, functional, docs, scripts)
.venv\Scripts\python.exe -m pytest -q -m smoke                       # smoke: modelos reales sobre un clip del banco (pesos y data/bench)
.venv\Scripts\python.exe -m ruff check . ; .venv\Scripts\python.exe -m mypy playreveal/
.venv\Scripts\python.exe -m uvicorn playreveal.api.main:app --reload --port 8000   # API :8000
cd frontend; npm run dev                                            # Vite :5173
cd frontend; npm run lint; npm test; npm run build
python scripts/pre_pr.py                                            # antes de gh pr create (usa el .venv)
gh issue list --label epic                                          # épicas abiertas
```
Entorno (torch con CUDA, pesos, `.env`): docs/OPERATIONS.md. CI y cobertura: docs/TESTING.md.
