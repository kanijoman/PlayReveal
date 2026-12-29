# Operaciones (para Claude)

## Mapa del documento
- Entorno local -> Python, torch con CUDA, frontend.
- Pesos de modelos y datos -> dónde están y cómo se obtienen.
- Servidores de desarrollo -> API y web.
- Variables de entorno -> `.env`.
- GitHub -> ruleset, integración, etiquetas, CodeRabbit.
- Hook antes del PR -> `pre_pr.py` desde el harness.

## Entorno local
Windows 11, PowerShell, ruta de usuario con espacios (citar rutas). GPU: RTX 5070 Laptop (Blackwell, sm_120, 8 GB).
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
# torch PRIMERO, con CUDA (las ruedas de PyPI son CPU y no conocen sm_120)
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 -c constraints.txt
.venv\Scripts\python.exe -m pip install -e ".[dev]" -c constraints.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # debe dar True
.venv\Scripts\python.exe scripts/fetch_rfdetr_weights.py   # pesos del detector; los de la pista, abajo
.venv\Scripts\python.exe scripts/fetch_looks_weights.py    # red que mira a las personas (equipos y árbitros)
cd frontend; npm ci
```
- Usar siempre `.venv\Scripts\python.exe`, nunca el Python global.
- **Versiones fijadas**: `constraints.txt` guarda las versiones exactas de un entorno que funciona (sin el sufijo `+cu130`, así que vale también para torch de CPU en el CI). Una actualización se hace a propósito: subir, pasar la suite, `pip freeze --exclude-editable` sin sufijos locales y commitear. Motivo: el 14/12/2026 la suite tenía 15 fallos por deriva (supervision 0.31 sacó ByteTrack al paquete `trackers`; `pyproject.toml` acota `supervision<0.31` hasta migrar en la fase 2).
- Si `ultralytics` se instala antes que torch, arrastra torch de CPU: reinstalar torch con el índice de CUDA.
- Entrenar con Ultralytics en Windows: `workers=0` (con `workers` > 0 el cargador de datos se bloquea sin error; medido en #20).
- Blackwell exige PyTorch ≥ 2.7 con CUDA ≥ 12.8; PyTorch anunció retirar CUDA 12.8 a partir de la 2.12, por eso se usa el índice `cu130`.

## Pesos de modelos y datos
- `*.pt`, `models/runs/`, `models/roboflow_dataset/`, `models/looks/`, `data/`, `outputs/` y `tests/fixtures/videos/` están ignorados por git.
- `outputs/<partida>/work/` es lo que un análisis deja hecho para el siguiente (0,4 GB por partido, #17). Se puede borrar para ganar sitio, o para que se haga todo de nuevo. Subir un vídeo por la web ocupa el doble mientras se copia: primero va entero a la carpeta temporal del sistema (#211).
- **Al arrancar, la API dice en el log qué pesos faltan** y cómo obtenerlos (`missing_weights`, `playreveal/pipeline/weights.py`), y arranca igual: lo ya analizado se puede ver. Un análisis sin los del detector termina en `FAILED`, con un `ModelLoadError` que nombra la ruta y la orden que los descarga (los modelos se cargan antes del primer frame); sin los de la pista sale sin posiciones, y sin los del aspecto de las personas, sin equipos ni árbitros, las dos cosas con aviso.
- **Detector** (#158): RF-DETR Small con el checkpoint COCO. `scripts/fetch_rfdetr_weights.py` lo baja a `PLAYREVEAL_RFDETR_WEIGHTS_DIR` (la caché de RF-DETR, `~/.cache/roboflow/models`). Otro tamaño: `--size medium` y `PLAYREVEAL_RFDETR_SIZE=medium`.
- **Modelo de líneas de la pista** (#188, `CourtModelsConfig`): `models/court_lines.pt` (U-Net ResNet34, 7 clases de línea; necesita `segmentation-models-pytorch`). Se carga solo de disco: sin él no hay calibración automática y la carga falla con la ruta que falta. La prueba `tests/smoke/test_court_models_smoke.py` lo usa si está. Se obtiene así en la RTX 5070 Laptop:
  1. Bajar DeepSportRadar Basketball Instants de Kaggle a `data/external/deepsport/` (token de Kaggle del usuario).
  2. Preparar las imágenes de sus 15 pabellones (≈ 5 min; sigue donde se quedó): `scripts/court_pictures.py deepsport data/external/deepsport data/court-lines/deepsport`.
  3. Aprender de ellas: `scripts/train_court_lines.py data/court-lines/deepsport --install` (≈ 1 h; ocupa casi toda la GPU: nada más a la vez).
  4. Preparar las del banco (≈ 5 min), una carpeta por partido; con los pesos del paso 3 entran también los clips sin anotar: `scripts/court_pictures.py bench data/court-lines/bench`. Al repetirlo, las imágenes de cada clip sustituyen a todas las suyas anteriores (y se retiran si su pista ya no se encuentra); un vídeo ilegible es un `FALLO` y se sigue con los demás.
  5. Seguir aprendiendo de todas (≈ 40 min): `scripts/train_court_lines.py data/court-lines/deepsport data/court-lines/bench --hold-out culleredo-gijon --init models/court_lines.pt --steps 4000 --lr 2e-4 --install`. Culleredo queda fuera porque su pista no mide 28 × 15 m y enseñaría líneas donde no están (#191). Sus imágenes salen porque está anotada; las de un pabellón sin anotar cuya pista mida otra cosa las descarta ya `court_pictures.py`.
- **Un pabellón nuevo** se le enseña al modelo solo si su pista no sale en su sitio: mejora ese pabellón, no los demás (#201). Se hace así: alta de un clip suyo en el banco, `scripts/court_pictures.py bench data/court-lines/bench --clips <clip>` y otra vez el paso 5. **No hace falta anotarlo si el análisis ya encuentra su pista** con un encaje de 0,7 o más: aprende con la cámara encontrada. Si no llega, el guion lo dice (`OMITIDO`) y se anota la pista: se añaden el clip y 3 o 4 fotogramas suyos a `bench/court-frames.json` (la web solo muestra los de esa lista; míralos antes: cada uno con 4 puntos de la pista o más a la vista, sin gente encima, y entre todos la izquierda, el centro y la derecha), se extraen con `scripts/bench.py court-frames`, se anotan en la web (abajo, 4 ter) y se repite `court_pictures.py`. Para comparar maneras de entrenar, `--hold-out <partido> ...` los aparta del aprendizaje, también a su gente recortada, y mide en ellos.
- **Aspecto de las personas** (#22): `scripts/fetch_looks_weights.py` baja SigLIP 2 (1,5 GB) y deja en `models/looks/` la mitad que ve imágenes (189 MB). Lo aprendido para leerla va en el repositorio (`playreveal/identification/looks.npz`); se rehace con `scripts/learn_looks.py` (medio minuto) si se etiquetan más personas o cambia la red.
- **Partidos oficiales** (#220): se leen del repositorio privado `basketlab-archive` con la sesión de `gh` de quien arranca la API (`gh auth status`; otro repositorio, `PLAYREVEAL_MATCHES_ARCHIVE_REPO`). Lo leído queda en `data/matches/`, que se puede borrar; la lista se vuelve a pedir cada hora y cada competición solo si ha cambiado (sin red, se usa la última copia que haya). Es lo único de la API que sale a la red, junto con la página de cada club en la FEB (sus equipaciones), y solo al elegir partido: el análisis sigue sin red. **PlayReveal es público y esos documentos no**: ninguno va a git, tampoco como fixture.
- **YOLO, para comparar**: `PLAYREVEAL_MODEL_PATH=yolov8n.pt` con el fichero ya descargado a propósito (`.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"` lo deja en el directorio actual; el detector no acepta un nombre de release que no esté en disco). Sus pesos solo valen para él, así que dar esa variable lo elige, salvo que `PLAYREVEAL_DETECTOR_BACKEND` diga otra cosa. El modelo de balón entrenado en abril (`models/basketball_ball.pt`) y su dataset no se conservaron.
- `scripts/download_models.py` descarga el dataset de Roboflow (`ROBOFLOW_*`) y afina YOLOv8n (partido en `scripts/roboflow_api.py`, `scripts/yolo_dataset.py` y `scripts/yolo_train.py`). La clave viaja como parámetro de la URL, así que ningún error sale con ella: `roboflow_api` los convierte en `RoboflowError` con la ruta y el estado, sin la URL ni la excepción original (#138); el zip se baja en streaming a disco con barra de progreso. Se sustituirá por el flujo de RF-DETR de la fase 2 (pesos versionados con manifiesto y suma de control).
- Los smoke usan los pesos de arriba y el clip `domusa-caceres-1` del banco; se saltan si faltan.
- **Sin red en ejecución** (#108): los pesos solo se descargan a propósito (`scripts/download_models.py`, y los de SAM/HF la primera vez que se usan), nunca como efecto de un análisis o una petición. Cargar el detector local comprueba que el fichero de pesos existe (`require_local_weights`: `YOLO_OFFLINE` no impide que Ultralytics descargue un nombre de release como `yolov8s.pt`, #147; un fichero ausente es un `ModelLoadError` que explica cómo obtenerlo), fija `YOLO_OFFLINE=1`, `HF_HUB_OFFLINE=1` y `TRANSFORMERS_OFFLINE=1` si no están definidas (`playreveal/offline.py`; un valor explícito gana) y apaga en memoria la telemetría de uso de Ultralytics sin tocar su `settings.json`.
- Banco de evaluación: clips y anotaciones en `data/bench/` (o `PLAYREVEAL_BENCH_DIR`), fuera de git; el manifiesto `bench/manifest.json` sí se versiona. Alta de un clip copiado en `data/bench/clips/`: `.venv\Scripts\python.exe scripts/bench.py add <ruta> --id <clip> --game <partido> --kind broadcast|single_camera --source ... --rights ...`; comprobación: `scripts/bench.py verify` (con progreso; `--no-frozen` se salta el escaneo de vídeo congelado; formato en DATA_FORMATS).
- Anotación del banco:
  1. SAM 3 (restringido): acepta la licencia en https://huggingface.co/facebook/sam3 y ejecuta `.venv\Scripts\hf.exe auth login` con un token de lectura.
  2. CVAT local (MIT) en Docker Engine dentro de WSL 2 (Ubuntu-24.04; Docker Desktop no hace falta): Docker desde el repositorio apt oficial, `git clone https://github.com/cvat-ai/cvat /root/cvat` y `docker compose up -d` en esa carpeta (como root en la distro); superusuario con `wsl -d Ubuntu-24.04 -u root -- docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'`; interfaz en http://localhost:8080 desde Windows. La distro se para sin sesiones abiertas: mantén una (`wsl -d Ubuntu-24.04`) o pon `vmIdleTimeout=-1` en `%UserProfile%\.wslconfig`. En `.env`: `CVAT_URL`, `CVAT_USER`, `CVAT_PASSWORD` (entre comillas simples si lleva `#`, `$` o espacios). Cliente: `.venv\Scripts\python.exe -m pip install -e ".[annotation]" -c constraints.txt`.
  3. `scripts/preannotate_sam.py [--clips ...] [--force]` (≈ 2,5 s/frame en la RTX 5070, unas 2,5 h el banco entero; barra de progreso; se salta los clips con `cvat.xml` y un clip fallido no para los demás).
  4. `scripts/cvat_bench.py upload <clip> --source <bench_dir>/preannotations` (`data/bench` salvo `PLAYREVEAL_BENCH_DIR`): crea la tarea `<clip>` con el vídeo y las etiquetas y sube el borrador con fotogramas clave dispersos (`PreannotationConfig.cvat_keyframe_tolerance_px`, 2 px); se niega a pisar una tarea que ya tenga anotaciones (`--force`) y, si la tarea ya existe, pone antes al día sus etiquetas. En CVAT se corrige todo (cajas, `team`/`jersey`, esqueleto `court` en fotogramas clave) según los criterios de anotación de DATA_FORMATS. Una tarea conserva las etiquetas con las que se creó: `scripts/cvat_bench.py update-labels [<clip> ...] [--dry-run]` añade a las existentes los atributos que les falten (p. ej. `name`) y da a los nodos de la pista sus nombres legibles, sin tocar anotaciones ni atributos previos; es idempotente y sin clips recorre todo el manifiesto.
  4 bis. Pista: coloca 4 nodos del esqueleto `court` en un fotograma clave y ejecuta `scripts/cvat_bench.py court-draft <clip>` (`--dry-run` para ver qué añadiría); añade los demás nodos proyectados y se corrigen arrastrando (detalle y límites en DATA_FORMATS). Con cámara móvil: guarda en CVAT, `download` del clip y anota antes sus planos en `segments.json`; mide a mano las anclas de cada plano en `<bench_dir>/court-anchors/<clip>.json` (`PLAYREVEAL_BENCH_DIR`, por defecto `data/bench`; otra ruta con `--anchors`) y `scripts/cvat_bench.py court-propagate <clip> --frames …` deja propuesta la pista en esos fotogramas (recarga CVAT después).
  4 ter. **Pista en la web** (#183; para los clips de `bench/court-frames.json` sustituye a CVAT): `.venv\Scripts\python.exe scripts/bench.py court-frames` extrae las imágenes de esos fotogramas (con progreso; conserva las ya extraídas), y con la API y Vite en marcha (abajo) la página «Banco: pista» (http://localhost:5173/bench/court) los muestra uno a uno. Al colocar puntos se dibuja la pista que definen y se marcan en rojo los que no cuadran; se guarda con «Guardar» en el `keypoints.json` del clip. Descargar de CVAT uno de esos clips trae solo sus cajas: la pista de la web se conserva (#184).
  5. `scripts/cvat_bench.py download <clip>` exporta «CVAT for video 1.1» y lo importa al banco (`import <clip> <zip>` hace lo mismo con un export manual); planos, eventos y lecturas del marcador físico a mano en los JSON; `scripts/bench.py verify`.

- **Perfilado del pipeline**: `.venv\Scripts\python.exe scripts/profile_pipeline.py [--rfdetr-size ... | --model <pesos de YOLO>] [--clips ...] [--sin-python]` mide por etapa (buscar la pista, decodificación, imagen en gris, preprocesado, detección, seguimiento, seguir la cámara, posiciones, señales, exportación) el tiempo propio (sin el de las etapas que llama; lo que se hace una vez por partido no cuenta para el presupuesto; las que van a la vez, #61, suman más que el total, y lo que una espera a otra se cuenta aparte), la utilización de la GPU (nvidia-smi), la VRAM y la cuota de Python (cProfile, con todo en fila: solo ve un hilo), y escribe el informe `AAAA-MM-DD_perfilado.md` en `docs/evaluaciones/` con el veredicto frente al presupuesto de tiempo real (`EvaluationConfig.budget_*`, `python_share_alert`).

## Servidores de desarrollo
```powershell
.venv\Scripts\python.exe -m uvicorn playreveal.api.main:app --reload --port 8000
cd frontend; npm run dev      # Vite :5173, proxy /api y /media → :8000
```
Los logs de uvicorn no se versionan (`*.log` en `.gitignore`).

## Variables de entorno
`.env` en la raíz (ignorado); plantilla en `.env.example`: `PLAYREVEAL_BENCH_DIR`, `PLAYREVEAL_RFDETR_SIZE`, `PLAYREVEAL_MODEL_PATH` y `PLAYREVEAL_BALL_MODEL_PATH` (YOLO), `ROBOFLOW_API_KEY` y `ROBOFLOW_WORKSPACE`/`ROBOFLOW_PROJECT`/`ROBOFLOW_VERSION` (dataset). Ningún secreto en git, logs ni fixtures.

## GitHub
- Repositorio `kanijoman/PlayReveal` (público). Backlog en issues: épicas con sub-issues nativos (`gh api repos/kanijoman/PlayReveal/issues/<N>/sub_issues`), etiquetas `area:*`, `bug`, `epic`, `deferred`, `prioridad:*`, `tech-debt`, `testing`.
- `main` protegido por ruleset: solo PRs, sin force-push ni borrado, checks `backend` y `frontend` requeridos. Solo merge commit (squash y rebase desactivados) y borrado de la rama al integrar.
- **CodeRabbit bajo demanda**: `.coderabbit.yaml` con `auto_review` desactivado; un `@coderabbitai review` por PR de complejidad media o alta, vigilado con `Monitor`. No revisa un PR de más de 100 ficheros (#212). Si responde con ese límite o con el de cuota, se integra sin revisión.
- Fallo de CI ajeno al código: `gh run rerun --failed`.

## Hook antes del PR
`python scripts/pre_pr.py --hook` lee la llamada de herramienta por stdin y solo actúa ante `gh pr create` (también `gh pr new` y `gh.exe`; sale con 2 para detenerla). El repo no trae la configuración del hook: para activarlo, el usuario añade en `.claude/settings.json` un hook `PreToolUse` con `"matcher": "Bash|PowerShell"` (aquí los comandos van por las dos herramientas) y el comando `.venv\Scripts\python.exe scripts/pre_pr.py --hook`.
