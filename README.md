# PlayReveal

Análisis de vídeo de baloncesto: a partir de un partido (fichero o URL) obtiene estadísticas por jugador —también las que la estadística oficial no recoge, como distancia recorrida o tiempo con el balón—, un jugada a jugada automático y análisis táctico de sistemas ofensivos y defensivos.

Forma parte de la suite **BasketLab**: para los partidos de FEB y FBCYL usa el jugada a jugada, la plantilla y el mapa de tiros oficiales que ya recoge BasketLab, y le devuelve un paquete de datos de vídeo.

## Estado
En desarrollo. Hoy procesa vídeo de emisión (tipo FEB TV) y de cámara fija: detección, seguimiento, pista encontrada sola en el vídeo, equipos y árbitros separados solos e informe de calidad. Todavía no sabe quién es cada jugador. Hoja de ruta: [docs/ROADMAP.md](docs/ROADMAP.md).

## Puesta en marcha
Requisitos: Python 3.11, Node 20+, GPU NVIDIA recomendada.
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 -c constraints.txt
.venv\Scripts\python.exe -m pip install -e ".[dev]" -c constraints.txt
.venv\Scripts\python.exe scripts/fetch_rfdetr_weights.py                            # pesos del detector
.venv\Scripts\python.exe scripts/fetch_looks_weights.py                             # red que separa los equipos
cd frontend; npm ci; cd ..

.venv\Scripts\python.exe -m uvicorn playreveal.api.main:app --reload --port 8000   # API
cd frontend; npm run dev                                                           # web en http://localhost:5173
```
Los pesos del modelo que encuentra la pista se entrenan aparte; sin ellos el análisis no da posiciones. Más detalle (pesos de modelos, variables de entorno): [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Documentación
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): arquitectura y API.
- [docs/VISION.md](docs/VISION.md): modelos de visión y licencias.
- [docs/DATA_FORMATS.md](docs/DATA_FORMATS.md): formatos y contratos con BasketLab.
- [docs/TESTING.md](docs/TESTING.md): tests y CI.
- [docs/DECISIONS.md](docs/DECISIONS.md): decisiones tomadas.
