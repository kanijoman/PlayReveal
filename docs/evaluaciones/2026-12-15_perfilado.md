# Perfilado del pipeline por etapa (2026-12-15)

Medición del pipeline actual (#62); se repite tras cada optimización para comparar. Informe generado por `scripts/profile_pipeline.py`.

## Entorno
- Commit: 4e9ab52
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU
- PyTorch: 2.14.1+cu130 (CUDA 13.0)
- Modelo: yolov8n.pt
- Fotogramas procesados a: 1280×720
- Clips: bfl-zamora-1, bfl-zamora-2, bfl-zamora-3, bfl-zamora-4, bfl-zamora-5, zamora-domusa-1, domusa-caceres-1

## Presupuesto (fijado antes de medir)
Procesar un partido de 40 min en menos de su duración: factor de tiempo real ≥ 1,00.

## Resultado por etapa (bfl-zamora-1 (352 fotogramas), bfl-zamora-2 (537 fotogramas), bfl-zamora-3 (589 fotogramas), bfl-zamora-4 (360 fotogramas), bfl-zamora-5 (371 fotogramas), zamora-domusa-1 (494 fotogramas), domusa-caceres-1 (636 fotogramas))

| Etapa | Tiempo (s) | % del total | ms por fotograma |
|---|---:|---:|---:|
| detección (modelo) | 34,7 | 52,9 % | 10,40 |
| decodificación | 13,0 | 19,8 % | 3,89 |
| seguimiento | 9,8 | 14,9 % | 2,93 |
| preprocesado | 5,8 | 8,8 % | 1,73 |
| resto (orquestador, registros, interpolación, otros) | 1,7 | 2,6 % | 0,50 |
| carga del modelo | 0,4 | 0,6 % | 0,11 |
| señales | 0,1 | 0,2 % | 0,04 |
| exportación | 0,1 | 0,2 % | 0,03 |
| **Total** | 65,6 | 100 % | 19,64 |

Régimen estacionario (sin la carga del modelo, 0,4 s): factor de tiempo real **1,71**; un partido de 40 min tardaría **23,4 min**. **Cumple** el presupuesto.

## GPU
- utilización media 14 % (máxima 42 %, 118 muestras)
- VRAM pico asignada 85 MB, reservada 114 MB

## Python
- Cuota de Python (tiempo propio de funciones en Python sobre el total): **40,5 %**; si fueran gratis, el rendimiento subiría como máximo ×1,68 (cota de Amdahl; `cProfile` encarece las llamadas Python, así que es una cota alta).
- Funciones Python con más tiempo propio: `single_object_track.py:139 tlwh` 0,64 s; `single_object_track.py:151 tlbr` 0,48 s; `detector.py:149 _extract_detections` 0,46 s; `typing.py:168 _type_check` 0,33 s; `module.py:1787 _call_impl` 0,23 s; `typing.py:1054 __typing_subst__` 0,18 s; `phase1.py:178 _execute` 0,16 s; `kalman_filter.py:121 multi_predict` 0,15 s
- La cuota supera el umbral propuesto (25 %): **se abre la evaluación de lenguaje** (Rust por PyO3 en el punto caliente, o C++ como ejecutor; DECISIONS).

## Reproducir
```powershell
.venv\Scripts\python.exe scripts/profile_pipeline.py --model yolov8n.pt
```

## Lectura y decisión
- Con `yolov8n.pt` (el modelo más pequeño, 85 MB de VRAM, GPU al 14 %) el pipeline cumple el presupuesto con margen (×1,71); el cuello es la detección (53 %), después la decodificación (20 %) y el seguimiento (15 %, Python puro de ByteTrack). La GPU está infrautilizada: el trabajo es secuencial CPU↔GPU.
- La cuota de Python (40,5 %) supera el 25 % **propuesto**, pero es una cota alta (cProfile encarece las llamadas) y lo midió un modelo que no será el definitivo. **No se decide el lenguaje todavía**: el umbral del 25 % está pendiente de validar por el usuario, y la medición se repite con el detector candidato de la fase 2 (RF-DETR/YOLO mayor), que desplazará el reparto hacia la GPU.
- Candidatos de optimización sin cambiar de lenguaje: solapar decodificación y detección (hilo/cola), procesar por lotes, y vectorizar `tlwh`/`tlbr` del seguimiento.
