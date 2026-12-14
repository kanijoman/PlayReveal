# Decisiones tomadas (para Claude)

Lo decidido y no re-debatible, con su razón, fecha y excepciones; [CLAUDE.md](../CLAUDE.md) lleva una línea por decisión y apunta aquí. Una decisión nueva se añade aquí (la más reciente primero dentro de cada sección) y su línea allí. Si la evidencia cambia, se reabre explícitamente («Sustituye a …»), no se mantiene una convención obsoleta.

## Mapa del documento
- Producto y alcance -> qué es PlayReveal y para qué vídeo.
- Modelos y licencias -> qué se puede usar y dónde.
- Stack y arquitectura -> plataforma, cómputo, integración con BasketLab.
- Proceso de desarrollo -> modelo de trabajo, ramas, calidad, revisión.
- Cuestiones abiertas -> lo que aún no está decidido.

## Producto y alcance
- **Prioridad: vídeo de emisión tipo FEB TV (14/12/2026).** Cámara que sigue el juego, con zoom, cortes y repeticiones. Exige calibración por frame y detectar planos y repeticiones desde la fase 2. Razón: es el vídeo de los partidos FEB que BasketLab ya tiene con PBP, plantilla y SHOTCHART, y su marcador permite anclar el PBP oficial al vídeo. Consecuencia aceptada: solo se observa a quien está en plano; toda métrica física lleva su cobertura. La cámara fija (grabación de club) va después. Sustituye al supuesto implícito de la Ola 1 (cámara fija, homografía única).
- **El PBP oficial es la columna vertebral cuando existe (14/12/2026).** Para partidos FEB/FBCYL, el vídeo enriquece y valida el PBP oficial (instante de cada evento, identidad, posiciones) en lugar de reconstruirlo desde cero; el camino solo-visión queda para partidos sin PBP. Razón: es la verdad de referencia gratuita y restringe la identidad a la plantilla y a los 5 en pista.

## Modelos y licencias
- **Solo modelos y librerías permisivos en el producto; VLM solo local; sin APIs externas de LLM (14/12/2026).** Apache/MIT/BSD (RF-DETR Nano-Large, SAM 2.1, SigLIP, Qwen3-VL, SmolVLM2, supervision, OpenCV). Ultralytics (AGPL-3.0, también para pesos afinados) solo en experimentos; el código actual la usa y se sustituye en la fase 2. Razón: el producto puede acabar siendo un servicio comercial de la suite, y AGPL obligaría a publicar el código o pagar licencia; sin LLMs externos, en línea con BasketLab (coste, privacidad del vídeo, dependencia). Excepción: SAM 3 / SAM 3.1 (SAM License de Meta, comercial con restricciones) se acepta para pre-anotar y entrenar; en producción solo con una excepción explícita registrada aquí.
- **Medir antes de elegir (14/12/2026).** Todo cambio de modelo o algoritmo se justifica con el banco de evaluación (fase 1), separado por partido. La detección y el seguimiento se eligen con la comparativa A/B/C de la fase 2 ([VISION.md](VISION.md)), con el presupuesto de tiempo fijado antes de medir.

## Stack y arquitectura
- **Python como lenguaje único; el rendimiento sale de la GPU, de motores de inferencia y de datos en columnas (14/12/2026, #58).** Entrenamiento, evaluación y pipeline en Python, con una sola implementación de cada modelo: la del autor (RF-DETR, SAM, SigLIP, Qwen3-VL se publican, entrenan y exportan desde PyTorch). La inferencia optimizada es un **artefacto generado** (ONNX/TensorRT, FP16, por lotes) desde ese modelo y verificado con un test de equivalencia contra PyTorch, nunca código mantenido a mano. Palancas de rendimiento, por orden: inferencia optimizada, decodificación por GPU, solapar etapas, datos en columnas en vez de objetos por detección, y algoritmo (saltar planos que no son juego, detectar a menos fps e interpolar) (#59, #60, #61). Razón: entre el 80 y el 95 % del tiempo es inferencia en kernels CUDA, que no se aceleran cambiando el lenguaje que los llama; lo que Python sí penaliza tiene arreglo sin salir de él. Descartados: Go (sin ecosistema de CUDA ni de modelos); C++ para todo, también entrenamiento (LibTorch obliga a portar y mantener modelos, pérdidas y recetas de terceros: una segunda implementación, y la evaluación y la anotación seguirían en Python). Excepciones: Rust por PyO3 solo para un punto caliente de CPU medido; C++ solo como ejecutor de los mismos artefactos si aparece el requisito de tiempo real en directo. **Se reabre** si el perfilado por etapa (#62), tras las optimizaciones, muestra una pérdida de rendimiento grande atribuible a Python.
- **Repositorio aparte, producto de la suite BasketLab, integrado por contratos (14/12/2026).** Entran plantilla, PBP y SHOTCHART de FEB/FBCYL desde los datos de BasketLab; sale un paquete de vídeo versionado (manifiesto + Parquet) que BasketLab puede consumir en Talent y en el scouting. Razón: PlayReveal necesita GPU y PyTorch (gigas de dependencias) que harían más pesado el CI de BasketLab (10-18 min); choca con su decisión de no tener servidor de API (BasketLab #1199); y una cola de PRs propia no compite con Talent, prioridad de BasketLab hasta abril de 2027. Descartado: meterlo en el monorepo de BasketLab ahora. Se reevalúa la fusión cuando BasketLab consuma la salida (fase 7).
- **Cómputo local primero, worker preparado para la nube (14/12/2026).** Procesamiento por lotes en la GPU local (RTX 5070 Laptop de 8 GB) con un worker y una cola persistente; la interfaz del worker es la frontera para un worker en la nube bajo demanda, aplazado. Razón: coste cero y vídeo privado en local; un partido de 40 min en 30-90 min es aceptable para análisis posterior.
- **Procesamiento por etapas con artefactos Parquet (14/12/2026).** Cada etapa reejecutable y reanudable; sustituye a la línea temporal en memoria + JSON único, que no escala a un partido completo.
- **Stack web alineado con BasketLab (14/12/2026).** React 18, Vite 5, Tailwind 3, TanStack Query v5; se sube de versión junto con BasketLab, no por separado, y se adopta su preset de diseño en la fase 7.
- **Python 3.11 + FastAPI + SQLAlchemy/SQLite (04/2026).** Se mantienen; las migraciones pasan a Alembic (fase 2).

## Proceso de desarrollo
- **Modelo de trabajo de BasketLab/AportIQ (14/12/2026).** CLAUDE.md terso + docs «para Claude» con «Mapa del documento» y estado vigente (historia en `evaluaciones/`), TDD con prueba de rojo (`scripts/red_proof.py`), umbrales de calidad (300/500 líneas, 40 por función, complejidad 10, anidación 3), backlog en épicas con sub-issues nativos y etiquetas `area:*`, un PR por bloque con un commit por issue, limpieza tras integrar. Sustituye a las antiguas instrucciones de Copilot del repositorio.
- **Integración con merge commit y ramas borradas al integrar (14/12/2026).** Para conservar un commit por issue; `main` protegido por ruleset.
- **Un solo PR abierto a la vez (14/12/2026).** Se prepara la rama y se espera; `pre_pr.py` lo bloquea.
- **CodeRabbit bajo demanda (14/12/2026).** `auto_review` desactivado; un `@coderabbitai review` por PR de complejidad media o alta; si topa con el límite, se integra sin revisión.

## Cuestiones abiertas
- Derechos de uso del vídeo de emisión descargado por URL (misma cautela que BasketLab #637): de momento solo contenido sobre el que el usuario tiene derechos, sin decisión de producto.
- Ganador de la comparativa A/B/C y, si gana SAM 3.1, la excepción de licencia en producción.
- Fuente de los datos de BasketLab para el adaptador (exportación local frente a ficheros publicados) en la fase 3.
- Cuándo abordar la cámara fija (grabaciones de club) tras la emisión.
