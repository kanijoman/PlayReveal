# Un partido completo de una vez (28/12/2026)

## Contexto
Un partido de FEB TV dura entre dos horas y dos horas y media de grabación. Hasta ahora no se podía analizar entero: 141 minutos pedían 15-18 GB de memoria y unas dos horas, y si algo fallaba había que empezar de cero (#17).

- **Datos**: Coruña-Valencia (141 min, 1080p, 212.049 fotogramas) y los tres clips del banco con repeticiones. Base: `cc19aea`.
- **Equipo**: RTX 5070 Laptop de 8 GB, 20 procesadores lógicos y 32 GB de memoria.

## Detección por lotes y en media precisión (#60)
La detección era el 63 % del tiempo de análisis. Medido en 384 fotogramas del minuto 30, con RF-DETR Small:

| Cómo detecta | ms por fotograma | Detecciones que pierde y añade (de 5.265) | Lo que se mueve una caja (mediana) |
|---|---|---|---|
| De uno en uno, precisión completa (antes) | 14,7 | — | — |
| De ocho en ocho | 8,2 | ninguna | 0 |
| De ocho en ocho, el modelo entero en float16 | 5,3 | 13-16 y 12-17 | 0,26 px |
| **De ocho en ocho, `autocast` a float16 (elegida)** | **5,7** | **7 y 10** | **0,03 px** |
| De dieciséis en dieciséis, `autocast` | 5,7 | las mismas | 0,03 px |
| De ocho en ocho, float16 y grafo compilado | 4,8 | como el modelo entero en float16 | 0,26 px |

Las que cambian estaban en el umbral (0,45-0,49 de confianza). El grafo compilado gana menos de 1 ms, por debajo de lo que cuesta decodificar, y mueve las cajas diez veces más: no se exporta a ONNX ni a TensorRT.

**El análisis entero, antes y después:**

| | domusa-caceres-1 | claret-tgn-1 | adareva-sevilla-1 |
|---|---|---|---|
| Fotogramas por segundo, con la búsqueda de la pista | 18,9 → 29,7 | 18,3 → 31,2 | 19,5 → 31,7 |
| Posiciones que siguen estando, a menos de 10 cm | 99,98 % | 99,60 % | 99,73 % |
| Lo que se mueven (mediana) | 0,4 mm | 0,4 mm | 0,4 mm |
| Metros recorridos | 143 → 143 | 1.040 → 1.035 | 625 → 626 |

La nota del seguimiento de `domusa-caceres-1`, el único con personas anotadas, no cambia (HOTA 0,471, MOTA 0,703, balón 0,274/0,982).

Si un lote falla, sus fotogramas se repiten uno a uno: solo queda vacío el que falla de verdad.

## Los registros, en tablas (#17)
Lo que se sabe de cada persona en cada fotograma era un objeto de Python por registro, y la línea temporal, un JSON con todos. Ahora son tablas (polars), escritas en Parquet. **Los registros son los mismos**: en los tres clips del banco coinciden los 52.611, y ninguna medida cambia en más de una millonésima.

Con los registros de un clip repetidos hasta el tamaño de un partido (3,25 millones; 2,7 millones de pares), todo lo que se hace con ellos después de seguir a cada persona:

| | Antes (estimado de 6 minutos medidos) | Ahora (medido) |
|---|---|---|
| Medir el movimiento, limpiar, pares y resumen | — | 5 s |
| Escribir la línea temporal | JSON de unos 2 GB | 0,1 s y 30 MB |
| Memoria del proceso, máximo | 15-18 GB | 3,4 GB, sin los modelos |

## Seguir donde se quedó (#17)
El vídeo pasa en partes de cinco minutos, y cada una se guarda al terminar, igual que la cámara y el seguimiento. El siguiente análisis del mismo vídeo sigue desde ahí.

**Se obtiene lo mismo.** Los tres clips del banco dan los mismos registros por partes que de una vez. Y un análisis de `claret-tgn-1` (en partes de 8 s, para que tuviera varias) matado a mitad y lanzado otra vez deja sus cinco ficheros idénticos, byte a byte, a los de uno que nadie tocó:

| | Tarda |
|---|---|
| De una vez | 68,5 s |
| Matado a los 39 s, con tres partes de nueve hechas, y lanzado otra vez | 36,7 s más |
| Otra vez, con todo hecho | 6,0 s |

Seguir obliga a saltar dentro del vídeo, y no todos los ficheros saltan donde se les pide. Los dos partidos completos y cuatro clips aciertan siempre (24 saltos, ≤ 0,2 s cada uno); si uno falla se nota, porque los instantes de los 50 fotogramas anteriores tienen que ser los que ya se leyeron, y se cuenta desde el principio.
