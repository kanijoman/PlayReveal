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

## Leer, detectar y seguir la cámara a la vez (#61)
Las tres cosas iban en fila: la tarjeta gráfica esperaba a que se leyera el vídeo y la CPU a que se detectara. Ahora cada una va en su hilo, y los fotogramas pasan de una a otra en orden. Dos trozos de 40 s del partido, en milisegundos por fotograma:

| | Minuto 30 | Minuto 60 |
|---|---|---|
| En fila | 16,0 | 16,2 |
| A la vez, con tres lotes esperando a la cámara | 10,4 | 10,2 |
| **A la vez, con 32 lotes esperando a la cámara (elegida)** | **9,1** | **9,0** |

Se ven las mismas personas y la misma cámara de las tres maneras. La cámara necesita una cola larga porque va a tirones: junta los fotogramas de tres segundos y los coloca de golpe. Esa cola solo lleva imágenes en gris pequeñas, y la memoria sube de 2,7 a 3,1 GB.

El análisis entero de los tres clips, con el mismo código, da los mismos registros de las dos maneras:

| Fotogramas por segundo, con la búsqueda de la pista | domusa-caceres-1 | claret-tgn-1 | adareva-sevilla-1 |
|---|---|---|---|
| En fila | 28,5 | 31,8 | 32,1 |
| **A la vez** | **35,0** | **48,0** | **43,5** |

Lo que falta ahora es CPU: en el partido trabajan 15 de sus 20 procesadores. El hilo más lento es el de la cámara (8 ms por fotograma; detectar son 7, y leer, 5), pero repartir su trabajo entre más hilos no gana nada. Lo siguiente es quitarle trabajo a la CPU decodificando en la tarjeta gráfica (#59).

## El partido entero
Coruña-Valencia, de una vez: **36 minutos de análisis para 141 de vídeo**, sin errores.

| Paso | Tarda |
|---|---|
| Cargar el modelo | 5 s |
| Buscar la pista | 1 min 41 s |
| Leer, detectar y seguir la cámara | 30 min 12 s (8,5 ms por fotograma) |
| Encontrar las repeticiones | 8 s |
| Seguir a cada persona | 3 min 54 s |
| Medir el movimiento, limpiar, pares, ficheros e informe | 6 s |

- **Memoria**: 4 GB durante la pasada, sin crecer con la duración, y un máximo de 6 GB al medir el movimiento. En la GPU, 0,9 GB.
- **Resultado**: 2,41 millones de registros y 2,46 millones de pares, en 96 MB (más 240 MB del CSV). La pista se conoce en el 99,9 % del directo, y las repeticiones son las 46 que se midieron por separado en `2026-12-27_repeticiones.md`, fotograma a fotograma.
- **Seguir en lo hondo del fichero**: sin las dos últimas partes (minutos 135 a 141 de un fichero de 10,8 GB) ni el seguimiento, el siguiente análisis tarda 6 min 12 s y deja los mismos ficheros, byte a byte. En `timeline.json` cambia la hora en que se hizo.
- **Lo que deja hecho para el siguiente** (`work/`) ocupa 0,4 GB.
- **El otro partido completo** (Claret-TGN, 121 min en un fichero de 5,6 GB): 30 minutos, 5,3 GB de memoria y las 40 repeticiones que revisó el usuario, fotograma a fotograma. La pista se conoce en el 99,6 % del directo.
- **En la web** (#211): un fichero de 10,8 GB, hecho con un clip del banco y relleno, se sube en 56 s y llega idéntico. La primera página del informe del partido tarda 0,25 s; las demás, 3 ms.
