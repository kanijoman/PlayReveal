# Repeticiones: los planos que enseñan lo que ya salió (27/12/2026)

## Contexto
La repetición la graba la misma cámara, así que con la pista encontrada sus posiciones parecían juego de verdad: en tres clips del banco sumaban entre un 19 y un 34 % a la distancia recorrida en directo (#19).

- **Datos**: dos partidos enteros de FEB TV (Claret-TGN, 121 min, y Coruña-Valencia, 141 min) y los 17 clips del banco. Base: `c6dca57`.
- **Verdad**: los 278 planos de los dos partidos, clasificados a ojo al medir: 185 de repetición, 89 en directo y 4 que no son ni una cosa ni la otra (negro o rótulos). El usuario marcó las cinco repeticiones del banco y revisó después los 40 tramos encontrados en Claret-TGN: todos son repeticiones. Los 46 de Coruña-Valencia se dan por buenos sin esa segunda revisión.

## Qué se probó
**El marcador no basta.** Falta en las repeticiones, pero también en directo: hasta 2,6 s junto a una cortinilla y un tiempo muerto entero.

**Buscar cada plano en lo que ya salió, sí.** Una repetición son los mismos fotogramas, en orden, a otra velocidad. Se guardan miniaturas del vídeo y de cada una se mide qué parte cambia respecto a la más parecida de los planos anteriores, sin los rótulos.

Lo que cambia se compara con lo que la imagen cambia ella sola en medio segundo, porque en un tiro libre no se mueve casi nada. Una cadena son tres miniaturas o más que siguen a las de la jugada, cada una con menos de 0,6 veces su propio cambio y menos de 0,3 de media. Un plano es repetición si el 10 % de sus miniaturas con movimiento están en alguna.

| Variante | Repeticiones que pierde (de 185) | El plano en directo que más se parece a otro |
|---|---|---|
| **La elegida** | **1** | **0,0 %** |
| Media por debajo de 0,25 | 2 | 0,0 % |
| Media por debajo de 0,35 | 1 | 0,8 % |
| Cada una por debajo de 0,5, sin mirar la media | 1 | 4,7 % |
| Sin tapar los números del marcador, que cambian y la máscara no ve | 5, casi quietas | 0,0 % |

La media es lo que separa: 0,02-0,26 en las repeticiones y 0,25-0,48 en los parecidos casuales del directo. Cortando el directo en 2.736 trozos de 5 s no se marca ninguno; sin mirar la media, 45.

Con un prototipo se vio además que sin quitar los rótulos muchas repeticiones no se encuentran, y que con miniaturas de 64 × 36, o una cada 0,12 s en vez de 0,08, se pierde una más.

## Resultado
| | Claret-TGN | Coruña-Valencia |
|---|---|---|
| Planos de repetición encontrados | 40 de 41 | 144 de 144 |
| Planos en directo marcados | 0 de 43 | 0 de 46 |
| Tramos de repetición | 40, 724 s (9,9 % del vídeo) | 46, 1.008 s (11,9 %) |
| Directo marcado por error, en los bordes | 1,5 s de 109 min | 4,7 s de 125 min |
| Repetición sin marcar | 4,5 s | 0,1 s |
| Tiempo al acabar el vídeo y memoria de las miniaturas | 9,6 s y 327 MB | 10,9 s y 382 MB |

- Van de 0,5 a 1,5 veces la velocidad de la jugada (mediana, 0,9). Las del momento salen 7-17 s después; las de los resúmenes, hasta 100 minutos.
- Los tramos largos (hasta 4,4 min) son los resúmenes del descanso y del final. De cada trozo se sabe a qué instante del partido corresponde.
- **De una pasada y en orden**, como lee el análisis, los dos partidos dan los mismos tramos, fotograma a fotograma, que en las tres partes en que se leyeron para medir. (Al leer por partes hay que numerar por la marca de tiempo: el salto de OpenCV cae de 1 a 6 fotogramas antes, porque el primero de estos ficheros dura 181 y 429 ms.)
- **Banco**: 4 de las 5 repeticiones marcadas, con sus cortinillas. La quinta (`adareva-sevilla-1`, 521-633) es de una jugada anterior al clip. En los otros 14 clips no marca nada.
- **Menos fotogramas por segundo**: 184 de 185 planos a 12,5 fps, 180 a 6 y 170 a 4. Nunca un plano en directo.

**El análisis entero, antes y después**, en los tres clips con repeticiones:

| | domusa-caceres-1 | claret-tgn-1 | adareva-sevilla-1 |
|---|---|---|---|
| Registros en directo que quedan igual | 4.883 de 4.889 | 18.985 de 18.986 | 18.843 de 18.847 |
| Metros en directo | 143 → 143 | 1.040 → 1.040 | 625 → 625 |
| Metros en repeticiones | 48 → 0 | 215 → 0 | 119 → 0 |
| Pares de proximidad en repeticiones | 2.436 → 0 | 3.643 → 0 | 5.153 → 0 |

Los 11 registros que faltan son de cuatro tracks que en directo salen de 1 a 5 fotogramas. Con menos de 10 no se conservan, y antes se salvaban porque su número seguía en la repetición.

La nota del seguimiento no cambia (`domusa-caceres-1`, el único con personas anotadas: HOTA 0,471 y MOTA 0,703 antes y después).

## Qué no arregla
- **Una jugada que no se vio en directo**: la repetición que falta en Claret-TGN es de algo que pasó mientras se veía otra repetición.
- **Un plano casi quieto** (menos del 0,3 % de la imagen cambia en medio segundo) no se busca: un pabellón quieto se parece siempre a sí mismo.
- **Un fundido entre el directo y la repetición**: sin corte son el mismo plano y van juntos. No hay ninguno en lo medido.
- **Tiempos muertos y descansos** cuentan como juego hasta leer el reloj (#31).
- Son dos realizaciones de FEB TV: en otra hay que volver a mirar los umbrales (`ReplayConfig`).

## Decisión
Es repetición el plano con al menos un 10 % de miniaturas que siguen, en orden, a las de uno anterior. Sus fotogramas quedan en la línea temporal, sin posiciones, y nada los cuenta (`playreveal/broadcast`).
