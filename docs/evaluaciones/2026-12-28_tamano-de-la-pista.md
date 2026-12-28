# El tamaño de la pista, medido con la cámara (#191)

28/12/2026, rama `feat/191-tamano-de-la-pista`. Datos: los 17 clips del banco (13 partidos) y los dos partidos enteros, con los pesos instalados del modelo de líneas (`dd170f7e16fb67a5…`), que han aprendido de todos esos pabellones menos `culleredo-gijon`.

## Qué cambia
La calibración suponía 28 × 15 m. Ahora, con la cámara ya ajustada a una pista oficial, se ajusta otra vez con el largo y el ancho libres. Cada extremo conserva sus medidas (zona, aro, triple) y la línea central queda en medio. Las posiciones se entregan en metros reales, junto con el tamaño de la pista (DECISIONS).

## `culleredo-gijon-1` mide 27,3 × 14,6 m

| | Con 28 × 15 m | Con su tamaño |
|---|---|---|
| Encaje | 0,67 | 0,80 |
| Error en los puntos anotados, media | 0,31 m | 0,14 m |
| Peor fotograma | 0,39 m | 0,17 m |

- Es el único pabellón que el modelo de líneas no conoce, y aun así las líneas y los puntos anotados, que son independientes, señalan casi el mismo tamaño.
- Entero, por mitades y por tercios sale siempre de 27,29-27,39 × 14,62-14,70 m.
- El error se mide contra una pista del tamaño que se ha encontrado. No es del todo independiente, pero dos números no pueden absorber los 27 puntos de cuatro fotogramas.
- Aun así, uno de cada diez puntos se va a más de 0,35 m.

## Las oficiales siguen siendo oficiales
El tamaño que saldría de dejarlo libre, en los otros 16 clips, en sus mitades y tercios y en los dos partidos:

| | Lo que más se aparta un lado de 28 × 15 m |
|---|---|
| 16 clips enteros | 0,29 m (`limahorta-domusa-1`), 0,14 m el siguiente |
| Mitades y tercios | 0,28 m (`limahorta-domusa-1`), 0,27 m (`melilla-canarias-1`) |
| Claret-TGN, 121 min | 0,06 m |
| Coruña-Valencia, 141 min | 0,09 m |

Por eso un lado tiene que apartarse más de **0,4 m** para creerlo; por debajo, la pista es exactamente la oficial y su calibración no cambia. `limahorta-domusa-1` podría medir de verdad 27,7 × 14,8 m, y darla por oficial cuesta 2 cm (0,075 m de error en vez de 0,052).

## Una pista mal puesta no se disfraza de otra
Más libertad podría hacer pasar por buena una pista que está donde no es. Se han forzado 132 ajustes de doce pabellones con la cámara movida hasta 5 m de su sitio:

| Freno hacia 28 × 15 m (`usual_court_m`) | Mal puestas que se apartan más de 0,4 m de la oficial | Mejor encaje de una mal puesta |
|---|---|---|
| **1 m** | **ninguna** | 0,41 |
| 3 m | 2 (28,6 × 15,7 y 27,2 × 15,2 m, con encaje de 0,34 y 0,30: llegarían a `min_score`) | 0,40 |

Se queda en 1 m, y además un tamaño no oficial exige un encaje de **0,5** (`other_size_min_score`). El precio es que una pista mucho más corta sale algo larga: una sintética de 26 × 14 m mide 26,1 × 14,1, con 8 cm de error.

## Coste
El segundo ajuste añade de 1 a 6 s en un clip y unos 35 s en un partido entero, que tarda más de media hora en analizarse.

## Lo que no dice
- Solo hay **un** pabellón real con la pista de otro tamaño. Los clips nuevos de #201 dirán si 0,4 m y 0,5 son buenos límites.
- No se ha probado una pista cuyas zonas o triples tampoco midan lo oficial.
- La pista marcada a mano sobre un fotograma se sigue dando por oficial (#195).

## Decisión
- El tamaño se mide siempre y se entrega con las posiciones.
- Una pista de otro tamaño no enseña al modelo de líneas: sus imágenes se etiquetarían con la plantilla oficial. `scripts/court_pictures.py` la descarta si nadie la ha anotado; las anotadas se apartan con `--hold-out`.
