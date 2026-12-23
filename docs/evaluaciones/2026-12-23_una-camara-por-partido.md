# Una sola cámara por partido: revisión de la calibración automática (#179, #187)

Medida del 23/12/2026 en laboratorio (código de prueba fuera del repo, fotogramas muestreados cada 10), sobre la rama `feat/179-banco-pabellones`. Pregunta del usuario: ¿vamos por el camino correcto con la calibración, y se puede mejorar o simplificar? La medida del método ya programado (`playreveal/camera`) está al final; el análisis de un vídeo todavía no lo usa (#20).

## Idea
La cámara de la realización está en un trípode: gira y hace zoom, pero no se mueve. Todos los fotogramas del partido, a través de cortes y repeticiones, son vistas de la misma cámara. En vez de calibrar cada plano por separado (#175), se encuentra la pista una vez para todo el vídeo. Es el supuesto de trabajos como [PTZ-Calib](https://arxiv.org/html/2502.09075v1).

Vale para una posición de cámara. En el banco no hay más: también los cinco planos de `adareva-sevilla-1`, con dos repeticiones y un tiempo muerto, enlazan entre sí con menos de 1,5 px de error. Los planos de otra posición quedarían sin calibrar, nunca ajustados junto con los de la cámara principal.

1. **Enlazar**: cada fotograma muestreado con sus vecinos y con fotogramas clave de todo el clip (SIFT + RANSAC), sin distinguir planos.
2. **Ajustar la cámara**: rotación y focal de todos los fotogramas a la vez, con coste robusto.
3. **Encontrar la pista solo con las líneas**: 120.000 cámaras físicas al azar en 6 fotogramas, puntuadas contra los mapas de líneas por clase, y ajuste conjunto de una única homografía sobre 24 fotogramas repartidos. Sin modelo de puntos ni puntos manuales.

El **encaje** es la fracción de la plantilla a menos de 2 px (a 960 px de ancho) de una línea detectada de su clase.

## Resultado en los clips anotados
| Clip | Producto de hoy: media / p90; < 0,5 m | Una cámara: media / p90; < 0,5 m | Encaje |
|---|---|---|---|
| `casablanca-manresa-1` | 0,39 / 0,84 m; 7 de 10 | **0,19 / 0,46 m; 10 de 10** | 0,60 |
| `coruna-valencia-1` | 0,38 / 0,91 m; 8 de 10 | **0,12 / 0,20 m; 10 de 10** | 0,64 |
| `zamora-domusa-1` | 0,26 / 0,52 m; 12 de 12 | **0,15 / 0,30 m; 12 de 12** | 0,63 |
| `bfl-zamora-1` | 0,18 / 0,29 m; 18 de 18 | 0,17 / 0,28 m; 18 de 18 | 0,94 |
| `domusa-caceres-1` | **0,13 / 0,23 m**; 17 de 17 | 0,16 / 0,31 m; 17 de 17 | 0,87 |
| `claret-tgn-1` | 5 sin calibrar y 5 a 8-21 m, sin avisar | no encuentra la pista | 0,04 |

## Clips sin anotar
Revisados a ojo en 6 fotogramas y contra las líneas que detecta el modelo; no es un error contra una verdad anotada.

| Clip | Encaje | Píxeles de línea a la pista (mediana) | Línea de medio campo (mediana) |
|---|---|---|---|
| `mollet-sese-1` | 0,96 | 0,07 m | −0,01 m |
| `culleredo-gijon-1` | 0,76 | 0,11 m | +0,04 m |
| `oses-castellon-1` | 0,76 | 0,10 m | +0,03 m |
| `castell-salou-1` | 0,74 | 0,05 m | 0,00 m |
| `melilla-canarias-1` | 0,67 | 0,05 m | +0,01 m |
| `limahorta-domusa-1` (líneas reentrenadas) | 0,57 | 0,14 m | **−0,29 m** |
| `adareva-sevilla-1` (líneas reentrenadas) | 0,57 | 0,10 m | **+0,88 m** (2 fotogramas) |

## Qué hace falta para que funcione
- **El ajuste conjunto de la cámara no es opcional.** Con solo encadenar los enlaces parece que todo está enlazado (100 % de los fotogramas en 12 de 13 clips), pero un tercio de los de `claret-tgn-1` queda a cientos de píxeles de su sitio, incluidos tres anotados. Los pares de vecinos que discrepan más de 8 px pasan de 93 a 2 en `limahorta-domusa-1`, de 35 a 0 en `claret-tgn-1` y de 26 a 0 en `casablanca-manresa-1`. Tarda entre 1 y 13 s por clip.
- **Con puntos anotados, dejando fuera cada fotograma**, el error baja con ese ajuste de 0,18 a 0,09 m en `casablanca-manresa-1` y de 3,89 a 0,18 m en `claret-tgn-1`; en los otros cuatro queda en 0,08-0,15 m.
- **La máscara de rótulos del producto sale vacía en los clips con repeticiones** (#186): el marcador enlazaba vistas distintas.

## Modelo de líneas
Reentrenado 15 minutos (8 épocas) con etiquetas automáticas de 9 clips y una muestra igual de DeepSportRadar, sin los tres clips que fallaban: `limahorta-domusa-1` pasa de 0,12 a 0,57 de encaje y `adareva-sevilla-1` de 0,00 a 0,57. `claret-tgn-1` sigue sin salir (0,04): no ve sus líneas amarillas finas. Continúa en #188.

## Cuánto hay que anotar y calcular
- **4 fotogramas por clip bastan si están bien elegidos** (izquierda, centro y derecha): con ellos, los demás anotados quedan a 0,07-0,18 m en los 6 clips, igual que usando todos. Mal elegidos, el error teórico se multiplica por 7 en `culleredo-gijon-1` (0,05 a 0,34 m). Los 10 de `adareva-sevilla-1` no veían el centro de la pista.
- **1 fotograma de cada 10 e interpolar** añade entre 0 y 0,09 m (4 clips). El producto de hoy registra todos, a 7-9 fps.

## Lo que no dice
- **Son 13 clips de un minuto como mucho.** El primer partido entero está al final.
- **El encaje separa bien las pistas encontradas (0,57-0,96) de las no encontradas (0,00-0,12)**, pero con los mismos 13 clips con los que se ha mirado. No detecta un desajuste local: `adareva-sevilla-1` da 0,57 con 0,9 m de error en el centro.
- **No se sabe de dónde sale el desajuste de `limahorta-domusa-1` y `adareva-sevilla-1`.** Son dos clips con mucho barrido o mucho cambio de zoom; falta probar la distorsión de la lente y ajustar la cámara y la pista a la vez.
- Los clips de etiquetas automáticas no valen para medir el modelo reentrenado.

## Decisión
- **Una calibración por partido** sustituye a la calibración por plano (DECISIONS, 23/12/2026; #187). El modelo de puntos se retira.
- **4 fotogramas por clip** en los que faltan por anotar (DECISIONS, 23/12/2026).

## Medida final, con el código del repo (#187)
`scripts/predict_calibration.py --auto` (un fotograma clave cada 2 s, sin puntos manuales, pesos instalados) y `scripts/evaluate.py`. De momento solo lo usa el banco: `Phase1Pipeline` sigue recibiendo la homografía de fuera hasta #20.

| Clip | Antes: media / p90 | Ahora: media / p90 | Peor fotograma | Encaje |
|---|---|---|---|---|
| `coruna-valencia-1` | 0,38 / 0,91 m | **0,09 / 0,15 m** | 0,13 m | 0,52 |
| `casablanca-manresa-1` | 0,39 / 0,84 m | **0,10 / 0,19 m** | 0,23 m | 0,64 |
| `domusa-caceres-1` | 0,13 / 0,23 m | **0,10 / 0,18 m** | 0,17 m | 0,85 |
| `zamora-domusa-1` | 0,26 / 0,52 m | **0,12 / 0,24 m** | 0,23 m | 0,42 |
| `bfl-zamora-1` | 0,18 / 0,29 m | **0,15 / 0,21 m** | 0,27 m | 0,74 |
| `culleredo-gijon-1` | sin medir | 0,22 / 0,44 m | 0,25 m | 0,56 |
| `limahorta-domusa-1` | sin medir | sin pista, con aviso (rechazo injusto, ver abajo) | — | 0,19 |
| `adareva-sevilla-1` | sin medir | sin pista, con aviso (rechazo justo: su cámara está a 0,58 m) | — | 0,18 |
| `claret-tgn-1` | 5 sin calibrar y 5 a 8-21 m, sin avisar | sin pista, con aviso | — | 0,06 |

- **`culleredo-gijon-1` pasa del criterio de #187** (0,20 m de media) por la longitud de su pista (#191). Todos los fotogramas anotados quedan por debajo de 0,3 m.
- **Interpolar cuesta más en los arranques y frenazos.** Colocando también los fotogramas intermedios en los tramos más bruscos de 9 clips, el error medio del peor tramo va de 0,03 a 0,22 m, y el peor fotograma queda a 0,44 m (`limahorta-domusa-1`, #193).
- Entre 26 y 40 fps con lectura y modelos, tres clips a la vez. Antes, 7-9 fps.
- **Partido entero**: `calibrate_video` sobre los 141 minutos del vídeo de Coruña-Valencia, con calentamiento y descansos, tarda 100 s. Una sola cámara deja los 10 fotogramas anotados a 0,08 / 0,14 m (el peor, a 0,12 m), con 0,59 de encaje, y no se nota deriva a lo largo del partido.

### Cuatro errores corregidos por el camino
- **El modelo dibuja las líneas 1 o 2 filas por debajo de las pintadas** (a 1.920 px, medido sobre la imagen en los 13 pabellones). Subirlas 2 (`line_drop_px`) baja la media de los seis clips de 0,157 a 0,125 m. Un desplazamiento por clase no mejora más.
- **Una línea fuera de su sitio se disfrazaba de lente.** `culleredo-gijon-1` salía a 0,39 m con una lente de −0,08 que los enlaces entre fotogramas desmienten (0,000). Con `usual_lens` en 0,03 baja a 0,22 m y los demás no cambian. `limahorta-domusa-1` y `adareva-sevilla-1` sí tienen lente (0,16 y 0,17 con sus puntos anotados): frenarla mueve su pista 0,04 y 0,07 m.
- **El marcador pegaba el principio de `zamora-domusa-1` a otra vista**, hasta a 9,6 m de su sitio y sin aviso; ninguno de esos 44 fotogramas está anotado. La máscara de rótulos necesita ocho vistas distintas y en 16 s no las hay, así que 90 puntos del marcador decían que la cámara no se había movido y ganaban a los de la pista. Ahora un enlace en el que nada se mueve solo vale si lo apoya el 15 % de los puntos de la imagen; si no, el movimiento se busca en los demás. Quitando la máscara a propósito en los 13 clips, los enlaces falsos bajan de 2.206 a menos de 100 y se conserva el 98 % de los buenos. Con ella no cambia nada, tampoco entre fotogramas separados por minutos en el partido entero.
- **La cámara viajaba a través de las cortinillas.** En `adareva-sevilla-1`, el gráfico entre el directo y la repetición tapa la imagen poco a poco y no cuenta como corte: se interpolaba por detrás un giro de hasta 18° que no existe. Ahora una muestra que no se puede colocar parte el plano. De las 1.700 muestras de 12 clips, las cinco que no se colocan son cortinillas; ninguna se pierde por un giro rápido.

### Cuándo creer el encaje
Con etiquetas que no pueden ser las suyas (barajadas entre fotogramas, de otro clip o cabeza abajo), la mejor cámara en un sitio posible da 0,19 como mucho, y 0,08 o menos en casi todos los clips en que la cámara gira. No cuentan `bfl-zamora-1` y `domusa-caceres-1` barajados: la cámara casi no se mueve y sale la misma pista. Las diez pistas encontradas dan 0,42 o más, y el umbral queda en 0,3. Mirados uno a uno, ningún fotograma clave de esas diez encaja menos de un tercio de lo normal en su clip, así que no hay ninguno mal colocado.

**El umbral rechaza una pista bien puesta.** La cámara que descarta en `limahorta-domusa-1` (0,19) está a 0,10 / 0,15 m de los 4 fotogramas que el usuario anotó después (el peor, a 0,14 m): el modelo ve pocas líneas, pero en su sitio. Bajarlo no basta, porque la de `adareva-sevilla-1` (0,18) sí está mal: a 0,58 m de media de sus 4 fotogramas anotados. Tampoco las separa contar qué parte de las líneas vistas encaja (0,30 y 0,48) ni cuántas clases de línea (4 y 4). Lo que mejor las distingue es quitar una clase de línea cada vez y ver cuánto se mueve la pista: 0,08 m la buena y 0,17 m la mala (#176). La otra vía es ver más líneas (#188).

### La pista de Culleredo no mide 28 m
Con los puntos anotados y sin líneas salen 27,4 ± 0,2 m; en las demás, 28,0-28,3 m. De ahí sale el resto de su error (#191).

### Los clips son capturas de pantalla, y no deforman
Aviso del usuario. El clip de Coruña guarda la misma escala que el partido original a lo ancho y a lo alto (0,7500 y 0,7502), y el marcador de FEB conserva su proporción (1 % de margen) y su sitio en los 11 clips comprobados. Las capturas solo recortan entre 30 y 75 filas. Aun estirando la altura un 6 %, el error apenas cambia: lo absorbe la altura de la cámara.

### Probado y descartado
- Reentrenar el modelo de líneas con volteos en los dos ejes: no quita el desplazamiento y empeora `culleredo-gijon-1`.
- Llevar cada etiqueta a la cresta de brillo de la línea: 30 s por clip, y pierde líneas.
- Centrar la lente en lo que dicen los enlaces: igual que frenarla hacia cero, con más código.
