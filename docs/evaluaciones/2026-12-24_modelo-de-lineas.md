# Un modelo de líneas para pabellones polideportivos (#188)

Medida del 24/12/2026 (rama `feat/188-modelo-de-lineas`, sobre `0be4010`). Pregunta: ¿se puede encontrar la pista en los tres pabellones del banco donde el análisis salía sin posiciones, con un modelo que **no haya visto ninguno de ellos**? Los que vendrán son cientos y ninguno habrá estado en el entrenamiento.

**Respuesta**: sí. Con un modelo que no conoce el pabellón, la pista se encuentra en los 13 del banco (antes, en 10), a 0,10 m de media.

## Por qué no se encontraba
El modelo anterior aprendió de 15 pabellones de la liga profesional francesa (DeepSportRadar). Los del banco tienen tres cosas que allí no hay:
- **Líneas de otros deportes** por toda la pista: balonmano, fútbol sala, voleibol, bádminton, tenis.
- **Líneas de baloncesto antiguas**: triple a 6,25 m y zona trapezoidal, a veces del color de las de hoy. En `claret-tgn-1` son amarillas unas y otras.
- **Líneas que casi no se ven.** Contraste de cada línea con el suelo que tiene al lado, en niveles de 255 (mediana de la línea en cada imagen):

| Imágenes | < 8 | 8-14 | 14-25 | 25-45 | > 45 |
|---|---|---|---|---|---|
| Francesas | 2 % | 8 % | 12 % | 33 % | 45 % |
| Banco | 11 % | 15 % | 19 % | 31 % | 23 % |
| `claret-tgn-1` | 59 % | 25 % | 2 % | 15 % | 0 % |
| `limahorta-domusa-1` | 22 % | 26 % | 17 % | 10 % | 26 % |
| `zamora-domusa-1` | 18 % | 26 % | 21 % | 26 % | 8 % |
| `adareva-sevilla-1` | 17 % | 8 % | 50 % | 25 % | 0 % |

## Qué se hizo
1. **Imágenes con la pista situada** (`scripts/court_pictures.py`): 728 de DeepSportRadar y 308 del banco, estas con la cámara que sale de los puntos anotados (`playreveal/camera/marked.py`), que cuadra con ellos a 0,03-0,12 m. En todas se sabe quién tapa el suelo (RF-DETR y SAM 2.1): por lo tapado no se pregunta.
2. **Muestras sobre la marcha** (`scripts/court_samples.py`), ninguna repetida:
   - la pista vista desde otro sitio de la grada, con las dos cámaras de cada instante juntas, otras paredes y otra gente;
   - **el suelo de otro pabellón** en el 70 %: otro color de parqué, líneas de otros deportes con sus medidas de reglamento, las de baloncesto antiguas y las nuestras de cualquier color, también cada parte del suyo;
   - el contraste de esas líneas repartido como en el banco; las que ni así se distinguen no se preguntan;
   - luz, enfoque y compresión de una emisión.
3. **La plantilla, al centro de la pintura** (las bandas por fuera de los 28 × 15 m; las demás, por dentro), igual para etiquetar que para calibrar.
4. **Entrenamiento por pabellones** (`scripts/train_court_lines.py`): las dos fuentes (los franceses y el banco) pesan lo mismo y, dentro de cada una, también cada pabellón, tenga las imágenes que tenga; se mide en los que se apartan.
5. **Dos arreglos en el calibrador**, que salieron al medir (abajo): el ajuste se cortaba antes de acabar y la lente se frenaba de más.

## Resultado, en pabellones que el modelo no ha visto
Validación cruzada: tres vueltas, cada una con 4 o 5 de los 13 pabellones apartados. Las tres parten de los pesos aprendidos solo de los franceses (6.000 pasos) y siguen con los franceses y los demás del banco (2.000 pasos). «Ve» es la parte de las líneas a la vista que marca en su sitio; «acierta», la parte de lo que marca en el suelo que está en una línea de verdad. La pista es la que encuentra el producto con esas líneas, y el error se mide en los puntos anotados a mano.

| Clip | Ve / acierta, antes | Ve / acierta, ahora | Encaje, antes → ahora | Error, antes | Error, ahora (peor fotograma) |
|---|---|---|---|---|---|
| `claret-tgn-1` | 1 % / 5 % | 38 % / 70 % | 0,06 → **0,52** | sin pista | 0,15 m (0,24) |
| `adareva-sevilla-1` | 19 % / 53 % | 75 % / 91 % | 0,19 → **0,78** | sin pista | 0,08 m (0,12) |
| `limahorta-domusa-1` | 14 % / 33 % | 54 % / 65 % | 0,20 → **0,66** | sin pista | 0,06 m (0,10) |
| `zamora-domusa-1` | 42 % / 45 % | 87 % / 91 % | 0,43 → **0,91** | 0,10 m | 0,10 m (0,24) |
| `melilla-canarias-1` | 48 % / 40 % | 84 % / 91 % | 0,50 → **0,87** | 0,08 m | 0,06 m (0,12) |
| `castell-salou-1` | 46 % / 72 % | 91 % / 96 % | 0,49 → **0,95** | 0,07 m | 0,06 m (0,08) |
| `coruna-valencia-1` | 50 % / 70 % | 84 % / 94 % | 0,53 → **0,86** | 0,08 m | 0,07 m (0,11) |
| `culleredo-gijon-1` | 31 % / 36 % | 45 % / 48 % | 0,56 → **0,63** | 0,22 m | 0,30 m (0,38) |
| `casablanca-manresa-1` | 57 % / 68 % | 81 % / 92 % | 0,64 → **0,89** | 0,08 m | 0,08 m (0,12) |
| `bfl-zamora-1` | 76 % / 91 % | 93 % / 97 % | 0,74 → **0,90** | 0,16 m | 0,15 m (0,26) |
| `mollet-sese-1` | 71 % / 60 % | 82 % / 85 % | 0,74 → **0,87** | 0,08 m | 0,08 m (0,09) |
| `oses-castellon-1` | 68 % / 76 % | 83 % / 95 % | 0,78 → **0,89** | 0,10 m | 0,06 m (0,09) |
| `domusa-caceres-1` | 72 % / 77 % | 79 % / 93 % | 0,85 → **0,96** | 0,09 m | 0,09 m (0,16) |
| **Media** | 46 % / 56 % | **75 % / 85 %** | 0,52 → **0,82** | 10 de 13, 0,11 m | **13 de 13**, 0,10 m |

- **Los tres que faltaban aparecen**, también `claret-tgn-1`, del que solo se ve el 38 % de las líneas.
- **Ninguno empeora salvo `culleredo-gijon-1`**, cuya pista no mide 28 × 15 m (abajo). El límite acordado es 0,5 m, y ningún fotograma anotado pasa de 0,38.
- **Lo que más aporta son las muestras, y los pabellones del banco rematan.** Solo con los franceses y el generador, sin ninguna imagen del banco, ya se pasa de 10 a 12 pistas y de ver el 46 % de las líneas a ver el 68 %; con los demás pabellones del banco, el 75 % y las 13.

### Dos partidos enteros
Los clips duran un minuto; lo que se analiza son partidos. Los dos completos que hay se han calibrado de una vez, como lo hace el análisis, con el modelo de la vuelta que apartó sus dos pabellones. Para medir el error, cada fotograma anotado del clip se lleva al partido por lo que tienen en común (los clips son capturas de pantalla, con otro recorte):

| Partido | Encaje | Dónde está la cámara | Error en los puntos anotados: media / p90 | Peor fotograma |
|---|---|---|---|---|
| Claret-TGN, 121 min | 0,54 | 13,8 · −11,0 · 4,3 m (en el clip, 13,8 · −11,1 · 4,3) | 0,15 / 0,29 m | 0,23 m |
| Coruña-Valencia, 141 min | 0,85 | 14,0 · −9,2 · 5,9 m (en el clip, 13,9 · −9,2 · 5,9) | 0,07 / 0,13 m | 0,11 m |

En Claret-TGN, donde cuesta ver las líneas hasta a simple vista, la pista cae sobre la pintura desde el salto inicial hasta el final (12 momentos repartidos, mirados uno a uno). Buscar la pista de un partido entero lleva unos 2 minutos.

### El ajuste se cortaba antes de acabar
Con las líneas nuevas, `limahorta-domusa-1` salía a 0,40 m, con un extremo a 0,74 y un encaje de 0,52: mal y sin aviso. Las líneas estaban bien; el ajuste paraba a los 20 pasos (`max_steps`) sin haber llegado. Su lente tuerce el mapa de fotogramas clave, que se hace sin contar con ella, y enderezarlo lleva más:

| `max_steps` | Pasos en cada etapa | Encaje | Error | Peor fotograma |
|---|---|---|---|---|
| 20 (antes) | 20, 20, 20 y 20 | 0,52 | 0,40 m | 0,74 m |
| **200** | 84, 30, 8 y 12 | **0,66** | **0,06 m** | **0,10 m** |

En los otros doce clips nada cambia, tampoco el tiempo: les bastan 17 pasos. Los partidos enteros necesitan hasta 27. Ahora el ajuste sigue hasta que deja de mejorar, y `max_steps` es solo un tope.

### La lente se frenaba de más
`adareva-sevilla-1` y `limahorta-domusa-1` tienen una lente de verdad de 0,14 (el término radial de `camera.model.bend`), y el ajuste la frenaba hacia cero con `usual_lens = 0.03`. Con las líneas del modelo aprendido solo de los franceses, y el ajuste ya completo:

| `usual_lens` | `adareva-sevilla-1` | `limahorta-domusa-1` | Las 12 pistas que encuentra (media) |
|---|---|---|---|
| 0,03 (antes) | 0,38 m | 0,09 m | 0,133 m |
| **0,12** | **0,08 m** | **0,08 m** | **0,107 m** |
| 0,25 | 0,09 m | 0,08 m | 0,106 m |

Ningún pabellón empeora más de 1 cm. Con las líneas de la validación cruzada, que son más y mejores, el freno importa menos: `adareva-sevilla-1` queda a 0,12 m con el de antes y a 0,08 con el nuevo. Pesa cuando el modelo ve poco.

El freno sigue haciendo falta: con una línea de banda puesta 15-30 cm fuera de su sitio, el ajuste sigue sin inventarse una lente de más de 0,015.

### El encaje basta para saber cuándo fiarse (#176)
Cada pabellón se calibró entero, por mitades y por tercios, con las líneas de tres modelos: el que estaba instalado, el que solo conoce los franceses y el de la validación cruzada. Son 207 calibraciones de los doce pabellones de medida oficial, comparadas en toda la pista a la vista con la cámara de los puntos anotados:

| Encaje | Calibraciones | Bien puestas | Separación media, la mayor | Peor fotograma, el mayor |
|---|---|---|---|---|
| 0,17 o menos | 16 | 0 | metros | metros |
| 0,18-0,21 | 8 | 8 | 0,18 m | 0,19 m |
| 0,22-0,38 | 0 | | | |
| 0,39-0,69 | 53 | 53 | 0,15 m | 0,36 m |
| 0,70 o más | 130 | 130 | 0,10 m | 0,20 m |

- **`min_score` se queda en 0,3**, en medio del hueco. Lo que rechaza de más son `adareva-sevilla-1` y `limahorta-domusa-1` con el modelo antiguo; con el nuevo pasan los 13.
- **Los enlaces entre fotogramas no sirven de segundo aviso**: cuadran (95 % o más) en todas las buenas, pero también en 7 de las 16 malas. Una pista puesta donde no es gira con la cámara igual de bien.
- **Con 0,7 o más, un pabellón nuevo puede enseñar al modelo sin que nadie anote su pista** (`scripts/court_pictures.py`, `--sure`).
- **Lo que no nota es una pista de otro tamaño**: `culleredo-gijon-1` pasa con 0,57-0,67 y hasta 0,46 m de separación media (#191).

### Las líneas ya no salen por debajo de la pintura
El modelo anterior las dibujaba 1 o 2 filas por debajo y el producto las subía 2 (`line_drop_px`): se había etiquetado por el borde de la pintura en vez de por el centro. Con los pesos nuevos, en cuatro pabellones no vistos, el error es de 0,087 m sin subirlas, 0,094 con una fila y 0,113 con dos. Se quita el desplazamiento.

### `culleredo-gijon-1` no mide 28 × 15 m
Es el peor de los que encuentra y no por el modelo: sus líneas caen sobre la pintura, y es la plantilla la que deja el triple unos 30 cm por dentro del pintado. Probando otros tamaños, el que mejor cuadra es **27,2 × 14,6 m**: el encaje pasa de 0,63 a 0,78 y el error, de 0,30 a 0,14 m. Con `bfl-zamora-1` la misma prueba devuelve 28 × 15. Por eso no ha enseñado al modelo que se instala, y sus «ve» y «acierta» no significan nada (#191).

## Lo que se instala
Los pesos del producto parten de los mismos y siguen con los franceses y **los 12 pabellones del banco que miden lo que deben**, 316 imágenes: a las de la validación cruzada se suman 32 de los cuatro clips sin anotar del pabellón de `bfl-zamora`, cuya pista encuentra ya el modelo (encaje de 0,91-0,94). Son 4.000 pasos y no 2.000 porque los pabellones apartados todavía mejoraban, sobre todo los difíciles.

`models/court_lines.pt`, SHA-256 `dd170f7e16fb67a5…`. En el banco encuentran las 13 pistas, con un encaje de 0,84-0,97 en los 12 pabellones que ya conocen y de 0,67 en `culleredo-gijon-1`, que no: `claret-tgn-1` pasa de 0,52 sin conocerlo a 0,89, que es lo que gana un pabellón cuando se enseña. Con los guiones del banco (`scripts/predict_calibration.py --auto` y `scripts/evaluate.py`), que además siguen la cámara por todos los fotogramas, el error en los puntos anotados es de 0,06-0,11 m de media en diez clips, 0,15 en `bfl-zamora-1`, 0,18 en `claret-tgn-1` y 0,31 en `culleredo-gijon-1`.

## Lo que no dice
- **No hay ningún pabellón de fuera del banco.** La validación cruzada es lo que se sabe de uno nuevo; confirmarlo con 8-10 clips que no hayan intervenido en nada es lo siguiente, mejor si son pistas de muchos deportes o de poco contraste.
- El encaje de `claret-tgn-1` (0,52) deja poco margen para una pista con las líneas aún más apagadas.
- La primera fase se entrenó con una versión anterior de las muestras, sin la parte del contraste. Repetirla con la de ahora no debería ser peor, pero no se ha medido.

## Decisión
- Se instalan los pesos nuevos; `usual_lens` pasa de 0,03 a 0,12, `max_steps` de 20 a 200, y desaparece `line_drop_px`.
- **Lo que se sabe de unos pesos es lo medido en pabellones apartados.** Los instalados aprenden de todos los que haya, así que medirlos en el banco solo comprueba que nada se ha roto.
- Un pabellón nuevo solo se anota si su pista no se encuentra con un encaje de 0,7.
