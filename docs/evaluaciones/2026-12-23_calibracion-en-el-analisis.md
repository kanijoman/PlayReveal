# La calibración por partido dentro del análisis (#20, #179, #193)

Medidas del 23/12/2026 sobre la rama `feat/20-calibracion-en-el-analisis`, que parte de `2a216b0`. Continúa [2026-12-23_una-camara-por-partido.md](2026-12-23_una-camara-por-partido.md), donde se eligió el método.

## Los 13 pabellones, con la pista anotada en todos (#179)
El usuario terminó de anotar la pista de los clips nuevos el 23/12/2026. `scripts/predict_calibration.py --auto` y `scripts/evaluate.py`, sin puntos manuales, con los cambios de esta rama:

| Clip | Media / p90 | Peor fotograma anotado | Encaje |
|---|---|---|---|
| `castell-salou-1` | 0,07 / 0,11 m (4) | 0,08 m | 0,50 |
| `melilla-canarias-1` | 0,07 / 0,11 m (4) | 0,15 m | 0,49 |
| `mollet-sese-1` | 0,07 / 0,12 m (4) | 0,09 m | 0,74 |
| `casablanca-manresa-1` | 0,08 / 0,16 m (10) | 0,13 m | 0,64 |
| `coruna-valencia-1` | 0,09 / 0,14 m (10) | 0,13 m | 0,52 |
| `domusa-caceres-1` | 0,10 / 0,19 m (17) | 0,17 m | 0,85 |
| `oses-castellon-1` | 0,10 / 0,19 m (4) | 0,13 m | 0,78 |
| `zamora-domusa-1` | 0,11 / 0,22 m (12) | 0,23 m | 0,42 |
| `bfl-zamora-1` | 0,15 / 0,20 m (16) | 0,27 m | 0,74 |
| `culleredo-gijon-1` | 0,21 / 0,43 m (4) | 0,24 m | 0,56 |
| `limahorta-domusa-1`, `adareva-sevilla-1`, `claret-tgn-1` | sin pista, con aviso | — | 0,19 · 0,18 · 0,06 |

Entre paréntesis, los fotogramas puntuados. **En los diez pabellones donde se encuentra la pista, ningún fotograma anotado pasa de 0,27 m**; el límite fijado por el usuario es 0,5 m. En ocho de los diez, la media está entre 0,07 y 0,11 m, que es lo que se equivoca quien marca los puntos. Los cuatro clips anotados al final confirman lo que ya se veía sin sus puntos. De los tres sin pista, uno se rechaza de más (`limahorta-domusa-1`, a 0,10 m de sus puntos: #176), otro con razón y del tercero el modelo no ve las líneas (#188).

## Seguir la cámara: cortes que no se veían y arranques bruscos (#193)
La verdad de esta medida es colocar **todos** los fotogramas uno a uno en 9 tramos de 30 s del partido entero de Coruña-Valencia y en los 13 clips, y compararlos con lo que da `follow`, que solo coloca algunos. El error es la distancia media en la pista entre donde las dos cámaras ponen los mismos píxeles.

### Seis cortes sin detectar en 4 minutos y medio
Entre dos planos del mismo pabellón, `follow` hacía viajar la cámara de uno a otro, con errores de metros durante hasta 9 fotogramas. El corte se buscaba comparando los histogramas de gris, y dos planos de un mismo pabellón tienen los mismos grises. Comparar las imágenes reducidas a 32 píxeles de ancho, sin contar el brillo, sí los separa:

| Señal entre dos fotogramas seguidos | Juego, el peor caso | Los 6 cortes perdidos |
|---|---|---|
| Correlación de histogramas (la de antes, umbral 0,6) | 0,73 | 0,83-0,94 |
| Correlación de las imágenes reducidas (umbral 0,7) | 0,74 en los clips, 0,82 en el partido | 0,08-0,63 |

Comprobado en 60 minutos de los dos partidos enteros (90.000 pares de fotogramas): los 17 cortes directos quedan en 0,64 o menos, y las 36 cortinillas bajan a 0,40 o menos en algún momento. El resto está por encima de 0,82. Con el histograma se veían solo uno de esos 17 cortes, y además daban 14 cortes falsos en el descanso de Claret-TGN, cada vez que aparecía sobre la imagen una tabla translúcida de estadísticas.

Si el vídeo se procesa a menos fotogramas por segundo, los giros rápidos se parecen más a un corte: a 12,5 fps no hay ninguno falso en 24 minutos, y a 5 fps, menos del 1 % de los pares. Un corte de más solo cuesta colocar dos fotogramas.

### Los clips repiten fotogramas; el partido, no
Buena parte de los 0,44 m del issue no venía de la cámara. Los clips son capturas de pantalla: con la cámara en marcha, un tercio de los fotogramas de `castell-salou-1`, `oses-castellon-1` y `coruna-valencia-1` son copia exacta del anterior, y la imagen salta el doble en el siguiente. En el fichero del partido no hay ninguno. Los peores fotogramas que quedan en los clips son de ese tipo, o saltos de zoom de la propia referencia en `culleredo-gijon-1`. El único frenazo real entre ellos es el de `mollet-sese-1`.

### Un fotograma cada 0,2 s en vez de cada 0,4 s
| Un fotograma colocado cada… | Partido: media / p99 | Velocidad falsa, p99 | Clips sin repeticiones: media / p99 | Frenazo de `mollet-sese-1` |
|---|---|---|---|---|
| 10 (0,4 s) | 1,1 / 6,1 cm | 0,61 m/s | 1,2 / 11,6 cm | 28 cm |
| **5 (0,2 s)** | **0,5 / 2,8 cm** | **0,30 m/s** | 0,7 / 6,0 cm | 9 cm |
| 3 (0,12 s) | 0,4 / 1,7 cm | 0,23 m/s | 0,6 / 5,6 cm | — |

La velocidad falsa es la que ese error daría a todos los jugadores a la vez, medida en 0,2 s. Con el código del repo, los nueve tramos quedan en 0,57 cm de media y 2,9 cm de p99. Colocar el doble de fotogramas añade algo menos de 2 minutos a un partido de 40.

**Probado y descartado**: colocar más fotogramas solo donde la cámara cambia de ritmo (con el mismo número de fotogramas no mejora al paso fijo), otras curvas de interpolación (igual, dentro de 0,1 cm) y repartir el giro según lo que se desplaza la imagen, medido por correlación de fase (mejora los clips con repeticiones, pero en el partido casi dobla el p99).

## El análisis de un clip, con la pista encontrada solo (#20)
`Phase1Pipeline` con RF-DETR Small, sin puntos manuales, tres clips a la vez en la GPU.

### Las posiciones son las medidas en el banco
| Clip | Fotogramas con pista | Encaje | Distancia a la homografía medida arriba: media / máx. |
|---|---|---|---|
| `mollet-sese-1` | 100 % | 0,74 | 0,03 / 0,14 cm |
| `coruna-valencia-1` | 100 % | 0,52 | 0,09 / 0,34 cm |
| `limahorta-domusa-1` | 0 % | — | sin posiciones, con aviso |

La diferencia es la lente: el análisis proyecta con la cámara exacta, y el banco puntúa la homografía que la absorbe. Nadie queda por encima del horizonte en 6 clips (3.174 detecciones miradas).

### Saber dónde está la pista mejora también el seguimiento
Con la pista conocida, el análisis quita a quien pasa el rato fuera de ella: banquillo, mesa y público (`play_filter.py`). Los tres clips con las personas anotadas, analizados una vez y puntuados con y sin la pista:

| Clip | HOTA | DetA | IDF1 | MOTA | Cambios de identidad |
|---|---|---|---|---|---|
| `bfl-zamora-1` | 0,428 → 0,441 | 0,442 → 0,470 | 0,495 → 0,515 | 0,403 → 0,480 | 51 → 51 |
| `zamora-domusa-1` | 0,448 → 0,470 | 0,646 → 0,712 | 0,471 → 0,498 | 0,711 → 0,820 | 73 → 65 |
| `domusa-caceres-1` | 0,443 → 0,471 | 0,526 → 0,593 | 0,514 → 0,553 | 0,557 → 0,703 | 67 → 65 |
| **Media** | **0,440 → 0,461** | 0,538 → 0,592 | 0,493 → 0,522 | **0,557 → 0,668** | 191 → 181 |

La columna de la izquierda es la de RF-DETR Small en la [comparativa del 21/12](2026-12-21_comparativa-deteccion-seguimiento.md). El balón no cambia. La identidad (AssA) tampoco: es lo siguiente por mejorar.

### Las velocidades todavía no son de fiar (#194)
Las posiciones son buenas, pero la velocidad se mide de un fotograma al siguiente y manda el temblor de la caja: entre el 4 y el 5 % pasan de 9 m/s, y la distancia recorrida sale un 50-70 % de más.

## Un partido entero (#189)
Coruña-Valencia completo: 141,4 minutos (212.049 fotogramas, 1080p a 25 fps), con calentamiento, tiempos muertos, descansos y repeticiones. Se lee donde está, sin copiarlo.

### Una sola cámara para los 141 minutos
Se calibra una vez, con 150 fotogramas clave repartidos por todo el vídeo, en **79 s** (encaje 0,59). Después se sigue la cámara por los 212.049 fotogramas:

- **Tiene pista el 99,4 % de los fotogramas.** Los 91 huecos suman 52 s y solo dos pasan de un segundo. Mirados los 25 más largos, 23 son cortinillas de la realización y los dos mayores, fundidos a negro: donde se ve el pabellón, hay pista.
- **La cámara no se desvía con el tiempo.** En 150 fotogramas repartidos por el partido, la cámara seguida se compara con la que dan las líneas de ese fotograma por sí solas:

| Fotogramas | Media | p90 | Máx. |
|---|---|---|---|
| Todos (150) | 1,6 cm | 2,8 cm | 7 cm |
| Con la cámara quieta (91) | 1 cm | 3 cm | 7 cm |
| Con la cámara en marcha (59) | 2 cm | 3 cm | 5 cm |

Esto dice que no hay deriva, no cuál es el error total: las dos cámaras comparten la posición del trípode y el modelo de líneas. El error frente a los puntos anotados de este partido es de 0,08 m de media y 0,14 m de p90 ([informe anterior](2026-12-23_una-camara-por-partido.md)).

### Lo que tarda
Minutos 30 a 36 analizados enteros (9.000 fotogramas, RF-DETR Small, sin nada más en la GPU), con `StageTimer`:

| Etapa | Tiempo (s) | % | ms por fotograma |
|---|---:|---:|---:|
| Detección | 192,8 | 63,1 % | 21,4 |
| Seguir la cámara, con la decodificación | 89,3 | 29,2 % | 9,9 |
| Seguimiento | 14,2 | 4,7 % | 1,6 |
| Carga del modelo (una vez por partido) | 4,4 | 1,4 % | — |
| Señales, exportación, posiciones y resto | 4,9 | 1,6 % | 0,5 |

**29,9 fps, 1,19 veces el tiempo real: 40 minutos de vídeo tardan 33,5 más 1,3 de buscar la pista, dentro del presupuesto de 40.** Cerca de la mitad de lo que cuesta seguir la cámara es decodificar el vídeo. La grabación completa, con descansos y tiempos muertos, tardaría unas 2 horas. La GPU trabaja al 25 % de media, así que hay margen en procesar por lotes y solapar etapas (#60, #61).

**Un día después, 5 ms menos por fotograma (24/12/2026, #60).** El detector pasaba cada fotograma de BGR a RGB con numpy; OpenCV da los mismos bytes en 0,6 ms. En 400 fotogramas de este partido, alternando las dos versiones, la detección baja de 20,3 a 15,2 ms de mediana (ahorro de 5,05 ms; intervalo al 95 %, de 4,86 a 5,18) con las mismas 5.572 detecciones. El análisis del minuto 30 pasa de 28,4 a 31,7 fps: 40 minutos de vídeo tardarían 31,5 más la búsqueda de la pista.

### Lo que ocupa
| | 6 minutos (medido) | 40 minutos (estimado) | 141 minutos (estimado) |
|---|---|---|---|
| Registros | 97.479 | 650.000 | 2,3 millones |
| Memoria del proceso, máximo | 4,8 GB | 7-8 GB | 15-18 GB |
| `timeline.json` | 86 MB | 0,6 GB | 2 GB |

De los 4,8 GB, 4,4 son fijos (modelos y CUDA). Lo estimado sale de lo que ocupa cada registro: 3,3 KB en memoria, más 0,8 KB al exportar el JSON y 1,4 KB al exportar el CSV. **Cuarenta minutos caben; la grabación completa, no** en un equipo de 32 GB con lo demás abierto, y la web descarga el JSON entero (#17, #118).

### Encontrado por el camino
- **Los fotogramas no van a distancias iguales**: tras el primero hay un hueco de 0,43 s (0,18 s en Claret-TGN) y el resto va a 25 fps exactos. El balón interpolado calculaba su instante como `frame_idx / fps` y quedaba hasta 0,39 s antes de su sitio (#197, corregido).
- **Una camiseta muy saturada tumbaba la extracción de colores**, y con ella el análisis de `limahorta-domusa-1` (#196, corregido).
