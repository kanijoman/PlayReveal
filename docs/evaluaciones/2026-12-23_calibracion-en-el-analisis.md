# La calibración por partido dentro del análisis (#20, #179, #193)

Medidas del 23/12/2026 sobre la rama `feat/20-calibracion-en-el-analisis`, que parte de `2a216b0`. Continúa [2026-12-23_una-camara-por-partido.md](2026-12-23_una-camara-por-partido.md), donde se eligió el método.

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
