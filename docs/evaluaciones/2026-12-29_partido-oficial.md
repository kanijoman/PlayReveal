# Elegir el partido oficial: de dónde se lee y qué equipo es el local (#220)

## De dónde se leen los partidos
| | Ficheros públicos (`web-data`) | Archivo de BasketLab | API de la FEB |
|---|---|---|---|
| Partidos | jugados, dos temporadas | jugados, desde 2020-21 | cualquiera, de uno en uno |
| FBCYL | sí | sí | no |
| Dorsales, PBP y tiros | no | sí | sí |
| Número de jornada | solo la temporada en curso | no | en la página del calendario |
| Acceso | cifrado; clave pública mientras dure la beta | `gh` con permiso en el repositorio privado | un permiso temporal de la página de cada partido |

Se elige el archivo. Medido el 29/12/2026: 1.835 grupos y fases, listas en 1,4 s la primera vez y 0,1 s después; una liga entera (240 partidos, 6 MB) en 1,7 s y 1,3 s. Los 23 partidos oficiales del banco están, con los mismos ids de equipo que ya se conocían.

## Qué equipo del análisis es el club local
Cada partido del banco con los colores de camiseta que saca el análisis, frente a los que declara cada club en la FEB. El local viste la primera equipación; el visitante, la primera o la reserva. Quién es el local de verdad sale de `bench/people.json`.

| Peso de la luminosidad | Aciertos (24 partidos) |
|---|---|
| 0,3 | 22 |
| 0,6 | 21 (en el otro no lo dice) |
| 1,0 | 21 |

- Contar el pantalón (0,25 o 0,5) no cambia ninguno: no se usa.
- Fallan `lasrozas-adba` y `bfl-zamora`; el segundo es una grabación de club que no está en el archivo.
- Entre 0,3 y 1 hay un partido de diferencia, que no demuestra nada; se queda 0,3 porque la luz cambia de un pabellón a otro y el color menos.

## En la web
Con `domusa-caceres-1` y su partido (LF Challenge, 22/11/2026): elegido antes del análisis, los nombres salieron solos y bien. Se intercambiaron, se cambió por uno de FBCYL (pregunta cuál es el local) y se quitó (vuelven los nombres a mano).
