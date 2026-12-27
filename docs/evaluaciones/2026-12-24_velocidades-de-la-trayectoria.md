# Velocidades de la trayectoria, no de un fotograma al siguiente (24/12/2026)

## Contexto
La velocidad salía de la diferencia entre las posiciones de dos fotogramas seguidos: el 4-5 % pasaba de 9 m/s, había puntas de 85-110 y la distancia salía un 50-70 % de más (#194). Distancia y velocidad son de las estadísticas que PlayReveal da y la oficial no.

Tres análisis completos con la pista encontrada sola: `mollet-sese-1` y `coruna-valencia-1` (un minuto cada uno) y 6 minutos del partido entero de Coruña-Valencia; 147.000 registros de jugador.

## De dónde sale el error
No es un temblor parejo. Con la persona quieta la posición tiembla 2-10 cm; lo que infla las cuentas son **saltos de la caja**, cuando otro tapa o destapa los pies y su borde de abajo cambia de sitio.

| | mollet | coruña | 6 min |
|---|---|---|---|
| Pasos de más de 9 m/s | 5,7 % | 5,6 % | 3,6 % |
| Parte de la distancia que suman | 31 % | 39 % | 28 % |
| Cuánto cambia la altura de la caja en ellos (en los demás, 0,4-1 %) | 7-9 % | 7-9 % | 7-9 % |
| Velocidad media de quien está quieto (m/s) | 0,16 | 0,41 | 0,53 |

## Qué se probó
Movimientos simulados (240 trayectorias, 46 minutos: parones, esprints, cambios de dirección) con el temblor de los tres vídeos sumado encima, para tener la verdad.

| Medida | Error medio (m/s) | Distancia | Punta |
|---|---|---|---|
| De un fotograma al siguiente | 2,20 | +83 % | — |
| **Recta que mejor sigue 1 s de posiciones** | **0,17** | **+0,2 %** | **−0,13 m/s** |

- Una parábola en vez de una recta: igual en medio, peor en los extremos de cada tramo (0,42 frente a 0,40) y en los tramos cortos (0,43 frente a 0,32).
- Versiones robustas (quitar los saltos antes, medianas): no mejoran.
- Aceleración: la de antes tenía 23 m/s² de error medio y correlación 0,03 con la verdad. La misma recta de 1 s sobre la velocidad ya medida: 0,90 y 0,81. Es orientativa: decir siempre 0 daría 1,17.

## Resultado en los vídeos
| | mollet | coruña | 6 min |
|---|---|---|---|
| Velocidad máxima (m/s) | 83 → 5,9 | 110 → 9,2 | 85 → 9,8 |
| Percentil 99 | 21,5 → 4,8 | 24,4 → 4,9 | 17,9 → 5,2 |
| Metros por minuto y jugador | 178 → 93 | 154 → 76 | 140 → 74 |
| Registros con velocidad | 99,1 → 98,9 % | 99,3 → 99,3 % | 99,2 → 99,4 % |

En 58 carreras de campo a campo (14-23 m en 4,5 s) el recorrido medido es, de mediana, 1,05 veces la línea recta (antes 1,55), y 1,02 en el percentil 10: suavizar no se come distancia. Tarda 0,3 s con los 95.000 registros de los 6 minutos.

## Qué no arregla
- **El número que pasa a otra persona**: si el salto pasa de 3 m más lo que se corre mientras tanto (3,4 m entre dos fotogramas a 25 fps), se corta y se mide cada parte por su lado (0, 3 y 2 veces en los tres vídeos, sin contar los cortes de plano); uno más corto cuenta como movimiento. Es cosa del seguimiento.
- **La posición de cada fotograma** (`court_pos`) sigue siendo la medida, con su temblor. La distancia es la suma de velocidad por tiempo.
- La ventana de 1 s está medida con movimientos simulados, no con un GPS ni con otro sistema de seguimiento.

## Decisión
Velocidad de la recta de 1 s, aceleración con la misma recta sobre ella y, en manos de alguien, el balón se mueve como quien lo lleva (`MotionConfig`, `playreveal/signals/motion.py`).
