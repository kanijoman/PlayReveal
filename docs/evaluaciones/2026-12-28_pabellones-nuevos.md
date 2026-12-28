# La calibración en pabellones que no están en el banco (#201)

28/12/2026, rama `feat/191-tamano-de-la-pista`. Datos: 11 clips de un minuto, de 11 pabellones que ni el banco ni el modelo de líneas instalado (`dd170f7e16fb67a5…`) habían visto. Ya están dados de alta en el banco; la pista de los cinco de peor encaje, anotada después en cuatro fotogramas de cada uno.

## Resultado
- **La pista se encuentra en su sitio en los 11 pabellones**, sin ayuda y sin enseñarles nada. Antes de este trabajo eran 10: uno se rechazaba con la pista bien puesta.
- **Ningún clip entero se da por bueno estando mal puesto.** En `ibaizabal-mataro-1` sí había dos fallos escondidos: siete fotogramas clave fuera de sitio dentro de un clip bien puesto, y un trozo de 20 s aceptado con la pista a más de un metro. Los dos están corregidos (abajo).
- **El encaje avisa peor que en el banco**: 5 de las 11 pistas, todas en su sitio, quedan por debajo de 0,7.

| Clip | Encaje | Aro y tablero | Qué lo hace difícil |
|---|---|---|---|
| `navas-hospitalet-1` | 0,96 | encima | nada: zonas y contorno pintados |
| `ibaizabal-mataro-1` | 0,89 | los dos, a unos 0,15 m hacia el centro | primeros planos de una canasta |
| `lasrozas-adba-1` | 0,86 | encima | muchas líneas de otros deportes |
| `paterna-uixo-1` | 0,78 | encima | imagen oscura |
| `lucena-lazubia-1` | 0,76 | encima | reflejos en el parquet |
| `caceres-doshermanas-1` | 0,70 | encima | franja de sol, triple antiguo |
| `sama-ponent-1` | 0,69 | encima | líneas de muchos deportes |
| `calvia-vic-1` | 0,59 | encima | líneas de baloncesto poco visibles |
| `alcobendas-miralvalle-1` | 0,53 | el derecho, a unos 0,4 m | cámara a 2,5 m de altura, gente delante |
| `elpilar-burjassot-1` | 0,52 | encima | líneas de baloncesto finas, del color del suelo |
| `santacruz-bazu-1` | 0,40 | encima | una pista de voleibol pintada sobre la de baloncesto |

## Cómo se sabe que están en su sitio
En los cinco de peor encaje, por el error contra sus puntos anotados (abajo). Y en los 11, a la vista: se ha dibujado la pista sobre cuatro fotogramas de cada uno y, sobre los dos extremos, **el aro a 3,05 m de altura y el tablero**. La calibración solo mira líneas del suelo, así que las canastas son una comprobación independiente: con la pista movida un metro, el aro proyectado se iría un metro del real.

«Encima» es a menos de medio aro, unos 0,2 m.

## El error de los cinco de peor encaje
Contra los puntos que marcó el usuario (109 en 20 fotogramas), que la calibración no ha usado:

| Clip | Encaje | Error medio | Peor fotograma |
|---|---|---|---|
| `santacruz-bazu-1` | 0,40 | 0,08 m | 0,11 m |
| `calvia-vic-1` | 0,59 | 0,10 m | 0,14 m |
| `sama-ponent-1` | 0,69 | 0,12 m | 0,19 m |
| `elpilar-burjassot-1` | 0,52 | 0,13 m | 0,21 m |
| `alcobendas-miralvalle-1` | 0,53 | 0,18 m | 0,32 m |

- **El encaje no ordena el error**: el más bajo es el de la pista mejor puesta. Lo que baja es la parte de las líneas que el modelo ve, no el acierto.
- Uno de cada diez puntos se va a más de 0,25 m. El peor (0,73 m) es una esquina del fondo de `elpilar-burjassot-1`, suelto entre otros que cuadran.
- `alcobendas-miralvalle-1` es el peor: con la cámara a 2,5 m, un píxel son muchos centímetros. En su lado derecho los puntos piden, como el aro, una pista algo más corta. Con el tamaño libre mediría 27,6 × 14,9 m, pero el error solo bajaría de 0,20 a 0,18 m (con la cámara exacta) y no llega a los 0,4 m que hacen falta para creerlo.

## Lo que ha salido
1. **Una cámara a pie de pista se rechazaba** (#213). El límite era de 2,5 m de altura y la de Alcobendas está a unos 2,4 m, detrás de la mesa. Ahora es de 1,5 m, y ningún otro clip cambia por ello.
2. **Los primeros planos perdían su sitio en el ajuste conjunto** (#214). En `ibaizabal-mataro-1`, siete de los 36 fotogramas clave acababan a metros, con un encaje global de 0,87 que no lo delataba. El mapa los tenía bien, pero las pocas líneas que ven los arrastraban y sus enlaces, ya lejos, no los recuperaban. Ahora vuelven a donde dicen sus enlaces y se afina otra vez.
3. **Una pista mal puesta se daba por buena** (#215). El último tercio de `ibaizabal-mataro-1`, calibrado solo, se aceptaba con 0,42 y la cámara a 1,3 m de su sitio. El ajuste con tamaño libre encontraba la buena (0,91) y se descartaba por medir lo oficial. Ahora la pista oficial se ajusta otra vez desde ahí.

Comprobado con los 28 clips, enteros y por tercios, y los dos partidos completos: ninguna calibración pierde más de 0,005 de encaje, y el error de los ocho clips medidos contra sus puntos anotados cambia 3 mm como mucho.

## Lo que el encaje no puede decir
Con 121 malos arranques forzados (la cámara movida hasta 5 m) en estos 11 pabellones, una pista mal puesta llega a un encaje de 0,42. Una bien puesta puede quedarse en 0,40 (`santacruz-bazu-1`). **No hay un mínimo que las separe**: subir `min_score` tiraría pistas buenas. Por debajo de 0,5 conviene mirar la pista dibujada. Una señal mejor serían los aros, que ya se ven en casi todos los fotogramas de las canastas.

## Qué queda
- Enseñar los pabellones nuevos al modelo de líneas (receta en `docs/OPERATIONS.md`).
- Marcar la pista a mano (#195) no hace falta para ninguno de los 24 pabellones vistos.
