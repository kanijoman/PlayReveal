# Web (para Claude)

## Mapa del documento
- Flujo de páginas -> qué hace cada página.
- Datos y API -> cliente, hooks, tipos.
- i18n -> reglas de traducción.
- Convenciones de componentes -> tamaño, errores, estilos.
- Diseño -> estado y alineación con BasketLab.

## Flujo de páginas
`frontend/src/pages/` con React Router 7 (`frontend/src/App.tsx`; `createBrowserRouter`, porque `useBlocker` solo funciona con un router de datos):
| Página | Función |
|---|---|
| `Dashboard` | lista de partidas con estado; borrar (con confirmación traducida, `lib/confirmAction.ts`; borrar un perfil en `Calibrate` también la pide y muestra el error) |
| `NewGame` | subir vídeo, nombre, equipo analizado y nombres de equipo; la subida no tiene timeout y muestra hecho/total, transcurrido y restante (`lib/uploadProgress.ts`) |
| `GameDetail` | estado de la partida, de dónde sale su pista y el paso siguiente (`nextStep`: equipos, análisis o informe); marcar la pista a mano es un enlace aparte, no un paso (#20); en `FAILED`, «Reintentar análisis» (`StartAnalysis`) |
| `Calibrate` | opcional, para cuando el análisis no encuentra la pista (y solo vale si la cámara no se mueve); en una partida `DONE` pide confirmación, porque descarta el análisis (`markingDiscardsAnalysis`, `withConsent`): elegir frame candidato (`FramePicker`), marcar puntos de control sobre la pista (`CourtPointPicker`; su catálogo `court/referencePoints.ts` tiene los 25 puntos de `playreveal/court/landmarks.py` con sus mismas coordenadas, lo comprueba `tests/unit/test_court_landmarks.py`, y sus nombres siguen el esquema izq./der. y cerca/lejos visto desde la cámara principal), vista cenital y veredicto del backend (`validated`, error dejando un punto fuera y puntos descartados, que se pintan en rojo; con 4 puntos «no verificable»); solo una calibración validada permite continuar (vuelve a la página de la partida) o guardar perfil |
| `TeamAssign` | extraer colores (progreso y cancelación), asignar cada cluster a equipo A/B/árbitro/otro con la sugerencia CLIP preseleccionada y su confianza; el estado de la extracción lo manda el servidor (`/extract-status`; se retoma tras recargar, el botón se desactiva mientras corre y se muestran el motivo del error y la cancelación); los desplegables parten de la etiqueta guardada y, si no hay, de la sugerencia; la muestra de color es el HSV de OpenCV convertido a RGB exacto (`lib/teamColors.ts`); volver a extraer en una partida `READY`/`DONE` pide confirmación porque descarta el análisis (`reextractDiscardsAnalysis`, `withConsent`) |
| `Analyze` | lanzar el análisis y seguirlo: paso, porcentaje, transcurrido y restante, cada 2 s; si falló, por qué, y el mismo botón para seguir donde se quedó (`StartAnalysis`, #17) |
| `BenchCourt` (`/bench/court`, «Banco: pista» en el menú) | anotación de la pista del banco de calibración (#183): clip (con fotogramas anotados/total) y fotogramas de `bench/court-frames.json` (`BenchFrameChips`: número y puntos guardados; atenuado si falta su imagen), anterior/siguiente. Cada fotograma (`BenchCourtFrame`, se remonta al cambiar) carga sus puntos guardados en `CourtPointPicker` (`initialPoints`); cada cambio pide, 250 ms después del último (`useCourtOverlay`), la pista que definen y la dibuja debajo de los puntos en magenta (`overlay`; casilla para ocultarla; ninguna pista pinta sus líneas de ese color, y el amarillo se confundía con las líneas pintadas, #185). Los puntos que no cuadran se marcan con un anillo rojo (`markedIds`) y los que nada comprueba, con uno amarillo discontinuo (`uncheckedIds`, #185). `CourtFitPanel` da el veredicto (`check` del servidor; «todos cuadran» solo si se comprueban todos, si no «cuadran los que se pueden comprobar», o en amarillo «ninguno queda comprobado» si no se comprueba ninguno, y la lista de los que no, con qué hacer: `verdictOf`) y la distancia de cada punto a la pista. Anillos y veredicto son siempre de los puntos tal como están: tras un cambio, «Comprobando los puntos…» hasta que responde el servidor (`checkOf`). «Guardar» solo con cambios; lo que se mueve mientras se guarda queda pendiente de guardar (`unsavedAfter`). Salir con cambios sin guardar (a otro fotograma, por un enlace, con Atrás o recargando) pide confirmación (`useBlocker` + `settleBlocked`). Si el servidor deja de responder con la página ya cargada, el aviso sale junto al editor, que se conserva con los puntos |
| `Report` | métricas de calidad (`QualitySection`): cuántas repeticiones hay, cuánto duran y que no cuentan (#19); en qué parte de los frames se conoce la pista, de dónde sale (`courtOfReport`) y cuánto mide si se encontró en el vídeo (`courtSizeOfReport`, #191), aviso con enlace a marcarla a mano si no se encontró o no se pudo verificar, y los avisos de un análisis que terminó bien (los `errors` de `/analysis/status`); reproductor; trayectorias (velocidad media solo con los registros medidos; «—» si ninguno) y tramos de proximidad, por páginas de 50 filas que llevan a su instante del vídeo (`PagedTable`, #118); exportar CSV |

## Datos y API
- `frontend/src/api/client.ts`: Axios con base `/api` (proxy de Vite a :8000) e interceptor que convierte el `detail` de FastAPI en el mensaje de error.
- `frontend/src/api/games.ts`: funciones de la API usadas con TanStack Query v5; el progreso (análisis, extracción) se consulta con `refetchInterval` en las páginas que lo muestran.
- Lo que descarta un análisis terminado pasa por `withConsent` (`lib/analysisConsent.ts`): vuelve a leer la partida (el análisis pudo terminar con la página abierta), pregunta si hay algo que perder y dice al servidor lo que el usuario aceptó (`discard_analysis`; sin él responde 409).
- Un análisis descartado (colores o pista de nuevo) o repetido se olvida entero (`lib/analysisCache.ts`), y lo que está en pantalla se vuelve a pedir: si su estado quedara en caché como `DONE`, la página del nuevo saltaría al informe viejo.
- Una lista que crece con el vídeo se pide y se pinta por páginas (`lib/pages.ts`, `PagedTable`): un minuto de partido tiene cientos de tramos de proximidad. La web no descarga la línea temporal.
- `frontend/src/api/types.ts`: interfaces espejo de `playreveal/api/schemas.py`; sin `any`.

## i18n
- Un fichero por idioma, `frontend/src/i18n/es.ts` y `en.ts`, que `translations.ts` reúne; el tipo sale de `es` y `en` debe tener **exactamente las mismas claves en el mismo orden**. `useLang()` / `useT()` en `frontend/src/i18n/index.tsx`.
- Todo texto visible con `useT()`; ninguna cadena literal en JSX ni en `alt`/`title`/`placeholder`. Clave nueva en ambos idiomas en el mismo commit. Lo hacen cumplir `src/i18n/__tests__` (mismas claves y orden en es y en, etiqueta es/en de cada punto de pista, sin texto literal en JSX).
- El servidor manda claves, no texto: `analysis_current_step` (`AnalysisStep`) se traduce con `analysisStepLabel`, y los enums (`TEAM_A`, `PLAYER`, estados) con `lib/enumLabels.ts`. Las fechas se formatean con el idioma de la web.
- Claves en camelCase descriptivas (`extractColors`, `reExtractColors`). Nunca mostrar un enum crudo (`TEAM_A`): mapear a una etiqueta traducida.

## Convenciones de componentes
- Componentes de menos de 150 líneas; extraer subcomponentes o hooks si crecen. `CourtPointPicker` es el ejemplo: reparte su trabajo en `PointSidebar`, `ZoomLoupe`, `PlacedPointsLegend` y los hooks `useFrameCanvas`, `useZoomLoupe` y `usePlacedPoints` (estado de los puntos; la lógica pura de colocar y elegir el siguiente está en `court/placedPoint.ts`).
- El clic sobre un canvas con `object-fit: contain` se mapea con `lib/canvasGeometry.ts` (descuenta las bandas); nunca con la caja entera.
- Todo `useMutation` con `onError` que guarda el mensaje en estado local y lo muestra junto al control que lo lanzó.
- Un `useQuery` cuya pantalla guarda trabajo del usuario solo la sustituye por el error con `isLoadingError` (nunca llegó a cargar); con `isRefetchError` lo muestra al lado: `isError` desmonta el editor y pierde lo no guardado.
- Una acción que puede dejar datos obsoletos (reextraer colores) reinicia antes el estado previo (asignaciones, errores).
- Sin estilos en línea salvo valores dinámicos (muestras de color HSV); el resto con clases de Tailwind.

## Diseño
Tailwind 3 sin sistema de diseño propio. En la fase 7 se adopta el preset de BasketLab (`design/` de ese repositorio: tokens, tema claro por defecto, vocabulario de color `canvas`/`surface`/`ink`/`accent`) para que la suite tenga una identidad común. Stack alineado con BasketLab (React 18, Vite 5, Tailwind 3): no se sube a React 19 / Tailwind 4 por separado.
