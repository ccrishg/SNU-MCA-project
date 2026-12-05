# Revisión de Hugo (5 dic) + T16/T20 listos para ejecutar

Hugo está en Linux, sin Mac ni Xcode, así que **nada de lo Swift de esta nota está compilado**.
Va en ramas separadas para que Cristina compile en Xcode antes de hacer merge a `main`:

| Rama | Qué lleva | Toca Swift |
|---|---|---|
| `hugo/t19-report` | Informe: secciones de actividad, fusión y cuantización, más las refs nuevas | No |
| `hugo/t16-ondevice` (encima de la anterior) | Arreglos de la app, benchmark T16, log del paseo T20 y su análisis en Python | **Sí: compilar primero** |

## 1. Revisión del código Swift

**ContextCore** (DSP, Features, HMM y LinUCB): no he encontrado fallos. La paridad con Python ya
la cubren los golden tests (1e-4, 1e-6 y 1e-9).

**App (`ios/ContextTunes/App/`): 3 fallos serios, arreglados en `hugo/t16-ondevice`:**

1. **El reproductor se llamaba en cada muestra (100 Hz), no en cada hop.** `AppModel.start` llamaba
   a `player.updateContext` con cada muestra de CoreMotion en cuanto existía un `engine.latest`. Un
   mismo evento con `shouldSwitch = true` se aplicaba unas 250 veces, y cada vez se creaba un
   `AVQueuePlayer` nuevo. **Arreglo:** solo se actúa cuando llega un evento nuevo, una vez cada 2,5 s.
2. **La música se reiniciaba cada 7,5 s aunque el contexto no cambiara.** El umbral del HMM se
   dispara cada `k` = 3 hops mientras la creencia sigue alta en el mismo estado, que es su diseño.
   Pero `updateContext` hacía `play()` con cualquier `forceSwitch`, aunque el mood fuera el mismo.
   Además cambiaba de música *fuera* del umbral cuando el bandit cambiaba de opinión, que es
   justo lo que el HMM debe evitar. **Arreglo:** la música solo cambia en la primera selección o
   cuando el umbral se dispara *y* el bandit elige un mood distinto. Es la misma idea que
   `ctx.fusion.metrics.music_change_hops`.
3. **`MotionSource` puede cerrar la app en la primera muestra con Swift 6.** El proyecto tiene
   `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`, así que el handler de CoreMotion se infiere como
   MainActor pero se ejecuta en una `OperationQueue`. Con las comprobaciones de aislamiento de
   Swift 6 eso provoca un *trap*. **Arreglo:** `nonisolated` en `MotionSource` y `MotionSample`.

**Pendientes que no he tocado (son tuyos o de los dos):**

4. **El `.xcodeproj` subido es la plantilla vacía de Xcode.** El grupo sincronizado apunta a
   `ios/ContextTunes/ContextTunes/`, que no existe. Además:
   - no tiene el paquete ContextCore, ni `NSMotionUsageDescription`, ni Background Audio;
   - fija `SWIFT_VERSION = 5.0` e `IPHONEOS_DEPLOYMENT_TARGET = 26.2` a nivel de target, y eso
     pisa `Base.xcconfig`;
   - tiene `DEVELOPMENT_TEAM = TFFF2V8ZF4` en el proyecto.

   Seguramente tu copia local va por delante: cuando la app corra, sube el proyecto bueno, sin
   `Signing.local.xcconfig`. **Si añadiste `App/` como grupo normal (no sincronizado), añade a mano al
   target los dos ficheros nuevos: `LatencyBenchmark.swift` y `SessionLogger.swift`.**
5. **Sin música, la app deja de sensar con la pantalla bloqueada.** iOS solo mantiene viva la app en
   segundo plano si suena audio, y con las carpetas `Music/` vacías no suena nada. Para el paseo
   (T20 exige que no haya huecos de más de 5 s con la pantalla bloqueada) hace falta música.
6. ~~El estado del bandit no se guarda.~~ **Hecho en `hugo/t16-ondevice`:** se guarda en
   `Application Support/bandit_state.json` tras cada feedback, y en Lab hay un botón **Reset
   learning** que vuelve a la tabla. También he arreglado la carga de pistas: con `??`, un
   resultado `m4a` vacío pero no `nil` ocultaba los `mp3`.
7. **Detalles menores:**
   - `magneticAccuracyLow` avisa en cuanto la precisión no es `high` (`< 2`); quizá baste con `< 1`.
   - Se crea una `Task` en el MainActor por muestra (100/s). Funciona, pero se podría agrupar.

**Incoherencias en los docs** (el informe usa lo que dicen los resultados):
- `PROGRESS.md` dice que el barrido de la fusión eligió θ=0,5 y k=4. Pero `fusion_params.json` y
  `results/fusion/metrics.json` tienen **κ=1,5, θ=0,6 y k=3**, con `sweep_trials` vacío: la última
  ejecución fue `--no-sweep`. El retardo real de S3 es **7,5 s** de mediana, no 11,2 s.
- `results/activity/iphone.json` da un macro-F1 de 0,971, mayor que la accuracy de 0,914, lo que es
  incoherente. En el informe solo cito la accuracy.
- La tabla de cuantización del Mac se evalúa sobre ventanas con las que se entrenó el modelo
  exportado. Por eso da un macro-F1 de 0,90 frente al 0,78 de la validación cruzada. En el informe
  lo presento como "deriva por cuantizar", no como generalización.

## 2. T16: medir la latencia en los iPhone (unos 10 min por móvil)

1. En Xcode: `Product ▸ Scheme ▸ Edit Scheme ▸ Run ▸ Build Configuration = Release`, y Run en el
   iPhone.
2. En la app: si estás sensando, pulsa **Stop**. Luego **Lab ▸ Run latency benchmark**. Son
   2 modelos × 4 variantes × 4 unidades de cómputo, con 20 de calentamiento y 500 medidas en cada
   configuración; tarda poco.
3. Pulsa **Share results JSON**, mándalo por AirDrop al Mac y cópialo a
   `results/ondevice/latency_<device>_<fecha>.json`.
4. Repite con el otro iPhone (el de Hugo, conectado al Mac de Cristina).
5. Ejecuta `make tables`. Genera `paper/final/tables/quantization_ondevice.tex` (Tabla
   `tab:latency`, ya incluida en el informe) y `results/quantization/table.md`.
6. Escribe 2 o 3 frases en el TODO (T16) del informe: si w8 es más rápido que fp32 y si la ANE
   ayuda con modelos tan pequeños.

## 3. T20: el paseo de aceptación

1. Pon música (punto 5) y pulsa **Now ▸ Start**. Cada sesión crea `session_<device>_<fecha>.csv`
   en Documents.
2. Durante el paseo, en **Lab ▸ Ground truth (walk)**, marca la actividad y el lugar reales cada vez
   que cambien. Pon "—" si no estás seguro: esos hops no cuentan.
3. Al final pulsa **Stop** y luego **Share session log (CSV)**. Cópialo a `results/ondevice/`.
4. Ejecuta `make walk`, o `make walk S=results/ondevice/session_….csv`. Escribe `walk_….json` con:
   - la precisión en vivo de S0 frente a S3 (conjunta, de actividad y de lugar);
   - los cambios espurios por hora: S0, S3 a nivel de estado (comparable con la evaluación
     offline) y S3 contando los cambios de música reales;
   - el retardo de detección (mediana, P90 y fallos a 120 s);
   - los huecos de más de 5 s.

## 4. Lo que queda (fuera de lo de Hugo)

- Música CC (T15) y la UI (T17/T18).
- Informe: ya está completo en borrador. Las partes marcadas `DRAFT (Hugo) -- Cristina to review`
  (lugar, reproducción y su evaluación) son de Cristina: revísalas y cámbialas a tu gusto. Hay dos
  TODO que solo se rellenan con datos del móvil: T16 (latencia) y T20 (paseo).
- `results/playback/metrics.json` estaba desfasado: decía 125 / 70,8 / 51,4, mientras que la figura
  y `PROGRESS.md` daban 97 / 66 / 44. Lo he regenerado con el código actual (30 semillas,
  determinista) y ahora coincide con `regret.png`. La tabla `tab:playback` sale de ahí.
- No implementado del plan, y lo declaramos:
  - la precisión en el móvil con fixtures incluidos en la app; se usa la del Mac más el acuerdo con
    PyTorch;
  - la fuente Replay de T14.
