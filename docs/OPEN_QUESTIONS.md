# Dudas abiertas y tareas que necesitan a una persona

Estado al final de la sesión nocturna del 4 de diciembre de 2026. Lo que los agentes no pudimos
resolver solos, y lo que necesita Xcode, el iPhone o una decisión vuestra.

## 1. Decisiones que debéis confirmar (no bloquean, pero afectan al informe)

1. **Modelo de lugar: CNN o regresión logística.** Con una sola visita por sala, la CNN de lugar
   **empata** con una regresión logística sobre media+desviación (macro-F1 ~0,78 las dos; la
   logística gana un poco en el test entre móviles). Mantengo la CNN porque cumple el contrato y
   alimenta el HMM igual que la de actividad, pero es honesto decirlo en el informe. ¿Mantener CNN
   o cambiar a logística para lugar?
2. **Rutinas de fusión sintéticas.** Vuestras grabaciones no tienen actividad y lugar etiquetados a
   la vez, así que las "rutinas" conjuntas para evaluar la fusión son **sintéticas** (deterministas,
   marcadas como tales). Solo las métricas de lugar son con datos reales. ¿Aceptable para el informe?
3. **Prior de co-ocurrencia uniforme.** Sin datos alineados, la co-ocurrencia actividad-lugar del
   HMM es un prior uniforme. ¿Lo dejamos así (documentado) o grabáis alguna rutina real?
4. **"S3 reduce a S0" con transición uniforme, no identidad.** El plan decía "identidad", pero con
   la recursión `α∝e⊙(Tᵀα)` la identidad acumula evidencia entre ventanas; la reducción fiel usa
   transición uniforme. Es una corrección de redacción del plan, no un bug. ¿OK?

## 2. Tareas que SOLO podéis hacer vosotros

1. **T7 (Xcode): crear el proyecto de la app.** Está todo documentado en `ios/README.md`:
   nueva app SwiftUI `ContextTunes` en `ios/`, target iOS 26.0, Background Modes > Audio,
   `NSMotionUsageDescription`, seleccionar `ios/Config/Base.xcconfig`, añadir el paquete local
   `ios/ContextCore`, y copiar `Signing.example.xcconfig` a `Signing.local.xcconfig` con vuestro
   Team ID. El paquete `ContextCore` ya está hecho y testeado (features, HMM, bandit) y los modelos
   Core ML ya están en `ios/ContextTunes/Resources/Models/`.
2. **T15 (música): elegir las canciones.** De 3 a 5 por mood (calm, relaxed, energetic, groove,
   commute), Creative Commons (Free Music Archive o Incompetech; NO Pixabay por licencia). Ponerlas
   en `ios/ContextTunes/Resources/Music/<mood>/` con un `credits.csv`. No hay música todavía.
3. **T16 (medir en el iPhone): latencia en dispositivo.** Necesita los dos iPhone conectados. El
   código de medición se hará en la app (Lab). La tabla de cuantización actual es solo del Mac.
4. **Paseo de aceptación (T20).** 30-40 min por los lugares abiertos marcando la verdad en la app.

## 3. Lo que NO sabemos y por eso NO asumimos

- **Qué se entrega exactamente en la nota final:** no tenemos la rúbrica ni las slides. No sabemos
  la extensión del informe, si piden vídeo de demo, ni el formato de entrega. El esqueleto del
  informe (`paper/final/report.tex`) NO asume nada de esto: hay que confirmarlo con el profesor/TA.
  Hasta entonces, el informe queda como tarea futura (solo está la estructura + tablas automáticas).
- **Fecha/hora límite exacta del domingo.**
- **Si se acepta usar un dataset público (SHL) para la actividad.** Lo dimos por válido (uso
  académico, citando a los autores), pero conviene confirmarlo en una línea con el TA.

## 4. Estado del código (todo en `main`, verde)

- **Pipeline Python completo:** actividad (SHL), lugar (SNU), fusión HMM (S0-S3), bandit + simulador.
- **Swift ContextCore completo y con paridad Python verificada** (features 1e-4, HMM 1e-6, bandit 1e-9).
- **Cuantización:** cumple el objetivo del paper (<=2 puntos de macro-F1) en los dos modelos.
- **Resultado clave para el feedback del profesor:** S3 baja los cambios espurios de música de
  132/h a 19/h y sube la precisión de lugar de 0,78 a 0,90; el bandit reduce el "regret" a la mitad
  frente a la tabla fija. Figuras en `results/fusion/timeline.png` y `results/playback/regret.png`.
- **Tests:** `make test` (52) y `cd ios/ContextCore && swift test` (23) en verde.

## 5. Nota sobre el hook de traducción

Hay un hook/agente que traduce los comentarios del código al inglés en paralelo. Lo aceptamos en
cada commit (solo cambia comentarios y textos, nunca la lógica; los tests lo confirman).
