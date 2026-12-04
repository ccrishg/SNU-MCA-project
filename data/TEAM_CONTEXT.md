# Contexto para el agente de Hugo

## Estado actual del proyecto (4 dic 2026)

### Lo que está hecho y validado (todo en `main`)

- **Entorno Python:** `uv` + Python 3.11, entorno con torch 2.7.0 + coremltools 9.0.
- **Entorno Swift:** `ContextCore` package (23 tests en verde ✅), modelos Core ML (8: actividad y lugar, fp32/fp16/w8/w8a8).
- **Dataset:** SHL descargado completo (3,33 GB + 1,81 GB en `data/raw/shl/`, gitignored).
- **Pipeline Python:** actividad (SHL), lugar (SNU), fusión HMM (S0-S3), bandit LinUCB. Cuantización cumple el objetivo (≤2 puntos).
- **App Swift:** 7 ficheros en `ios/ContextTunes/App/`, con revisión de agentes que corrigió 8 bugs reales (bundling, observación SwiftUI, ventanas, recompensas, etc.).

### Última rueda de commits (resumen)

- `2d28c03`: T8 (ingesta SNU), T9 (modelo lugar), T10 (fusión HMM), T11 (bandit), T13b (bandit Swift), T14/T15 (app scaffold + revisión fixes).

### Lo que NO se ha hecho (y necesita el humano)

- **Xcode project:** `ios/ContextTunes.xcodeproj` no existe. El humano lo crea con `docs/XCODE_SETUP.md`.
- **Música:** las carpetas `ios/ContextTunes/Resources/Music/<mood>/` están vacías. Se puede probar sin ellas.
- **Medición en iPhone (T16):** pendiente hasta que la app corra.

### Lo que está haciendo ahora el humano

Setup de Xcode con su iPhone 17 Pro. Ha completado:
- Creación del proyecto en `ios/ContextTunes.xcodeproj`
- Añadido del paquete ContextCore
- Arrastre de código (`App/`) y recursos (`Resources/`)
- Configuración de firma con `Signing.local.xcconfig` (Team ID: `439K354G6F`, BUNDLE_SUFFIX: `chg`)

Está ahora en **Paso 6** (Background Modes + Motion Permission).

### Instrucciones para el agente de Hugo

Cuando el humano te pasa el control, ejecuta:

```bash
cd /Users/crishg/Desktop/UNI/QUART/MCA/PROJECT
git pull --rebase origin main
cd ios/ContextCore && swift test
```

Y sigue por **T16: medición de latencia en el iPhone**. El humano te dirá si tiene la app corriendo o si necesita ayuda para eso primero.

### Notas técnicas

- Xcode 26.2 sirve para iOS 27 (ya probado, no hace falta actualizar).
- Cuenta gratuita de Apple: el perfil expira en 7 días, se reinstala con un nuevo Run.
- SHL solo se usa para la actividad; el lugar se entrena con las grabaciones de la SNU (no hay `other` en los datos).
- La fusión usa un prior de co-ocurrencia uniforme (no hay datos alineados de actividad+lugar).
- `ContextEngine.swift` emite eventos cada 2.5 s, con ventanas de 5 s (actividad) y 10 s (lugar).
