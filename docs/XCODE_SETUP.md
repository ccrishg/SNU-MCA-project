# Guía paso a paso: montar la app en Xcode (sin fallos)

Todo el código y los modelos ya están escritos. Tu trabajo es **solo mecánico en Xcode**: crear el
proyecto, arrastrar ficheros y marcar casillas. No tienes que escribir código.

Tiempo estimado: 20-30 min. Hazlo con los dos iPhone a mano.

Antes de empezar, en una terminal:
```bash
cd /Users/crishg/Desktop/UNI/QUART/MCA/PROJECT
git pull --rebase origin main
cd ios/ContextCore && swift test   # debe salir verde (23 tests)
```

---

## Paso 1 — Crear el proyecto de la app

1. Abre **Xcode** → `File ▸ New ▸ Project…`
2. Elige **iOS ▸ App**. Siguiente.
3. Rellena:
   - **Product Name:** `ContextTunes`  (exactamente así, con esa mayúscula)
   - **Team:** tu cuenta (Personal Team). Si no aparece, `Xcode ▸ Settings ▸ Accounts ▸ +` y añade tu Apple ID.
   - **Organization Identifier:** `com.snu.mca`
   - **Interface:** SwiftUI
   - **Language:** Swift
   - **Storage:** None. Deja **sin marcar** Core Data, Tests, etc.
4. Siguiente. Como carpeta destino elige **`.../PROJECT/ios`** (la carpeta `ios` del repo).
   - ⚠️ **Desmarca "Create Git repository"** (ya hay uno).
   - Xcode creará `ios/ContextTunes/` y `ios/ContextTunes.xcodeproj`.
5. Si Xcode crea `ios/ContextTunes/ContextTunesApp.swift` y `ContentView.swift` de ejemplo,
   **bórralos** (los nuestros los sustituyen). Botón derecho ▸ Delete ▸ **Move to Trash**.

## Paso 2 — Fijar el target de iOS y el config de firma

1. Selecciona el proyecto **ContextTunes** (icono azul arriba del navegador) ▸ pestaña **Info**.
2. En **Configurations**, despliega Debug y Release y pon en ambos el fichero de configuración
   **`Base`** (Xcode lista los `.xcconfig` de `ios/Config/`; elige `Base`).
   - Si no aparece: `File ▸ Add Files to "ContextTunes"…`, añade `ios/Config/Base.xcconfig`
     **sin** marcar "Copy items" y **sin** target, y vuelve a intentarlo.
3. Crea tu fichero de firma personal (en terminal):
   ```bash
   cp ios/Config/Signing.example.xcconfig ios/Config/Signing.local.xcconfig
   ```
   Abre `ios/Config/Signing.local.xcconfig` y pon:
   - `DEVELOPMENT_TEAM` = tu Team ID (lo ves en `Xcode ▸ Settings ▸ Accounts ▸` tu cuenta ▸ el
     equipo; o en Signing & Capabilities, es un código de 10 caracteres).
   - `BUNDLE_SUFFIX` = tus iniciales, p. ej. `chg`.
   (Este fichero está en .gitignore, no se sube.)

## Paso 3 — Añadir el paquete ContextCore

1. `File ▸ Add Package Dependencies…`
2. Abajo a la izquierda: **Add Local…**
3. Elige la carpeta **`ios/ContextCore`**. Add.
4. Cuando pregunte a qué target, marca **ContextTunes**. Add Package.

## Paso 4 — Añadir el código de la app

1. Arrastra al navegador de Xcode, dentro del grupo ContextTunes, la carpeta **`ios/ContextTunes/App`**
   (tiene 7 ficheros `.swift`).
   - En el diálogo: **desmarca** "Copy items if needed" (ya están en el repo), marca
     **"Create groups"**, y marca el target **ContextTunes**.

## Paso 5 — Añadir los recursos (modelos, artifacts, música)

1. Arrastra la carpeta **`ios/ContextTunes/Resources`** al grupo ContextTunes.
   - **Desmarca** "Copy items if needed", marca **"Create folder references"** (carpeta azul, no
     amarilla — así se mantiene la estructura de subcarpetas Models/Artifacts/Music), target
     **ContextTunes**.
   - Esto incluye los 8 modelos `.mlpackage` (Xcode los compila solos a `.mlmodelc`), las 5 JSON de
     `Artifacts/`, y las carpetas de `Music/` (de momento vacías; ver Paso 7).

## Paso 6 — Capacidades y permisos (imprescindible)

1. Proyecto ▸ target **ContextTunes** ▸ pestaña **Signing & Capabilities**:
   - Comprueba que **Automatically manage signing** está marcado y tu Team seleccionado.
   - `+ Capability` ▸ **Background Modes** ▸ marca **Audio, AirPlay, and Picture in Picture**.
2. Pestaña **Info** (o el Info.plist) ▸ añade una fila:
   - Clave: **Privacy - Motion Usage Description** (`NSMotionUsageDescription`)
   - Valor: `ContextTunes usa el movimiento para reconocer tu actividad y elegir música.`
3. Comprueba en **Build Settings** que **Swift Language Version = 6** (lo pone el `Base.xcconfig`,
   pero verifícalo; busca "Swift Language Version").

## Paso 7 — Música (tu otra tarea; se puede hacer luego)

- Pon de 3 a 5 canciones **Creative Commons** (`.m4a` o `.mp3`) en cada carpeta de
  `ios/ContextTunes/Resources/Music/<mood>/` (moods: calm, relaxed, energetic, groove, commute).
  Fuentes: Free Music Archive (freemusicarchive.org) o Incompetech (incompetech.com). **No Pixabay.**
- Apunta cada una en `ios/ContextTunes/Resources/Music/credits.csv`.
- La app funciona sin música (dirá "no tracks"), así que puedes probar todo lo demás primero.

## Paso 8 — Ejecutar en el iPhone

1. Conecta el iPhone 17 Pro por cable. En el iPhone, si lo pide: **Confiar** en este ordenador.
2. Activa el **Modo Desarrollador**: en el iPhone `Ajustes ▸ Privacidad y seguridad ▸ Modo de
   desarrollador ▸ ON`, y reinicia.
3. En Xcode, arriba, elige tu iPhone como destino (donde pone el simulador).
4. Pulsa **▶ (Run)**.
   - La primera vez, en el iPhone: `Ajustes ▸ General ▸ VPN y gestión de dispositivos` ▸ confía en
     tu certificado de desarrollador.
5. La app abre. Pestaña **Now** ▸ **Start**. Da permiso de movimiento. Camina y quédate quieto: en
   **Sensors** verás cambiar las probabilidades; en **Now** el mood.
6. Repite el Paso 8 con el segundo iPhone (conéctalo, Confiar, Modo Desarrollador, Run).

---

## Si algo falla

- **"No such module 'ContextCore'"** → rehaz el Paso 3 (Add Local package) y que el target sea ContextTunes.
- **Errores de firma / "Failed to register bundle identifier"** → cambia `BUNDLE_SUFFIX` en
  `Signing.local.xcconfig` por algo único (p. ej. `chg2`) y vuelve a compilar.
- **"Missing compiled model …mlmodelc"** → en el Paso 5 usaste "folder reference" (azul) para
  Resources; si está amarilla, bórrala y reañádela como **folder reference**. Comprueba que los
  `.mlpackage` aparecen en `Build Phases ▸ Copy Bundle Resources`.
- **El perfil caduca a los 7 días** (cuenta gratuita): si al llegar el domingo la app no abre, vuelve
  a pulsar Run desde Xcode para reinstalar.
- **No instala en iOS 27 con Xcode 26.2** → instala Xcode 27.2 (necesita macOS 26.6+, que ya tienes)
  y reintenta. Es el plan B previsto.

## Qué queda para cuando lo tengas corriendo (lo haremos juntos)

- Medir latencia en los dos iPhone (T16) y rellenar la tabla de cuantización on-device.
- Pulir la UI con el skill anti-slop (T18).
- El paseo de aceptación y el informe final (cuando confirmes qué se entrega).
