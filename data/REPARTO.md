# Reparto de faena: Cristina (Mac) vs Hugo (Linux)

**Estado actual:** Xcode setup en progreso. Cristina está en macOS y Hugo en Linux.

---

## 🎯 Lo que está hecho (todo en `main`)

- Entorno Python (`uv`, torch 2.7.0, coremltools 9.0)
- SHL descargado y procesado (actividad)
- Modelo de lugar entrenado con datos SNU
- Fusión HMM (Python)
- Bandit LinUCB (Python)
- App Swift (7 archivos) con revisión de agentes (8 bugs reales corregidos)
- 23 tests de ContextCore en verde

---

## 📋 Reparto actual

### ✅ **Lo que te toca a TI (Cristina, Mac)**

1. **Completar Xcode setup** (`docs/XCODE_SETUP.md`)
   - Crear proyecto en `ios/ContextTunes.xcodeproj`
   - Añadir paquete ContextCore
   - Arrastrar `App/` y `Resources/`
   - Configurar firma (ya puse `Signing.local.xcconfig` con tu Team ID)
   - Añadir Background Modes + Motion Permission
   - Ejecutar en el iPhone

2. **Música** (T15, parte opcional para probar antes del paseo)
   - 3-5 canciones CC-BY por mood en `ios/ContextTunes/Resources/Music/<mood>/`
   - Rellenar `credits.csv`
   - Fuentes: Free Music Archive o Incompetech (no Pixabay)

3. **UI / anti-slop** (T17, antes del paseo final)
   - Crear el brief con el equipo
   - Ejecutar el skill `swiftui-unslop` para pulir la UI

4. **Paseo final y medición** (T16, después de Xcode)
   - Medir latencia en tu iPhone con el agente
   - Completar la tabla de cuantización
   - Hacer el paseo de 30-40 min por los lugares abiertos

5. **Redacción del informe** (T19, parte de Cristina)
   - Lugar, reproducción, bandit
   - App y UI
   - Introducción y discusión (conjunta)

---

### ✅ **Lo que te toca a HUGO (Linux)**

1. **Modelos en Linux**
   - Entrenar y cuantizar modelos si es necesario (ya están hechos en Mac)
   - Validar paridad PyTorch/Core ML

2. **ContextCore (Swift)**
   - Si tiene un Mac: compilar y testear ContextCore
   - Si NO tiene Mac: revisar código en GitHub (los tests pasan en Mac pero el código es compartido)

3. **Medición en su iPhone** (T16)
   - Si tiene un segundo iPhone: medir latencia y comparar con el de Cristina
   - Completar la tabla de cuantización

4. **Redacción del informe** (T19, parte de Hugo)
   - Actividad
   - Fusión
   - Cuantización

5. **Paseo final** (T20)
   - Colaborar en el paseo
   - Validar el entregable

---

## 🔄 Próximo paso inmediato

**Para ti (Cristina):**

1. Termina el Xcode setup (Paso 6 y Paso 8)
2. Cuando la app corra, ejecutamos **T16: medición de latencia**
3. Elegimos música para probar antes del paseo (opcional)

**Para Hugo:**

1. `git pull` para ver el estado
2. Revisar el código de ContextCore (si tiene Mac, compilar y testear)
3. Estar listo para la medición en su iPhone cuando Cristina termine el setup

---

## 📝 Notas técnicas

- `Signing.local.xcconfig` **NO SE SUBE A GIT** (ya está en `.gitignore`) por tu Team ID
- `Signing.example.xcconfig` es la plantilla compartida
- Los 23 tests de ContextCore pasan en Mac
- SHL se usa solo para actividad; lugar se entrena con SNU
- La fusión usa prior uniforme (no hay datos alineados de actividad+lugar)
