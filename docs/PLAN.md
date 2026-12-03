# Plan de implementación: app de música según contexto (iOS)

- **Equipo:** Hugo Aguilar Perea (2026-81884) y Cristina Huanca González (2026-81549).
- **Curso:** Mobile Computing and Its Applications, SNU, Prof. Minhao Cui.
- **Fechas:** plan del jueves 3 de diciembre de 2026; entrega el domingo 6.
- **Repo:** https://github.com/ccrishg/SNU-MCA-project (rama `main`).
- **Propuesta M1:** `paper/MCA_Project_2026-81884_2026-81549.tex`.
- **Feedback del profesor:** "can enhance is for the context fusion and playback, this part seems too simple as a look-up-table method. If this one can also be ML-assisted will be interesting."

Documentos relacionados:
- [`DATA_PROTOCOL.md`](DATA_PROTOCOL.md): tarjeta de grabaciones para el campus (sección 2 en formato corto).
- [`PROMPTS.md`](PROMPTS.md): reparto en paralelo, contratos y prompts para los agentes (sección 8).
- [`PROGRESS.md`](PROGRESS.md): registro de tasks terminadas.

---

## 1. Resumen

- **Detección de actividad y lugar:** la app reconoce en el iPhone qué hace el usuario y dónde está.
  - **Actividad:** CNN 1D entrenada con el dataset público Sussex-Huawei Locomotion (SHL).
  - **Lugar:** CNN 1D de huella magnética entrenada con grabaciones propias en cuatro sitios de la SNU, más la clase "other".
- **Respuesta al feedback:** la tabla de consulta del M1 se sustituye por dos componentes con ML.
  - Un **filtro bayesiano (HMM)** que combina las dos CNN en el tiempo, con parámetros aprendidos de los datos.
  - Un **bandit contextual LinUCB** que aprende en el móvil de los saltos, los "me gusta" y los cambios manuales de mood.
  - La tabla se mantiene como prior del bandit y como baseline **S0** en todas las comparaciones.
- **Plataforma:** solo iOS, con Swift, SwiftUI y Core ML. Sin Android ni TFLite.
- **Cuantización:** las dos CNN se cuantizan con una tabla antes/después de tamaño, macro-F1 y latencia medida en dos iPhone con iOS 27. Objetivo del paper: perder como máximo 2 puntos de macro-F1.
- **Entorno:** todo el Python corre en un venv reproducible (uv, Python 3.11) en los dos ordenadores.
- **UI:** SwiftUI nativa (Liquid Glass y Swift Charts). Cuando el MVP funcione, un skill propio anti-"AI slop" la pule siguiendo el brief del equipo.
- **Último batch:** confirma que el entregable funciona con tests, los dos iPhone, un paseo real y el informe.

---

## 2. Grabaciones de hoy (protocolo de datos; prioridad máxima)

La actividad se entrena solo con SHL, así que hoy se graban únicamente lugares. No hay gimnasio porque no tenemos acceso. Cada persona lleva un iPhone: Cristina el **A** (iPhone 17 Pro) y Hugo el **B**.

### Límites de Sensor Logger gratis (observados por el equipo)
- Como máximo **10 grabaciones** y **20 min en total** almacenados.
- Para seguir grabando hay que exportar y borrar. Por eso se trabaja en **lotes de 18 min como máximo y 3 grabaciones como máximo**.

### Configuración (igual en los dos móviles)
- 100 Hz.
- Activados: Accelerometer, Gravity, Gyroscope, Orientation, Magnetometer, Barometer, Pedometer y Activity.
- Additional Data → "Uncalibrated Values" activado. No usar "Uncalibrated Only".
- Standardisation → "Standardise Units & Frames" **desactivado**. No cambiarlo nunca.
- Desactivados: Location, Microphone, Camera, Bluetooth, Network, Compass, Headphone y Watch.
- En Ajustes de iOS, el permiso de ubicación de Sensor Logger en **"Siempre"**, para que grabe en segundo plano.
- "Proximity Lock" y "Confirm Before Ending" activados.
- Presets de anotación: `out walk hand`, `out walk pkt` y `x`.
- En el iPhone:
  - Modo de bajo consumo y Focus desactivados.
  - Calibración de brújula y de movimiento activadas (Ajustes › Privacidad › Localización › Servicios del sistema).
  - Sin funda MagSafe ni cartera magnética.
  - Batería al 80 % o más, y batería externa.

### Coordinación con SHL
- **Posiciones del móvil:** solo `hand` (mano) y `pkt` (bolsillo delantero del pantalón). Corresponden a Hand y Hips de SHL.
- **Actividades:** solo `still`, `walk` y `veh`, que corresponden a Still, Walking y Car/Bus/Train/Subway de SHL.
- **Bus:** todo el trayecto se etiqueta `veh`, incluidas las paradas, como hace SHL.
- **Ritmo:** andar a ritmo normal.

### Formato y nombres
- Un zip por grabación: Export → "CSV in Zip File".
- Nombre: `<ronda><lugar>_<móvil>`, por ejemplo `R1lib_A`.
- Grabaciones especiales: `PILOT_X`, `CAL_X`, `OUT_X`, `R1bus_X` y `R2bus_X`.
- No hace falta renombrar en el campus: la primera anotación de lugar identifica cada grabación.

### Lugares (códigos)
- `lec`: aula vacía de 83 (Multimedia Lecture Building II, 3.ª planta).
- `caf`: cafetería de 63 (Student Center, planta baja). Evitar 11:30–12:30 y 17:50–18:20.
- `lib`: sala de lectura de 62-1 (Kwanjeong Library, 7.ª u 8.ª planta). En silencio.
- `park`: parking 76-1, B1 o B2. Cuidado con los coches.
- `out`: todo lo demás (pasillos, exterior y bus).

### Rutas
- **F:** 83 → 63 → 62-1 → 76-1 → bus o lanzadera hasta la puerta principal.
- **R:** bus desde la puerta principal hasta 76-1 → 62-1 → 63 → 83.
- **Inicio:** `CAL` juntos en una zona abierta cerca de la puerta, por ejemplo el césped del Estadio (149). Después Cristina va andando a 83 y Hugo coge el bus a 76-1.
- **Descanso:** cada uno descansa donde termina su Ronda 1 y empieza allí la Ronda 2.
- **Antes de salir:** mirar en Kakao Map la parada más cercana a 76-1.

### Lotes de Cristina (iPhone A): Ronda 1 por la ruta F, Ronda 2 por la ruta R

| Lote | Grabaciones | Min | Exportar y borrar |
|---|---|---|---|
| 0 | `PILOT_A` | 2 | En casa |
| 1 | `CAL_A`, `R1lec_A`, `R1caf_A` | 14 | Al salir de 63 |
| 2 | `R1lib_A`, `OUT_A` (andando de 62-1 a 76-1), `R1park_A` | 16 | Al salir de 76-1 |
| 3 | `R1bus_A` (de 76-1 a la puerta) | ≤ 10 | En la puerta |
| — | Descanso en la puerta | | |
| 4 | `R2bus_A` (de la puerta a 76-1), `R2park_A` | ≤ 16 | Al salir de 76-1 |
| 5 | `R2lib_A`, `R2caf_A`, `R2lec_A` | 18 | Al terminar |

### Lotes de Hugo (iPhone B): Ronda 1 por la ruta R, Ronda 2 por la ruta F

| Lote | Grabaciones | Min | Exportar y borrar |
|---|---|---|---|
| 0 | `PILOT_B` | 2 | En casa |
| 1 | `CAL_B`, `R1bus_B` (de la puerta a 76-1), `R1park_B` | ≤ 18 | Al salir de 76-1 |
| 2 | `OUT_B` (andando de 76-1 a 62-1), `R1lib_B`, `R1caf_B` | 16 | Al salir de 63 |
| 3 | `R1lec_B`; descanso en 83; `R2lec_B` (otra aula u otra zona), `R2caf_B` | 18 | Al salir de 63 |
| 4 | `R2lib_B`, `R2park_B` | 12 | Al salir de 76-1 |
| 5 | `R2bus_B` (de 76-1 a la puerta) | ≤ 10 | En la puerta |

- **Volumen:** 13 grabaciones por móvil, 26 en total, y 4 visitas por lugar: Ronda 1 y Ronda 2 de cada móvil.
- **Tiempo:** las dos rondas llevan unas 2,5–3 h.
- **Mínimo:** solo la Ronda 1, unas 1,5 h.

**Hoy se empieza tarde** (jueves 3, hacia las 17:00):
- La Ronda 2 de Cristina llega a la cafetería hacia las 19:00–19:15.
- Si la sala de 63 está cerrada, saltad esa visita y apuntadlo en `notes`. El modelo de lugar sigue teniendo 3 visitas de `caf`.
- Si os da tiempo, podéis adelantar `R2caf_A` justo después de `R2lib_A`, que ya es el orden de la ruta R.
- La biblioteca (07:00–23:00) y el parking no tienen problema de horario.

### Qué hacer en cada tipo de grabación

| Tipo | Duración | Qué hacer |
|---|---|---|
| `PILOT` | 2 min | En casa: 30 s quieto en la mesa, 60 s girando en todos los ejes, 30 s en ocho y una anotación `test` |
| `CAL` | 2 min | Al aire libre y lejos de coches: 30 s plano en el suelo, 60 s girando, 30 s en ocho |
| Visita | 6 min | El protocolo de abajo |
| Bus | ≤ 10 min | Al subir, `out walk hand`. Cuando arranque, `out veh hand` sentados o `out veh pkt` de pie, hasta bajar. Al bajar, `out walk hand` durante 30 s y parar. Si el bus tarda más de 10 min en llegar, ir andando sin grabar |
| `OUT` | 4 min | Andando por fuera: 2 min `out walk hand` y 2 min `out walk pkt` |

### Protocolo de visita (6 min)
1. Empezar a grabar unos 30 s antes de la puerta, en el pasillo o fuera, con el preset `out walk hand`.
2. Al cruzar la puerta: `<lugar> walk hand`.
3. `<lugar> rot hand`: 30 s girando el móvil despacio.
4. `<lugar> still hand`: 1,5 min sentados (en `park`, de pie).
5. `<lugar> walk hand`: 1,5 min recorriendo la sala.
6. `<lugar> walk pkt`: 1 min con el móvil en el bolsillo delantero.
7. `<lugar> still pkt`: 30 s de pie en otro punto.
8. Al salir: `out walk hand`. Seguir andando 30 s y parar.

En la Ronda 2, usar otras zonas de cada sala.

### Reglas
- Cuenta el momento en que se toca el lápiz, así que primero tocar y después escribir. Las comas se eliminan.
- Cada anotación indica el estado desde ese momento hasta la siguiente.
- Si hay un error, anotar `x`, que descarta el tramo hasta la siguiente anotación, y después la anotación correcta.
- Si una sala está cerrada o llena, usar otra del mismo tipo cerca y apuntarlo en las notas.

### Exportar y borrar al cerrar cada lote
1. Select → marcar el lote → Export → "CSV in Zip File" → "Guardar en Archivos".
2. Comprobar que los zips aparecen y no pesan 0. Solo entonces borrar esas grabaciones en Sensor Logger.

### Al volver
1. AirDrop de todos los zips al Mac de Cristina, a `data/raw/sensorlogger/2026-12-03/A/` y `/B/`.
2. Copiarlos también a la carpeta compartida para el ordenador de Hugo.
3. Rellenar `data/sessions.csv` con una fila por grabación.
4. Ejecutar `make check-rec F=data/raw/sensorlogger/2026-12-03` (T1) sobre todo.

---

## 3. Requisitos

- **R1.** App nativa iOS en Swift y SwiftUI. UI nativa sin librerías externas.
- **R2.** Dos clasificadores en el móvil, cuantizados, con tabla antes/después de tamaño, macro-F1 y latencia en el iPhone. Objetivo: perder como máximo 2 puntos de macro-F1.
  - **Actividad:** still, walking, running, cycling y vehicle.
  - **Lugar:** library, lecture, cafeteria, parking y other.
- **R3.** Fusión y reproducción con ML, comparadas en números con la tabla del M1 (S0).
- **R4.** La actividad se entrena con SHL. Los datos de la SNU (sección 2) sirven para el lugar, la fusión y el test de actividad en iPhone.
- **R5.** Todo reproducible en un venv y ejecutable también en el ordenador de Hugo.
- **R6.** Con el MVP terminado, un skill anti-"AI slop" pule la UI según el brief del equipo.
- **R7.** El último batch confirma el entregable. El informe final usa la plantilla ACM; el equipo dirá la extensión al final.

---

## 4. Condicionantes verificados

- **Mac (de Cristina):** Apple M5, macOS 26.6.2, Xcode 26.2 (17C52), SDK iOS 26.2 y Swift 6.2.3. El único simulador es iOS 26.2.
- **iPhones:**
  - El iPhone 17 Pro (iPhone18,1) con iOS 27.2.1 ya fue preparado por Xcode 26.2 (DeviceSupport del 24 de noviembre).
  - El perfil de Personal Team dura 7 días y ya caducó.
  - El segundo iPhone nunca se ha emparejado.
  - Plan B: Xcode 27.2, que requiere macOS 26.6 o posterior (se cumple).
- **Python:**
  - Instalados: Python 3.11.9 y uv 0.11.7, este en `~/.local/bin/uv`, fuera del PATH por defecto; el `Makefile` lo encuentra solo.
  - coremltools 9.0 soporta Python ≤ 3.13 y torch ≤ 2.7.0, con target máximo iOS26. Python 3.14 no sirve.
- **Cuenta gratuita:** no permite MusicKit, así que la música son archivos locales sin DRM con AVFoundation. El background audio sí funciona.
- **SHL** (http://www.shl-dataset.org, solo HTTP):
  - Sin registro, para uso no comercial. Hay que citar Gjoreski 2018 y Wang 2019.
  - Train 2025 por posición: Hand (`SHL-2025-Train_Hand.zip`, 3,33 GB) y Hips (3,24 GB). Validación (Users 2 y 3): 1,81 GB.
  - Formato:
    - Un `.txt` por canal (`Acc_x/y/z`, `Gyr_x/y/z`, `Label`).
    - Cada fila es una ventana de 5 s a 100 Hz (500 valores), sin timestamps.
    - Etiquetas por muestra: 0 Null, 1 Still, 2 Walking, 3 Run, 4 Bike, 5 Car, 6 Bus, 7 Train y 8 Subway.
  - Descarga: solo Acc, Gyr y Label, con peticiones por rango (remotezip o HTTP Range). Son unos 2,2 GB por posición en train y unos 0,27 GB por posición en validación.
  - Horas en Hand: still 34,0, walk 34,1, run 11,7, bike 32,6 y vehicle 159,9.
- **Convenciones:** Android/SHL tiene el signo opuesto a iOS en acelerómetro y gravedad. El giroscopio coincide.
- **Sensor Logger en iOS:**
  - `Accelerometer.csv` va sin gravedad, en m/s², y `Gravity.csv` va aparte.
  - `time` está en nanosegundos y cada sensor tiene sus propios timestamps.
  - La orientación va en x-north-z-vertical (norte verdadero).
- **Huella magnética:** dentro de un edificio, el yaw sale del propio campo distorsionado. Por eso solo se usan componentes que no dependen del yaw. Al aire libre en Seúl se esperan unos 50 µT de total, 40 µT de vertical y 30 µT de horizontal (IGRF aproximado).
- **Horarios:** las cafeterías cierran el fin de semana y los edificios de aulas pueden estar cerrados.

---

## 5. Diseño técnico

```mermaid
flowchart LR
  S["CoreMotion 100 Hz o Replay"] --> R["Remuestreo 50 Hz"]
  R --> FA["Features actividad, 5 s"]
  R --> FM["B_v, B_h, |B|, 10 s"]
  FA --> MA["CNN actividad"]
  FM --> MP["CNN lugar"]
  MA --> T["Temperatura"]
  MP --> T
  T --> H["HMM 25 estados"]
  H --> G["Umbral θ, k"]
  G --> B["LinUCB"]
  B --> P["Reproducción"]
  P -- "salto, me gusta, cambio manual" --> B
  H -. "en paralelo: tabla sobre argmax = S0" .-> L["Log CSV"]
```

### Clases y moods
- **Actividad:** `["still","walking","running","cycling","vehicle"]`.
- **Lugar:** `["library","lecture","cafeteria","parking","other"]`.
- **Estado conjunto:** índice = actividad·5 + lugar, 25 estados.
- **Moods:** `["calm","relaxed","energetic","groove","commute"]`.
- **Tabla por defecto (onboarding):**
  - Actividad → mood: still → calm, walking → relaxed, running → energetic, cycling → groove y vehicle → commute.
  - Si la actividad es still o walking, manda el lugar: library → calm, lecture → calm, cafeteria → relaxed y parking → commute.
  - "other" no cambia el mood.

### Formato común de datos

La T8 escribe un parquet por sesión en `data/interim/snu/<session_id>.parquet`, sobre una rejilla de 50 Hz. Columnas:

| Columna | Contenido |
|---|---|
| `t` | Segundos |
| `ax, ay, az` | Aceleración total en m/s², convención SHL |
| `wx, wy, wz` | Giroscopio en rad/s |
| `down_x, down_y, down_z` | Vector unitario hacia el suelo en ejes del móvil; solo SNU |
| `bx, by, bz` | Campo magnético calibrado en µT; solo SNU |
| `bux, buy, buz` | Campo sin calibrar; solo SNU |
| `activity, place, placement` | Etiquetas |
| `session_id, visit_id, phone, source` | Identificadores |

SHL ya viene en ventanas de 5 s sin timestamps. La T4 guarda directamente esas ventanas en la misma convención (`a`, `ω` a 50 Hz, forma `[N, 250, 3]`) en `data/interim/shl/`. Las dos fuentes pasan por la misma función de features.

| Fuente | Aceleración | `down` | Campo magnético | Giroscopio |
|---|---|---|---|---|
| Sensor Logger (iOS, Standardise desactivado) | `a = −(Accelerometer + Gravity)` | `down = Gravity/\|Gravity\|` | `Magnetometer` (la T1 confirma qué fichero es el calibrado) | Igual |
| App (CoreMotion) | `a = −9.80665·(userAcceleration + gravity)` | `down = gravity/\|gravity\|` | `deviceMotion.magneticField.field` | `rotationRate` |
| SHL | `a = Acc` tal cual | — | — | Igual |

**Comprobación:** con el móvil quieto y boca arriba, todas las fuentes deben dar `a_z` cerca de +9,81 m/s².

### Remuestreo y features
- **Remuestreo:** interpolación lineal por timestamp sobre una rejilla de 50 Hz. Es la misma función en Python y en Swift, sin filtro antialias. El lugar baja después a 10 Hz con la misma función.
- **Features de actividad:**
  - Ventana de 5 s (250 muestras) cada 2,5 s.
  - `ĝ = mean(a)/|mean(a)|`.
  - Seis canales:
    - `|a|`;
    - `a_v = a·ĝ`;
    - `a_h = |a − a_v ĝ|`;
    - `|ω|`;
    - `ω_v = ω·ĝ`;
    - `ω_h = |ω − ω_v ĝ|`.
  - Tensor `[1, 6, 250]`. En SHL, cada fila de 5 s es una ventana.
- **Features de lugar:**
  - Ventana de 10 s a 10 Hz (100 muestras) cada 2,5 s.
  - Tres canales:
    - `B_v = B·down`, unos +40 µT al aire libre en Seúl;
    - `B_h = √max(|B|² − B_v², 0)`;
    - `|B|`.
  - Tensor `[1, 3, 100]`.

### Modelos
- **Actividad:** CNN 1D con capas Conv de 32, 64 y 64 canales (k = 7, 5 y 5), BatchNorm y ReLU, pooling global y una capa final de 5 salidas.
- **Lugar:** CNN 1D con capas Conv de 16 y 32 canales (k = 5), pooling global y una capa final de 5 salidas.
- **En los dos:** la normalización (media y desviación de entrenamiento) va dentro del grafo. Entrada `x`, salida `logits`.

### Core ML
- Conversión: `torch.jit.trace` y luego `ct.convert(convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18)`.
- Variantes:
  - `fp32` (`compute_precision` FLOAT32);
  - `fp16`;
  - `w8`: `linear_quantize_weights` simétrico por canal, con `weight_threshold` bajo para que se cuanticen las capas pequeñas;
  - `w8a8`: `linear_quantize_activations` con unas 256 ventanas de entrenamiento, más `w8`.

### HMM (fusión)
- **Transiciones:** `T((a,l)→(a',l')) ∝ P(a'|a)·P(l'|l)·C(a',l')`, normalizando por filas.
- **`P(a'|a)`:**
  - `P_aa = exp(−Δ/duración_media_a)`, con Δ = 2,5 s.
  - El resto se reparte según las transiciones entre segmentos de SHL.
- **`P(l'|l)`:**
  - La permanencia se aprende de las rutinas.
  - Solo se cambia de lugar pasando por "other".
  - Si la actividad nueva es still, cambiar de lugar tiene probabilidad mínima ε.
- **`C`:** co-ocurrencia actividad–lugar aprendida de las rutinas, con suavizado Dirichlet (α = 1), para no aprender el orden de la ruta.
- **Emisión:** `e(a,l) = [q_A(a)/π_A(a)]^κ · [q_L(l)/π_L(l)]^κ`.
  - `q`: softmax con temperatura.
  - `π`: frecuencias de clase en entrenamiento.
- **Paso forward normalizado:** `α_t ∝ e_t ⊙ (Tᵀ α_{t−1})`.
- **Umbral de cambio:** la música cambia cuando el nuevo estado más probable supera θ durante k pasos.

### LinUCB (reproducción)
- 5 brazos (moods). Contexto `x = [1, P(a) (5), P(l) (5), α (25)]`, de 36 dimensiones.
- Modelo y puntuación:
  - `A = λI + Σ x xᵀ`;
  - `b = Σ r x`;
  - puntuación = `θᵀx + α_ucb·√(xᵀA⁻¹x)`, con `θ = A⁻¹b`.
- **Prior:** `n0` pseudo-observaciones por estado conjunto, con `x` de one-hot y `r = 1[LUT(s) = m]`.
- **Recompensas:**
  - Saltar antes de 30 s vale 0.
  - Escuchar al menos el 80 % o dar "me gusta" vale 1.
  - Un cambio manual vale 0 para el mood que sonaba y 1 para el elegido.
  - Un cambio provocado por el contexto no da recompensa.
- **Decisión:** se toma al final de cada pista y cuando salta el umbral del HMM.
- **Persistencia:** el estado se guarda en JSON y hay un botón de reset.

### Sistemas comparados
- **S0:** tabla sobre el argmax de cada ventana (el M1).
- **S1:** voto mayoritario de k ventanas.
- **S2:** HMM sin calibrar (T = 1, κ = 1).
- **S3:** HMM calibrado con umbral.

### Métricas
- **Clasificadores:** accuracy, macro-F1 y matriz de confusión.
- **Fusión** (estado conjunto y mood):
  - accuracy y macro-F1;
  - cambios espurios por hora: cambios de música sin un cambio real de mood a ±30 s;
  - retardo de detección: mediana y P90, con fallo a partir de 120 s.
- **Bandit:** regret acumulado, tasa de saltos por día y días hasta recuperarse tras el cambio de preferencias.
- **Cuantización:** tamaño, macro-F1 en el Mac y en el móvil, y latencia mediana y P90 por unidad de cómputo.

### Protocolo de evaluación
- **Actividad:**
  - Validación cruzada por bloques contiguos de User1 (SHL).
  - Test con otros usuarios: Users 2 y 3.
  - Test en iPhone con los tramos `still`, `walk` y `veh` de la SNU, en posiciones `hand` y `pkt`.
  - Comparación con `Activity.csv` de Apple.
- **Lugar:**
  - Se deja fuera una visita cada vez. Hay 4 grupos: R1-A, R2-A, R1-B y R2-B, y cada uno contiene todas las clases.
  - Prueba cruzada entre móviles: entrenar con A y probar con B, y al revés.
  - Las predicciones fuera de fold se guardan para la fusión.
- **Fusión:**
  - 4 rutinas empalmadas (móvil × ronda), dejando fuera una cada vez.
  - Las predicciones de lugar vienen siempre de un fold que no vio esa rutina.
- **Paseo final:** es la prueba continua real.

### Tolerancias de paridad

| Comprobación | Tolerancia |
|---|---|
| Features | < 1e-4 |
| HMM | < 1e-6 |
| Bandit | < 1e-9 |
| Core ML FP32 frente a PyTorch | < 1e-4 |
| Replay en el móvil frente a S3 de Python | ≥ 98 % de pasos iguales |

---

## 6. Entorno reproducible (dos ordenadores)

- **Python:**
  - `ml/pyproject.toml` y `ml/uv.lock` con `requires-python = "==3.11.*"`.
  - Dependencias: `coremltools==9.0`, `torch==2.7.0`, numpy, pandas, pyarrow, scipy, scikit-learn, matplotlib, remotezip y pytest. Si coremltools falla con numpy 2.4, fijar numpy 2.2.x.
  - `make setup` ejecuta `uv sync --frozen` y crea `ml/.venv`. Si falta Python 3.11, uv lo instala.
  - Alternativa sin uv: `python3.11 -m venv ml/.venv && ml/.venv/bin/pip install -r ml/requirements.txt && ml/.venv/bin/pip install -e ml`, con el requirements exportado del lock.
- **`Makefile` en la raíz:** `setup`, `test`, `smoke`, `check-rec`, `check-data`, `shl`, `ingest`, `activity`, `place`, `fusion`, `bandit`, `export`, `fixtures`, `tables` y `report`, todos con `uv run`. Busca `uv` en el PATH y si no en `~/.local/bin/uv`.
- **Rutas:** ninguna absoluta. La variable `CTX_DATA_DIR` se define en `.env`, con plantilla en `.env.example`.
- **Datos:**
  - Fuera de git (`data/raw` y `data/interim`), compartidos por una carpeta compartida.
  - `data/manifest.csv` guarda el sha256 de cada fichero, y `make check-data` comprueba que coinciden.
- **En git:** los modelos `.mlpackage`, los JSON de `ml/artifacts/` y los fixtures, porque pesan poco. Así la app se compila sin reentrenar.
- **Firma en Xcode:**
  - `ios/Config/Base.xcconfig` incluye `#include? "Signing.local.xcconfig"`.
  - Cada persona crea su `Signing.local.xcconfig` (ignorado por git) con `DEVELOPMENT_TEAM` y un sufijo para el bundle ID.
  - `Signing.example.xcconfig` se sube a git como plantilla.
- **Tests:** los que usan `predict` de Core ML se saltan si el sistema no es macOS.
  - En Linux o WSL funciona todo el Python menos esas pruebas.
  - Xcode solo funciona en Mac.
  - torch 2.7 no tiene versión para Mac Intel.
- **Música:**
  - Pistas CC BY (Incompetech o FMA) en `ios/ContextTunes/Resources/Music/<mood>/`, con `credits.csv`.
  - Van en git si en total pesan menos de 30 MB; si no, a la carpeta compartida.
  - No usar Pixabay, porque su licencia no permite redistribuir los archivos.
- **`.gitignore`:**
  - Quitar Android y TFLite.
  - Ignorar `data/raw`, `data/interim`, `ml/.venv`, `.env` e `ios/Config/Signing.local.xcconfig`.
  - No ignorar `ml/artifacts/*.json` ni los fixtures. Ojo: `*.npy` y `*.npz` ya están ignorados, así que los fixtures se guardan en `.json` o `.bin`.

---

## 7. Batches y tareas

### Batch 0: Grabaciones (hoy)

**T1: Entorno mínimo y validador de grabaciones** (agente, antes de que el equipo salga)
- **Objetivo:** detectar fallos de configuración de Sensor Logger antes de ir al campus.
- **Guía:**
  - `ml/` con uv y Python 3.11, con pandas, numpy, matplotlib y pytest.
  - `ml/src/ctx/io/sensorlogger.py`: lee el zip, cada CSV por nombre de columna, `Metadata.csv` y `Annotation.csv`.
  - `make check-rec F=<zip|dir>` informa de:
    - los ficheros presentes;
    - la frecuencia real de cada sensor;
    - si `standardisation=false`;
    - la duración y las anotaciones;
    - cuál de los dos ficheros de magnetómetro es el calibrado: el que tiene menor variación de `|B|` durante el giro.
  - También dibuja `B_v`, `B_h` y `|B|` frente a los ejes del móvil.
  - Si existe `data/samples/`, se prueba también con esos ficheros.
- **Tests:** pytest con un zip sintético mínimo.
- **Demo:** veredicto OK o FALLO de cada PILOT en menos de un minuto.

**T2: Grabaciones en el campus** (equipo; sección 2)
- **Demo:** 26 zips en `data/raw/sensorlogger/2026-12-03/`, `make check-rec` en OK para todos, `data/sessions.csv` relleno y `data/manifest.csv` generado.

### Batch 1: Entorno y modelo de actividad (agente, en paralelo hoy)

**T3: Entorno completo y portable**
- **Guía:**
  - Todo lo de la sección 6.
  - `docs/SETUP.md`: instrucciones para el ordenador de Hugo.
  - README: dejar solo iOS, quitar el enlace roto a `milestone1_preguntas.md` y explicar la estructura y cómo reproducir.
  - Prueba de humo: una CNN mínima convertida a Core ML en fp32, fp16 y w8.
- **Tests:** paridad PyTorch/Core ML (fp32 con error menor que 1e-4), con skip si no es macOS.
- **Demo:** `make setup && make smoke` en verde.

**T4: Ingesta de SHL** (responsable: Hugo)
- **Guía:**
  - `ml/src/ctx/shl/`: descarga por rango de solo Acc, Gyr y Label de Train 2025 (Hand y Hips) y de la validación a `data/raw/shl/`. Las URLs se resuelven en la página de descargas.
  - Convertir a la convención común y remuestrear a 50 Hz.
  - Etiqueta por mayoría: 1 → still, 2 → walking, 3 → running, 4 → cycling, 5–8 → vehicle; la 0 se descarta.
  - Submuestrear vehicle de forma equilibrada entre sus 4 submodos.
  - Guardar la secuencia de etiquetas, con su segmentación, para la T10.
  - Opción `--max-hours` para limitar el volumen.
- **Tests:** mapeo de etiquetas, formas de los arrays y `|a|` cerca de 9,8 m/s² en still.
- **Demo:** tabla de horas por clase que coincide con la sección 4.

**T5: CNN de actividad** (Hugo)
- **Guía:**
  - Features y modelo de la sección 5, con pesos por clase y MPS si está disponible.
  - Validación cruzada por bloques contiguos de User1 y test con Users 2 y 3.
  - Ajustar la temperatura en validación.
  - Exportar los fixtures golden de features y logits para Swift.
- **Tests:** las features no cambian al rotar la señal, y la conversión de signo de iOS a SHL es correcta.
- **Demo:** `results/activity/` con accuracy, macro-F1 y matriz de confusión.

**T6: Core ML y cuantización del modelo de actividad** (Hugo)
- **Guía:**
  - Las cuatro variantes de la sección 5.
  - Precisión de cada una en el Mac y tamaño.
  - Copiarlas a `ios/ContextTunes/Resources/Models/activity_<variante>.mlpackage`.
  - Guardar el orden de las clases en `ml/artifacts/labels.json` y las temperaturas en `ml/artifacts/calibration.json`.
- **Tests:** cada variante coincide con PyTorch en la clase predicha.
- **Demo:** `results/quantization/activity_mac.csv`.

### Batch 2: App base y modelo de lugar

**T7: Proyecto Xcode y prueba en los dos iPhone** (Cristina en Xcode, más el agente)
- **Pasos en la interfaz de Xcode (5 min, Cristina):**
  - Crear una app SwiftUI en `ios/ContextTunes` con target iOS 26.0.
  - Añadir Background Modes → Audio y `NSMotionUsageDescription`.
  - En Project → Info → Configurations, elegir `ios/Config/Base.xcconfig`.
  - Añadir el paquete local `ios/ContextCore`.
- **Guía (agente):**
  - Crear los xcconfig.
  - Crear el paquete `ios/ContextCore` (swift-tools 6.2, iOS 26 y macOS 26) con Swift Testing.
  - Crear `Sources/ContextCore/Types.swift` con los tipos del contrato (sección 8).
  - Pantalla de prueba:
    - `|a|` y `|B|` en vivo;
    - latencia del modelo de la T6 (o del modelo de prueba de la T3);
    - un tono que sigue sonando con la pantalla bloqueada.
  - Emparejar el iPhone B y activar el Modo Desarrollador en los dos.
  - Si Xcode 26.2 no instala en iOS 27, instalar Xcode 27.2.
- **Tests:** `swift test` y `xcodebuild build` para dispositivo.
- **Demo:** la app funciona en los dos iPhone.

**T8: Ingesta, etiquetado y rutinas empalmadas de la SNU** (Cristina)
- **Guía:**
  - `ml/src/ctx/snu/`: convertir al formato común.
  - Convertir las anotaciones en segmentos de lugar, actividad y posición. `x` se descarta; `rot` cuenta como still solo para el lugar.
  - `visit_id = <ronda><lugar>_<móvil>`.
  - Informe de huecos y frecuencias.
  - Línea de tiempo en PNG por grabación en `results/snu/`.
  - Figura de calibración a partir de `CAL` y de los tramos `rot`.
  - **Rutinas empalmadas:**
    - Por cada combinación de móvil y ronda, unir las grabaciones en el orden de la ruta, excluyendo `PILOT` y `CAL`.
    - Se escriben en `data/interim/snu/routines/` y las uniones en `junctions.csv`.
  - Las correcciones de etiquetas del equipo van en `data/label_fixes.csv`.
- **Tests:** parser de anotaciones, remuestreo, construcción de segmentos y empalme.
- **Demo:** líneas de tiempo revisadas por el equipo.

**T9: CNN de lugar y test de actividad en el iPhone**
- **Parte de lugar (Cristina):**
  - 5 clases, dejando fuera una visita cada vez (4 folds), más la prueba cruzada entre móviles.
  - Baseline de regresión logística sobre la media y la desviación de cada ventana.
  - Ajuste de temperatura y las mismas variantes Core ML que en la T6. Se copian a `place_<variante>.mlpackage`.
  - Predicciones fuera de fold en `results/place/oof_predictions.parquet`.
- **Parte de actividad en iPhone (Hugo):**
  - Aplicar el modelo de la T5 a los tramos `still`, `walk` y `veh` (posiciones `hand` y `pkt`).
  - Compararlo con `Activity.csv` de Apple: stationary → still, walking → walking, automotive → vehicle; unknown se excluye.
  - Si el macro-F1 baja de 0,6, reentrenar la última capa con los datos del móvil A, probar con el B, y hacerlo también al revés.
- **Demo:** `results/place/`, `results/activity/iphone.json` y `results/quantization/place_mac.csv`.

### Batch 3: Fusión y bandit en Python

**T10: Fusión con HMM** (Hugo)
- **Guía:**
  - `ml/src/ctx/fusion/`, según la sección 5.
  - Parámetros:
    - temperaturas;
    - transiciones y duraciones de actividad, de SHL;
    - permanencias y co-ocurrencia de lugar, de las rutinas de entrenamiento;
    - κ, θ y k por búsqueda en validación.
  - Evaluación dejando fuera una rutina cada vez, con las predicciones de lugar fuera de fold.
  - Sistemas S0 a S3 con modelos fp32 y w8. Se reportan métricas de estado conjunto y de mood.
  - Análisis de sensibilidad de las permanencias, multiplicándolas por 0,5 y por 2.
  - Exportar `ml/artifacts/fusion_params.json`, `results/fusion/beliefs_S3.parquet` y los golden.
- **Tests:** la creencia suma 1, y S3 coincide con S0 cuando T es la identidad, κ = 1 y θ = 0.
- **Demo:** tabla S0–S3 y figura de línea de tiempo (verdad, S0 y S3). Es la figura que responde al feedback.

**T11: Bandit y simulador de usuario** (Cristina)
- **Guía:**
  - `ml/src/ctx/playback/`: LinUCB según la sección 5. Los contextos son las creencias S3 de la T10, o el stub de la sección 8 si aún no existen.
  - Usuario simulado:
    - sus preferencias difieren de la tabla en el 30 % de los estados;
    - el día 6 cambian otro 20 %;
    - salta la pista con probabilidad 0,8 si el mood no es el preferido y 0,1 si lo es;
    - da "me gusta" con probabilidad 0,2 cuando acierta.
  - Políticas: tabla fija, LinUCB (α_ucb en 0,1, 0,3 y 1) y ε-greedy, con 30 semillas.
  - Exportar `ml/artifacts/bandit_config.json`, `ml/artifacts/onboarding_default.json` y los golden.
- **Tests:** las actualizaciones son deterministas y el día 0 coincide con la tabla.
- **Demo:** `results/playback/regret.png` y una tabla de resultados.

### Batch 4: MVP de la app

**T12: ContextCore, parte de señal y features** (Hugo)
- **Guía:** remuestreo, features de actividad y magnéticas, búfer circular de ventanas y conversiones de unidades y signos.
- **Tests:** coinciden con los golden de Python con error menor que 1e-4.
- **Demo:** `swift test` en verde.

**T13a: ContextCore, HMM y umbral** (Hugo)
- **Guía:** carga `fusion_params.json`.
- **Tests:** coinciden con los golden con error menor que 1e-6.
- **Demo:** `swift test` en verde.

**T13b: ContextCore, LinUCB y tabla de onboarding** (Cristina)
- **Guía:** carga `bandit_config.json` y `onboarding_default.json`, y guarda el estado en JSON.
- **Tests:** coinciden con los golden con error menor que 1e-9.
- **Demo:** `swift test` en verde.

**T14: Cadena de percepción en la app** (Hugo)
- **Guía:**
  - **Fuente en vivo:** `deviceMotion` a 100 Hz con `.xArbitraryCorrectedZVertical`. Se registra también la precisión del campo magnético.
  - **Fuente Replay:** un extracto de una rutina de test incluido en la app, o un zip importado.
  - **`ModelRunner`:** permite elegir variante y unidad de cómputo.
  - **Actor `ContextEngine`:** ventanas → CNN → temperatura → HMM → umbral → `ContextEvent`.
  - **Log CSV:** guarda en paralelo la decisión de S0.
  - **Concurrencia:** los handlers de CoreMotion se crean fuera del MainActor y copian los datos a structs Sendable.
- **Tests:** en el simulador, Replay coincide con S3 de Python en al menos el 98 % de los pasos.
- **Demo:** en el iPhone, Replay muestra la línea de tiempo y el modo en vivo detecta cuándo se anda y cuándo se está quieto.

**T15: Reproducción, onboarding y feedback** (Cristina)
- **Guía:**
  - **Audio:** sesión `.playback` con AVQueuePlayer.
  - **Pistas:** las elige el equipo, de 3 a 5 por mood.
  - **Pantalla de bloqueo:** "Now Playing" y controles; el botón de siguiente cuenta como salto.
  - **Onboarding:** un mood por actividad, con excepciones por lugar.
  - **Bandit:** recompensas según la sección 5.
  - **Pestañas nativas sencillas:**
    - Ahora, con contexto, mood y por qué;
    - Sensores, con Swift Charts;
    - Lab;
    - Ajustes.
  - **Verdad de campo:** un registro en Lab para marcarla durante el paseo final.
- **Tests:** recompensas, elección de pista y build en dispositivo.
- **Demo:**
  - La música cambia con el contexto y la app explica por qué.
  - Dos saltos cambian el mood elegido.
  - Con la pantalla bloqueada sigue sensando.

### Batch 5: Medición en el iPhone

**T16: Benchmark en Lab y tabla final de cuantización** (Hugo)
- **Guía:**
  - Latencia por modelo, variante y unidad de cómputo (cpuOnly, cpuAndGPU, cpuAndNeuralEngine y all), en build Release:
    - 20 ejecuciones de calentamiento y 500 medidas con ContinuousClock;
    - mediana, P90 y estado térmico;
    - tiempo de carga por separado.
  - Precisión en el móvil con fixtures incluidos en la app: unas 1000 ventanas de actividad y 600 de lugar.
  - Exportar JSON a `results/ondevice/`.
  - `make tables` une los resultados del Mac y de los dos iPhone.
- **Demo:** `results/quantization/table.md`.

### Batch 6: Pulido de la UI con el skill

**T17: Skill anti-slop y brief de estilo** (Cristina; el equipo rellena el brief)
- **Guía:**
  - `.kiro/skills/swiftui-unslop/SKILL.md`, con `name: swiftui-unslop` y una descripción para pulir y revisar la UI SwiftUI de `ios/ContextTunes/UI`.
  - Pasos del skill:
    1. Leer el brief y parar si está vacío.
    2. Hacer capturas "antes" en el simulador: claro, oscuro y el texto más grande.
    3. Auditar con la checklist.
    4. Definir tokens en `DesignSystem.swift`: color por mood con variantes oscura y de alto contraste, tipos de texto del sistema, rejilla de 4/8 pt y radios.
    5. Aplicar pantalla a pantalla.
    6. Cubrir los estados vacío, carga, error, permiso y sin conexión.
    7. Revisar la accesibilidad: Dynamic Type, VoiceOver, contraste de al menos 4,5:1, Reduce Motion y Reduce Transparency.
    8. Hacer capturas "después" y criticar.
  - Referencias:
    - `references/checklist.md`:
      - **Quitar:** degradados morados, emojis como iconos, tarjetas idénticas, glass en el contenido, datos falsos y textos de relleno.
      - **Exigir:** datos reales, un único color de acento y jerarquía clara.
    - `references/liquid-glass.md`: según la HIG, Liquid Glass solo en navegación y controles.
    - `references/sources.md`: créditos a frontend-design de Anthropic (Apache-2.0) y a vermont42 iOS-Design-Agent-Skill (MIT). No se copia texto literal.
  - `.kiro/steering/design-brief.md`, con `inclusion: fileMatch` y `fileMatchPattern: "ios/ContextTunes/UI/**"`. Plantilla:
    - producto y uso;
    - 3 apps de referencia y qué gusta de cada una;
    - qué no queremos parecer;
    - mood: 3 palabras sí y 3 no;
    - paleta;
    - tipografía;
    - densidad;
    - forma y glass;
    - movimiento y hápticos;
    - gráficos;
    - tono de los textos;
    - pantallas;
    - definición de terminado.
- **Demo:** el skill aparece en Kiro (puede hacer falta recargar) y las capturas "antes" están en `results/ui/before/`.

**T18: Aplicar el skill con un sub-agente**
- **Guía:**
  - El sub-agente carga `skill::swiftui-unslop` y lee el brief.
  - Escribe `results/ui/audit.md`.
  - Cambia una pantalla por commit.
  - Hace hasta 2 rondas de crítica.
- **Tests:** todo en verde y build en dispositivo.
- **Demo:** `results/ui/before_after.md` con la checklist completa.

### Batch 7: Informe final

**T19: Informe** (Hugo escribe actividad, fusión y cuantización; Cristina escribe lugar, reproducción y bandit, y app y UI; los dos, la introducción y la discusión)
- **Guía:**
  - Va en `paper/final/`, con la plantilla ACM del M1, que no se toca. La extensión la dará el equipo; se escribe en secciones fáciles de recortar.
  - Las tablas `.tex` se generan con `make tables` desde `results/`.
  - Contenido:
    - figura de arquitectura con el HMM y el bandit;
    - sección que responde al feedback;
    - cambios a SHL y a solo iOS;
    - limitaciones:
      - un solo día de datos;
      - 4 lugares, sin gimnasio;
      - rutinas empalmadas por el límite de Sensor Logger;
      - latencias poco distintas en modelos pequeños.
  - Referencias nuevas en `refs.bib`:
    - Gjoreski 2018 y Wang 2019 (SHL);
    - Wang 2021 (revisión de SHL);
    - Rabiner 1989;
    - Bourlard y Morgan 1994;
    - Guo 2017;
    - Li 2010;
    - Wang 2012 (ACM MM);
    - Kaminskas y Ricci 2012.
- **Demo:** `make report` (latexmk u Overleaf) genera el PDF.

### Batch 8: Confirmación final

**T20: Aceptación del entregable** (los dos y el agente)

La checklist va en `docs/ACCEPTANCE.md`, con una prueba enlazada para cada punto:
1. pytest, `swift test` y `xcodebuild` (dispositivo y simulador) en verde, en los dos ordenadores cuando sea posible.
2. Paridades dentro de las tolerancias de la sección 5.
3. Tabla de cuantización completa. El objetivo de perder como máximo 2 puntos se marca como cumplido o no; si no se cumple, se usa fp16 o w8, como dice el paper.
4. Instalación limpia en los dos iPhone, y la app funciona en modo avión.
5. Paseo de 30 a 40 min por los lugares abiertos (al menos 2) y un trayecto en bus, marcando la verdad en Lab. Se mide:
   - la precisión en vivo;
   - los cambios espurios por hora de S3 frente a S0;
   - el retardo de detección;
   - que no haya huecos de más de 5 s con la pantalla bloqueada.
6. Bandit: tres saltos cambian la elección, el estado se conserva al reiniciar la app y "reset" vuelve a la tabla.
7. Checklist de UI aprobada.
8. El informe compila y sus números coinciden con `results/`. Se crea la etiqueta `v1.0`.

### Calendario

| Cuándo | Equipo | Agente |
|---|---|---|
| **Hoy, jueves 3** | T2 (grabaciones) | T1 antes de que salgáis; T3–T6 mientras grabáis |
| **Sesión 2** | T7 (Xcode y móviles), revisar etiquetas, elegir música | Reparto en paralelo (sección 8): T8–T15 |
| **Sesión 3** | Rellenar el brief de estilo, paseo final | T16–T20 |

---

## 8. Trabajo en paralelo: reparto, contratos y prompts

Esta sección se mantiene también en [`PROMPTS.md`](PROMPTS.md), que se actualizará con el estado real cuando lleguen las grabaciones.

### Reparto
Sigue los roles del paper: Hugo lleva la parte inercial y la integración de modelos; Cristina, la parte magnética y la UI.
- **Antes del reparto, en el Mac de Cristina:** el agente actual hace el paso 0, T1, T3, T4, T5 y T6.
- **Hugo:** T4, T5 y T6 si no están hechas; la parte de actividad de T9; T10, T12, T13a, T14 y T16; su parte de T19.
- **Cristina:** T7, T8, la parte de lugar de T9, T11, T13b, T15, T17 y T18; su parte de T19.
- **Los dos:** T20.
- **Si el ordenador de Hugo no es un Mac:** Hugo se queda con todo el Python (T4–T6, T9, T10 y T11) y Cristina con todo el Swift (T12–T16).

### Carpetas por responsable
- **Hugo:**
  - `ml/src/ctx/{shl,activity,fusion,dsp}/`;
  - `ios/ContextCore/Sources/ContextCore/{DSP,Features,Fusion}/`;
  - `ios/ContextTunes/{Sensing,Inference,Engine,Lab}/`;
  - `results/{activity,fusion,quantization,ondevice}/`.
- **Cristina:**
  - `ml/src/ctx/{io,snu,place,playback}/`;
  - `ios/ContextCore/Sources/ContextCore/{Bandit,Onboarding}/`;
  - `ios/ContextTunes/{App,Playback,Onboarding,UI}/`;
  - `ios/Config/`, `ios/ContextTunes.xcodeproj` y `.kiro/`;
  - `results/{place,playback,ui,snu}/`.
- **Compartidas (avisar antes de editarlas):**
  - `Makefile`;
  - `ml/pyproject.toml` y `ml/uv.lock` (añadir dependencias en un commit aparte);
  - `ContextCore/Types.swift`;
  - los esquemas de `ml/artifacts/*.json`;
  - `docs/`.

### Contratos
- **Modelos:** `ios/ContextTunes/Resources/Models/{activity,place}_{fp32,fp16,w8,w8a8}.mlpackage`.
  - Entrada `x`: `[1,6,250]` en actividad y `[1,3,100]` en lugar, float32.
  - Salida `logits`: `[1,5]`.
  - Orden de clases en `ml/artifacts/labels.json`.
- **`ml/artifacts/calibration.json`:** `{"activity": {variante: T}, "place": {variante: T}}`.
- **`ml/artifacts/fusion_params.json`:** `states`, `log_transition` (25×25), `prior_activity`, `prior_place`, `kappa`, `theta`, `k` y `hop_s`.
- **`ml/artifacts/bandit_config.json`:** `moods`, `alpha_ucb`, `lambda`, `n0`, `skip_threshold_s` (30) y `listen_fraction` (0,8).
- **`ml/artifacts/onboarding_default.json`:** `activity_mood`, `place_override` y `override_activities`.
- **Salidas intermedias:**
  - `results/place/oof_predictions.parquet` (T9, Cristina) lo usa la T10.
  - `results/fusion/beliefs_S3.parquet` (T10, Hugo) lo usa la T11.
- **Fixtures golden:** `ios/ContextCore/Tests/ContextCoreTests/Fixtures/{features,hmm,bandit}_*.json`.
- **`Types.swift`** (lo crea la T7):
  - enums `Activity`, `Place` y `Mood`;
  - `JointState` (índice = actividad·5 + lugar);
  - `ContextBelief` (`joint` de 25 valores y los marginales);
  - `ContextEvent` (timestamp, creencia, estado más probable, si cambia la música y la decisión de S0);
  - `FeedbackEvent` (skip, like, override o listenedThrough).

### Stubs si una dependencia aún no existe
- **Falta la T8:** Hugo empieza por la T12 con los golden de SHL.
- **Faltan las predicciones de lugar (T9):** la T10 usa predicciones simuladas a partir de las etiquetas reales con una matriz de confusión con ruido. Luego se repite con las reales.
- **Faltan las creencias de la T10:** la T11 usa creencias one-hot suavizadas con ruido a partir de las etiquetas.
- **Falta la T14:** la T15 usa la fuente Replay y un `ContextEngine` simulado que emite `ContextEvent` desde un CSV.

### Reglas de git
- `git pull --rebase origin main` antes de cada task.
- Ramas `hugo/<task>` y `cristina/<task>`.
- Merge a `main` solo con `make test` y `swift test` en verde.
- Nunca force-push a `main`.
- Cada artefacto lo sube solo su responsable.
- Una línea en `docs/PROGRESS.md` por task.

### Prompts
Los prompts para el agente de cada uno están en [`PROMPTS.md`](PROMPTS.md).

---

## 9. Riesgos y planes B

- **Xcode 26.2 no instala en iOS 27:** instalar Xcode 27.2 en la T7.
- **Límite de 20 min de Sensor Logger:**
  - Las rutinas se empalman (T8) y el paseo final con la app es la prueba continua (T20).
  - Las dos cosas se declaran en el informe.
- **Lugar cerrado o lleno:** usar otro del mismo tipo cerca y apuntarlo en `sessions.csv`.
- **Se empieza tarde y la cafetería cierra en la Ronda 2:** se salta esa visita (quedan 3 de `caf`) y se declara.
- **SHL rinde mal en el iPhone:** reentrenar la última capa (T9).
- **El ordenador de Hugo no es un Mac Apple Silicon:** intercambiar el reparto (sección 8).
- **SHL tarda en bajar:** usar `--max-hours` y solo la posición Hand primero.
- **Falta tiempo:**
  - Primero se recortan W8A8, la segunda ronda de crítica de la UI y el análisis de sensibilidad del HMM.
  - No se recortan el HMM, el bandit, la medición en el iPhone ni la confirmación final.
- **Fuera de alcance:** vídeo (ninguna fuente lo pide), App Store, MusicKit, gimnasio, bici en iPhone y que el usuario registre sus propios lugares.
