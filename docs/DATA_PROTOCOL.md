# Tarjeta de grabaciones: jueves 3 de diciembre de 2026

Versión corta de la sección 2 de [`PLAN.md`](PLAN.md), para llevar en el móvil.

- **Qué grabamos:** solo lugares, sin gimnasio. La actividad se entrena con SHL.
- **Quién lleva qué:** Cristina el iPhone **A**, Hugo el iPhone **B**.
- **Límite de Sensor Logger gratis:** 10 grabaciones y 20 min almacenados. Al cerrar cada lote (máximo 18 min y 3 grabaciones) hay que **exportar y borrar**.

## 1. Configuración (los dos móviles igual)

- [ ] 100 Hz.
- [ ] Activados: Accelerometer, Gravity, Gyroscope, Orientation, Magnetometer, Barometer, Pedometer y Activity.
- [ ] Additional Data → **Uncalibrated Values** activado. No usar "Uncalibrated Only".
- [ ] Standardisation → **Standardise Units & Frames desactivado**. No tocarlo nunca.
- [ ] Desactivados: Location, Microphone, Camera, Bluetooth, Network, Compass, Headphone y Watch.
- [ ] Ajustes de iOS → Sensor Logger → Ubicación → **Siempre**. Hace falta para grabar en segundo plano.
- [ ] Proximity Lock y Confirm Before Ending activados.
- [ ] Presets de anotación: `out walk hand`, `out walk pkt` y `x`.
- [ ] Modo de bajo consumo y Focus desactivados.
- [ ] Ajustes › Privacidad › Localización › Servicios del sistema → calibración de brújula y de movimiento activadas.
- [ ] Sin funda MagSafe ni cartera magnética. Batería al 80 % o más, y batería externa.

## 2. Antes de salir

1. Grabar `PILOT_A` y `PILOT_B` (2 min): 30 s quieto en la mesa, 60 s girando el móvil en todos los ejes, 30 s dibujando un ocho y una anotación `test`.
2. Export → "CSV in Zip File" → AirDrop al Mac de Cristina, a `data/raw/sensorlogger/2026-12-03/A/` y `/B/`.
3. En el Mac, ejecutar `make check-rec F=data/raw/sensorlogger/2026-12-03` o pedírselo al agente. Debe salir **OK** en los dos.
4. Borrar los PILOT del móvil y mirar en Kakao Map la parada más cercana a 76-1.

## 3. Lugares y rutas

| Código | Dónde |
|---|---|
| `lec` | Aula vacía de 83 (3.ª planta) |
| `caf` | Cafetería de 63 (planta baja). Evitar 11:30–12:30 y 17:50–18:20 |
| `lib` | Sala de lectura de 62-1 (7.ª u 8.ª planta). En silencio |
| `park` | Parking 76-1 (B1 o B2). Cuidado con los coches |
| `out` | Todo lo demás: pasillos, exterior y bus |

- **Ruta F:** 83 → 63 → 62-1 → 76-1 → bus o lanzadera hasta la puerta principal.
- **Ruta R:** bus desde la puerta hasta 76-1 → 62-1 → 63 → 83.
- **Inicio:** `CAL` juntos al aire libre cerca de la puerta, por ejemplo el césped del Estadio (149). Después Cristina va andando a 83 y Hugo coge el bus a 76-1.

## 4. Lotes de Cristina (iPhone A): Ronda 1 = F, Ronda 2 = R

| Lote | Grabaciones, en orden | Min | Exportar y borrar |
|---|---|---|---|
| 0 | `PILOT_A` | 2 | En casa |
| 1 | `CAL_A` → `R1lec_A` → `R1caf_A` | 14 | Al salir de 63 |
| 2 | `R1lib_A` → `OUT_A` (andando de 62-1 a 76-1) → `R1park_A` | 16 | Al salir de 76-1 |
| 3 | `R1bus_A` (de 76-1 a la puerta) | ≤ 10 | En la puerta |
| — | **Descanso en la puerta** | | |
| 4 | `R2bus_A` (de la puerta a 76-1) → `R2park_A` | ≤ 16 | Al salir de 76-1 |
| 5 | `R2lib_A` → `R2caf_A` → `R2lec_A` | 18 | Al terminar |

## 5. Lotes de Hugo (iPhone B): Ronda 1 = R, Ronda 2 = F

| Lote | Grabaciones, en orden | Min | Exportar y borrar |
|---|---|---|---|
| 0 | `PILOT_B` | 2 | En casa |
| 1 | `CAL_B` → `R1bus_B` (de la puerta a 76-1) → `R1park_B` | ≤ 18 | Al salir de 76-1 |
| 2 | `OUT_B` (andando de 76-1 a 62-1) → `R1lib_B` → `R1caf_B` | 16 | Al salir de 63 |
| 3 | `R1lec_B` → **descanso en 83** → `R2lec_B` (otra aula u otra zona) → `R2caf_B` | 18 | Al salir de 63 |
| 4 | `R2lib_B` → `R2park_B` | 12 | Al salir de 76-1 |
| 5 | `R2bus_B` (de 76-1 a la puerta) | ≤ 10 | En la puerta |

- **Total:** 13 grabaciones por móvil, unas 2,5–3 h. Si vais justos, basta con la Ronda 1 (unas 1,5 h).
- **Si la cafetería cierra antes de la Ronda 2,** saltad esa visita y apuntadlo en las notas.

## 6. Qué hacer en cada grabación

| Tipo | Dura | Qué hacer |
|---|---|---|
| `PILOT` | 2 min | Mesa 30 s, girar 60 s, ocho 30 s, anotación `test` |
| `CAL` | 2 min | Al aire libre y lejos de coches: plano en el suelo 30 s, girar 60 s, ocho 30 s |
| `OUT` | 4 min | `out walk hand` 2 min, luego `out walk pkt` 2 min |
| Bus | ≤ 10 min | Ver más abajo |
| Visita | 6 min | Ver más abajo |

**Visita a un lugar (6 min).** Primero se toca la anotación y después se hace la actividad.

| Paso | Anotación | Qué hacer | Dura |
|---|---|---|---|
| 1 | preset `out walk hand` | Empezar a grabar 30 s antes de la puerta | 30 s |
| 2 | `<lugar> walk hand` | Al cruzar la puerta | — |
| 3 | `<lugar> rot hand` | Girar el móvil despacio | 30 s |
| 4 | `<lugar> still hand` | Sentados (en `park`, de pie) | 1,5 min |
| 5 | `<lugar> walk hand` | Recorrer la sala | 1,5 min |
| 6 | `<lugar> walk pkt` | Móvil en el bolsillo delantero | 1 min |
| 7 | `<lugar> still pkt` | De pie en otro punto | 30 s |
| 8 | preset `out walk hand` | Al salir; seguir andando 30 s y **parar** | 30 s |

En la Ronda 2, usad otras zonas de cada sala.

**Bus (≤ 10 min):**
1. Al subir, empezar a grabar con el preset `out walk hand`.
2. Cuando arranque, anotar `out veh hand` si vais sentados o `out veh pkt` de pie. Se mantiene hasta bajar, paradas incluidas.
3. Al bajar, preset `out walk hand`, 30 s andando y **parar**.
4. Si el bus tarda más de 10 min en llegar, id andando sin grabar.

## 7. Reglas

- **Posición del móvil:** solo en la mano (`hand`) o en el bolsillo **delantero** del pantalón (`pkt`). Nunca en la mochila ni en el bolsillo trasero.
- **Actividades:** solo `still`, `walk`, `veh` y `rot`. Andad a ritmo normal.
- **Cuándo cuenta la anotación:** cuenta el momento en que se toca el lápiz, así que primero tocad y después escribid. Las comas se eliminan.
- **Errores:** si os equivocáis, anotad `x` (descarta el tramo hasta la siguiente anotación) y después la anotación correcta.
- **Sala cerrada o llena:** usad otra del mismo tipo cerca y apuntadlo en las notas.

## 8. Exportar y borrar al cerrar cada lote

1. Sensor Logger → Select → marcar las grabaciones del lote → Export → **"CSV in Zip File"** → "Guardar en Archivos" (En mi iPhone).
2. Abrir Archivos y comprobar que los zips están y no pesan 0 KB.
3. Solo entonces, borrar esas grabaciones en Sensor Logger.

## 9. Al volver

1. AirDrop de todos los zips al Mac de Cristina:
   - `data/raw/sensorlogger/2026-12-03/A/`
   - `data/raw/sensorlogger/2026-12-03/B/`
2. Copiar la carpeta `2026-12-03` a la carpeta compartida, para el ordenador de Hugo.
3. Rellenar [`data/sessions.csv`](../data/sessions.csv) con una fila por grabación:
   - **Columnas:** `recording_id,phone,person,date,start_local,route,round,room_detail,notes`.
   - **Ejemplo:** `R1lib_A,A,Cristina,2026-12-03,17:42,F,1,62-1 8F sala 8,lleno`.
4. Ejecutar `make check-rec F=data/raw/sensorlogger/2026-12-03` y avisar al agente.
