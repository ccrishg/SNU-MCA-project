# Registro de progreso

Una línea por task terminada, con los tests en verde. Formato:

`- AAAA-MM-DD HH:MM | Tn | responsable | qué quedó hecho | cómo comprobarlo`

Si se cambia algo del plan, se apunta en "Desviaciones del plan", con el motivo.

## Tasks

- 2026-12-03 16:33 | paso 0 | agente (Cristina) | plan, protocolo de datos, prompts y cabecera de `data/sessions.csv` en `docs/` | `docs/PLAN.md`
- 2026-12-04 00:00 | T1 | agente (Cristina) | entorno mínimo (`ml/`, uv, Python 3.11) y validador `make check-rec`; las 10 grabaciones del equipo pasan (100 Hz, Standardise desactivado, `Magnetometer.csv` es el calibrado) | `make test` y `make check-rec F=data`

## Desviaciones del plan

- **Fecha de las grabaciones:** pasan al jueves 3 de diciembre, que es hoy. La carpeta de datos se llama `data/raw/sensorlogger/2026-12-03/`.
- **Formato de SHL:** se guarda como ventanas de 5 s ya remuestreadas (`data/interim/shl/`) en lugar de un parquet continuo. SHL no trae timestamps y sus filas ya son ventanas. Las dos fuentes usan la misma función de features.
- **Grabaciones reales del 3/12** (17:37–18:21 KST). Los nombres de Sensor Logger y la columna `start_local` de `data/sessions.csv` van en **UTC**: 08:37 UTC son las 17:37 KST.
  - Hay 10 zips en `data/*.zip`, 5 por móvil: una visita por lugar y por móvil.
    - `lecture` (SNU Commons): sentado con el móvil en la mesa, 6 min, y andando con el móvil en la mano, 2 min.
    - `cafeteria`, `parking` y `library` (7.ª planta): 6 min cada uno.
  - Sin anotaciones (`Annotation.csv` vacío): las etiquetas salen del nombre del fichero y de `data/sessions.csv`.
  - No hay grabaciones de `other`, bus, `CAL` ni segunda ronda.
  - El iPhone B es un iPhone 17 con **iOS 26.6.1**, no iOS 27. El A es el iPhone 17 Pro con iOS 27.2.1.
- 2026-12-04 00:10 | T3 | agent (Cristina) | full env (torch 2.7.0, coremltools 9.0) + PyTorch->Core ML smoke (`make smoke`, 4 variants), Makefile targets, data manifest (`make manifest`/`check-data`), docs/SETUP.md, .gitignore for iOS-only; `make shl` downloading SHL Hand in background | `make test` (9 passed), `make smoke` OK
- 2026-12-04 00:30 | T1/T3 review fixes | agent (Cristina) | semantic_reviewer (verdict fix-first) found a false "calibrated = Magnetometer.csv" verdict on recordings without rotation; now the calibrated-file check gates on the same in-place-rotation mask as the invariance check and stays silent otherwise; added a no-rotation regression test, w8/w8a8-vs-PyTorch parity assertions, and excluded data/raw/shl from recording discovery | `make test` (10 passed), `make check-rec F=data` (10 OK)
- 2026-12-04 00:55 | T8 | agent (Cristina) | SNU ingestion (`make ingest`): 10 recordings -> common convention (a=-(Accel+Gravity), down from gravity), 50 Hz grid, yaw-invariant place features (B_v,B_h,|B|) at 10 Hz, 5 s trim, 1160 place windows [3x100] over 4 classes (no `other`), per-recording timeline PNGs + sessions_summary.csv in results/snu/. Labels from sessions.csv room_detail (no annotations in the data). | `make ingest`, `make test` (15 passed)
- 2026-12-04 01:15 | CAL + i18n | agent (Cristina) | validated CAL_home_A (in-place rotation; MagSafe case left on): yaw-invariant fingerprint stays ~5 µT while device axes swing ~22 µT, and calibrated vs uncalibrated check confirms Magnetometer.csv is calibrated; added CAL to sessions.csv and excluded CAL/PILOT from place ingestion; accepted the hook's Spanish->English translation of comments/docstrings/messages (no logic change) | `make check-rec F=data/raw/sensorlogger/2026-12-03/A`, `make test` (15 passed)
- 2026-12-04 01:35 | T8 review fixes | agent (Cristina) | semantic_reviewer (fix-first: logic correct, verified on real data) -> corrected docstring (writes .npz not .parquet) and documented data limits (one visit/place, no `other`, lecture imbalance, no annotations); added visit_id to the place windows, a calibration figure from CAL_home_A (fingerprint flat while turning), deterministic find_zip | `make ingest`, `make test` (15 passed)
- 2026-12-04 01:55 | T7 (core) | agent (Cristina) | ContextCore Swift package (swift-tools 6.2, iOS26/macOS26) with the section-8 contract types (Activity/Place/Mood enums matching labels.py order, JointState index=act*5+place, ContextBelief marginals, ContextEvent, FeedbackEvent); signing xcconfig templates (Base + Signing.example), ios/README with the manual Xcode steps; gitignore for SPM .build. The SwiftUI app target itself is created in Xcode by Cristina (still pending). | `cd ios/ContextCore && swift test` (5 passed), `make test` (15 passed)
- 2026-12-04 02:00 | T12 | agent (Cristina) | Swift feature extraction in ContextCore (DSP/Resample, DSP/Vector3, Features): linear resample + activity features (|a|,a_v,a_h,|w|,w_v,w_h) + yaw-invariant magnetic (B_v,B_h,|B|). Python source of truth ctx/features.py + ctx/fixtures.py (`make fixtures`); Swift FeaturesTests assert parity with the golden fixtures within 1e-4 | `make test` (19 passed), `cd ios/ContextCore && swift test` (14 passed)
- 2026-12-04 02:00 | T13a | sub-agent (general-task-execution) | Swift HMM forward step in ContextCore/Fusion (FusionParams Codable to the section-8 JSON, FusionCalibration for temperatures, ContextHMM with log-space forward + change gate). Reviewed by me: reduces to S0 per-window, belief sums to 1, gate fires after k hops. Real fusion_params.json comes from T10. | `cd ios/ContextCore && swift test` (14 passed)
