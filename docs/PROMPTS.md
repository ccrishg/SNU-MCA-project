# Trabajo en paralelo: reparto, contratos y prompts

> **Estado (jueves 3, 16:30):** el equipo aún no ha grabado.
> - El agente de Cristina hace ahora T1 y T3–T6 en el Mac de Cristina.
> - Cuando lleguen las grabaciones, este fichero se actualiza con el estado real: qué tasks están hechas y qué stubs siguen activos.
> - Hasta entonces, el estado vigente está en [`PROGRESS.md`](PROGRESS.md).

El detalle técnico de cada task está en [`PLAN.md`](PLAN.md), en las secciones 5 a 7.

## Reparto

Sigue los roles del paper: Hugo lleva la parte inercial y la integración de modelos; Cristina, la parte magnética y la UI.

- **Antes del reparto, en el Mac de Cristina:** el agente actual hace el paso 0, T1, T3, T4, T5 y T6.
- **Hugo:**
  - T4, T5 y T6, si no están hechas;
  - la parte de actividad de T9;
  - T10, T12, T13a, T14 y T16;
  - su parte de T19: actividad, fusión y cuantización.
- **Cristina:**
  - T7 y T8;
  - la parte de lugar de T9;
  - T11, T13b, T15, T17 y T18;
  - su parte de T19: lugar, reproducción y bandit, y app y UI.
- **Los dos:** la introducción y la discusión de T19, y T20.
- **Si el ordenador de Hugo no es un Mac Apple Silicon:** Hugo se queda con todo el Python (T4–T6, T9, T10 y T11) y Cristina con todo el Swift (T12–T16).

## Carpetas por responsable

- **Hugo:**
  - `ml/src/ctx/{shl,activity,fusion,dsp}/`
  - `ios/ContextCore/Sources/ContextCore/{DSP,Features,Fusion}/`
  - `ios/ContextTunes/{Sensing,Inference,Engine,Lab}/`
  - `results/{activity,fusion,quantization,ondevice}/`
- **Cristina:**
  - `ml/src/ctx/{io,snu,place,playback}/`
  - `ios/ContextCore/Sources/ContextCore/{Bandit,Onboarding}/`
  - `ios/ContextTunes/{App,Playback,Onboarding,UI}/`
  - `ios/Config/`, `ios/ContextTunes.xcodeproj` y `.kiro/`
  - `results/{place,playback,ui,snu}/`
- **Compartidas (avisar antes de editarlas):**
  - `Makefile`
  - `ml/pyproject.toml` y `ml/uv.lock`. Las dependencias nuevas van en un commit aparte.
  - `ContextCore/Types.swift`
  - Los esquemas de `ml/artifacts/*.json`
  - `docs/`

## Contratos

- **Modelos:** `ios/ContextTunes/Resources/Models/{activity,place}_{fp32,fp16,w8,w8a8}.mlpackage`.
  - Entrada `x` en float32: `[1,6,250]` en actividad y `[1,3,100]` en lugar.
  - Salida `logits`: `[1,5]`.
  - El orden de las clases está en `ml/artifacts/labels.json`.
- **`ml/artifacts/calibration.json`:** `{"activity": {variante: T}, "place": {variante: T}}`.
- **`ml/artifacts/fusion_params.json`:** `states`, `log_transition` (25×25), `prior_activity`, `prior_place`, `kappa`, `theta`, `k` y `hop_s`.
- **`ml/artifacts/bandit_config.json`:** `moods`, `alpha_ucb`, `lambda`, `n0`, `skip_threshold_s` (30) y `listen_fraction` (0,8).
- **`ml/artifacts/onboarding_default.json`:** `activity_mood`, `place_override` y `override_activities`.
- **Salidas intermedias:**
  - `results/place/oof_predictions.parquet` sale de T9 (Cristina) y lo usa T10.
  - `results/fusion/beliefs_S3.parquet` sale de T10 (Hugo) y lo usa T11.
- **Fixtures golden:** `ios/ContextCore/Tests/ContextCoreTests/Fixtures/{features,hmm,bandit}_*.json`.
- **`Types.swift`** (lo crea T7):
  - enums `Activity`, `Place` y `Mood`;
  - `JointState`, con índice = actividad·5 + lugar;
  - `ContextBelief`: `joint` de 25 valores y los marginales;
  - `ContextEvent`: timestamp, creencia, estado más probable, si cambia la música y la decisión de S0;
  - `FeedbackEvent`: skip, like, override o listenedThrough.

## Stubs si una dependencia aún no existe

- **Falta T8:** Hugo empieza por T12 con los golden de SHL.
- **Faltan las predicciones de lugar de T9:** T10 simula predicciones a partir de las etiquetas reales, con una matriz de confusión con ruido. Cuando lleguen las reales, se repite.
- **Faltan las creencias de T10:** T11 usa creencias one-hot suavizadas con ruido, sacadas de las etiquetas.
- **Falta T14:** T15 usa la fuente Replay y un `ContextEngine` simulado que emite `ContextEvent` desde un CSV.

## Reglas de git

- `git pull --rebase origin main` antes de cada task.
- Ramas `hugo/<task>` y `cristina/<task>`.
- Merge a `main` solo con `make test` y `swift test` en verde.
- Nunca force-push a `main`.
- Cada artefacto lo sube solo su responsable.
- Una línea en `docs/PROGRESS.md` por cada task terminada.

## Prompt para el agente de Hugo

```
Eres el agente de Hugo en el repo SNU-MCA-project (app iOS de música según contexto).
1. Lee docs/PLAN.md entero, sobre todo las secciones 5 (diseño), 6 (entorno) y 8 (contratos), y docs/PROGRESS.md para saber qué está hecho.
2. Prepara el entorno: git pull --rebase origin main; make setup; copia data/raw desde la carpeta compartida y ejecuta make check-data.
3. Tus tareas, en orden y saltando las que ya estén hechas: T4, T5, T6, T9 (parte de actividad en iPhone), T10, T12, T13a, T14 y T16. En T19 escribes las secciones de actividad, fusión y cuantización.
4. Reglas: trabaja en ramas hugo/<task>. Cada task termina con tests en verde, merge a main, push y una línea en docs/PROGRESS.md. Edita solo tus carpetas (sección 8). Si necesitas cambiar un contrato o tocar carpetas de Cristina, para y pregúntame. No edites ios/ContextTunes.xcodeproj.
5. Si una dependencia de Cristina aún no existe, usa el stub de la sección 8 y sigue.
6. Si un paso necesita Xcode en modo gráfico o el iPhone, dame instrucciones exactas y espera.
```

## Prompt para el agente de Cristina

```
Eres el agente de Cristina en el repo SNU-MCA-project (app iOS de música según contexto).
1. Lee docs/PLAN.md entero, sobre todo las secciones 2 (datos), 5 (diseño), 6 (entorno) y 8 (contratos), y docs/PROGRESS.md para saber qué está hecho.
2. Prepara el entorno: git pull --rebase origin main; make setup; make check-data.
3. Tus tareas, en orden y saltando las que ya estén hechas: T7, T8, T9 (parte de lugar), T11, T13b, T15, T17 y T18. En T19 escribes las secciones de lugar, reproducción y bandit, y app y UI.
4. Reglas: trabaja en ramas cristina/<task>. Cada task termina con tests en verde, merge a main, push y una línea en docs/PROGRESS.md. Edita solo tus carpetas (sección 8). Si necesitas cambiar un contrato o tocar carpetas de Hugo, para y pregúntame.
5. Si una dependencia de Hugo aún no existe, usa el stub de la sección 8 y sigue.
6. En T18, carga el skill swiftui-unslop y aplica el brief de .kiro/steering/design-brief.md. Si el brief está vacío, pídemelo antes de empezar.
7. Si un paso necesita Xcode en modo gráfico o el iPhone, dame instrucciones exactas y espera.
```

## Prompt final (cualquiera de los dos)

```
Lee docs/PLAN.md (T19 y T20) y docs/PROGRESS.md. Junta las dos mitades del informe en paper/final/ con la extensión que te diga, regenera las tablas con make tables y ejecuta la checklist de T20 en docs/ACCEPTANCE.md, enlazando una prueba para cada punto. Cuando necesites el paseo real o los iPhone, dame instrucciones exactas y espera.
```
