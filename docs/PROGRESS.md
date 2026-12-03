# Registro de progreso

Una línea por task terminada, con los tests en verde. Formato:

`- AAAA-MM-DD HH:MM | Tn | responsable | qué quedó hecho | cómo comprobarlo`

Si se cambia algo del plan, se apunta en "Desviaciones del plan", con el motivo.

## Tasks

- 2026-12-03 16:40 | paso 0 | agente (Cristina) | plan, protocolo de datos, prompts y cabecera de `data/sessions.csv` en `docs/` | `docs/PLAN.md`

## Desviaciones del plan

- **Fecha de las grabaciones:** pasan al jueves 3 de diciembre, que es hoy. La carpeta de datos se llama `data/raw/sensorlogger/2026-12-03/`.
- **Formato de SHL:** se guarda como ventanas de 5 s ya remuestreadas (`data/interim/shl/`) en lugar de un parquet continuo. SHL no trae timestamps y sus filas ya son ventanas. Las dos fuentes usan la misma función de features.
