# ContextTunes: comandos del proyecto. Todo el Python corre en ml/.venv (uv, Python 3.11).
# Cada objetivo pendiente indica su task y responsable (docs/PLAN.md, secciones 7 y 8).
# Sin uv: make <objetivo> PY=ml/.venv/bin/python  (ver docs/SETUP.md)

UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
ML := ml
PY ?= $(UV) run --project $(ML) --locked python
F ?= data
ARGS ?=

.PHONY: help setup lock requirements test smoke check-rec manifest check-data \
        shl ingest activity place fusion bandit export export-activity export-place fixtures tables report

define pending
	@echo "Pendiente: $(1). Ver docs/PLAN.md y docs/PROGRESS.md."; exit 1
endef

help:
	@echo "make setup                crea ml/.venv con las versiones fijadas en ml/uv.lock"
	@echo "make test                 tests de Python (los de Core ML solo en macOS)"
	@echo "make smoke                prueba de humo PyTorch -> Core ML (fp32, fp16, w8, w8a8)"
	@echo "make check-rec F=<ruta>   valida grabaciones de Sensor Logger (zip o carpeta; por defecto data/)"
	@echo "make manifest             escribe data/manifest.csv con los sha256 de las grabaciones"
	@echo "make check-data           comprueba que data/ coincide con data/manifest.csv"
	@echo "make shl | ingest | activity | place | fusion | bandit | export | fixtures | tables | report"

setup:
	$(UV) sync --project $(ML) --locked

lock:
	$(UV) lock --project $(ML)

requirements:
	$(UV) export --project $(ML) --format requirements-txt --no-hashes --no-emit-project -o $(ML)/requirements.txt

test:
	$(PY) -m pytest $(ML)/tests

smoke:
	$(PY) -m ctx.smoke

check-rec:
	$(PY) -m ctx.io.check_rec $(F)

manifest:
	$(PY) -m ctx.manifest write

check-data:
	$(PY) -m ctx.manifest check

shl:  # T4 (Hugo): descarga Acc, Gyr y Label de SHL a data/raw/shl/
	$(PY) -m ctx.shl.download $(ARGS)

ingest:  # T8 (Cristina)
	$(call pending,T8 ingesta de la SNU - Cristina)

activity:  # T5 (Hugo)
	$(call pending,T5 CNN de actividad - Hugo)

place:  # T9 (Cristina)
	$(call pending,T9 CNN de lugar - Cristina)

fusion:  # T10 (Hugo)
	$(call pending,T10 fusión HMM - Hugo)

bandit:  # T11 (Cristina)
	$(call pending,T11 bandit y simulador - Cristina)

export: export-activity export-place

export-activity:  # T6 (Hugo)
	$(call pending,T6 Core ML del modelo de actividad - Hugo)

export-place:  # T9 (Cristina)
	$(call pending,T9 Core ML del modelo de lugar - Cristina)

fixtures:  # T5/T10 (Hugo) y T11 (Cristina): fixtures golden para Swift
	$(call pending,fixtures golden - T5 T10 T11)

tables:  # T16 (Hugo)
	$(call pending,T16 tablas de cuantización - Hugo)

report:  # T19 (los dos)
	$(call pending,T19 informe - los dos)
