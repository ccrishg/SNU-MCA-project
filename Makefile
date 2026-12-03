# ContextTunes: comandos del proyecto. Todo el Python corre en ml/.venv (uv, Python 3.11).
# Uso: make setup | make test | make check-rec F=<zip|carpeta>

UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
ML := ml
RUN := $(UV) run --project $(ML) --locked
F ?= data/raw/sensorlogger

.PHONY: help setup lock test check-rec

help:
	@echo "make setup               crea ml/.venv con las versiones fijadas en ml/uv.lock"
	@echo "make test                ejecuta los tests de Python"
	@echo "make check-rec F=<ruta>  valida grabaciones de Sensor Logger (zip o carpeta)"

setup:
	$(UV) sync --project $(ML) --locked

lock:
	$(UV) lock --project $(ML)

test:
	$(RUN) pytest $(ML)/tests

check-rec:
	$(RUN) python -m ctx.io.check_rec $(F)
