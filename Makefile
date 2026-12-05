# ContextTunes: project commands. All Python runs in ml/.venv (uv, Python 3.11).
# Each pending target lists its task and owner (docs/PLAN.md, sections 7 and 8).
# Without uv: make <target> PY=ml/.venv/bin/python  (see docs/SETUP.md)

UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
ML := ml
PY ?= $(UV) run --project $(ML) --locked python
F ?= data
ARGS ?=

.PHONY: help setup lock requirements test smoke check-rec manifest check-data \
        shl ingest activity place fusion bandit export export-activity export-place fixtures tables report walk

define pending
	@echo "Pending: $(1). See docs/PLAN.md and docs/PROGRESS.md."; exit 1
endef

help:
	@echo "make setup                create ml/.venv with the versions pinned in ml/uv.lock"
	@echo "make test                 Python tests (the Core ML ones only on macOS)"
	@echo "make smoke                smoke test PyTorch -> Core ML (fp32, fp16, w8, w8a8)"
	@echo "make check-rec F=<path>   validate Sensor Logger recordings (zip or folder; default data/)"
	@echo "make manifest             write data/manifest.csv with the sha256 of the recordings"
	@echo "make check-data           verify that data/ matches data/manifest.csv"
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

shl:  # T4 (Hugo): download SHL (Acc, Gyr, Label) if missing, then ingest to data/interim/shl/
	$(PY) -m ctx.shl.download $(ARGS)
	$(PY) -m ctx.shl.ingest $(ARGS)

ingest:  # T8 (Cristina): ingestion and labeling of the SNU recordings
	$(PY) -m ctx.snu.ingest $(ARGS)

activity:  # T5 (Hugo): train/evaluate the activity 1D-CNN on SHL
	$(PY) -m ctx.activity.train $(ARGS)

place:  # T9 (Cristina): train/evaluate the place 1D-CNN on the SNU magnetic fingerprint
	$(PY) -m ctx.place.train $(ARGS)

fusion:  # T10 (Hugo): learn the HMM params, evaluate S0-S3, export fusion_params.json + results/fusion
	$(PY) -m ctx.fusion.run $(ARGS)

bandit:  # T11 (Cristina): LinUCB + user simulator, exports artifacts and the regret figure
	$(PY) -m ctx.playback.simulate $(ARGS)
	$(PY) -m ctx.playback.fixtures

export: export-activity export-place

export-activity:  # T6 (Hugo): Core ML variants (fp32/fp16/w8/w8a8) of the activity model
	$(PY) -m ctx.activity.export $(ARGS)

export-place:  # T9 (Cristina): Core ML variants (fp32/fp16/w8/w8a8) of the place model
	$(PY) -m ctx.place.export $(ARGS)

fixtures:  # golden fixtures for the Swift parity tests (features now; HMM/bandit added by T10/T11)
	$(PY) -m ctx.fixtures

walk:  # T20: live metrics of the acceptance walk from the app's session CSVs (default: all in results/ondevice/; or S=<csv>)
	$(PY) -m ctx.ondevice.walk $(or $(S),$(wildcard results/ondevice/session_*.csv))

tables:  # LaTeX result tables from results/ into paper/final/tables/ (on-device latency added by T16)
	$(PY) -m ctx.report_tables

report: tables  # T19 (both): regenerate tables, then compile paper/final if latexmk is present
	@if command -v latexmk >/dev/null 2>&1; then \
		cd paper/final && latexmk -pdf report.tex; \
	else \
		echo "latexmk not installed. Tables regenerated in paper/final/tables/."; \
		echo "Compile paper/final/report.tex on Overleaf (acmart, pdfLaTeX), or install MacTeX/BasicTeX."; \
	fi
