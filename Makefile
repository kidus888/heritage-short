# Heritage Short pipeline. Requires uv (https://docs.astral.sh/uv/), which also fetches Python 3.11.
PYTHON_VERSION := 3.11
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: help install install-dev lock test lint typecheck check doctor verify privacy hooks smoke smoke-gpu validate draft narration radio keyframes shots shots-wan music assemble costs film

# Stages share storyboard.json and outputs/, and `film` lists them without dependencies between
# them, so `make -j` would run assemble alongside narration. Always run one target at a time.
.NOTPARALLEL:

help:
	@echo "make install    create $(VENV) with Python $(PYTHON_VERSION) and the pinned requirements"
	@echo "make install-dev  install, plus the test and lint tools in requirements-dev.txt"
	@echo "make lock       re-pin requirements.txt and requirements-dev.txt from the .in files"
	@echo "make test       run the tests (offline: no keys, no model calls, nothing written)"
	@echo "make lint       ruff check"
	@echo "make typecheck  mypy, strict, on pipeline/ and tests/"
	@echo "make check      validate, lint, typecheck, privacy and test: what CI runs before the film"
	@echo "make doctor     check FFmpeg (filters, encoders), the font and Python before anything slow runs"
	@echo "make privacy    check every tracked file for .env values and the terms in .private-terms"
	@echo "make hooks      turn on the pre-commit check (the same check, on what each commit adds)"
	@echo "make smoke      one logged call each to Gemini text, Gemini TTS and Cloudflare FLUX"
	@echo "make smoke-gpu  one tiny Kaggle GPU job: which GPU, bf16, disk, Hugging Face access"
	@echo "make draft      story/notes.md -> storyboard.json (never overwrites an existing one)"
	@echo "make validate   check storyboard.json against schema/storyboard.schema.json"
	@echo "make narration  one Amharic WAV per shot; sets each shot's duration_s"
	@echo "make radio      narration over placeholder music on black (outputs/radio/)"
	@echo "make keyframes  character references, one keyframe per shot, and a contact sheet"
	@echo "make shots      one clip per shot: Ken Burns, or the Wan clip where one exists"
	@echo "make shots-wan  run Wan 2.2 on Kaggle for the shots in models.shots.params.wan_shots"
	@echo "make music      ACE-Step 1.5 score candidates on Kaggle (pick one: models.music.params.chosen)"
	@echo "make assemble   cut, mix, subtitles, -14 LUFS, end card; 16:9 and 9:16 in outputs/assemble/"
	@echo "make verify    check the films against the brief: length, size, codecs, -14 LUFS, true peak"
	@echo "make costs      rebuild the tables in COSTS.md from runs.jsonl (no model calls)"
	@echo "make film       doctor -> validate -> narration -> keyframes -> shots -> music -> assemble -> verify"

$(PY):
	uv venv --python $(PYTHON_VERSION) $(VENV)

$(VENV)/.installed: requirements.txt | $(PY)
	uv pip sync --python $(PY) requirements.txt
	@touch $@

install: $(VENV)/.installed

# Also stamps .installed, so a later `make install` does not sync the dev tools away.
$(VENV)/.installed-dev: requirements.txt requirements-dev.txt | $(PY)
	uv pip sync --python $(PY) requirements.txt requirements-dev.txt
	@touch $@ $(VENV)/.installed

install-dev: $(VENV)/.installed-dev

lock:
	uv pip compile --python-version $(PYTHON_VERSION) requirements.in -o requirements.txt
	uv pip compile --python-version $(PYTHON_VERSION) -c requirements.txt requirements-dev.in -o requirements-dev.txt

test: install-dev
	$(PY) -m pytest

lint: install-dev
	$(PY) -m ruff check .

typecheck: install-dev
	$(PY) -m mypy

check: install-dev validate lint typecheck privacy test

doctor: install
	$(PY) -m pipeline.doctor

privacy: install
	$(PY) -m pipeline.privacy_check

hooks:
	git config core.hooksPath .githooks
	@echo "pre-commit check on: commits that add an .env value or a private term are blocked"

smoke: install
	$(PY) -m pipeline.smoke_test

smoke-gpu: install
	$(PY) -m pipeline.smoke_gpu

draft: install
	$(PY) -m pipeline.script draft

validate: install
	$(PY) -m pipeline.validate

narration: install
	$(PY) -m pipeline.narration

radio: narration
	$(PY) -m pipeline.radio

keyframes: install
	$(PY) -m pipeline.keyframes

shots: install
	$(PY) -m pipeline.shots

shots-wan: install
	$(PY) -m pipeline.shots wan

music: install
	$(PY) -m pipeline.music

assemble: install
	$(PY) -m pipeline.assemble

verify: install
	$(PY) -m pipeline.verify

costs: install
	$(PY) -m pipeline.costs

# The whole pipeline. Every stage is cached, so a rerun after one edit redoes only what changed.
film: doctor validate narration keyframes shots music assemble verify
