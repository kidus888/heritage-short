# Heritage Short pipeline. Requires uv (https://docs.astral.sh/uv/), which also fetches Python 3.11.
PYTHON_VERSION := 3.11
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: help install lock smoke smoke-gpu validate draft narration radio keyframes shots shots-wan music assemble costs film

# Stages share storyboard.json and outputs/, and `film` lists them without dependencies between
# them, so `make -j` would run assemble alongside narration. Always run one target at a time.
.NOTPARALLEL:

help:
	@echo "make install    create $(VENV) with Python $(PYTHON_VERSION) and the pinned requirements"
	@echo "make lock       re-pin requirements.txt from requirements.in"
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
	@echo "make costs      rebuild the tables in COSTS.md from runs.jsonl (no model calls)"
	@echo "make film       validate -> narration -> keyframes -> shots -> music -> assemble"

$(PY):
	uv venv --python $(PYTHON_VERSION) $(VENV)

$(VENV)/.installed: requirements.txt | $(PY)
	uv pip sync --python $(PY) requirements.txt
	@touch $@

install: $(VENV)/.installed

lock:
	uv pip compile --python-version $(PYTHON_VERSION) requirements.in -o requirements.txt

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

costs: install
	$(PY) -m pipeline.costs

# The whole pipeline. Every stage is cached, so a rerun after one edit redoes only what changed.
film: validate narration keyframes shots music assemble
