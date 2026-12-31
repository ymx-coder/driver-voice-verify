.PHONY: install lint test check data public-data train eval all serve docker-up docker-down

PYTHON ?= python
DATA_DIR ?= data/synthetic
OUTPUT_DIR ?= reports/run-$(shell $(PYTHON) -c "from datetime import datetime, timezone; print(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))")

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check src tests scripts checks

test:
	pytest -q

check: lint test

data:
	$(PYTHON) scripts/generate_dataset.py --output-dir "$(DATA_DIR)"

public-data:
	$(PYTHON) scripts/fetch_public_audio.py

train:
	$(PYTHON) scripts/train_models.py --filter-only

eval:
	$(PYTHON) scripts/run_eval.py --require-pretrained --threshold-mode calibrated --save-calibration --output-dir "$(OUTPUT_DIR)"

all:
	$(PYTHON) scripts/fetch_public_audio.py
	$(PYTHON) scripts/train_models.py --filter-only
	$(PYTHON) scripts/run_eval.py --require-pretrained --threshold-mode calibrated --save-calibration --output-dir "$(OUTPUT_DIR)"

serve:
	uvicorn driver_voice_verify.api.app:app --app-dir src --host 127.0.0.1 --port 8090 --reload

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
