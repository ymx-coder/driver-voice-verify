.PHONY: install lint test data public-data train eval serve docker-up docker-down

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check src tests scripts

test:
	pytest -q

data:
	$(PYTHON) scripts/generate_dataset.py

public-data:
	$(PYTHON) scripts/fetch_public_audio.py

train:
	$(PYTHON) scripts/train_models.py --filter-only

eval:
	$(PYTHON) scripts/run_eval.py --require-pretrained --threshold-mode calibrated --save-calibration --output-dir reports/public-audio-onnx-eval

all:
	$(PYTHON) scripts/fetch_public_audio.py
	$(PYTHON) scripts/train_models.py --filter-only
	$(PYTHON) scripts/run_eval.py --require-pretrained --threshold-mode calibrated --save-calibration --output-dir reports/public-audio-onnx-eval

serve:
	uvicorn driver_voice_verify.api.app:app --app-dir src --host 127.0.0.1 --port 8090 --reload

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
