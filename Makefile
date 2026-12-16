.PHONY: install data train gate serve drift test lint docker clean

PY ?= python
export MLFLOW_DISABLE_TELEMETRY=true

install:
	$(PY) -m pip install -e ".[dev]"

data:
	churnops generate --out data/train.parquet
	churnops generate --out data/live_ok.parquet --n 3000 --seed 99 --start 2026-01 --months 1
	churnops generate --out data/live_drift.parquet --n 3000 --seed 98 --start 2026-01 --months 1 --drift

train:
	churnops train --data data/train.parquet --trials 30 --output-version .last_version

gate:
	churnops gate --candidate $$(cat .last_version) --data data/train.parquet --promote

serve:
	churnops serve --registry registry --port 8080

drift:
	churnops monitor --data data/live_ok.parquet
	-churnops monitor --data data/live_drift.parquet --report drift.json

test:
	pytest -q

lint:
	ruff check src tests scripts && ruff format --check src tests scripts

docker:
	churnops export --ref champion --out build/model
	docker build -t churnops:local .
	docker run --rm -p 8080:8080 churnops:local

clean:
	rm -rf data registry build mlflow.db mlruns .last_version drift.json gate.json
