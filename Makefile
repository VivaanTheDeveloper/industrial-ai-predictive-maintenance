# One command per stage. Recipes are plain `uv run` calls so they work in cmd, PowerShell and bash.
.PHONY: help setup lint format test data manifest dsp-figure eda features shortcuts cv cv-cnn tune freeze rehearse evaluate compare train alerts latency serve demo-data dashboard docker-up docker-test

help:
	@echo Targets: setup, lint, format, test, data, manifest, dsp-figure, eda, features, shortcuts, cv, cv-cnn, tune, freeze, rehearse, evaluate, compare, train, alerts, latency, serve, demo-data, dashboard, docker-up, docker-test

setup:
	uv sync --locked --all-extras

lint:
	uv run --locked --all-extras ruff check .
	uv run --locked --all-extras ruff format --check .

format:
	uv run --locked --all-extras ruff check --fix .
	uv run --locked --all-extras ruff format .

test:
	uv run --locked --all-extras pytest --cov=pdm --cov-report=term-missing

# Download the recordings and check them against data/manifest.csv.
data:
	uv run --locked --all-extras python -m pdm.data fetch

# Recreate data/manifest.csv from the official CWRU tables. Rarely needed.
manifest:
	uv run --locked --all-extras python -m pdm.data build

# Reproduce the original MATLAB figures and numbers in results/.
dsp-figure:
	uv run --locked --all-extras python -m pdm.dsp_figure

# Re-run the exploration notebook in place. Needs the data from `make data`.
eda:
	uv run --locked --all-extras jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# Build data/processed/features.csv from the recordings.
features:
	uv run --locked --all-extras python -m pdm.features.build

# Check that sampling rate, offsets and other recording details cannot give away the label.
shortcuts:
	uv run --locked --all-extras python -m pdm.shortcuts

# Cross-validate the feature-table models on the training loads. Writes results/cv/.
cv:
	uv run --locked --all-extras python -m pdm.models.cross_validate

# Cross-validate the CNN on the same splits, with three seeds. Run `make cv` first. Slow.
cv-cnn:
	uv run --locked --all-extras python -m pdm.models.cross_validate_cnn

# Tune every model on the training loads. Takes hours, but continues where it stopped.
tune:
	uv run --locked --all-extras python -m pdm.models.tune

# Choose the final model from the tuning results and write configs/final_models.json.
freeze:
	uv run --locked --all-extras python -m pdm.models.freeze

# Run the final test code with 2 HP as a stand-in, so 3 HP stays unused.
rehearse:
	uv run --locked --all-extras python -m pdm.models.final_test --rehearse

# The one-time test on 3 HP. Refuses to run twice.
evaluate:
	uv run --locked --all-extras python -m pdm.models.final_test --use-test-set

# Put all models side by side in results/comparison.md. Only reads existing results.
compare:
	uv run --locked --all-extras python -m pdm.models.compare

# Train the frozen models on 0-2 HP and save them in models/. Run after `make evaluate`.
train:
	uv run --locked --all-extras python -m pdm.models.train

# Measure alert delay and false alarms: first where settings were chosen, then on 3 HP.
alerts:
	uv run --locked --all-extras python -m pdm.alert_study
	uv run --locked --all-extras python -m pdm.alert_study --test

# Time one window in-process and through the API. Writes results/latency.json.
latency:
	uv run --locked --all-extras python -m pdm.benchmark

# Start the API at http://127.0.0.1:8000 (interactive docs at /docs).
serve:
	uv run --locked --all-extras uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log

# Cut short sample signals from the downloaded recordings into data/demo/. Never committed.
demo-data:
	uv run --locked --all-extras python -m pdm.demo

# Start the dashboard at http://localhost:8501. Needs `make demo-data`, and `make serve` running.
dashboard:
	uv run --locked --all-extras python -m streamlit run dashboard/app.py

# Build and start the API and dashboard in Docker, and wait until both are healthy.
docker-up:
	docker compose up --build --detach --wait

# Check a running API and dashboard, in Docker or not.
docker-test:
	uv run --locked --all-extras python docker/smoke_test.py
