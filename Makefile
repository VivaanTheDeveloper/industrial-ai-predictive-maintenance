# One command per stage. Recipes are plain `uv run` calls so they work in cmd, PowerShell and bash.
# Pipeline targets (data, features, train, evaluate) are added in the milestone that builds them.
.PHONY: help setup lint format test

help:
	@echo Targets: setup, lint, format, test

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
