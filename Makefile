# Development commands (Linux/macOS/CI). On Windows without make, run the `uv run ...` lines directly.
.PHONY: install lint format typecheck test test-fast smoke reproduce-smoke reproduce-docs all

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

typecheck:
	uv run mypy

test:
	uv run pytest -n auto -m "not gpu and not network"

test-fast:
	uv run pytest -n auto -m "not slow and not gpu and not network"

smoke:
	uv run csia core train-tiny --config configs/core/tiny_lm_smoke.yaml
	uv run csia entigraph run --config configs/entigraph/quality_smoke.yaml
	uv run csia s1 run --config configs/s1/s1k_smoke.yaml
	uv run csia sbp run --config configs/sbp/scale200b_smoke.yaml
	uv run csia researcher search --env toy --config configs/researcher/toy_smoke.yaml

# Phase 6: every thesis table/figure at smoke scale -> reports/smoke/, then reports/dev_results.md.
reproduce-smoke:
	uv run csia reproduce run --all --scale smoke
	uv run csia reproduce report --preface reports/preface.md

reproduce-docs:
	uv run csia reproduce docs

all: lint typecheck test smoke
