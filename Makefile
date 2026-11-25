.PHONY: setup test lint dry-run check-keys data reward-check

setup:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

dry-run:
	@echo "dry-run is filled in Phase 05"

check-keys:
	uv run python -m src.common.config --check-keys

data:
	uv run python -m src.data.download
	uv run python -m src.data.convert
	uv run python -m src.data.split
	uv run python scripts/render_examples.py
	uv run python scripts/check_render.py

reward-check:
	uv run python scripts/score_examples.py
