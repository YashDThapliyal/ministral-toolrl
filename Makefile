.PHONY: setup test lint dry-run check-keys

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
