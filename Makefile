.PHONY: eval-smoke overlap setup test lint dry-run check-keys data reward-check

setup:
	uv sync
	uv sync --project envs/bfcl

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

overlap:
	uv run python -m src.data.overlap

eval-smoke:
	EVAL_CONFIG=configs/dev_tiny.yaml EVAL_BACKEND=transformers BFCL_SERVER=fake EVAL_LIMIT=20 \
	MAX_NEW_TOKENS=48 bash scripts/eval_all.sh Qwen/Qwen2.5-0.5B-Instruct dev_tiny_evalcheck
