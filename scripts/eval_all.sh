#!/usr/bin/env bash
# Run every evaluation for one model (optionally with a LoRA adapter).
#
# Usage: bash scripts/eval_all.sh <model_id> [adapter_path] <run_name>
#
# Environment (all optional):
#   EVAL_CONFIG   config file (default configs/base.yaml; configs/dev_tiny.yaml on the Mac)
#   EVAL_BACKEND  vllm (GPU, default) or transformers (Mac)
#   BFCL_SERVER   vllm (GPU, default), fake (Mac wiring test) or none (already running)
#   EVAL_LIMIT    run only the first N items of each eval (smoke tests)
#   MAX_NEW_TOKENS generation limit (default 512)
#   BFCL_MAX_ERROR_RATE share of BFCL requests allowed to fail (default 0)
#
# Writes results/<run_name>/{local_val,apibank,bfcl}.json plus prediction files.
set -euo pipefail

if [ "$#" -eq 2 ]; then
  MODEL_ID="$1"; ADAPTER=""; RUN_NAME="$2"
elif [ "$#" -eq 3 ]; then
  MODEL_ID="$1"; ADAPTER="$2"; RUN_NAME="$3"
else
  echo "usage: $0 <model_id> [adapter_path] <run_name>" >&2
  exit 2
fi

# Resolve a relative adapter path against the caller's directory before changing directory.
if [ -n "$ADAPTER" ] && [ -e "$ADAPTER" ]; then
  ADAPTER="$(cd "$(dirname "$ADAPTER")" && pwd)/$(basename "$ADAPTER")"
fi
cd "$(dirname "$0")/.."
CONFIG="${EVAL_CONFIG:-configs/base.yaml}"
BACKEND="${EVAL_BACKEND:-vllm}"
SERVER="${BFCL_SERVER:-vllm}"
MAX_NEW="${MAX_NEW_TOKENS:-512}"

COMMON=(--config "$CONFIG" --model-id "$MODEL_ID" --run-name "$RUN_NAME")
if [ -n "$ADAPTER" ]; then
  COMMON+=(--adapter "$ADAPTER")
fi
LIMIT=()
if [ -n "${EVAL_LIMIT:-}" ]; then
  LIMIT=(--limit "$EVAL_LIMIT")
fi

echo "== local val ($BACKEND)"
uv run python -m src.eval.local "${COMMON[@]}" --backend "$BACKEND" --max-new-tokens "$MAX_NEW" ${LIMIT[@]+"${LIMIT[@]}"}

echo "== API-Bank ($BACKEND)"
uv run python -m src.eval.apibank "${COMMON[@]}" --backend "$BACKEND" --max-new-tokens "$MAX_NEW" ${LIMIT[@]+"${LIMIT[@]}"}

echo "== BFCL single-turn (server: $SERVER)"
uv run python -m src.eval.bfcl "${COMMON[@]}" --server "$SERVER" --max-error-rate "${BFCL_MAX_ERROR_RATE:-0}" ${LIMIT[@]+"${LIMIT[@]}"}

echo "done: results/$RUN_NAME/"
