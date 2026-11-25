#!/usr/bin/env bash
# Base-model API-Bank and BFCL (they failed in tier1.sh for missing benchmark files). Waits for
# tier1.sh so evals never share the GPU with training or another eval.
cd /workspace/ministral-toolrl
. scripts/runpod_env.sh
export GPU_USD_PER_HOUR=2.19 LOGGER=both
until grep -q "TIER1 done" /workspace/tier1.log; do sleep 20; done
M=mistralai/Ministral-3-3B-Instruct-2512-BF16
C=(--config configs/base.yaml --model-id $M --run-name base_seed0)
echo "BASE start $(date -u +%FT%TZ)"
uv run python -m src.eval.apibank "${C[@]}" --backend vllm --max-new-tokens 512 > results/tier1_logs/eval_base_apibank.log 2>&1
echo "BASE apibank exit $? $(date -u +%FT%TZ)"
uv run python -m src.eval.bfcl "${C[@]}" --server vllm --max-error-rate 0.01 > results/tier1_logs/eval_base_bfcl.log 2>&1
echo "BASE bfcl exit $? $(date -u +%FT%TZ)"
echo "BASE done $(date -u +%FT%TZ)"
