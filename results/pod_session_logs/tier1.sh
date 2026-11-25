#!/usr/bin/env bash
# Tier 1: base eval, GRPO seed 0, GRPO eval. Each step runs even if an earlier eval fails.
cd /workspace/ministral-toolrl
. scripts/runpod_env.sh
export GPU_USD_PER_HOUR=2.19 LOGGER=both BFCL_MAX_ERROR_RATE=0.01
M=mistralai/Ministral-3-3B-Instruct-2512-BF16
mkdir -p results/tier1_logs
echo "TIER1 start $(date -u +%FT%TZ)"
bash scripts/eval_all.sh $M base_seed0 > results/tier1_logs/eval_base.log 2>&1
echo "TIER1 base_eval exit $? $(date -u +%FT%TZ)"
uv run python -m src.train.grpo --config configs/grpo.yaml --seed 0 > results/tier1_logs/train_grpo.log 2>&1
t=$?; echo "TIER1 grpo_train exit $t $(date -u +%FT%TZ)"
if [ $t -eq 0 ]; then
  bash scripts/eval_all.sh $M results/grpo_seed0/adapter grpo_seed0 > results/tier1_logs/eval_grpo.log 2>&1
  echo "TIER1 grpo_eval exit $? $(date -u +%FT%TZ)"
fi
echo "TIER1 done $(date -u +%FT%TZ)"
