#!/usr/bin/env bash
# Tier 2 (sft seed 0) then Tier 3 (sft_grpo seed 0), after Tier 1 and the base evals finish.
# Evals run one by one so one failure does not skip the rest.
cd /workspace/ministral-toolrl
. scripts/runpod_env.sh
export GPU_USD_PER_HOUR=2.19 LOGGER=both
M=mistralai/Ministral-3-3B-Instruct-2512-BF16
L=results/tier23_logs; mkdir -p $L
until grep -q "BASE done" /workspace/base_rest.log 2>/dev/null; do sleep 20; done
evals() {  # $1 run name, $2 adapter
  local C=(--config configs/base.yaml --model-id $M --run-name "$1" --adapter "$2")
  uv run python -m src.eval.local "${C[@]}" --backend vllm --max-new-tokens 512 > $L/eval_$1_local.log 2>&1
  echo "T23 $1 local exit $? $(date -u +%FT%TZ)"
  uv run python -m src.eval.apibank "${C[@]}" --backend vllm --max-new-tokens 512 > $L/eval_$1_apibank.log 2>&1
  echo "T23 $1 apibank exit $? $(date -u +%FT%TZ)"
  uv run python -m src.eval.bfcl "${C[@]}" --server vllm --max-error-rate 0.01 > $L/eval_$1_bfcl.log 2>&1
  echo "T23 $1 bfcl exit $? $(date -u +%FT%TZ)"
}
echo "T23 start $(date -u +%FT%TZ)"
uv run python -m src.train.sft --config configs/sft.yaml --seed 0 > $L/train_sft.log 2>&1
s=$?; echo "T23 sft_train exit $s $(date -u +%FT%TZ)"
if [ $s -eq 0 ]; then
  evals sft_seed0 results/sft_seed0/adapter
  uv run python -m src.train.grpo --config configs/sft_grpo.yaml --seed 0 > $L/train_sft_grpo.log 2>&1
  g=$?; echo "T23 sft_grpo_train exit $g $(date -u +%FT%TZ)"
  [ $g -eq 0 ] && evals sft_grpo_seed0 results/sft_grpo_seed0/adapter
fi
echo "T23 done $(date -u +%FT%TZ)"
