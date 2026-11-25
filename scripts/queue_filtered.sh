#!/usr/bin/env bash
# Pod-side queue for the pass-rate filter experiment, run back to back in one pod session:
#   (a) score every training prompt with the base model (8 samples) and filter to pass rates
#       in [0.125, 0.875];
#   (b) grpo_filtered seed 0;
#   (c) sft and sft_grpo seeds 1 and 2, then grpo_filtered seeds 1 and 2, each only if it fits.
# Before every paid step the budget guard runs with an effective MAX_USD: MAX_USD minus the
# session time not yet logged and a reserve for copying results back (`cost_log.py cap`).
# A run blocked by the budget (exit 3) or by a missing prerequisite (exit 2) is skipped. Any
# other failure stops the queue, so a systematic fault does not spend the rest of the budget.
# Progress lines start with "Q " in $QUEUE_LOG; the last one is "Q DONE <status>".
#
# Required env: RUNPOD_POD_ID, GPU_USD_PER_HOUR, MAX_USD, SESSION_START (pod start, UTC ISO).
# Usage (repo root, on the pod): setsid nohup bash scripts/queue_filtered.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/runpod_env.sh
. scripts/runpod_env.sh
for v in RUNPOD_POD_ID GPU_USD_PER_HOUR MAX_USD SESSION_START; do
  [ -n "${!v:-}" ] || { echo "ERROR: $v is not set" >&2; exit 2; }
done
export PHASE=08 LOGGER="${LOGGER:-both}" BFCL_MAX_ERROR_RATE="${BFCL_MAX_ERROR_RATE:-0.01}"
QUEUE_LOG="${QUEUE_LOG:-results/queue_filtered.log}"
RESERVE_USD="${RESERVE_USD:-0.5}"
SCORES=results/prompt_scores_base
SCORE_EST_HOURS=0.6  # 3,276 prompts x 8 samples plus model load; not measured
MAX_ALL="$MAX_USD"
q() { echo "Q $* $(date -u +%FT%TZ)" | tee -a "$QUEUE_LOG"; }
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
cap() { uv run python scripts/cost_log.py cap --pod-id "$RUNPOD_POD_ID" --start "$SESSION_START" \
  --reserve-usd "$RESERVE_USD"; }
gpu_name() { nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1; }

q "START pod $RUNPOD_POD_ID rate $GPU_USD_PER_HOUR max $MAX_ALL"

# (a) score and filter
if [ -s "$SCORES/pass_rates.jsonl" ]; then
  q "score: $SCORES/pass_rates.jsonl exists, skipped"
else
  c=$(MAX_USD="$MAX_ALL" cap)
  spent=$(uv run python scripts/cost_log.py total | sed -E 's/^logged total: \$([0-9.]+).*/\1/')
  if ! awk -v s="$spent" -v h="$SCORE_EST_HOURS" -v r="$GPU_USD_PER_HOUR" -v c="$c" \
    'BEGIN { exit !(s + h * r * 1.3 <= c) }'; then
    q "DONE blocked: scoring does not fit (logged $spent, cap $c)"; exit 3
  fi
  q "score start (cap $c)"
  start=$(now)
  mkdir -p "$SCORES"
  uv run python -m src.train.score_prompts score --config configs/grpo.yaml --out "$SCORES" \
    > "$SCORES/score.log" 2>&1
  rc=$?
  uv run python scripts/cost_log.py append --start "$start" --end "$(now)" --arm base --seed 0 \
    --job score_prompts --phase 08 --pod-id "$RUNPOD_POD_ID" --gpu-type "$(gpu_name)" \
    --notes "8 samples per training prompt, exit $rc" > /dev/null
  [ $rc -eq 0 ] || { q "DONE failed: score exit $rc (see $SCORES/score.log)"; exit 1; }
  q "score done $(tail -1 "$SCORES/score.log")"
fi
uv run python -m src.train.score_prompts filter --scores "$SCORES" --low 0.125 --high 0.875 \
  --out data/processed/train_filtered.jsonl > "$SCORES/filter.log" 2>&1 \
  || { q "DONE failed: filter (see $SCORES/filter.log)"; exit 1; }
q "filter $(tail -1 "$SCORES/filter.log")"

# (b) then (c)
STATUS=ok
for item in "grpo_filtered 0" "sft 1" "sft 2" "sft_grpo 1" "sft_grpo 2" \
  "grpo_filtered 1" "grpo_filtered 2"; do
  read -r arm seed <<<"$item"
  c=$(MAX_USD="$MAX_ALL" cap)
  q "run $arm $seed start (effective cap $c)"
  MAX_USD="$c" bash scripts/run_arm.sh "$arm" "$seed" > "results/queue_${arm}_seed${seed}.log" 2>&1
  rc=$?
  case $rc in
    0) q "run $arm $seed ok" ;;
    2 | 3) q "run $arm $seed skipped (exit $rc: $( [ $rc -eq 3 ] && echo budget || echo prerequisite))" ;;
    *) q "run $arm $seed FAILED exit $rc"; STATUS="failed at $arm $seed"; break ;;
  esac
done
q "DONE $STATUS"
