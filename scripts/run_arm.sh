#!/usr/bin/env bash
# One paid run per command: budget guard, train (resumable), all three evals, HF upload,
# cost log row, stop-the-pod reminder. Run from the repo root on the pod:
#   bash scripts/run_arm.sh <arm> <seed>
# Arms: base (evals only), sft, grpo, sft_grpo (needs results/sft_seed<N>/adapter), grpo_binary,
#       grpo_filtered (needs data/processed/train_filtered.jsonl from src.train.score_prompts),
#       qwen_base, qwen_sft, qwen_grpo, qwen_grpo_filtered (Qwen2.5-3B sanity check, Qwen evals),
#       dev (tiny proxy model on the Mac CPU, dry: offline W&B, fake BFCL server, no upload).
# Rerunning the same command resumes: a finished training is skipped, an interrupted one
# continues from its latest checkpoint, and evals whose results exist are skipped.
# BFCL_PORT changes the local BFCL server port (default 8765) when it is taken.
# Exit codes: 0 all steps passed, 1 a step failed, 2 bad arguments, 3 blocked by the budget.
set -uo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/runpod_env.sh
. scripts/runpod_env.sh

usage() { echo "usage: bash scripts/run_arm.sh <base|sft|grpo|sft_grpo|grpo_binary|grpo_filtered|qwen_base|qwen_sft|qwen_grpo|qwen_grpo_filtered|dev> <seed>" >&2; exit 2; }
[ $# -eq 2 ] || usage
ARM="$1" SEED="$2"
[[ "$SEED" =~ ^(0|[1-9][0-9]*)$ ]] || usage  # no leading zeros: run names must match the seed
case "$ARM" in
  base) CONFIG=configs/base.yaml TRAINER=none ;;
  sft) CONFIG=configs/sft.yaml TRAINER=sft ;;
  grpo | sft_grpo | grpo_binary | grpo_filtered) CONFIG="configs/$ARM.yaml" TRAINER=grpo ;;
  qwen_base) CONFIG=configs/qwen_base.yaml TRAINER=none ;;
  qwen_sft) CONFIG=configs/qwen_sft.yaml TRAINER=sft ;;
  qwen_grpo | qwen_grpo_filtered) CONFIG="configs/$ARM.yaml" TRAINER=grpo ;;
  dev) CONFIG=configs/dev_tiny.yaml TRAINER=grpo ;;
  *) usage ;;
esac
RUN="${ARM}_seed${SEED}"
[ "$ARM" = dev ] && RUN="dev_tiny_seed${SEED}"
OUT="results/$RUN"
if [ "$ARM" = sft_grpo ] && [ ! -f "results/sft_seed${SEED}/adapter/adapter_config.json" ]; then
  echo "ERROR: sft_grpo needs results/sft_seed${SEED}/adapter (run: bash scripts/run_arm.sh sft ${SEED})" >&2
  exit 2
fi
if [ "$ARM" = grpo_filtered ] && [ ! -s data/processed/train_filtered.jsonl ]; then
  echo "ERROR: grpo_filtered needs data/processed/train_filtered.jsonl (src.train.score_prompts filter)" >&2
  exit 2
fi
if [ "$ARM" = qwen_grpo_filtered ] && [ ! -s data/processed/train_filtered_qwen.jsonl ]; then
  echo "ERROR: qwen_grpo_filtered needs data/processed/train_filtered_qwen.jsonl" >&2
  exit 2
fi

# .env is not copied to pods, so the rate and cap must be explicit pod environment variables.
if [ -n "${RUNPOD_POD_ID:-}" ] && [ "$ARM" != dev ]; then
  for v in GPU_USD_PER_HOUR MAX_USD; do
    if [ -z "${!v:-}" ]; then
      echo "ERROR: set $v on the pod (pod env var or export) before a paid run" >&2
      exit 2
    fi
  done
fi

echo "== budget guard"
uv run python scripts/cost_log.py check --config "$CONFIG"
guard=$?
if [ $guard -ne 0 ]; then
  [ $guard -eq 3 ] && exit 3
  echo "ERROR: budget check failed (exit $guard)" >&2
  exit 1
fi

if [ "$ARM" = dev ]; then
  export WANDB_MODE=offline GPU_USD_PER_HOUR=0  # CPU dry run: no GPU cost
  EVAL_CONFIG=configs/dev_tiny.yaml BACKEND=transformers SERVER=fake MAX_NEW=64
  TRAIN_EXTRA=(--max-steps 2 --limit 8) EVAL_EXTRA=(--limit 5) UPLOAD_EXTRA=(--dry)
  COST_FILE="$OUT/cost_log_dry.csv"
else
  EVAL_CONFIG=configs/base.yaml BACKEND=vllm SERVER=vllm MAX_NEW=512
  [[ "$ARM" == qwen_* ]] && EVAL_CONFIG=configs/qwen_base.yaml
  TRAIN_EXTRA=() EVAL_EXTRA=() UPLOAD_EXTRA=()
  COST_FILE="${COST_LOG:-results/cost_log.csv}"
fi
mkdir -p "$OUT/logs"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=()
step_log() { echo "== $1 $(date -u +%H:%M:%SZ)" | tee -a "$OUT/logs/run_arm.log"; }
LOGGED=0
log_cost() {  # one row per run_arm invocation, also when it is interrupted
  [ "$LOGGED" = 1 ] && return 0
  LOGGED=1
  local gpu
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
  uv run python scripts/cost_log.py append --log "$COST_FILE" --start "$START" \
    --end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --arm "$ARM" --seed "$SEED" --job run_arm --phase "${PHASE:-07}" \
    --pod-id "${RUNPOD_POD_ID:-}" --gpu-type "${gpu:-cpu}" --notes "$1"
}
trap 'log_cost "interrupted; failed: ${FAILED[*]-none}"; exit 130' INT
trap 'log_cost "terminated; failed: ${FAILED[*]-none}"; exit 143' TERM

ADAPTER=""
if [ "$TRAINER" != none ]; then
  ADAPTER="$OUT/adapter"
  if [ -f "$OUT/train_summary.json" ] && [ -f "$ADAPTER/adapter_config.json" ]; then
    step_log "train: already finished, skipped"
  else
    step_log "train ($TRAINER, resumes from the latest checkpoint if any)"
    # A new or continued training makes earlier eval results stale.
    rm -f "$OUT"/local_val.json "$OUT"/apibank.json "$OUT"/bfcl.json
    if ! uv run python -m "src.train.$TRAINER" --config "$CONFIG" --seed "$SEED" \
      --run-name "$RUN" --resume ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"} 2>&1 | tee -a "$OUT/logs/train.log"; then
      FAILED+=(train)
    fi
  fi
fi

if [[ " ${FAILED[*]-} " != *" train "* ]]; then
  COMMON=(--config "$EVAL_CONFIG" --run-name "$RUN")
  [ -n "$ADAPTER" ] && COMMON+=(--adapter "$ADAPTER")
  run_eval() {  # $1 name, $2 result file, rest: command
    local name="$1" result="$2"; shift 2
    if [ -f "$OUT/$result" ]; then step_log "eval $name: $result exists, skipped"; return; fi
    step_log "eval $name"
    "$@" 2>&1 | tee -a "$OUT/logs/eval_$name.log" || FAILED+=("eval_$name")
  }
  run_eval local local_val.json uv run python -m src.eval.local "${COMMON[@]}" --backend "$BACKEND" \
    --max-new-tokens "$MAX_NEW" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
  run_eval apibank apibank.json uv run python -m src.eval.apibank "${COMMON[@]}" --backend "$BACKEND" \
    --max-new-tokens "$MAX_NEW" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
  run_eval bfcl bfcl.json uv run python -m src.eval.bfcl "${COMMON[@]}" --server "$SERVER" \
    --port "${BFCL_PORT:-8765}" --max-error-rate "${BFCL_MAX_ERROR_RATE:-0.01}" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
fi

if [ -n "$ADAPTER" ] && [ ${#FAILED[@]} -eq 0 ]; then
  step_log "upload to Hugging Face (private)"
  uv run python scripts/plot_run.py "$OUT" > /dev/null 2>&1 || true
  uv run python scripts/model_card.py "$RUN" > /dev/null 2>&1 || true
  uv run python scripts/upload_hf.py "$RUN" ${UPLOAD_EXTRA[@]+"${UPLOAD_EXTRA[@]}"} 2>&1 \
    | tee -a "$OUT/logs/upload.log" || FAILED+=(upload)
fi

if ! log_cost "failed: ${FAILED[*]-none}"; then
  echo "ERROR: could not append to $COST_FILE; log this run by hand" >&2
  FAILED+=(cost_log)
fi
trap - INT TERM

echo
if [ ${#FAILED[@]} -eq 0 ]; then echo "run_arm $RUN: all steps passed ($OUT/)"; else echo "run_arm $RUN: FAILED steps: ${FAILED[*]}"; fi
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "REMINDER: stop the pod when you are done: runpodctl stop pod $RUNPOD_POD_ID"
fi
[ ${#FAILED[@]} -eq 0 ]
