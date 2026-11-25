#!/usr/bin/env bash
# Resume check with the tiny proxy on the Mac CPU, for both trainers: train 5 steps
# (checkpoint at step 5), drop train_summary.json as if interrupted, then rerun with --resume
# and --max-steps 7. Passes only when the trainer logged that it resumed from checkpoint-5,
# finished at global step 7, and metrics.jsonl kept the first attempt's rows.
set -euo pipefail
cd "$(dirname "$0")/.."
export WANDB_MODE=offline

check() {  # $1 trainer module (sft or grpo), $2 prompt limit
  local trainer="$1" limit="$2" run="dev_tiny_resume_check_$1"
  rm -rf "results/$run" "checkpoints/$run"
  local common=(--config configs/dev_tiny.yaml --seed 0 --limit "$limit" --run-name "$run")
  uv run python -m "src.train.$trainer" "${common[@]}" --max-steps 5 > /dev/null 2>&1
  test -f "checkpoints/$run/checkpoint-5/trainer_state.json"
  rm -f "results/$run/train_summary.json"
  local out
  out=$(uv run python -m "src.train.$trainer" "${common[@]}" --max-steps 7 --resume 2>&1)
  grep -q "resuming $run from .*checkpoint-5" <<<"$out" || { echo "$trainer: did not resume" >&2; exit 1; }
  uv run python - "$run" <<'PY'
import json, sys
from pathlib import Path

run = Path("results") / sys.argv[1]
summary = json.loads((run / "train_summary.json").read_text())
steps = sorted({json.loads(line)["step"] for line in (run / "metrics.jsonl").read_text().splitlines()})
assert summary["global_steps"] == 7, summary
assert 1 in steps and 7 in steps, steps
print(f"{sys.argv[1]}: resumed from checkpoint-5, global_steps=7, metrics steps {steps}")
PY
}

check sft 40
check grpo 8
echo "resume check passed (sft and grpo)"
