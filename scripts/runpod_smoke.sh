#!/usr/bin/env bash
# Phase 06 smoke test on a RunPod A100 80GB (run after scripts/runpod_setup.sh), from the repo root:
#   bash scripts/runpod_smoke.sh [OUT]          (default OUT=results/runpod_smoke)
# SMOKE_DRY=1 runs the same steps on a laptop CPU with the proxy model and tiny limits.
# Checks: Ministral loads in BF16; parse rate on 10 val prompts; baseline val eval on 100 items;
# tiny-model GRPO for 30 steps with its reward curve; then the gate (exit code 1 if it fails).
# Keys come from the environment (pod variables) and are never printed.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/runpod_env.sh
. scripts/runpod_env.sh
OUT="${1:-results/runpod_smoke}"
# The training step derives its run name from the path under results/, so fail fast otherwise.
case "$OUT" in
  results/*) ;;
  *) echo "ERROR: OUT must be a relative path under results/ (got $OUT)" >&2; exit 2 ;;
esac
DRY_FLAG=()
if [ "${SMOKE_DRY:-0}" = 1 ]; then DRY_FLAG=(--dry); fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/smoke.log") 2>&1
start=$(date +%s)
echo "== smoke test $(date -u +%Y-%m-%dT%H:%M:%SZ) out=$OUT ${DRY_FLAG[*]:-}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
fi
uv run python -m src.common.config --check-keys
echo "== reward check (gold answers must score the maximum)"
# Full report to a file; piping into head would break the pipe and abort under pipefail.
uv run python scripts/score_examples.py --out "$OUT/reward_check.json" > "$OUT/reward_check.txt"
head -1 "$OUT/reward_check.txt"
echo "== Ministral: BF16 load, format check, baseline"
uv run python scripts/smoke_steps.py ministral --out "$OUT" ${DRY_FLAG[@]+"${DRY_FLAG[@]}"}
echo "== tiny GRPO"
uv run python scripts/smoke_steps.py tiny --out "$OUT" ${DRY_FLAG[@]+"${DRY_FLAG[@]}"}
echo "== gate"
set +e
uv run python scripts/smoke_gate.py "$OUT" ${DRY_FLAG[@]+"${DRY_FLAG[@]}"}
gate=$?
set -e
elapsed=$(( $(date +%s) - start ))
uv run python - "$OUT" "$elapsed" <<'PY'
import json, sys
from pathlib import Path

from src.common.config import load_env, settings

load_env()
out, seconds = Path(sys.argv[1]), int(sys.argv[2])
rate = settings().gpu_usd_per_hour
timing = {"wall_clock_s": seconds, "gpu_usd_per_hour": rate, "estimated_usd": round(seconds / 3600 * rate, 3)}
(out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
print("timing", timing)
PY
echo "gate exit code: $gate (0 = pass). Results in $OUT/. Remember to stop the pod when done."
exit "$gate"
