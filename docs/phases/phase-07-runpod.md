# Phase 07: RunPod scripts and runbook (human-run)

**Runs on:** you write scripts; the human runs them on RunPod (1x A100 80GB). **SPEC sections to read:** 8, 10, 11.

## Goal
Make each paid run a single command with cost tracking, safe checkpointing, and automatic upload of results.

## Tasks
1. `scripts/runpod_setup.sh`: idempotent setup on a fresh pod (clone, `uv sync` with the `gpu` group, check `HF_TOKEN` and `WANDB_API_KEY` present, download the checkpoint to the pod's volume, dequantize to BF16 if Phase 01 decided so, quick import test).
2. `scripts/run_arm.sh <arm> <seed>`: refuses to start if `results/cost_log.csv` total plus a conservative estimate for this run exceeds `MAX_USD`; trains; evaluates (all three evals); copies logs (`metrics.jsonl`, TensorBoard files) into `results/<run_name>/`; uploads the adapter and its logs to Hugging Face under `HF_REPO_PREFIX`, or if that is empty, under the username returned by `huggingface_hub.whoami()` for the `HF_TOKEN` in the environment (private repos by default); writes results; appends to the cost log; prints a reminder to stop the pod.
3. `scripts/cost_log.py`: records start and end time, GPU type, `GPU_USD_PER_HOUR`, estimated cost, arm, seed.
4. Resume support: if a run is interrupted, `run_arm.sh` resumes from the last checkpoint instead of restarting.
5. `RUNBOOK.md` already exists at the repo root: update it with the exact commands, expected durations from the dry runs, and the gates between tiers.
6. Test everything that can run on the Mac: the budget guard (with a fake cost log), argument parsing, resume logic with the tiny model.

## Acceptance checks
- Budget guard blocks a run that would exceed `MAX_USD` (tested).
- `run_arm.sh dev 0` with the tiny model completes on the Mac in a dry mode.

## Commit
`feat: phase 07 - runpod scripts, budget guard, runbook`
