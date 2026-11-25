# Phase 06: GPU smoke test on RunPod (Claude-run)

**Runs on:** one RunPod **A100 80GB** pod, created and stopped by Claude Code through the Runpod MCP after the human approves the create (see CLAUDE.md, RunPod section, and DECISIONS [06]). The file name keeps its original `colab` name; Colab is now only a manual alternative. **SPEC sections to read:** 4, 10.

## Goal
Confirm on the production GPU, at low cost, that Ministral works with our pipeline before the real runs. Ministral loads in **BF16** exactly as in the real runs; there is no 4-bit path and no bitsandbytes.

## Tasks
1. `scripts/smoke_steps.py` (resumable steps, each skips outputs that exist):
   - `ministral`: load Ministral in BF16 on CUDA (`load.json`: class, parameter count, dtypes, GPU memory); greedy outputs on 10 val prompts with the parse rate (`format.json`); baseline local val eval on 100 items with the Transformers backend (`local_val.json`, `local_val_predictions.jsonl`).
   - `tiny`: proxy-model (`configs/smoke_tiny.yaml`) eval on 40 val items, GRPO for 30 steps on 20 prompts with the reward curve, eval again with the adapter.
2. `scripts/smoke_gate.py`: the gate below, written to `gate.json`; exit 1 on failure.
3. `scripts/runpod_setup.sh`: driver check (CUDA 13 or newer), uv, `uv sync --group gpu`, the BFCL env, key check (present/missing only), pinned checkpoint download to the volume, data checked against the committed manifest, import test. `SETUP_DRY=1` runs the non-GPU parts on the Mac.
4. `scripts/runpod_smoke.sh`: reward check, both smoke steps, the gate and `timing.json`, all logged to `results/runpod_smoke/smoke.log`. `SMOKE_DRY=1` runs it on the Mac CPU with the proxy model.
5. With approval: create a 1x A100 80GB pod (PyTorch template, CUDA 13 floor, 60GB pod volume disk at `/workspace`; the human chose no network volume, `HF_TOKEN` and `WANDB_API_KEY` as RunPod secret references), run setup and smoke, copy `results/runpod_smoke/` back, stop the pod, and log GPU hours and cost in `results/cost_log.csv`.

## Budget and safety
- The whole project stays under `MAX_USD` (from `.env`), summed over `results/cost_log.csv`. The smoke test is expected to take about one GPU hour.
- The pod is stopped as soon as the job finishes or fails.
- Secrets reach the pod only as RunPod secret references and are never printed, logged or synced back.

## Gate (pass = mark the phase with finish-phase and continue to Phase 07)
- Ministral loads in BF16 on CUDA.
- More than 50% of the 10 greedy outputs parse.
- The 100-item baseline is saved.
- The tiny GRPO reward rises (mean of the last 10 steps above the first 10).
If a check fails, fix it within the budget; if it still fails, stop with a "Needs human" section in PROGRESS.md.

## Acceptance checks (local)
- `make test` passes; `SETUP_DRY=1 bash scripts/runpod_setup.sh` and `SMOKE_DRY=1 bash scripts/runpod_smoke.sh <dir>` exit 0 on the Mac, and rerunning the smoke skips finished steps.
- No secrets are printed anywhere.

## Commit
`feat: phase 06 - runpod smoke test`
