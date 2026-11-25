# RUNBOOK (for the human)

This is how you run the experiment. Claude Code builds and tests the code on your Mac; you run the GPU parts.

## 0. Before spending anything
- [ ] Phases 01 to 05 are marked passing (`python scripts/mark_phase.py --status`).
- [ ] `make dry-run` works on your Mac.
- [ ] Hugging Face account, `HF_TOKEN` exported in your shell; license accepted for the Ministral repo if it is gated.
- [ ] Weights & Biases account (free), `WANDB_API_KEY` exported.

## 1. GPU smoke test (Phase 06, run by Claude Code on RunPod)
Claude Code runs this on a RunPod **A100 80GB** pod through the Runpod MCP, with Ministral in BF16 exactly as in the real runs (no 4-bit path, no bitsandbytes): `bash scripts/runpod_setup.sh`, then `bash scripts/runpod_smoke.sh` (results in `results/runpod_smoke/`, cost in `results/cost_log.csv`).
**Gate:** Ministral loads in BF16, over 50% of 10 greedy outputs parse as valid answers, the 100-item baseline is saved, and the tiny GRPO reward rises (`results/runpod_smoke/gate.json`).
Manual alternative: open `notebooks/colab_smoke.ipynb` in Colab on an L4 runtime, add `HF_TOKEN` (and optionally `WANDB_API_KEY`) to Colab secrets, set `REPO_URL`, and run all cells.

## 2. RunPod setup
- Credit: one GRPO arm costs about $7 (measured below); keep the balance above the next tier's estimate. `MAX_USD` caps the logged total (from `.env` on the Mac, a pod environment variable on the pod).
- RunPod secrets (once): `HF_TOKEN` and `WANDB_API_KEY` under Settings, Secrets; pods reference them as `{{ RUNPOD_SECRET_HF_TOKEN }}` and `{{ RUNPOD_SECRET_WANDB_API_KEY }}`.
- Pod: 1x A100 80GB (Secure Cloud SXM was $2.19/hr), the official PyTorch CUDA 13.2 template (`x9ybswpi6c`), CUDA floor 13.2, 80GB container disk, a 60GB volume at `/workspace`, port `22/tcp` with your SSH public key in `PUBLIC_KEY`.
- Pod environment variables (required: `.env` is not copied to the pod, and `run_arm.sh` refuses a paid run without them): `GPU_USD_PER_HOUR` set to the pod's hourly price and `MAX_USD` set to the project cap, plus the two secret references above.
- Copy the repo (there is no git remote): `COPYFILE_DISABLE=1 tar czf - --exclude=.venv --exclude=./.git --exclude=./results --exclude=./checkpoints --exclude=./.env . | ssh root@<ip> -p <port> 'mkdir -p /workspace/ministral-toolrl && tar xzf - --no-same-owner -C /workspace/ministral-toolrl'`.
- On the pod: `cd /workspace/ministral-toolrl && bash scripts/runpod_setup.sh` (about 10 minutes: venvs on the container disk, weights on `/workspace`, benchmark files, import test). After a pod restart, rerun it (the container disk is wiped; weights stay).
- Run long jobs detached so a dropped SSH session does not kill them: `nohup bash scripts/run_arm.sh grpo 1 > /workspace/grpo1.log 2>&1 &`.

## 3. Run tiers (one command each)
`bash scripts/run_arm.sh <arm> <seed>` runs the budget guard (`scripts/cost_log.py check`: logged total plus `estimated_gpu_hours` x rate x 1.3 must stay under `MAX_USD`, else exit 3), trains (resumes from the latest checkpoint when rerun), runs local val, API-Bank and BFCL (skipping results that exist), uploads the adapter and results to a private Hugging Face repo, appends to `results/cost_log.csv`, and reminds you to stop the pod. Copy `results/` back from the pod after each session and add the pod's cost rows with `uv run python scripts/cost_log.py merge --from <pod copy of cost_log.csv>` (never overwrite the local file). When the pod stops, log the time no run covered: `uv run python scripts/cost_log.py overhead --pod-id <id> --start <pod start> --end <pod stop>`.

Measured on the A100 SXM 80GB (seed 0): GRPO 819 steps in 2 h 24 m of training (mean logged step time 9.2 s; 10.6 s per step including generation set-up and checkpoints), SFT 410 steps in 27 m, each eval pass (local 363, API-Bank 597, BFCL 3641 items) about 35 m including three vLLM start-ups. Hours below are the configs' `estimated_gpu_hours` (train plus evals).

| Tier | Command | Time | Cost at $2.19/hr | Gate to continue |
|---|---|---|---|---|
| 1 | `run_arm.sh base 0`, then `run_arm.sh grpo 0` | 0.6 h + 3.1 h | about $8.10 | Reward curve rises; compare BFCL with base |
| 2 | `run_arm.sh sft 0` | 1.1 h | about $2.40 | None (baseline) |
| 3 | `run_arm.sh sft_grpo 0` | 3.1 h | about $6.80 | Full single-seed comparison |
| 4 | `run_arm.sh grpo 1`, `run_arm.sh grpo 2` | 6.2 h | about $13.60 | Budget left under `MAX_USD` |
| 5 | `sft` and `sft_grpo`, seeds 1 and 2 | 8.4 h | about $18.40 | Budget left |
| 6 | `run_arm.sh grpo_binary 0` (optional) | 3.1 h | about $6.80 | Budget left |

Dry run on the Mac (tiny proxy, no GPU, no upload): `bash scripts/run_arm.sh dev 0`. Resume check: `bash scripts/check_resume.sh`.

After every run: check the W&B dashboard (or `python scripts/plot_run.py results/<run_name>` offline), record the row in `PROGRESS.md`, and **stop the pod** (stopped pods do not bill GPU time; the volume bills a small storage fee).

## 4. What a run looks like
- W&B shows reward going up over steps, with separate lines for format and correctness. Format usually climbs first, then correctness.
- Red flags: reward flat for the first fifth of training, format reward dropping, completion length growing without limit, or BFCL lower than base. Stop the run and debug instead of paying for the rest.

## 5. After tier 1 succeeds
Continue tiers as budget allows, and finish with Phase 08 (report) in Claude Code.
