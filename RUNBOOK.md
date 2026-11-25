# RUNBOOK (for the human)

This is how you run the experiment. Claude Code builds and tests the code on your Mac; you run the GPU parts.

## 0. Before spending anything
- [ ] Phases 01 to 05 are marked passing (`python scripts/mark_phase.py --status`).
- [ ] `make dry-run` works on your Mac.
- [ ] Hugging Face account, `HF_TOKEN` exported in your shell; license accepted for the Ministral repo if it is gated.
- [ ] Weights & Biases account (free), `WANDB_API_KEY` exported.

## 1. Free Colab smoke test (Phase 06)
Open `notebooks/colab_smoke.ipynb` in Colab, choose a T4 GPU, add `HF_TOKEN` to Colab secrets, run all cells.
**Gate:** Ministral loads, over 50% of its outputs parse as tool calls, baseline numbers are saved, tiny GRPO reward goes up. If any fails, stop and debug with Claude Code. Cost: $0.

## 2. RunPod setup
- Add $10 to $25 of credit (top up later as tiers pass). Set a spending alert.
- Create a pod: 1x A100 80GB, PyTorch template, a network volume of about 50GB so checkpoints survive pod restarts.
- In the pod terminal: export `HF_TOKEN` and `WANDB_API_KEY`, then `bash scripts/runpod_setup.sh`.

## 3. Run tiers (one command each)
| Tier | Command | Gate to continue |
|---|---|---|
| 1 | `bash scripts/run_arm.sh base 0` then `bash scripts/run_arm.sh grpo 0` | Reward curve rises and BFCL beats base |
| 2 | `bash scripts/run_arm.sh sft 0` | None (baseline) |
| 3 | `bash scripts/run_arm.sh sft_grpo 0` | You now have a full single-seed story |
| 4 | `grpo` seeds 1 and 2 | Budget left under `MAX_USD` |
| 5 | `sft`, `sft_grpo` seeds 1 and 2 | Budget left |
| 6 | `grpo_binary 0` (optional) | Budget left |

After every run: check the W&B dashboard (or `python scripts/plot_run.py results/<run_name>` offline), record the row in `PROGRESS.md`, and **stop the pod** (stopped pods do not bill GPU time; the volume bills a small storage fee).

## 4. What a run looks like
- W&B shows reward going up over steps, with separate lines for format and correctness. Format usually climbs first, then correctness.
- Red flags: reward flat for the first fifth of training, format reward dropping, completion length growing without limit, or BFCL lower than base. Stop the run and debug instead of paying for the rest.

## 5. After tier 1 succeeds
Continue tiers as budget allows, and finish with Phase 08 (report) in Claude Code.
