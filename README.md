# ministral-toolrl

This project trains Mistral's smallest open model, **Ministral 3 3B Instruct**, to make better tool calls. It compares supervised fine-tuning (SFT) with reinforcement learning from a verifiable reward (GRPO, following ToolRL, Qian et al., 2025). All three methods are trained with LoRA on ToolRL's training data and evaluated on BFCL v4 (single-turn), API-Bank and a held-out validation split.

**Status: seed-0 results (single-seed).** Seeds 1 and 2 are in progress. Write-up: [`REPORT.md`](REPORT.md). Diagnostics: [`docs/ANALYSIS.md`](docs/ANALYSIS.md).

## Results (single-seed, accuracy in %)

| Arm | Local val exact match | API-Bank | BFCL v4 single-turn (pooled, 3,641 items) |
|---|---|---|---|
| Base (no training) | 66.94 | 61.98 | 76.22 |
| SFT | **80.44** | **72.53** | 80.20 |
| GRPO (cold start) | 76.58 | 58.29 | 76.49 |
| SFT then GRPO | 79.89 | 67.50 | **80.80** |
| GRPO cold start, filtered prompts | 76.58 | 64.66 | 79.73 |

- **SFT is the strongest single arm.**
- **Cold-start GRPO** improves the in-distribution validation set but not the benchmarks. Trained only on prompts the base model sometimes solves (`grpo_filtered`), it beats base on both benchmarks and matches SFT on BFCL, but stays below SFT on API-Bank.
- **GRPO after SFT** mostly makes the model abstain more often. That helps BFCL's irrelevance categories and hurts API-Bank.
- **Most GRPO groups carried no learning signal:** 78% to 86% of groups had zero reward variance.

The full tables are in `results/summary/table.md`, including BFCL's own summary columns and ToolRL's published 3B rows with their citation.

## Reproduce

Requirements: `uv`, Python 3.11+, a Hugging Face token (`HF_TOKEN`) and, optionally, a W&B key (`WANDB_API_KEY`), both as shell environment variables. GPU runs use one A100 80GB on RunPod.

```bash
make setup && make test                      # local, CPU
uv run python -m src.data.download           # ToolRL data and benchmarks
bash scripts/runpod_setup.sh                 # on the GPU pod
bash scripts/run_arm.sh base 0               # evals only
bash scripts/run_arm.sh sft 0
bash scripts/run_arm.sh grpo 0
bash scripts/run_arm.sh sft_grpo 0           # needs results/sft_seed0/adapter
```

`run_arm.sh` checks the budget guard (`MAX_USD`), trains (resumable), runs all three evals, uploads the adapter to a private Hugging Face repo and logs the cost. `RUNBOOK.md` has the pod setup.

Tables, plots and diagnostics are rebuilt on CPU from the committed results:

```bash
uv run python -m src.report.aggregate
uv run python -m src.report.plots
uv run python -m src.report.diagnostics
```

## Cost

The total GPU spend logged in `results/cost_log.csv` is $21.96 for the seed-0 runs, setup and debugging. That covers one A100 SXM 80GB at $2.19/hr for 9.9 hours, plus stopped-pod disk.

## Artifacts

- **Adapters:** one private Hugging Face repo per arm and seed: `ministral-3b-toolrl-<arm>-seed<N>`. They will be made public at release. TBD: public links and model cards.
- **Training curves:** reward curves are plotted from the saved logs in `results/summary/`. TBD: public W&B report.
- **Data and evaluation choices:** [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Layout

```
src/data      download, convert, split, overlap check
src/reward    parser and reward (format + correctness, binary variant)
src/train     sft.py, grpo.py, score_prompts.py
src/eval      local val, API-Bank, BFCL
src/report    aggregate.py, plots.py, diagnostics.py
configs/      one YAML per arm
scripts/      run_arm.sh, cost_log.py, upload_hf.py, RunPod setup and queue scripts
results/      eval outputs, cost log, summary tables and plots (adapters are not committed)
```
