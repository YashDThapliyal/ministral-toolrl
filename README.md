# ministral-toolrl

This project trains Mistral's smallest open model, **Ministral 3 3B Instruct**, to make better tool calls. It compares supervised fine-tuning (SFT) with reinforcement learning from a verifiable reward (GRPO, following ToolRL, Qian et al., 2025). All three methods are trained with LoRA on ToolRL's training data and evaluated on BFCL v4 (single-turn), API-Bank and a held-out validation split.

**Status: complete for this budget.**
- Ministral arms `sft`, `sft_grpo` and `grpo_filtered`: 3 seeds each.
- `grpo` (all prompts) and the Qwen sanity check: single-seed.

**In short:** fine-tuning raised Ministral 3 3B's API-Bank accuracy from 62.0% to 72.4%, while GRPO lowered it to 58.3%. In 78% of GRPO's practice groups all eight attempts scored the same, leaving nothing to learn from. Training GRPO only on prompts the model sometimes solved matched fine-tuning on BFCL but not on API-Bank, and Qwen2.5-3B ranked the methods the same way in this pipeline.

Blog post: [Does RL Teach Ministral 3B to Call Tools Better Than Fine-Tuning?](https://yashdthapliyal.com/blog/ministral-toolrl.html) Write-up: [`REPORT.md`](REPORT.md). Diagnostics: [`docs/ANALYSIS.md`](docs/ANALYSIS.md).

## Results (accuracy in %; mean ± sample std over seeds where there are 3)

| Model | Arm | Seeds | Local val exact match | API-Bank | BFCL v4 single-turn (pooled, 3,641 items) |
|---|---|---|---|---|---|
| Ministral 3 3B | Base (no training) | – | 66.94 | 61.98 | 76.22 |
| Ministral 3 3B | SFT | 3 | **81.18 ± 1.27** | **72.36 ± 0.60** | 78.91 ± 1.14 |
| Ministral 3 3B | GRPO (cold start) | 1 | 76.58 | 58.29 | 76.49 |
| Ministral 3 3B | GRPO, filtered prompts | 3 | 77.13 ± 0.55 | 63.21 ± 1.84 | 78.96 ± 1.31 |
| Ministral 3 3B | SFT then GRPO | 3 | 79.80 ± 0.42 | 70.85 ± 3.07 | **79.22 ± 1.72** |
| Qwen2.5-3B | Base | – | 67.49 | 61.47 | 72.86 |
| Qwen2.5-3B | SFT | 1 | 80.99 | 68.34 | 68.11 |
| Qwen2.5-3B | GRPO (cold start) | 1 | 77.13 | 53.43 | 78.93 |
| Qwen2.5-3B | GRPO, filtered prompts | 1 | 73.83 | 64.66 | 77.84 |

- **SFT is the strongest and most stable method on Ministral.**
- **Plain cold-start GRPO did not transfer.** 78% of its prompt groups had zero reward variance (86% for GRPO after SFT), so they gave no gradient.
- **Filtered prompts make GRPO transfer to BFCL, not to API-Bank.** Training only on prompts the base model sometimes solves (`grpo_filtered`) matches SFT on BFCL over 3 seeds, but stays about 9 points below it on API-Bank.
- **GRPO after SFT consistently increases abstention**, with no net BFCL gain.
- **The Qwen sanity check rules out a model-family explanation.** Qwen2.5-3B, a model ToolRL reports, shows the same API-Bank ordering as Ministral (SFT > base > cold-start GRPO), the reverse of ToolRL's published result. So "SFT beats GRPO" here is a property of this pipeline and training recipe, not of Ministral. On BFCL, Qwen's GRPO gain is almost entirely abstention.

Full tables are in `results/summary/table.md`. They include BFCL's own summary columns, seed-matched gaps, and ToolRL's published 3B rows with their citation.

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
uv run python -m src.report.summary_metrics   # cross-seed error types, multi-call, efficiency
uv run python -m src.report.qwen_diagnostics # Qwen error types and bootstrap gaps
uv run python -m src.report.data_stats       # training-data counts (needs data/processed)
uv run python -m src.report.wandb_curves     # training curves from W&B, by tenth (needs WANDB_API_KEY)
```

## Cost

The total GPU spend logged in `results/cost_log.csv` is **$42.63**, reconciled against the RunPod balance:
- **Phase 06 and the seed-0 runs of `base`, `grpo`, `sft` and `sft_grpo`:** $21.96. One A100 SXM 80GB on Secure Cloud at $2.19/hr for 9.9 hours, plus stopped-pod disk.
- **Filtered-prompt experiment (all 3 seeds), seeds 1 and 2 of `sft` and `sft_grpo`, and the Qwen sanity check:** $20.67. One A100 SXM 80GB on Community Cloud at $1.39/hr for 14.7 hours, plus disk.

## Artifacts

- **Adapters:** one public Hugging Face repo per arm and seed. Each has a model card, eval results and training logs.
  The Ministral adapters are Apache-2.0, like the base model.
  The Qwen adapters are **Built with Qwen** and fall under the Qwen RESEARCH LICENSE AGREEMENT (non-commercial research and evaluation only). Each Qwen repo carries the agreement and its NOTICE.

  | Model | Arm | Repos |
  |---|---|---|
  | Ministral 3 3B | SFT | [seed 0](https://huggingface.co/YashDT/ministral-3b-toolrl-sft-seed0), [seed 1](https://huggingface.co/YashDT/ministral-3b-toolrl-sft-seed1), [seed 2](https://huggingface.co/YashDT/ministral-3b-toolrl-sft-seed2) |
  | Ministral 3 3B | GRPO (cold start) | [seed 0](https://huggingface.co/YashDT/ministral-3b-toolrl-grpo-seed0) |
  | Ministral 3 3B | GRPO, filtered prompts | [seed 0](https://huggingface.co/YashDT/ministral-3b-toolrl-grpo-filtered-seed0), [seed 1](https://huggingface.co/YashDT/ministral-3b-toolrl-grpo-filtered-seed1), [seed 2](https://huggingface.co/YashDT/ministral-3b-toolrl-grpo-filtered-seed2) |
  | Ministral 3 3B | SFT then GRPO | [seed 0](https://huggingface.co/YashDT/ministral-3b-toolrl-sft-grpo-seed0), [seed 1](https://huggingface.co/YashDT/ministral-3b-toolrl-sft-grpo-seed1), [seed 2](https://huggingface.co/YashDT/ministral-3b-toolrl-sft-grpo-seed2) |
  | Qwen2.5-3B | SFT | [seed 0](https://huggingface.co/YashDT/qwen2.5-3b-toolrl-sft-seed0) |
  | Qwen2.5-3B | GRPO (cold start) | [seed 0](https://huggingface.co/YashDT/qwen2.5-3b-toolrl-grpo-seed0) |
  | Qwen2.5-3B | GRPO, filtered prompts | [seed 0](https://huggingface.co/YashDT/qwen2.5-3b-toolrl-grpo-filtered-seed0) |
- **Training curves:** reward curves are plotted from the saved logs in `results/summary/`. Training curves grouped by arm (reward and its parts, zero-variance share, entropy, SFT loss) are in the [W&B report](https://forge.coreweave.com/wandb/yashdt4321-university-of-california-berkeley/ministral-toolrl/reports/ministral-toolrl-SFT-vs-GRPO-for-tool-calling--VmlldzoxODM5MzkxNw?accessToken=pcw8jn2j1f4c2nd5ffa76tvnj0po14gkdcg1vvmyq0p23yjtag0rncgs3848l7me). Each run's logs and metrics are also saved in `results/<run>/` and in its Hugging Face repo.
- **Data and evaluation choices:** [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Layout

```
src/data      download, convert, split, overlap check
src/reward    parser and reward (format + correctness, binary variant)
src/train     sft.py, grpo.py, score_prompts.py
src/eval      local val, API-Bank, BFCL
src/report    aggregate.py, plots.py, diagnostics.py, qwen_diagnostics.py, summary_metrics.py, data_stats.py, wandb_curves.py
configs/      one YAML per arm
scripts/      run_arm.sh, cost_log.py, upload_hf.py, RunPod setup and queue scripts
results/      eval outputs, cost log, summary tables and plots (adapters are not committed)
```

## License

Code: MIT (`LICENSE`). Model adapters follow their base models: Ministral adapters are Apache-2.0; Qwen adapters are under the Qwen RESEARCH LICENSE AGREEMENT (`licenses/qwen-research/`, non-commercial). Datasets and benchmarks keep their own licenses.
