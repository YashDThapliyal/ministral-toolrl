# Phase 05: Training scripts

**Runs on:** Mac (local dry runs with the tiny model). **SPEC sections to read:** 8, 10.

## Goal
SFT and GRPO training scripts for every arm, driven by YAML configs, verified end to end locally with the tiny model.

## Tasks
1. `src/train/common.py`: load model and tokenizer per config (Ministral class and `mistral-common` tokenizer on GPU, tiny model on Mac), build LoRA config (language model only, never the vision encoder), logger setup (W&B plus TensorBoard plus a `metrics.jsonl` writer; W&B runs named `<arm>-s<seed>` and grouped by arm; falls back to local-only with a warning if `WANDB_API_KEY` is missing), seed handling, checkpoint and adapter saving.
2. `src/train/sft.py`: TRL `SFTTrainer` on the SFT view (final answers only), loss on assistant tokens only.
3. `src/train/grpo.py`: TRL `GRPOTrainer` with the Phase 03 reward adapter(s). Log every reward component separately. Support `init_adapter` for the `sft_grpo` arm (merge SFT adapter, then fresh LoRA). Support `reward: total | binary`.
4. Configs: `configs/{base,sft,grpo,sft_grpo,grpo_binary,dev_tiny}.yaml` with the values in SPEC Section 8. `dev_tiny.yaml` uses the tiny proxy model, `use_vllm: false`, a few steps, 2 generations.
5. `make dry-run`: SFT for 5 steps, then GRPO for 5 steps, with the tiny model on the Mac, logging to local files and W&B in offline mode (`WANDB_MODE=offline`), then runs local eval on 20 val items from the saved adapter.
6. Generation-length check: on the tiny model, confirm completions stop at the tool call (no runaway text) and that `max_completion_length` truncation is counted as a format failure.
7. Tests for config loading, LoRA target selection (assert no vision-encoder modules are targeted, using a mocked module list), and reward adapter wiring.

## Acceptance checks
- `make dry-run` completes on the Mac.
- `metrics.jsonl` and TensorBoard logs show separate reward components.
- `scripts/plot_run.py <run_dir>` makes a reward-curve PNG from `metrics.jsonl` (useful for checking runs without any web dashboard).
- A saved adapter loads and evaluates.

## Fallback
If TRL's current GRPO API differs from the docs, follow the installed version's API and pin it. Record the TRL version in `docs/DECISIONS.md`.

## Handoff notes
Exact commands per arm, pinned library versions, memory notes for the A100.

## Commit
`feat: phase 05 - training scripts and local dry run`
