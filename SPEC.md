# ministral-toolrl: RL-training Ministral 3 3B for tool calling

**How to manage context:** follow `CLAUDE.md`. Phase status lives in `phases.json` (update it with `scripts/mark_phase.py`), working instructions live in `docs/phases/`, and this document is the reference. If a phase file and this spec conflict, the phase file wins; log the conflict in `docs/DECISIONS.md`.

## 1. Goal

Train Mistral's smallest open model, **Ministral 3 3B Instruct**, to make better tool calls using **GRPO** (reinforcement learning with a verifiable reward), and measure the gain on standard benchmarks.

The headline result is one row added to a known table:

| Model | Base | SFT | GRPO (cold start) | SFT then GRPO |
|---|---|---|---|---|
| Ministral 3 3B (ours) | ? | ? | ? | ? |

Published reference rows come from the ToolRL paper (Qian et al., 2025, arXiv 2504.13958), which used the same training data.

Secondary question: ToolRL reported that GRPO from a cold start generalizes better than SFT followed by GRPO. **Does that hold for Ministral?**

## 2. Non-goals (version 1)

- No multi-turn agent environments (AWM, tau2-bench, EvalForge). Possible version 2.
- No 8B or larger models. No multi-GPU training.
- No new algorithm. This is a careful application of a known recipe to a new model family.
- No teacher-model distillation beyond what is already in ToolRL's released SFT data (see Section 6).

## 3. Pipeline

```
ToolRL rlla_4k data
  -> convert to Mistral native tool-call format (src/data)
  -> train/val split (val is held out, never trained on)
  -> reward function (src/reward)       <- unit-tested, the core of the project
  -> training arms (src/train): SFT, GRPO cold start, SFT then GRPO
  -> evaluation (src/eval): local val set, BFCL single-turn, API-Bank
  -> results aggregation and report (src/report)
```

See `docs/diagrams/pipeline.svg`.

## 4. Model

- Primary: `mistralai/Ministral-3-3B-Instruct-2512`.
- The Instruct checkpoint ships in FP8. Training needs BF16 weights. Phase 01 must find or produce a BF16 copy (options: an existing BF16 conversion on Hugging Face such as Unsloth's uploads, dequantizing locally, or falling back to `Ministral-3-3B-Reasoning-2512` which ships in BF16). Record the choice in `docs/DECISIONS.md`.
- Ministral 3 is a vision-language model (3.4B language model + 0.4B vision encoder). Load it with the class the Transformers docs specify (`Mistral3ForConditionalGeneration` at time of writing) and the `mistral-common` tokenizer backend. Requires Transformers v5. Train only the language model with LoRA; never train the vision encoder.
- Local development proxy (Mac, CPU/MPS, no vLLM): a tiny instruct model with tool-calling support, for example `Qwen/Qwen2.5-0.5B-Instruct`. It exists only to make the pipeline run end to end locally. Results from it are never reported.

## 5. Output format

The model must emit **Mistral's native tool-call format**, the same format vLLM's `--tool-call-parser mistral` expects. No free-form reasoning text before the call.

- Build prompts with the model's own chat template, passing the available tools in the official `tools` field. Do not hand-roll prompt strings for Ministral.
- Phase 02 must confirm the exact token format by rendering one example through the tokenizer and recording it in `docs/DECISIONS.md` (the format differs across tokenizer versions).
- If the ground truth is "no tool call" (a plain text answer), the correct output is a text response with no tool call.

## 6. Data

- Source: ToolRL repo (`github.com/qiancheng0/ToolRL`, Apache-2.0), `dataset/rlla_4k` (processed RL set) and `dataset/rlla_4k_raw`. About 4K examples: about 2K ToolACE, 1K Hammer (masked), 1K xLAM.
- Convert each example to: `{id, source, messages, tools, gold_calls}` where `gold_calls` is a list of `{name, arguments}` (possibly empty).
- Split: 90% train, 10% validation, stratified by `source`, fixed seed 0. Validation is used for quick local evals and early checks only.
- SFT data: ToolRL's SFT data contains reasoning distilled from DeepSeek-R1. **We train SFT on the final answers only** (the tool calls or response), not the reasoning. This keeps the comparison fair against GRPO and avoids teacher outputs. Record this in the write-up.
- Never train on BFCL or API-Bank data. Check for overlap by exact match on function names plus query text and report the count.

## 7. Reward (the core of the project)

Implemented in `src/reward/` as pure functions with no model or GPU dependency, fully unit-tested.

`reward(completion_text, gold_calls) -> float`, plus a breakdown dict for logging.

1. **Parse.** Extract tool calls from the completion using the same rules as vLLM's Mistral parser. Malformed JSON, unknown structure, or text mixed in the wrong place means parse failure.
2. **Format reward** `R_format` in {0, 1}: 1 if the output parses and its structure is valid (tool call list, or a plain response when no call is expected).
3. **Correctness reward** `R_correct` in [-3, 3], following ToolRL's design (read their paper Section 3 and their reward code, then port it; Apache-2.0):
   - tool-name match between predicted and gold calls (set overlap),
   - parameter-name match per matched call,
   - parameter-value match per matched call (normalize types: "5" vs 5, whitespace, case where appropriate; argument order never matters),
   - calls are matched to gold calls by best assignment, not by position.
4. **Total** `R = R_format + R_correct`. If parsing fails, `R_correct` is the minimum.
5. **Binary variant** (ablation, optional arm): `R_binary = 1` if the parsed calls exactly match gold (after normalization), else 0.

Every reward component is logged separately (to local log files, see Section 11) so reward hacking or format collapse is visible.

## 8. Training arms

All arms: LoRA rank 32, alpha 64, dropout 0.05, targets attention and MLP projections of the language model. BF16. Seeds 0, 1, 2 (run in tiers, see Section 10).

| Arm | What | Notes |
|---|---|---|
| `base` | No training | Evaluation only |
| `sft` | TRL `SFTTrainer` on train split, final answers only | 2 epochs, lr 1e-4, loss on assistant tokens only |
| `grpo` | TRL `GRPOTrainer` from base (cold start) | Main arm |
| `sft_grpo` | GRPO starting from the `sft` adapter (merge, then new LoRA) | ToolRL comparison |
| `grpo_binary` | GRPO with the binary reward | Optional ablation |

GRPO settings (starting values, tune only if the pilot fails): 8 generations per prompt, temperature 1.0, max completion 512 tokens, max prompt 2048 tokens, no KL penalty (`beta=0`, as in ToolRL), lr 1e-5 for LoRA, 1 epoch over the train split, vLLM generation colocated on the same GPU, checkpoint every 50 steps, log every step.

All hyperparameters live in `configs/*.yaml`, one file per arm. Seed is a command-line override.

## 9. Evaluation

- **Local val** (`src/eval/local.py`): greedy decoding on the 10% validation split; reports format rate, exact-match rate, mean reward. Fast and cheap; used after every run.
- **BFCL** (Berkeley Function Calling Leaderboard): single-turn categories only (non-live and live AST). Use the official evaluator package from the Gorilla project. Serve the model with vLLM using the Mistral tool parser, or use BFCL's own local-model handler for Mistral models, whichever Phase 04 verifies works. Report BFCL's own category scores.
- **API-Bank**: levels used by ToolRL. Phase 04 locates the data and the evaluation script ToolRL used.
- Decoding: greedy. Report mean and spread across seeds when more than one seed exists.
- Comparisons: published BFCL leaderboard numbers and ToolRL's tables. Cite them; do not re-run other models.

## 10. Compute and run plan

- **Mac (M3 Pro, 18GB):** all code, unit tests, local end-to-end dry runs with the tiny proxy model. No large downloads to the Mac (low disk).
- **Free Colab (T4):** smoke tests only. Ministral loads in 4-bit, produces parseable tool calls, baseline on a val slice; tiny-model GRPO for a few steps to confirm the reward rises. Notebook: `notebooks/colab_smoke.ipynb`.
- **RunPod, 1x A100 80GB:** real runs, launched by the human, following `RUNBOOK.md`.

Run tiers (each gated on the previous one, and on a hard spend cap set in `.env` as `MAX_USD`):

1. `base` eval + `grpo` seed 0
2. `sft` seed 0
3. `sft_grpo` seed 0
4. `grpo` seeds 1 and 2
5. `sft` and `sft_grpo` seeds 1 and 2
6. optional `grpo_binary` seed 0

`scripts/cost_log.py` appends GPU hours and estimated dollars per run to `results/cost_log.csv`.

## 11. Accounts and secrets

- Keys: `HF_TOKEN` (download models, upload adapters) and `WANDB_API_KEY` (live dashboards, free tier). Both are **shell environment variables**.
- Logging goes to **both** Weights & Biases (project `ministral-toolrl`, one run per arm and seed, grouped by arm so seeds overlay) and local files (TensorBoard plus `metrics.jsonl`), which are saved into `results/<run_name>/` and uploaded with the adapter. If `WANDB_API_KEY` is missing, training still runs with local logging only and prints a warning. `LOGGER=both` (default) or `LOGGER=local`. Never write key values into any file, never print or log them.
- `.env` is optional and holds non-secret settings only (`MAX_USD`, `GPU_USD_PER_HOUR`, `LOGGER`, `WANDB_PROJECT`, `HF_REPO_PREFIX`). If `HF_REPO_PREFIX` is empty, the Hugging Face username is looked up from `HF_TOKEN` with `huggingface_hub.whoami()`. Adapter repos are created private and made public only at release.
- No Mistral API key, OpenAI key, or cloud credentials are used anywhere.

## 12. Deliverables

- Public GitHub repo with README (results table, how to reproduce, cost).
- LoRA adapters on Hugging Face, one per arm and seed, with model cards.
- A public W&B report comparing arms and seeds, plus reward curve plots generated from the saved logs (so results do not depend on W&B).
- `results/` with all eval JSON, the aggregated table, and plots.
- `REPORT.md`: a short write-up (question, setup, results, what failed, limitations).

## 13. Repository layout

```
src/
  data/       download.py, convert.py, split.py, overlap.py
  reward/     parse.py, reward.py
  train/      common.py, sft.py, grpo.py
  eval/       local.py, bfcl.py, apibank.py
  report/     aggregate.py, plots.py
configs/      base.yaml, sft.yaml, grpo.yaml, sft_grpo.yaml, grpo_binary.yaml, dev_tiny.yaml
scripts/      mark_phase.py, cost_log.py, runpod_setup.sh, run_arm.sh, stop_check.sh, protect_files.sh
notebooks/    colab_smoke.ipynb
tests/        unit tests (reward has the most)
results/      eval outputs, cost_log.csv (committed); checkpoints are not committed
```
