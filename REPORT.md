# Ministral 3 3B tool calling: SFT vs GRPO (draft)

**Status: draft on seed-0 results.** Every number in this report comes from **one training run per arm (single-seed)** unless a table says otherwise. The base model has no training and is decoded greedily, so its numbers have no seed. Item-level 95% confidence intervals (paired bootstrap, `docs/ANALYSIS.md`) show test-set sampling noise for these particular trained models. They do not show variation between training seeds. Seeds 1 and 2 for `sft`, `sft_grpo` and `grpo_filtered` are running; multi-seed numbers will be labeled with their seed count.

## Question

Does reinforcement learning with a verifiable reward (GRPO, ToolRL-style) improve tool calling for Mistral's smallest open model, Ministral 3 3B Instruct? Secondary question: ToolRL (Qian et al., 2025) reported that GRPO from a cold start generalizes better than SFT followed by GRPO. Does that hold for this model?

## Setup

- **Model:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` (revision `ef287ce`), LoRA rank 32, alpha 64, on attention and MLP projections, BF16.
- **Data:** ToolRL's training mix (ToolACE, xLAM, Hammer), 3,276 training rows and 363 validation rows. 12.4% of training rows (407) have no gold call; the right answer there is plain text.
- **Reward:** ToolRL's format reward (0 or 1) plus correctness reward (-3 to 3) with partial credit for function names, parameter names and values. Mistral's native `[TOOL_CALLS]name[ARGS]{...}` format replaces ToolRL's tags (`src/reward/reward.py`, deviations in `docs/DECISIONS.md`).
- **Arms:**
  - `base`: no training.
  - `sft`: TRL SFT, 2 epochs, lr 1e-4.
  - `grpo`: TRL GRPO from base. 8 generations per prompt, temperature 1.0, lr 1e-5, `beta = 0`, DAPO loss, group-scaled rewards, one epoch (819 steps), vLLM colocated.
  - `sft_grpo`: the same GRPO, starting from the SFT adapter.
- **Evaluation (greedy):**
  - **Local val:** exact match after normalization.
  - **API-Bank:** ToolRL's data and strict scoring, 597 items.
  - **BFCL v4:** single-turn, 3,641 items, function-calling mode through vLLM's Mistral tool parser.
- **Hardware and cost:** one A100 80GB on RunPod. Seed-0 runs and setup logged $21.96 in total (`results/cost_log.csv`).

## Results (all single-seed)

| Arm | Local val exact match | API-Bank (strict) | API-Bank (normalized values) | BFCL v4 single-turn (pooled) |
|---|---|---|---|---|
| Base | 66.94 | 61.98 | 68.17 | 76.22 |
| SFT | **80.44** | **72.53** | **73.37** | 80.20 |
| GRPO (cold start) | 76.58 | 58.29 | 64.66 | 76.49 |
| SFT then GRPO | 79.89 | 67.50 | 68.34 | **80.80** |
| GRPO cold start, filtered prompts | 76.58 | 64.66 | 70.02 | 79.73 |

Source: `results/summary/table.md` (built by `python -m src.report.aggregate`). BFCL breakdowns and ToolRL's published 3B rows are in the same file.

Paired bootstrap gaps over evaluation items (points, 95% CI, single-seed models):

| Comparison | Local val | API-Bank | BFCL pooled |
|---|---|---|---|
| SFT vs base | +13.5 [9.4, 17.9] | +10.6 [7.0, 14.1] | +4.0 [2.8, 5.2] |
| GRPO vs base | +9.6 [5.5, 13.8] | -3.7 [-6.4, -1.0] | +0.3 [-1.0, 1.6] |
| SFT then GRPO vs SFT | -0.6 [-2.8, 1.7] | -5.0 [-7.2, -3.0] | +0.6 [-0.2, 1.4] |
| GRPO vs SFT | -3.9 [-6.9, -0.8] | -14.2 [-17.6, -11.1] | -3.7 [-4.7, -2.7] |
| GRPO filtered vs GRPO | 0.0 [-2.8, 2.8] | +6.4 [3.9, 9.1] | +3.2 [2.3, 4.2] |
| GRPO filtered vs base | +9.6 [5.5, 13.8] | +2.7 [0.5, 5.0] | +3.5 [2.4, 4.6] |
| GRPO filtered vs SFT | -3.9 [-6.9, -0.8] | -7.9 [-10.9, -4.9] | -0.5 [-1.4, 0.5] |

What the seed-0 runs show:

1. **SFT is the strongest arm.** It beats base on all three benchmarks. About half of its API-Bank gain is value typing: it emits `"40.7128"` as a string where the base model emits a number, which ToolRL's strict scorer rejects. On normalized values its gain over base is +5.2 [2.2, 8.4].
2. **Cold-start GRPO learns the training distribution but does not transfer.** It improves local val by 9.6 points. On BFCL it is level with base overall: it gains on the non-live parallel categories and loses on live_multiple (-4.2 [-6.8, -1.5]). On API-Bank it is 3.7 points below base. Its losses are concentrated at level 3, where it often answers "I'm sorry, but I currently don't have the tools..." instead of calling.
3. **GRPO after SFT shifts the model toward abstaining.** BFCL irrelevance accuracy rises (+4.7 [3.5, 6.1] over SFT, pooled over 1,124 items). API-Bank, where every item needs a call, drops 5.0 points, through a refusal template learned from the training data ("The given question lacks the parameters..."). The two effects roughly cancel on BFCL overall (+0.6 [-0.2, 1.4]).
4. **Training cold-start GRPO only on informative prompts fixes most of its transfer problem.** `grpo_filtered` keeps only the 1,478 prompts where the base model passed some but not all of 8 samples. It matches `grpo` on local val (76.58 both), and beats it on API-Bank by +6.4 and on BFCL by +3.2. That puts it above base on both benchmarks and level with SFT on BFCL (-0.5 [-1.4, 0.5]), using 369 steps instead of 819. It is still 7.9 points below SFT on API-Bank. Its extra-call rate on API-Bank fell from 16.8% to 3.7%.
5. **ToolRL's ordering does not reproduce on this model at seed 0.** ToolRL found cold-start GRPO above both SFT and SFT then GRPO for Qwen2.5-3B and Llama-3.2-3B on API-Bank (Table 2 of the paper; e.g. Qwen2.5-3B: GRPO cold start 67.00, SFT4k 50.92, SFT400+GRPO 62.48). Here cold-start GRPO is the weakest arm on API-Bank. Two caveats apply: Ministral's base model is already much stronger on API-Bank (61.98) than ToolRL's raw Qwen2.5-3B (51.59), and this comparison rests on one seed per arm.

## What did not work

**Most GRPO groups had no learning signal.** In 78.4% of prompt groups (`grpo`) and 85.8% (`sft_grpo`), all 8 completions received the same reward, so the group-normalized advantage was zero. In 325 of 819 steps (`grpo`) and 438 of 819 (`sft_grpo`), no group in the step had any variance. The zero-variance share rose during training as policy entropy fell from 0.20 to 0.07. Exact match on fresh training prompts rose from 0.64 to 0.76 in the first 50 steps and then stayed flat. In effect, GRPO trained on roughly 700 (`grpo`) and 470 (`sft_grpo`) of the 3,276 prompts. No partial-credit gaming was found: correctness reward and exact match move together (r = 0.75), calls per completion stay flat, and completions get shorter. Details and plots: `docs/ANALYSIS.md`, `results/analysis/grpo_training_diagnostics.png`.

The follow-up experiment tested this directly. It scored every training prompt with the base model (8 samples) and reran cold-start GRPO only on prompts the base model sometimes passes and sometimes fails (pass rate in [0.125, 0.875]); everything else was unchanged (`configs/grpo_filtered.yaml`).

- **Training signal:** the zero-variance share fell to 0.34 at the start but was back above 0.7 a third of the way through, as the policy learned the kept prompts and entropy fell.
- **Transfer:** improved anyway (finding 4).
- **Caveat:** one seed per arm. Seeds 1 and 2 are running.

## Limitations

- **Seeds:** one training run per arm. Item-level intervals understate the true uncertainty.
- **Scope:** one model at one size, single-turn tool calls only. BFCL multi-turn, web search and memory categories are not run.
- **BFCL version:** this project uses BFCL v4 data in function-calling mode; ToolRL used BFCL V3 with a prompt-based handler. Only API-Bank uses the same data and scorer as ToolRL.
- **API-Bank strict scoring** penalizes value types (number vs string). Both strict and normalized accuracy are reported.
- **Training data:** the GRPO reward is fixed to ToolRL's design. Its no-call items reward any text answer with +4 and any call with -3, which may push the model toward abstaining.

## Next steps

- Seeds 1 and 2 for `sft`, `sft_grpo` and `grpo_filtered` (running).
- If filtering helps: online resampling of zero-variance groups (DAPO-style dynamic sampling), which TRL 1.18 does not provide.
- A lower reward weight on no-call items, as a separate ablation.
- A multi-turn version (BFCL multi-turn, tool results in context).

## Reproduce

See `README.md` and `RUNBOOK.md`. The diagnostics and tables are rebuilt on CPU from the committed results:

```bash
uv run python -m src.report.diagnostics
uv run python -m src.report.aggregate
uv run python -m src.report.plots
```
