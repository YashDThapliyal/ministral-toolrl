# Ministral 3 3B tool calling: SFT vs GRPO

**How to read the numbers.** Each table says how many training seeds stand behind each number.
- **3 seeds:** `sft`, `sft_grpo` and `grpo_filtered` have three training runs each (seeds 0, 1, 2), reported as mean ± sample standard deviation.
- **Single-seed:** `grpo` (cold start on all prompts) and every Qwen run are labeled single-seed.
- **No seed:** the base models have no training and are decoded greedily.

Item-level 95% confidence intervals (paired bootstrap, `docs/ANALYSIS.md`) cover test-item sampling noise for one trained model, not variation between training seeds.

## Question

Does reinforcement learning with a verifiable reward (GRPO, ToolRL-style) improve tool calling for Mistral's smallest open model, Ministral 3 3B Instruct?

The secondary question concerns ToolRL (Qian et al., 2025). It reported that GRPO from a cold start beats SFT and beats SFT followed by GRPO. Does that hold for this model?

## Setup

- **Model:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` (revision `ef287ce`). LoRA rank 32, alpha 64, on the attention and MLP projections, BF16.
- **Data:** ToolRL's training mix (ToolACE, xLAM, Hammer): 3,276 training rows and 363 validation rows. 12.4% of training rows (407) have no gold call; the right answer there is plain text (`results/analysis/data_stats.json`).
- **Reward:** ToolRL's format reward (0 or 1) plus a correctness reward (-3 to 3) with partial credit for function names, parameter names and values. The model's native tool-call format replaces ToolRL's tags (`src/reward/reward.py`; deviations in `docs/DECISIONS.md`).
- **Arms:**
  - `base`: no training.
  - `sft`: TRL SFT, 2 epochs, lr 1e-4.
  - `grpo`: TRL GRPO from base. 8 generations per prompt, temperature 1.0, lr 1e-5, `beta = 0`, DAPO loss, group-scaled rewards, one epoch (819 steps), vLLM colocated.
  - `sft_grpo`: the same GRPO, starting from the SFT adapter of the same seed.
  - `grpo_filtered`: the same as `grpo`, trained only on the 1,478 prompts the base model passes on 1 to 7 of 8 samples. That is 369 steps.
- **Evaluation (greedy):**
  - **Local val:** exact match after normalization.
  - **API-Bank:** ToolRL's data and strict scoring, 597 items.
  - **BFCL v4:** single-turn, 3,641 items, function-calling mode through vLLM's tool parser.
- **Hardware and cost:** one A100 80GB on RunPod. Total spend is in `results/cost_log.csv` and in the README.

## Results

| Arm | Seeds | Local val exact match | API-Bank (strict) | API-Bank (normalized) | BFCL v4 single-turn (pooled) |
|---|---|---|---|---|---|
| Base | none (deterministic) | 66.94 | 61.98 | 68.17 | 76.22 |
| SFT | 3 | **81.18 ± 1.27** | **72.36 ± 0.60** | **73.31 ± 0.76** | 78.91 ± 1.14 |
| GRPO (cold start) | 1 | 76.58 | 58.29 | 64.66 | 76.49 |
| GRPO cold start, filtered prompts | 3 | 77.13 ± 0.55 | 63.21 ± 1.84 | 68.34 ± 1.98 | 78.96 ± 1.31 |
| SFT then GRPO | 3 | 79.80 ± 0.42 | 70.85 ± 3.07 | 71.75 ± 3.21 | **79.22 ± 1.72** |

Seed-matched gaps: the mean of per-seed gaps, with the range over seeds in brackets.

| Comparison | Seeds | Local val | API-Bank | BFCL pooled | BFCL irrelevance |
|---|---|---|---|---|---|
| SFT vs base | 3 | +14.2 [+13.5, +15.7] | +10.4 [+9.7, +10.9] | +2.7 [+1.8, +4.0] | -2.6 [-6.3, +0.4] |
| GRPO vs base | 1 | +9.6 | -3.7 | +0.3 | +0.4 |
| GRPO filtered vs base | 3 | +10.2 [+9.6, +10.7] | +1.2 [-0.8, +2.7] | +2.7 [+1.2, +3.5] | +2.5 [+0.5, +5.1] |
| SFT then GRPO vs SFT | 3 | -1.4 [-2.5, -0.6] | -1.5 [-5.0, +0.7] | +0.3 [-1.1, +1.4] | +5.7 [+4.7, +7.6] |
| GRPO filtered vs SFT | 3 | -4.0 [-5.5, -2.8] | -9.2 [-11.7, -7.9] | +0.1 [-0.6, +1.2] | +5.1 [+1.5, +11.4] |
| GRPO filtered vs GRPO | 1 (seed 0) | 0.0 | +6.4 | +3.2 | +1.5 |

Sources:
- `results/summary/table.md` and `results/summary/seed_gaps.json`, built by `python -m src.report.aggregate`.
- BFCL category breakdowns and ToolRL's published 3B rows are in `table.md`.
- Seed-0 bootstrap intervals are in `docs/ANALYSIS.md`.

### Findings

1. **SFT is the strongest and most stable arm.** It beats base on all three benchmarks in all three seeds, and its API-Bank accuracy varies by only ±0.6 across seeds. About half of its API-Bank gain is value typing: it emits `"40.7128"` as a string where the base model emits a number, which ToolRL's strict scorer rejects. On normalized values its gain over base is +5.1 (73.31 vs 68.17).
2. **Plain cold-start GRPO learns the training distribution but does not transfer (single-seed).** Local val improves by 9.6 points. BFCL is level with base (+0.3) and API-Bank is 3.7 points below base. The cause is diagnosed below: most prompt groups carried no learning signal.
3. **Training GRPO only on informative prompts makes it transfer to BFCL, but not to API-Bank (3 seeds).**
   - BFCL: `grpo_filtered` beats base in every seed (+1.2 to +3.5) and matches SFT (+0.1 on average), with half the steps of plain GRPO.
   - API-Bank: it gains only +1.2 over base on average, with one seed below base, and stays about 9 points below SFT.
   - Compared directly with plain GRPO (seed 0 only), it is +6.4 on API-Bank and +3.2 on BFCL, with the same local val.
4. **GRPO after SFT makes the model abstain more, consistently, at little cost (3 seeds).**
   - BFCL irrelevance accuracy rises over the matching SFT run in every seed (+4.7 to +7.6), with no net BFCL change (+0.3).
   - The large API-Bank drop seen at seed 0 (-5.0) did not replicate (+0.7, -0.2 on seeds 1 and 2).
5. **ToolRL's ordering does not reproduce on Ministral.**
   - ToolRL reports cold-start GRPO above both SFT and SFT then GRPO for Qwen2.5-3B and Llama-3.2-3B on API-Bank (Table 2; Qwen2.5-3B: GRPO cold start 67.00, SFT4k 50.92, SFT400+GRPO 62.48).
   - Here SFT is the best arm on API-Bank and local val. Cold-start GRPO trails it even with filtered prompts.
   - The Qwen sanity check below finds the same ordering on Qwen2.5-3B, one of ToolRL's own models. So this is a property of the pipeline and training recipe, not of Ministral.
6. **Seed variation is large relative to the effects.** Within one arm, BFCL pooled varies by up to 3.4 points across seeds and API-Bank by up to 6.0. Two seed-0 conclusions in an earlier draft (an API-Bank cost of GRPO after SFT, and a filtered-GRPO gain over base on API-Bank) did not survive seeds 1 and 2.

## What did not work

**Most GRPO groups had no learning signal (seed 0).**
- In 78.4% of prompt groups (`grpo`) and 85.8% (`sft_grpo`), all 8 completions received the same reward, so the group-normalized advantage was zero.
- In 325 of 819 steps (`grpo`) and 438 of 819 (`sft_grpo`), no group in the step had any variance.
- The zero-variance share rose during training as policy entropy fell from 0.20 to 0.07.
- Exact match on fresh training prompts rose from 0.64 to 0.76 in the first 50 steps, then stayed flat.
- In effect, GRPO trained on roughly 700 (`grpo`) and 470 (`sft_grpo`) of the 3,276 prompts.

No partial-credit gaming was found: correctness reward and exact match move together (r = 0.75), calls per completion stay flat, and completions get shorter. Details and plots: `docs/ANALYSIS.md`, `results/analysis/grpo_training_diagnostics.png`.

Filtering the prompts by base-model pass rate cut the zero-variance share in the first tenth of training from 0.59 (`grpo`) to 0.34, but it was back above 0.7 a third of the way through. Fixing the training signal for a whole epoch would need online resampling of uninformative groups, which TRL 1.18 does not provide.

## Qwen sanity check (single-seed)

Qwen2.5-3B-Instruct, a model ToolRL reports, went through the same pipeline: same data, reward, LoRA, hyperparameters, one-epoch schedule and evals. Only the model changes (`docs/DECISIONS.md` [08]). Filtered GRPO keeps a different number of prompts per model, so it trains 195 steps on Qwen (780 prompts) against 369 on Ministral (1,478 prompts). Every Qwen number is single-seed.

| Qwen2.5-3B | API-Bank (this pipeline) | API-Bank (ToolRL, published) | BFCL Non-Live AST (this pipeline, v4) | BFCL Non-Live AST (ToolRL, published, V3) | BFCL v4 pooled (this pipeline) |
|---|---|---|---|---|---|
| Base / Raw | 61.47 | 51.59 | 78.98 | 42.52 | 72.86 |
| SFT / SFT4k | **68.34** | 50.92 | 66.12 | 62.85 | 68.11 |
| GRPO cold start | 53.43 | **67.00** | **81.46** | **81.58** | **78.93** |
| GRPO cold start, filtered prompts | 64.66 | n/a | 80.67 | n/a | 77.84 |

Bold marks the best value in each column. ToolRL's BFCL Overall Acc is left out: it includes multi-turn and uses a different BFCL version and handler, so it is not comparable to anything here. Non-Live AST is the closest BFCL column, and it is still only loosely comparable (different BFCL version, handler and prompt format). Sources: `results/qwen_*_seed0/{apibank,bfcl}.json`, `results/reference/toolrl_published.json`.

- **On API-Bank, the pipeline does not reproduce ToolRL's result.** API-Bank uses the same data and scorer as ToolRL. Qwen shows the same ordering as Ministral: SFT above base above plain cold-start GRPO (SFT minus GRPO: +14.9 [11.4, 18.4], paired bootstrap in `results/analysis/qwen_diagnostics.json`). ToolRL reports cold-start GRPO 16 points above SFT.
- **On BFCL, cold-start GRPO beats SFT for Qwen, as in ToolRL**, but the mechanism differs:
  - The gain is abstention. Irrelevance accuracy rises 19.9 points, every other category together is flat (-0.1), and the 16 live_relevance items fall from 87.50 to 68.75.
  - That same abstention costs GRPO 8.0 points on API-Bank, where every item needs a call: it answers in plain text with no call attempt on 65 items (base: 0, though base has 43 outputs that fail to parse), and its most common reply begins "I need more information to proceed".
  - Qwen SFT loses 9.9 points outside the irrelevance categories, because it learned to write numbers and arrays as strings: 16% of the top-level argument values in the SFT targets (1,361 of 8,460) are numeric strings (`results/analysis/data_stats.json`).
- **Filtering by base-model pass rate helps Qwen as it helped Ministral.** It gains +11.2 on API-Bank over plain GRPO and +3.2 over base, keeps +5.0 on BFCL, and abstains less.
- **Base Qwen is much stronger here than ToolRL's raw model** (API-Bank 61.47 vs 51.59; BFCL Non-Live AST 78.98 vs 42.52). This pipeline uses the model's native tool-call template; ToolRL uses its own tag format.

**Conclusion.** "SFT beats cold-start GRPO on Ministral" is not a difference between model families: Qwen behaves the same way in this pipeline. The gap to ToolRL is more likely in the setup. The candidates:
1. The training recipe: LoRA for one epoch here, against ToolRL's full-parameter training for 15 epochs.
2. Native-format prompting, which leaves less to learn.
3. Prompt groups with no reward variance: 63% of Qwen's training prompts for the base model.
4. A reward that pays any text answer +4 on no-call items, which both models exploit by abstaining.

Full tables and bootstrap intervals: `docs/ANALYSIS.md` section 7.

## Limitations

- **Seeds:**
  - Three seeds for `sft`, `sft_grpo` and `grpo_filtered`.
  - One seed for `grpo` and for every Qwen run.
  - Item-level intervals understate the true uncertainty.
- **Scope:** two models at about 3B, and single-turn tool calls only. BFCL multi-turn, web search and memory categories are not run.
- **BFCL version:** this project uses BFCL v4 data in function-calling mode; ToolRL used BFCL V3 with a prompt-based handler. Only API-Bank uses the same data and scorer as ToolRL.
- **Training recipe:** ToolRL trains all parameters with verl (lr 1e-6, 512 prompts per batch, 4 rollouts, 15 epochs). This project trains LoRA for one epoch with TRL (lr 1e-5, 4 prompts x 8 generations per step).
- **API-Bank strict scoring** penalizes value types (number vs string). Both strict and normalized accuracy are reported.
- **Reward:** fixed to ToolRL's design. Its no-call items reward any text answer with +4 and any call with -3, which may push the model toward abstaining (finding 4).

## Next steps

- Online resampling of zero-variance groups (DAPO-style dynamic sampling).
- A lower reward weight on no-call items, as a separate ablation.
- More seeds for plain `grpo` and for the Qwen arms.
- A multi-turn version (BFCL multi-turn, tool results in context).

## Reproduce

See `README.md` and `RUNBOOK.md`. The diagnostics, tables and plots are rebuilt on CPU from the committed results:

```bash
uv run python -m src.report.diagnostics
uv run python -m src.report.aggregate
uv run python -m src.report.plots
```
