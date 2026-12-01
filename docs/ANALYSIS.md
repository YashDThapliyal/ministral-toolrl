# Seed-0 diagnostics

All numbers below come from `results/analysis/diagnostics.json`, produced on CPU from the saved seed-0 logs and predictions by:

```bash
uv run python -m src.report.diagnostics --boot 10000
```

Every result is **single-seed** (one training run per arm). Confidence intervals are 95% paired bootstrap intervals over evaluation items (10,000 resamples). They capture test-item sampling noise for these particular trained models. They do **not** capture variation between training seeds, so a gap whose interval excludes zero can still disappear on another seed.

Arms: `base` (no training), `sft` (LoRA SFT on the 3,276 training rows), `grpo` (GRPO from base), `sft_grpo` (GRPO starting from the SFT adapter). Both GRPO arms use the same config: 8 generations per prompt, 4 prompts per optimizer step, 819 steps, one epoch, fine-grained reward (format in {0, 1} plus correctness in [-3, 3]), `scale_rewards: group`, `beta: 0`.

## Summary

1. **Most GRPO groups carried no learning signal.** Groups with zero reward variance made up 78.4% of all groups for `grpo` and 85.8% for `sft_grpo`. In 325 of 819 steps (`grpo`) and 438 of 819 steps (`sft_grpo`), all four groups had zero variance, so those steps produced no gradient. The zero-variance fraction rose over training while policy entropy fell by roughly two thirds.
2. **The GRPO gains came early and then stalled.** On the training prompts (each seen once), `grpo` exact match went from 0.641 (steps 1 to 25) to 0.757 (steps 26 to 50), then averaged 0.737 over steps 101 to 819. `sft_grpo` was flat at about 0.89.
3. **No sign of partial-credit gaming.** Correctness reward and exact match move together (r = 0.75 and 0.76). Calls per completion stay flat at about 1.5, and completions get shorter. On local val, the over-call rate barely moves (`grpo` 2.2% vs `base` 1.9%).
4. **API-Bank regressions after GRPO come from refusing to call, not from wrong arguments.** For `sft_grpo` vs `sft`, the gap is -5.0 points [-7.2, -3.0]: 36 items lost and 6 gained. `no_call` errors grew from 18 to 30, mostly through a learned "The given question lacks the parameters..." refusal. For `grpo` vs `base`, the gap is -3.7 points [-6.4, -1.0], with `no_call` errors rising from 10 to 26, mostly at level 3.
5. **The BFCL gain for `sft_grpo` is the same behavior seen from the other side.** It is more willing to abstain. Pooled irrelevance accuracy improved by +4.7 points over `sft` [3.5, 6.1]. On the 16 live_relevance items, where it should call, it dropped from 93.75 to 75.0. Across all categories pooled, `sft_grpo` vs `sft` is +0.6 [-0.2, 1.4], which is not distinguishable from zero.
6. **A large share of the SFT gain on API-Bank is value typing, not tool use.** The strict scorer (ToolRL's `==`) fails `40.7128` against gold `"40.7128"`. On normalized accuracy, the `sft` vs `base` gap shrinks from +10.6 to +5.2, and `sft_grpo` vs `base` falls to +0.2 [-2.9, 3.2].

## 1. Zero-variance GRPO groups

TRL logs `frac_reward_zero_std` per step: the fraction of the step's prompt groups (4 groups of 8 completions) whose 8 rewards are identical. Under group-normalized advantages, such a group has zero advantage for every completion and contributes nothing to the policy gradient.

| | `grpo` | `sft_grpo` |
|---|---|---|
| Mean fraction of groups with zero variance | 0.784 | 0.858 |
| Steps 1 to 25 | 0.510 | 0.730 |
| Last 10% of steps | 0.836 | 0.889 |
| Steps where all 4 groups had zero variance (no gradient) | 325 / 819 | 438 / 819 |
| Estimated prompts that produced a gradient (3,276 x (1 - mean)) | about 708 | about 465 |
| Entropy, first 10% to last 10% | 0.204 to 0.070 | 0.131 to 0.054 |
| Correlation between zero-variance fraction and exact match, per step | 0.38 | 0.45 |

The positive correlation with exact match says that most zero-variance groups are groups where all 8 samples are already correct. The logs record only aggregates, so the split between "all correct" and "all wrong" groups cannot be measured exactly from them. Measuring it needs a generation pass over the training prompts with the starting policy (this is what the modified config below does).

Effectively, `grpo` learned from about a fifth of the training prompts and `sft_grpo` from about a seventh, while SFT used all 3,276. The rising zero-variance fraction alongside collapsing entropy means the policy samples less diversely as training proceeds, so even prompts it gets partly right stop producing a signal.

Plot: `results/analysis/grpo_training_diagnostics.png`.

## 2. Reward components and partial credit

Training-log means by window (each training prompt is seen once, so these are on prompts the policy has not trained on yet):

| `grpo` | steps 1 to 25 | 26 to 50 | 51 to 100 | 101 to 819 | 720 to 819 |
|---|---|---|---|---|---|
| exact match | 0.641 | 0.757 | 0.716 | 0.737 | 0.764 |
| format reward | 0.922 | 0.963 | 0.957 | 0.959 | 0.959 |
| correctness reward | 1.997 | 2.490 | 2.253 | 2.377 | 2.421 |

| `sft_grpo` | steps 1 to 25 | 26 to 50 | 51 to 100 | 101 to 819 | 720 to 819 |
|---|---|---|---|---|---|
| exact match | 0.851 | 0.894 | 0.900 | 0.895 | 0.893 |
| format reward | 0.981 | 0.995 | 0.989 | 0.985 | 0.978 |
| correctness reward | 2.708 | 2.859 | 2.786 | 2.772 | 2.742 |

Partial-credit gaming would show up as correctness reward rising while exact match stays flat, or as the policy emitting extra calls to collect name-overlap credit. Neither happens:

- The per-step correlation between correctness reward and exact match is 0.754 (`grpo`) and 0.759 (`sft_grpo`).
- Predicted calls per completion: `grpo` 1.51 in the first tenth, 1.51 in the last; `sft_grpo` 1.54 to 1.50.
- Mean completion length fell from 59.6 to 52.3 tokens (`grpo`) and 56.1 to 53.6 tokens (`sft_grpo`). Truncation stayed under 0.6% of completions.

On local val (363 items: 317 with gold calls, 46 where the correct answer is plain text):

| Arm | exact match | partial-credit rate (call items) | over-call | under-call | no call on a call item | correct abstention (46 items) |
|---|---|---|---|---|---|---|
| base | 66.94 | 28.1% | 1.9% | 1.9% | 5.7% | 76.09 |
| sft | 80.44 | 18.9% | 1.9% | 1.6% | 0.6% | 80.43 |
| grpo | 76.58 | 22.1% | 2.2% | 1.6% | 1.6% | 82.61 |
| sft_grpo | 79.89 | 19.6% | 2.2% | 0.6% | 1.6% | 86.96 |

Local val exact-match gaps: `sft` - `base` +13.5 [9.4, 17.9]; `grpo` - `base` +9.6 [5.5, 13.8]; `sft_grpo` - `sft` -0.6 [-2.8, 1.7]; `grpo` - `sft` -3.9 [-6.9, -0.8].

One reward-shaped behavior shows up outside the training distribution. On API-Bank, where every prompt ends with "please only make one tool call", `grpo` emits more than one call on 16.8% of items, against 5.2% for `base`, 1.7% for `sft` and 3.7% for `sft_grpo`. A typical case is chaining `GetUserToken` and then a second call with a placeholder token. ToolRL's API-Bank scorer accepts an item when any predicted call matches, so the extra calls themselves cost nothing on this benchmark. They do show the instruction being ignored. 43% of training rows have more than one gold call (1,402 of 3,276), which plausibly rewards emitting several calls.

## 3. API-Bank

597 items (level 1: 399, level 2: 67, level 3: 131). None were skipped. Each item has exactly one gold call.

Error type per item (first matching rule: parse error, no call, wrong function name, value formatting only, missing parameter, extra parameter, wrong value):

| Error type | base | sft | grpo | sft_grpo |
|---|---|---|---|---|
| correct (strict) | 370 | 433 | 348 | 403 |
| wrong value | 148 | 92 | 134 | 109 |
| value formatting only (correct after normalization) | 37 | 5 | 38 | 5 |
| no call (text answer) | 10 | 18 | 26 | 30 |
| wrong function name | 12 | 30 | 17 | 30 |
| missing parameter | 8 | 10 | 20 | 10 |
| extra parameter | 12 | 9 | 14 | 9 |
| parse error | 0 | 0 | 0 | 1 |
| strict accuracy | 61.98 | 72.53 | 58.29 | 67.50 |
| normalized accuracy | 68.17 | 73.37 | 64.66 | 68.34 |

Notable patterns:

- **Value formatting.** 34 of the `base` level-3 failures are numbers emitted as JSON numbers where the gold has strings (`"latitude": 40.7128` vs `"40.7128"`). `grpo` keeps this (33 at level 3). SFT removes it (3).
- **Year substitution.** Among wrong values, the prediction differs from gold only in the year (`2024-10-15` for `2023-10-15`) for `base` 15, `sft` 1, `grpo` 22 and `sft_grpo` 0 items.
- **Refusals.** The most common `no_call` openings are, for `grpo`, "I'm sorry, but I currently don't have th..." (20 items). For `sft_grpo` they are "The given question lacks the parameters ..." (12) and "The given question lacks the required ar..." (5). That second template comes from the training data: of the 407 no-call SFT targets in `data/processed/sft_train.jsonl`, 24 start with "The given question lacks". SFT learned the template and GRPO increased its use.

Paired bootstrap gaps (strict accuracy, points, 95% CI, items won / lost):

| Comparison | all 597 | level 1 (399) | level 2 (67) | level 3 (131) |
|---|---|---|---|---|
| sft - base | +10.6 [7.0, 14.1] (91 / 28) | +6.0 [2.3, 9.8] | +9.0 [0.0, 19.4] | +25.2 [16.0, 34.4] |
| grpo - base | -3.7 [-6.4, -1.0] (21 / 43) | -2.8 [-6.0, 0.5] | +1.5 [-3.0, 6.0] | -9.2 [-16.0, -3.1] |
| sft_grpo - base | +5.5 [2.2, 9.1] (71 / 38) | +1.5 [-1.8, 4.8] | +4.5 [-4.5, 13.4] | +18.3 [7.6, 29.0] |
| sft_grpo - sft | -5.0 [-7.2, -3.0] (6 / 36) | -4.5 [-7.0, -2.0] | -4.5 [-10.4, 0.0] | -6.9 [-12.2, -1.5] |
| grpo - sft | -14.2 [-17.6, -11.1] (15 / 100) | -8.8 [-12.5, -5.0] | -7.5 [-16.4, 0.0] | -34.4 [-42.8, -26.7] |

On normalized accuracy: `sft` - `base` +5.2 [2.2, 8.4]; `grpo` - `base` -3.5 [-6.4, -0.7]; `sft_grpo` - `base` +0.2 [-2.9, 3.2]; `sft_grpo` - `sft` -5.0 [-7.2, -3.0]. The two GRPO regressions hold under both scorers. The SFT gain is about half as large once value typing is forgiven. The `sft_grpo` gain over `base` disappears.

## 4. BFCL by category

BFCL v4 single-turn, 3,641 items, accuracy in percent:

| Category | n | base | sft | grpo | sft_grpo |
|---|---|---|---|---|---|
| irrelevance | 240 | 75.42 | 78.33 | 77.50 | 82.50 |
| live_irrelevance | 884 | 73.30 | 73.08 | 73.30 | 77.94 |
| live_relevance | 16 | 93.75 | 93.75 | 100.00 | 75.00 |
| live_simple | 258 | 71.71 | 81.40 | 75.58 | 78.29 |
| live_multiple | 1053 | 70.18 | 75.59 | 66.00 | 75.02 |
| live_parallel | 16 | 75.00 | 87.50 | 31.25 | 75.00 |
| live_parallel_multiple | 24 | 70.83 | 75.00 | 79.17 | 79.17 |
| simple_python | 400 | 92.75 | 92.75 | 93.25 | 93.00 |
| simple_java | 100 | 51.00 | 66.00 | 62.00 | 62.00 |
| simple_javascript | 50 | 48.00 | 74.00 | 62.00 | 62.00 |
| multiple | 200 | 93.00 | 96.00 | 94.50 | 94.50 |
| parallel | 200 | 88.50 | 94.00 | 93.50 | 93.50 |
| parallel_multiple | 200 | 84.50 | 89.50 | 89.50 | 89.50 |
| all pooled | 3641 | 76.22 | 80.20 | 76.49 | 80.80 |

Abstention categories. On irrelevance items any call is a failure. On live_relevance a call is required.

| Items where the model emitted a call | base | sft | grpo | sft_grpo |
|---|---|---|---|---|
| irrelevance (240) | 60 | 52 | 54 | 42 |
| live_irrelevance (884) | 237 | 238 | 236 | 195 |
| live_relevance (16) | 15 | 15 | 16 | 12 |

Paired bootstrap gaps (points, 95% CI):

| Comparison | irrelevance pooled (1124) | abstention pooled (1140) | live_multiple (1053) | all pooled (3641) |
|---|---|---|---|---|
| sft - base | +0.4 [-1.8, 2.7] | +0.4 [-1.8, 2.6] | +5.4 [2.9, 8.0] | +4.0 [2.8, 5.2] |
| grpo - base | +0.4 [-1.7, 2.5] | +0.5 [-1.6, 2.6] | -4.2 [-6.8, -1.5] | +0.3 [-1.0, 1.6] |
| sft_grpo - base | +5.2 [2.9, 7.4] | +4.8 [2.6, 7.0] | +4.8 [2.3, 7.5] | +4.6 [3.4, 5.9] |
| sft_grpo - sft | +4.7 [3.5, 6.1] | +4.4 [3.2, 5.7] | -0.6 [-2.1, 1.0] | +0.6 [-0.2, 1.4] |
| grpo - sft | 0.0 [-1.6, 1.7] | +0.1 [-1.5, 1.8] | -9.6 [-12.1, -7.2] | -3.7 [-4.7, -2.7] |

Reading:

- The `sft_grpo` BFCL advantage is entirely an abstention shift: fewer calls on irrelevant prompts, and also fewer on the live_relevance prompts that need one (12 of 16 vs 15 of 16). With n = 16 the live_relevance drop is not reliable on its own. It does match the API-Bank `no_call` increase, though.
- SFT alone does not change abstention on BFCL (+0.4, CI spans zero).
- `grpo` (from base) improves the non-live AST categories about as much as SFT does (parallel +5.0 [0.5, 10.0], parallel_multiple +5.0 [0.5, 9.5]) but loses on live_multiple (-4.2) and on the 16 live_parallel items (31.25 vs 75.0). Overall it is flat against `base`.

## 5. Filtered-prompt GRPO (`grpo_filtered`, seed 0, single-seed)

This experiment followed from the diagnostics above. It reruns cold-start GRPO with one change: the training prompt set.

### Scoring and filter

**Scoring** (`results/prompt_scores_base/summary.json`): every training prompt got 8 samples from the base model with GRPO's sampling settings, scored with the training reward and parser. The pass is took 548 s on one A100 SXM.

| Base-model passes out of 8 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Prompts | 760 | 209 | 139 | 127 | 159 | 172 | 258 | 414 | 1,038 |

- Mean pass rate: 0.577.
- 1,256 prompts (38%) had zero fine-grained reward spread over their 8 samples, so they could not produce a GRPO gradient at the start of training.
- Of the 760 prompts that never passed, 542 still had varied partial-credit rewards. The pass-rate rule drops them anyway (DECISIONS [08]).

**Filter** (`results/prompt_scores_base/filter.json`): it kept the 1,478 prompts with pass rate in [0.125, 0.875] (ToolACE 567, xLAM 593, Hammer 318). 135 of them (9.1%) are no-call items, against 12.4% in the full set.

`grpo_filtered` trained one epoch on the filtered set: 369 steps instead of 819, in 3,631 s (`train_summary.json`). Every other setting matches `grpo`.

### Training signal

| | `grpo` (all prompts) | `grpo_filtered` |
|---|---|---|
| Mean fraction of groups with zero reward variance | 0.784 | 0.718 |
| First 10% of steps | 0.595 | 0.345 |
| Last 10% of steps | 0.836 | 0.813 |
| Steps where all 4 groups had zero variance | 325 / 819 | 120 / 369 |
| Entropy, first 10% to last 10% | 0.204 to 0.070 | 0.371 to 0.146 |
| Exact match on training samples, first 10% to last 10% | 0.717 to 0.769 | 0.643 to 0.872 |

The filter cut the zero-variance share in the first tenth of training from 0.59 (plain `grpo`) to 0.34. The policy then learned the kept prompts within about a third of the epoch, and the share climbed back above 0.7 by the third tenth of training. Calls per completion rose from 1.57 to between 1.68 and 1.86 in the middle of training, then fell to 1.48 in the last tenth. Correctness reward and exact match again move together (r = 0.78), so there is still no sign of partial-credit gaming.

### Evaluation

Single-seed results; gaps are paired bootstrap over items (95% CI, items won / lost):

| Comparison | Local val | API-Bank strict | API-Bank normalized | BFCL pooled | BFCL live_multiple |
|---|---|---|---|---|---|
| grpo_filtered - base | +9.6 [5.5, 13.8] | +2.7 [0.5, 5.0] (32 / 16) | +1.8 [-0.5, 4.2] | +3.5 [2.4, 4.6] | +5.0 [2.9, 7.2] |
| grpo_filtered - grpo | 0.0 [-2.8, 2.8] | +6.4 [3.9, 9.1] (51 / 13) | +5.4 [2.7, 8.0] | +3.2 [2.3, 4.2] | +9.2 [6.9, 11.6] |
| grpo_filtered - sft | -3.9 [-6.9, -0.8] | -7.9 [-10.9, -4.9] (20 / 67) | -3.4 [-5.9, -0.8] | -0.5 [-1.4, 0.5] | -0.4 [-2.5, 1.6] |

Accuracy: local val 76.58, API-Bank 64.66 strict and 70.02 normalized, BFCL pooled 79.73.

- **Same local val, better transfer.** On the in-distribution validation set, `grpo_filtered` matches `grpo` exactly (76.58), with 13 items won and 13 lost. On both benchmarks it is clearly better than `grpo` and than base. On BFCL it is level with SFT (-0.5, CI spans zero). On API-Bank it is still 7.9 points below SFT. About half of that gap is value typing: 26 level-3 value-formatting failures remain, against 3 for SFT.
- **The `grpo` failure modes on API-Bank are mostly gone:**
  - Multi-call rate: 3.7% (`grpo` 16.8%).
  - Year-substitution errors: 2 (`grpo` 22).
  - `no_call` errors: 22 (`grpo` 26). Level-3 accuracy is 11.5 points above `grpo` [5.3, 18.3].
- **BFCL by category:**
  - Gains over `grpo`: live_multiple 75.21 vs 66.00, live_parallel 81.25 vs 31.25 (n = 16), live_simple 77.13 vs 75.58, irrelevance 80.83 vs 77.50.
  - Abstention (pooled over the three abstention categories): 75.96, between base (74.04) and `sft_grpo` (78.86). It calls on 15 of the 16 live_relevance items, the same as base and SFT.

A hypothesis consistent with these numbers: with all 3,276 prompts, about four in five groups carried no gradient. The remaining updates came from whichever prompts happened to vary, a smaller and less controlled subset. That subset may have produced the behaviors that hurt transfer (extra calls, guessed years, refusals at API-Bank level 3). The logs do not record which prompts the signal came from, so this is untested. With one seed per arm, the multi-seed runs have to confirm even the direction of the effect.

## 6. Multi-seed results (seeds 0, 1, 2)

Source: `results/summary/table.md` and `results/summary/seed_gaps.json` (`python -m src.report.aggregate`). `sft`, `sft_grpo` and `grpo_filtered` have three training seeds each. `base` is deterministic, and `grpo` (all prompts) has seed 0 only. Mean ± sample standard deviation across seeds:

| Arm | Seeds | Local val | API-Bank strict | API-Bank normalized | BFCL pooled | BFCL irrelevance (1,124) |
|---|---|---|---|---|---|---|
| base | 1 (deterministic) | 66.94 | 61.98 | 68.17 | 76.22 | 73.75 |
| sft | 3 | 81.18 ± 1.27 | 72.36 ± 0.60 | 73.31 ± 0.76 | 78.91 ± 1.14 | 71.14 ± 3.43 |
| grpo | 1 | 76.58 | 58.29 | 64.66 | 76.49 | 74.20 |
| grpo_filtered | 3 | 77.13 ± 0.55 | 63.21 ± 1.84 | 68.34 ± 1.98 | 78.96 ± 1.31 | 76.28 ± 2.32 |
| sft_grpo | 3 | 79.80 ± 0.42 | 70.85 ± 3.07 | 71.75 ± 3.21 | 79.22 ± 1.72 | 76.87 ± 3.94 |

Seed-matched gaps (mean of per-seed gaps, range over seeds). `sft_grpo` seed N starts from `sft` seed N:

| Comparison | Local val | API-Bank | BFCL pooled | BFCL irrelevance |
|---|---|---|---|---|
| sft - base | +14.2 [+13.5, +15.7] | +10.4 [+9.7, +10.9] | +2.7 [+1.8, +4.0] | -2.6 [-6.3, +0.4] |
| grpo_filtered - base | +10.2 [+9.6, +10.7] | +1.2 [-0.8, +2.7] | +2.7 [+1.2, +3.5] | +2.5 [+0.5, +5.1] |
| sft_grpo - base | +12.9 [+12.4, +13.2] | +8.9 [+5.5, +11.6] | +3.0 [+1.2, +4.6] | +3.1 [-1.4, +5.6] |
| sft_grpo - sft | -1.4 [-2.5, -0.6] | -1.5 [-5.0, +0.7] | +0.3 [-1.1, +1.4] | +5.7 [+4.7, +7.6] |
| grpo_filtered - sft | -4.0 [-5.5, -2.8] | -9.2 [-11.7, -7.9] | +0.1 [-0.6, +1.2] | +5.1 [+1.5, +11.4] |

The three seeds change several seed-0 readings:

- **SFT is the most reliable arm.** It beats base on every metric except BFCL irrelevance in all three seeds. API-Bank varies by only ±0.6 across seeds.
- **Filtered GRPO's BFCL result replicates; its API-Bank result does not.** On BFCL, `grpo_filtered` beats base in every seed (+1.2 to +3.5) and matches SFT on average (+0.1). On API-Bank, the seed-0 gain over base (+2.7) shrinks to +1.2 on average, with one seed below base (-0.8). Level 3 is the least stable cell: 40.46, 29.01 and 38.17 across seeds. Seed 1 falls back to the level-3 accuracy of unfiltered `grpo` (29.01).
- **SFT then GRPO consistently abstains more, but its API-Bank cost does not replicate.** BFCL irrelevance rises over the matching SFT seed in all three seeds (+4.7 to +7.6). The seed-0 API-Bank drop (-5.0) did not repeat (+0.7, -0.2), so the mean cost is -1.5. Calls on the 16 live_relevance items are unstable: 75.0, 100.0 and 68.75.
- **Seed spread is as large as many single-seed gaps.** BFCL pooled moves by up to 3.4 points between seeds of the same arm (`sft_grpo`: 77.40 to 80.80), and API-Bank by up to 6.0 (`sft_grpo`). Seed-0 conclusions in sections 1 to 5 that rest on gaps of a few points should be read with that in mind.

## 7. Qwen sanity check (Qwen2.5-3B-Instruct, all single-seed)

**Question.** ToolRL reports that cold-start GRPO beats SFT, including on Qwen2.5-3B-Instruct. Does our pipeline reproduce that ordering on the model they used? If it does, "SFT beats GRPO on Ministral" would be a difference between model families. If it does not, the result more likely comes from our setup.

**Setup.** Only the model changes (`configs/qwen_*.yaml`, DECISIONS [08]). Same data, reward, LoRA, hyperparameters, step counts and evals, one seed each. The unavoidable differences are the tool-call format (Qwen's `<tool_call>` blocks, parsed by the same rules), the chat template, the BFCL tool parser (`hermes`), and greedy decoding enforced on the BFCL server.

**Results.** Accuracy in percent, all single-seed. ToolRL's numbers are from arXiv 2504.13958v1. Their BFCL is V3 (prompt-based handler, Overall includes multi-turn), so only the category columns are loosely comparable.

| Model and arm | Seeds | API-Bank | BFCL pooled | BFCL Non-Live AST | BFCL Live | BFCL Relevance | BFCL Irrelevance |
|---|---|---|---|---|---|---|---|
| **Qwen2.5-3B, this pipeline** | | | | | | | |
| base | 1 | 61.47 | 72.86 | 78.98 | 69.58 | 87.50 | 65.66 |
| SFT | 1 | **68.34** | 68.11 | 66.12 | 63.43 | 87.50 | 72.42 |
| GRPO (cold start) | 1 | 53.43 | **78.93** | 81.46 | 68.99 | 68.75 | **85.59** |
| GRPO, filtered prompts | 1 | 64.66 | 77.84 | 80.67 | 70.17 | 75.00 | 80.52 |
| **Qwen2.5-3B, ToolRL published** | | | (V3 Overall) | | | | |
| Raw | – | 51.59 | 33.04 | 42.52 | 53.96 | 64.71 | 56.01 |
| SFT4k | – | 50.92 | 41.97 | 62.85 | 59.17 | 77.78 | 75.12 |
| SFT400+GRPO | – | 62.48 | 46.42 | 76.21 | 64.15 | 88.89 | 71.76 |
| GRPO cold start | – | **67.00** | **52.98** | 81.58 | 73.78 | 88.24 | 84.85 |
| **Ministral 3 3B, this pipeline** | | | | | | | |
| base | 1 | 61.98 | 76.22 | 82.48 | 70.54 | 93.75 | 73.75 |
| SFT | 3 | 72.36 ± 0.60 | 78.91 ± 1.14 | 89.28 | 75.94 | 93.75 | 71.14 |
| GRPO (cold start) | 1 | 58.29 | 76.49 | 87.48 | 67.65 | 100.00 | 74.20 |
| GRPO, filtered prompts | 3 | 63.21 ± 1.84 | 78.96 ± 1.31 | 86.89 | 73.13 | 91.67 | 76.28 |

BFCL "Irrelevance" for this pipeline is pooled over `irrelevance` and `live_irrelevance` (1,124 items). Qwen local val exact match: base 67.49, SFT 80.99, GRPO 77.13, filtered GRPO 73.83.

Paired bootstrap gaps for Qwen (points, 95% CI over items, single-seed models). "BFCL other" is every BFCL category except the two irrelevance categories:

| Comparison | API-Bank | BFCL pooled | BFCL irrelevance | BFCL other |
|---|---|---|---|---|
| SFT - base | +6.9 [3.5, 10.4] | -4.8 [-6.2, -3.2] | +6.8 [4.4, 9.1] | -9.9 [-11.7, -8.0] |
| GRPO - base | -8.0 [-11.2, -4.7] | +6.1 [4.8, 7.4] | +19.9 [17.5, 22.4] | -0.1 [-1.5, 1.3] |
| GRPO - SFT | -14.9 [-18.4, -11.4] | +10.8 [9.5, 12.2] | +13.2 [11.0, 15.4] | +9.8 [8.1, 11.5] |
| filtered GRPO - base | +3.2 [0.8, 5.5] | +5.0 [3.9, 6.1] | +14.9 [12.7, 17.1] | +0.6 [-0.6, 1.8] |
| filtered GRPO - GRPO | +11.2 [8.4, 14.1] | -1.1 [-2.0, -0.2] | -5.1 [-6.6, -3.6] | +0.7 [-0.4, 1.8] |

What drives the Qwen numbers:

1. **Qwen GRPO's BFCL gain is abstention, and so is its API-Bank loss.** BFCL irrelevance rises by 19.9 points while every other category together is flat (-0.1). On the 16 live_relevance items it falls from 87.50 to 68.75. On API-Bank, where every item needs one call, `no_call` errors go from 0 (base) to 65. Its two most common refusals (26 items) begin "I need more information to proceed". Level 3 falls from 38.17 to 17.56.
2. **Qwen SFT's BFCL drop is value typing.** BFCL type errors rise from 35 (base) to 222 (SFT): arrays and numbers emitted as strings, e.g. `"interval": "[1, 3]"`. The SFT targets render correctly in Qwen's template (checked), but 1,361 of 8,460 argument values in them (16%) are numbers written as strings. Qwen picks this up; Ministral's SFT does not (no type-error rise on BFCL). Outside the irrelevance categories, Qwen SFT is 9.9 points below base. On API-Bank, SFT is the best Qwen arm (+6.9).
3. **Filtering helps Qwen the same way it helped Ministral.**
   - With base Qwen, only 780 of 3,276 prompts are mixed (`results/prompt_scores_qwen_base/`): 1,584 always pass, 912 never pass, and 2,065 (63%) give zero reward spread. Ministral had 1,478 mixed prompts.
   - Filtered GRPO trains 195 steps.
   - On API-Bank it recovers 11.2 points over plain GRPO and beats base by 3.2.
   - It keeps most of the BFCL gain (+5.0 over base) with less abstention (irrelevance +14.9 instead of +19.9, relevance 75.00 instead of 68.75).
4. **Base Qwen is much stronger in this pipeline than in ToolRL's.** API-Bank: 61.47 here vs ToolRL's raw 51.59. BFCL Non-Live AST: 78.98 here vs 42.52. ToolRL prompts the model with its own tag format. This pipeline uses each model's native tool-calling template, which the instruct model already knows, so part of the gain ToolRL measures from raw to trained is likely format learning that is not available to gain here.

**Conclusion (plain language, single-seed).**
- **The pipeline does not reproduce ToolRL's headline result on Qwen2.5-3B.** On API-Bank, the benchmark where our data and scorer match ToolRL's, Qwen shows the same ordering as Ministral: SFT (68.34) above base (61.47) above plain cold-start GRPO (53.43). ToolRL reports the reverse: GRPO cold start 67.00, above SFT4k 50.92 and Raw 51.59. On BFCL, cold-start GRPO does beat SFT for Qwen, as ToolRL found, but almost all of that comes from refusing irrelevant requests, and Qwen SFT is hurt by value typing.
- **So "SFT beats cold-start GRPO on Ministral" is not evidence of a model-family difference.** Qwen and Ministral behave alike in this pipeline. The gap to ToolRL is more likely in the setup. The main candidates:
  1. The training recipe: LoRA for one epoch at lr 1e-5 here, against ToolRL's full-parameter training for 15 epochs at lr 1e-6 with 512-prompt batches.
  2. Native-format prompting, which makes the base model much stronger and leaves less to learn.
  3. Group-level learning signal: 63% of Qwen's prompts and 38% of Ministral's give the base model no reward variance.
  4. A reward that pays +4 for any text answer on no-call items, which both models learn to exploit as abstention.
- **One seed per Qwen arm.** Ministral's seeds moved API-Bank by up to 6 points within an arm, so single-seed Qwen gaps under about 6 points should not be relied on. The API-Bank ordering here (SFT 15 points above GRPO) is larger than that.

## 8. Cross-seed summary metrics (error types, multi-call, training signal, efficiency)

All numbers in this section come from `results/analysis/summary_metrics.json`, produced on CPU from saved files by:

```bash
uv run python -m src.report.summary_metrics
```

`base` is evaluated once (no training, greedy decoding). Each SFT seed is compared with that one run. Values separated by slashes are seeds 0 / 1 / 2.

### Error types, `base` vs `sft` (3 seeds)

Local val (363 items, `local_val_predictions.jsonl`; in-distribution: same sources as training):

| Error | `base` | `sft` | Change per seed | Same direction on all seeds |
|---|---|---|---|---|
| Not in tool-call format (format reward below 1) | 29 | 11 / 9 / 11 | -62% / -69% / -62% | yes |
| Unparseable output | 7 | 2 / 2 / 2 | -71% | yes (small counts) |
| No call where the gold has calls | 15 | 1 / 1 / 2 | -93% / -93% / -87% | yes |
| Call where the gold has none | 7 | 8 / 6 / 7 | +14% / -14% / 0% | no |
| Wrong number of calls | 12 | 11 / 8 / 11 | -8% / -33% / -8% | yes |
| Not exact match | 120 | 71 / 63 / 71 | -41% / -48% / -41% | yes |

API-Bank (597 items, `apibank_predictions.jsonl`, taxonomy from section 3):

| Error | `base` | `sft` | Change per seed |
|---|---|---|---|
| Value format only (correct after normalization) | 37 | 5 / 7 / 5 | -87% / -81% / -87% |
| Wrong value | 148 | 92 / 103 / 102 | -38% / -30% / -31% |
| No call | 10 | 18 / 16 / 23 | +80% / +60% / +130% |
| Wrong tool name | 12 | 30 / 17 / 18 | +150% / +42% / +50% |
| All errors | 227 | 164 / 162 / 169 | -28% / -29% / -26% |

BFCL (3,641 items; `error_type` in the score files under `results/<run>/bfcl/*/score/`). A decoder failure whose raw output is plain text with no tool-call marker is counted as a missed call, otherwise as a malformed call:

| Error | `base` | `sft` | Change per seed |
|---|---|---|---|
| Answered in prose instead of calling | 62 | 14 / 7 / 10 | -77% / -89% / -84% |
| Wrong call count or unmatched parallel call | 110 | 60 / 58 / 60 | -45% / -47% / -45% |
| Wrong function name | 50 | 29 / 30 / 31 | -42% / -40% / -38% |
| Type error | 41 | 34 / 35 / 36 | -17% / -15% / -12% |
| Malformed call | 2 | 0 / 0 / 0 | too few to compare |
| Wrong or missing arguments | 305 | 293 / 286 / 345 | -4% / -6% / +13% (mixed) |
| Call on an irrelevant request | 295 | 290 / 366 / 317 | -2% / +24% / +8% (mixed) |
| All errors | 866 | 721 / 783 / 800 | -17% / -10% / -8% |

SFT removes most format failures and missed calls on every seed. On API-Bank it trades value errors for more `no_call` and wrong-name errors. Ministral shows few type errors on BFCL; the numeric-string problem is specific to Qwen SFT (section 7).

### Items that need 2+ calls

BFCL `parallel*` categories need 2+ calls. BFCL `multiple` needs one call chosen among several functions, so it is listed separately.

| Accuracy (%) | `base` | `sft` | `sft_grpo` |
|---|---|---|---|
| Local val, 2+ gold calls (141 items) | 60.99 | 72.34 / 75.18 / 70.21 | 70.92 / 69.50 / 68.09 |
| BFCL parallel, 4 categories pooled (440) | 85.23 | 90.68 / 92.05 / 91.36 | 90.23 / 80.45 / 89.55 |
| BFCL `parallel` (200) | 88.50 | 94.00 / 95.50 / 94.50 | 93.50 / 88.00 / 92.50 |
| BFCL `parallel_multiple` (200) | 84.50 | 89.50 / 90.00 / 90.50 | 89.50 / 74.50 / 89.50 |
| BFCL `multiple` + `live_multiple` (1,253) | 73.82 | 78.85 / 79.65 / 75.34 | 78.13 / 76.78 / 74.14 |

`live_parallel` (16 items) and `live_parallel_multiple` (24 items) move by up to 30 points between seeds and are not interpreted.

### Relative error reduction vs `base`

Share of the base error (100 minus accuracy) removed: (`sft` accuracy minus `base` accuracy) / (100 minus `base` accuracy).

| Benchmark | `base` | `sft` | Error removed per seed |
|---|---|---|---|
| API-Bank overall (597) | 61.98 | 72.53 / 72.86 / 71.69 | 27.7% / 28.6% / 25.5% |
| API-Bank level 3 (131) | 38.17 | 63.36 / 57.25 / 54.20 | 40.7% / 30.9% / 25.9% |
| BFCL Non-Live AST, item mean (1,240) | 85.04 | 89.83 / 90.00 / 89.48 | 32.0% / 33.1% / 29.7% |
| BFCL parallel pooled (440) | 85.23 | 90.68 / 92.05 / 91.36 | 36.9% / 46.2% / 41.5% |
| BFCL pooled (3,641) | 76.22 | 80.20 / 78.49 / 78.03 | 16.7% / 9.6% / 7.6% |
| Local val exact match (363) | 66.94 | 80.44 / 82.64 / 80.44 | 40.8% / 47.5% / 40.8% |

Non-Live AST here is the mean over items, not BFCL's mean over categories.

### GRPO training signal (first vs last 10% of steps, `metrics.jsonl`)

Reward is the training reward (maximum 4). Fully correct is `diag/exact_match_rate`, the share of sampled training completions (temperature 1.0) with binary reward 1. These are on-policy training batches, not held-out data. `grpo_filtered` trains on a different, filtered prompt set, so its values are not comparable with `grpo`.

| Run | Steps | Reward | Fully correct | Zero-variance groups, whole run | First 10% | Last 10% |
|---|---|---|---|---|---|---|
| `grpo` (1 seed) | 819 | 3.22 to 3.40 | 71.7% to 76.9% | 78.4% | 59.5% | 83.6% |
| `grpo_filtered` | 369 | 2.76 / 3.23 / 3.03 to 3.75 / 3.57 / 3.65 | 64.3 / 68.8 / 71.5% to 87.2 / 85.2 / 84.9% | 71.8 / 69.6 / 69.8% | 34.5 / 41.2 / 32.4% | 81.3 / 74.3 / 85.4% |
| `sft_grpo` | 819 | 3.77 / 3.70 / 3.68 to 3.73 / 3.75 / 3.80 | 88.6 / 87.5 / 86.5% to 89.4 / 88.7 / 91.9% | 85.8 / 85.3 / 85.9% | 78.4 / 75.9 / 75.9% | 88.9 / 87.0 / 87.7% |

- Filtering raised the share of groups with nonzero reward variance from 21.6% (`grpo`, one seed) to 28.2% / 30.4% / 30.2%, and over the first 10% of steps from 40.5% to 59 to 68%. Late in training the share falls back to the unfiltered level as the kept prompts are learned.
- Filtered runs have fewer steps, so their total number of groups with signal is lower (about 416 to 449, against 708 for `grpo`).
- Plain `grpo` training reward rose while its API-Bank accuracy fell 3.7 points below `base` (section 3), so training reward is not evidence of transfer.

### Compute and efficiency

| Quantity | Value | Source |
|---|---|---|
| GPU hours, total | 24.57 | `cost_log.csv`, sum of `gpu_hours` |
| Cost, total | $42.63 | `cost_log.csv`, sum of `usd` (reconciled to the RunPod balance) |
| Training runs | 13 (10 Ministral, 3 Qwen) | run directories with `train_summary.json` |
| Evaluated models | 15, each on local val (363), API-Bank (597), BFCL (3,641) | run directories with `bfcl.json` |
| Graded eval items | 69,015 | 15 x 4,601 |
| GRPO steps and rollouts | 5,397 steps, 172,704 completions (32 per step) | `metrics.jsonl` of 9 GRPO runs |
| Tokens processed in GRPO training | 103.5M | last `num_tokens` per run |
| Prompt-scoring samples | 26,208 per model (3,276 prompts x 8), 2 models | `prompt_scores_*/summary.json` |
| vLLM offline sampling (Ministral scoring) | 69.7 completions/s, 4,885 output and 36,888 input tokens/s | final progress line, `prompt_scores_base/score.log` |
| vLLM offline sampling (Qwen scoring) | 83.4 completions/s, 6,283 output tokens/s | `prompt_scores_qwen_base/score.log` |
| GRPO step time | 9.0 to 9.2 s per 32 rollouts plus update (Ministral) | `step_time` in `metrics.jsonl` |
| SFT training time | 0.42 to 0.45 h | `train_summary.json` |
| GRPO training time, `grpo` vs `grpo_filtered` | 2.41 h vs 0.99 / 0.99 / 1.01 h (-58%) | `train_summary.json` |

The BFCL server logs report generation throughput in 10-second windows (peak 1,142 tokens/s for `base`). The BFCL runner sends few concurrent requests, so these are not capacity figures. At $1.39/hr, training alone costs about $3.35 for `grpo` and $1.39 for `grpo_filtered`, plus a one-time scoring pass of 0.156 h ($0.22). The logged `run_arm` rows (training, evals, upload) are $1.74 to $1.83 for `grpo_filtered` and $3.44 to $3.47 for the 819-step `sft_grpo`. The `grpo` seed-0 row is combined with the `base` evals and is not separable.

### Results that hold on every seed

1. `sft` removes 25.5% to 28.6% of `base`'s API-Bank error (61.98 to 71.69 to 72.86).
2. `sft` cuts missed calls on local val from 15 to 1 or 2 and format failures from 29 to 9 to 11.
3. `sft` removes 36.9% to 46.2% of the error on BFCL parallel (2+ call) items and 29.7% to 33.1% on Non-Live AST.
4. `grpo_filtered` takes 58% less training time than `grpo` and matches `sft` on BFCL pooled (per-seed gap -0.6 to +1.2). Its comparison with `grpo` uses one `grpo` seed.
5. `sft_grpo` improves BFCL irrelevance accuracy over `sft` by +4.7 / +4.9 / +7.6 points, with no net BFCL gain (section 6).

Results that do not hold on every seed or are too small: `sft` vs `base` on API-Bank `no_call` and wrong-name errors (both increase), BFCL wrong or missing arguments and irrelevance calls (mixed), BFCL malformed calls (2 in `base`), and the `live_parallel` categories.

## Recommendation: modified GRPO before more seeds

*Status: option B was run as `grpo_filtered` (section 5). The seeds in options B and C are queued in the same pod session (`scripts/queue_filtered.sh`). The measured run cost was $1.83 for `grpo_filtered` seed 0 (1.315 GPU hours at $1.39/hr) and $0.22 for scoring.*

Running more seeds of the current GRPO config would measure, with more precision, a config in which 78% to 86% of groups gave no gradient. The diagnostics point at a specific fault in the training signal, so fix that first. Then spend seeds on the configs that will appear in the report.

### Costs at $1.39/hr

Measured hours (seed 0): SFT training 0.45 h (`train_summary.json` wall clock 1,612 s), `grpo` training 2.41 h (8,665 s), `sft_grpo` training 2.62 h (9,418 s). The eval pass (local val, API-Bank, BFCL) is 0.70 h per arm, derived from the `tier2_3` cost row (4.463 h) minus the two training wall clocks, divided by two. Pod setup is assumed at 0.5 h per session (not measured cleanly; the Phase 06 session included debugging). The measured A100 SXM rate was $2.19/hr, so the same plans at that rate cost about 1.58 times as much.

| Option | What runs | GPU hours | Cost at $1.39/hr |
|---|---|---|---|
| A. More seeds, current config | `sft`, `grpo`, `sft_grpo`, seeds 1 and 2 (6 runs) + setup | 2 x (1.15 + 3.11 + 3.32) + 0.5 = 15.7 | about $21.80 |
| **B. Modified GRPO, seed 0** | prefilter pass + `grpo_filtered` + `sft_grpo_filtered` + setup (estimate) | about 4.2 | about $5.90 |
| B + SFT seeds 1 and 2 (same pod session) | B plus 2 x `sft` | about 6.5 | about $9.10 |
| C. Seeds 1 and 2 of whichever GRPO variants B selects | 4 GRPO runs at the filtered sizes | about 6.5 | about $9.00 |

Option B, estimated:

- **Prefilter.** Sample 8 completions per training prompt at temperature 1.0 from each starting policy (base, and base + SFT adapter) with vLLM, score them with the training reward, and drop prompts whose 8 rewards are identical. The starting zero-variance rates (0.51 for base and 0.73 for SFT, steps 1 to 25) suggest keeping about 1,600 prompts for `grpo` and about 880 for `sft_grpo`. The pass is estimated at 0.5 h for both policies; that time is not measured.
- **Training.** One epoch on the filtered set at the measured 10.6 s per step and 4 prompts per step: about 1.2 h (`grpo`) and 0.65 h (`sft_grpo`), plus a 0.7 h eval pass each.
- **Guard.** `scripts/run_arm.sh` checks `estimated_gpu_hours` x rate x 1.3, so the new configs need their own `estimated_gpu_hours`.

Recommended order:

1. **Option B together with SFT seeds 1 and 2 in one pod session** (about $9.10 at $1.39/hr). SFT is the strongest arm and the cheapest to repeat, and every comparison uses it as the reference.
2. **Then option C** for whichever GRPO variant is better on seed 0 (about $9.00).
3. **Keep the reward unchanged in B.** Changing the prompt set and the reward together would confound the comparison. The abstention drift (the refusal template, API-Bank `no_call` rising) is a separate, second change. The training set is 12.4% no-call rows (407 of 3,276), and on those the reward gives +4 total for any text and -3 for any call, so a lower no-call weight is the obvious candidate.

TRL 1.18's `GRPOConfig` has no option that drops zero-variance groups during training (checked `trl/trainer/grpo_config.py`), so the filter has to run offline before training. Online resampling (DAPO-style dynamic sampling) would need a custom trainer subclass. That is more code and more risk than this project's budget justifies right now.
