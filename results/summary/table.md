## Ministral 3 3B Instruct (this project)

Mean across training seeds; ± is the sample standard deviation across seeds. Cells
marked (1 seed) come from a single training run. Accuracy in percent. Base has no
training, so its single evaluation is deterministic (greedy decoding).

### Main table

| Arm | Local val exact match | API-Bank overall | API-Bank normalized | BFCL single-turn (pooled) |
|---|---|---|---|---|
| Base (no training) | 66.94 (1 seed) | 61.98 (1 seed) | 68.17 (1 seed) | 76.22 (1 seed) |
| SFT | 81.18 ± 1.27 (3 seeds) | 72.36 ± 0.60 (3 seeds) | 73.31 ± 0.76 (3 seeds) | 78.91 ± 1.14 (3 seeds) |
| GRPO (cold start) | 76.58 (1 seed) | 58.29 (1 seed) | 64.66 (1 seed) | 76.49 (1 seed) |
| SFT then GRPO | 79.80 ± 0.42 (3 seeds) | 70.85 ± 3.07 (3 seeds) | 71.75 ± 3.21 (3 seeds) | 79.22 ± 1.72 (3 seeds) |
| GRPO cold start, filtered prompts | 77.13 ± 0.55 (3 seeds) | 63.21 ± 1.84 (3 seeds) | 68.34 ± 1.98 (3 seeds) | 78.96 ± 1.31 (3 seeds) |
| Qwen2.5-3B base (no training) | 67.49 (1 seed) | 61.47 (1 seed) | 68.01 (1 seed) | 72.86 (1 seed) |
| Qwen2.5-3B SFT | 80.99 (1 seed) | 68.34 (1 seed) | 71.02 (1 seed) | 68.11 (1 seed) |
| Qwen2.5-3B GRPO (cold start) | 77.13 (1 seed) | 53.43 (1 seed) | 59.46 (1 seed) | 78.93 (1 seed) |
| Qwen2.5-3B GRPO, filtered prompts | 73.83 (1 seed) | 64.66 (1 seed) | 71.36 (1 seed) | 77.84 (1 seed) |

### BFCL v4 single-turn summaries (BFCL's Non-Live AST, Live, Relevance)

| Arm | Non-Live AST | Live | Relevance | Irrelevance (pooled, 1,124 items) |
|---|---|---|---|---|
| Base (no training) | 82.48 (1 seed) | 70.54 (1 seed) | 93.75 (1 seed) | 73.75 (1 seed) |
| SFT | 89.28 ± 0.20 (3 seeds) | 75.94 ± 2.35 (3 seeds) | 93.75 ± 0.00 (3 seeds) | 71.14 ± 3.43 (3 seeds) |
| GRPO (cold start) | 87.48 (1 seed) | 67.65 (1 seed) | 100.00 (1 seed) | 74.20 (1 seed) |
| SFT then GRPO | 86.38 ± 2.33 (3 seeds) | 73.87 ± 1.85 (3 seeds) | 81.25 ± 16.54 (3 seeds) | 76.87 ± 3.94 (3 seeds) |
| GRPO cold start, filtered prompts | 86.89 ± 0.37 (3 seeds) | 73.13 ± 2.35 (3 seeds) | 91.67 ± 3.61 (3 seeds) | 76.28 ± 2.32 (3 seeds) |
| Qwen2.5-3B base (no training) | 78.98 (1 seed) | 69.58 (1 seed) | 87.50 (1 seed) | 65.66 (1 seed) |
| Qwen2.5-3B SFT | 66.12 (1 seed) | 63.43 (1 seed) | 87.50 (1 seed) | 72.42 (1 seed) |
| Qwen2.5-3B GRPO (cold start) | 81.46 (1 seed) | 68.99 (1 seed) | 68.75 (1 seed) | 85.59 (1 seed) |
| Qwen2.5-3B GRPO, filtered prompts | 80.67 (1 seed) | 70.17 (1 seed) | 75.00 (1 seed) | 80.52 (1 seed) |

### API-Bank (ToolRL data and strict scoring)

| Arm | Overall | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| Base (no training) | 61.98 (1 seed) | 70.18 (1 seed) | 59.70 (1 seed) | 38.17 (1 seed) |
| SFT | 72.36 ± 0.60 (3 seeds) | 77.44 ± 1.15 (3 seeds) | 69.65 ± 0.86 (3 seeds) | 58.27 ± 4.66 (3 seeds) |
| GRPO (cold start) | 58.29 (1 seed) | 67.42 (1 seed) | 61.19 (1 seed) | 29.01 (1 seed) |
| SFT then GRPO | 70.85 ± 3.07 (3 seeds) | 75.77 ± 3.54 (3 seeds) | 67.16 ± 3.95 (3 seeds) | 57.76 ± 3.61 (3 seeds) |
| GRPO cold start, filtered prompts | 63.21 ± 1.84 (3 seeds) | 72.01 ± 0.38 (3 seeds) | 64.18 ± 2.59 (3 seeds) | 35.88 ± 6.06 (3 seeds) |
| Qwen2.5-3B base (no training) | 61.47 (1 seed) | 69.67 (1 seed) | 58.21 (1 seed) | 38.17 (1 seed) |
| Qwen2.5-3B SFT | 68.34 (1 seed) | 73.43 (1 seed) | 56.72 (1 seed) | 58.78 (1 seed) |
| Qwen2.5-3B GRPO (cold start) | 53.43 (1 seed) | 66.67 (1 seed) | 44.78 (1 seed) | 17.56 (1 seed) |
| Qwen2.5-3B GRPO, filtered prompts | 64.66 (1 seed) | 72.43 (1 seed) | 64.18 (1 seed) | 41.22 (1 seed) |

### Seed-matched gaps (points)

Mean of per-seed gaps, with the range over seeds in brackets. Seed-matched: sft_grpo
seed N starts from sft seed N. Base is deterministic and is compared as is.

| Comparison | Local val | API-Bank | BFCL pooled | BFCL irrelevance |
|---|---|---|---|---|
| sft vs base | +14.23 [+13.50, +15.70] (3 seeds) | +10.38 [+9.71, +10.88] (3 seeds) | +2.69 [+1.81, +3.98] (3 seeds) | -2.61 [-6.32, +0.44] (3 seeds) |
| grpo vs base | +9.64 (1 seed) | -3.69 (1 seed) | +0.27 (1 seed) | +0.44 (1 seed) |
| grpo_filtered vs base | +10.19 [+9.64, +10.74] (3 seeds) | +1.23 [-0.84, +2.68] (3 seeds) | +2.75 [+1.24, +3.52] (3 seeds) | +2.52 [+0.53, +5.07] (3 seeds) |
| sft_grpo vs base | +12.86 [+12.40, +13.22] (3 seeds) | +8.87 [+5.52, +11.55] (3 seeds) | +3.00 [+1.18, +4.59] (3 seeds) | +3.11 [-1.42, +5.60] (3 seeds) |
| sft_grpo vs sft | -1.38 [-2.48, -0.55] (3 seeds) | -1.51 [-5.03, +0.67] (3 seeds) | +0.31 [-1.10, +1.43] (3 seeds) | +5.72 [+4.72, +7.56] (3 seeds) |
| grpo_filtered vs grpo | +0.00 (1 seed) | +6.37 (1 seed) | +3.24 (1 seed) | +1.51 (1 seed) |
| grpo_filtered vs sft | -4.04 [-5.51, -2.75] (3 seeds) | -9.15 [-11.72, -7.87] (3 seeds) | +0.05 [-0.58, +1.21] (3 seeds) | +5.13 [+1.51, +11.39] (3 seeds) |

## Published reference rows (ToolRL, 3B models)

Qian et al., 2025. ToolRL: Reward is All Tool Learning Needs. arXiv:2504.13958v1, Table 1 (BFCL V3 Benchmark Results) and Table 2 (API-Bank Test Results). Transcribed from the arXiv HTML rendering of v1 and checked number by number against the v1 PDF (page 9); 3B-scale rows only.

- ToolRL's BFCL numbers are BFCL V3 with a prompt-based handler and include multi-turn in Overall Acc; this project runs BFCL v4 single-turn data in function-calling mode, so only the category columns are loosely comparable and Overall Acc is not comparable at all.
- ToolRL's API-Bank data and scoring rule are the ones this project uses (src/eval/apibank.py), so API-Bank is the closest like-for-like comparison, but the models differ.
- ToolRL's SFT rows use 400 (SFT400) or 4k (SFT4k) examples; its SFT400+GRPO starts GRPO from the 400-example SFT model. This project's sft arm uses 3,276 rows and sft_grpo starts from that adapter.

| Model | Variant | API-Bank Overall | L1 | L2 | L3 | BFCL V3 Non-Live AST Acc | Live Acc | Relevance Detection | Irrelevance Detection |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | Raw | 51.59 | 59.65 | 32.84 | 36.64 | 42.52 | 53.96 | 64.71 | 56.01 |
| Qwen2.5-3B-Instruct | SFT400 | 52.76 | 59.65 | 50.75 | 32.82 | 69.29 | 41.40 | 94.44 | 8.11 |
| Qwen2.5-3B-Instruct | SFT4k | 50.92 | 55.64 | 43.28 | 40.46 | 62.85 | 59.17 | 77.78 | 75.12 |
| Qwen2.5-3B-Instruct | SFT400+GRPO | 62.48 | 68.67 | 58.21 | 45.80 | 76.21 | 64.15 | 88.89 | 71.76 |
| Qwen2.5-3B-Instruct | GRPO Cold Start | 67.00 | 73.43 | 67.16 | 47.33 | 81.58 | 73.78 | 88.24 | 84.85 |
| Llama-3.2-3B-Instruct | Raw | 40.54 | 44.86 | 29.85 | 32.82 | 17.44 | 43.85 | 77.78 | 66.07 |
| Llama-3.2-3B-Instruct | SFT400 | 52.76 | 60.65 | 35.82 | 37.40 | 64.27 | 58.37 | 66.67 | 71.12 |
| Llama-3.2-3B-Instruct | SFT4k | 43.89 | 53.88 | 29.85 | 20.61 | 65.42 | 63.04 | 77.78 | 78.25 |
| Llama-3.2-3B-Instruct | SFT400+GRPO | 56.78 | 63.60 | 41.79 | 43.51 | 65.15 | 59.40 | 72.22 | 65.80 |
| Llama-3.2-3B-Instruct | GRPO Cold Start | 59.13 | 65.66 | 52.24 | 42.75 | 74.38 | 56.86 | 94.44 | 62.23 |

