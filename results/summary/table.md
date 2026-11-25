## Ministral 3 3B Instruct (this project)

Mean across training seeds; ± is the sample standard deviation across seeds. Cells
marked (1 seed) come from a single training run. Accuracy in percent. Base has no
training, so its single evaluation is deterministic (greedy decoding).

### Main table

| Arm | Local val exact match | API-Bank overall | API-Bank normalized | BFCL single-turn (pooled) |
|---|---|---|---|---|
| Base (no training) | 66.94 (1 seed) | 61.98 (1 seed) | 68.17 (1 seed) | 76.22 (1 seed) |
| SFT | 80.44 (1 seed) | 72.53 (1 seed) | 73.37 (1 seed) | 80.20 (1 seed) |
| GRPO (cold start) | 76.58 (1 seed) | 58.29 (1 seed) | 64.66 (1 seed) | 76.49 (1 seed) |
| SFT then GRPO | 79.89 (1 seed) | 67.50 (1 seed) | 68.34 (1 seed) | 80.80 (1 seed) |
| GRPO cold start, filtered prompts | 76.58 (1 seed) | 64.66 (1 seed) | 70.02 (1 seed) | 79.73 (1 seed) |

### BFCL v4 single-turn summaries (BFCL's Non-Live AST, Live, Relevance)

| Arm | Non-Live AST | Live | Relevance | Irrelevance (pooled, 1,124 items) |
|---|---|---|---|---|
| Base (no training) | 82.48 (1 seed) | 70.54 (1 seed) | 93.75 (1 seed) | 73.75 (1 seed) |
| SFT | 89.27 (1 seed) | 76.83 (1 seed) | 93.75 (1 seed) | 74.20 (1 seed) |
| GRPO (cold start) | 87.48 (1 seed) | 67.65 (1 seed) | 100.00 (1 seed) | 74.20 (1 seed) |
| SFT then GRPO | 87.46 (1 seed) | 75.72 (1 seed) | 75.00 (1 seed) | 78.91 (1 seed) |
| GRPO cold start, filtered prompts | 86.81 (1 seed) | 75.72 (1 seed) | 93.75 (1 seed) | 75.71 (1 seed) |

### API-Bank (ToolRL data and strict scoring)

| Arm | Overall | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| Base (no training) | 61.98 (1 seed) | 70.18 (1 seed) | 59.70 (1 seed) | 38.17 (1 seed) |
| SFT | 72.53 (1 seed) | 76.19 (1 seed) | 68.66 (1 seed) | 63.36 (1 seed) |
| GRPO (cold start) | 58.29 (1 seed) | 67.42 (1 seed) | 61.19 (1 seed) | 29.01 (1 seed) |
| SFT then GRPO | 67.50 (1 seed) | 71.68 (1 seed) | 64.18 (1 seed) | 56.49 (1 seed) |
| GRPO cold start, filtered prompts | 64.66 (1 seed) | 72.43 (1 seed) | 65.67 (1 seed) | 40.46 (1 seed) |

## Published reference rows (ToolRL, 3B models)

Qian et al., 2025. ToolRL: Reward is All Tool Learning Needs. arXiv:2504.13958v1, Table 1 (BFCL V3 Benchmark Results) and Table 2 (API-Bank Test Results). Transcribed from the arXiv HTML rendering of v1; 3B-scale rows only.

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

