---
base_model: mistralai/Ministral-3-3B-Instruct-2512-BF16
library_name: peft
license: apache-2.0
tags: [lora, tool-calling, function-calling, grpo, trl]
---

# Ministral-3-3B-Instruct-2512-BF16 tool calling: GRPO cold start, filtered prompts, seed 2

LoRA adapter for `mistralai/Ministral-3-3B-Instruct-2512-BF16` (revision `ef287ce`) trained for tool calling on
ToolRL's training mix (ToolACE, xLAM, Hammer; 3,276 rows). Part of a comparison of SFT
and GRPO; see the project README and REPORT for all arms.

## Training

- Arm: `grpo_filtered`, seed 2.
- Steps: 369; training prompts or rows: 1478.
- LoRA rank 32, alpha 64, dropout 0.05, attention and MLP projections, BF16.
- Reward: `fine_grained` (format plus correctness, ToolRL-style).

## Results (this single training run, greedy decoding, accuracy in %)

| Benchmark | Score |
|---|---|
| Local val exact match (363 items) | 77.69 |
| API-Bank, strict (597 items) | 63.82 |
| API-Bank, normalized values | 68.84 |
| BFCL v4 single-turn, pooled (3,641 items) | 77.45 |
| BFCL Non-Live AST | 86.56 |
| BFCL Live | 71.13 |

These numbers come from one training seed. Eval files are under `results/` in this repo.

## Use

```python
from peft import PeftModel
from transformers import Mistral3ForConditionalGeneration

base = Mistral3ForConditionalGeneration.from_pretrained(
    "mistralai/Ministral-3-3B-Instruct-2512-BF16", revision="ef287ce", dtype="bfloat16"
)
model = PeftModel.from_pretrained(base, "<this repo>")
```

Tool calls use the model's native format: `[TOOL_CALLS]name[ARGS]{...}`.
