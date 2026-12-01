---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
tags: [lora, tool-calling, function-calling, grpo, trl]
---

# Qwen2.5-3B-Instruct tool calling: Qwen2.5-3B GRPO, filtered prompts, seed 0

LoRA adapter for `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e725`) trained for tool calling on
ToolRL's training mix (ToolACE, xLAM, Hammer; 3,276 rows). Part of a comparison of SFT
and GRPO; see the project README and REPORT for all arms.

## Training

- Arm: `qwen_grpo_filtered`, seed 0.
- Steps: 195; training prompts or rows: 780.
- LoRA rank 32, alpha 64, dropout 0.05, attention and MLP projections, BF16.
- Reward: `fine_grained` (format plus correctness, ToolRL-style).

## Results (this single training run, greedy decoding, accuracy in %)

| Benchmark | Score |
|---|---|
| Local val exact match (363 items) | 73.83 |
| API-Bank, strict (597 items) | 64.66 |
| API-Bank, normalized values | 71.36 |
| BFCL v4 single-turn, pooled (3,641 items) | 77.84 |
| BFCL Non-Live AST | 80.67 |
| BFCL Live | 70.17 |

These numbers come from one training seed. Eval files are under `results/` in this repo.

## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct", revision="aa8e725", dtype="bfloat16"
)
model = PeftModel.from_pretrained(base, "<this repo>")
```

Tool calls use the model's native format: `<tool_call>{...}</tool_call>`.

## License

**Built with Qwen.** Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

Use is limited to non-commercial research and evaluation, as the agreement requires.
This repo carries a copy of the agreement (`LICENSE`) and the attribution notice
(`NOTICE`).
