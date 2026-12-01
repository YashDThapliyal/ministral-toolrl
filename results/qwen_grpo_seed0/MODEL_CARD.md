---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
tags: [lora, tool-calling, function-calling, grpo, trl]
---

# Qwen2.5-3B-Instruct tool calling: Qwen2.5-3B GRPO (cold start), seed 0

LoRA adapter for `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e725`) trained for tool calling on
ToolRL's training mix (ToolACE, xLAM, Hammer; 3,276 rows). Part of a comparison of SFT
and GRPO.

- Code, results and report: [github.com/YashDThapliyal/ministral-toolrl](https://github.com/YashDThapliyal/ministral-toolrl)
- Write-up: [blog post](https://yashdthapliyal.com/blog/ministral-toolrl.html)
- Training curves for every arm: [W&B report](https://forge.coreweave.com/wandb/yashdt4321-university-of-california-berkeley/ministral-toolrl/reports/ministral-toolrl-SFT-vs-GRPO-for-tool-calling--VmlldzoxODM5MzkxNw?accessToken=pcw8jn2j1f4c2nd5ffa76tvnj0po14gkdcg1vvmyq0p23yjtag0rncgs3848l7me)

## Training

- Arm: `qwen_grpo`, seed 0.
- Steps: 819; training prompts or rows: 3276.
- LoRA rank 32, alpha 64, dropout 0.05, attention and MLP projections, BF16.
- Reward: `fine_grained` (format plus correctness, ToolRL-style).

## Results (this single training run, greedy decoding, accuracy in %)

| Benchmark | Score |
|---|---|
| Local val exact match (363 items) | 77.13 |
| API-Bank, strict (597 items) | 53.43 |
| API-Bank, normalized values | 59.46 |
| BFCL v4 single-turn, pooled (3,641 items) | 78.93 |
| BFCL Non-Live AST | 81.46 |
| BFCL Live | 68.99 |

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
