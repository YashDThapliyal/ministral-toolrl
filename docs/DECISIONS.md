# Decisions log

Planning decisions (made before the build):
- [planning] Single-turn tool-calling RL first; multi-turn agents are version 2.
- [planning] Model: Ministral 3 3B Instruct (BF16 copy needed; exact checkpoint chosen in Phase 01).
- [planning] Data: ToolRL rlla_4k (Apache-2.0). SFT uses final answers only, no distilled reasoning.
- [planning] Reward: ToolRL-style fine-grained (format + correctness); binary reward as an optional ablation.
- [planning] Output format: Mistral native tool calls, no reasoning text.
- [planning] Training: TRL, LoRA r=32, GRPO with 8 generations, no KL, vLLM colocated, 1x A100 80GB on RunPod.
- [planning] Evals: BFCL single-turn (main), API-Bank (secondary), local val. Comparisons cite published numbers.
- [planning] Arms run in tiers gated on results and a hard spend cap (MAX_USD).
- [planning] Secrets are shell environment variables only. Keys: HF_TOKEN, WANDB_API_KEY.
- [planning] Logging goes to W&B (free tier, for live dashboards and comparing arms and seeds) and to local files saved with results, so nothing depends on W&B alone.

Build-time decisions (append below with phase number and reason):
- [01] Training checkpoint: `mistralai/Ministral-3-3B-Instruct-2512-BF16` at revision `ef287ce8b4b5f858eaf679e9d6402265beb8624f`. Mistral's own BF16 upload of the Instruct model (dtype bfloat16, no quantization_config), license apache-2.0, not gated, architecture `Mistral3ForConditionalGeneration`, HF-format shards total about 7.7GB, but the repo also ships `consolidated.safetensors` (7.7GB, Mistral native format), so a full snapshot is 15.4GB; downloads must use `ignore_patterns=["consolidated.safetensors"]`. Reason: official source, so no third-party conversion to trust and no FP8 dequantization step needed. The plain `mistralai/Ministral-3-3B-Instruct-2512` repo is FP8 (quant_method fp8, static activations), apache-2.0, not gated.
- [01] Fallback checkpoint: `unsloth/Ministral-3-3B-Instruct-2512` (BF16, apache-2.0, not gated, revision `f40b344c289112323e78c0845a69acdd12931cea`). Second fallback: `mistralai/Ministral-3-3B-Reasoning-2512` (BF16, apache-2.0, not gated) with reasoning disabled. No FP8 dequantization is planned because an official BF16 copy exists.
- [01] Tokenizer: `AutoTokenizer.from_pretrained` on the BF16 repo resolves to Transformers v5 `MistralCommonBackend` (mistral-common backed, tekken tokenizer v13, `InstructTokenizerV13`). Only tokenizer and config files were downloaded to the Mac (about 34MB: tekken.json 16.7MB, tokenizer.json 17.1MB; no weights).
- [01] Python pinned to 3.12 (`.python-version`); `requires-python = ">=3.11,<3.13"` so vLLM and bitsandbytes wheels resolve. Versions locked in `uv.lock`: transformers 5.22.2, mistral-common 1.13.1, trl 1.18.2, peft 0.22.0, torch 2.14.0.
- [01] pytest, hypothesis and ruff live in the `dev` dependency group (installed by default by `uv sync`), not in the core dependencies, so the GPU box can skip them. Functionally equivalent to the phase task list.
- [01] `scripts/mark_phase.py` is excluded from ruff so the starter-kit phase tool stays byte-for-byte unchanged.
- [01] Configs use an `inherit:` key (loaded by `src.common.config.load_config`, deep-merging nested blocks such as `grpo:` and `lora:`) so shared settings live once in `base.yaml` and children override single keys.
