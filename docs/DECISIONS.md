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
