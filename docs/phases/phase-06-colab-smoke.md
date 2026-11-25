# Phase 06: Colab smoke test (human-run)

**Runs on:** you write the notebook; the human runs it on free Colab (T4). **SPEC sections to read:** 4, 10.

## Goal
Confirm on a real GPU, for free, that Ministral works with our pipeline before any money is spent.

## Tasks (write `notebooks/colab_smoke.ipynb`)
1. Setup cell: clone the repo, install deps (including `bitsandbytes`), read `HF_TOKEN` from Colab secrets (never printed).
2. Load the chosen Ministral checkpoint in 4-bit (T4 has no BF16 support). Print parameter count and memory used.
3. Format check: generate on 10 val prompts with greedy decoding; parse each with `src/reward/parse.py`; print the parse success rate and 2 raw outputs.
4. Baseline: local val eval on 100 items with the Transformers backend. Save JSON to Drive.
5. Tiny GRPO check: run `dev_tiny.yaml` GRPO for about 30 steps on the T4 and plot mean reward. It should trend up; if flat, flag it.
6. Final cell: a pass/fail checklist matching the RUNBOOK gate.

## Acceptance checks (local, by you)
- The notebook is valid JSON, runs top to bottom in a dry mode on the Mac with the tiny model (`SMOKE_DRY=1` skips GPU-only cells).
- No secrets are printed anywhere.

## Human gate (recorded in PROGRESS.md by the human)
- Ministral loads and over 50% of outputs parse.
- Baseline val numbers are saved.
- Tiny GRPO reward goes up.

## Commit
`feat: phase 06 - colab smoke notebook`
