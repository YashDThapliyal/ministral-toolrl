# Phase 01: Project setup and model check

**Runs on:** Mac (local). **SPEC sections to read:** 4, 11, 13.

## Goal
A working repo skeleton, a reproducible environment, and a confirmed plan for which exact Ministral checkpoint we train (without downloading the full model to the Mac).

## Tasks
1. Create the layout from SPEC Section 13 with empty `__init__.py` files.
2. `pyproject.toml` managed by `uv`. Core deps: `transformers>=5`, `mistral-common` (latest), `trl`, `peft`, `datasets`, `accelerate`, `tensorboard`, `matplotlib`, `wandb`, `python-dotenv`, `pyyaml`, `huggingface_hub`, `pytest`, `hypothesis`, `ruff`. GPU-only extras group `gpu`: `vllm`, `bitsandbytes`. Do not install the `gpu` group on the Mac.
3. `Makefile` targets: `setup`, `test`, `lint`, `dry-run` (filled in Phase 05).
4. `src/common/config.py`: loads YAML configs, reads secrets from `os.environ`, loads `.env` with `override=False`. `check_keys()` prints only `present`/`missing` for `HF_TOKEN` and `WANDB_API_KEY`, never values.
5. `.env.example` with non-secret settings: `MAX_USD=60`, `GPU_USD_PER_HOUR=1.39`, `LOGGER=both`, `WANDB_PROJECT=ministral-toolrl`, `HF_REPO_PREFIX=`.
6. `.gitignore`: `.env`, `checkpoints/`, `models/`, `wandb/`, `__pycache__/`, `.venv/`.
7. **Checkpoint investigation (metadata only, no weight download):** using `huggingface_hub` API, list files and dtypes for `mistralai/Ministral-3-3B-Instruct-2512`, any BF16 conversions (search Unsloth and others), and `mistralai/Ministral-3-3B-Reasoning-2512`. Check whether the repos are gated and what license they use. Download **only the tokenizer files** and confirm the tokenizer loads with Transformers v5 and `mistral-common`.
8. Write the chosen training checkpoint (repo id + revision), the reason, and the fallback into `docs/DECISIONS.md` and into `configs/*.yaml` as `model_id`.

## Acceptance checks
- `make setup && make test && make lint` pass on a clean clone.
- `python -m src.common.config --check-keys` prints present/missing only.
- `docs/DECISIONS.md` names the exact checkpoint, its dtype, license, and gating status.

## Fallback
If no trustworthy BF16 Instruct conversion exists: plan to dequantize FP8 to BF16 on the GPU box in Phase 07's setup script, or use the Reasoning checkpoint with its reasoning disabled. Record which.

## Handoff notes to write in PROGRESS.md
Chosen checkpoint, tokenizer class used, any version pins that were needed.

## Commit
`feat: phase 01 - project setup and checkpoint decision`
