# PROGRESS

**Current phase:** 02 (source of truth: `uv run python scripts/mark_phase.py --status`)

## Phase checklist
(Keep in sync with `phases.json`.)
- [x] 01 Setup and model check
- [ ] 02 Data pipeline
- [ ] 03 Reward function
- [ ] 04 Evaluation harness
- [ ] 05 Training scripts (local dry run)
- [ ] 06 Colab smoke test (human-run)
- [ ] 07 RunPod scripts and runbook (human-run)
- [ ] 08 Results, report, release (after real runs)

## Run log (human fills in)
| Tier | Arm | Seed | Date | GPU hours | Cost | BFCL overall | Notes |
|---|---|---|---|---|---|---|---|

## Handoff notes
(Each phase appends: what was built, key files and interfaces, commands, gotchas.)

### Phase 01: setup and checkpoint decision
**Built:** repo layout from SPEC 13 (`src/{common,data,reward,train,eval,report}`, `tests/`, `configs/`, `results/`, `notebooks/`), `pyproject.toml` + `uv.lock` (Python 3.12), `Makefile` (`setup`, `test`, `lint`, `dry-run` placeholder, `check-keys`), `src/common/config.py`, and six arm configs.

**Chosen checkpoint:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ `ef287ce8b4b5f858eaf679e9d6402265beb8624f` (official Mistral BF16 upload, apache-2.0, not gated, `Mistral3ForConditionalGeneration`). Fallback `unsloth/Ministral-3-3B-Instruct-2512` (BF16), then `mistralai/Ministral-3-3B-Reasoning-2512`. Full reasoning in `docs/DECISIONS.md`.

**Tokenizer:** `AutoTokenizer.from_pretrained(<repo>)` returns Transformers v5 `MistralCommonBackend`; raw mistral-common `MistralTokenizer.from_file("tekken.json")` gives `InstructTokenizerV13` (tokenizer v13). Tokenizer files are cached in `~/.cache/huggingface` at the pinned revision (about 34MB, no weights).

**Version pins (from uv.lock):** transformers 5.22.2, mistral-common 1.13.1, trl 1.18.2, peft 0.22.0, torch 2.14.0. No manual pins were needed beyond `requires-python = ">=3.11,<3.13"`. GPU-only group: `uv sync --group gpu` (vllm, bitsandbytes); never on the Mac.

**Interfaces (`src/common/config.py`):**
- `load_config(path) -> dict`: YAML loader; `inherit: parent.yaml` deep-merges the parent first (nested blocks like `grpo:` merge key by key).
- `apply_overrides(cfg, overrides) -> dict`: deep merge, returns a new dict (use for `--seed` style CLI overrides).
- `key_status()` / `check_keys()`: report `present`/`missing` for `HF_TOKEN`, `WANDB_API_KEY`; never values.
- `load_env(path=None)`: loads `.env` with `override=False`. `settings() -> Settings` (frozen dataclass: max_usd, gpu_usd_per_hour, logger, wandb_project, hf_repo_prefix).

**Configs:** `base.yaml` (model, LoRA r32/a64/d0.05, vision tower excluded) <- `sft.yaml`, `grpo.yaml` <- `sft_grpo.yaml`, `grpo_binary.yaml`, `dev_tiny.yaml` (Qwen2.5-0.5B-Instruct, `use_vllm: false`).

**Commands:** `make setup`, `make test`, `make lint`, `uv run python -m src.common.config --check-keys`.

**Gotchas:**
- There is no `python` on this Mac's PATH. Use `uv run python ...` (including `uv run python scripts/mark_phase.py --status`).
- The BF16 repo also ships `consolidated.safetensors` (7.7GB, Mistral native format). Any weight download (Colab, RunPod) must pass `ignore_patterns=["consolidated.safetensors"]` or it pulls 15.4GB.
- `scripts/mark_phase.py` is excluded from ruff on purpose (starter-kit file left unchanged).
- Config deep merge replaces lists whole (for example `lora.target_modules`); only dicts merge key by key.
