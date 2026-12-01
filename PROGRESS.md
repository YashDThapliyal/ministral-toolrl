# PROGRESS

## Summary (2026-11-26, all GPU work done; no pod is running)

- **Spend:** $42.63 logged in `results/cost_log.csv`, reconciled against the RunPod balance.
  - First pod: $21.96. Second pod `ygrj4cl5k7m0nk`: $20.67.
  - RunPod balance left: **$7.37**.
  - Pod `ygrj4cl5k7m0nk` was terminated at 2026-11-26 11:37 UTC. MCP reads afterwards showed 0 pods, 0 network volumes and 0 endpoints.
- **Ministral:**
  - `sft`, `sft_grpo` and `grpo_filtered` have 3 seeds each; `grpo` is single-seed.
  - SFT is the best and most stable arm: API-Bank 72.36 ± 0.60, BFCL 78.91 ± 1.14.
  - Filtered-prompt GRPO matches SFT on BFCL (78.96 ± 1.31) but not on API-Bank (63.21 ± 1.84).
  - GRPO after SFT consistently abstains more (BFCL irrelevance +5.7 over SFT in every seed), with no net gain.
- **Qwen sanity check (Qwen2.5-3B-Instruct, single-seed, only the model changed):**
  - All four planned jobs ran (base eval, SFT, plain GRPO, scoring + filtered GRPO).
  - The pipeline does **not** reproduce ToolRL's headline result. On API-Bank, Qwen gives SFT 68.34 > base 61.47 > cold-start GRPO 53.43, the same ordering as Ministral; ToolRL reports GRPO 67.00 > SFT 50.92.
  - So "SFT beats GRPO" here comes from the setup (LoRA and one epoch, native-format prompting, zero-variance groups, an abstention-friendly reward), not from Ministral.
  - Details: `docs/ANALYSIS.md` section 7, `REPORT.md`.
- **All results are on the Mac:** adapter checksums match the pod for all 12 adapter files (9 Ministral, 3 Qwen). Adapters are in private Hugging Face repos, Ministral and Qwen, with model cards.
- **Phase 08 passed on 2026-12-01** (phase-reviewer PASS; ToolRL table checked against the v1 PDF).
- **Release (2026-12-01):** all 13 Hugging Face adapter repos are public and linked from the README. Each repo's README is its model card; the 3 Qwen repos carry the Qwen agreement (`LICENSE`), `NOTICE` and a "Built with Qwen" section.
- **W&B (2026-12-01):** the project stays private; the report "ministral-toolrl: SFT vs GRPO for tool calling" is shared through a view-only link (README, blog post, project card). The 8 dev and smoke runs were moved to the private project `ministral-toolrl-dev`, because W&B's public run listing kept showing soft-deleted runs. A saved view "ministral-toolrl overview" shows the 13 real runs grouped by arm.

## Qwen sanity check: plan and cost estimate (written before any Qwen job started; actuals below)

Goal: run the same pipeline (data, reward, LoRA, hyperparameters, steps, evals) on **Qwen2.5-3B-Instruct**. That is a model ToolRL reports: Tables 1 and 2, and the example base model in their `train_grpo.sh`. Only the model changes (DECISIONS [08]).

**Budget rule:**
- Before every job, read the RunPod balance through the MCP.
- Start the job only if the balance minus (estimated cost x 1.2) stays at least $1.00. Otherwise skip it and everything after it.
- Pod `ygrj4cl5k7m0nk`: A100 SXM 80GB, Community Cloud, $1.39/hr (at most $1.50/hr allowed). One pod, no network volume.

**Measured basis (this project's runs):**
- Ministral plain GRPO, seed 0: 2.407 GPU hours of training (8,665 s, `results/grpo_seed0/train_summary.json`).
- An eval pass (local val, API-Bank, BFCL) on this pod: 0.31 h. That is the `grpo_filtered` seed 0 run row (1.315 h) minus its training (3,631 s).
- SFT run with evals: 0.686 h and 0.682 h (`sft` seeds 1 and 2).
- Scoring pass: 0.156 h.
- Filtered GRPO run with evals: 1.315 h and 1.253 h.

| Order | Job | Est. GPU hours | Est. cost at $1.39 | With 20% margin |
|---|---|---|---|---|
| a | Qwen base eval: BFCL, API-Bank, local val (plus model download) | 0.36 | $0.50 | $0.60 |
| b | Qwen SFT seed 0 + evals | 0.69 | $0.96 | $1.15 |
| c | Qwen plain GRPO seed 0 (819 steps) + evals | 2.72 | $3.78 | $4.53 |
| d1 | Scoring pass with base Qwen (8 samples x 3,276 prompts) | 0.16 | $0.22 | $0.26 |
| d2 | Qwen filtered GRPO seed 0 + evals (re-estimated from the kept-prompt count before starting) | about 1.3 | about $1.81 | about $2.17 |
| | Total | about 5.2 | about $7.27 | about $8.71 |

At planning time (2026-11-26 07:05 UTC) the balance was $13.73. About $13.2 is expected when the Ministral queue ends, so all four jobs should fit with about $4.50 left.

Actual Qwen costs (cost log rows, $1.39/hr):

| Job | GPU hours | Cost | Estimate with margin |
|---|---|---|---|
| a. base eval | 0.142 | $0.20 | $0.60 |
| b. SFT seed 0 + evals | 0.622 | $0.86 | $1.15 |
| c. plain GRPO seed 0 + evals | 2.506 | $3.48 | $4.53 |
| d1. scoring pass | 0.101 | $0.14 | $0.26 |
| d2. filtered GRPO seed 0 + evals (780 prompts, 195 steps) | 0.719 | $1.00 | $1.47 |
| Total Qwen jobs | 4.09 | $5.68 | |

The `qwen_sft` row says "failed: upload". The first Hugging Face upload was rejected because `qwen-research` is not a Hub license identifier. It succeeded after the model card switched to `license: other` with a name and link. Training and evals were not affected.

**Current phase:** 08 (source of truth: `uv run python scripts/mark_phase.py --status`)

## Phase checklist
(Keep in sync with `phases.json`.)
- [x] 01 Setup and model check
- [x] 02 Data pipeline
- [x] 03 Reward function
- [x] 04 Evaluation harness
- [x] 05 Training scripts (local dry run)
- [x] 06 GPU smoke test (RunPod, Claude-run)
- [x] 07 RunPod scripts and runbook
- [x] 08 Results, report, release (public links still TBD)

## Run log
| Tier | Arm | Seed | Date | GPU hours | Cost | BFCL overall | Notes |
|---|---|---|---|---|---|---|---|
| 1 | base | 0 | 2026-11-25 | in tier 1 row | in tier 1 row | 76.2 | evals only |
| 1 | grpo | 0 | 2026-11-25 | 3.482 (tier 1 total) | $7.63 (tier 1 total) | 76.5 | 819 steps, 2 h 24 m training |
| 2 | sft | 0 | 2026-11-25 | in tier 2-3 row | in tier 2-3 row | 80.2 | 410 steps, 27 m training |
| 3 | sft_grpo | 0 | 2026-11-25 | 4.463 (tiers 2-3 total) | $9.77 (tiers 2-3 total) | 80.8 | 819 steps, 2 h 37 m training |

## Handoff notes
(Each phase appends: what was built, key files and interfaces, commands, gotchas.)

### Phase 01: setup and checkpoint decision
**Built:** repo layout from SPEC 13 (`src/{common,data,reward,train,eval,report}`, `tests/`, `configs/`, `results/`, `notebooks/`), `pyproject.toml` + `uv.lock` (Python 3.12), `Makefile` (`setup`, `test`, `lint`, `dry-run` placeholder, `check-keys`), `src/common/config.py`, and six arm configs.

**Chosen checkpoint:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ `ef287ce8b4b5f858eaf679e9d6402265beb8624f` (official Mistral BF16 upload, apache-2.0, not gated, `Mistral3ForConditionalGeneration`). Fallback `unsloth/Ministral-3-3B-Instruct-2512` (BF16), then `mistralai/Ministral-3-3B-Reasoning-2512`. Full reasoning in `docs/DECISIONS.md`.

**Tokenizer:** `AutoTokenizer.from_pretrained(<repo>)` returns Transformers v5 `MistralCommonBackend`; raw mistral-common `MistralTokenizer.from_file("tekken.json")` gives `InstructTokenizerV13` (tokenizer v13). Tokenizer files are cached in `~/.cache/huggingface` at the pinned revision (about 34MB, no weights).

**Version pins (from uv.lock):** transformers 5.22.2, mistral-common 1.13.1, trl 1.18.2, peft 0.22.0, torch 2.14.0. No manual pins were needed beyond `requires-python = ">=3.11,<3.13"`. GPU-only group: `uv sync --group gpu` (vllm; bitsandbytes was removed in Phase 06); never on the Mac.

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

### Phase 02: data pipeline
**Built:** `src/data/download.py` (ToolRL rlla_4k at commit `8cee13e`, ToolACE `data.json` for source labels), `src/data/schema.py` (ToolRL tool text to JSON-schema functions, validation), `src/data/convert.py` (records), `src/data/split.py` (dedupe, length filter, grouped stratified split, SFT view, manifest), `src/data/overlap.py` (matching logic; Phase 04 adds BFCL/API-Bank loaders), `scripts/render_examples.py`, `scripts/check_render.py`.

**Counts (seed 0):**

| Split | toolace | xlam | hammer | total |
|---|---|---|---|---|
| train | 1488 | 1184 | 604 | 3276 |
| val | 165 | 132 | 66 | 363 |

Dropped: 345 at conversion (308 corrupt gold arguments, 11 gold tool name not in tools, 17 corrupt history arguments, 9 history tool not in tools) and 16 at split (9 duplicate prompts, 7 prompts over 2048 tokens). Lists: `data/processed/excluded.jsonl`, `data/processed/split_excluded.jsonl`.

**Record format** (`data/processed/{train,val}.jsonl`): `{id, source, messages, tools, gold_calls, gold_response, name_map}`. `messages` starts with the fixed system prompt and ends with a user or tool message; assistant history turns use OpenAI-style `tool_calls` with 9-char ids; tool messages carry `tool_call_id` and `name`. `gold_calls` is `[{name, arguments}]` with arguments as parsed JSON (values kept as in the raw data, including numeric strings); `gold_response` is the text answer when `gold_calls` is empty. SFT view (`sft_{train,val}.jsonl`): `{id, source, prompt, completion, tools}`, completion is the single gold assistant message.

**Rendered format** (exact strings in `docs/format_examples.md`): prompt ends `...[/INST]` (or `[/TOOL_RESULTS]`); the completion is `[TOOL_CALLS]name[ARGS]{json}` once per call, then `</s>`; a text answer is plain text then `</s>`. Token ids: `[TOOL_CALLS]`=9, `[ARGS]`=32, `</s>`=2.

**Commands:** `make data` (download, convert, split, render examples, render check; about 1 minute, needs network and the cached tokenizer). `uv run python scripts/check_render.py` alone re-checks rendering.

**Gotchas for later phases:**
- Decode completions with `skip_special_tokens=False`, or `[TOOL_CALLS]`/`[ARGS]` vanish. TRL passes `completion_ids` to reward functions, so the reward adapter can decode them itself.
- Rendering a conversation that ends in an assistant turn (SFT) needs `AutoTokenizer.from_pretrained(..., mode="finetuning")`; serving mode rejects it.
- When loading into a `datasets.Dataset`, store `gold_calls` (and other dicts with varying keys) as JSON strings: Arrow merges dicts with different keys into one struct and fills missing keys with null.
- Tool names were sanitized for Mistral; use `name_map` to recover originals (BFCL in Phase 04 needs the same sanitize-and-map-back step for dotted names).
- The data has no `required` information for ToolACE tools; two xLAM gold calls omit a required `Callable` argument (upstream data).

### Phase 03: reward function
**Built:** `src/reward/parse.py` (completion to calls or text, vLLM Mistral rules, stricter about leading text), `src/reward/normalize.py` (value normalization), `src/reward/reward.py` (components, breakdown, TRL adapters), `scripts/score_examples.py` (`make reward-check`), tests in `tests/test_reward.py` and `tests/test_reward_real.py` (100% coverage of `src/reward/`).

**Reward range:** `R_format` in {0, 1}; `R_correct` in [-3, 3]; total `R = R_format + R_correct` in [-3, 4] (gold = 4.0); `R_binary` in {0, 1}. Parse failure, or the wrong answer kind (text when calls expected or calls when text expected), gives `R_format = 0` and `R_correct = -3`, so total -3.

**Interfaces:**
- `reward(completion_text, gold_calls) -> (total, breakdown)` and `total_reward(...)` for text decoded with special tokens kept.
- `parse_completion(text)` / `parse_completion_ids(ids, decode, tool_calls_id, args_id, eos_id, special_ids, require_eos) -> ParseResult(kind, calls, text, error)`.
- `score(parsed, gold) -> RewardBreakdown`.
- TRL: `spec = token_spec_from_tokenizer(tokenizer)`; `reward_funcs = make_reward_funcs("fine_grained", spec)` (spec is required; a spec without `completion_ids` raises) (format + correctness, summed by TRL) or `make_reward_funcs("binary", spec)`. Each function takes `completions`, `completion_ids` and a `gold_calls` column (JSON string), and returns a list of floats.

**Breakdown keys logged per completion:** `total, format, correctness, binary, parsed, parse_error, n_pred_calls, n_gold_calls, name_score, raw_score, max_raw_score`. During GRPO, TRL logs `rewards/format_reward/mean` and `rewards/correctness_reward/mean` (plus std), and Phase 05 should also log the parse-error counts and `binary` as a diagnostic.

**Known edge cases:**
- A text answer gets full correctness when no call is expected, whatever its content. Text quality is not judged; this matches ToolRL, which only checks format there.
- Numbers compare exactly as decimals (`"5" == 5.0`; long ids never collide). Digit strings with leading zeros stay strings (`"007" != 7`). List order matters, and dict key order does not. Case is ignored only for single-word strings (letters, `_`, `-`).
- Parse failures include text before a call (vLLM would accept it), whitespace inside `[TOOL_CALLS] name`, any other control token outside JSON, and arguments nested more than 32 levels. A reward function never raises: a sample whose scoring fails counts as a parse failure.
- Truncation: on the token-id path (TRL training, `TokenSpec.require_eos=True` by default) a completion without `</s>` fails with `truncated`. On text from vLLM (evals) `</s>` is optional.
- 2 xLAM gold calls omit a required `Callable` argument (upstream data). The reward does not check `required`, so the gold still scores the maximum.

### Phase 04: evaluation harness
**Built:** `src/common/modeling.py` (tokenizer/model loading, `prompt_ids`), `src/eval/backends.py` (Transformers and vLLM greedy backends on token-id prompts), `src/eval/scoring.py` (parse generations with the training reward's parser), `src/eval/local.py`, `src/eval/apibank.py`, `src/eval/bfcl.py` (driver: starts a server, runs BFCL, writes `bfcl.json`), `src/eval/bfcl_runner.py` (runs inside `envs/bfcl`), `scripts/fake_openai_server.py`, `scripts/eval_all.sh`, overlap CLI in `src/data/overlap.py`, `docs/results_schema.md`.

**Commands:**
- All evals: `bash scripts/eval_all.sh <model_id> [adapter_path] <run_name>`. Defaults are the GPU settings (`EVAL_CONFIG=configs/base.yaml`, `EVAL_BACKEND=vllm`, `BFCL_SERVER=vllm`). Set `EVAL_LIMIT=N` for a subset.
- Base model on GPU: `bash scripts/eval_all.sh mistralai/Ministral-3-3B-Instruct-2512-BF16 base_seed0`.
- With an adapter: `bash scripts/eval_all.sh mistralai/Ministral-3-3B-Instruct-2512-BF16 results/grpo_seed0/adapter grpo_seed0`.
- Single evals: `uv run python -m src.eval.local|apibank|bfcl --run-name NAME [--adapter PATH] [--backend vllm|transformers] [--server vllm|fake|none] [--limit N]`.
- Mac smoke test: `make eval-smoke` (tiny model, 20 items each, BFCL through the fake server; writes the gitignored `results/dev_tiny_evalcheck/`).
- Overlap: `make overlap` (writes `results/overlap.json`; currently 0 for BFCL and API-Bank).
- `make setup` now also syncs `envs/bfcl`.

**Versions:** bfcl-eval 2026.3.23 (BFCL v4 data, single-turn: 13 categories, 3641 items) in `envs/bfcl`, plus `soundfile`. API-Bank comes from ToolRL commit `8cee13e` (399/67/131 items).

**Differences from ToolRL's eval setup** (details in DECISIONS [04]):
- BFCL v4 in function-calling mode through vLLM's Mistral parser, where ToolRL used v3 with a prompt-based handler. Absolute numbers are not comparable to ToolRL's tables, so compare arms against our own base row.
- API-Bank uses ToolRL's data and soft-match rule, but our system prompt with native tools, and greedy decoding with 512 tokens.

**Gotchas:**
- GPU paths are untested on the Mac and are first exercised in Phase 06: the vLLM offline backend (`tokenizer_mode="mistral"`, `limit_mm_per_prompt={"image": 0}`, `LoRARequest`) and `vllm serve` with the Mistral parser and LoRA.
  - Check that vLLM loads the HF-format weights; download with `ignore_patterns=["consolidated.safetensors"]`.
  - Check that LoRA module names from PEFT match vLLM's.
- BFCL reads `.env` from `BFCL_PROJECT_ROOT` with `override=True`. The driver sets the root to `results/<run>/bfcl/<timestamp>/`, so the repo `.env` is never read.
- The runner always sets `OPENAI_API_KEY=EMPTY` (overriding any shell value) for the local server. It is not a secret.
- BFCL fails the run on any inference error (`--max-error-rate 0`; set `BFCL_MAX_ERROR_RATE` for `eval_all.sh` to tolerate a few transient errors, raw results stay in `bfcl_dir`). Check `inference_errors` in `bfcl.json` and `bfcl_server.log` when a run fails.
- The driver refuses a port that is already taken (default 8765, `--port` to change it) and checks the served model name.
- `eval_max_model_len: 8192` in `configs/base.yaml` is needed for BFCL (the longest single-turn prompt is 6482 tokens).
- The tiny proxy model answers in Qwen's `<tool_call>` format and scores the minimum everywhere. Phase 05 must translate that format (proxy only), or the GRPO dry-run reward cannot rise.
- vLLM and transformers runs must not share the GPU at the same time. `eval_all.sh` runs them one after another, and each process exits before the next starts.

### Phase 05: training scripts
**Built:**
- `src/train/common.py`: run naming and paths, the LoRA regex and its check, logging setup, the metrics.jsonl callback, artifact saving.
- `src/train/data.py`: GRPO rows as JSON strings; pre-tokenized SFT rows with a completion mask.
- `src/train/models.py`: base model loading, plus SFT-adapter merging for `sft_grpo`.
- `src/train/sft.py` and `src/train/grpo.py`: `ToolGRPOTrainer` renders each prompt with its own tools.
- `src/reward/proxy.py`: Qwen proxy format translation.
- `scripts/plot_run.py` and `scripts/check_generation_length.py`.
- Configs updated: `base`, `sft`, `grpo`, `dev_tiny`.

**Commands per arm** (GPU, run from the repo root; seed `N`):
- SFT: `uv run python -m src.train.sft --config configs/sft.yaml --seed N`
- GRPO cold start: `uv run python -m src.train.grpo --config configs/grpo.yaml --seed N`
- SFT then GRPO (needs `results/sft_seedN/adapter`): `uv run python -m src.train.grpo --config configs/sft_grpo.yaml --seed N`
- Binary reward: `uv run python -m src.train.grpo --config configs/grpo_binary.yaml --seed N`
- Optional flags: `--max-steps K`, `--limit P` (first P prompts), `--run-name NAME`, `--init-adapter PATH`.
- Outputs: `results/<arm>_seedN/` contains `config.yaml`, `metrics.jsonl`, `tb/`, `train_summary.json`, `adapter/` (gitignored) and `reward_curve.png`. Checkpoints go to `checkpoints/<arm>_seedN/`.
- `sft_grpo`: `adapter/` is the combined SFT+GRPO adapter (rank 64) and works on the plain base model. `adapter_grpo_only/` is the GRPO LoRA alone, relative to the merged SFT model.
- Evaluate a trained arm: `bash scripts/eval_all.sh mistralai/Ministral-3-3B-Instruct-2512-BF16 results/<arm>_seedN/adapter <arm>_seedN`.
- Local dry run: `make dry-run`. It runs about 5 minutes on CPU: SFT for 5 steps, then GRPO for 5 steps from the merged SFT adapter, local eval on 20 val items with the saved adapter, the plot, and the length check. Proxy outputs land in the gitignored `results/dev_tiny*/`.

**Pinned versions:** trl 1.18.2, transformers 5.22.2, peft 0.22.0, torch 2.14.0 (uv.lock). vLLM comes from the `gpu` group (`uv sync --group gpu`), and its version is resolved in uv.lock.

**A100 80GB memory notes:**
- Computed: 3.849B parameters, 7.7GB in BF16; LoRA trainable 49.4M.
- Estimated, not measured: vLLM colocated at 0.35 of 80GB is 28GB, covering weights and KV cache. The training copy of the weights (7.7GB) plus activations for 8 sequences of up to about 2.5k tokens with gradient checkpointing should fit in the rest.
- vLLM runs with `vllm_max_model_length: 2560`, so its KV cache fits at the 0.35 share.
- If training runs out of memory: lower `per_device_train_batch_size` to 4 and raise `gradient_accumulation_steps` to 8 (still 32 completions per step).
- If vLLM reports too little KV cache, raise `vllm_gpu_memory_utilization`. Do not lower it.
- Phase 06 (RunPod A100 80GB) checks the Ministral path end to end at small scale.

**Gotchas:**
- TRL's own completion text drops `[TOOL_CALLS]`/`[ARGS]`. The reward parses `completion_ids`, via the parser from `completion_parser(tokenizer, cfg)`.
- The dataset columns `prompt`, `tools` and `gold_calls` are JSON strings, and `remove_unused_columns=False` keeps them.
- Untested until a GPU run:
  - TRL's vLLM colocate weight sync for `Mistral3ForConditionalGeneration`.
  - Gradient checkpointing with PEFT on the VLM class.
  - BF16 on CUDA.
- If colocated vLLM fails for Mistral3, fall back to `use_vllm: false` for the smoke test and record it.
- On the Mac, use the CPU for the proxy (`use_cpu: true`). MPS thrashes unified memory.
- `sft_grpo` checkpoints in `checkpoints/sft_grpo_seedN/` hold only the GRPO LoRA. To evaluate one, combine it first with `src.train.models.combine_adapters(cfg, sft_adapter, checkpoint_dir, out_dir)`.
- There is no resume yet: nothing passes `resume_from_checkpoint`. Phase 07's `run_arm.sh` adds it.

### Phase 06: GPU smoke test on RunPod
**Built:** `scripts/runpod_env.sh` (sourced by the RunPod scripts: loads `/etc/rp_environment`, weights on `/workspace`, venvs and uv cache on the container disk), `scripts/runpod_setup.sh` (driver check for CUDA 13, uv, `uv sync --group gpu`, BFCL env, key check, pinned checkpoint download, data manifest check, benchmark files, import test; `SETUP_DRY=1` on the Mac), `scripts/runpod_smoke.sh` (reward check, `smoke_steps.py ministral` and `tiny`, `smoke_gate.py`, `timing.json`; `SMOKE_DRY=1` on the Mac; OUT must be under `results/`), `scripts/smoke_steps.py`, `scripts/smoke_gate.py`, `configs/smoke.yaml`, `configs/smoke_tiny.yaml`, `src/data/verify.py`. The Colab notebook and bundle (`notebooks/colab_smoke.ipynb`, `scripts/make_colab_bundle.py`, `requirements-colab.txt`) remain as a manual alternative.

**Gate (RunPod A100 SXM 80GB, `results/runpod_smoke/gate.json`): PASS.**
- Ministral loads as `Mistral3ForConditionalGeneration`, 3.849B parameters, BF16 on CUDA.
- Parse rate 10/10 greedy val outputs (9 calls, 1 text answer).
- Baseline, Transformers backend, 100 val items: format 0.95, exact match 0.67, mean reward 3.25.
- Tiny GRPO (proxy, 30 steps): reward mean 1.04 over the first 10 steps and 1.95 over the last 10. The per-step reward is noisy (-1.93 to 4.0), and the proxy's 40-item held-out eval reward fell from 2.70 to 2.19 after training, so this shows the training loop moves the reward, not clean generalization.
- Reward check: 3639/3639 gold answers at the maximum.

**vLLM paths on the A100 (`results/runpod_smoke/vllm_checks/`):** GRPO with colocated vLLM, 3 steps on 8 prompts (`configs/grpo.yaml`): 11.2, 9.8 and 8.6 s per step, completions 34 to 73 tokens on average, none clipped; offline vLLM eval on 20 val items: format 0.90, exact 0.70; BFCL through `vllm serve` on 252 items (up to 20 per single-turn category): pooled accuracy 0.77, no inference errors, about 65 s of requests with 8 threads after about 6 minutes of start-up. Three fixes were needed (DECISIONS [06]): HF load and config formats, `ignore_patterns` for `consolidated.safetensors`, and images disabled in TRL's colocated engine (`patch_trl_vllm`).

**Commands (on a pod, from the repo root):** `bash scripts/runpod_setup.sh` (about 10 minutes on a fresh pod, weights included), then `bash scripts/runpod_smoke.sh` (about 16 minutes). Local checks: `SETUP_DRY=1 bash scripts/runpod_setup.sh`, `SMOKE_DRY=1 bash scripts/runpod_smoke.sh results/dev_tiny_runpod_dry`.

**Interfaces:** `src.common.modeling.vllm_load_kwargs(cfg)` gives every vLLM engine the pinned HF-format checkpoint (text only for Ministral); `src.eval.backends.vllm_engine_kwargs(cfg, adapter)`; `src.eval.bfcl.vllm_command` adds `--load-format hf --config-format hf --ignore-patterns ...`; `src.train.grpo.patch_trl_vllm(cfg)` wraps TRL's `LLM` constructor (applied automatically when `use_vllm` is set).

**Cost:** pod `4wz4pj7gpmbf8g`, $2.19/hr, 1.874 h for Phase 06 (smoke plus vLLM debugging), $4.11 (`results/cost_log.csv`). The same pod continued straight into Tier 1.

**Gotchas:**
- Getting code onto a pod: there is no git remote and the MCP has no file transfer. Use SSH (`PUBLIC_KEY` pod variable, `22/tcp`, `ssh.direct` from `get-pod`) and `tar ... | ssh` with `COPYFILE_DISABLE=1` (macOS otherwise adds `._*` files). Include `data/raw/benchmarks/` or let setup download it.
- `/workspace` on this pod type is a network mount: small-file reads (imports) and deletes are very slow, large sequential reads (weights) are fast.
- vLLM start-up takes about 3 minutes per engine; each eval (local, API-Bank, BFCL) starts its own engine.
- TRL warns that vLLM 0.34 is outside its tested range; it is verified to work here (DECISIONS [06]).
- `eval_all.sh` stops at the first failing eval (`set -e`); for long runs, run the evals one by one or keep going after a failure.

### Phase 07: RunPod scripts, budget guard, runbook
**Built:**
- `scripts/run_arm.sh <arm> <seed>`: budget guard, train (resumable), local val, API-Bank, BFCL, private HF upload, cost row, stop-the-pod reminder. Arms are `base`, `sft`, `grpo`, `sft_grpo`, `grpo_binary`, and `dev` (tiny proxy, dry).
- `scripts/cost_log.py`: `total`, `check --config`, `append`, `merge --from`, `overhead`.
- `scripts/upload_hf.py <run> [--dry]`.
- `scripts/check_resume.sh`: tiny-model resume check.
- `--resume` on `src.train.sft` and `src.train.grpo`, using `latest_checkpoint` and `start_or_resume` in `src/train/common.py`.
- `estimated_gpu_hours` in the arm configs.
- RUNBOOK sections 2 and 3: exact commands, measured durations and costs.
- Tests: `tests/test_run_arm.py`.

**Commands:**
- On a pod: `bash scripts/runpod_setup.sh`, then `nohup bash scripts/run_arm.sh grpo 1 > /workspace/grpo1.log 2>&1 &`. Rerun the same command to resume.
- Mac checks: `bash scripts/run_arm.sh dev 0` (set `BFCL_PORT` if 8765 is taken) and `bash scripts/check_resume.sh`.
- Budget: `uv run python scripts/cost_log.py total`.

**Exit codes of `run_arm.sh`:** 0 all steps passed, 1 a step failed (later evals still ran), 2 bad arguments (or `sft_grpo` without the SFT adapter), 3 blocked by the budget guard before any work.

**Gotchas:**
- The pod's `results/cost_log.csv` is a copy of the repo's: merge its new rows back with `cost_log.py merge --from <copy>` after every session, and add the session's `pod_overhead` row (`cost_log.py overhead`) when the pod stops, or the next guard check undercounts.
- `.env` is not on the pod: set `GPU_USD_PER_HOUR` and `MAX_USD` as pod environment variables (`run_arm.sh` refuses a paid run without them).
- `run_arm.sh` deletes eval results whenever training runs, and skips training when `train_summary.json` and the adapter exist. To retrain from scratch, remove `results/<run>/train_summary.json` and `checkpoints/<run>/`.
- Checkpoints are about 10GB per GRPO run (16 saves). The 60GB pod volume fits about four GRPO runs: delete finished runs' checkpoints between sessions.
- On the Mac, another local service was holding port 8765. `BFCL_PORT` overrides the port.

**Real runs so far** (Tier 1 to 3, seed 0, made with the equivalent commands before `run_arm.sh` existed; outputs in `results/{base,grpo,sft,sft_grpo}_seed0/`, adapters also in private HF repos `<hf-user>/ministral-3b-toolrl-<run>`):

| Arm | Local val exact | API-Bank overall | BFCL pooled (3641) |
|---|---|---|---|
| base | 66.9 | 62.0 | 76.2 |
| grpo s0 | 76.6 | 58.3 | 76.5 |
| sft s0 | 80.4 | 72.5 | 80.2 |
| sft_grpo s0 | 79.9 | 67.5 | 80.8 |

### Phase 08: results, report, release
**Built:** `src/report/aggregate.py` (main table, seed gaps, ToolRL reference rows), `src/report/plots.py`, `src/report/diagnostics.py` (Ministral seed-0 diagnostics), `src/report/summary_metrics.py` (cross-seed error types, multi-call, efficiency), `src/report/qwen_diagnostics.py` (the same diagnostics on the Qwen runs), `src/report/data_stats.py` (training-data counts quoted in REPORT), README, REPORT, `docs/ANALYSIS.md`, a model card per adapter.

**Outputs:** `results/summary/{table.md,table.json,seed_gaps.json}`, `results/analysis/{diagnostics.json,qwen_diagnostics.json,data_stats.json,summary_metrics.json}` and plots. Every number in README and REPORT traces to one of these files or to a run folder (checked by phase-reviewer).

**Commands (CPU only):**
- `uv run python -m src.report.aggregate`
- `uv run python -m src.report.plots`
- `uv run python -m src.report.diagnostics`
- `uv run python -m src.report.qwen_diagnostics`
- `uv run python -m src.report.summary_metrics`
- `uv run python -m src.report.data_stats` (needs `data/processed`, which is gitignored; rebuild with the Phase 02 split)

**Gotchas:**
- Spreads are sample standard deviations (ddof=1) over 3 seeds.
- `qwen_diagnostics.py` strips the `qwen_` prefix from arm names so the comparison pairs in `diagnostics.py` apply unchanged.
- API-Bank `no_call` counts exclude parse errors (`diagnostics.apibank_error`: the first matching rule wins).
- ToolRL's BFCL Overall Acc is not comparable (multi-turn, V3, different handler); compare Non-Live AST at most, and API-Bank for like-for-like.
