# Phase 04: Evaluation harness

**Runs on:** Mac (local) for code and tiny-model checks; real evals run on GPU later. **SPEC sections to read:** 9.

## Goal
One command evaluates any checkpoint (base model, or base plus LoRA adapter) on local val, BFCL single-turn, and API-Bank, writing JSON results.

## Tasks
1. `src/eval/local.py`: greedy generation on val, scored with the Phase 03 reward. Backends: Transformers (Mac, tiny model) and vLLM (GPU). Writes `results/<run_name>/local_val.json` with format rate, exact-match rate, mean reward, and per-source breakdown.
2. `src/eval/bfcl.py`: integrate the official BFCL evaluator (Gorilla project's `bfcl-eval` package or repo, whichever is current). Verify how BFCL evaluates local Mistral-family models (its own handler, or an OpenAI-compatible vLLM server with the Mistral tool parser). Single-turn categories only. Record the exact BFCL version and categories in `docs/DECISIONS.md`.
3. `src/eval/apibank.py`: locate the API-Bank data and evaluation that ToolRL used (check their repo and paper). Implement the same levels.
4. Finish `src/data/overlap.py`: compare train data against BFCL and API-Bank items; write the overlap count to `results/overlap.json`.
5. `scripts/eval_all.sh <model_id> [adapter_path] <run_name>`: runs all three evals.
6. Test the full harness on the Mac with the tiny proxy model on a small subset (20 val items, a handful of BFCL items if the evaluator runs on CPU). Scores do not matter, only that the pipeline completes and writes valid JSON.

## Acceptance checks
- `scripts/eval_all.sh` completes end to end with the tiny model on small subsets.
- Output JSON schema is documented in `docs/results_schema.md`.
- BFCL version, categories, and serving method are recorded.

## Fallback
If BFCL cannot run locally on the Mac, verify it as far as possible (imports, data loading, scoring of a fake prediction file) and leave a GPU-only path tested in Phase 06. If API-Bank is not recoverable, drop it and record why.

## Handoff notes
Exact eval commands, versions, and any known differences from ToolRL's eval setup.

## Commit
`feat: phase 04 - evaluation harness`
