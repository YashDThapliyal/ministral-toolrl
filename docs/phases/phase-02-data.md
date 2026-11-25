# Phase 02: Data pipeline

**Runs on:** Mac (local). **SPEC sections to read:** 5, 6.

## Goal
ToolRL's 4K examples converted into Mistral's native tool-call format, split into train and val, with tests.

## Tasks
1. `src/data/download.py`: fetch ToolRL `dataset/rlla_4k` and `dataset/rlla_4k_raw` from GitHub into `data/raw/` (small files, fine on the Mac). Record the commit hash used.
2. Inspect the raw format first. Write a short note in `docs/DECISIONS.md` describing the fields and any examples that are ambiguous (no tool call, multiple calls, nested arguments).
3. `src/data/convert.py`: produce `{id, source, messages, tools, gold_calls}` records (SPEC Section 6). Tools must be valid JSON-schema function definitions. `gold_calls` arguments are parsed JSON objects, not strings.
4. Render 3 converted examples through the Ministral tokenizer's chat template (tokenizer only) and save the rendered strings in `docs/format_examples.md`. This is the source of truth for the output format the reward parser must accept. Note the exact tool-call tokens in `docs/DECISIONS.md`.
5. `src/data/split.py`: 90/10 stratified by `source`, seed 0, written to `data/processed/{train,val}.jsonl`. Also write an SFT view: prompt plus final answer only (no reasoning text).
6. `src/data/overlap.py`: stub that will compare against BFCL and API-Bank in Phase 04 (exact match on function name + normalized query).
7. Tests: conversion round-trips, every record has valid tools, `gold_calls` parse, split is deterministic and stratified, no id appears in both splits.

## Acceptance checks
- Counts per source and split printed and recorded in PROGRESS.md.
- 100% of records pass schema validation, or the failures are listed and excluded with a reason.
- `docs/format_examples.md` exists and shows real rendered output.

## Fallback
If the processed set is unusable, rebuild from `rlla_4k_raw`. If ToolRL's repo moved, use the paper's described sources and log it.

## Handoff notes
Record counts, the exact rendered tool-call format, and any dropped examples.

## Commit
`feat: phase 02 - data conversion and splits`
