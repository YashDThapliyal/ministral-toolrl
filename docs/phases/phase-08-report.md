# Phase 08: Results, report and release

**Runs on:** Mac, after the human has completed at least run tier 1 (SPEC Section 10). **SPEC sections to read:** 1, 9, 12.

## Goal
Turn the results into a clear table, plots, README and a short report that an ML researcher can read in five minutes.

## Tasks
1. `src/report/aggregate.py`: read every `results/*/` folder, build the main table (arms by benchmark, mean and spread across seeds), and include ToolRL's published rows with a citation. Mark single-seed numbers clearly.
2. `src/report/plots.py`: reward curves from the saved `metrics.jsonl` logs, bar chart of BFCL scores by arm with error bars where seeds exist, reward component breakdown over training.
3. README: what the project is, the results table, how to reproduce, total cost from `cost_log.csv`, links to adapters and the public W&B report.
4. `REPORT.md`: question, setup, results, what did not work, limitations (single model, single-turn only, seeds), next steps (multi-turn version).
5. Model cards for each uploaded adapter.
6. Never invent numbers. Any missing cell stays `TBD`.

## Acceptance checks
- Every number in README and REPORT traces to a file in `results/`.
- The `phase-reviewer` subagent checks claims against results files.

## Commit
`feat: phase 08 - results, report, release`
