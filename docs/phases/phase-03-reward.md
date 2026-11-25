# Phase 03: Reward function

**Runs on:** Mac (local). **SPEC sections to read:** 5, 7.

## Goal
A correct, well-tested reward. This is the most important code in the project: if the reward is wrong, every run is wasted money.

## Tasks
1. Read ToolRL's paper (Section 3, reward design) and their reward code in the repo. Port the logic; do not copy blindly. Note any differences in `docs/DECISIONS.md`.
2. `src/reward/parse.py`: parse a completion into a list of `{name, arguments}` or a plain response, following the exact format recorded in Phase 02. Return a structured parse result with an error reason on failure.
3. `src/reward/reward.py`:
   - `format_reward`, `correctness_reward` (tool names, parameter names, parameter values, best-assignment matching, order-insensitive), `total_reward`, `binary_reward`.
   - Value normalization helpers (numbers vs numeric strings, whitespace, booleans, case-insensitive for enum-like strings only).
   - Return a breakdown dict for logging.
   - Adapter functions matching TRL's `reward_funcs` signature (list of completions plus dataset columns in, list of floats out).
4. Tests (aim for the most thorough tests in the repo):
   - Hand-written cases: perfect call, wrong tool, right tool wrong param name, right names wrong value, extra call, missing call, two calls in swapped order, no-call-expected with text answer, no-call-expected but model calls a tool, malformed JSON, text before the call, empty output.
   - Property tests with `hypothesis`: the gold answer always gets the maximum reward; reward is order-invariant; reward never exceeds the max or goes below the min.
   - **Reward hacking probes:** outputs that try to game partial credit (calling every tool, repeating calls, dumping all parameter names). Each must score below the correct answer. Document the results in `docs/DECISIONS.md`.
5. `scripts/score_examples.py`: score the gold answers of the whole val set (all must get the max) and print a reward histogram for some deliberately corrupted answers.

## Acceptance checks
- All gold answers in train and val score the maximum.
- All hacking probes score strictly below the gold answer.
- Test coverage of `src/reward/` is at least 95%.

## Fallback
If ToolRL's exact scaling is unclear, use the documented ranges in SPEC Section 7 and record the choice.

## Handoff notes
The reward range, the breakdown keys logged during training, and any known edge cases.

## Commit
`feat: phase 03 - reward function and tests`
