# CLAUDE.md

Project: RL-train Ministral 3 3B for tool calling with GRPO. The full reference is `SPEC.md`.

## Session start routine (every session)

1. `python scripts/mark_phase.py --status` to see which phase is current.
2. Read `PROGRESS.md` (especially the handoff notes from the last phase).
3. Read `git log --oneline -15`.
4. Read **only** the current phase file in `docs/phases/` and **only** the SPEC sections it lists.
5. Run `make test` before starting new work. If it fails, fix that first.

## Autonomous mode (default)

This project is built autonomously. Do not stop to ask questions between phases.
- After a phase passes (finish-phase skill, reviewer PASS, commit), immediately start the next phase.
- When a decision is needed, pick the option most consistent with SPEC.md, log it in `docs/DECISIONS.md` with the reason, and keep going.
- Stop only when: (a) the next phase is **human-run** (06, 07's real runs, or 08 before real results exist), (b) something needs money, an account, or a secret you do not have, or (c) the same blocker fails three different fix attempts. When you stop, write a clear `## Needs human` section at the top of PROGRESS.md saying exactly what is needed.
- Phase 07: write and test all scripts locally, mark the phase passing, then stop. Never create cloud resources or spend money.
- Never push to a remote; the human pushes.

## Rules

- Work one phase at a time, in order. Do not start the next phase until the current one passes its acceptance checks and the `phase-reviewer` subagent approves it.
- Finish a phase with the `finish-phase` skill: run checks, write handoff notes in `PROGRESS.md`, mark the phase with `scripts/mark_phase.py`, commit.
- Only `scripts/mark_phase.py` edits `phases.json`. Never hand-edit it.
- Any change from the plan (library swap, fallback, different model checkpoint) goes in `docs/DECISIONS.md` with a one-line reason.
- Phases marked **human-run** produce scripts, notebooks and instructions. You write them and test what can be tested locally; the human runs them on Colab or RunPod.
- Never claim a result you did not measure. Never fabricate numbers in README or REPORT; leave `TBD` until real results exist.

## Environment

- Python 3.11+, managed with `uv`. `make setup`, `make test`, `make lint`.
- Mac M3 Pro, 18GB, low disk: do not download Ministral or other large models to this machine. Use the tiny proxy model (`configs/dev_tiny.yaml`) for local runs.
- vLLM does not run on the Mac. Local GRPO dry runs use `use_vllm: false`.

## Secrets

- `HF_TOKEN` and `WANDB_API_KEY` are shell environment variables. Read them with `os.environ`. Never print, echo, log, or write their values anywhere, including test output and notebooks.
- `.env` holds non-secret settings only, loaded with `python-dotenv` using `override=False`.
- Never commit `.env`, checkpoints, or downloaded model weights.

## Style

- Keep all project text strictly technical: code, comments, commit messages, README, REPORT, DECISIONS, PROGRESS. Describe what the code does and the technical reasons for decisions. No personal context, no names of people, and no non-technical motivations.
- Type hints, small pure functions, docstrings on public functions.
- No em dashes in any prose (README, REPORT, docs, comments). Use commas, colons or parentheses.
- Commit message format: `feat: phase NN - <short summary>`.
