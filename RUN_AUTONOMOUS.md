# Running the build autonomously

Claude Code builds phases 01 to 05 on its own, then writes the Colab notebook (06) and the RunPod scripts (07) and stops. It never spends money or creates cloud resources.

## Before you start
- `HF_TOKEN` and `WANDB_API_KEY` exported in your shell.
- About 10GB free disk space.
- Repo initialized and committed (see README steps in the chat or RUNBOOK.md).
- Mac plugged in, and set not to sleep while plugged in (System Settings > Battery or Energy).

## Start
In the `ministral-toolrl` folder run `claude`, then paste:

> Read CLAUDE.md and follow it in autonomous mode. Work through phases 01 to 07 in order without stopping to ask me questions. Use the finish-phase skill and the phase-reviewer subagent at the end of every phase. Log every decision in docs/DECISIONS.md. Stop only under the conditions in CLAUDE.md, and when you stop, write a "Needs human" section at the top of PROGRESS.md.

Project permissions in `.claude/settings.json` pre-approve the normal build commands (uv, make, python, pytest, git add and commit, web lookups) and block risky ones (git push, rm -rf, sudo, reading .env, RunPod CLI), so it should rarely need to ask. If it still asks often, approve "always allow" for safe commands as they come up.

## When it stops
1. Read `## Needs human` at the top of PROGRESS.md.
2. Skim `docs/DECISIONS.md` and the handoff notes. Read Phase 03's notes properly (the reward).
3. Push to GitHub yourself: `git push`.
4. Follow RUNBOOK.md for the Colab smoke test and RunPod runs.
5. After real results exist, start Claude Code again and say: "Results are in results/. Do Phase 08."
