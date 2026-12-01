---
name: finish-phase
description: "Close out the current phase of ministral-toolrl: verify, review, record handoff notes, mark, commit."
---
1. Run `make test` and `make lint`, then every acceptance check in the current phase file.
2. Ask the `phase-reviewer` subagent to review the phase. Fix everything it reports, then ask again until it says PASS.
3. Append handoff notes to PROGRESS.md: what was built, key files and interfaces, exact commands, gotchas.
4. Log any change from the plan in docs/DECISIONS.md.
5. `python scripts/mark_phase.py --pass NN` and update the checklist in PROGRESS.md.
6. Commit with the message given in the phase file.
7. If the next phase is human-run, stop and tell the human exactly what to run (point to RUNBOOK.md).
