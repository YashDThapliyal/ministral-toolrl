#!/usr/bin/env bash
# PreToolUse hook: block direct edits to phases.json and .env.
input=$(cat)
path=$(printf '%s' "$input" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("tool_input",{}).get("file_path",""))' 2>/dev/null)
case "$path" in
  *phases.json) echo "Edit phases.json only via scripts/mark_phase.py" >&2; exit 2;;
  */.env) echo "Do not edit .env; settings are set by the human" >&2; exit 2;;
esac
exit 0
