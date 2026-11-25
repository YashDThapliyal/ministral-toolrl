#!/usr/bin/env bash
# Stop hook: block stopping if tests fail or em dashes slipped into prose.
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
if [ -f Makefile ] && grep -q '^test:' Makefile; then
  if ! make -s test >/tmp/stop_check_test.log 2>&1; then
    echo "Tests are failing; see /tmp/stop_check_test.log. Fix before stopping." >&2
    exit 2
  fi
fi
if grep -rIl $'\u2014' --include='*.md' --include='*.py' . 2>/dev/null | grep -v '.venv' | head -1 | grep -q .; then
  echo "Em dash found in prose or code; replace it." >&2
  exit 2
fi
exit 0
