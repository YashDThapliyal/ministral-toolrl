#!/usr/bin/env bash
# Budget backstop: stop this pod at 16:55 UTC (~$23.30 total at $2.19/hr since 06:17:45 UTC).
. /etc/rp_environment 2>/dev/null
while [ "$(date -u +%s)" -lt "$(date -u -d 2026-11-25T16:55:00Z +%s)" ]; do sleep 30; done
echo "deadline reached $(date -u +%FT%TZ), stopping pod"
runpodctl stop pod "$RUNPOD_POD_ID"
