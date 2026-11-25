#!/usr/bin/env bash
# Pod-side spending backstop. Stops this pod (runpodctl) when either:
#   - the deadline passes: the queue's process group gets SIGTERM first, so run_arm.sh writes
#     its cost row, then the pod stops 90 s later; or
#   - the queue log ends with "Q DONE" and GRACE_MIN minutes have passed (time to copy results
#     back before the pod is stopped from outside).
# Usage: setsid nohup bash scripts/pod_backstop.sh DEADLINE_ISO QUEUE_PGID [GRACE_MIN] &
set -u
. /etc/rp_environment 2>/dev/null
DEADLINE="$1" PGID="$2" GRACE_MIN="${3:-20}"
QUEUE_LOG="${QUEUE_LOG:-results/queue_filtered.log}"
dl=$(date -u -d "$DEADLINE" +%s)
done_at=""
stop_pod() {
  echo "backstop: $1 $(date -u +%FT%TZ), stopping pod $RUNPOD_POD_ID"
  runpodctl stop pod "$RUNPOD_POD_ID"
  exit 0
}
while true; do
  t=$(date -u +%s)
  if [ "$t" -ge "$dl" ]; then
    echo "backstop: deadline $DEADLINE reached, SIGTERM to queue group $PGID"
    kill -TERM -- "-$PGID" 2>/dev/null
    sleep 90
    stop_pod "deadline"
  fi
  if [ -z "$done_at" ] && { grep -q "^Q DONE" "$QUEUE_LOG" 2>/dev/null \
    || ! kill -0 -- "-$PGID" 2>/dev/null; }; then
    done_at=$t  # finished, or the queue died without writing DONE
  fi
  if [ -n "$done_at" ] && [ $((t - done_at)) -ge $((GRACE_MIN * 60)) ]; then
    stop_pod "queue done ${GRACE_MIN} min ago"
  fi
  sleep 30
done
