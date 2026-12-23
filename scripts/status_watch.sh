#!/bin/bash
# Regenerate outputs/infer/status.{csv,md,html} whenever an inference finishes
# (a new summary.json under outputs/infer, or a new file in queue/infer/done). Run from the repo root:
#   nohup scripts/status_watch.sh > logs/status-watch.log 2>&1 &
# POST_HOOK (optional): command run after each successful regeneration, e.g. a publish/upload step.
EVERY=${EVERY:-60}
sig() { { find outputs/infer -name summary.json -newermt '2000-01-01' -printf '%p %T@\n'; ls queue/infer/done queue/infer/failed; } 2>/dev/null | md5sum; }
last=""
while true; do
  s=$(sig)
  if [ "$s" != "$last" ]; then
    echo "$(date '+%F %T') change -> collect_status.py"
    if python3 outputs/infer/collect_status.py; then
      [ -n "${POST_HOOK:-}" ] && bash -c "$POST_HOOK"
      last=$s
    fi
  fi
  sleep "$EVERY"
done
