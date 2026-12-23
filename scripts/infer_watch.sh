#!/bin/bash
# Stop N=30 inference jobs once they have finished LIMIT episodes (default 20), instead of resubmitting with N=20.
# Run from the repo root:  nohup scripts/infer_watch.sh > logs/infer-watch.log 2>&1 &
# Only touches RUNNING jobs named infer-* whose log says "of 30" and has no SWEEP line yet (single checkpoint).
# The "[infer] cumulative success rate: x [k/n]" line in the job log is the result; the outputs/ folder is
# only written at the end of a run, so a killed job leaves no summary.json / videos.
LIMIT=${LIMIT:-20}; TOTAL=${TOTAL:-30}; EVERY=${EVERY:-20}
while true; do
  squeue -u "$USER" -h -t R -o "%i %j" | grep ' infer-' | while read -r id name; do
    f=$(ls logs/${name}_${id}.out 2>/dev/null) || continue
    grep -q "episodes [0-9]*-[0-9]* of $TOTAL " "$f" || continue
    grep -q '^\[infer\] SWEEP' "$f" && continue
    line=$(grep 'cumulative success rate' "$f" | tail -1)
    n=$(echo "$line" | sed -n 's/.*\[\([0-9]*\)\/\([0-9]*\)\].*/\2/p')
    [ -n "$n" ] && [ "$n" -ge "$LIMIT" ] || continue
    echo "$(date '+%F %T') scancel $id $name at $n eps: $line"
    scancel "$id"
  done
  sleep "$EVERY"
done
