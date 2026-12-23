#!/bin/bash
# Pool worker: one long Slurm job that keeps claiming inference jobs from queue/infer/pending (scripts/pool.py)
# and runs each with scripts/infer.py, back to back, so the GPU never goes idle between checkpoints.
# Submit from the repo root, e.g. a cp18 worker that starts the moment the two trainings end:
#   sbatch -J pool-cp18-a --nodelist=cp18 --dependency=afterany:<train1>:<train2> scripts/infer_worker.sbatch
# Variables: MIN_LEFT_MIN (default 100)  stop claiming when less than this many minutes of the time limit remain
#            IDLE_MIN     (default 90)   exit after this many minutes with an empty queue
#SBATCH -p devq
#SBATCH --exclude=cp08,cp09,cp11,cp12,cp13,cp14,cp15,cp17,cp19,cp20,cp21
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:TERM@300

set -uo pipefail
MIN_LEFT_MIN=${MIN_LEFT_MIN:-100}
IDLE_MIN=${IDLE_MIN:-90}
THOME=${THOME:-/mnt/bapve/thome/$USER}
SIM_LIB_SHIM=${SIM_LIB_SHIM:-$THOME/envs/simlibs/shim}
JOB=${SLURM_JOB_ID:-local}
CUR=""; PY_PID=""

export TMPDIR="/tmp/${USER}/${JOB}"; mkdir -p "$TMPDIR"
echo "pool worker host $(hostname) job $JOB  $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -d "$SIM_LIB_SHIM" ] && export LD_LIBRARY_PATH="$SIM_LIB_SHIM${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# shellcheck disable=SC1091
source scripts/sim_env.sh

on_term() {
    echo "[pool] TERM received"
    [ -n "$PY_PID" ] && kill -TERM "$PY_PID" 2>/dev/null && wait "$PY_PID" 2>/dev/null
    [ -n "$CUR" ] && python scripts/pool.py finish "$CUR" --rc 143 --result "worker $JOB stopped"
    rm -rf "$TMPDIR"; exit 143
}
trap on_term TERM

# minutes left of the Slurm time limit (D-HH:MM:SS / HH:MM:SS / MM:SS)
left_min() {
    local t; t=$(squeue -h -j "$JOB" -o %L 2>/dev/null); [ -z "$t" ] && { echo 99999; return; }
    echo "$t" | awk -F'[-:]' '{ if (NF==4) m=$1*1440+$2*60+$3; else if (NF==3) m=$1*60+$2; else m=$1; print int(m) }'
}

idle_since=$(date +%s)
while true; do
    if [ "$(left_min)" -lt "$MIN_LEFT_MIN" ]; then echo "[pool] < ${MIN_LEFT_MIN} min left, stop claiming"; break; fi
    if ! env_lines=$(python scripts/pool.py claim --worker "$JOB"); then
        if [ $(( $(date +%s) - idle_since )) -gt $(( IDLE_MIN * 60 )) ]; then echo "[pool] queue empty for ${IDLE_MIN} min, exit"; break; fi
        sleep 30; continue
    fi
    idle_since=$(date +%s)
    eval "$env_lines"; CUR=$POOL_FILE
    echo "[pool] ===== $(date) claimed $(basename "$CUR"): $RUN_NAME episodes ${START}..${N} ====="
    args=(--task="$TASK" --policy_type="lerobot-$POLICY" --policy_checkpoint_path="$CKPT" --eval_rounds="$N"
          --seed="$SEED" --num_envs="$NUM_ENVS" --video="$VIDEO" --device=cuda --enable_cameras --headless --no_rate_limit
          --run_name="$RUN_NAME")
    [ "$START" -gt 0 ] && args+=(--restart_episode="$START")
    mark=$(wc -l < "logs/${SLURM_JOB_NAME:-pool}_${JOB}.out" 2>/dev/null || echo 0)
    # shellcheck disable=SC2086
    # Two Isaac Sims starting at the same moment on one node hang in D state (kit kvdb lock, seen on cp16 12/22):
    # take a node-local lock until this one has printed its first episode line (max 25 min), then release it.
    LOCKF="/tmp/${USER}-isaac-startup.lock"; exec 9>"$LOCKF"; flock -w 1800 9
    python scripts/infer.py "${args[@]}" $EXTRA_ARGS &
    PY_PID=$!
    for _ in $(seq 1 300); do
        kill -0 "$PY_PID" 2>/dev/null || break
        tail -n +"$((mark+1))" "logs/${SLURM_JOB_NAME:-pool}_${JOB}.out" 2>/dev/null | grep -q '^\[infer\] episodes' && break
        sleep 5
    done
    flock -u 9
    wait "$PY_PID"; rc=$?; PY_PID=""
    res=$(tail -n +"$((mark+1))" "logs/${SLURM_JOB_NAME:-pool}_${JOB}.out" 2>/dev/null | grep '^\[infer\] SWEEP' | tail -1 | sed 's/^\[infer\] SWEEP //')
    [ "$rc" = 0 ] && [ -z "$res" ] && rc=1   # infer finished without a SWEEP line
    python scripts/pool.py finish "$CUR" --rc "$rc" --result "${res:-rc=$rc}"
    CUR=""
    idle_since=$(date +%s)   # idle timer starts when the job ends, not when it was claimed
done
rm -rf "$TMPDIR"
echo "[pool] worker exit $(date)"
