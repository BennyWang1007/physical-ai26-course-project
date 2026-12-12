#!/bin/bash
# One inference run (scripts/infer.py) on Slurm. Submit from the repo root:
#
#   CKPT=checkpoints/<run>-<tag> POLICY=act TASK=eval/cup_pyramid_eval.py N=100 \
#   RUN_NAME=<run>@<tag> sbatch -J infer-<run> scripts/infer.sbatch
#
# Variables:
#   CKPT        checkpoint folder with config.json + model.safetensors (required)
#   POLICY      act or diffusion (-> --policy_type lerobot-$POLICY) (required)
#   TASK        eval file, default eval/cup_pyramid_eval.py
#   N           episodes (--eval_rounds), default 100
#   SEED        default 42
#   NUM_ENVS    parallel envs, default 1 (episode seeds depend on it: compare models at the same value)
#   RUN_NAME    folder name under outputs/infer, default derived from CKPT
#   VIDEO       all | fail | none, default all
#   EXTRA_ARGS  more infer.py flags, appended last
#   NOTIFY      1 = e-mail when the job ends, fails or is killed (Slurm TERM), with summary.json attached;
#               MAIL_SCRIPT is a send_mail.py that takes -s/-b/--body-file/--tail/--attach
#   SIM_VENV    simulator venv (default .venv-sim), passed on to scripts/sim_env.sh
#   SIM_LIB_SHIM  optional folder prepended to LD_LIBRARY_PATH, for host libraries the GPU node lacks
#               (on cp16/cp18: libGLU.so.1 and libXt.so.6); default $THOME/envs/simlibs/shim
#
# Isaac Sim 5.x runs only on cp16 / cp18 (driver); the other nodes are excluded.
#SBATCH -p devq
#SBATCH --exclude=cp08,cp09,cp11,cp12,cp13,cp14,cp15,cp17,cp19,cp20,cp21
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --signal=B:TERM@300

set -euo pipefail

: "${CKPT:?set CKPT to the checkpoint folder}"
: "${POLICY:?set POLICY to act or diffusion}"
TASK=${TASK:-eval/cup_pyramid_eval.py}
N=${N:-100}
SEED=${SEED:-42}
NUM_ENVS=${NUM_ENVS:-1}
VIDEO=${VIDEO:-all}
THOME=${THOME:-/mnt/bapve/thome/$USER}
SIM_LIB_SHIM=${SIM_LIB_SHIM:-$THOME/envs/simlibs/shim}

LOG_FILE="logs/${SLURM_JOB_NAME:-infer}_${SLURM_JOB_ID:-local}.out"
notify() {
    set +e +o pipefail  # a failed grep (e.g. no output folder yet) must not abort the mail
    local rc=$1 why=$2
    [ "${NOTIFY:-0}" = 1 ] || return 0
    local mail=${MAIL_SCRIPT:-$HOME/.claude/skills/hpc-mail/send_mail.py}
    local out summary status
    out=$(grep -o '\[infer\] output folder: .*' "$LOG_FILE" 2>/dev/null | tail -1 | sed 's/.*output folder: //')
    summary="$out/summary.json"
    if [ "$rc" = 0 ] && [ -f "$summary" ]; then status="done"; else status="FAILED ($why, exit $rc)"; fi
    local body
    body="job ${SLURM_JOB_ID:-} ${SLURM_JOB_NAME:-} on $(hostname): $status
checkpoint: $CKPT
task: $TASK  N=$N  seed=$SEED  num_envs=$NUM_ENVS
output: ${out:-<none>}
$(grep -E '^\[infer\] (Final|failure tags|wrote)' "$LOG_FILE" 2>/dev/null)"
    local attach=()
    [ -f "$summary" ] && attach=(--attach "$summary")
    [ -f "$out/contact_sheet.png" ] && attach+=(--attach "$out/contact_sheet.png")
    /usr/bin/python3 "$mail" -s "[HPC] inference ${SLURM_JOB_NAME:-infer}: $status" -b "$body" \
        --body-file "$LOG_FILE" --tail 40 "${attach[@]}" || true
}
trap 'rc=$?; notify $rc exit; rm -rf "${TMPDIR:-/nonexistent}"' EXIT
PY_PID=
on_term() {
    [ -n "$PY_PID" ] && kill -TERM "$PY_PID" 2>/dev/null
    notify 143 "stopped by Slurm (time limit in 5 min, or scancel)"
    trap - EXIT
    exit 143
}
trap on_term TERM

# Private temp dir: Isaac Lab logs to $TMPDIR/isaaclab/logs, and /tmp/isaaclab can belong to another user.
export TMPDIR="/tmp/${USER}/${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"

echo "host $(hostname)  job ${SLURM_JOB_ID:-}  $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ -d "$SIM_LIB_SHIM" ]; then
    export LD_LIBRARY_PATH="$SIM_LIB_SHIM${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# shellcheck disable=SC1091
source scripts/sim_env.sh
echo "[infer.sbatch] python: $(command -v python)"

args=(
    --task="$TASK"
    --policy_type="lerobot-$POLICY"
    --policy_checkpoint_path="$CKPT"
    --eval_rounds="$N"
    --seed="$SEED"
    --num_envs="$NUM_ENVS"
    --video="$VIDEO"
    --device=cuda
    --enable_cameras
    --headless
    --no_rate_limit
)
[ -n "${RUN_NAME:-}" ] && args+=(--run_name="$RUN_NAME")
# shellcheck disable=SC2086
# In the background + wait, so a TERM from Slurm reaches the trap at once (infer.py exits 1 on an exception).
python scripts/infer.py "${args[@]}" ${EXTRA_ARGS:-} &
PY_PID=$!
wait "$PY_PID"
