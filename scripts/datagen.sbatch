#!/bin/bash
# Code-policy data collection (scripts/datagen/generate.py) on Slurm. Submit from the repo root:
#
#   REPO_ID=$USER/cup_pyramid_recovery N=100 SEED=7 INJECT=0.5 sbatch -J gen-recovery scripts/datagen.sbatch
#
# Variables:  REPO_ID (required)  N (episodes, default 100)  SEED (required, never 42)  INJECT (--inject_prob, default 0)
#             TASK (default HCIS-CupPyramid-SingleArm-v0)  SIM_VENV  SIM_LIB_SHIM  EXTRA_ARGS
#             SRC_PATH: prepended to PYTHONPATH so a worktree's packages/simulator/src wins over the editable install
#SBATCH -p devq
#SBATCH --exclude=cp08,cp09,cp11,cp12,cp13,cp14,cp15,cp17,cp19,cp20,cp21
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
: "${REPO_ID:?}" ; : "${SEED:?}"
TASK=${TASK:-HCIS-CupPyramid-SingleArm-v0}
N=${N:-100}
INJECT=${INJECT:-0}
THOME=${THOME:-/mnt/bapve/thome/$USER}
SIM_LIB_SHIM=${SIM_LIB_SHIM:-$THOME/envs/simlibs/shim}
export TMPDIR="/tmp/${USER}/${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
echo "host $(hostname)  job ${SLURM_JOB_ID:-}  $(date)"
[ -d "$SIM_LIB_SHIM" ] && export LD_LIBRARY_PATH="$SIM_LIB_SHIM${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
_repo=$PWD
source scripts/sim_env.sh
export PYTHONPATH="${SRC_PATH:-$_repo/packages/simulator/src}${PYTHONPATH:+:$PYTHONPATH}"
python scripts/datagen/generate.py --task "$TASK" --num_envs 1 --step_hz 1000 --num_demos "$N" --seed "$SEED" \
    --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id "$REPO_ID" --inject_prob "$INJECT" ${EXTRA_ARGS:-}
