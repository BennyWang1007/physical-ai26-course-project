#!/bin/bash
# Policy training (ACT or Diffusion Policy) on the HPC Slurm cluster.
#
# Submit from the repo root, passing settings as environment variables:
#   REPO=lerobot/pusht JOB=act_pusht_smoke STEPS=200 \
#     sbatch --time=00:30:00 scripts/train/train.sbatch
#   POLICY=diffusion REPO=LouisChang/cup_pyramid_base100 \
#     DATASET_ROOT=$HOME/pa26_datasets/LouisChang/cup_pyramid_base100 JOB=dp_base100 STEPS=50000 SAVE_FREQ=10000 \
#     sbatch --gres=gpu:nvidia_geforce_rtx_4090:1 --time=2-00:00:00 scripts/train/train.sbatch
#
# Variables:
#   REPO           HF dataset repo id (required)
#   JOB            job name; checkpoints go to $THOME/physical-ai26-course-project/outputs/train/$JOB (required)
#   POLICY         act (default) or diffusion
#   STEPS          training steps (default 200)
#   SAVE_FREQ      checkpoint interval (default: STEPS)
#   BATCH_SIZE     default 8
#   SEED           default 1000
#   DATASET_ROOT   local copy of the dataset (optional; keep datasets being trained on in $HOME, it reads faster)
#   VIDEO_BACKEND  torchcodec (default) or pyav
#   FFMPEG_LIB     FFmpeg 4-7 shared libraries for torchcodec (default $HOME/envs/ffmpeg7/lib,
#                  made with: conda create -p $HOME/envs/ffmpeg7 -c conda-forge --override-channels ffmpeg=7.1)
#   EXTRA_ARGS     extra lerobot-train arguments, appended last so they override the defaults below
#
# Override the resources on the sbatch command line (e.g. --gres=gpu:nvidia_geforce_rtx_4090:1 --time=2-00:00:00).
#SBATCH -p devq
#SBATCH --gres=shard:nvidia_geforce_rtx_4090:12
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -J train

set -euo pipefail

: "${REPO:?set REPO to the HF dataset repo id}"
: "${JOB:?set JOB to the job name}"
POLICY=${POLICY:-act}
STEPS=${STEPS:-200}
SAVE_FREQ=${SAVE_FREQ:-$STEPS}
BATCH_SIZE=${BATCH_SIZE:-8}
SEED=${SEED:-1000}
VIDEO_BACKEND=${VIDEO_BACKEND:-torchcodec}
FFMPEG_LIB=${FFMPEG_LIB:-$HOME/envs/ffmpeg7/lib}

PROJECT=${THOME:?THOME is not set}/physical-ai26-course-project
OUTPUT_DIR=$PROJECT/outputs/train/$JOB

cd "$PROJECT"
source .venv/bin/activate
if [[ "$VIDEO_BACKEND" == torchcodec ]]; then
  export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi

case "$POLICY" in
  act)
    # 100 actions = 1.7 s at 60 fps.
    POLICY_ARGS=(--policy.chunk_size=100 --policy.n_action_steps=100)
    ;;
  diffusion)
    # Upstream defaults (horizon 16, 8 executed actions) cover only 0.27 s / 0.13 s at 60 fps.
    # horizon 64 = 1.07 s, 32 executed actions = 0.53 s; drop_n_last_frames = horizon - n_action_steps - n_obs_steps + 1.
    # 640x480 images are resized to 320x240, then randomly cropped to 95% (center crop at inference).
    POLICY_ARGS=(--policy.n_obs_steps=2 --policy.horizon=64 --policy.n_action_steps=32
                 --policy.drop_n_last_frames=31
                 --policy.resize_shape="[240,320]" --policy.crop_ratio=0.95)
    ;;
  *)
    echo "unknown POLICY=$POLICY (expected act or diffusion)" >&2
    exit 1
    ;;
esac

ROOT_ARGS=()
if [[ -n "${DATASET_ROOT:-}" ]]; then
  ROOT_ARGS=(--dataset.root="$DATASET_ROOT")
fi

echo "host=$(hostname) job=$JOB policy=$POLICY repo=$REPO steps=$STEPS batch=$BATCH_SIZE seed=$SEED backend=$VIDEO_BACKEND"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Log GPU memory every 10 s so peak usage ends up in the job log.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

# shellcheck disable=SC2086
lerobot-train \
  --dataset.repo_id="$REPO" "${ROOT_ARGS[@]}" \
  --dataset.image_transforms.enable=true \
  --dataset.video_backend="$VIDEO_BACKEND" \
  --policy.type="$POLICY" --policy.device=cuda "${POLICY_ARGS[@]}" \
  --policy.push_to_hub=false \
  --batch_size="$BATCH_SIZE" --seed="$SEED" \
  --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=100 \
  --num_workers="${SLURM_CPUS_PER_TASK:-8}" \
  --output_dir="$OUTPUT_DIR" --job_name="$JOB" \
  --wandb.enable=false \
  ${EXTRA_ARGS:-}
