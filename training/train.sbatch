#!/bin/bash
# One LeRobot training run on Slurm. Normally submitted by
#   python training/tools/runs.py submit training/runs/<run>.yaml
# which sets the variables below from the run file. Submit from the repo root.
#
# Variables:
#   RUN               run name; also the Slurm job name (required)
#   REPO              HF dataset repo id (required)
#   POLICY            act or diffusion; reads training/policies/$POLICY.env (required)
#   OUTPUT_DIR        default outputs/train/$RUN (relative to the repo root)
#   STEPS, BATCH_SIZE, SEED
#   SAVE_FREQ         checkpoint every N steps (default 10000, so 100k steps keep 10 checkpoints; capped at STEPS)
#   DATASET_ROOT      local copy of the dataset (optional; keep it in $HOME, it reads faster)
#   DATASET_REVISION  HF dataset commit (optional)
#   VIDEO_BACKEND     torchcodec (default) or pyav
#   FFMPEG_LIB        FFmpeg 4-7 shared libraries for torchcodec (default $HOME/envs/ffmpeg7/lib,
#                     made with: conda create -p $HOME/envs/ffmpeg7 -c conda-forge --override-channels ffmpeg=7.1)
#   PRETRAINED        optional checkpoint folder (config.json + model.safetensors) to start from (transfer
#                     learning): passed as --policy.path instead of --policy.type. Weights and config come from
#                     it; $POLICY's settings still apply as overrides; normalization stats come from the new
#                     dataset. Use a checkpoint without temporal ensembling (or add
#                     --policy.temporal_ensemble_coeff=null to EXTRA_ARGS)
#   RESUME            1 = continue the run in OUTPUT_DIR from checkpoints/last (weights, optimizer state, step
#                     count and data settings from its train_config.json), up to STEPS. Only STEPS, SAVE_FREQ,
#                     the worker count and EXTRA_ARGS are taken from here; dataset and policy settings come from
#                     the saved config.
#   EXTRA_ARGS        extra lerobot-train arguments, appended last so they override the defaults
#   TRAIN_VENV        venv with lerobot-train (default .venv). The Blackwell GPUs (gres pro6000 on cp18) need a
#                     CUDA 12.8 torch: .venv has cu126 (no sm_120), the simulator venv has cu128
#   EXTRA_LD_PATH     prepended to LD_LIBRARY_PATH (e.g. the CUDA NPP libs torchcodec needs in that venv)
#SBATCH -p devq
#SBATCH --gres=shard:nvidia_geforce_rtx_4090:12
# cp17: its 4090s fail ("Unable to determine the device handle"); cp14: blacklisted for now (contention, NaN run).
#SBATCH --exclude=cp14,cp17
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -euo pipefail

: "${RUN:?set RUN to the run name}"
: "${REPO:?set REPO to the HF dataset repo id}"
: "${POLICY:?set POLICY to act or diffusion}"
OUTPUT_DIR=${OUTPUT_DIR:-outputs/train/$RUN}
STEPS=${STEPS:-200}
SAVE_FREQ=${SAVE_FREQ:-10000}
(( SAVE_FREQ > STEPS )) && SAVE_FREQ=$STEPS  # short runs (smoke tests) still save the last step
BATCH_SIZE=${BATCH_SIZE:-8}
SEED=${SEED:-1000}
VIDEO_BACKEND=${VIDEO_BACKEND:-torchcodec}
FFMPEG_LIB=${FFMPEG_LIB:-$HOME/envs/ffmpeg7/lib}

cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f training/train.sbatch ]] || { echo "submit from the repo root" >&2; exit 1; }
source "${TRAIN_VENV:-.venv}/bin/activate"
[[ -n "${EXTRA_LD_PATH:-}" ]] && export LD_LIBRARY_PATH=$EXTRA_LD_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# Self-test on the allocated GPU before training: CUDA kernels must run here, and torchcodec must load
# (else fall back to pyav, slower but always works).
python -c "import torch; x=torch.randn(512,512,device='cuda'); (x@x).sum().item(); print('self-test: cuda ok on', torch.cuda.get_device_name(0))" \
  || { echo "self-test: CUDA kernels do not run on this GPU with $(python -c 'import torch;print(torch.__version__)')" >&2; exit 1; }
if [[ "$VIDEO_BACKEND" == torchcodec ]] && ! LD_LIBRARY_PATH=$FFMPEG_LIB:${LD_LIBRARY_PATH:-} python -c "import torchcodec.decoders" 2>/dev/null; then
  echo "self-test: torchcodec does not load in $(command -v python); using VIDEO_BACKEND=pyav"; VIDEO_BACKEND=pyav
fi
if [[ "$VIDEO_BACKEND" == torchcodec ]]; then
  export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi

POLICY_FILE=training/policies/$POLICY.env
[[ -f "$POLICY_FILE" ]] || { echo "no $POLICY_FILE" >&2; exit 1; }
source "$POLICY_FILE"

# LeRobot refuses --policy.path together with --policy.type, so PRETRAINED replaces the type.
if [[ -n "${PRETRAINED:-}" ]]; then
  [[ -f "$PRETRAINED/config.json" && -f "$PRETRAINED/model.safetensors" ]] \
    || { echo "PRETRAINED=$PRETRAINED: no config.json + model.safetensors there" >&2; exit 1; }
  POLICY_SPEC=(--policy.path="$PRETRAINED")
else
  POLICY_SPEC=(--policy.type="$POLICY")
fi

DATA_ARGS=()
[[ -n "${DATASET_ROOT:-}" ]] && DATA_ARGS+=(--dataset.root="$DATASET_ROOT")
[[ -n "${DATASET_REVISION:-}" ]] && DATA_ARGS+=(--dataset.revision="$DATASET_REVISION")

echo "host=$(hostname) run=$RUN policy=$POLICY pretrained=${PRETRAINED:-none} repo=$REPO steps=$STEPS batch=$BATCH_SIZE seed=$SEED backend=$VIDEO_BACKEND commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# GPU memory every 10 s, so the peak ends up in the log. With a shard GPU it includes other jobs on the card.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

if [[ "${RESUME:-0}" == 1 ]]; then
  # Resume: LeRobot reloads the whole train config, the weights and the optimizer state from the checkpoint.
  RESUME_CFG=$OUTPUT_DIR/checkpoints/last/pretrained_model/train_config.json
  [[ -f "$RESUME_CFG" ]] || { echo "RESUME=1: no $RESUME_CFG" >&2; exit 1; }
  echo "resume: from $(readlink -f "$OUTPUT_DIR/checkpoints/last") up to step $STEPS"
  TRAIN_ARGS=(--config_path="$RESUME_CFG" --resume=true --dataset.video_backend="$VIDEO_BACKEND" --output_dir="$OUTPUT_DIR")
else
  TRAIN_ARGS=(
    --dataset.repo_id="$REPO" "${DATA_ARGS[@]}"
    --dataset.image_transforms.enable=true
    --dataset.video_backend="$VIDEO_BACKEND"
    "${POLICY_SPEC[@]}" --policy.device=cuda "${POLICY_ARGS[@]}"
    --policy.push_to_hub=false
    --batch_size="$BATCH_SIZE" --seed="$SEED"
    --output_dir="$OUTPUT_DIR" --job_name="$RUN"
    --wandb.enable=false
  )
fi

# shellcheck disable=SC2086
lerobot-train "${TRAIN_ARGS[@]}" \
  --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=100 \
  --num_workers="${SLURM_CPUS_PER_TASK:-8}" \
  ${EXTRA_ARGS:-} &
TRAIN_PID=$!

# NaN watchdog: a NaN loss never recovers, so stop the run at the first "loss:nan" line instead of
# training on for hours. The job then ends FAILED and the log says why.
LOG_FILE=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | sed -n 's/^ *StdOut=//p')
if [[ -n "$LOG_FILE" ]]; then
  (
    while kill -0 "$TRAIN_PID" 2>/dev/null; do
      if grep -q "loss:nan" "$LOG_FILE"; then
        echo "NaN watchdog: loss became NaN ($(grep -m1 -o 'step:[^ ]* .*loss:nan' "$LOG_FILE" | cut -c1-80)); stopping the run"
        kill -TERM "$TRAIN_PID"
        exit 0
      fi
      sleep 60
    done
  ) &
fi
wait "$TRAIN_PID"
