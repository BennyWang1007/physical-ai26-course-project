#!/usr/bin/env bash
#SBATCH -p devq
#SBATCH -w cp18
#SBATCH --gres=gpu:3
#SBATCH -c 24
#SBATCH --mem=32G
#SBATCH -t 2-00:00:00
#SBATCH -J asl-cup3
#SBATCH -o /mnt/bapve/shome/cjchang/asl_cup/run3_%j.log
cd /mnt/bapve/shome/cjchang/asl_cup
export ASL_CUP_GPUS=$CUDA_VISIBLE_DEVICES ASL_CUP_SLOTS_PER_GPU=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export ASL_CUP_LOCAL=/tmp/asl_cup_run3_$SLURM_JOB_ID
echo "gpus=$CUDA_VISIBLE_DEVICES host=$(hostname) start=$(date -Is)"
/mnt/bapve/shome/cjchang/asl_cup/venv/bin/python /mnt/pve/uhome/cjchang/physical-ai26-course-project/scripts/asl/run_asl_cup.py \
  --config /mnt/bapve/shome/cjchang/asl_cup/config_run3.yaml \
  --task-md /mnt/pve/uhome/cjchang/physical-ai26-course-project/scripts/asl/tasks/pyramid6_measured_targets.md \
  --seed-k0 /mnt/bapve/shome/cjchang/asl_cup/runs/cup_pyramid6_sonnet55_medium_outcome/20261217_173007/iterations/k000/workflow
echo "exit=$? end=$(date -Is)"
