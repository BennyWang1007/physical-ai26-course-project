#!/usr/bin/env bash
#SBATCH -p devq
#SBATCH -w cp18
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -t 1-00:00:00
#SBATCH -J asl-t50d
#SBATCH -o /mnt/bapve/shome/cjchang/asl_cup/test50/d_%j.log
cd /mnt/bapve/shome/cjchang/asl_cup/test50
export ASL_CUP_GPUS=$CUDA_VISIBLE_DEVICES ASL_CUP_SLOTS_PER_GPU=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export ASL_CUP_LOCAL=/tmp/asl_cup_test50_$SLURM_JOB_ID
echo "gpus=$CUDA_VISIBLE_DEVICES host=$(hostname) start=$(date -Is) local=$ASL_CUP_LOCAL"
/mnt/bapve/shome/cjchang/asl_cup/venv/bin/python run.py r2_k6=/mnt/bapve/shome/cjchang/asl_cup/runs/cup_pyramid6_sonnet55_medium_outcome_dev12_nohardcode/20261218_003829/iterations/k006/eval_policy r2_k3=/mnt/bapve/shome/cjchang/asl_cup/runs/cup_pyramid6_sonnet55_medium_outcome_dev12_nohardcode/20261218_003829/iterations/k003/eval_policy
echo "exit=$? end=$(date -Is)"
