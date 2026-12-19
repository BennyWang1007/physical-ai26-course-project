#!/usr/bin/env bash
#SBATCH -p devq
#SBATCH -w cp18
#SBATCH --gres=gpu:3
#SBATCH -c 24
#SBATCH --mem=32G
#SBATCH -t 1-00:00:00
#SBATCH -J asl-t50a
#SBATCH -o /mnt/bapve/shome/cjchang/asl_cup/test50/a_%j.log
cd /mnt/bapve/shome/cjchang/asl_cup/test50
export ASL_CUP_GPUS=$CUDA_VISIBLE_DEVICES ASL_CUP_SLOTS_PER_GPU=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export ASL_CUP_LOCAL=/tmp/asl_cup_test50_$SLURM_JOB_ID
echo "gpus=$CUDA_VISIBLE_DEVICES host=$(hostname) start=$(date -Is) local=$ASL_CUP_LOCAL"
/mnt/bapve/shome/cjchang/asl_cup/venv/bin/python run.py r1_k6=/mnt/bapve/shome/cjchang/asl_cup/runs/cup_pyramid6_sonnet55_medium_outcome/20261217_173007/iterations/k006/eval_policy r1_k3=/mnt/bapve/shome/cjchang/asl_cup/runs/cup_pyramid6_sonnet55_medium_outcome/20261217_173007/iterations/k003/eval_policy r1_k0=/mnt/bapve/shome/cjchang/asl_cup/runs/cup_pyramid6_sonnet55_medium_outcome/20261217_173007/iterations/k000/eval_policy r2_k0=/mnt/bapve/shome/cjchang/asl_cup/runs/cup_pyramid6_sonnet55_medium_outcome_dev12_nohardcode/20261218_003829/iterations/k000/eval_policy
echo "exit=$? end=$(date -Is)"
