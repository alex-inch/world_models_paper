#!/bin/bash
#SBATCH --job-name=dreamer-long
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_sku:H100|gpu_sku:L40S|gpu_sku:A100"
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -e
cd "$DATA/world_models_paper"

srun .venv/bin/python -u scripts/train_dreamer.py \
  --name "arc-${SLURM_JOB_ID}-long" \
  --backend cuda \
  --train-every 1 \
  --updates-per-train 2 \
  --eval-every 80000 \
  --checkpoint-every 40000 \
  --num-eval-episodes 64 \
  --cfg.actor-entropy-weight 0.0005 \
  --seq-length 64 \
  --batch-size 32 \
  --total-steps 1600000 \
  --cfg.dtype bfloat16 \
  --critic-lr 0.00001 \
  --actor-lr 0.00001 \
  --replay-capacity 100000 \
  --seed 75
