#!/bin/bash
#SBATCH --job-name=dreamer
#SBATCH --partition=short
#SBATCH --reservation=a2i2026-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a6000:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -e
cd "$DATA/world_models_paper"

srun .venv/bin/python -u scripts/train_dreamer.py \
  --name "arc-${SLURM_JOB_ID}" \
  --backend cuda \
  --train-every 5 \
  --updates-per-train 8 \
  --eval-every 80000 \
  --checkpoint-every 16000 \
  --num-eval-episodes 16 \
  --cfg.actor-entropy-weight 0.0005 \
  --seq-length 64 \
  --batch-size 16 \
  --total-steps 1600000
