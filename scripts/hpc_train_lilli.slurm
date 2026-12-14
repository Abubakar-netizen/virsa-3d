#!/bin/bash
#SBATCH --job-name=virsa3d_lilli_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/lilli_train_%j.out

set -euo pipefail
mkdir -p logs

source ~/.bashrc || true
conda activate virsa3d || source venv/bin/activate || true

python scripts/train_lilli_gpu.py \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --output-dir src/lilli_ai/lilli_lora_adapter \
  --epochs 4
