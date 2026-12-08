#!/usr/bin/env bash
# 微调 SmolVLA：基座 lerobot/smolvla_base，450M
# 用法：bash scripts/train_smolvla.sh [DATASET_REPO_ID] [STEPS]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

DATASET="${1:-$DATASET_CUP}"
STEPS="${2:-20000}"

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="$DATASET" \
  --batch_size=64 \
  --steps="$STEPS" \
  --output_dir="$OUTPUT_DIR/smolvla_grasp_cup" \
  --job_name=smolvla_grasp_cup \
  --policy.device="$TRAIN_DEVICE" \
  --trackio.enable=true

echo "checkpoint: $OUTPUT_DIR/smolvla_grasp_cup/checkpoints/last/pretrained_model"
echo "注意：3090 跑不动 batch 64 就改脚本里的 64 → 32 / 16"
