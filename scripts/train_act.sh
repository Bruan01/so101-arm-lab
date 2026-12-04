#!/usr/bin/env bash
# 训 ACT：先跑通，再放全量
# 用法：bash scripts/train_act.sh [DATASET_REPO_ID] [STEPS]
# 例：bash scripts/train_act.sh Bruan01/so101_grasp_cup_20261206_120000 50000
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

DATASET="${1:-$DATASET_CUP}"
STEPS="${2:-50000}"

lerobot-train \
  --dataset.repo_id="$DATASET" \
  --policy.type=act \
  --output_dir="$OUTPUT_DIR/act_grasp_cup" \
  --job_name=act_grasp_cup \
  --policy.device="$TRAIN_DEVICE" \
  --steps="$STEPS" \
  --batch_size=32 \
  --trackio.enable=true \
  --policy.repo_id="${HF_USER}/act_grasp_cup"

echo "checkpoint: $OUTPUT_DIR/act_grasp_cup/checkpoints/last/pretrained_model"
