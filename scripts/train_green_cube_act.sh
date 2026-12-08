#!/usr/bin/env bash
# 训 ACT（green_cube 任务）：兼容 macOS MPS 与 Linux/WSL2 CUDA
# 用法：bash scripts/train_green_cube_act.sh [DATASET_REPO_ID] [STEPS] [JOB_NAME]
# 例：bash scripts/train_green_cube_act.sh local/so101_green_cube_20261208_004756 20000 act_green_cube_30ep
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

DATASET="${1:-$DATASET_GREEN_CUBE}"
STEPS="${2:-20000}"
JOB_NAME="${3:-act_green_cube_30ep}"
SAVE_FREQ="${SAVE_FREQ:-2500}"

ARGS=(
  --dataset.repo_id="$DATASET"
  --policy.type=act
  --policy.device="$TRAIN_DEVICE"
  --policy.push_to_hub="$PUSH_TO_HUB"
  --output_dir="$OUTPUT_DIR/$JOB_NAME"
  --job_name="$JOB_NAME"
  --steps="$STEPS"
  --batch_size="$TRAIN_BATCH_SIZE"
  --num_workers="$TRAIN_NUM_WORKERS"
  --save_freq="$SAVE_FREQ"
  --trackio.enable="${TRACKIO_ENABLE:-false}"
)

if [ "$PUSH_TO_HUB" = "true" ]; then
  ARGS+=(--policy.repo_id="${HF_USER}/${JOB_NAME}")
fi

lerobot-train "${ARGS[@]}"

echo "checkpoint: $OUTPUT_DIR/$JOB_NAME/checkpoints/last/pretrained_model"
