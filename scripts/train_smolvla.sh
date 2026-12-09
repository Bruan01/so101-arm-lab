#!/usr/bin/env bash
# 通用 SmolVLA 微调 / 后训练脚本（兼容 macOS MPS 与 WSL2/Linux CUDA 3090）
# 用法：
#   bash scripts/train_smolvla.sh [DATASET_REPO_ID] [STEPS] [JOB_NAME] [POLICY_PATH]
# 例：
#   # 1. 从基座 lerobot/smolvla_base 微调（Route A / Route B）
#   bash scripts/train_smolvla.sh local/so101_green_cube_20261208_004756 20000 smolvla_green_cube_real
#   # 2. 从仿真 checkpoint 做真机后训练（Route C 两阶段后训练）
#   bash scripts/train_smolvla.sh local/so101_green_cube_20261208_004756 5000 smolvla_green_cube_sim2real \
#     outputs/train/smolvla_green_cube_sim/checkpoints/last/pretrained_model
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

DATASET="${1:-$DATASET_CUP}"
STEPS="${2:-20000}"
JOB_NAME="${3:-smolvla_grasp_cup}"
POLICY_PATH="${4:-lerobot/smolvla_base}"
SAVE_FREQ="${SAVE_FREQ:-2500}"

# SmolVLA (450M) 显存比 ACT 大：默认 3090 用 16，macOS MPS 用 4（可通过 SMOLVLA_BATCH_SIZE 覆盖）
if [ -z "${SMOLVLA_BATCH_SIZE:-}" ]; then
  if [ "$TRAIN_DEVICE" = "cuda" ]; then
    SMOLVLA_BATCH_SIZE=16
  else
    SMOLVLA_BATCH_SIZE=4
  fi
fi

# 单目 top / 双目 top+wrist 自动对齐 smolvla_base 的 camera1/2/3 特征键
# 仅在从基座 lerobot/smolvla_base 微调且未手动传 RENAME_MAP 时自动补齐
if [ -z "${RENAME_MAP:-}" ]; then
  if [ "$CAM_MODE" = "dual" ] && [ -n "${CAM_WRIST_INDEX:-}" ]; then
    RENAME_MAP='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
    EMPTY_CAMERAS="${EMPTY_CAMERAS:-1}"
  else
    RENAME_MAP='{"observation.images.top": "observation.images.camera1"}'
    EMPTY_CAMERAS="${EMPTY_CAMERAS:-2}"
  fi
else
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-0}"
fi

echo "== SmolVLA 训练 =="
echo "  policy:        $POLICY_PATH"
echo "  dataset:       $DATASET"
echo "  job_name:      $JOB_NAME"
echo "  device:        $TRAIN_DEVICE (batch_size=$SMOLVLA_BATCH_SIZE, steps=$STEPS)"
echo "  rename_map:    $RENAME_MAP"
echo "  empty_cameras: $EMPTY_CAMERAS"

ARGS=(
  --policy.path="$POLICY_PATH"
  --dataset.repo_id="$DATASET"
  --policy.device="$TRAIN_DEVICE"
  --policy.push_to_hub="$PUSH_TO_HUB"
  --policy.empty_cameras="$EMPTY_CAMERAS"
  --rename_map="$RENAME_MAP"
  --batch_size="$SMOLVLA_BATCH_SIZE"
  --num_workers="$TRAIN_NUM_WORKERS"
  --steps="$STEPS"
  --save_freq="$SAVE_FREQ"
  --output_dir="$OUTPUT_DIR/$JOB_NAME"
  --job_name="$JOB_NAME"
  --trackio.enable="${TRACKIO_ENABLE:-false}"
)

if [ -n "${SMOLVLA_LR:-}" ]; then
  ARGS+=(--policy.optimizer_lr="$SMOLVLA_LR")
fi

if [ "$PUSH_TO_HUB" = "true" ]; then
  ARGS+=(--policy.repo_id="${HF_USER}/${JOB_NAME}")
fi

lerobot-train "${ARGS[@]}"

echo "checkpoint: $OUTPUT_DIR/$JOB_NAME/checkpoints/last/pretrained_model"
