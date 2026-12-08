#!/usr/bin/env bash
# 部署 SmolVLA 真机跑（grasp_cup 任务）
# 用法：bash scripts/rollout_smolvla.sh [POLICY_PATH]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

POLICY="${1:-$OUTPUT_DIR/smolvla_grasp_cup/checkpoints/last/pretrained_model}"

lerobot-rollout \
  --strategy.type=base \
  --robot.type="$ROBOT_TYPE" \
  --robot.port="$ROBOT_PORT" \
  --robot.id="$ROBOT_ID" \
  --robot.cameras="$ROBOT_CAMERAS" \
  --policy.path="$POLICY" \
  --task="$TASK_CUP" \
  --duration="${DURATION:-60}" \
  --display_data="${DISPLAY_DATA:-true}"
