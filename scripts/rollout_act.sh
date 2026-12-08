#!/usr/bin/env bash
# 部署 ACT 真机跑（grasp_cup 任务）：先有人盯着，确认能动再放评测
# 用法：bash scripts/rollout_act.sh [POLICY_PATH]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

POLICY="${1:-$OUTPUT_DIR/act_grasp_cup/checkpoints/last/pretrained_model}"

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
