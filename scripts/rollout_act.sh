#!/usr/bin/env bash
# 部署 ACT 真机跑：先有人盯着，确认能动再放评测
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
  --robot.cameras="{ top: {type: opencv, index_or_path: $CAM_TOP_INDEX, width: $CAM_WIDTH, height: $CAM_HEIGHT, fps: $CAM_FPS}, wrist: {type: opencv, index_or_path: $CAM_WRIST_INDEX, width: $CAM_WIDTH, height: $CAM_HEIGHT, fps: $CAM_FPS} }" \
  --policy.path="$POLICY" \
  --task="Pick up the cup on the table and place it in the target area." \
  --duration=60
