#!/usr/bin/env bash
# 遥操作验收：leader 动，follower 跟。能动 = 第一步通过。
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

lerobot-teleoperate \
  --robot.type="$ROBOT_TYPE" \
  --robot.port="$ROBOT_PORT" \
  --robot.id="$ROBOT_ID" \
  --robot.cameras="{ top: {type: opencv, index_or_path: $CAM_TOP_INDEX, width: $CAM_WIDTH, height: $CAM_HEIGHT, fps: $CAM_FPS}, wrist: {type: opencv, index_or_path: $CAM_WRIST_INDEX, width: $CAM_WIDTH, height: $CAM_HEIGHT, fps: $CAM_FPS} }" \
  --teleop.type="$TELEOP_TYPE" \
  --teleop.port="$TELEOP_PORT" \
  --teleop.id="$TELEOP_ID"
