#!/usr/bin/env bash
# 遥操作验收：leader 动，follower 跟。能动 = 第一步通过。
# 相机模式由 configs/env.sh 的 CAM_MODE 控制（top 单目 / dual 双目），无需相机可传 NO_CAM=1。
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

ARGS=(
  --robot.type="$ROBOT_TYPE"
  --robot.port="$ROBOT_PORT"
  --robot.id="$ROBOT_ID"
  --teleop.type="$TELEOP_TYPE"
  --teleop.port="$TELEOP_PORT"
  --teleop.id="$TELEOP_ID"
)

if [ "${NO_CAM:-0}" != "1" ]; then
  ARGS+=(--robot.cameras="$ROBOT_CAMERAS" --display_data="${DISPLAY_DATA:-true}")
fi

lerobot-teleoperate "${ARGS[@]}"
