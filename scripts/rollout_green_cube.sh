#!/usr/bin/env bash
# 部署 ACT 真机跑（green_cube 单目 top 任务，默认打开 Rerun 可视化）
# 用法：bash scripts/rollout_green_cube.sh [POLICY_PATH] [DURATION_S]
# 安全提醒：首次 rollout 务必有人盯着，随时准备拔电源急停。
set -euo pipefail
cd "$(dirname "$0")/.."
CAM_MODE="${CAM_MODE:-top}"
source configs/env.sh

POLICY="${1:-$OUTPUT_DIR/act_green_cube_30ep/checkpoints/last/pretrained_model}"
DURATION="${2:-60}"

echo "== 真机 Rollout (green_cube) =="
echo "  robot:    $ROBOT_TYPE ($ROBOT_ID @ $ROBOT_PORT)"
echo "  cameras:  $ROBOT_CAMERAS"
echo "  policy:   $POLICY"
echo "  duration: ${DURATION}s"

lerobot-rollout \
  --strategy.type=base \
  --robot.type="$ROBOT_TYPE" \
  --robot.port="$ROBOT_PORT" \
  --robot.id="$ROBOT_ID" \
  --robot.cameras="$ROBOT_CAMERAS" \
  --policy.path="$POLICY" \
  --task="$TASK_GREEN_CUBE" \
  --duration="$DURATION" \
  --display_data="${DISPLAY_DATA:-true}"
