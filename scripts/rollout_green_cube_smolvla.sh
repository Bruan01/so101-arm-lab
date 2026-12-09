#!/usr/bin/env bash
# 部署 SmolVLA 真机跑（green_cube 单目 top 任务）
# 用法：bash scripts/rollout_green_cube_smolvla.sh [POLICY_PATH] [DURATION_S]
# 安全提醒：首次 rollout 务必有人盯着，随时准备拔电源急停。
set -euo pipefail
cd "$(dirname "$0")/.."
export CAM_MODE="${CAM_MODE:-top}"
source configs/env.sh

POLICY="${1:-$OUTPUT_DIR/smolvla_green_cube_real_30ep/checkpoints/last/pretrained_model}"
DURATION="${2:-60}"

echo "== 真机 Rollout SmolVLA (green_cube) =="
echo "  robot:    $ROBOT_TYPE ($ROBOT_ID @ $ROBOT_PORT)"
echo "  cameras:  $ROBOT_CAMERAS"
echo "  policy:   $POLICY"
echo "  task:     $TASK_GREEN_CUBE"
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
