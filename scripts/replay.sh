#!/usr/bin/env bash
# 真机回放一条已录制的 Episode（检查动作一致性和机械臂标定）
# 用法：bash scripts/replay.sh [DATASET_REPO_ID] [EPISODE_INDEX]
# 例：bash scripts/replay.sh local/so101_green_cube_20261208_004756 0
# 安全提醒：运行前清空工作区、手远离从臂、确认 12V 电源已接通且随时可断电急停。
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

REPO_ID="${1:-$DATASET_GREEN_CUBE}"
EPISODE="${2:-0}"

echo "== 真机回放 =="
echo "  robot:   $ROBOT_TYPE ($ROBOT_ID @ $ROBOT_PORT)"
echo "  dataset: $REPO_ID"
echo "  episode: $EPISODE"
echo "⚠️  请确认工作区已清空、手远离机械臂。"

lerobot-replay \
  --robot.type="$ROBOT_TYPE" \
  --robot.port="$ROBOT_PORT" \
  --robot.id="$ROBOT_ID" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.episode="$EPISODE"
