#!/usr/bin/env bash
# 录数据：抓绿色方块放到黑色垫子上（默认单目 top，本地落盘不强推 HF）
# 用法：bash scripts/record_green_cube.sh [NUM_EPISODES] [REPO_ID_PREFIX]
# 操作：右方向键保存一条，左方向键删掉重录，Esc 结束并编码。
set -euo pipefail
cd "$(dirname "$0")/.."
CAM_MODE="${CAM_MODE:-top}"
source configs/env.sh

NUM_EPISODES="${1:-$DATASET_GREEN_CUBE_EPISODES}"
REPO_ID="${2:-$DATASET_GREEN_CUBE_PREFIX}"

lerobot-record \
  --robot.type="$ROBOT_TYPE" \
  --robot.port="$ROBOT_PORT" \
  --robot.id="$ROBOT_ID" \
  --robot.cameras="$ROBOT_CAMERAS" \
  --teleop.type="$TELEOP_TYPE" \
  --teleop.port="$TELEOP_PORT" \
  --teleop.id="$TELEOP_ID" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.single_task="$TASK_GREEN_CUBE" \
  --dataset.push_to_hub="$PUSH_TO_HUB" \
  --display_data="${DISPLAY_DATA:-true}"

echo "录完后登记到 data/datasets.md，并跑：python src/so101_lab/inspect_dataset.py --repo-id <完整 repo_id>"
