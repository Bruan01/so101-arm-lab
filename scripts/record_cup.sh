#!/usr/bin/env bash
# 录数据：桌面抓杯子，目标 50 条
# 操作：右方向键保存一条，左方向键删掉重录，Esc 结束并编码。
# 坏 take 当场删，不要留到训练时再筛。
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

# 允许传参覆盖条数：bash scripts/record_cup.sh 20
NUM_EPISODES="${1:-$DATASET_CUP_EPISODES}"

lerobot-record \
  --robot.type="$ROBOT_TYPE" \
  --robot.port="$ROBOT_PORT" \
  --robot.id="$ROBOT_ID" \
  --robot.cameras="$ROBOT_CAMERAS" \
  --teleop.type="$TELEOP_TYPE" \
  --teleop.port="$TELEOP_PORT" \
  --teleop.id="$TELEOP_ID" \
  --dataset.repo_id="$DATASET_CUP" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.single_task="$TASK_CUP" \
  --dataset.push_to_hub="$PUSH_TO_HUB" \
  --display_data="${DISPLAY_DATA:-true}"

echo "录完后登记到 data/datasets.md，并跑：python src/so101_lab/inspect_dataset.py --repo-id <完整 repo_id>"
