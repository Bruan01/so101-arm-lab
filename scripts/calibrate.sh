#!/usr/bin/env bash
# 标定：follower + leader 各一次。标定前把每个关节放到中间位置。
# 标定文件在 ~/.cache/huggingface/lerobot/calibration/，不进仓库，跑完立即备份。
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

echo "== 标定 follower：$ROBOT_ID ($ROBOT_PORT) =="
echo "先把各关节摆到中间位置，再按提示操作。"
lerobot-calibrate --robot.type="$ROBOT_TYPE" --robot.port="$ROBOT_PORT" --robot.id="$ROBOT_ID"

echo "== 标定 leader：$TELEOP_ID ($TELEOP_PORT) =="
lerobot-calibrate --teleop.type="$TELEOP_TYPE" --teleop.port="$TELEOP_PORT" --teleop.id="$TELEOP_ID"

bash scripts/backup_calibration.sh
echo "OK. 下一步：bash scripts/teleop.sh（验收：能动，录 30 秒视频）"
