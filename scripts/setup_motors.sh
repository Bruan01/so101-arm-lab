#!/usr/bin/env bash
# 配电机 ID：follower 1-6（肩→肘→腕→夹爪），leader 同理
# 只在新臂 / 换电机时跑。按提示一次只接一个电机。
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

echo "== Follower =="
lerobot-setup-motors --robot.type="$ROBOT_TYPE" --robot.port="$ROBOT_PORT" --robot.id="$ROBOT_ID"
echo "== Leader =="
lerobot-setup-motors --teleop.type="$TELEOP_TYPE" --teleop.port="$TELEOP_PORT" --teleop.id="$TELEOP_ID"
echo "OK. 下一步：bash scripts/calibrate.sh"
