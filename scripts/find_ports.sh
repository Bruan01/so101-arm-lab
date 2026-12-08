#!/usr/bin/env bash
# 找端口与相机：每次接臂先跑这个，再填 configs/env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh 2>/dev/null || true

echo "== USB 串口 =="
lerobot-find-port
echo ""
echo "== 相机 =="
lerobot-find-cameras || echo "若未找到相机，检查 USB 透传 / 换口 / 重插"
echo ""
echo "把上面输出的端口填进 configs/env.sh：ROBOT_PORT / TELEOP_PORT / CAM_*_INDEX"
echo "再跑：bash scripts/setup_motors.sh"
