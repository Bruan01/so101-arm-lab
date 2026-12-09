#!/usr/bin/env bash
# 用真机 SO-101 主动臂实时遥操 MuJoCo 仿真从动臂（可选直接录成 LeRobot v3.0 数据集）
# 用法：
#   # 1. 纯体验 / 调试仿真手感（不录盘）
#   bash scripts/sim_teleop.sh
#   # 2. 录制成 LeRobot 数据集（窗口内按 空格 开始/保存，按 r 重置，按 q 退出）
#   bash scripts/sim_teleop.sh --task-name green_cube_to_mat --repo-id local/so101_sim_teleop_green_cube
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

echo "== SO-101 主臂 -> MuJoCo 仿真从臂遥操 =="
echo "  leader port: $TELEOP_PORT (id=$TELEOP_ID)"
echo "  按键：空格=开始/保存一条 | r=重置场景 | q=退出"

PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" python src/so101_lab/sim_teleop.py \
  --port "$TELEOP_PORT" \
  --id "$TELEOP_ID" \
  "$@"
