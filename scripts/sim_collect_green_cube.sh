#!/usr/bin/env bash
# Route B：用 MuJoCo 批量采集 green_cube 域随机化仿真数据（LeRobot v3.0 格式）
# 用法：bash scripts/sim_collect_green_cube.sh [EPISODES] [REPO_ID] [SEED]
# 例：  bash scripts/sim_collect_green_cube.sh 200 local/so101_green_cube_sim_200ep 42
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

EPISODES="${1:-200}"
REPO_ID="${2:-local/so101_green_cube_sim_${EPISODES}ep}"
SEED="${3:-42}"

PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" python src/so101_lab/sim_green_cube_dataset.py \
  --repo-id "$REPO_ID" \
  --episodes "$EPISODES" \
  --seed "$SEED" \
  --randomize \
  --task "$TASK_GREEN_CUBE"
