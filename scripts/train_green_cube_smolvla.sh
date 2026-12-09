#!/usr/bin/env bash
# Route A：用 green_cube 现有真机 30 条数据微调 SmolVLA（单目 top）
# 用法：
#   bash scripts/train_green_cube_smolvla.sh [DATASET_REPO_ID] [STEPS] [JOB_NAME]
# 例：
#   # 500 步冒烟测试
#   bash scripts/train_green_cube_smolvla.sh local/so101_green_cube_20261208_004756 500 smolvla_green_cube_smoke
#   # 20000 步正式训练（与 act_green_cube_30ep 同数据集公平对照）
#   bash scripts/train_green_cube_smolvla.sh local/so101_green_cube_20261208_004756 20000 smolvla_green_cube_real_30ep
set -euo pipefail
cd "$(dirname "$0")/.."
export CAM_MODE="${CAM_MODE:-top}"
source configs/env.sh

DATASET="${1:-$DATASET_GREEN_CUBE}"
STEPS="${2:-20000}"
JOB_NAME="${3:-smolvla_green_cube_real_30ep}"

exec bash scripts/train_smolvla.sh "$DATASET" "$STEPS" "$JOB_NAME" "${POLICY_PATH:-lerobot/smolvla_base}"
