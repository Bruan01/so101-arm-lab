#!/usr/bin/env bash
# 合并仿真 + 真机数据集（供 Route C 混合共训）
# 用法：bash scripts/merge_sim_real_green_cube.sh [SIM_REPO_ID] [REAL_REPO_ID] [REAL_REPEAT] [OUT_REPO_ID]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

SIM_DS="${1:-local/so101_green_cube_sim_200ep}"
REAL_DS="${2:-$DATASET_GREEN_CUBE}"
REAL_REPEAT="${3:-3}"
OUT_DS="${4:-local/so101_green_cube_sim_real_mix}"

PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" python src/so101_lab/merge_datasets.py \
  --sim "$SIM_DS" \
  --real "$REAL_DS" \
  --real-repeat "$REAL_REPEAT" \
  --output "$OUT_DS"
