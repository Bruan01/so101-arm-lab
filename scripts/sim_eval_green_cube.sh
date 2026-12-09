#!/usr/bin/env bash
# 在 MuJoCo 仿真里闭环评测任意 LeRobot checkpoint（ACT / SmolVLA）
# 用法：bash scripts/sim_eval_green_cube.sh <POLICY_PATH> [EPISODES] [TAG]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

POLICY="${1:?用法: bash scripts/sim_eval_green_cube.sh <POLICY_PATH> [EPISODES] [TAG]}"
EPISODES="${2:-50}"
TAG="${3:-$(basename "$(dirname "$(dirname "$(dirname "$POLICY")")")")}"

PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" python src/so101_lab/sim_eval_policy.py \
  --policy "$POLICY" \
  --episodes "$EPISODES" \
  --device "$TRAIN_DEVICE" \
  --task "$TASK_GREEN_CUBE" \
  --save-video-dir "outputs/videos/sim_eval_${TAG}" \
  --save-json "experiments/sim_eval_${TAG}.json"
