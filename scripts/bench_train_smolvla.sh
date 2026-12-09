#!/usr/bin/env bash
# 在 SO-101 LIBERO-5 多任务数据集上微调 SmolVLA（单目 top + 语言指令条件化）
# 用法：bash scripts/bench_train_smolvla.sh [DATASET_REPO_ID] [STEPS] [JOB_NAME]
set -euo pipefail
cd "$(dirname "$0")/.."
export CAM_MODE="${CAM_MODE:-top}"
source configs/env.sh

DATASET="${1:-local/so101_libero5_train_150ep}"
STEPS="${2:-30000}"
JOB_NAME="${3:-smolvla_so101_libero5}"

exec bash scripts/train_smolvla.sh "$DATASET" "$STEPS" "$JOB_NAME" "${POLICY_PATH:-lerobot/smolvla_base}"
