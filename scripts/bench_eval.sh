#!/usr/bin/env bash
# 在 SO-101 LIBERO-5 基准上评测任意 LeRobot checkpoint（默认同时测 5x5 ID + 2x5 OOD 橘/紫未见色）
# 用法：bash scripts/bench_eval.sh <POLICY_PATH> [TAG] [SPLIT: all_eval|eval|ood_eval]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

POLICY="${1:?用法: bash scripts/bench_eval.sh <POLICY_PATH> [TAG] [SPLIT]}"
TAG="${2:-$(basename "$(dirname "$(dirname "$(dirname "$POLICY")")")")}"
SPLIT="${3:-all_eval}"

PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" python src/so101_lab/bench/eval_benchmark.py \
  --policy "$POLICY" \
  --manifest configs/benchmarks/so101_libero5.json \
  --split "$SPLIT" \
  --device "$TRAIN_DEVICE" \
  --tag "$TAG" \
  --save-video-dir "outputs/videos/bench_${TAG}"
