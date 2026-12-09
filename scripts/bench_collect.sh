#!/usr/bin/env bash
# 采集 SO-101 LIBERO-5 基准的 5 任务 × 30 train = 150 条多任务 LeRobot v3.0 数据集
# 用法：bash scripts/bench_collect.sh [REPO_ID]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

REPO_ID="${1:-local/so101_libero5_train_150ep}"

PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" python src/so101_lab/bench/collect_benchmark.py \
  --manifest configs/benchmarks/so101_libero5.json \
  --repo-id "$REPO_ID"
