#!/usr/bin/env bash
# Generate the frozen, expert-verified SO101-Workcell-18 manifest.
# Usage:
#   bash scripts/workcell18_manifest.sh [OUT_JSON] [TRAIN_TIER13] [TRAIN_TIER45] [EVAL_PER_TASK]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

OUT_JSON="${1:-configs/benchmarks/so101_workcell18.json}"
TRAIN_T13="${2:-30}"
TRAIN_T45="${3:-50}"
EVAL_N="${4:-5}"

PYTHONPATH="src:." python -m so101_lab.workcell18.generate_manifest \
  --out "$OUT_JSON" \
  --train-tier13 "$TRAIN_T13" \
  --train-tier45 "$TRAIN_T45" \
  --eval-per-task "$EVAL_N" \
  --ood-per-task "$EVAL_N"
