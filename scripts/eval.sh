#!/usr/bin/env bash
# 评测：跑 N 次 rollout，人工记成功/失败，算成功率写进 experiments/
# 用法：bash scripts/eval.sh --policy <path> --trials 10 --tag act_v1
# 这脚本不自动判成功——真机成功要人眼确认，见 docs/evaluation.md
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

POLICY=""
TRIALS=10
TAG="eval_$(date +%Y%m%d_%H%M)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --policy) POLICY="$2"; shift 2;;
    --trials) TRIALS="$2"; shift 2;;
    --tag) TAG="$2"; shift 2;;
    *) echo "未知参数 $1"; exit 1;;
  esac
done
if [ -z "$POLICY" ]; then echo "用法：bash scripts/eval.sh --policy <path> --trials 10"; exit 1; fi

echo "评测 $TRIALS 次：$POLICY"
echo "每轮：复位杯子到标记区 → 跑 rollout → 人工记 1/0 → 写 experiments/results.csv"
python src/so101_lab/eval.py --policy "$POLICY" --trials "$TRIALS" --tag "$TAG" --interactive
