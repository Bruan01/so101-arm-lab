#!/usr/bin/env bash
# Closed-loop MuJoCo evaluation of a trained π₀ / π₀.₅ / SmolVLA policy on SO101-Workcell-18.
# Usage:
#   bash scripts/workcell18_eval_pi0.sh <POLICY_PATH> [TAG] [SPLIT: eval|ood_eval|all_eval] [SAVE_VIDEO_DIR]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/workcell18_eval_pi0.sh <policy_path> [tag] [split] [save_video_dir]" >&2
  exit 1
fi

POLICY_PATH="$1"
TAG="${2:-pi0_workcell18}"
SPLIT="${3:-all_eval}"
SAVE_VIDEO_DIR="${4:-}"
MANIFEST="${MANIFEST:-configs/benchmarks/so101_workcell18.json}"

ARGS=(
  --policy "$POLICY_PATH"
  --manifest "$MANIFEST"
  --split "$SPLIT"
  --device "$TRAIN_DEVICE"
  --tag "$TAG"
)
if [ -n "$SAVE_VIDEO_DIR" ]; then
  ARGS+=(--save-video-dir "$SAVE_VIDEO_DIR")
fi

PYTHONPATH="src:." python -m so101_lab.workcell18.eval_policy "${ARGS[@]}"
