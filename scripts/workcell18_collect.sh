#!/usr/bin/env bash
# Export SO101-Workcell-18 demonstrations (dual camera top + wrist @ 30Hz) to LeRobot v3.0.
# Usage:
#   bash scripts/workcell18_collect.sh [REPO_ID] [MANIFEST_JSON] [MAX_EP_PER_TASK]
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$REPO_ROOT/data/datasets}"

REPO_ID="${1:-local/so101_workcell18_train}"
MANIFEST="${2:-configs/benchmarks/so101_workcell18.json}"
MAX_EP="${3:-}"

ARGS=(
  --manifest "$MANIFEST"
  --repo-id "$REPO_ID"
)
if [ -n "$MAX_EP" ]; then
  ARGS+=(--max-episodes-per-task "$MAX_EP")
fi

PYTHONPATH="src:." python -m so101_lab.workcell18.collect_dataset "${ARGS[@]}"
