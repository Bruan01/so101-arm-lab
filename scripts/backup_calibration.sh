#!/usr/bin/env bash
# 备份标定文件到 calibration/backups/<日期>/（本地备份，不提交到 Git）
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh 2>/dev/null || true

DEST="calibration/backups/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$DEST"
SRC="$HOME/.cache/huggingface/lerobot/calibration"
if [ -d "$SRC" ]; then
  cp -r "$SRC" "$DEST/"
  echo "已备份到 $DEST"
  ls -R "$DEST" | head -n 50
else
  echo "WARN: 未找到 $SRC，先跑 calibrate.sh"
  exit 1
fi
