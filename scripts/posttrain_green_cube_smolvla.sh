#!/usr/bin/env bash
# Route C：仿真 + 真机后训练 / 混合共训（SmolVLA green_cube）
# 用法：
#   # 模式 1（两阶段后训练）：从仿真训好的 SmolVLA checkpoint 继续在真机 30 条上低学习率微调
#   bash scripts/posttrain_green_cube_smolvla.sh posttrain [SIM_CKPT] [REAL_DS] [STEPS]
#
#   # 模式 2（混合共训）：用合并后的 sim+real 数据集从 lerobot/smolvla_base 联合微调
#   bash scripts/posttrain_green_cube_smolvla.sh cotrain [MIX_DS] [STEPS]
set -euo pipefail
cd "$(dirname "$0")/.."
export CAM_MODE="${CAM_MODE:-top}"
source configs/env.sh

MODE="${1:-posttrain}"

if [ "$MODE" = "posttrain" ]; then
  SIM_CKPT="${2:-$OUTPUT_DIR/smolvla_green_cube_sim_200ep/checkpoints/last/pretrained_model}"
  REAL_DS="${3:-$DATASET_GREEN_CUBE}"
  STEPS="${4:-5000}"
  # 两阶段后训练降低学习率，保留仿真学到的空间泛化同时对齐真机视觉与动力学
  export SMOLVLA_LR="${SMOLVLA_LR:-2.5e-5}"
  exec bash scripts/train_smolvla.sh "$REAL_DS" "$STEPS" smolvla_green_cube_sim2real_post "$SIM_CKPT"
elif [ "$MODE" = "cotrain" ]; then
  MIX_DS="${2:-local/so101_green_cube_sim_real_mix}"
  STEPS="${3:-20000}"
  exec bash scripts/train_smolvla.sh "$MIX_DS" "$STEPS" smolvla_green_cube_sim_real_mix lerobot/smolvla_base
else
  echo "未知模式: $MODE（仅支持 posttrain 或 cotrain）"
  exit 1
fi
