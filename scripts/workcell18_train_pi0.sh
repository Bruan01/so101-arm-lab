#!/usr/bin/env bash
# Fine-tune π₀ (pi0 / pi05 / pi0_fast) on the SO101-Workcell-18 dual-camera dataset.
# Usage:
#   bash scripts/workcell18_train_pi0.sh [DATASET_REPO_ID] [STEPS] [JOB_NAME] [POLICY_TYPE] [PRETRAINED_PATH]
# Examples:
#   # 1. Full π₀ fine-tuning from lerobot/pi0_base on CUDA GPU:
#   bash scripts/workcell18_train_pi0.sh local/so101_workcell18_train 30000 pi0_workcell18 pi0 lerobot/pi0_base
#   # 2. Lower-VRAM action-expert-only fine-tuning:
#   TRAIN_EXPERT_ONLY=true PI0_BATCH_SIZE=16 bash scripts/workcell18_train_pi0.sh local/so101_workcell18_train 20000 pi0_workcell18_expert
#   # 3. π₀.₅ fine-tuning from lerobot/pi05_base:
#   bash scripts/workcell18_train_pi0.sh local/so101_workcell18_train 30000 pi05_workcell18 pi05 lerobot/pi05_base
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/env.sh
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$REPO_ROOT/data/datasets}"

DATASET="${1:-local/so101_workcell18_train}"
STEPS="${2:-30000}"
JOB_NAME="${3:-pi0_workcell18}"
POLICY_TYPE="${4:-pi0}"
PRETRAINED_PATH="${5:-lerobot/pi0_base}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
TRAIN_EXPERT_ONLY="${TRAIN_EXPERT_ONLY:-false}"
FREEZE_VISION="${FREEZE_VISION:-false}"
GRAD_CKPT="${GRAD_CKPT:-true}"
COMPILE_MODEL="${COMPILE_MODEL:-false}"

if [ -z "${PI0_BATCH_SIZE:-}" ]; then
  if [ "$TRAIN_DEVICE" = "cuda" ]; then
    PI0_BATCH_SIZE=8
  else
    PI0_BATCH_SIZE=2
  fi
fi

if [ -z "${PI0_DTYPE:-}" ]; then
  if [ "$TRAIN_DEVICE" = "cuda" ]; then
    PI0_DTYPE="bfloat16"
  else
    PI0_DTYPE="float32"
  fi
fi

echo "== SO101-Workcell-18 π₀ Fine-Tuning =="
echo "  policy_type:       $POLICY_TYPE"
echo "  pretrained_path:   $PRETRAINED_PATH"
echo "  dataset:           $DATASET"
echo "  job_name:          $JOB_NAME"
echo "  device / dtype:    $TRAIN_DEVICE / $PI0_DTYPE (batch_size=$PI0_BATCH_SIZE, steps=$STEPS)"
echo "  train_expert_only: $TRAIN_EXPERT_ONLY | grad_ckpt: $GRAD_CKPT"

ARGS=(
  --dataset.repo_id="$DATASET"
  --policy.type="$POLICY_TYPE"
  --policy.pretrained_path="$PRETRAINED_PATH"
  --policy.device="$TRAIN_DEVICE"
  --policy.dtype="$PI0_DTYPE"
  --policy.gradient_checkpointing="$GRAD_CKPT"
  --policy.compile_model="$COMPILE_MODEL"
  --policy.freeze_vision_encoder="$FREEZE_VISION"
  --policy.train_expert_only="$TRAIN_EXPERT_ONLY"
  --policy.push_to_hub="$PUSH_TO_HUB"
  --batch_size="$PI0_BATCH_SIZE"
  --num_workers="$TRAIN_NUM_WORKERS"
  --steps="$STEPS"
  --save_freq="$SAVE_FREQ"
  --output_dir="$OUTPUT_DIR/$JOB_NAME"
  --job_name="$JOB_NAME"
  --trackio.enable="${TRACKIO_ENABLE:-false}"
)

if [ -n "${PI0_LR:-}" ]; then
  ARGS+=(--policy.optimizer_lr="$PI0_LR")
fi

if [ "$PUSH_TO_HUB" = "true" ]; then
  ARGS+=(--policy.repo_id="${HF_USER}/${JOB_NAME}")
fi

lerobot-train "${ARGS[@]}"

echo "checkpoint: $OUTPUT_DIR/$JOB_NAME/checkpoints/last/pretrained_model"
