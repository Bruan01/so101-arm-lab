# SO101 Arm Lab — 唯一事实源（环境变量）
# 改这里，不改脚本。如需本机私有端口/相机覆盖，新建 configs/env.local.sh（已 gitignore）。
# 注意：端口在不同机器上会变，先跑 bash scripts/find_ports.sh 再填。

if [ -n "${BASH_SOURCE[0]:-}" ]; then
  _SO101_ENV_FILE="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  eval '_SO101_ENV_FILE="${(%):-%x}"'
else
  _SO101_ENV_FILE="$0"
fi
_SO101_ENV_DIR="$(cd "$(dirname "$_SO101_ENV_FILE")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$(cd "$_SO101_ENV_DIR/.." && pwd)}"
unset _SO101_ENV_FILE _SO101_ENV_DIR

# --- 自动定位 LeRobot 虚拟环境（优先仓库内 .venv，其次 third_party/lerobot/.venv，再回退到同级 ../lerobot/.venv）---
if [ -z "${LEROBOT_BIN:-}" ]; then
  for _cand in \
    "$REPO_ROOT/.venv/bin" \
    "$REPO_ROOT/third_party/lerobot/.venv/bin" \
    "$REPO_ROOT/../lerobot/.venv/bin"; do
    if [ -x "$_cand/lerobot-replay" ]; then
      export LEROBOT_BIN="$(cd "$_cand" && pwd)"
      break
    fi
  done
  unset _cand
fi
if [ -n "${LEROBOT_BIN:-}" ] && [[ ":$PATH:" != *":$LEROBOT_BIN:"* ]]; then
  export PATH="$LEROBOT_BIN:$PATH"
fi

# --- 可选：加载本机覆盖配置（不提交到 Git）---
if [ -f "$REPO_ROOT/configs/env.local.sh" ]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/configs/env.local.sh"
fi

# Hugging Face 用户名（数据集 repo_id 的前缀，如 Bruan01/so101_grasp_cup）
export HF_USER="${HF_USER:-Bruan01}"
# 默认离线本地落盘；要推送 Hugging Face Hub 时设为 true
export PUSH_TO_HUB="${PUSH_TO_HUB:-false}"

# --- 机器人 ---
export ROBOT_TYPE="${ROBOT_TYPE:-so101_follower}"
export ROBOT_ID="${ROBOT_ID:-foshan_so101_follower}"

# --- 遥操作 leader ---
export TELEOP_TYPE="${TELEOP_TYPE:-so101_leader}"
export TELEOP_ID="${TELEOP_ID:-foshan_so101_leader}"

# --- 按系统给出默认串口 / 相机模式 / 训练设备（均可通过环境变量或 env.local.sh 覆盖）---
if [ "$(uname -s)" = "Darwin" ]; then
  export ROBOT_PORT="${ROBOT_PORT:-/dev/tty.usbmodem5B901012121}"
  export TELEOP_PORT="${TELEOP_PORT:-/dev/tty.usbmodem_leader}"
  export CAM_MODE="${CAM_MODE:-top}"
  export CAM_TOP_INDEX="${CAM_TOP_INDEX:-0}"
  export CAM_WRIST_INDEX="${CAM_WRIST_INDEX:-}"
  export TRAIN_DEVICE="${TRAIN_DEVICE:-mps}"
  export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
  export TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-2}"
else
  export ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM0}"
  export TELEOP_PORT="${TELEOP_PORT:-/dev/ttyACM1}"
  export CAM_MODE="${CAM_MODE:-dual}"
  export CAM_TOP_INDEX="${CAM_TOP_INDEX:-1}"
  export CAM_WRIST_INDEX="${CAM_WRIST_INDEX:-0}"
  export TRAIN_DEVICE="${TRAIN_DEVICE:-cuda}"
  export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
  export TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-4}"
fi

# --- 相机（index 以 lerobot-find-cameras 输出为准，不要猜）---
export CAM_WIDTH="${CAM_WIDTH:-640}"
export CAM_HEIGHT="${CAM_HEIGHT:-480}"
export CAM_FPS="${CAM_FPS:-30}"

if [ -z "${ROBOT_CAMERAS:-}" ]; then
  if [ "$CAM_MODE" = "dual" ] && [ -n "${CAM_WRIST_INDEX:-}" ]; then
    export ROBOT_CAMERAS="{ top: {type: opencv, index_or_path: $CAM_TOP_INDEX, width: $CAM_WIDTH, height: $CAM_HEIGHT, fps: $CAM_FPS}, wrist: {type: opencv, index_or_path: $CAM_WRIST_INDEX, width: $CAM_WIDTH, height: $CAM_HEIGHT, fps: $CAM_FPS} }"
  else
    export ROBOT_CAMERAS="{ top: {type: opencv, index_or_path: $CAM_TOP_INDEX, width: $CAM_WIDTH, height: $CAM_HEIGHT, fps: $CAM_FPS} }"
  fi
fi

# --- 数据集与任务指令 ---
export DATASET_GREEN_CUBE_PREFIX="${DATASET_GREEN_CUBE_PREFIX:-local/so101_green_cube}"
export DATASET_GREEN_CUBE="${DATASET_GREEN_CUBE:-local/so101_green_cube_20261208_004756}"
export DATASET_GREEN_CUBE_EPISODES="${DATASET_GREEN_CUBE_EPISODES:-30}"
export TASK_GREEN_CUBE="Pick up the green cube and place it on the black mat."

export DATASET_CUP="${DATASET_CUP:-${HF_USER}/so101_grasp_cup}"
export DATASET_CUP_EPISODES="${DATASET_CUP_EPISODES:-50}"
export TASK_CUP="Pick up the cup on the table and place it in the target area."

# --- 训练输出目录（已被 .gitignore 排除）---
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/train}"
