# SO101 Arm Lab — 唯一事实源（环境变量）
# 改这里，不改脚本。改完提交，让所有人用同一套 ID / 端口。
# 注意：端口在不同机器上会变，先跑 scripts/find_ports.sh 再填。

# Hugging Face 用户名（数据集 repo_id 的前缀，如 Bruan01/so101_grasp_cup）
export HF_USER="${HF_USER:-Bruan01}"

# --- 机器人 ---
export ROBOT_TYPE="so101_follower"
export ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM0}"
export ROBOT_ID="${ROBOT_ID:-foshan_so101_follower}"

# --- 遥操作 leader ---
export TELEOP_TYPE="so101_leader"
export TELEOP_PORT="${TELEOP_PORT:-/dev/ttyACM1}"
export TELEOP_ID="${TELEOP_ID:-foshan_so101_leader}"

# --- 相机（index 以 lerobot-find-cameras 的输出为准，不要猜）---
# top: 俯视相机；wrist: 腕部相机
export CAM_TOP_INDEX="${CAM_TOP_INDEX:-1}"
export CAM_WRIST_INDEX="${CAM_WRIST_INDEX:-0}"
export CAM_WIDTH=640
export CAM_HEIGHT=480
export CAM_FPS=30

# --- 数据集 ---
export DATASET_CUP="${HF_USER}/so101_grasp_cup"
export DATASET_CUP_EPISODES=50

# --- 训练 ---
export TRAIN_DEVICE="cuda"
export OUTPUT_DIR="outputs/train"
