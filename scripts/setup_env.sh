#!/usr/bin/env bash
# 一键装环境：WSL2 Ubuntu 22.04 + Python 3.12 + LeRobot 0.7.x + RTX 3090
# 用法：bash scripts/setup_env.sh
# 参考：LeRobot 官方安装指南 + SmolVLA 文档（2026-12 核对）
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. 检查系统 =="
python3 --version || true
nvidia-smi | head -n 15 || echo "WARN: nvidia-smi 不可用，确认已在 WSL2 里装好 NVIDIA 驱动"
ls /dev/ttyACM* 2>/dev/null || echo "NOTE: 未检测到 /dev/ttyACM*，臂未接或需 usbipd 透传（见 docs/setup.md）"

echo "== 2. 创建 conda 环境 lerobot (Python 3.12) =="
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 未找到 conda，请先装 Miniforge/Miniconda，见 docs/setup.md"
  exit 1
fi
conda create -y -n lerobot python=3.12 || echo "环境已存在，跳过创建"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lerobot

echo "== 3. 装 ffmpeg + PyTorch（按 CUDA 版本来，LeRobot 不会帮你修） =="
conda install -y ffmpeg -c conda-forge
# 3090 + CUDA 12.x 示例；若 CUDA 版本不同，先按 torch 官网改这行
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 || pip install torch torchvision

echo "== 4. 装 LeRobot（含 feetech 电机 + 训练 + SmolVLA） =="
pip install 'lerobot[core_scripts,training,feetech,smolvla]'

echo "== 5. 自检 =="
python -c "import lerobot; print('lerobot', lerobot.__version__)"
lerobot-find-port || true
python src/so101_lab/check_env.py || true

echo "OK. 下一步：bash scripts/find_ports.sh"
