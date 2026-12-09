#!/usr/bin/env bash
# 一键装环境：直接从仓库内置源码 third_party/lerobot (v0.7.1) 安装
# 兼容：macOS Apple Silicon (uv + MPS) 与 WSL2 Ubuntu 22.04 / Linux (uv 或 conda + RTX 3090 CUDA)
# 用法：
#   bash scripts/setup_env.sh            # 默认优先 uv，在 third_party/lerobot/.venv 安装
#   bash scripts/setup_env.sh --conda    # 在 WSL2/Linux 下使用 conda 创建 lerobot 环境
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="uv"
if [ "${1:-}" = "--conda" ]; then
  MODE="conda"
fi
OS="$(uname -s)"

echo "== 1. 检查系统 ($OS) =="
python3 --version || true
if [ "$OS" = "Darwin" ]; then
  ls /dev/tty.usbmodem* 2>/dev/null || echo "NOTE: 未检测到 /dev/tty.usbmodem*，机械臂未插或未上电"
else
  nvidia-smi | head -n 15 || echo "WARN: nvidia-smi 不可用，确认已在 WSL2 里装好 NVIDIA 驱动"
  ls /dev/ttyACM* 2>/dev/null || echo "NOTE: 未检测到 /dev/ttyACM*，臂未接或需 usbipd 透传（见 docs/setup.md）"
fi

if [ "$MODE" = "uv" ] && command -v uv >/dev/null 2>&1; then
  echo "== 2. 使用 uv 基于 third_party/lerobot 创建虚拟环境 (Python 3.12) =="
  (
    cd third_party/lerobot
    uv venv --python 3.12 .venv
    if [ "$OS" = "Darwin" ]; then
      uv pip install --python .venv/bin/python -e ".[core_scripts,training,feetech,smolvla]"
    else
      uv pip install --python .venv/bin/python -e ".[core_scripts,training,feetech,smolvla]"
    fi
  )
  echo "== 3. 自检 =="
  source configs/env.sh
  python -c "import lerobot, torch; print('lerobot', lerobot.__version__, 'cuda=', torch.cuda.is_available(), 'mps=', getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available())"
  python src/so101_lab/check_env.py || true
  echo "OK. 环境已就绪（scripts/*.sh 会自动识别 third_party/lerobot/.venv）。下一步：bash scripts/find_ports.sh"
  exit 0
fi

echo "== 2. 使用 conda 创建 lerobot 环境 (Python 3.12) =="
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 未找到 uv 或 conda，请先安装 uv（推荐）或 Miniforge，见 docs/setup.md"
  exit 1
fi
conda create -y -n lerobot python=3.12 || echo "环境已存在，跳过创建"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lerobot

echo "== 3. 装 ffmpeg + PyTorch（按系统/CUDA 版本来） =="
conda install -y ffmpeg -c conda-forge
if [ "$OS" = "Darwin" ]; then
  pip install torch torchvision
else
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 || pip install torch torchvision
fi

echo "== 4. 从仓库内源码安装 LeRobot (third_party/lerobot) =="
pip install -e "third_party/lerobot[core_scripts,training,feetech,smolvla]"

echo "== 5. 自检 =="
python -c "import lerobot; print('lerobot', lerobot.__version__)"
python src/so101_lab/check_env.py || true
echo "OK. 下一步：bash scripts/find_ports.sh"
