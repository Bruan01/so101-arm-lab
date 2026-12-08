# 安装指南

本仓库已内置验证过的 LeRobot 源码（`third_party/lerobot`，v0.7.1，来源 `Seeed-Projects/lerobot @ d490e472`），支持 **macOS（Apple Silicon）** 和 **Windows WSL2 Ubuntu 22.04（RTX 3090）** 两套环境。

## 方案 A：macOS Apple Silicon（推荐用 `uv`，适合采数据 / 回放 / 调试 / ACT 训练）

1. 确保已安装 `uv` 与 `ffmpeg`（`brew install ffmpeg`）。
2. 一键基于仓库内置源码创建环境：
   ```bash
   bash scripts/setup_env.sh
   ```
   脚本会在 `third_party/lerobot/.venv` 下安装 Python 3.12 与 `-e ".[core_scripts,training,feetech]"`。
3. 本仓库所有 `scripts/*.sh` 会自动定位 `.venv`（按 `.venv/bin` → `third_party/lerobot/.venv/bin` → `../lerobot/.venv/bin` → 系统 `PATH` 顺序），无需每次手动 `source activate`。
4. 串口设备名为 `/dev/tty.usbmodem*`（先跑 `bash scripts/find_ports.sh` 确认），如需覆盖本机串口/相机索引，写入 `configs/env.local.sh`（已被 `.gitignore` 排除）。

## 方案 B：Windows + WSL2 Ubuntu 22.04 + RTX 3090（大 batch 训练 / SmolVLA）

- 在 WSL2 里跑 LeRobot，不要在 Windows 原生 Python 里跑。

### USB 透传（WSL2 必做）

SO101 是 USB 串口设备，WSL2 默认看不到。Windows 上用 usbipd：

```powershell
# Windows PowerShell（管理员）
usbipd list
usbipd bind --busid <BUSID>
usbipd attach --wsl --busid <BUSID>
```

附上后 WSL2 里应能看到 `/dev/ttyACM0` / `/dev/ttyACM1`。看不到先查这一步，不要先重装。
相机同理：USB 相机也要透传，或直接接在 WSL2 能读到的口上。

### 安装

```bash
# 使用 uv（推荐）
bash scripts/setup_env.sh

# 或使用 conda
bash scripts/setup_env.sh --conda
```

注意：使用 conda 且 CUDA 版本与脚本默认（CUDA 12.1）不同时，先按 PyTorch 官网调整 `scripts/setup_env.sh` 中的 torch 安装行。

## 验证

```bash
source configs/env.sh
python src/so101_lab/check_env.py
lerobot-find-port
lerobot-find-cameras
```
