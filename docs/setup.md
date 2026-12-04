# 安装指南

## 机器

- Windows + WSL2 Ubuntu 22.04 + RTX 3090（单卡）
- WSL2 里跑 LeRobot，不要在 Windows 原生 Python 里跑

## USB 透传（WSL2 必做）

SO101 是 USB 串口设备，WSL2 默认看不到。Windows 上用 usbipd：

```powershell
# Windows PowerShell（管理员）
usbipd list
usbipd bind --busid <BUSID>
usbipd attach --wsl --busid <BUSID>
```

附上后 WSL2 里应能看到 `/dev/ttyACM0` / `/dev/ttyACM1`。看不到先查这一步，不要先重装。

相机同理：USB 相机也要透传，或直接接在 WSL2 能读到的口上。

## 安装

```bash
bash scripts/setup_env.sh
```

脚本做的事：conda 建 `lerobot` 环境（Python 3.12）→ 装 ffmpeg → 装 torch（CUDA 12.1 示例）→ `pip install 'lerobot[core_scripts,training,feetech,smolvla]'`

注意：PyTorch 必须按你的 CUDA 版本装，LeRobot 不会帮你修。CUDA 版本不同，先改脚本里的 torch 安装行。

## 验证

```bash
python src/so101_lab/check_env.py
lerobot-find-port
lerobot-find-cameras
```
