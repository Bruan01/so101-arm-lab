# 新人 Onboarding：一天跑通遥操作

目标：新人拿到臂 + 这台电脑，一天内做到“leader 动，follower 跟，录 30 秒视频”。

## 上午：环境（2 小时）

1. 克隆本仓库，读 README
2. `bash scripts/setup_env.sh`（WSL2 Ubuntu 22.04，Python 3.12，LeRobot 0.7.x）
3. `python src/so101_lab/check_env.py` 全 OK
4. 卡住看 `docs/setup.md` → `docs/troubleshooting.md`

## 下午：标定 + 遥操作（2 小时）

1. 接臂 + 相机，`bash scripts/find_ports.sh`，填 `configs/env.sh`
2. `bash scripts/setup_motors.sh`（只在新臂时做）
3. `bash scripts/calibrate.sh`，备份标定文件
4. `bash scripts/teleop.sh`，验收：能动，录 30 秒视频发群里

## 验收标准

- [ ] 环境自检全 OK
- [ ] 端口 / 相机已登记进 `configs/env.sh`
- [ ] 标定文件已备份
- [ ] 遥操作视频 30 秒

做不到就停下来问，不要自己改端口、改标定、重装环境三件套一起上。
