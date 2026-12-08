# 训练与部署指南

## 先 ACT，后 SmolVLA

ACT 跑通最快，是第一优先级。SmolVLA 是对照，不要同时开两个训练。

## ACT

```bash
# 已跑通的 green_cube 任务（单目 top）
bash scripts/train_green_cube_act.sh local/so101_green_cube_20261208_004756 20000

# 抓杯子任务
bash scripts/train_act.sh <完整数据集 repo_id> 50000
```

- `--policy.type=act`，LeRobot 自动适配关节 / 动作维 / 相机数
- 建议先跑 500–5000 步冒烟看 loss 下降，再放全量（20,000–50,000 步）
- `configs/env.sh` 会自动适配设备：
  - macOS Apple Silicon：默认 `TRAIN_DEVICE=mps`，`batch_size=8`，`num_workers=2`
  - WSL2 / Linux 3090：默认 `TRAIN_DEVICE=cuda`，`batch_size=32`（OOM 可改 `TRAIN_BATCH_SIZE=16`）

## SmolVLA

```bash
bash scripts/train_smolvla.sh <完整数据集 repo_id> 20000
```

- 基座 `lerobot/smolvla_base`，450M，官方推荐起步 50 条
- batch 64 是官方示例，3090 跑不动降到 32 / 16
- 必须用同一数据集才能和 ACT 公平对照

## 部署（Rollout）

```bash
# green_cube（单目 top，默认打开 Rerun 实时可视化）
bash scripts/rollout_green_cube.sh

# grasp_cup
bash scripts/rollout_act.sh [checkpoint 路径]
bash scripts/rollout_smolvla.sh [checkpoint 路径]
```

checkpoint 默认在 `outputs/train/<job_name>/checkpoints/last/pretrained_model`（`outputs/` 已在 `.gitignore` 中排除，不入库）。
首次 rollout 务必有人盯着，随时准备拔 12V 电源。

## 记录

每次训练在 `experiments/README.md` 留一行：日期、任务、模型、数据集、设备、steps、batch、完整 checkpoint 路径、真机成功率。
