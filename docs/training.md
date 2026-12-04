# 训练指南

## 先 ACT，后 SmolVLA

ACT 跑通最快，是第一优先级。SmolVLA 是对照，不要同时开两个训练。

## ACT

```bash
bash scripts/train_act.sh <完整数据集 repo_id> 50000
```

- `--policy.type=act`，LeRobot 自动适配关节 / 动作维 / 相机
- 先跑 5000 步看 loss 下降，再放全量 50000 步
- 3090 24GB，batch 32 起步，OOM 降到 16

## SmolVLA

```bash
bash scripts/train_smolvla.sh <完整数据集 repo_id> 20000
```

- 基座 `lerobot/smolvla_base`，450M，官方推荐起步 50 条
- batch 64 是官方示例，3090 跑不动降到 32 / 16
- 必须用同一数据集才能和 ACT 公平对照

## 部署

```bash
bash scripts/rollout_act.sh [checkpoint 路径]
bash scripts/rollout_smolvla.sh [checkpoint 路径]
```

checkpoint 在 `outputs/train/<模型>_grasp_cup/checkpoints/last/pretrained_model`。
首次 rollout 务必有人盯着，随时准备拔电源。

## 记录

每次训练在 `experiments/README.md` 的表里留一行：数据集、steps、batch、checkpoint、成功率。
