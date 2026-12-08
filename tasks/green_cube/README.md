# 任务：抓绿色方块放到黑色垫子上（`green_cube`）

首个已在真机上跑通「标定 → 遥操作 → 录制 → 回放 → ACT 训练 → Rollout」全链路的验证任务。

## 指令

英文（进数据集，勿随意改动）：`Pick up the green cube and place it on the black mat.`

## 桌面与相机摆放

- **目标物体**：绿色小方块，放置于桌面固定起始区。
- **目标区**：桌面黑色垫子（black mat）。
- **相机**：当前采用单目俯视相机 `top`（640×480 @ 30fps）。固定机位后不要移动相机；移动相机需重新录数据。

## 已有本地数据集与模型

- 试录数据集：`local/so101_green_cube_20261208_001429`（5 条 / 4,476 帧）
- 正式数据集：`local/so101_green_cube_20261208_004756`（30 条 / 17,177 帧）
- ACT 权重（本地 `outputs/`，不入库）：
  - `outputs/train/act_green_cube_smoke/checkpoints/last/pretrained_model`（500 steps）
  - `outputs/train/act_green_cube_30ep/checkpoints/last/pretrained_model`（20,000 steps）

## 常用命令

```bash
# 1. 真机回放验证（默认回放 30 条数据集的第 0 条）
bash scripts/replay.sh
bash scripts/replay.sh local/so101_green_cube_20261208_004756 1

# 2. 录制新数据（默认单目 top，不自动推送 HF）
bash scripts/record_green_cube.sh 30

# 3. 训练 ACT（macOS 自动 mps + batch 8；Linux/WSL2 自动 cuda + batch 32）
bash scripts/train_green_cube_act.sh local/so101_green_cube_20261208_004756 20000

# 4. 真机部署 Rollout（开启 Rerun 实时可视化）
bash scripts/rollout_green_cube.sh
```

## 成功标准（评测时人眼判）

1. 夹爪夹住绿色方块并离桌
2. 方块完整落在黑色垫子区域内，不掉出垫外
3. 全程不撞桌、不夹手、无异常卡死

三条全满足记 `1`，否则记 `0`，用 `scripts/eval.sh` 写入 `experiments/results.csv`。
