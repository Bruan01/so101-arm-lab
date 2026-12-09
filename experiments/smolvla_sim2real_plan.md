# SmolVLA Sim2Real 三阶段对照实验方案（`green_cube`）

> 目标：在统一任务（`Pick up the green cube and place it on the black mat.`、单目 `top` 640×480@30fps）下，系统对比 **纯真机 / 纯仿真 / 仿真+真机后训练** 的仿真成功率与真机成功率（含换位置泛化）。

## 1. 一键执行顺序

> 建议在 **WSL2 + RTX 3090** 的 LeRobot 环境下执行正式 20k 步训练；先确保已装 `smolvla` 与 `mujoco`：
> ```bash
> bash scripts/setup_env.sh
> # 若环境中还没有 mujoco（用于仿真采集/评测）：
> uv pip install --python third_party/lerobot/.venv/bin/python mujoco opencv-python
> ```

### Route A：纯真机 30 条微调 SmolVLA（基线对照）
```bash
# 1. 500 步冒烟（验证数据加载、相机键映射、显存占用）
bash scripts/train_green_cube_smolvla.sh local/so101_green_cube_20261208_004756 500 smolvla_green_cube_smoke

# 2. 20k 步正式微调（3090 默认 batch_size=16，显存富裕可设 SMOLVLA_BATCH_SIZE=32）
bash scripts/train_green_cube_smolvla.sh local/so101_green_cube_20261208_004756 20000 smolvla_green_cube_real_30ep

# 3. 仿真评测 (50 次) + 真机评测 (10 次)
bash scripts/sim_eval_green_cube.sh outputs/train/smolvla_green_cube_real_30ep/checkpoints/last/pretrained_model 50 smolvla_real
bash scripts/eval.sh --policy outputs/train/smolvla_green_cube_real_30ep/checkpoints/last/pretrained_model --trials 10 --tag smolvla_real_30ep
```

### Route B：MuJoCo 域随机化仿真采集 + 纯仿真微调 SmolVLA
```bash
# 1. 采集 200 条随机化仿真数据（LeRobot v3.0 格式，与真机完全同构）
bash scripts/sim_collect_green_cube.sh 200 local/so101_green_cube_sim_200ep 42

# 2. 20k 步纯仿真微调
bash scripts/train_green_cube_smolvla.sh local/so101_green_cube_sim_200ep 20000 smolvla_green_cube_sim_200ep

# 3. 仿真闭环评测 (50 次) + 真机零样本摸底 (10 次)
bash scripts/sim_eval_green_cube.sh outputs/train/smolvla_green_cube_sim_200ep/checkpoints/last/pretrained_model 50 smolvla_sim
bash scripts/eval.sh --policy outputs/train/smolvla_green_cube_sim_200ep/checkpoints/last/pretrained_model --trials 10 --tag smolvla_sim_zero_shot
```

### Route C：仿真 + 真机后训练 / 混合共训（两种范式任选或都对比）
```bash
# 方式 1：两阶段后训练（Sim 20k checkpoint -> Real 30ep 低学习率 5k 步微调）
bash scripts/posttrain_green_cube_smolvla.sh posttrain

# 方式 2：混合共训（200 sim + 3x30 real = 290 ep 合并后从 smolvla_base 联合训 20k 步）
bash scripts/merge_sim_real_green_cube.sh local/so101_green_cube_sim_200ep local/so101_green_cube_20261208_004756 3 local/so101_green_cube_sim_real_mix
bash scripts/posttrain_green_cube_smolvla.sh cotrain

# 评测对比（重点加测“方块偏移标定位置 ±3~5cm”的泛化成功率）
bash scripts/sim_eval_green_cube.sh outputs/train/smolvla_green_cube_sim2real_post/checkpoints/last/pretrained_model 50 smolvla_post
bash scripts/eval.sh --policy outputs/train/smolvla_green_cube_sim2real_post/checkpoints/last/pretrained_model --trials 10 --tag smolvla_sim2real_post
bash scripts/eval.sh --policy outputs/train/smolvla_green_cube_sim_real_mix/checkpoints/last/pretrained_model --trials 10 --tag smolvla_sim_real_mix
```

## 2. 实验结果对照表（跑完后填入）

| 实验组 | 策略 | 训练数据 | 步数 | 仿真成功率 (50次) | 真机标定位 (10次) | 真机偏移位 (10次) | 备注 |
|---|---|---|---|---|---|---|---|
| Baseline | ACT | Real 30ep | 20k | — / 50 | — / 10 | — / 10 | 已有 `act_green_cube_30ep` |
| Route A | SmolVLA | Real 30ep | 20k | — / 50 | — / 10 | — / 10 | 纯真机对照 |
| Route B | SmolVLA | Sim 200ep (DR) | 20k | — / 50 | — / 10 | — / 10 | 观察 zero-shot sim2real gap |
| Route C1 | SmolVLA | Sim 200ep → Real 30ep | 20k+5k | — / 50 | — / 10 | — / 10 | 两阶段后训练 (`lr=2.5e-5`) |
| Route C2 | SmolVLA | Sim 200ep + 3×Real 30ep | 20k | — / 50 | — / 10 | — / 10 | 混合共训 |
