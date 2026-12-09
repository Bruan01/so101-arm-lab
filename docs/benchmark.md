# SO-101 LIBERO-5 Benchmark Suite (`so101_libero5`)

面向 SO-101 单臂（单目俯视 `top` 相机 640×480@30fps + 语言指令条件化）的 LIBERO 风格多任务仿真基准：
- **5 个任务** × **30 个固定 train instance**（共 150 条演示） + **5 个固定 held-out eval instance**（共 25 个评测实例）。
- 场景物理尺寸与真机实测完全对齐：**30 × 22 cm 黑色鼠标垫**、**2.5 cm 方块**、白色 SO-101 机械臂、`use_degrees=True` + 夹爪 `0..100` 关节单位。
- 所有 175 个实例冻结在 [so101_libero5.json](file:///Users/mac/CODE/so101-arm-lab/configs/benchmarks/so101_libero5.json) 中，且经 MuJoCo IK 专家 100% 物理可解校验，确保不同模型（ACT / Diffusion Policy / SmolVLA / $\pi_{0.5}$）在同一套 train/eval 划分下公平对比。

## 任务列表

| # | Task Name | Language Instruction | 考察维度 | Train / Eval |
|---|---|---|---|---|
| 1 | `green_cube_to_mat` | `Pick up the green cube and place it on the black mat.` | 基础单物体抓放（直接对齐真机 30ep） | 30 / 5 |
| 2 | `red_cube_to_mat` | `Pick up the red cube and place it on the black mat.` | 语言-颜色定位（含绿色干扰块） | 30 / 5 |
| 3 | `yellow_cube_to_mat` | `Pick up the yellow cube and place it on the black mat.` | 语言-颜色定位（含蓝色干扰块） | 30 / 5 |
| 4 | `clutter_green_to_mat` | `Pick up the green cube among the blocks and place it on the black mat.` | 多物体杂乱场景抗干扰（3 块同桌） | 30 / 5 |
| 5 | `cup_to_mat` | `Pick up the white cup and place it on the black mat.` | 物体几何泛化（圆柱杯，对齐 `grasp_cup`） | 30 / 5 |

### 零样本未见颜色 OOD 评测集（不进入训练集）

| # | Task Name | Language Instruction | 考察维度 | Eval |
|---|---|---|---|---|
| OOD-1 | `ood_orange_to_mat` | `Pick up the orange cube and place it on the black mat.` | 零样本未见色（橘块 + 绿干扰块） | 5 |
| OOD-2 | `ood_purple_to_mat` | `Pick up the purple cube and place it on the black mat.` | 零样本未见色（紫块 + 黄干扰块） | 5 |

> **成功判据**：目标物体落入黑垫范围内并稳定静止、夹爪张开释放，且干扰物体未被推上黑垫。

## 一键工作流（在 LeRobot 环境中执行）

```bash
# 1. 采集 5 任务 × 30 train = 150 条多任务 LeRobot v3.0 数据集
bash scripts/bench_collect.sh local/so101_libero5_train_150ep

# 2. 训练多任务策略（以 SmolVLA 为例；3090 默认 batch_size=16）
bash scripts/bench_train_smolvla.sh local/so101_libero5_train_150ep 30000 smolvla_so101_libero5

# 3. 在 5 任务 × 5 held-out eval = 25 个实例上闭环评测（输出 Markdown + JSON 榜单与视频）
bash scripts/bench_eval.sh outputs/train/smolvla_so101_libero5/checkpoints/last/pretrained_model smolvla_libero5
```

评测报告会自动写入 `experiments/bench_<tag>.md` 和 `experiments/bench_<tag>.json`，每个任务的前 2 条评测视频保存在 `outputs/videos/bench_<tag>/`。
