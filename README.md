# SO101 Arm Lab — LeRobot SO101 机械臂实验室仓库

佛山大学政企大模型实验室 · 具身智能机械臂线

> 这是工程底座，不是教程。`every-embodied` 是学习地图（Datawhale 教程 fork），
> 本仓库是实验室的新仓库：以 LeRobot 为底座，目标是**真机跑通、能录数据、能训模型、能评成功率**。
> 新人照着 `docs/onboarding.md` 走，一天内跑通遥操作。

## 一句话路线

**周日拿臂 → 当天遥操作 → 第 1 周录 50 条抓杯子 → 第 2–3 周 ACT / SmolVLA 真机抓取 ≥ 7/10**

## 硬件

- 机械臂：LeRobot SO101 follower × 1（借用，深圳索码机器人）
- 遥操作：SO101 leader × 1（随臂一起借，缺一根线都动不了）
- 训练机：Windows + WSL2 Ubuntu 22.04 + 单卡 RTX 3090
- 相机：top（俯视）+ wrist（腕部），640×480 @ 30fps，见 `configs/robot.yaml`

## 仓库结构

```
so101-arm-lab/
├── scripts/          # 一键脚本：装环境 / 标定 / 遥操作 / 录数据 / 训练 / 部署 / 评测
├── configs/          # 唯一事实源：端口、相机、任务、训练超参（改这里，不改脚本）
│   ├── env.sh        # 端口 / robot_id / HF 用户名
│   ├── robot.yaml    # 相机与机器人配置
│   ├── tasks/grasp_cup.yaml
│   └── train/{act,smolvla}.yaml
├── calibration/      # 标定流程 + 标定文件备份（标定文件本身不进仓库，见 README）
├── data/             # 数据集规范 + 数据集登记表（原始视频/Parquet 不进仓库）
├── tasks/grasp_cup/  # 第一个任务：桌面抓杯子 — 定义、成功标准、摆放图
├── src/so101_lab/    # 评测、环境检查、数据集检查等小工具
├── docs/             # 新人文档：安装 / 标定 / 录制 / 训练 / 评测 / 排障 / 路线图
└── experiments/      # 每次训练/评测的结果登记（CSV 模板）
```

## 快速开始（已拿臂之后）

```bash
# 0. 一键装环境（WSL2 Ubuntu 22.04，Python 3.12，LeRobot 0.7.x）
bash scripts/setup_env.sh

# 1. 找端口、配电机、标定（只做一次，标定文件备份到 calibration/backups/）
bash scripts/find_ports.sh
bash scripts/setup_motors.sh
bash scripts/calibrate.sh

# 2. 遥操作验收：能动，录 30 秒视频
bash scripts/teleop.sh

# 3. 录数据：抓杯子，50 条
bash scripts/record_cup.sh

# 4. 训练（二选一，先 ACT）
bash scripts/train_act.sh
# 或
bash scripts/train_smolvla.sh

# 5. 真机部署 + 评测 10 次
bash scripts/rollout_act.sh
bash scripts/eval.sh --policy outputs/train/act_grasp_cup/checkpoints/last/pretrained_model --trials 10
```

详细步骤见 `docs/onboarding.md`。卡住先看 `docs/troubleshooting.md`，不要凭感觉改端口和标定。

## 任务状态

| 任务 | 状态 | 数据集 | 模型 | 真机成功率 |
|---|---|---|---|---|
| 桌面抓杯子 | 规划中 | 待录制（目标 50 条） | ACT / SmolVLA 待训 | 待评测（目标 ≥ 7/10） |

成功标准见 `tasks/grasp_cup/README.md`：抓起杯子、放到目标区、全程不掉、不撞桌。

## 两个模型怎么选

|  | ACT | SmolVLA |
|---|---|---|
| 本质 | 模仿学习，预测动作块 | 450M VLA，语言 + 视觉 → 动作 |
| 优点 | 跑通最快，单任务成功率高 | 能听指令换任务，泛化更好 |
| 缺点 | 换任务要重训 | 微调更贵，对数据质量更敏感 |
| 先做哪个 | **先 ACT** | ACT 跑通后再做 SmolVLA 对照 |

训练命令与超参见 `docs/training.md` 和 `configs/train/`。

## 与小车线的关系

小车（`wheeltec-c30d-yolo-follow`）负责移动 + 找物，SO101 负责抓取。
合起来是移动操作（mobile manipulation）完整闭环，是最终要讲的故事。
现在两条线独立跑，不要互相等。

## 贡献与分工

见 `docs/team.md`。原则：**你只负责你那块，验收标准写在任务文档里，数字进 `experiments/`。**

## 参考

- LeRobot 官方：https://github.com/huggingface/lerobot
- 学习地图（只读参考，不改）：https://github.com/Bruan01/every-embodied — 第 03 章 LeRobot + SO101，第 06 章 策略抓取 / VLA
- SmolVLA 论文：https://arxiv.org/abs/2506.01844

## 安全

- 真机上电前确认臂周围无人、无遮挡，夹爪不夹手。
- 首次 rollout 务必有人在急停位置（拔电源），不要无人值守跑。
- 标定 / 训练 / 部署的端口、ID 改 `configs/env.sh`，不要在命令行临时改完不登记。
