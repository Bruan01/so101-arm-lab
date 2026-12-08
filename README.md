# SO101 Arm Lab — LeRobot SO101 机械臂实验室仓库

佛山大学政企大模型实验室 · 具身智能机械臂线

> 这是工程底座，不是教程。`every-embodied` 是学习地图（Datawhale 教程 fork），
> 本仓库是实验室的统一工程仓库：内置已验证的 `third_party/lerobot`（`Seeed-Projects/lerobot` v0.7.1），目标是**真机跑通、能录数据、能回放验收、能训模型、能评成功率**。
> 新人照着 `docs/onboarding.md` 走，一天内跑通遥操作。

## 一句话路线

**拿臂标定 → 遥操作 + 真机回放验收 → `green_cube` 最小闭环（30 条 + ACT） → `grasp_cup` 正式任务（50 条 + ACT / SmolVLA ≥ 7/10）**

## 硬件

- 机械臂：LeRobot SO101 follower × 1（借用，深圳索码机器人）
- 遥操作：SO101 leader × 1（随臂一起借，缺一根线都动不了）
- 开发 / 训练机：
  - macOS Apple Silicon（`uv` + MPS，单目 `top` 快速采集、回放、调试与小 batch ACT 训练）
  - Windows + WSL2 Ubuntu 22.04 + 单卡 RTX 3090（CUDA 大 batch ACT / SmolVLA 训练）
- 相机：单目 `top`（俯视）或双目 `top` + `wrist`（腕部），640×480 @ 30fps，见 `configs/robot.yaml`

## 仓库结构

```
so101-arm-lab/
├── third_party/
│   ├── lerobot/      # 内置 LeRobot v0.7.1 源码（来源见 third_party/UPSTREAM.md）
│   └── UPSTREAM.md   # 上游来源、commit 锁定与安装说明
├── scripts/          # 一键脚本：装环境 / 标定 / 遥操作 / 录数据 / 回放 / 训练 / 部署 / 评测
├── configs/          # 唯一事实源：端口、相机、任务、训练超参（改这里，不改脚本）
│   ├── env.sh        # 自动识别 macOS/WSL2 与 .venv，统一端口 / ID / 相机 / 任务
│   ├── robot.yaml    # 相机与机器人配置对照表
│   ├── tasks/{green_cube,grasp_cup}.yaml
│   └── train/{act,smolvla}.yaml
├── calibration/      # 标定流程 + 标定文件本地备份（备份目录不入库）
├── data/             # 数据集规范 + 数据集登记表（原始视频/Parquet 不入库）
├── tasks/
│   ├── green_cube/   # 已跑通闭环的验证任务：抓绿色方块放黑垫
│   └── grasp_cup/    # 规划主任务：桌面抓杯子
├── src/so101_lab/    # 评测、环境检查、数据集检查等小工具
├── docs/             # 新人文档：安装 / 标定 / 录制 / 训练 / 评测 / 排障 / 路线图
└── experiments/      # 每次训练/评测的结果登记（Markdown + CSV）
```

## 快速开始（已拿臂之后）

```bash
# 0. 一键装环境（直接从仓库内 third_party/lerobot 安装，自动适配 macOS uv / WSL2 conda）
bash scripts/setup_env.sh

# 1. 找端口、配电机、标定（标定文件备份到 calibration/backups/）
bash scripts/find_ports.sh
bash scripts/setup_motors.sh
bash scripts/calibrate.sh

# 2. 遥操作验收：能动，录 30 秒视频
bash scripts/teleop.sh

# 3. 录数据 + 真机回放验收（以已跑通的 green_cube 为例；抓杯子用 scripts/record_cup.sh）
bash scripts/record_green_cube.sh 30
bash scripts/replay.sh local/so101_green_cube_20261208_004756 0

# 4. 训练（先 ACT，macOS 自动 MPS + batch 8，WSL2 自动 CUDA + batch 32）
bash scripts/train_green_cube_act.sh local/so101_green_cube_20261208_004756 20000
# 抓杯子任务：
# bash scripts/train_act.sh
# bash scripts/train_smolvla.sh

# 5. 真机部署 + 定量评测 10 次
bash scripts/rollout_green_cube.sh
bash scripts/eval.sh --policy outputs/train/act_green_cube_30ep/checkpoints/last/pretrained_model --trials 10 --tag act_green_cube_v1
```

> 机器私有串口/相机索引建议写在 `configs/env.local.sh`（已在 `.gitignore` 中排除），避免多人提交互相覆盖。

详细步骤见 `docs/onboarding.md`。卡住先看 `docs/troubleshooting.md`，不要凭感觉改端口和标定。

## 任务状态

| 任务 | 状态 | 数据集 | 模型 | 真机成功率 |
|---|---|---|---|---|
| 抓绿方块放黑垫（`green_cube`） | 闭环跑通，待 10 轮定量评测 | `local/so101_green_cube_20261208_004756`（30 条，单目） | ACT 20,000 steps（MPS） | 待定量记分（已跑通 replay + rollout） |
| 桌面抓杯子（`grasp_cup`） | 规划中 | 待录制（目标 50 条，双目） | ACT / SmolVLA 待训 | 待评测（目标 ≥ 7/10） |

成功标准见 `tasks/green_cube/README.md` 与 `tasks/grasp_cup/README.md`。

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
- 内置 LeRobot 上游来源：https://github.com/Seeed-Projects/lerobot（v0.7.1，见 `third_party/UPSTREAM.md`）
- 学习地图（只读参考，不改）：https://github.com/Bruan01/every-embodied — 第 03 章 LeRobot + SO101，第 06 章 策略抓取 / VLA
- SmolVLA 论文：https://arxiv.org/abs/2506.01844

## 安全

- 真机上电/回放前确认臂周围无人、无遮挡，夹爪不夹手。
- 首次 replay / rollout 务必有人在急停位置（随时拔 12V 电源），不要无人值守跑。
- 公共配置改 `configs/env.sh`，本机私有串口/相机索引写进 `configs/env.local.sh`。
