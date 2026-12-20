# SO101-Workcell-18：纯仿真单工作台 18 任务复杂基准（面向 π₀ / π₀.₅ 训练）

**状态：v1.0 已冻结**（配置文件：[workcell18.yaml](../../configs/tasks/workcell18.yaml)）。

## 1. 设计目标

`SO101-Workcell-18` 是一个**纯 MuJoCo 仿真、单共享工作台、18 个多模态/长时序任务 + 6 个 OOD 组合泛化任务**的语言条件化操作任务簇，专为在 SO-101 机械臂上微调和闭环评测 **$\pi_0$ / $\pi_{0.5}$** VLA 策略而设计。

与早期仅包含简单方块取放的 `so101_libero5` 不同，本任务簇在**同一个固定工作台**上同时部署了 4 类真实 MuJoCo 物理铰接机构与 4 种不同几何/物理属性的可动物体，迫使 $\pi_0$ 必须结合**双视角视觉（`top` + `wrist`）**与**自然语言指令**执行跨技能、跨阶段操作。

## 2. 共享工作台布局

工作台所有机构均落在 SO-101 单臂 5-DOF 的舒适可达包络（半径 `0.13m ~ 0.30m`）内，并按径向/切向对齐以消除 5-DOF 奇异点：

| 区域 | 机构 / 物件 | MuJoCo 物理机制 | 作用 |
|---|---|---|---|
| 左后 | `sliding_drawer` | `slide` 关节 (`0 ~ 0.080m`) | 拉开/推合抽屉、藏物/取物（POMDP） |
| 左前 | `control_panel` | `red_button` (`slide`) + `toggle_switch` (`hinge`) + 状态灯 | 垂直按压、侧向拨杆、上下料完工确认 |
| 中后 | `hinged_box` | `hinge` 关节 (`0 ~ 1.85 rad`) | 圆弧掀盖、装箱合盖 |
| 右中后 | `peg_socket` | 导向倒角插孔（内径 28 mm） | 圆柱销垂直精密插装 |
| 右侧 | `tray_a`（蓝）、`tray_b`（黄）、`coaster`（绿圆垫） | 浅托盘 + 平面杯垫 | 分类分拣、杯子直立放置 |
| 中央 | `push_zone` + 7 种可动物体 | 4 色方块、细长白杯、橙色插销、56 mm 重型灰推块 | 堆叠、遮挡除障、非抓取推扫、杂乱抗干扰 |

## 3. 18 个核心任务（5 大能力层级）

### Tier 1：机构交互与非抓取操控（4 任务）
1. `T01_open_drawer` — `"Open the sliding drawer."`
2. `T02_close_drawer` — `"Close the open drawer."`
3. `T03_press_button` — `"Press the red button."`
4. `T04_toggle_switch` — `"Flip the toggle switch to the right."`

### Tier 2：精细对齐、圆弧掀盖、插孔与推扫（4 任务）
5. `T05_open_hinged_box` — `"Open the lid of the hinged box."`
6. `T06_stack_two_cubes` — `"Stack the red cube on top of the green cube."`
7. `T07_insert_peg_in_socket` — `"Pick up the orange peg and insert it into the socket."`
8. `T08_push_puck_to_target` — `"Push the heavy gray puck into the target zone."`

### Tier 3：语言抗干扰、空间关系与因果除障（4 任务）
9. `T09_sort_color_clutter` — `"Pick the blue cube among the distractors and place it in tray A."`
10. `T10_place_relative_left_of` — `"Place the yellow cube to the left of the white cup."`
11. `T11_cup_on_coaster_upright` — `"Pick up the white cup and place it upright on the coaster."`
12. `T12_unblock_and_pick` — `"Move the blocking cube aside and put the red cube into tray B."`

### Tier 4：跨机构长时序链式任务（4 任务）
13. `T13_store_in_drawer` — `"Open the drawer, put the green cube inside, and close the drawer."`
14. `T14_retrieve_from_drawer` — `"Open the drawer and move the red cube into tray A."`（红块初始藏于关闭抽屉内）
15. `T15_box_pack_and_close` — `"Open the hinged box, put the yellow cube inside, and close the lid."`
16. `T16_load_and_activate` — `"Put the blue cube into tray A and press the red button."`

### Tier 5：高难多步组装与综合配料（2 任务）
17. `T17_three_block_tower` — `"Build a three-cube tower: green on red, then yellow on green."`
18. `T18_workcell_kitting_cycle` — `"Sort the red cube into tray A, the blue cube into tray B, and flip the switch."`

### OOD 组合泛化测试集（6 任务，绝不进入训练集）
- `OOD01_blue_in_drawer`、`OOD02_green_left_of_cup`、`OOD03_stack_yellow_on_blue`
- `OOD04_yellow_to_tray_b_and_press`、`OOD05_retrieve_green_to_tray_b`、`OOD06_red_clutter_to_tray_a`

## 4. 快速上手命令

```bash
# 1. 生成冻结 manifest（并用脚本专家校验可达性与成功率）
bash scripts/workcell18_manifest.sh

# 2. 渲染 18 任务可视化预览图（Start / Mid / End，双视角）
.venv/bin/python -m so101_lab.workcell18.collect_dataset \
    --manifest configs/benchmarks/so101_workcell18.json \
    --preview-out outputs/workcell18_preview/contact_sheet_18tasks.png

# 3. 采集 LeRobot v3 多任务数据集（双相机 top + wrist，30Hz）
bash scripts/workcell18_collect.sh local/so101_workcell18_train

# 4. 微调 π₀（支持 pi0_base / pi0_libero / pi05_base）
bash scripts/workcell18_train_pi0.sh local/so101_workcell18_train 30000 pi0_workcell18

# 5. 闭环仿真评测（同时评估 ID 18 任务 + OOD 6 任务，分 Tier 汇报）
bash scripts/workcell18_eval_pi0.sh \
    outputs/train/pi0_workcell18/checkpoints/last/pretrained_model \
    pi0_workcell18 all_eval
```
