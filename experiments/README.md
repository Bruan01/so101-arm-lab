# 实验记录

每次训练 / 评测，在这里留一条可复现的记录。不要只记“跑通了”。

## results.csv

`scripts/eval.sh` 自动写。列：date, tag, policy, trial, success, note

## 训练记录

| 日期 | 任务 | 模型 | 数据集 | 设备 | steps | batch | checkpoint | 真机成功率 | 备注 |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-08 | green_cube | ACT | `local/so101_green_cube_20261208_001429` (5ep) | macOS MPS | 500 | 8 | `outputs/train/act_green_cube_smoke/checkpoints/000500/pretrained_model` | — | 全链路冒烟验证（单目 `top`） |
| 2026-12-08 | green_cube | ACT | `local/so101_green_cube_20261208_004756` (30ep) | macOS MPS | 20000 | 8 | `outputs/train/act_green_cube_30ep/checkpoints/020000/pretrained_model` | 待 10 轮定量评测 | 已跑通真机 rollout + Rerun 可视化，每 2500 步存一次 checkpoint |
| — | grasp_cup | ACT | — | — | — | — | — | — | 待录数据 |

## 规则

- checkpoint 路径写全，不要只写“last”
- 成功率写 `x/10`，不要只写百分比
- 失败原因写在 note 里，攒够 10 条再调参
