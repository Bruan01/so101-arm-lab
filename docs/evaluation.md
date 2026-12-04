# 评测指南

## 协议

- 10 次，杯子在标记区内随机偏移 ±3cm
- 每次复位后跑一次 rollout（60 秒上限）
- 成功标准见 `tasks/grasp_cup/README.md`，三条全满足才算 1

## 命令

```bash
bash scripts/eval.sh --policy outputs/train/act_grasp_cup/checkpoints/last/pretrained_model --trials 10 --tag act_v1
```

脚本会逐轮问你 1/0，写进 `experiments/results.csv`。

## 目标

- 第一版目标：≥ 7/10
- 低于目标不要直接加数据，先看失败分布：抓空多 = 数据/标定问题；放倒多 = 动作问题；全随机失败 = 训练没收敛

## 失败分类

记在 note 里：抓空 / 抓偏 / 放倒 / 撞桌 / 超时。攒够 10 条再调参。
