# 实验记录

每次训练 / 评测，在这里留一条可复现的记录。不要只记“跑通了”。

## results.csv

`scripts/eval.sh` 自动写。列：date, tag, policy, trial, success, note

## 训练记录模板

| 日期 | 模型 | 数据集 | steps | batch | checkpoint | 真机成功率 | 备注 |
|---|---|---|---|---|---|---|---|
| — | ACT | — | — | — | — | — | 待填 |

## 规则

- checkpoint 路径写全，不要只写“last”
- 成功率写 `x/10`，不要只写百分比
- 失败原因写在 note 里，攒够 10 条再调参
