# 录制指南

## 前置

- 标定已做，遥操作已验收
- 杯子、目标区、相机位置已固定（见 `tasks/grasp_cup/README.md`）
- 任务指令固定，不要中途改词

## 录制

```bash
bash scripts/record_cup.sh 50
```

- 右方向键保存一条，左方向键删掉重录，Esc 结束
- 每条 15–30 秒，从复位姿态到放下杯子
- 坏 take 当场删：抓空、撞桌、掉杯、相机抖，全删

## 录完

1. 登记到 `data/datasets.md`
2. 检查：`python src/so101_lab/inspect_dataset.py --repo-id <完整 repo_id>`
3. 看 3 条回放，确认画面、关节、指令都对，再训练
