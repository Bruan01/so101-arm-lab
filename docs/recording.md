# 录制与真机回放指南

## 前置

- 标定已做且已备份（`bash scripts/backup_calibration.sh`），遥操作已验收
- 物体、目标区、相机位置已固定（见 `tasks/green_cube/README.md` 或 `tasks/grasp_cup/README.md`）
- 任务指令固定，不要中途改词

## 录制

```bash
# green_cube 任务（单目 top，默认本地落盘不推 HF）
bash scripts/record_green_cube.sh 30

# grasp_cup 任务（默认 50 条）
bash scripts/record_cup.sh 50
```

- 右方向键保存一条，左方向键删掉重录，Esc 结束并编码
- 每条约 15–30 秒，放完回位后及时按右方向键切下一条，避免末尾留下过长静止空帧
- 坏 take 当场删：抓空、撞桌、掉物、相机抖，全删

## 录完验收（先检查，再真机回放）

1. 登记到 `data/datasets.md`
2. 检查数据集元信息：
   ```bash
   source configs/env.sh
   python src/so101_lab/inspect_dataset.py --repo-id <完整 repo_id>
   ```
3. **真机回放验收**（检查标定与动作一致性，开始前清空工作区、手远离机械臂、确认从臂 12V 已上电）：
   ```bash
   bash scripts/replay.sh <完整 repo_id> 0
   ```
   确认回放流畅、周期稳定（接近 30 Hz）、落点与录制一致后，再进入训练。
