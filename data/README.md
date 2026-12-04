# 数据规范

## 格式

LeRobot v3 数据集（Parquet + 视频），用 `lerobot-record` 录，repo_id 如：

```
Bruan01/so101_grasp_cup_20261206_120000
```

`lerobot-record` 会自动加时间戳后缀，训练时用完整 repo_id。

## 录制标准

- 任务指令固定：见 `configs/tasks/grasp_cup.yaml`
- 相机：top + wrist，640×480 @ 30fps，位置固定
- 每条 15–30 秒，从复位姿态开始，到放下杯子结束
- 杯子每次复位到标记区中心（误差 < 2cm），目标 50 条
- 坏 take 当场删（左方向键），不要留坏数据进训练
- 录制中不要换光、换杯子、移相机

## 登记

每录完一个数据集，在 `data/datasets.md` 登记一行：repo_id、条数、日期、录制人、备注。
原始数据不进 Git（见 `.gitignore`），只登记元数据。

## 检查

```bash
python src/so101_lab/inspect_dataset.py --repo-id <完整 repo_id>
```
