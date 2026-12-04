# 标定指南

见 `calibration/README.md`。这里只补三条容易错的：

1. **ID 是 key**：`--robot.id` / `--teleop.id` 是 LeRobot 找标定文件的 key，改 ID = 标定作废。ID 定在 `configs/env.sh`，全队用同一套。
2. **中间位置**：标定前每个关节摆到中间，不要摆到极限。
3. **备份**：标定完立即跑 `bash scripts/backup_calibration.sh`，备份在本地，不进 Git。换电脑拷备份文件过去即可。
