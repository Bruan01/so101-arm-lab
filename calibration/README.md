# 标定

## 什么时候标定

- 新臂第一次上电
- 换电机 / 换臂 / 换电脑之后
- 遥操作跟随明显偏了、抖了

平时不要反复标定，标定文件丢了比标定不准更麻烦。

## 流程

```bash
bash scripts/find_ports.sh   # 先确认端口
bash scripts/calibrate.sh    # follower + leader 各一次
```

标定前把每个关节摆到中间位置，按终端提示一步步做。

## 文件位置（不进仓库）

```
~/.cache/huggingface/lerobot/calibration/
├── robots/so101_follower/<ROBOT_ID>.json
└── teleops/so101_leader/<TELEOP_ID>.json
```

`calibrate.sh` 跑完会自动备份到 `calibration/backups/<日期>/`（本地备份，不提交）。
换电脑时把备份文件拷过去，放到同样的 cache 路径下即可，不用重标。

## 常见问题

- 标定完跟随反了 / 偏了：先检查 ROBOT_ID / TELEOP_ID 是否填错，见 `configs/env.sh`
- 找不到标定文件：确认 `--robot.id` 和 `--teleop.id` 和标定时一致，ID 是 LeRobot 找标定文件的 key
