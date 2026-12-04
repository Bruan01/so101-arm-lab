# 排障

## 找不到 /dev/ttyACM*

- WSL2：先做 usbipd 透传，见 `docs/setup.md`
- 换 USB 口 / 重插 / 检查电源
- `lerobot-find-port` 再看

## Permission denied / 串口打不开

```bash
sudo usermod -a -G dialout $USER
# 重新登录 WSL2 生效；临时：sudo chmod 666 /dev/ttyACM0
```

## 相机找不到 / 索引不对

- 跑 `lerobot-find-cameras`，按输出填 `configs/env.sh` 的 CAM_*_INDEX
- 不要猜索引，top 和 wrist 反了训练全废

## 遥操作跟随偏 / 抖

- 检查 ID 是否和标定时一致（`configs/env.sh`）
- 重标定前先确认不是电机 ID 错了：`bash scripts/setup_motors.sh` 只在新臂时跑

## 训练 OOM

- batch 32 → 16（ACT），64 → 32 / 16（SmolVLA）
- 关掉其他占显存的进程

## lerobot-train 报 dataset 找不到

- 用完整 repo_id（含时间戳后缀），不要只写前缀
- 确认数据集已上传 HF 或在本地 root 下

## 标定文件丢了

- 先找 `calibration/backups/`，拷回 `~/.cache/huggingface/lerobot/calibration/`
- 没有备份只能重标，不要用别人的标定文件
