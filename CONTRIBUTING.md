# 贡献指南

- 改端口 / ID / 相机 / 超参：改 `configs/`，不要在脚本里硬编码
- 加新任务：在 `tasks/<任务名>/` 新建目录，配 `README.md` + `configs/tasks/<任务名>.yaml`
- 录完数据先登记 `data/datasets.md`，再训练
- 评测结果写 `experiments/results.csv`，不要只口头说“跑通了”
- 标定文件、数据集、checkpoint 不进 Git
- 提交信息写清楚：做了什么 + 验收结果
