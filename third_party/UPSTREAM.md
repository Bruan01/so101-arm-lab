# Upstream Vendored Dependencies

## `third_party/lerobot`

- **Upstream Repository**: https://github.com/Seeed-Projects/lerobot
- **Branch**: `main`
- **Commit**: `d490e472` (`chore(dependencies): Bump lerobot to 0.7.1 (#5269)`)
- **Version**: `0.7.1`
- **Vendored Date**: `2026-12-08`
- **Export Method**: `git archive HEAD`（不含 `.git/`、`.venv/`、`outputs/` 等本地构建与训练产物）

### 本地安装（从仓库内源码可编辑安装）

推荐用 `uv`：

```bash
bash scripts/setup_env.sh
```

或手动：

```bash
cd third_party/lerobot
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[core_scripts,training,feetech]"
```
