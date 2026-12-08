#!/usr/bin/env python3
"""环境自检：Python / torch (CUDA 或 MPS) / lerobot / CLI 命令 / 内置源码。"""
from pathlib import Path
import shutil
import sys


def check(name, ok, hint=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" — {hint}" if hint and not ok else ""))
    return ok


def main():
    ok = True
    ok &= check("Python >=3.10", sys.version_info >= (3, 10), f"当前 {sys.version.split()[0]}")

    repo_root = Path(__file__).resolve().parents[2]
    vendored = repo_root / "third_party" / "lerobot" / "pyproject.toml"
    ok &= check("内置源码 third_party/lerobot", vendored.exists(), "缺少 third_party/lerobot")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        ok &= check(f"torch {torch.__version__} cuda={cuda_ok} mps={mps_ok}", True, "")
        if cuda_ok:
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
        elif mps_ok:
            print("  Accelerator: Apple Silicon MPS")
    except Exception as e:
        ok &= check("torch", False, str(e))

    try:
        import lerobot

        ok &= check(f"lerobot {getattr(lerobot, '__version__', 'unknown')} ({lerobot.__file__})", True)
    except Exception as e:
        ok &= check("lerobot", False, str(e))

    for cmd in [
        "lerobot-find-port",
        "lerobot-find-cameras",
        "lerobot-calibrate",
        "lerobot-teleoperate",
        "lerobot-record",
        "lerobot-replay",
        "lerobot-train",
        "lerobot-rollout",
    ]:
        ok &= check(f"命令 {cmd}", shutil.which(cmd) is not None, "先跑 bash scripts/setup_env.sh 或 source configs/env.sh")

    print("自检通过" if ok else "自检有 FAIL，按上面提示修")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
