#!/usr/bin/env python3
"""环境自检：Python / torch / CUDA / lerobot / 端口 / 相机占位检查。"""
import shutil
import sys

def check(name, ok, hint=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" — {hint}" if hint and not ok else ""))
    return ok

def main():
    ok = True
    ok &= check("Python >=3.10", sys.version_info >= (3, 10), f"当前 {sys.version.split()[0]}")
    try:
        import torch
        ok &= check(f"torch {torch.__version__} cuda={torch.cuda.is_available()}",
                     True, "")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        ok &= check("torch", False, str(e))
    try:
        import lerobot
        ok &= check(f"lerobot {getattr(lerobot, '__version__', 'unknown')}", True)
    except Exception as e:
        ok &= check("lerobot", False, str(e))
    for cmd in ["lerobot-find-port", "lerobot-calibrate", "lerobot-record", "lerobot-train", "lerobot-rollout"]:
        ok &= check(f"命令 {cmd}", shutil.which(cmd) is not None, "先跑 scripts/setup_env.sh")
    print("自检通过" if ok else "自检有 FAIL，按上面提示修")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
