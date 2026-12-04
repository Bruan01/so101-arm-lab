#!/usr/bin/env python3
"""真机评测记分：人工确认每轮成功/失败，写 experiments/results.csv。

用法：python src/so101_lab/eval.py --policy <path> --trials 10 --tag act_v1 --interactive
非交互模式（事后补录）：--results 1,0,1,1,0,1,1,1,0,1
成功定义见 tasks/grasp_cup/README.md：抓起、放进目标区、不倒不掉。
"""
import argparse
import csv
import os
from datetime import datetime

RESULTS = "experiments/results.csv"

def append_row(tag, policy, trial, success, note=""):
    os.makedirs("experiments", exist_ok=True)
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "tag", "policy", "trial", "success", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), tag, policy, trial, int(success), note])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--tag", default="")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--results", default="")
    args = ap.parse_args()
    tag = args.tag or f"eval_{datetime.now():%Y%m%d_%H%M}"

    if args.results:
        vals = [int(x.strip()) for x in args.results.split(",") if x.strip() != ""]
    elif args.interactive:
        vals = []
        print("每轮跑完 rollout 后输入 1=成功 / 0=失败（按成功标准），q 退出")
        for i in range(1, args.trials + 1):
            while True:
                s = input(f"第 {i}/{args.trials} 次结果 [1/0/q]: ").strip().lower()
                if s == "q":
                    break
                if s in ("0", "1"):
                    vals.append(int(s))
                    append_row(tag, args.policy, i, int(s))
                    break
                print("只输 1 / 0 / q")
            if len(vals) < i:
                break
    else:
        print("交互模式用 --interactive，事后补录用 --results 1,0,1,...")
        return 1

    if vals:
        rate = sum(vals) / len(vals)
        print(f"{tag}: {sum(vals)}/{len(vals)} = {rate:.1%}  （目标 ≥70%）")
        print(f"已写入 {RESULTS}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
