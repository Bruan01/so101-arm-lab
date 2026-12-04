#!/usr/bin/env python3
"""数据集检查：用 LeRobot 的 LeRobotDataset 读本地/HF 数据集，打印条数、帧数、相机键。
用法：python src/so101_lab/inspect_dataset.py --repo-id Bruan01/so101_grasp_cup_20261206_120000
"""
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(args.repo_id, root=args.root)
    print(f"episodes: {ds.num_episodes}")
    print(f"frames: {ds.num_frames}")
    print(f"fps: {ds.fps}")
    print(f"features: {list(ds.features.keys())}")
    print(f"tasks: {ds.meta.tasks if hasattr(ds, 'meta') else 'n/a'}")

if __name__ == "__main__":
    main()
