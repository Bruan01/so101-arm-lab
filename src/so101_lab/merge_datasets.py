"""Merge LeRobot v3.0 sim and real datasets for co-training.

Uses `lerobot.datasets.merge_datasets` so feature schemas, video shards, and
dataset stats are aggregated cleanly. Supports `--real-repeat` to upweight a
small real dataset (e.g. 30 real episodes repeated 3x alongside 200 sim).

Usage (inside LeRobot venv):
  python src/so101_lab/merge_datasets.py \
      --sim local/so101_green_cube_sim_200ep \
      --real local/so101_green_cube_20261208_004756 \
      --real-repeat 3 \
      --output local/so101_green_cube_sim_real_mix
"""

from __future__ import annotations

import argparse
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge sim + real LeRobot datasets for co-training."
    )
    parser.add_argument("--sim", required=True, help="Sim dataset repo_id.")
    parser.add_argument("--real", required=True, help="Real dataset repo_id.")
    parser.add_argument(
        "--output",
        default="local/so101_green_cube_sim_real_mix",
        help="Merged output repo_id.",
    )
    parser.add_argument(
        "--real-repeat",
        type=int,
        default=3,
        help="Repeat real dataset N times to balance against larger sim dataset.",
    )
    args = parser.parse_args()

    sim_ds = LeRobotDataset(args.sim)
    datasets = [sim_ds] + [LeRobotDataset(args.real) for _ in range(args.real_repeat)]

    total_eps = sum(ds.meta.total_episodes for ds in datasets)
    print(
        f"Merging {args.sim} ({sim_ds.meta.total_episodes} ep) + "
        f"{args.real_repeat}x {args.real} -> {args.output} (total {total_eps} ep)"
    )
    merged = merge_datasets(
        datasets=datasets,
        output_repo_id=args.output,
    )
    print(
        f"Done! Merged dataset {args.output}: "
        f"{merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames."
    )


if __name__ == "__main__":
    main()
