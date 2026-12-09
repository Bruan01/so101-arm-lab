"""Export the frozen 5-task SO-101 LIBERO-style train split to LeRobot v3.0 format.

Reads `configs/benchmarks/so101_libero5.json` (5 tasks x 30 train = 150 episodes)
and runs the deterministic MuJoCo IK expert to produce a single multi-task
LeRobot v3.0 dataset (640x480@30fps top RGB, 6-DOF SO-101 state/action, per-task
language instructions).

Usage:
  # Inside LeRobot venv:
  python src/so101_lab/bench/collect_benchmark.py \
      --manifest configs/benchmarks/so101_libero5.json \
      --repo-id local/so101_libero5_train_150ep

  # Preview 1 rendered episode per task (no lerobot required):
  .venv-mcp/bin/python src/so101_lab/bench/collect_benchmark.py \
      --manifest configs/benchmarks/so101_libero5.json \
      --preview-out /path/to/bench_preview.png
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings

import numpy as np

from so101_lab.bench.tasks import TASK_ORDER, TaskInstance, run_task_expert
from so101_lab.sim_green_cube_dataset import (
    CAM_HEIGHT,
    CAM_WIDTH,
    LEROBOT_FEATURE_NAMES,
    SIM_FPS,
)


def render_preview_sheet(manifest: dict, out_path: pathlib.Path) -> None:
    import cv2

    rows = []
    for task_name in TASK_ORDER:
        inst = TaskInstance.from_dict(manifest["tasks"][task_name]["eval"][0])
        ok, frames = run_task_expert(inst, render_frames=True)
        if not frames:
            raise RuntimeError(f"Preview failed for {task_name}")
        start_img = cv2.cvtColor(frames[0]["observation.images.top"], cv2.COLOR_RGB2BGR)
        mid_img = cv2.cvtColor(
            frames[len(frames) // 2]["observation.images.top"], cv2.COLOR_RGB2BGR
        )
        end_img = cv2.cvtColor(frames[-1]["observation.images.top"], cv2.COLOR_RGB2BGR)

        def _tag(img: np.ndarray, txt: str) -> np.ndarray:
            o = img.copy()
            cv2.rectangle(o, (0, 0), (460, 34), (0, 0, 0), -1)
            cv2.putText(
                o, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2
            )
            return o

        status = "OK" if ok else "FAIL"
        row = np.hstack(
            [
                _tag(start_img, f"{task_name} (Start)"),
                _tag(mid_img, f"{task_name} (Mid)"),
                _tag(end_img, f"{task_name} (End [{status}])"),
            ]
        )
        # Scale down slightly so 5 rows fit nicely in one high-res PNG
        row = cv2.resize(row, (1440, 360), interpolation=cv2.INTER_AREA)
        rows.append(row)

    sheet = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    print(f"Saved 5-task preview sheet to {out_path} ({sheet.shape})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SO-101 5-task benchmark train split into LeRobot v3.0."
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path("configs/benchmarks/so101_libero5.json"),
    )
    parser.add_argument(
        "--repo-id",
        default="local/so101_libero5_train_150ep",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional subset of task names to collect (default: all 5).",
    )
    parser.add_argument(
        "--preview-out",
        type=pathlib.Path,
        default=None,
        help="If set, render a 5-task visual contact sheet instead of exporting dataset.",
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    if args.preview_out is not None:
        render_preview_sheet(manifest, args.preview_out)
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": LEROBOT_FEATURE_NAMES,
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": LEROBOT_FEATURE_NAMES,
        },
        "observation.images.top": {
            "dtype": "video",
            "shape": (CAM_HEIGHT, CAM_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
    }
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=SIM_FPS,
        features=features,
        robot_type="so_follower",
        use_videos=True,
    )

    task_names = args.tasks if args.tasks else list(TASK_ORDER)
    total_saved = 0
    total_failed = 0

    for task_name in task_names:
        train_list = manifest["tasks"][task_name]["train"]
        task_saved = 0
        for raw in train_list:
            inst = TaskInstance.from_dict(raw)
            ok, frames = run_task_expert(inst, render_frames=True)
            if not ok or not frames:
                total_failed += 1
                print(f"[WARN] {task_name} train#{inst.instance_id} failed; skipped.")
                continue
            for fr in frames:
                dataset.add_frame(
                    {
                        "observation.state": fr["observation.state"],
                        "action": fr["action"],
                        "observation.images.top": fr["observation.images.top"],
                        "task": inst.instruction,
                    }
                )
            dataset.save_episode()
            task_saved += 1
            total_saved += 1
            if task_saved % 10 == 0 or task_saved == len(train_list):
                print(f"[{task_name}] saved {task_saved}/{len(train_list)} episodes")

    if hasattr(dataset, "finalize"):
        dataset.finalize()
    print(
        f"\nDone! Exported {total_saved} episodes (failed={total_failed}) "
        f"to LeRobot dataset: {args.repo_id}"
    )
    if total_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
