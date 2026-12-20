"""Export SO101-Workcell-18 demonstrations to LeRobot v3.0 format (top + wrist dual cameras).

Reads a frozen manifest (`configs/benchmarks/so101_workcell18.json`) and executes
the deterministic MuJoCo scripted experts to build a multi-task LeRobot v3.0 dataset
ready for fine-tuning pi0 / pi0.5 / pi0_fast / SmolVLA.

Usage:
  # Export full or subset train split to LeRobot v3.0:
  PYTHONPATH=src:. .venv/bin/python -m so101_lab.workcell18.collect_dataset \
      --manifest configs/benchmarks/so101_workcell18.json \
      --repo-id local/so101_workcell18_train

  # Render an 18-task visual contact sheet (Start / Mid / End + Wrist):
  PYTHONPATH=src:. .venv/bin/python -m so101_lab.workcell18.collect_dataset \
      --manifest configs/benchmarks/so101_workcell18.json \
      --preview-out outputs/workcell18_preview/contact_sheet_18tasks.png
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings

import numpy as np

from so101_lab.sim_green_cube_dataset import LEROBOT_FEATURE_NAMES
from so101_lab.workcell18.expert import run_workcell_expert
from so101_lab.workcell18.scene import CAM_HEIGHT, CAM_WIDTH, SIM_FPS
from so101_lab.workcell18.tasks import TASK_ORDER, TaskInstance


def render_preview_sheet(
    manifest: dict,
    out_path: pathlib.Path,
    task_names: list[str] | None = None,
) -> None:
    import cv2

    selected = task_names if task_names else list(TASK_ORDER)
    rows = []

    def _tag(img: np.ndarray, txt: str) -> np.ndarray:
        o = img.copy()
        cv2.rectangle(o, (0, 0), (540, 34), (0, 0, 0), -1)
        cv2.putText(
            o, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2
        )
        return o

    for tid in selected:
        raw = manifest["tasks"][tid]["eval"][0]
        inst = TaskInstance.from_dict(raw)
        ok, frac, frames = run_workcell_expert(inst, render_frames=True, render_wrist=True)
        if not frames:
            raise RuntimeError(f"Preview produced no frames for {tid}")

        start_top = cv2.cvtColor(frames[0]["observation.images.top"], cv2.COLOR_RGB2BGR)
        mid_top = cv2.cvtColor(frames[len(frames) // 2]["observation.images.top"], cv2.COLOR_RGB2BGR)
        end_top = cv2.cvtColor(frames[-1]["observation.images.top"], cv2.COLOR_RGB2BGR)
        mid_wrist = cv2.cvtColor(frames[len(frames) // 2]["observation.images.wrist"], cv2.COLOR_RGB2BGR)

        status = f"OK ({frac:.2f})" if ok else f"FAIL ({frac:.2f})"
        row = np.hstack(
            [
                _tag(start_top, f"{tid} | Start (top)"),
                _tag(mid_top, f"{tid} | Mid (top)"),
                _tag(mid_wrist, f"{tid} | Mid (wrist)"),
                _tag(end_top, f"{tid} | End [{status}]"),
            ]
        )
        row = cv2.resize(row, (1600, 300), interpolation=cv2.INTER_AREA)
        rows.append(row)
        print(f"[preview] {tid:28s} {status} ({len(frames)} frames)", flush=True)

    sheet = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    print(f"Saved {len(selected)}-task dual-view contact sheet to {out_path} ({sheet.shape})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SO101-Workcell-18 dual-camera LeRobot v3.0 dataset."
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path("configs/benchmarks/so101_workcell18.json"),
    )
    parser.add_argument("--repo-id", default="local/so101_workcell18_train")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument(
        "--max-episodes-per-task",
        type=int,
        default=None,
        help="Optional cap per task (useful for fast smoke collection).",
    )
    parser.add_argument(
        "--no-wrist",
        action="store_true",
        help="Disable wrist camera (record top camera only).",
    )
    parser.add_argument(
        "--preview-out",
        type=pathlib.Path,
        default=None,
        help="If set, render dual-camera visual contact sheet instead of exporting dataset.",
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    task_names = args.tasks if args.tasks else list(TASK_ORDER)

    if args.preview_out is not None:
        render_preview_sheet(manifest, args.preview_out, task_names)
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    include_wrist = not args.no_wrist
    features: dict[str, dict] = {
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
    if include_wrist:
        features["observation.images.wrist"] = {
            "dtype": "video",
            "shape": (CAM_HEIGHT, CAM_WIDTH, 3),
            "names": ["height", "width", "channels"],
        }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=SIM_FPS,
        features=features,
        robot_type="so_follower",
        use_videos=True,
    )

    total_saved = 0
    total_failed = 0

    for tid in task_names:
        raw_list = manifest["tasks"][tid]["train"]
        if args.max_episodes_per_task is not None:
            raw_list = raw_list[: args.max_episodes_per_task]
        task_saved = 0
        for raw in raw_list:
            inst = TaskInstance.from_dict(raw)
            ok, frac, frames = run_workcell_expert(
                inst, render_frames=True, render_wrist=include_wrist
            )
            if not ok or not frames:
                total_failed += 1
                print(
                    f"[WARN] {tid} train#{inst.instance_id} failed (frac={frac:.2f}); skipped.",
                    flush=True,
                )
                continue
            for fr in frames:
                row = {
                    "observation.state": fr["observation.state"],
                    "action": fr["action"],
                    "observation.images.top": fr["observation.images.top"],
                    "task": inst.instruction,
                }
                if include_wrist:
                    row["observation.images.wrist"] = fr["observation.images.wrist"]
                dataset.add_frame(row)
            dataset.save_episode()
            task_saved += 1
            total_saved += 1
            if task_saved % 5 == 0 or task_saved == len(raw_list):
                print(f"[{tid:28s}] saved {task_saved}/{len(raw_list)} episodes", flush=True)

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
