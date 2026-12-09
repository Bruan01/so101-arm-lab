"""Evaluate any LeRobot policy (ACT / SmolVLA / pi0.5 / DP) on the 5-task benchmark.

Runs closed-loop MuJoCo evaluation across all 5 tasks x 5 held-out eval instances
(25 total) from `configs/benchmarks/so101_libero5.json`, prints a LIBERO-style
per-task scorecard + overall average, and writes JSON + Markdown reports.

Usage (inside LeRobot venv):
  python src/so101_lab/bench/eval_benchmark.py \
      --policy outputs/train/smolvla_libero5/checkpoints/last/pretrained_model \
      --tag smolvla_libero5 --device cuda
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
import warnings

import mujoco
import numpy as np

from so101_lab.bench.tasks import (
    OOD_TASK_ORDER,
    TASK_ORDER,
    BenchIndices,
    TaskInstance,
    build_task_model,
    check_task_success,
)
from so101_lab.sim_eval_policy import load_lerobot_policy
from so101_lab.sim_green_cube_dataset import (
    CAM_HEIGHT,
    CAM_WIDTH,
    PARK_Q_ARM,
    SIM_FPS,
    lerobot_to_q_rad,
)


def eval_instance(
    policy,
    preprocessor,
    postprocessor,
    inst: TaskInstance,
    max_steps: int,
    save_video_path: pathlib.Path | None = None,
) -> tuple[bool, int]:
    import torch

    model = build_task_model(inst)
    data = mujoco.MjData(model)
    idx = BenchIndices(model, inst)

    for qi, qv in zip(idx.arm_qpos, PARK_Q_ARM):
        data.qpos[qi] = float(qv)
    data.qpos[idx.grip_qpos] = 0.05
    data.ctrl[:] = idx.make_ctrl(model, PARK_Q_ARM, 0.05)
    mujoco.mj_forward(model, data)
    for _ in range(50):
        mujoco.mj_step(model, data)

    policy.reset()
    renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
    steps_per_frame = max(1, int(round(1.0 / (SIM_FPS * model.opt.timestep))))
    video_frames: list[np.ndarray] = []

    success = False
    step_taken = 0
    try:
        for step in range(max_steps):
            step_taken = step + 1
            renderer.update_scene(data, camera="top")
            img_rgb = renderer.render().copy()
            if save_video_path is not None:
                video_frames.append(img_rgb)

            state_lr = idx.read_state_lerobot(data)
            obs = {
                "observation.state": torch.from_numpy(state_lr),
                "observation.images.top": (
                    torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
                ),
                "task": inst.instruction,
            }
            batch = preprocessor(obs)
            with torch.inference_mode():
                action = policy.select_action(batch)
            action = postprocessor(action)
            act_np = (
                action.detach().cpu().numpy().reshape(-1)
                if hasattr(action, "detach")
                else np.asarray(action).reshape(-1)
            )
            q_arm_rad, q_grip_rad = lerobot_to_q_rad(act_np[:6])
            data.ctrl[:] = idx.make_ctrl(model, q_arm_rad, q_grip_rad)

            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)

            if step >= 60 and check_task_success(data, idx, inst):
                for _ in range(int(0.25 / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                if check_task_success(data, idx, inst):
                    success = True
                    break
    finally:
        renderer.close()

    if save_video_path is not None and video_frames:
        import cv2

        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(save_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            SIM_FPS,
            (CAM_WIDTH, CAM_HEIGHT),
        )
        for fr in video_frames:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        writer.release()

    return success, step_taken


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a LeRobot policy on the SO-101 5-task LIBERO-style benchmark."
    )
    parser.add_argument("--policy", required=True)
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path("configs/benchmarks/so101_libero5.json"),
    )
    parser.add_argument(
        "--split",
        choices=["eval", "ood_eval", "all_eval", "train"],
        default="all_eval",
    )
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--max-steps", type=int, default=360)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default="bench_eval")
    parser.add_argument("--save-video-dir", type=pathlib.Path, default=None)
    parser.add_argument(
        "--out-dir", type=pathlib.Path, default=pathlib.Path("experiments")
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    policy, preprocessor, postprocessor = load_lerobot_policy(args.policy, args.device)

    t0 = time.time()
    eval_entries: list[tuple[str, str, str, list[dict]]] = []
    if args.split in ("eval", "train", "all_eval"):
        sub_split = "train" if args.split == "train" else "eval"
        for tn in TASK_ORDER:
            if args.tasks and tn not in args.tasks:
                continue
            eval_entries.append(
                (tn, "ID", manifest["tasks"][tn]["instruction"], manifest["tasks"][tn][sub_split])
            )
    if args.split in ("ood_eval", "all_eval") and "ood_eval_tasks" in manifest:
        for tn in OOD_TASK_ORDER:
            if args.tasks and tn not in args.tasks:
                continue
            eval_entries.append(
                (tn, "OOD", manifest["ood_eval_tasks"][tn]["instruction"], manifest["ood_eval_tasks"][tn]["eval"])
            )

    per_task = {}
    total_ok = 0
    total_n = 0

    for task_name, group, instruction, raw_list in eval_entries:
        ok_count = 0
        ep_rows = []
        for raw in raw_list:
            inst = TaskInstance.from_dict(raw)
            vid = (
                args.save_video_dir / f"{task_name}_ep{inst.instance_id:02d}.mp4"
                if args.save_video_dir is not None and inst.instance_id < 2
                else None
            )
            ok, steps = eval_instance(
                policy,
                preprocessor,
                postprocessor,
                inst,
                args.max_steps,
                save_video_path=vid,
            )
            ok_count += int(ok)
            ep_rows.append(
                {"instance_id": inst.instance_id, "success": ok, "steps": steps}
            )
        rate = ok_count / max(len(raw_list), 1)
        per_task[task_name] = {
            "group": group,
            "instruction": instruction,
            "successes": ok_count,
            "total": len(raw_list),
            "success_rate": rate,
            "episodes": ep_rows,
        }
        total_ok += ok_count
        total_n += len(raw_list)
        print(
            f"[{group:3s}][{task_name:22s}] {ok_count}/{len(raw_list)} ({100.0 * rate:5.1f}%)"
        )

    overall = total_ok / max(total_n, 1)
    elapsed = round(time.time() - t0, 1)
    summary = {
        "benchmark": manifest["benchmark_name"],
        "split": args.split,
        "policy": args.policy,
        "tag": args.tag,
        "overall_successes": total_ok,
        "overall_total": total_n,
        "overall_success_rate": overall,
        "elapsed_s": elapsed,
        "per_task": per_task,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"bench_{args.tag}.json"
    md_path = args.out_dir / f"bench_{args.tag}.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# SO-101 LIBERO-5 Benchmark Eval (`{args.tag}`)",
        "",
        f"- **Policy**: `{args.policy}`",
        f"- **Split**: `{args.split}` ({total_n} instances)",
        f"- **Overall**: **{total_ok}/{total_n} ({100.0 * overall:.1f}%)** in {elapsed}s",
        "",
        "| Task | Instruction | Success | Rate |",
        "|---|---|---|---|",
    ]
    for tn, info in per_task.items():
        lines.append(
            f"| `{tn}` | {info['instruction']} | "
            f"{info['successes']}/{info['total']} | {100.0 * info['success_rate']:.1f}% |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n== Overall: {total_ok}/{total_n} ({100.0 * overall:.1f}%) ==")
    print(f"Saved scorecard: {md_path} & {json_path}")


if __name__ == "__main__":
    main()
