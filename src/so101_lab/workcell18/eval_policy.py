"""Closed-loop MuJoCo evaluation for π₀ / π₀.₅ / SmolVLA / ACT on SO101-Workcell-18.

Runs closed-loop rollouts across the frozen ID (18 tasks across Tiers 1-5) and/or
OOD (6 compositional generalization tasks) splits, computes per-task, per-tier,
overall success rate, and subgoal completion rate, and writes JSON + Markdown
scorecards plus optional side-by-side (top + wrist) rollout videos.

Usage:
  PYTHONPATH=src:. .venv/bin/python -m so101_lab.workcell18.eval_policy \
      --policy outputs/train/pi0_workcell18/checkpoints/last/pretrained_model \
      --tag pi0_workcell18 --split all_eval --device cuda
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
import warnings

import mujoco
import numpy as np

from so101_lab.sim_eval_policy import load_lerobot_policy
from so101_lab.sim_green_cube_dataset import lerobot_to_q_rad
from so101_lab.workcell18.scene import (
    CAM_HEIGHT,
    CAM_WIDTH,
    SIM_FPS,
    TOP_CAM_NAME,
    WRIST_CAM_NAME,
    WorkcellIndices,
    build_workcell_model,
    reset_workcell_state,
    update_panel_leds,
)
from so101_lab.workcell18.tasks import (
    ALL_TASKS,
    OOD_TASK_ORDER,
    TASK_ORDER,
    TaskInstance,
    check_task_progress,
    update_task_tracker,
)


def _policy_wants_wrist(policy) -> bool:
    """Checks whether the loaded LeRobot policy expects `observation.images.wrist`."""
    cfg = getattr(policy, "config", None)
    img_feats = getattr(cfg, "image_features", None)
    if isinstance(img_feats, dict) and img_feats:
        return any("wrist" in k for k in img_feats.keys())
    return True


def eval_instance(
    policy,
    preprocessor,
    postprocessor,
    inst: TaskInstance,
    max_steps: int,
    *,
    include_wrist: bool = True,
    save_video_path: pathlib.Path | None = None,
) -> tuple[bool, float, int]:
    import torch

    model = build_workcell_model(inst.scene_state)
    data = mujoco.MjData(model)
    idx = WorkcellIndices.from_model(model)
    tracker = reset_workcell_state(model, data, idx, inst.scene_state)

    policy.reset()
    renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
    steps_per_frame = max(1, int(round(1.0 / (SIM_FPS * model.opt.timestep))))
    video_frames: list[np.ndarray] = []

    success = False
    best_subgoal = 0.0
    step_taken = 0

    try:
        for step in range(max_steps):
            step_taken = step + 1
            renderer.update_scene(data, camera=TOP_CAM_NAME)
            top_rgb = renderer.render().copy()

            wrist_rgb = None
            if include_wrist or save_video_path is not None:
                renderer.update_scene(data, camera=WRIST_CAM_NAME)
                wrist_rgb = renderer.render().copy()

            if save_video_path is not None:
                if wrist_rgb is not None:
                    video_frames.append(np.hstack([top_rgb, wrist_rgb]))
                else:
                    video_frames.append(top_rgb)

            state_lr = idx.read_state_lerobot(data)
            obs = {
                "observation.state": torch.from_numpy(state_lr),
                "observation.images.top": (
                    torch.from_numpy(top_rgb).permute(2, 0, 1).float() / 255.0
                ),
                "task": inst.instruction,
            }
            if include_wrist and wrist_rgb is not None:
                obs["observation.images.wrist"] = (
                    torch.from_numpy(wrist_rgb).permute(2, 0, 1).float() / 255.0
                )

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
            tracker["step"] = step + 1
            update_panel_leds(model, data, idx, tracker)
            update_task_tracker(data, idx, inst, tracker)

            ok_now, frac_now = check_task_progress(data, idx, inst, tracker)
            best_subgoal = max(best_subgoal, float(frac_now))
            if step >= 30 and ok_now:
                # Brief physics settle check to prevent mid-air / bounce false positives
                for _ in range(int(0.20 / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                update_panel_leds(model, data, idx, tracker)
                update_task_tracker(data, idx, inst, tracker)
                ok_settled, frac_settled = check_task_progress(data, idx, inst, tracker)
                best_subgoal = max(best_subgoal, float(frac_settled))
                if ok_settled:
                    success = True
                    best_subgoal = 1.0
                    break
    finally:
        renderer.close()

    if save_video_path is not None and video_frames:
        import cv2

        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = video_frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(save_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            SIM_FPS,
            (w, h),
        )
        for fr in video_frames:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        writer.release()

    return success, best_subgoal, step_taken


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a LeRobot policy (pi0/pi05/SmolVLA/ACT) on SO101-Workcell-18."
    )
    parser.add_argument("--policy", required=True, help="Path to pretrained_model dir or HF repo.")
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path("configs/benchmarks/so101_workcell18.json"),
    )
    parser.add_argument(
        "--split",
        choices=["eval", "ood_eval", "all_eval", "train"],
        default="all_eval",
    )
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--max-episodes-per-task", type=int, default=None)
    parser.add_argument("--max-steps-scale", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default="pi0_workcell18")
    parser.add_argument("--save-video-dir", type=pathlib.Path, default=None)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("experiments"))
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    policy, preprocessor, postprocessor = load_lerobot_policy(args.policy, args.device)
    include_wrist = _policy_wants_wrist(policy)

    t0 = time.time()
    eval_entries: list[tuple[str, str, int, str, int, list[dict]]] = []

    if args.split in ("eval", "train", "all_eval"):
        sub_split = "train" if args.split == "train" else "eval"
        for tid in TASK_ORDER:
            if args.tasks and tid not in args.tasks:
                continue
            entry = manifest["tasks"][tid]
            raw_list = entry[sub_split]
            if args.max_episodes_per_task is not None:
                raw_list = raw_list[: args.max_episodes_per_task]
            eval_entries.append(
                (
                    tid,
                    "ID",
                    int(entry["tier"]),
                    str(entry["instruction"]),
                    int(round(entry["max_steps"] * args.max_steps_scale)),
                    raw_list,
                )
            )
    if args.split in ("ood_eval", "all_eval") and "ood_eval_tasks" in manifest:
        for tid in OOD_TASK_ORDER:
            if args.tasks and tid not in args.tasks:
                continue
            entry = manifest["ood_eval_tasks"][tid]
            raw_list = entry["eval"]
            if args.max_episodes_per_task is not None:
                raw_list = raw_list[: args.max_episodes_per_task]
            eval_entries.append(
                (
                    tid,
                    "OOD",
                    0,
                    str(entry["instruction"]),
                    int(round(entry["max_steps"] * args.max_steps_scale)),
                    raw_list,
                )
            )

    per_task: dict[str, dict] = {}
    tier_stats: dict[str, list[tuple[int, float]]] = {}
    total_ok = 0
    total_n = 0
    total_subgoal = 0.0

    for tid, group, tier, instruction, max_steps, raw_list in eval_entries:
        ok_count = 0
        subgoal_sum = 0.0
        ep_rows = []
        for raw in raw_list:
            inst = TaskInstance.from_dict(raw)
            vid = (
                args.save_video_dir / f"{tid}_ep{inst.instance_id:02d}.mp4"
                if args.save_video_dir is not None and inst.instance_id < 2
                else None
            )
            ok, subgoal, steps = eval_instance(
                policy,
                preprocessor,
                postprocessor,
                inst,
                max_steps,
                include_wrist=include_wrist,
                save_video_path=vid,
            )
            ok_count += int(ok)
            subgoal_sum += float(subgoal)
            ep_rows.append(
                {
                    "instance_id": inst.instance_id,
                    "success": ok,
                    "subgoal_rate": round(subgoal, 3),
                    "steps": steps,
                }
            )
        n = max(len(raw_list), 1)
        rate = ok_count / n
        sg_rate = subgoal_sum / n
        tier_key = f"Tier {tier}" if tier > 0 else "OOD"
        tier_stats.setdefault(tier_key, []).append((ok_count, subgoal_sum))
        per_task[tid] = {
            "group": group,
            "tier": tier,
            "skill": ALL_TASKS[tid].skill,
            "instruction": instruction,
            "successes": ok_count,
            "total": len(raw_list),
            "success_rate": rate,
            "subgoal_rate": sg_rate,
            "episodes": ep_rows,
        }
        total_ok += ok_count
        total_n += len(raw_list)
        total_subgoal += subgoal_sum
        print(
            f"[{tier_key:6s}][{tid:31s}] {ok_count}/{len(raw_list)} "
            f"({100.0 * rate:5.1f}%) | subgoal={100.0 * sg_rate:5.1f}%",
            flush=True,
        )

    overall = total_ok / max(total_n, 1)
    overall_sg = total_subgoal / max(total_n, 1)
    elapsed = round(time.time() - t0, 1)

    tier_summary: dict[str, dict] = {}
    for tk, items in tier_stats.items():
        tk_tasks = [v for v in per_task.values() if (f"Tier {v['tier']}" if v["tier"] > 0 else "OOD") == tk]
        tk_ok = sum(v["successes"] for v in tk_tasks)
        tk_n = sum(v["total"] for v in tk_tasks)
        tk_sg = sum(v["subgoal_rate"] * v["total"] for v in tk_tasks) / max(tk_n, 1)
        tier_summary[tk] = {
            "successes": tk_ok,
            "total": tk_n,
            "success_rate": tk_ok / max(tk_n, 1),
            "subgoal_rate": tk_sg,
        }

    summary = {
        "benchmark": manifest["benchmark_name"],
        "split": args.split,
        "policy": args.policy,
        "tag": args.tag,
        "include_wrist": include_wrist,
        "overall_successes": total_ok,
        "overall_total": total_n,
        "overall_success_rate": overall,
        "overall_subgoal_rate": overall_sg,
        "elapsed_s": elapsed,
        "per_tier": tier_summary,
        "per_task": per_task,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"workcell18_{args.tag}.json"
    md_path = args.out_dir / f"workcell18_{args.tag}.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# SO101-Workcell-18 Closed-Loop Eval (`{args.tag}`)",
        "",
        f"- **Policy**: `{args.policy}` (wrist_cam=`{include_wrist}`)",
        f"- **Split**: `{args.split}` ({total_n} episodes)",
        f"- **Overall Success**: **{total_ok}/{total_n} ({100.0 * overall:.1f}%)**",
        f"- **Overall Subgoal Rate**: **{100.0 * overall_sg:.1f}%** (elapsed {elapsed}s)",
        "",
        "## Per-Tier Summary",
        "",
        "| Tier | Success | Success Rate | Subgoal Rate |",
        "|---|---:|---:|---:|",
    ]
    for tk, st in tier_summary.items():
        lines.append(
            f"| {tk} | {st['successes']}/{st['total']} | "
            f"{100.0 * st['success_rate']:.1f}% | {100.0 * st['subgoal_rate']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Per-Task Breakdown",
            "",
            "| Tier | Task | Instruction | Success | Rate | Subgoal |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for tid, info in per_task.items():
        tk = f"Tier {info['tier']}" if info["tier"] > 0 else "OOD"
        lines.append(
            f"| {tk} | `{tid}` | {info['instruction']} | "
            f"{info['successes']}/{info['total']} | {100.0 * info['success_rate']:.1f}% | "
            f"{100.0 * info['subgoal_rate']:.1f}% |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\n== Overall: {total_ok}/{total_n} ({100.0 * overall:.1f}%) | "
        f"Subgoal: {100.0 * overall_sg:.1f}% in {elapsed}s =="
    )
    print(f"Saved scorecard: {md_path} & {json_path}")


if __name__ == "__main__":
    main()
