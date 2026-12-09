"""Closed-loop MuJoCo evaluation for LeRobot policies (ACT / SmolVLA) on green_cube.

Runs N randomized MuJoCo episodes using the exact same scene and SO-101 unit
conversion as sim_green_cube_dataset.py, evaluates physical task completion
after release/settle, and logs success rate to stdout + optional JSON/video.

Usage (inside LeRobot venv):
  python src/so101_lab/sim_eval_policy.py \
      --policy outputs/train/smolvla_green_cube_sim_200ep/checkpoints/last/pretrained_model \
      --episodes 50 --seed 1000 --device cuda
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import mujoco
import numpy as np

from so101_lab.sim_green_cube_dataset import (
    CAM_HEIGHT,
    CAM_WIDTH,
    DEFAULT_TASK,
    PARK_Q_ARM,
    SIM_FPS,
    SimIndices,
    build_green_cube_model,
    check_green_cube_success,
    lerobot_to_q_rad,
    sample_scene_params,
)


def load_lerobot_policy(policy_path: str, device: str):
    import torch
    from lerobot.policies.factory import make_policy_config, make_pre_post_processors
    from lerobot.policies.pretrained import PreTrainedPolicy

    cfg = make_policy_config(pretrained_path=policy_path)
    cfg.device = device

    # Dynamically resolve policy class from config type.
    from lerobot.policies.factory import get_policy_class

    policy_cls: type[PreTrainedPolicy] = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(policy_path, config=cfg)
    policy.eval()
    policy.to(torch.device(device))

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=policy_path,
    )
    return policy, preprocessor, postprocessor


def eval_episode(
    policy,
    preprocessor,
    postprocessor,
    params,
    task: str,
    max_steps: int,
    save_video_path: pathlib.Path | None = None,
) -> tuple[bool, int]:
    import torch

    model = build_green_cube_model(params)
    data = mujoco.MjData(model)
    idx = SimIndices(model)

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
                "task": task,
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

            if step >= 60 and check_green_cube_success(data, idx, params):
                # Require brief hold/settle to avoid false positives mid-drop.
                for _ in range(int(0.25 / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                if check_green_cube_success(data, idx, params):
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
        description="Evaluate a LeRobot policy closed-loop in MuJoCo green_cube sim."
    )
    parser.add_argument("--policy", required=True, help="Path to pretrained_model dir.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=360)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--randomize", action="store_true", default=True)
    parser.add_argument("--no-randomize", dest="randomize", action="store_false")
    parser.add_argument("--save-video-dir", type=pathlib.Path, default=None)
    parser.add_argument("--save-json", type=pathlib.Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    policy, preprocessor, postprocessor = load_lerobot_policy(args.policy, args.device)
    rng = np.random.default_rng(args.seed)

    results = []
    n_success = 0
    for ep in range(args.episodes):
        params = sample_scene_params(rng, randomize=args.randomize)
        vid = (
            args.save_video_dir / f"ep_{ep:03d}.mp4"
            if args.save_video_dir is not None and ep < 5
            else None
        )
        ok, steps = eval_episode(
            policy,
            preprocessor,
            postprocessor,
            params,
            args.task,
            args.max_steps,
            save_video_path=vid,
        )
        n_success += int(ok)
        results.append(
            {
                "episode": ep,
                "success": ok,
                "steps": steps,
                "cube_xy": [params.cube_x, params.cube_y],
            }
        )
        print(
            f"[ep {ep + 1:02d}/{args.episodes}] success={int(ok)} "
            f"steps={steps} running={n_success}/{ep + 1} ({100.0 * n_success / (ep + 1):.1f}%)"
        )

    summary = {
        "policy": args.policy,
        "episodes": args.episodes,
        "successes": n_success,
        "success_rate": n_success / max(args.episodes, 1),
        "elapsed_s": round(time.time() - t0, 1),
        "results": results,
    }
    print(
        f"\n== Sim Eval Result: {n_success}/{args.episodes} "
        f"({100.0 * summary['success_rate']:.1f}%) in {summary['elapsed_s']}s =="
    )
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
