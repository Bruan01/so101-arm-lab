"""Live MuJoCo teleoperation using the physical SO-101 leader arm.

Reads passive joint angles from the physical SO-101 leader arm (no torque is
ever enabled on the leader) via LeRobot's `SOLeader`, drives the aligned MuJoCo
SO-101 follower arm at 30 Hz, renders the exact 640x480 top-down camera view in
an OpenCV window with a live HUD, and optionally records demonstrations directly
into a standard LeRobot v3.0 dataset.

Controls (in the OpenCV window):
  SPACE : Start recording an episode / Stop & save episode (when --repo-id set)
  r     : Discard current buffer & reset scene with a new randomized pose
  q/ESC : Quit cleanly, disconnect leader, and finalize dataset

Usage:
  # Interactive play / physics check (no recording):
  bash scripts/sim_teleop.sh

  # Record teleop demos into a LeRobot v3.0 dataset:
  bash scripts/sim_teleop.sh --task-name green_cube_to_mat \
      --repo-id local/so101_sim_teleop_green_cube
"""

from __future__ import annotations

import argparse
import signal
import time
import warnings

import cv2
import mujoco
import numpy as np

from so101_lab.bench.tasks import (
    ALL_TASKS,
    BenchIndices,
    build_task_model,
    check_task_success,
    sample_task_instance,
)
from so101_lab.sim_green_cube_dataset import (
    CAM_HEIGHT,
    CAM_WIDTH,
    LEROBOT_FEATURE_NAMES,
    SIM_FPS,
    lerobot_to_q_rad,
)


def connect_so101_leader(port: str, leader_id: str):
    from lerobot.teleoperators.so_leader import SO101LeaderConfig, SOLeader

    cfg = SO101LeaderConfig(port=port, id=leader_id, use_degrees=True)
    leader = SOLeader(cfg)
    leader.connect(calibrate=False)
    return leader


def read_leader_vec6(leader) -> np.ndarray:
    act = leader.get_action()
    return np.array(
        [float(act[name]) for name in LEROBOT_FEATURE_NAMES], dtype=np.float32
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Control aligned MuJoCo SO-101 sim follower with physical SO-101 leader arm."
    )
    parser.add_argument("--port", required=True, help="Leader serial port (e.g. /dev/tty.usbmodem...).")
    parser.add_argument("--id", dest="leader_id", default="foshan_so101_leader")
    parser.add_argument(
        "--task-name",
        choices=list(ALL_TASKS.keys()),
        default="green_cube_to_mat",
        help="Which benchmark task scene to load.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Optional LeRobot v3.0 repo_id to record teleoperated episodes.",
    )
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    stop_requested = False

    def _on_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    print(f"Connecting SO-101 leader on {args.port} (id={args.leader_id})...")
    leader = connect_so101_leader(args.port, args.leader_id)

    dataset = None
    if args.repo_id:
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

    rng = np.random.default_rng(args.seed)
    ep_counter = 0
    saved_episodes = 0
    recording = False
    ep_buffer: list[dict] = []

    def _reset_scene():
        nonlocal ep_counter
        inst = sample_task_instance(args.task_name, "teleop", ep_counter, rng)
        ep_counter += 1
        model = build_task_model(inst)
        data = mujoco.MjData(model)
        idx = BenchIndices(model, inst)
        # Initialize sim arm smoothly at current leader pose so there is no jump.
        q_arm, q_grip = lerobot_to_q_rad(read_leader_vec6(leader))
        for qi, qv in zip(idx.arm_qpos, q_arm):
            data.qpos[qi] = float(qv)
        data.qpos[idx.grip_qpos] = float(q_grip)
        data.ctrl[:] = idx.make_ctrl(model, q_arm, q_grip)
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
        return inst, model, data, idx, renderer

    inst, model, data, idx, renderer = _reset_scene()
    steps_per_frame = max(1, int(round(1.0 / (SIM_FPS * model.opt.timestep))))
    frame_period = 1.0 / SIM_FPS

    win_name = "SO-101 Sim Teleop (SPACE: rec/save | r: reset | q: quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    try:
        while not stop_requested:
            t_start = time.perf_counter()

            # Read leader action and current sim state before stepping.
            action_lr = read_leader_vec6(leader)
            state_lr = idx.read_state_lerobot(data)
            renderer.update_scene(data, camera="top")
            img_rgb = renderer.render().copy()

            if recording and dataset is not None:
                ep_buffer.append(
                    {
                        "observation.state": state_lr,
                        "action": action_lr,
                        "observation.images.top": img_rgb,
                        "task": inst.instruction,
                    }
                )

            q_arm, q_grip = lerobot_to_q_rad(action_lr)
            data.ctrl[:] = idx.make_ctrl(model, q_arm, q_grip)
            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)

            ok = check_task_success(data, idx, inst)

            # Draw clean HUD overlay on display copy (never on recorded frames).
            disp = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            cv2.rectangle(disp, (0, 0), (CAM_WIDTH, 58), (20, 20, 20), -1)
            status_txt = (
                f"REC ({len(ep_buffer)} fr)"
                if recording
                else (f"IDLE | saved={saved_episodes}" if dataset else "PREVIEW (no rec)")
            )
            status_col = (0, 0, 255) if recording else (220, 220, 220)
            cv2.putText(
                disp,
                f"{args.task_name} | {status_txt}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                status_col,
                2,
            )
            ok_txt = "TASK SUCCESS!" if ok else "SPACE:rec/save  r:reset  q:quit"
            ok_col = (60, 230, 60) if ok else (180, 180, 180)
            cv2.putText(
                disp, ok_txt, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ok_col, 2
            )
            cv2.imshow(win_name, disp)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                recording = False
                ep_buffer.clear()
                renderer.close()
                inst, model, data, idx, renderer = _reset_scene()
            elif key == ord(" "):
                if dataset is None:
                    print("Recording disabled (pass --repo-id to record episodes).")
                elif not recording:
                    ep_buffer.clear()
                    recording = True
                    print(f"[REC START] episode #{saved_episodes} ({args.task_name})")
                else:
                    recording = False
                    if ep_buffer:
                        for fr in ep_buffer:
                            dataset.add_frame(fr)
                        dataset.save_episode()
                        saved_episodes += 1
                        print(
                            f"[SAVED] episode #{saved_episodes} "
                            f"({len(ep_buffer)} frames, success={ok})"
                        )
                    ep_buffer.clear()
                    renderer.close()
                    inst, model, data, idx, renderer = _reset_scene()

            elapsed = time.perf_counter() - t_start
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    finally:
        try:
            renderer.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        try:
            leader.disconnect()
        except Exception:
            pass
        if dataset is not None and hasattr(dataset, "finalize"):
            dataset.finalize()
            print(f"Finalized dataset {args.repo_id} with {saved_episodes} episodes.")


if __name__ == "__main__":
    main()
