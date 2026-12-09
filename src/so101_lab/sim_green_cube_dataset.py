"""Headless MuJoCo green_cube simulator and LeRobot v3.0 dataset generator.

Builds the same SO-101 tabletop scene as sim/sim_plugin.py (using the official
mujoco_menagerie robotstudio_so101/so101.xml), runs a scripted damped-least-
squares IK pick-and-place expert with domain randomization, verifies physical
completion after release + settle, and exports a schema-identical LeRobot v3.0
dataset (30 fps, 640x480 top RGB, 6-DOF state/action in SO-101 LeRobot units).

Usage:
  # Dry-run verification (no lerobot required, uses MuJoCo + OpenCV):
  .venv-mcp/bin/python src/so101_lab/sim_green_cube_dataset.py \
      --episodes 5 --randomize --dry-run-dir outputs/sim_dry_run

  # Full LeRobot v3.0 dataset export (run inside LeRobot venv):
  python src/so101_lab/sim_green_cube_dataset.py \
      --repo-id local/so101_green_cube_sim_200ep --episodes 200 --randomize
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
from dataclasses import dataclass

import mujoco
import numpy as np

SO101_XML = pathlib.Path(
    os.path.expanduser("~/.cache/mujoco_menagerie/robotstudio_so101/so101.xml")
)

ROBOT_PREFIX = "so101_"
JOINT_SHORT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ARM_JOINTS = tuple(f"{ROBOT_PREFIX}{j}" for j in JOINT_SHORT_NAMES[:5])
GRIPPER_JOINT = f"{ROBOT_PREFIX}gripper"
EE_SITE_NAME = f"{ROBOT_PREFIX}gripperframe"
LEROBOT_FEATURE_NAMES = [f"{j}.pos" for j in JOINT_SHORT_NAMES]

# SO-101 MJCF gripper actuator range: -0.17453 (closed) .. +1.74533 (open).
GRIPPER_RAD_MIN = -0.17453
GRIPPER_RAD_MAX = 1.74533
GRIPPER_OPEN_RAD = 0.55   # ~38 in LeRobot 0..100, matching real teleop range (0..32)
GRIPPER_CLOSED_RAD = -0.10

PARK_Q_ARM = np.array([0.0, -1.25, 1.35, 0.55, 0.0], dtype=np.float64)
READY_Q_ARM = np.array([0.0, -0.45, 0.65, 0.95, 0.0], dtype=np.float64)

CUBE_HALF = 0.0125  # 25 mm cube (ruler-measured).
MAT_HALF_X = 0.150  # 30 cm along X (ruler-measured).
MAT_HALF_Y = 0.110  # 22 cm along Y (ruler-measured).
MAT_THICKNESS = 0.002

DEFAULT_TASK = "Pick up the green cube and place it on the black mat."
CAM_WIDTH = 640
CAM_HEIGHT = 480
SIM_FPS = 30


def q_rad_to_lerobot(q_arm_rad: np.ndarray, q_grip_rad: float) -> np.ndarray:
    """Converts SO-101 MJCF joint radians -> LeRobot SO-101 follower units.

    Matches `so_follower.py` (use_degrees=True for 5 body joints, RANGE_0_100
    for gripper).
    """
    arm_deg = np.degrees(np.asarray(q_arm_rad, dtype=np.float64))
    grip_norm = (
        (float(q_grip_rad) - GRIPPER_RAD_MIN)
        / (GRIPPER_RAD_MAX - GRIPPER_RAD_MIN)
        * 100.0
    )
    grip_norm = float(np.clip(grip_norm, 0.0, 100.0))
    return np.concatenate([arm_deg, [grip_norm]]).astype(np.float32)


def lerobot_to_q_rad(vec6: np.ndarray) -> tuple[np.ndarray, float]:
    """Converts LeRobot SO-101 follower units -> MJCF joint radians."""
    v = np.asarray(vec6, dtype=np.float64)
    q_arm_rad = np.radians(v[:5])
    grip_frac = float(np.clip(v[5] / 100.0, 0.0, 1.0))
    q_grip_rad = GRIPPER_RAD_MIN + grip_frac * (GRIPPER_RAD_MAX - GRIPPER_RAD_MIN)
    return q_arm_rad, q_grip_rad


def _camera_xyaxes(pos: np.ndarray, target: np.ndarray) -> list[float]:
    forward = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-9)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, up_hint))) > 0.98:
        up_hint = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(forward, up_hint)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1e-9)
    return [*right.tolist(), *up.tolist()]


@dataclass
class EpisodeSceneParams:
    # Aligned with real workbench (local/so101_green_cube_20261208_004756):
    # Arm at top-right of image, 30x22cm mat at bottom-left (-Y), 2.5cm cube right of mat.
    cube_x: float = 0.235
    cube_y: float = -0.045
    cube_yaw: float = 0.0
    mat_x: float = 0.290
    mat_y: float = -0.225
    cube_rgba: tuple[float, float, float, float] = (0.16, 0.52, 0.28, 1.0)
    wood_rgb: tuple[float, float, float] = (0.68, 0.59, 0.46)
    light_diffuse: float = 0.52
    cam_pos: tuple[float, float, float] = (0.20, -0.16, 0.62)
    cam_target: tuple[float, float, float] = (0.20, -0.16, 0.00)
    cam_fovy: float = 52.0
    speed_scale: float = 1.0


def sample_scene_params(
    rng: np.random.Generator, randomize: bool
) -> EpisodeSceneParams:
    if not randomize:
        return EpisodeSceneParams()
    cube_x = float(rng.uniform(0.195, 0.265))
    cube_y = float(rng.uniform(-0.085, 0.015))
    cube_yaw = float(rng.uniform(-math.radians(35.0), math.radians(35.0)))
    mat_x = float(rng.uniform(0.275, 0.305))
    mat_y = float(rng.uniform(-0.235, -0.215))
    # Visual domain randomization (lighting, wood tone, green shade, cam jitter)
    green_g = float(rng.uniform(0.42, 0.66))
    cube_rgba = (
        float(rng.uniform(0.10, 0.24)),
        green_g,
        float(rng.uniform(0.18, 0.36)),
        1.0,
    )
    wood_scale = float(rng.uniform(0.85, 1.12))
    wood_rgb = (
        min(0.90, 0.68 * wood_scale),
        min(0.90, 0.59 * wood_scale),
        min(0.90, 0.46 * wood_scale),
    )
    light_diffuse = float(rng.uniform(0.40, 0.66))
    cam_pos = (
        0.20 + float(rng.uniform(-0.025, 0.025)),
        -0.16 + float(rng.uniform(-0.025, 0.025)),
        0.62 + float(rng.uniform(-0.030, 0.030)),
    )
    cam_target = (
        0.20 + float(rng.uniform(-0.015, 0.015)),
        -0.16 + float(rng.uniform(-0.015, 0.015)),
        0.00,
    )
    cam_fovy = float(rng.uniform(49.0, 55.0))
    speed_scale = float(rng.uniform(0.85, 1.20))
    return EpisodeSceneParams(
        cube_x=cube_x,
        cube_y=cube_y,
        cube_yaw=cube_yaw,
        mat_x=mat_x,
        mat_y=mat_y,
        cube_rgba=cube_rgba,
        wood_rgb=wood_rgb,
        light_diffuse=light_diffuse,
        cam_pos=cam_pos,
        cam_target=cam_target,
        cam_fovy=cam_fovy,
        speed_scale=speed_scale,
    )


def build_green_cube_model(params: EpisodeSceneParams) -> mujoco.MjModel:
    if not SO101_XML.is_file():
        raise FileNotFoundError(
            f"SO-101 MJCF not found at {SO101_XML}. "
            "Install google-deepmind/mujoco_menagerie robotstudio_so101 first."
        )

    spec = mujoco.MjSpec()
    spec.modelname = "so101_green_cube_sim"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    spec.visual.headlight.diffuse = [0.28, 0.28, 0.28]
    spec.visual.headlight.ambient = [0.18, 0.18, 0.18]
    spec.visual.headlight.specular = [0.03, 0.03, 0.03]

    spec.add_texture(
        name="wood_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=list(params.wood_rgb),
        rgb2=[max(0.0, c - 0.04) for c in params.wood_rgb],
        width=64,
        height=64,
    )
    wood_mat = spec.add_material(
        name="wood_desk", reflectance=0.02, shininess=0.05, specular=0.03
    )
    wood_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wood_tex"

    world = spec.worldbody
    world.add_light(
        name="overhead_led",
        pos=[0.20, -0.15, 1.4],
        dir=[0.0, 0.0, -1.0],
        diffuse=[params.light_diffuse] * 3,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    # Surrounding grey floor/backdrop so desk edges match the real top-down view.
    world.add_geom(
        name="floor_backdrop",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.18, -0.16, -0.05],
        size=[1.0, 1.0, 0.01],
        rgba=[0.55, 0.56, 0.58, 1.0],
        contype=0,
        conaffinity=0,
    )
    world.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.24, -0.08, -0.02],
        size=[0.28, 0.28, 0.02],
        material="wood_desk",
        condim=4,
        friction=[0.8, 0.01, 0.001],
        solref=[0.005, 1.0],
    )

    robot_spec = mujoco.MjSpec.from_file(str(SO101_XML))
    # Recolor default yellow 3D-printed links to white to match physical SO-101.
    for mat in robot_spec.materials:
        r, g, b, a = mat.rgba
        if r > 0.5 and g > 0.4 and b < 0.3:
            mat.rgba = [0.90, 0.91, 0.92, a]
    for geom in robot_spec.geoms:
        if geom.contype != 0 or geom.conaffinity != 0:
            geom.condim = 4
            geom.friction = [1.4, 0.02, 0.001]
            geom.solref = [0.005, 1.0]
    robot_frame = world.add_frame(pos=[0.0, 0.0, 0.0])
    spec.attach(robot_spec, frame=robot_frame, prefix=ROBOT_PREFIX)

    world.add_geom(
        name="black_mat",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[params.mat_x, params.mat_y, MAT_THICKNESS * 0.5],
        size=[MAT_HALF_X, MAT_HALF_Y, MAT_THICKNESS * 0.5],
        rgba=[0.10, 0.10, 0.12, 1.0],
        condim=4,
        friction=[1.0, 0.01, 0.001],
        solref=[0.005, 1.0],
    )

    quat = [
        math.cos(0.5 * params.cube_yaw),
        0.0,
        0.0,
        math.sin(0.5 * params.cube_yaw),
    ]
    obj_body = world.add_body(
        name="target_object",
        pos=[params.cube_x, params.cube_y, CUBE_HALF + 0.001],
        quat=quat,
    )
    obj_body.add_freejoint(name="target_object_free")
    obj_body.add_geom(
        name="target_object_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
        rgba=list(params.cube_rgba),
        mass=0.018,
        condim=4,
        friction=[1.4, 0.02, 0.001],
        solref=[0.005, 1.0],
    )

    world.add_camera(
        name="top",
        pos=list(params.cam_pos),
        xyaxes=_camera_xyaxes(np.array(params.cam_pos), np.array(params.cam_target)),
        fovy=params.cam_fovy,
    )

    model = spec.compile()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, CAM_WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, CAM_HEIGHT)
    return model


def solve_so101_ik(
    model: mujoco.MjModel,
    site_id: int,
    qpos_indices: list[int],
    dof_indices: list[int],
    q_min: np.ndarray,
    q_max: np.ndarray,
    pos_world: np.ndarray,
    q_seed: np.ndarray,
    *,
    jaw_yaw_rad: float = 0.0,
    max_iters: int = 180,
    damping: float = 2.5e-2,
) -> tuple[np.ndarray, float]:
    ik_data = mujoco.MjData(model)
    pos_des = np.asarray(pos_world, dtype=np.float64)[:3]
    ax_ee = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    seed0 = np.asarray(q_seed, dtype=np.float64).copy()
    pan_hint = float(np.arctan2(pos_des[1], max(pos_des[0], 0.05)))
    pan_seed = np.clip(-pan_hint, q_min[0], q_max[0])
    heuristic = np.array([pan_seed, 0.2, 0.35, 1.0, 0.0], dtype=np.float64)
    seeds = [
        seed0,
        heuristic,
        np.array([pan_seed, 0.45, 0.15, 0.95, 0.0], dtype=np.float64),
        np.array([pan_seed, -0.1, 0.7, 0.9, 0.0], dtype=np.float64),
    ]

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    eye_5 = np.eye(len(dof_indices), dtype=np.float64)
    best_q = seed0.copy()
    best_err = float("inf")

    for s in seeds:
        q = np.clip(s.copy(), q_min, q_max)
        for _ in range(max_iters):
            ik_data.qpos[:] = model.qpos0
            ik_data.qpos[qpos_indices] = q
            mujoco.mj_kinematics(model, ik_data)
            mujoco.mj_comPos(model, ik_data)

            r_cur = ik_data.site_xmat[site_id].reshape(3, 3)
            e_pos = pos_des - ik_data.site_xpos[site_id]
            e_rot = np.cross(r_cur @ ax_ee, a_des)

            yd = np.array(
                [math.cos(jaw_yaw_rad), math.sin(jaw_yaw_rad), 0.0], dtype=np.float64
            )
            pa = r_cur @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if float(np.dot(pa, yd)) < 0.0:
                yd = -yd
            e_rot = e_rot + 0.4 * float(np.dot(np.cross(pa, yd), a_des)) * a_des

            p_err = float(np.linalg.norm(e_pos))
            r_err = float(np.linalg.norm(e_rot))
            if p_err < best_err:
                best_err = p_err
                best_q = q.copy()
            if p_err <= 2.0e-3 and r_err <= 3.0e-2:
                return q, p_err

            mujoco.mj_jacSite(model, ik_data, jacp, jacr, site_id)
            jp = jacp[:, dof_indices]
            jr = jacr[:, dof_indices]
            j_mat = np.vstack([jp, 0.30 * jr])
            err = np.concatenate([e_pos, 0.30 * e_rot])
            jjt = j_mat @ j_mat.T + (damping**2) * np.eye(6, dtype=np.float64)
            j_pinv = j_mat.T @ np.linalg.solve(jjt, np.eye(6, dtype=np.float64))
            dq = j_pinv @ err + 0.03 * ((eye_5 - j_pinv @ j_mat) @ (heuristic - q))
            step = float(np.max(np.abs(dq)))
            if step > 0.15:
                dq *= 0.15 / step
            q = np.clip(q + dq, q_min, q_max)

    return best_q, best_err


class SimIndices:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.arm_qpos = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in ARM_JOINTS
        ]
        self.arm_dof = [
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in ARM_JOINTS
        ]
        self.grip_qpos = int(
            model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT)
            ]
        )
        self.arm_act = [
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j))
            for j in ARM_JOINTS
        ]
        self.grip_act = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_JOINT)
        )
        self.ee_site = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        )
        self.obj_body = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_object")
        )
        self.q_min = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j), 0] for j in ARM_JOINTS])
        self.q_max = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j), 1] for j in ARM_JOINTS])

    def make_ctrl(
        self, model: mujoco.MjModel, q_arm: np.ndarray, q_grip: float
    ) -> np.ndarray:
        ctrl = np.zeros(model.nu, dtype=np.float64)
        for idx, val in zip(self.arm_act, q_arm):
            ctrl[idx] = float(val)
        ctrl[self.grip_act] = float(q_grip)
        return ctrl

    def read_state_lerobot(self, data: mujoco.MjData) -> np.ndarray:
        q_arm = np.array([data.qpos[i] for i in self.arm_qpos], dtype=np.float64)
        q_grip = float(data.qpos[self.grip_qpos])
        return q_rad_to_lerobot(q_arm, q_grip)

    def read_ctrl_lerobot(self, ctrl: np.ndarray) -> np.ndarray:
        q_arm = np.array([ctrl[i] for i in self.arm_act], dtype=np.float64)
        q_grip = float(ctrl[self.grip_act])
        return q_rad_to_lerobot(q_arm, q_grip)


def check_green_cube_success(
    data: mujoco.MjData, idx: SimIndices, params: EpisodeSceneParams
) -> bool:
    pos = data.xpos[idx.obj_body]
    on_mat_x = abs(float(pos[0]) - params.mat_x) <= (MAT_HALF_X - 0.01)
    on_mat_y = abs(float(pos[1]) - params.mat_y) <= (MAT_HALF_Y - 0.01)
    settled_z = 0.005 <= float(pos[2]) <= 0.040
    grip_released = float(data.qpos[idx.grip_qpos]) > 0.35
    return on_mat_x and on_mat_y and settled_z and grip_released


def run_expert_episode(
    params: EpisodeSceneParams,
    rng: np.random.Generator,
    render_frames: bool = True,
) -> tuple[bool, list[dict]]:
    model = build_green_cube_model(params)
    data = mujoco.MjData(model)
    idx = SimIndices(model)

    # Start from neutral ready pose.
    for qi, qv in zip(idx.arm_qpos, PARK_Q_ARM):
        data.qpos[qi] = float(qv)
    data.qpos[idx.grip_qpos] = 0.05
    data.ctrl[:] = idx.make_ctrl(model, PARK_Q_ARM, 0.05)
    mujoco.mj_forward(model, data)
    for _ in range(50):
        mujoco.mj_step(model, data)

    obj_pos = data.xpos[idx.obj_body].copy()
    # Place onto the reachable upper-right region of the 30x22cm black mat.
    place_x = params.mat_x + float(rng.uniform(-0.085, -0.030))
    place_y = params.mat_y + float(rng.uniform(0.045, 0.085))

    z_grasp = 0.012
    z_hover = 0.095
    z_place = 0.020

    q_pick_hover, e1 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([obj_pos[0], obj_pos[1], z_hover]), READY_Q_ARM,
        jaw_yaw_rad=params.cube_yaw,
    )
    q_pick_down, e2 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([obj_pos[0], obj_pos[1], z_grasp]), q_pick_hover,
        jaw_yaw_rad=params.cube_yaw,
    )
    q_place_hover, e3 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([place_x, place_y, z_hover]), q_pick_hover,
    )
    q_place_down, e4 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([place_x, place_y, z_place]), q_place_hover,
    )
    if max(e1, e2, e3, e4) > 0.02:
        return False, []

    s = params.speed_scale
    plan = [
        (idx.make_ctrl(model, READY_Q_ARM, GRIPPER_OPEN_RAD), 0.7 * s, 0.08),
        (idx.make_ctrl(model, q_pick_hover, GRIPPER_OPEN_RAD), 0.9 * s, 0.10),
        (idx.make_ctrl(model, q_pick_down, GRIPPER_OPEN_RAD), 0.85 * s, 0.15),
        (idx.make_ctrl(model, q_pick_down, GRIPPER_CLOSED_RAD), 0.55 * s, 0.25),
        (idx.make_ctrl(model, q_pick_hover, GRIPPER_CLOSED_RAD), 0.85 * s, 0.10),
        (idx.make_ctrl(model, q_place_hover, GRIPPER_CLOSED_RAD), 1.15 * s, 0.10),
        (idx.make_ctrl(model, q_place_down, GRIPPER_CLOSED_RAD), 0.85 * s, 0.12),
        (idx.make_ctrl(model, q_place_down, GRIPPER_OPEN_RAD), 0.50 * s, 0.20),
        (idx.make_ctrl(model, q_place_hover, GRIPPER_OPEN_RAD), 0.75 * s, 0.15),
    ]

    renderer = (
        mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
        if render_frames
        else None
    )
    steps_per_frame = max(1, int(round(1.0 / (SIM_FPS * model.opt.timestep))))
    frames: list[dict] = []

    try:
        for target_ctrl, move_dur, hold_dur in plan:
            start_ctrl = data.ctrl.copy()
            total_dur = move_dur + hold_dur
            n_frames = max(1, int(round(total_dur * SIM_FPS)))
            for f in range(n_frames):
                t = (f + 1) / SIM_FPS
                if t < move_dur:
                    u = t / max(move_dur, 1e-6)
                    alpha = 0.5 - 0.5 * math.cos(math.pi * u)
                    cmd = (1.0 - alpha) * start_ctrl + alpha * target_ctrl
                else:
                    cmd = target_ctrl.copy()

                state_lr = idx.read_state_lerobot(data)
                action_lr = idx.read_ctrl_lerobot(cmd)
                img = None
                if renderer is not None:
                    renderer.update_scene(data, camera="top")
                    img = renderer.render().copy()

                frames.append(
                    {
                        "observation.state": state_lr,
                        "action": action_lr,
                        "observation.images.top": img,
                    }
                )

                data.ctrl[:] = cmd
                for _ in range(steps_per_frame):
                    mujoco.mj_step(model, data)

        # Let cube settle briefly after retreat before judging success.
        for _ in range(int(0.25 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        success = check_green_cube_success(data, idx, params)
    finally:
        if renderer is not None:
            renderer.close()

    return success, frames


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect randomized MuJoCo green_cube demos in LeRobot v3.0 format."
    )
    parser.add_argument(
        "--repo-id",
        default="local/so101_green_cube_sim_200ep",
        help="Target LeRobot dataset repo_id.",
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomize", action="store_true", default=True)
    parser.add_argument("--no-randomize", dest="randomize", action="store_false")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip offscreen OpenGL rendering (for fast physics-only dry runs).",
    )
    parser.add_argument(
        "--dry-run-dir",
        type=pathlib.Path,
        default=None,
        help="If set, skip LeRobotDataset writing and save sample frames + stats here.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    dataset = None
    if args.dry_run_dir is None:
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
            image_writer_threads=4,
            batch_encoding_size=10,
        )
    else:
        args.dry_run_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    attempts = 0
    max_attempts = max(args.episodes * 3, args.episodes + 10)
    all_states: list[np.ndarray] = []

    while saved < args.episodes and attempts < max_attempts:
        attempts += 1
        params = sample_scene_params(rng, randomize=args.randomize)
        ok, frames = run_expert_episode(
            params, rng, render_frames=(not args.no_render)
        )
        if not ok or not frames:
            print(f"[attempt {attempts}] skipped (success={ok})")
            continue

        if dataset is not None:
            for fr in frames:
                dataset.add_frame(
                    {
                        "observation.state": fr["observation.state"],
                        "action": fr["action"],
                        "observation.images.top": fr["observation.images.top"],
                        "task": args.task,
                    }
                )
            dataset.save_episode()
        else:
            all_states.extend(fr["observation.state"] for fr in frames)
            if saved == 0 and not args.no_render:
                import cv2

                mid = frames[len(frames) // 2]["observation.images.top"]
                first = frames[0]["observation.images.top"]
                last = frames[-1]["observation.images.top"]
                cv2.imwrite(
                    str(args.dry_run_dir / "ep0_start.png"),
                    cv2.cvtColor(first, cv2.COLOR_RGB2BGR),
                )
                cv2.imwrite(
                    str(args.dry_run_dir / "ep0_mid.png"),
                    cv2.cvtColor(mid, cv2.COLOR_RGB2BGR),
                )
                cv2.imwrite(
                    str(args.dry_run_dir / "ep0_end.png"),
                    cv2.cvtColor(last, cv2.COLOR_RGB2BGR),
                )

        saved += 1
        if saved % 10 == 0 or saved == args.episodes or args.dry_run_dir is not None:
            print(
                f"[saved {saved}/{args.episodes}] attempts={attempts} "
                f"frames={len(frames)} cube=({params.cube_x:.3f},{params.cube_y:.3f})",
                flush=True,
            )

    if dataset is not None:
        if hasattr(dataset, "finalize"):
            dataset.finalize()
        print(f"Done! Saved {saved} episodes to LeRobot dataset: {args.repo_id}")
    else:
        arr = np.stack(all_states, axis=0) if all_states else np.zeros((0, 6))
        summary = {
            "saved_episodes": saved,
            "attempts": attempts,
            "success_rate": saved / max(attempts, 1),
            "total_frames": int(arr.shape[0]),
            "state_min": arr.min(axis=0).tolist() if arr.size else [],
            "state_max": arr.max(axis=0).tolist() if arr.size else [],
        }
        (args.dry_run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print("Dry-run summary:", json.dumps(summary, indent=2))

    if saved < args.episodes:
        sys.exit(1)


if __name__ == "__main__":
    main()
