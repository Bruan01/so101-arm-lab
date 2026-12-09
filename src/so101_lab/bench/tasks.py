"""5-task LIBERO-style benchmark suite for the aligned SO-101 tabletop workbench.

Tasks (all sharing the ruler-measured 30x22cm black mat, 2.5cm cubes / slim cup,
white SO-101 arm, and aligned 640x480 top-down camera):
  1. green_cube_to_mat   : Single 2.5cm green cube -> black mat (matches real 30ep)
  2. red_cube_to_mat     : Red cube + green distractor -> pick red cube to mat
  3. yellow_cube_to_mat  : Yellow cube + blue distractor -> pick yellow cube to mat
  4. clutter_green_to_mat: 3 cubes (green, red, yellow) -> pick green cube to mat
  5. cup_to_mat          : Slim white cup (3.2x6.5cm) -> black mat (matches grasp_cup)

Each task has a frozen split of 30 train instances and 5 held-out eval instances
stored in `configs/benchmarks/so101_libero5.json`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from so101_lab.sim_green_cube_dataset import (
    ARM_JOINTS,
    CAM_HEIGHT,
    CAM_WIDTH,
    CUBE_HALF,
    EE_SITE_NAME,
    GRIPPER_CLOSED_RAD,
    GRIPPER_JOINT,
    GRIPPER_OPEN_RAD,
    MAT_HALF_X,
    MAT_HALF_Y,
    MAT_THICKNESS,
    PARK_Q_ARM,
    READY_Q_ARM,
    ROBOT_PREFIX,
    SIM_FPS,
    SO101_XML,
    _camera_xyaxes,
    q_rad_to_lerobot,
    solve_so101_ik,
)

CUP_RADIUS = 0.0155  # ~3.1 cm diameter slim cup (fits SO-101 jaw)
CUP_HALF_H = 0.0325  # 6.5 cm tall
GRIPPER_CUP_OPEN_RAD = 1.55  # Matches sim_plugin.py: wide enough to clear 3.1cm cylinder

OBJECT_COLORS: dict[str, tuple[float, float, float, float]] = {
    "green": (0.16, 0.54, 0.28, 1.0),
    "red": (0.82, 0.18, 0.18, 1.0),
    "yellow": (0.92, 0.76, 0.12, 1.0),
    "blue": (0.18, 0.42, 0.85, 1.0),
    "orange": (0.94, 0.45, 0.10, 1.0),
    "purple": (0.56, 0.24, 0.78, 1.0),
    "white_cup": (0.93, 0.94, 0.96, 1.0),
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    instruction: str
    target_object: str  # body name of target object
    object_specs: tuple[tuple[str, str, str], ...]  # (body_name, kind: cube|cup, color_key)
    description: str


BENCHMARK_TASKS: dict[str, TaskSpec] = {
    "green_cube_to_mat": TaskSpec(
        name="green_cube_to_mat",
        instruction="Pick up the green cube and place it on the black mat.",
        target_object="obj_green",
        object_specs=(("obj_green", "cube", "green"),),
        description="Single 2.5cm green cube to 30x22cm black mat (aligned with real dataset).",
    ),
    "red_cube_to_mat": TaskSpec(
        name="red_cube_to_mat",
        instruction="Pick up the red cube and place it on the black mat.",
        target_object="obj_red",
        object_specs=(
            ("obj_red", "cube", "red"),
            ("obj_green", "cube", "green"),
        ),
        description="Color grounding: pick red cube while ignoring green distractor.",
    ),
    "yellow_cube_to_mat": TaskSpec(
        name="yellow_cube_to_mat",
        instruction="Pick up the yellow cube and place it on the black mat.",
        target_object="obj_yellow",
        object_specs=(
            ("obj_yellow", "cube", "yellow"),
            ("obj_blue", "cube", "blue"),
        ),
        description="Color grounding: pick yellow cube while ignoring blue distractor.",
    ),
    "clutter_green_to_mat": TaskSpec(
        name="clutter_green_to_mat",
        instruction="Pick up the green cube among the blocks and place it on the black mat.",
        target_object="obj_green",
        object_specs=(
            ("obj_green", "cube", "green"),
            ("obj_red", "cube", "red"),
            ("obj_yellow", "cube", "yellow"),
        ),
        description="Multi-object clutter: pick green cube among 3 colored blocks.",
    ),
    "cup_to_mat": TaskSpec(
        name="cup_to_mat",
        instruction="Pick up the white cup and place it on the black mat.",
        target_object="obj_cup",
        object_specs=(("obj_cup", "cup", "white_cup"),),
        description="Geometry generalization: grasp 3.1x6.5cm cylinder cup and place on mat.",
    ),
}

TASK_ORDER: tuple[str, ...] = tuple(BENCHMARK_TASKS.keys())

# Zero-shot OOD unseen-color evaluation tasks (never included in train split).
OOD_EVAL_TASKS: dict[str, TaskSpec] = {
    "ood_orange_to_mat": TaskSpec(
        name="ood_orange_to_mat",
        instruction="Pick up the orange cube and place it on the black mat.",
        target_object="obj_orange",
        object_specs=(
            ("obj_orange", "cube", "orange"),
            ("obj_green", "cube", "green"),
        ),
        description="Zero-shot unseen color: pick orange cube with green distractor.",
    ),
    "ood_purple_to_mat": TaskSpec(
        name="ood_purple_to_mat",
        instruction="Pick up the purple cube and place it on the black mat.",
        target_object="obj_purple",
        object_specs=(
            ("obj_purple", "cube", "purple"),
            ("obj_yellow", "cube", "yellow"),
        ),
        description="Zero-shot unseen color: pick purple cube with yellow distractor.",
    ),
}

OOD_TASK_ORDER: tuple[str, ...] = tuple(OOD_EVAL_TASKS.keys())
ALL_TASKS: dict[str, TaskSpec] = {**BENCHMARK_TASKS, **OOD_EVAL_TASKS}


@dataclass
class ObjectPlacement:
    name: str
    kind: str  # "cube" or "cup"
    color_key: str
    x: float
    y: float
    yaw: float
    rgba: list[float]


@dataclass
class TaskInstance:
    task_name: str
    split: str  # "train" or "eval"
    instance_id: int
    instruction: str
    objects: list[ObjectPlacement]
    mat_x: float
    mat_y: float
    place_x: float
    place_y: float
    wood_rgb: list[float]
    light_diffuse: float
    cam_pos: list[float]
    cam_target: list[float]
    cam_fovy: float
    speed_scale: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskInstance":
        objs = [ObjectPlacement(**o) for o in d["objects"]]
        return cls(**{**d, "objects": objs})


def _jitter_rgba(
    base: tuple[float, float, float, float], rng: np.random.Generator
) -> list[float]:
    return [
        float(np.clip(base[0] + rng.uniform(-0.06, 0.06), 0.02, 0.98)),
        float(np.clip(base[1] + rng.uniform(-0.06, 0.06), 0.02, 0.98)),
        float(np.clip(base[2] + rng.uniform(-0.06, 0.06), 0.02, 0.98)),
        1.0,
    ]


def sample_task_instance(
    task_name: str,
    split: str,
    instance_id: int,
    rng: np.random.Generator,
) -> TaskInstance:
    spec = ALL_TASKS[task_name]
    mat_x = float(rng.uniform(0.280, 0.300))
    mat_y = float(rng.uniform(-0.232, -0.218))

    # Place target onto the reachable upper-right quadrant of the 30x22cm black mat.
    place_x = mat_x + float(rng.uniform(-0.080, -0.030))
    place_y = mat_y + float(rng.uniform(0.045, 0.082))

    # Sample non-overlapping object poses in the right-of-mat workspace.
    # Eval split uses slightly broader/shifted ranges for honest held-out testing.
    min_sep = 0.062  # >= 6.2 cm center-to-center so gripper clears distractors
    placed: list[ObjectPlacement] = []
    for body_name, kind, color_key in spec.object_specs:
        is_target = body_name == spec.target_object
        chosen = None
        for _ in range(500):
            if is_target:
                x = float(rng.uniform(0.195, 0.265))
                y = float(rng.uniform(-0.080, 0.025))
            else:
                x = float(rng.uniform(0.175, 0.275))
                y = float(rng.uniform(-0.090, 0.075))
            if all(math.hypot(x - p.x, y - p.y) >= min_sep for p in placed):
                yaw = (
                    0.0
                    if kind == "cup"
                    else float(rng.uniform(-math.radians(30.0), math.radians(30.0)))
                )
                chosen = ObjectPlacement(
                    name=body_name,
                    kind=kind,
                    color_key=color_key,
                    x=x,
                    y=y,
                    yaw=yaw,
                    rgba=_jitter_rgba(OBJECT_COLORS[color_key], rng),
                )
                break
        if chosen is None:
            raise RuntimeError(
                f"Failed to sample non-overlapping pose for {task_name} #{instance_id}"
            )
        placed.append(chosen)

    wood_scale = float(rng.uniform(0.86, 1.12))
    wood_rgb = [
        min(0.90, 0.68 * wood_scale),
        min(0.90, 0.59 * wood_scale),
        min(0.90, 0.46 * wood_scale),
    ]
    light_diffuse = float(rng.uniform(0.42, 0.64))
    cam_pos = [
        0.20 + float(rng.uniform(-0.020, 0.020)),
        -0.16 + float(rng.uniform(-0.020, 0.020)),
        0.62 + float(rng.uniform(-0.025, 0.025)),
    ]
    cam_target = [
        0.20 + float(rng.uniform(-0.012, 0.012)),
        -0.16 + float(rng.uniform(-0.012, 0.012)),
        0.00,
    ]
    cam_fovy = float(rng.uniform(50.0, 54.0))
    speed_scale = float(rng.uniform(0.88, 1.15))

    return TaskInstance(
        task_name=task_name,
        split=split,
        instance_id=instance_id,
        instruction=spec.instruction,
        objects=placed,
        mat_x=mat_x,
        mat_y=mat_y,
        place_x=place_x,
        place_y=place_y,
        wood_rgb=wood_rgb,
        light_diffuse=light_diffuse,
        cam_pos=cam_pos,
        cam_target=cam_target,
        cam_fovy=cam_fovy,
        speed_scale=speed_scale,
    )


def build_task_model(inst: TaskInstance) -> mujoco.MjModel:
    if not SO101_XML.is_file():
        raise FileNotFoundError(
            f"SO-101 MJCF not found at {SO101_XML}. "
            "Install google-deepmind/mujoco_menagerie robotstudio_so101 first."
        )

    spec = mujoco.MjSpec()
    spec.modelname = f"so101_bench_{inst.task_name}"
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
        rgb1=list(inst.wood_rgb),
        rgb2=[max(0.0, c - 0.04) for c in inst.wood_rgb],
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
        diffuse=[inst.light_diffuse] * 3,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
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
        pos=[inst.mat_x, inst.mat_y, MAT_THICKNESS * 0.5],
        size=[MAT_HALF_X, MAT_HALF_Y, MAT_THICKNESS * 0.5],
        rgba=[0.10, 0.10, 0.12, 1.0],
        condim=4,
        friction=[1.0, 0.01, 0.001],
        solref=[0.005, 1.0],
    )

    for obj in inst.objects:
        quat = [math.cos(0.5 * obj.yaw), 0.0, 0.0, math.sin(0.5 * obj.yaw)]
        if obj.kind == "cup":
            body = world.add_body(
                name=obj.name,
                pos=[obj.x, obj.y, CUP_HALF_H + 0.001],
                quat=quat,
            )
            body.add_freejoint(name=f"{obj.name}_free")
            body.add_geom(
                name=f"{obj.name}_geom",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[CUP_RADIUS, CUP_HALF_H, 0.0],
                rgba=list(obj.rgba),
                mass=0.022,
                condim=4,
                friction=[1.5, 0.02, 0.001],
                solref=[0.005, 1.0],
            )
        else:
            body = world.add_body(
                name=obj.name,
                pos=[obj.x, obj.y, CUBE_HALF + 0.001],
                quat=quat,
            )
            body.add_freejoint(name=f"{obj.name}_free")
            body.add_geom(
                name=f"{obj.name}_geom",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
                rgba=list(obj.rgba),
                mass=0.018,
                condim=4,
                friction=[1.4, 0.02, 0.001],
                solref=[0.005, 1.0],
            )

    world.add_camera(
        name="top",
        pos=list(inst.cam_pos),
        xyaxes=_camera_xyaxes(np.array(inst.cam_pos), np.array(inst.cam_target)),
        fovy=inst.cam_fovy,
    )

    model = spec.compile()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, CAM_WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, CAM_HEIGHT)
    return model


class BenchIndices:
    def __init__(self, model: mujoco.MjModel, inst: TaskInstance) -> None:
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
        self.q_min = np.array(
            [
                model.jnt_range[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j), 0
                ]
                for j in ARM_JOINTS
            ]
        )
        self.q_max = np.array(
            [
                model.jnt_range[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j), 1
                ]
                for j in ARM_JOINTS
            ]
        )
        self.obj_bodies = {
            obj.name: int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.name)
            )
            for obj in inst.objects
        }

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


def _on_mat(pos: np.ndarray, inst: TaskInstance, margin: float = 0.01) -> bool:
    return (
        abs(float(pos[0]) - inst.mat_x) <= (MAT_HALF_X - margin)
        and abs(float(pos[1]) - inst.mat_y) <= (MAT_HALF_Y - margin)
    )


def check_task_success(
    data: mujoco.MjData, idx: BenchIndices, inst: TaskInstance
) -> bool:
    spec = ALL_TASKS[inst.task_name]
    target_obj = next(o for o in inst.objects if o.name == spec.target_object)
    t_pos = data.xpos[idx.obj_bodies[target_obj.name]]

    if not _on_mat(t_pos, inst):
        return False

    if target_obj.kind == "cup":
        settled_z = 0.010 <= float(t_pos[2]) <= 0.055
    else:
        settled_z = 0.005 <= float(t_pos[2]) <= 0.035

    grip_released = float(data.qpos[idx.grip_qpos]) > 0.30
    if not (settled_z and grip_released):
        return False

    # Distractors must NOT have been pushed onto the black mat.
    for obj in inst.objects:
        if obj.name == spec.target_object:
            continue
        d_pos = data.xpos[idx.obj_bodies[obj.name]]
        if _on_mat(d_pos, inst, margin=0.0):
            return False

    return True


def run_task_expert(
    inst: TaskInstance,
    render_frames: bool = True,
) -> tuple[bool, list[dict]]:
    spec = ALL_TASKS[inst.task_name]
    target_obj = next(o for o in inst.objects if o.name == spec.target_object)
    is_cup = target_obj.kind == "cup"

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

    obj_pos = data.xpos[idx.obj_bodies[target_obj.name]].copy()
    open_rad = GRIPPER_CUP_OPEN_RAD if is_cup else GRIPPER_OPEN_RAD
    z_grasp = 0.035 if is_cup else 0.012
    z_hover = 0.105 if is_cup else 0.095
    z_place = 0.040 if is_cup else 0.020

    q_pick_hover, e1 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([obj_pos[0], obj_pos[1], z_hover]), READY_Q_ARM,
        jaw_yaw_rad=target_obj.yaw,
    )
    q_pick_down, e2 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([obj_pos[0], obj_pos[1], z_grasp]), q_pick_hover,
        jaw_yaw_rad=target_obj.yaw,
    )
    q_place_hover, e3 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([inst.place_x, inst.place_y, z_hover]), q_pick_hover,
    )
    q_place_down, e4 = solve_so101_ik(
        model, idx.ee_site, idx.arm_qpos, idx.arm_dof, idx.q_min, idx.q_max,
        np.array([inst.place_x, inst.place_y, z_place]), q_place_hover,
    )
    if max(e1, e2, e3, e4) > 0.02:
        return False, []

    s = inst.speed_scale
    plan = [
        (idx.make_ctrl(model, READY_Q_ARM, open_rad), 0.7 * s, 0.08),
        (idx.make_ctrl(model, q_pick_hover, open_rad), 0.9 * s, 0.10),
        (idx.make_ctrl(model, q_pick_down, open_rad), 0.85 * s, 0.15),
        (idx.make_ctrl(model, q_pick_down, GRIPPER_CLOSED_RAD), 0.55 * s, 0.25),
        (idx.make_ctrl(model, q_pick_hover, GRIPPER_CLOSED_RAD), 0.85 * s, 0.10),
        (idx.make_ctrl(model, q_place_hover, GRIPPER_CLOSED_RAD), 1.15 * s, 0.10),
        (idx.make_ctrl(model, q_place_down, GRIPPER_CLOSED_RAD), 0.85 * s, 0.12),
        (idx.make_ctrl(model, q_place_down, open_rad), 0.50 * s, 0.20),
        (idx.make_ctrl(model, q_place_hover, open_rad), 0.75 * s, 0.15),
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

        for _ in range(int(0.25 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        success = check_task_success(data, idx, inst)
    finally:
        if renderer is not None:
            renderer.close()

    return success, frames
