"""1:1 Real-Desk Mini-LIBERO MuJoCo environment for SO-101 Sim-to-Real.

Replicates the user's physical workbench geometry:
  - Light wood tabletop (z = 0.0)
  - Matte black desk mat on the -Y side (left side in overhead camera)
  - Shallow kraft cardboard box (12.5 x 7.4 x 3.6 cm) resting on the right half
    of the black mat, with 3 side-by-side slots along X
  - 3 x 28 mm colored cubes (yellow, green, red) on the +Y wood desk
  - Bundled robotstudio_so101/so101.xml (with so101_wrist_cam)

Supports 4 language-conditioned tasks, seeded Domain Randomization (visual +
physics + pose), a closed-loop scripted IK expert, objective physical success
checkers, and exact LeRobot v3.0 joint unit conversion (deg + gripper %).
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
from typing import Any

import mujoco
import numpy as np

SO101_XML = pathlib.Path(
    os.path.expanduser(os.environ.get(
        'SO101_MJCF_PATH',
        str(pathlib.Path(__file__).resolve().parents[1]
            / 'assets/mujoco/robotstudio_so101/so101.xml'),
    ))
)

ROBOT_PREFIX = 'so101_'
ARM_JOINTS = tuple(
    f'{ROBOT_PREFIX}{j}'
    for j in (
        'shoulder_pan',
        'shoulder_lift',
        'elbow_flex',
        'wrist_flex',
        'wrist_roll',
    )
)
GRIPPER_JOINT = f'{ROBOT_PREFIX}gripper'
EE_SITE_NAME = f'{ROBOT_PREFIX}gripperframe'

# SO-101 MJCF gripper ctrlrange: [-0.17453, +1.74533] rad.
GRIPPER_MIN_RAD = -0.17453
GRIPPER_MAX_RAD = 1.74533
GRIPPER_OPEN_RAD = 1.05
GRIPPER_BOX_RELEASE_RAD = 0.50  # Clears 7.4 cm kraft box walls cleanly.
GRIPPER_STACK_RELEASE_RAD = 0.58  # Gentle release atop another 28 mm cube.
GRIPPER_CLOSED_RAD = -0.08

PARK_Q_ARM = np.array([0.0, -1.25, 1.35, 0.55, 0.0], dtype=np.float64)
READY_Q_ARM = np.array([0.0, -0.45, 0.65, 0.95, 0.0], dtype=np.float64)

# 1:1 physical desk layout (robot faces +X; -Y is left in overhead view).
CUBE_HALF = 0.014  # 28 mm cube.
MAT_DEFAULT_XY = (0.215, -0.125)
MAT_HALF_X = 0.090
MAT_HALF_Y = 0.110
MAT_THICKNESS = 0.002
MAT_DROP_OFFSET_XY = (0.0, -0.042)  # Open black mat strip left of kraft box.

# Real shallow kraft cardboard box (12.5 cm long along X, 7.4 cm wide along Y).
BOX_DEFAULT_XY = (0.205, -0.085)
BOX_INNER_X = 0.125
BOX_INNER_Y = 0.074
BOX_WALL_H = 0.036
BOX_WALL_T = 0.004
BOX_FLOOR_T = 0.003
# 3 side-by-side slots along X (jaws open along +-Y at jaw_yaw_rad=0.0).
BOX_SLOT_OFFSETS_XY = (
    (-0.039, 0.0),
    (0.000, 0.0),
    (+0.039, 0.0),
)

BLOCK_COLORS: dict[str, tuple[float, float, float, float]] = {
    'yellow': (0.95, 0.78, 0.12, 1.0),
    'green': (0.18, 0.68, 0.34, 1.0),
    'red': (0.86, 0.20, 0.18, 1.0),
}
DEFAULT_BLOCK_XY: dict[str, tuple[float, float]] = {
    'red': (0.185, 0.028),
    'green': (0.232, 0.075),
    'yellow': (0.188, 0.122),
}

# Language-conditioned Mini-LIBERO task registry.
TASKS: dict[str, dict[str, Any]] = {
    'stack_red_on_green': {
        'label': 'Stack Red Cube on Green Cube',
        'instruction': 'Stack the red cube on top of the green cube',
        'kind': 'stack',
        'src': 'red',
        'dst': 'green',
    },
    'cube_to_box': {
        'label': 'Put Yellow Cube into Kraft Box',
        'instruction': 'Put the yellow cube into the cardboard box',
        'kind': 'to_box',
        'src': 'yellow',
        'slot_idx': 1,
    },
    'cube_to_mat': {
        'label': 'Move Green Cube onto Black Mat',
        'instruction': 'Move the green cube onto the black mat',
        'kind': 'to_mat',
        'src': 'green',
    },
    'sequence_to_box': {
        'label': 'Sequence Y->G->R into Kraft Box',
        'instruction': 'Put yellow, green, and red cubes into the box in order',
        'kind': 'sequence',
        'order': ('yellow', 'green', 'red'),
    },
}
TASK_IDS = tuple(TASKS.keys())


@dataclasses.dataclass(frozen=True)
class TwinConfig:
  """Parameters for building the 1:1 real-desk Mini-LIBERO scene."""

  task_id: str = 'stack_red_on_green'
  order: tuple[str, ...] = ('yellow', 'green', 'red')
  box_x: float = BOX_DEFAULT_XY[0]
  box_y: float = BOX_DEFAULT_XY[1]
  mat_x: float = MAT_DEFAULT_XY[0]
  mat_y: float = MAT_DEFAULT_XY[1]
  top_cam_tilt_deg: float = 0.0
  domain_rand: bool = False
  seed: int = 0


def _camera_xyaxes(pos: np.ndarray, target: np.ndarray) -> list[float]:
  """Computes MuJoCo camera xyaxes looking from pos toward target."""
  forward = np.asarray(target, dtype=np.float64) - np.asarray(
      pos, dtype=np.float64
  )
  forward /= max(float(np.linalg.norm(forward)), 1e-9)
  up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  if abs(float(np.dot(forward, up_hint))) > 0.98:
    # Align overhead image top (+Y_cam) toward -X so robot base is at top-right,
    # black mat + box on left (-Y), cubes on right (+Y) — matching real desk!
    up_hint = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
  right = np.cross(forward, up_hint)
  right /= max(float(np.linalg.norm(right)), 1e-9)
  up = np.cross(right, forward)
  up /= max(float(np.linalg.norm(up)), 1e-9)
  return [*right.tolist(), *up.tolist()]


def sample_block_poses(
    seed: int, randomize: bool = True
) -> dict[str, tuple[float, float, float]]:
  """Returns non-overlapping (x, y, yaw_rad) for red, green, yellow on +Y wood."""
  if not randomize and seed == 0:
    return {c: (xy[0], xy[1], 0.0) for c, xy in DEFAULT_BLOCK_XY.items()}
  rng = np.random.default_rng(seed if seed > 0 else 101)
  chosen: list[tuple[float, float, float]] = []
  colors = ('red', 'green', 'yellow')
  for _ in colors:
    placed = None
    for _ in range(500):
      x = float(rng.uniform(0.175, 0.248))
      y = float(rng.uniform(0.022, 0.130))
      if all(math.hypot(x - px, y - py) >= 0.064 for px, py, _ in chosen):
        yaw = float(rng.uniform(-math.radians(28.0), math.radians(28.0)))
        placed = (x, y, yaw)
        break
    if placed is None:
      return {c: (xy[0], xy[1], 0.0) for c, xy in DEFAULT_BLOCK_XY.items()}
    chosen.append(placed)
  return {c: pose for c, pose in zip(colors, chosen)}


def _body_yaw_rad(data: mujoco.MjData, body_id: int) -> float:
  """Extracts cube horizontal yaw folded into [-pi/4, pi/4]."""
  r = data.xmat[body_id].reshape(3, 3)
  yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
  half_pi = 0.5 * math.pi
  return ((yaw + 0.25 * math.pi) % half_pi) - 0.25 * math.pi


def _jitter_rgb(
    rgb: tuple[float, float, float] | list[float],
    rng: np.random.Generator,
    scale: float = 0.08,
) -> list[float]:
  arr = np.asarray(rgb[:3], dtype=np.float64)
  arr = np.clip(arr * rng.uniform(1.0 - scale, 1.0 + scale, size=3), 0.02, 0.98)
  return arr.tolist()


def build_mini_libero_spec(cfg: TwinConfig) -> mujoco.MjSpec:
  """Builds the 1:1 real-desk Mini-LIBERO MjSpec with optional Domain Randomization."""
  if not SO101_XML.is_file():
    raise FileNotFoundError(
        f'SO-101 model not found at {SO101_XML}. The bundled model is at '
        'assets/mujoco/robotstudio_so101/so101.xml; set SO101_MJCF_PATH to override.'
    )

  dr = cfg.domain_rand
  rng = np.random.default_rng(cfg.seed * 7919 + 17)

  spec = mujoco.MjSpec()
  spec.modelname = 'so101_real_desk_mini_libero'
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0

  amb = float(rng.uniform(0.28, 0.45)) if dr else 0.35
  diff = float(rng.uniform(0.55, 0.85)) if dr else 0.65
  spec.visual.headlight.diffuse = [diff, diff, diff]
  spec.visual.headlight.ambient = [amb, amb, amb]
  spec.visual.headlight.specular = [0.05, 0.05, 0.05]
  spec.visual.global_.azimuth = 140
  spec.visual.global_.elevation = -28

  spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.85, 0.88, 0.92],
      rgb2=[0.55, 0.60, 0.68],
      width=256,
      height=1024,
  )
  wood_rgb1 = _jitter_rgb([0.74, 0.62, 0.46], rng, 0.12) if dr else [0.74, 0.62, 0.46]
  wood_rgb2 = _jitter_rgb([0.70, 0.58, 0.42], rng, 0.12) if dr else [0.70, 0.58, 0.42]
  spec.add_texture(
      name='wood_tex',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
      rgb1=wood_rgb1,
      rgb2=wood_rgb2,
      width=64,
      height=64,
  )
  wood_mat = spec.add_material(
      name='wood_desk', reflectance=0.04, shininess=0.1, specular=0.05
  )
  wood_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'wood_tex'

  world = spec.worldbody
  led_pos = (
      [
          0.22 + float(rng.uniform(-0.12, 0.12)),
          float(rng.uniform(-0.12, 0.12)),
          1.3,
      ]
      if dr
      else [0.22, 0.0, 1.3]
  )
  led_diff = float(rng.uniform(0.65, 1.00)) if dr else 0.80
  world.add_light(
      name='overhead_led',
      pos=led_pos,
      dir=[0.0, 0.0, -1.0],
      diffuse=[led_diff, led_diff, led_diff],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )

  # Wood tabletop with top surface at z = 0.0.
  world.add_geom(
      name='table_top',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.20, 0.0, -0.02],
      size=[0.42, 0.45, 0.02],
      material='wood_desk',
      condim=4,
      friction=[0.85, 0.01, 0.001],
      solref=[0.005, 1.0],
  )

  # Matte black desk mat on -Y side (left side in overhead camera).
  mat_rgb = _jitter_rgb([0.11, 0.11, 0.13], rng, 0.20) if dr else [0.11, 0.11, 0.13]
  world.add_geom(
      name='black_mat',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cfg.mat_x, cfg.mat_y, MAT_THICKNESS * 0.5],
      size=[MAT_HALF_X, MAT_HALF_Y, MAT_THICKNESS * 0.5],
      rgba=[*mat_rgb, 1.0],
      condim=4,
      friction=[1.0, 0.01, 0.001],
      solref=[0.005, 1.0],
  )

  # Real shallow kraft cardboard box (12.5 x 7.4 x 3.6 cm) resting on black mat.
  bx, by = float(cfg.box_x), float(cfg.box_y)
  hx, hy = BOX_INNER_X * 0.5, BOX_INNER_Y * 0.5
  wt, ft, wh = BOX_WALL_T, BOX_FLOOR_T, BOX_WALL_H
  z_base = MAT_THICKNESS
  kraft_wall = _jitter_rgb([0.66, 0.52, 0.36], rng, 0.08) if dr else [0.66, 0.52, 0.36]
  kraft_floor = _jitter_rgb([0.56, 0.43, 0.29], rng, 0.08) if dr else [0.56, 0.43, 0.29]

  world.add_geom(
      name='box_floor',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[bx, by, z_base + ft * 0.5],
      size=[hx + wt, hy + wt, ft * 0.5],
      rgba=[*kraft_floor, 1.0],
      condim=4,
      friction=[1.1, 0.01, 0.001],
      solref=[0.005, 1.0],
  )
  z_wall = z_base + ft + wh * 0.5
  for wname, wpos, wsize in (
      ('box_wall_nx', [bx - hx - wt * 0.5, by, z_wall], [wt * 0.5, hy + wt, wh * 0.5]),
      ('box_wall_px', [bx + hx + wt * 0.5, by, z_wall], [wt * 0.5, hy + wt, wh * 0.5]),
      ('box_wall_ny', [bx, by - hy - wt * 0.5, z_wall], [hx, wt * 0.5, wh * 0.5]),
      ('box_wall_py', [bx, by + hy + wt * 0.5, z_wall], [hx, wt * 0.5, wh * 0.5]),
  ):
    world.add_geom(
        name=wname,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=wpos,
        size=wsize,
        rgba=[*kraft_wall, 1.0],
        condim=4,
        friction=[0.6, 0.01, 0.001],
        solref=[0.005, 1.0],
    )

  # Attach official SO-101 robot arm (includes built-in so101_wrist_cam).
  robot_spec = mujoco.MjSpec.from_file(str(SO101_XML))
  for geom in robot_spec.geoms:
    if geom.contype != 0 or geom.conaffinity != 0:
      geom.condim = 4
      geom.friction = [1.45, 0.02, 0.001]
      geom.solref = [0.005, 1.0]
  robot_frame = world.add_frame(pos=[0.0, 0.0, 0.0])
  spec.attach(robot_spec, frame=robot_frame, prefix=ROBOT_PREFIX)

  # 3 dynamic 28 mm cubes (red, green, yellow) on +Y wood desk.
  poses = sample_block_poses(cfg.seed, randomize=(dr or cfg.seed > 0))
  for color in ('yellow', 'green', 'red'):
    cx, cy, yaw = poses[color]
    quat = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    cube_rgb = _jitter_rgb(BLOCK_COLORS[color][:3], rng, 0.08) if dr else list(BLOCK_COLORS[color][:3])
    cube_mass = float(rng.uniform(0.015, 0.023)) if dr else 0.018
    cube_fric = float(rng.uniform(1.2, 1.65)) if dr else 1.45
    body = world.add_body(
        name=f'cube_{color}',
        pos=[cx, cy, CUBE_HALF + 0.001],
        quat=quat,
    )
    body.add_freejoint(name=f'cube_{color}_free')
    body.add_geom(
        name=f'cube_{color}_geom',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
        rgba=[*cube_rgb, 1.0],
        mass=cube_mass,
        condim=4,
        friction=[cube_fric, 0.02, 0.001],
        solref=[0.005, 1.0],
    )

  # Cameras (with slight pose jitter when domain_rand=True for Sim-to-Real).
  cam_jit = rng.uniform(-0.008, 0.008, size=3) if dr else np.zeros(3)
  tilt_rad = math.radians(float(np.clip(cfg.top_cam_tilt_deg, 0.0, 55.0)))
  cam_dist = 0.56
  look_at = np.array([0.20, -0.02, 0.02], dtype=np.float64)
  top_pos = np.array(
      [
          look_at[0] + cam_dist * math.sin(tilt_rad),
          look_at[1] - 0.12 * math.sin(tilt_rad),
          look_at[2] + cam_dist * math.cos(tilt_rad),
      ],
      dtype=np.float64,
  ) + cam_jit
  world.add_camera(
      name='top_adjustable',
      pos=top_pos.tolist(),
      xyaxes=_camera_xyaxes(top_pos, look_at),
      fovy=52,
  )
  cam90_pos = np.array([0.20, -0.02, 0.55], dtype=np.float64) + cam_jit
  world.add_camera(
      name='top_90deg_current',
      pos=cam90_pos.tolist(),
      xyaxes=_camera_xyaxes(cam90_pos, np.array([0.20, -0.02, 0.0])),
      fovy=52,
  )
  cam45_pos = np.array([0.52, -0.18, 0.36], dtype=np.float64) + cam_jit
  world.add_camera(
      name='top_45deg_recommended',
      pos=cam45_pos.tolist(),
      xyaxes=_camera_xyaxes(cam45_pos, np.array([0.20, -0.02, 0.03])),
      fovy=50,
  )

  return spec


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
    approach_dir: tuple[float, float, float] = (0.0, 0.0, -1.0),
    jaw_yaw_rad: float | None = 0.0,
    max_iters: int = 180,
    damping: float = 2.5e-2,
) -> tuple[np.ndarray, float]:
  """Damped least-squares 5-DOF site IK for SO-101 gripperframe (+X approach)."""
  ik_data = mujoco.MjData(model)
  pos_des = np.asarray(pos_world, dtype=np.float64)[:3]
  ax_ee = np.array([1.0, 0.0, 0.0], dtype=np.float64)
  a_des = np.asarray(approach_dir, dtype=np.float64)
  a_des /= float(np.linalg.norm(a_des))

  seed0 = np.asarray(q_seed, dtype=np.float64).copy()
  pan_hint = float(np.arctan2(pos_des[1], max(pos_des[0], 0.05)))
  pan_seed = np.clip(-pan_hint, q_min[0], q_max[0])
  heuristic = np.array([pan_seed, 0.2, 0.35, 1.0, 0.0], dtype=np.float64)
  seeds = [
      seed0,
      heuristic,
      np.array([pan_seed, 0.45, 0.15, 0.95, 0.0], dtype=np.float64),
      np.array([pan_seed, -0.1, 0.7, 0.9, 0.0], dtype=np.float64),
      np.array([pan_seed, 0.45, -0.25, -0.1, 0.0], dtype=np.float64),
      np.array([pan_seed, 0.15, 0.35, -0.4, 0.0], dtype=np.float64),
  ]

  jacp = np.zeros((3, model.nv), dtype=np.float64)
  jacr = np.zeros((3, model.nv), dtype=np.float64)
  eye_5 = np.eye(len(dof_indices), dtype=np.float64)
  best_q = seed0.copy()
  best_err = float('inf')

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
      if jaw_yaw_rad is not None:
        yd = np.array(
            [math.cos(jaw_yaw_rad), math.sin(jaw_yaw_rad), 0.0],
            dtype=np.float64,
        )
        yd -= float(np.dot(yd, a_des)) * a_des
        n_yd = float(np.linalg.norm(yd))
        if n_yd > 1e-6:
          yd /= n_yd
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


@dataclasses.dataclass
class ModelIndices:
  """Cached MuJoCo indices for fast stepping, IK, and LeRobot conversion."""

  arm_qpos_ids: list[int]
  arm_dof_ids: list[int]
  arm_act_ids: list[int]
  grip_act_id: int
  grip_qpos_id: int
  ee_site_id: int
  block_body_ids: dict[str, int]
  arm_q_min: np.ndarray
  arm_q_max: np.ndarray

  @classmethod
  def from_model(cls, model: mujoco.MjModel) -> 'ModelIndices':
    arm_qpos_ids = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in ARM_JOINTS
    ]
    arm_dof_ids = [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        for j in ARM_JOINTS
    ]
    arm_act_ids = [
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j))
        for j in ARM_JOINTS
    ]
    grip_act_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_JOINT)
    )
    grip_qpos_id = int(
        model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT)
        ]
    )
    ee_site_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
    )
    block_body_ids = {}
    for c in ('yellow', 'green', 'red'):
      bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'cube_{c}'))
      if bid >= 0:
        block_body_ids[c] = bid
    arm_q_min = np.array(
        [
            model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)][0]
            for j in ARM_JOINTS
        ],
        dtype=np.float64,
    )
    arm_q_max = np.array(
        [
            model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)][1]
            for j in ARM_JOINTS
        ],
        dtype=np.float64,
    )
    return cls(
        arm_qpos_ids=arm_qpos_ids,
        arm_dof_ids=arm_dof_ids,
        arm_act_ids=arm_act_ids,
        grip_act_id=grip_act_id,
        grip_qpos_id=grip_qpos_id,
        ee_site_id=ee_site_id,
        block_body_ids=block_body_ids,
        arm_q_min=arm_q_min,
        arm_q_max=arm_q_max,
    )


def qpos_to_lerobot_state(data: mujoco.MjData, ids: ModelIndices) -> np.ndarray:
  """Converts MuJoCo qpos -> 6D LeRobot SO-101 state (5 body deg + gripper 0..100%)."""
  body_deg = [math.degrees(float(data.qpos[i])) for i in ids.arm_qpos_ids]
  g_rad = float(data.qpos[ids.grip_qpos_id])
  g_pct = 100.0 * (g_rad - GRIPPER_MIN_RAD) / (GRIPPER_MAX_RAD - GRIPPER_MIN_RAD)
  g_pct = float(np.clip(g_pct, 0.0, 100.0))
  return np.array([*body_deg, g_pct], dtype=np.float32)


def ctrl_to_lerobot_action(ctrl: np.ndarray, ids: ModelIndices) -> np.ndarray:
  """Converts MuJoCo ctrl -> 6D LeRobot SO-101 action (5 body deg + gripper 0..100%)."""
  body_deg = [math.degrees(float(ctrl[a])) for a in ids.arm_act_ids]
  g_rad = float(ctrl[ids.grip_act_id])
  g_pct = 100.0 * (g_rad - GRIPPER_MIN_RAD) / (GRIPPER_MAX_RAD - GRIPPER_MIN_RAD)
  g_pct = float(np.clip(g_pct, 0.0, 100.0))
  return np.array([*body_deg, g_pct], dtype=np.float32)


def lerobot_action_to_ctrl(
    action_6d: np.ndarray, model: mujoco.MjModel, ids: ModelIndices
) -> np.ndarray:
  """Converts 6D LeRobot action (deg + gripper %) -> MuJoCo ctrl vector."""
  ctrl = np.zeros(model.nu, dtype=np.float64)
  for aid, deg, lo, hi in zip(
      ids.arm_act_ids, action_6d[:5], ids.arm_q_min, ids.arm_q_max
  ):
    ctrl[aid] = float(np.clip(math.radians(float(deg)), lo, hi))
  g_frac = float(np.clip(float(action_6d[5]) / 100.0, 0.0, 1.0))
  ctrl[ids.grip_act_id] = GRIPPER_MIN_RAD + g_frac * (
      GRIPPER_MAX_RAD - GRIPPER_MIN_RAD
  )
  return ctrl


def set_park_pose(
    model: mujoco.MjModel, data: mujoco.MjData, ids: ModelIndices
) -> np.ndarray:
  """Resets simulation data and sets arm cleanly to park pose."""
  mujoco.mj_resetData(model, data)
  for idx, qval in zip(ids.arm_qpos_ids, PARK_Q_ARM):
    data.qpos[idx] = float(qval)
  data.qpos[ids.grip_qpos_id] = 0.05
  ctrl = np.zeros(model.nu, dtype=np.float64)
  for aid, qval in zip(ids.arm_act_ids, PARK_Q_ARM):
    ctrl[aid] = float(qval)
  ctrl[ids.grip_act_id] = 0.05
  data.ctrl[:] = ctrl
  mujoco.mj_forward(model, data)
  return ctrl


def is_block_in_box(
    data: mujoco.MjData, ids: ModelIndices, color: str, cfg: TwinConfig
) -> bool:
  """Checks whether `color` cube is physically settled inside the kraft box."""
  bid = ids.block_body_ids.get(color)
  if bid is None:
    return False
  p = data.xpos[bid]
  in_x = abs(float(p[0]) - cfg.box_x) <= (BOX_INNER_X * 0.5 - 0.003)
  in_y = abs(float(p[1]) - cfg.box_y) <= (BOX_INNER_Y * 0.5 - 0.003)
  floor_z = MAT_THICKNESS + BOX_FLOOR_T
  in_z = (floor_z + 0.005) <= float(p[2]) <= (floor_z + BOX_WALL_H + 0.015)
  return bool(in_x and in_y and in_z)


def is_block_on_open_mat(
    data: mujoco.MjData, ids: ModelIndices, color: str, cfg: TwinConfig
) -> bool:
  """Checks whether `color` cube is settled on the black mat outside the box."""
  bid = ids.block_body_ids.get(color)
  if bid is None:
    return False
  p = data.xpos[bid]
  in_mat_x = abs(float(p[0]) - cfg.mat_x) <= MAT_HALF_X
  in_mat_y = abs(float(p[1]) - cfg.mat_y) <= MAT_HALF_Y
  in_box_x = abs(float(p[0]) - cfg.box_x) <= (BOX_INNER_X * 0.5 + BOX_WALL_T)
  in_box_y = abs(float(p[1]) - cfg.box_y) <= (BOX_INNER_Y * 0.5 + BOX_WALL_T)
  settled_z = (MAT_THICKNESS + 0.006) <= float(p[2]) <= (MAT_THICKNESS + 0.024)
  return bool(in_mat_x and in_mat_y and not (in_box_x and in_box_y) and settled_z)


def is_block_stacked(
    data: mujoco.MjData, ids: ModelIndices, src: str, dst: str
) -> bool:
  """Checks whether `src` cube is stably stacked on top of `dst` cube."""
  b_src = ids.block_body_ids.get(src)
  b_dst = ids.block_body_ids.get(dst)
  if b_src is None or b_dst is None:
    return False
  ps = data.xpos[b_src]
  pd = data.xpos[b_dst]
  xy_dist = math.hypot(float(ps[0] - pd[0]), float(ps[1] - pd[1]))
  dz = float(ps[2] - pd[2])
  dst_on_table = 0.008 <= float(pd[2]) <= 0.024
  return bool(xy_dist <= 0.018 and 0.022 <= dz <= 0.034 and dst_on_table)


def check_task_success(
    data: mujoco.MjData, ids: ModelIndices, cfg: TwinConfig
) -> bool:
  """Evaluates objective physical completion for the active Mini-LIBERO task."""
  spec = TASKS[cfg.task_id]
  kind = spec['kind']
  if kind == 'stack':
    return is_block_stacked(data, ids, spec['src'], spec['dst'])
  if kind == 'to_box':
    return is_block_in_box(data, ids, spec['src'], cfg)
  if kind == 'to_mat':
    return is_block_on_open_mat(data, ids, spec['src'], cfg)
  if kind == 'sequence':
    order = cfg.order or spec['order']
    return all(is_block_in_box(data, ids, c, cfg) for c in order)
  return False


class MiniLiberoExpert:
  """Closed-loop multi-task IK expert controller shared by Studio & headless collection."""

  def __init__(
      self, model: mujoco.MjModel, ids: ModelIndices, cfg: TwinConfig
  ) -> None:
    self.model = model
    self.ids = ids
    self.cfg = cfg

    self.phase = 'IDLE'
    self.status_msg = 'Ready.'
    self.done = False
    self.success = False
    self.step_idx = 0
    self.total_steps = 1
    self._queue: list[str] = []
    self._retry = 0
    self._parking_final = False

    self._plan: list[tuple[str, np.ndarray, float, float]] | None = None
    self._seg_idx = 0
    self._seg_start_t = 0.0
    self._seg_start_ctrl: np.ndarray | None = None
    self._hold_ctrl: np.ndarray | None = None

  def _ctrl_vec(self, q_arm: np.ndarray, grip_rad: float) -> np.ndarray:
    ctrl = np.zeros(self.model.nu, dtype=np.float64)
    for aid, qv in zip(self.ids.arm_act_ids, q_arm):
      ctrl[aid] = float(qv)
    ctrl[self.ids.grip_act_id] = float(grip_rad)
    return ctrl

  def start(self, data: mujoco.MjData) -> None:
    spec = TASKS[self.cfg.task_id]
    self.done = False
    self.success = False
    self._retry = 0
    self._parking_final = False
    self.step_idx = 0

    if spec['kind'] == 'sequence':
      self._queue = list(self.cfg.order or spec['order'])
    else:
      self._queue = [spec['src']]
    self.total_steps = len(self._queue)
    self._plan_current_step(data)

  def _target_for_current_step(
      self, data: mujoco.MjData
  ) -> tuple[np.ndarray, float, float, float, float]:
    """Returns (place_xy, z_hover, z_place, place_yaw_rad, release_rad)."""
    spec = TASKS[self.cfg.task_id]
    kind = spec['kind']
    box_floor_z = MAT_THICKNESS + BOX_FLOOR_T

    if kind == 'stack':
      dst_pos = data.xpos[self.ids.block_body_ids[spec['dst']]].copy()
      dst_yaw = _body_yaw_rad(data, self.ids.block_body_ids[spec['dst']])
      # Release gently right on top of the 28 mm destination cube.
      return (
          np.array([dst_pos[0], dst_pos[1]], dtype=np.float64),
          0.095,
          2.0 * CUBE_HALF + 0.017,  # ~0.045 m (leaves ~3 mm drop onto top face)
          dst_yaw,
          GRIPPER_STACK_RELEASE_RAD,
      )
    if kind == 'to_box':
      dx, dy = BOX_SLOT_OFFSETS_XY[int(spec.get('slot_idx', 1))]
      return (
          np.array([self.cfg.box_x + dx, self.cfg.box_y + dy], dtype=np.float64),
          0.092,
          box_floor_z + 0.020,
          0.0,  # Jaws open along +-Y (perpendicular to X-aligned box slots).
          GRIPPER_BOX_RELEASE_RAD,
      )
    if kind == 'to_mat':
      mx = self.cfg.mat_x + MAT_DROP_OFFSET_XY[0]
      my = self.cfg.mat_y + MAT_DROP_OFFSET_XY[1]
      return (
          np.array([mx, my], dtype=np.float64),
          0.092,
          MAT_THICKNESS + 0.020,
          0.0,
          GRIPPER_OPEN_RAD,
      )
    # sequence_to_box
    dx, dy = BOX_SLOT_OFFSETS_XY[self.step_idx % len(BOX_SLOT_OFFSETS_XY)]
    return (
        np.array([self.cfg.box_x + dx, self.cfg.box_y + dy], dtype=np.float64),
        0.092,
        box_floor_z + 0.020,
        0.0,
        GRIPPER_BOX_RELEASE_RAD,
    )

  def _plan_current_step(self, data: mujoco.MjData) -> None:
    color = self._queue[self.step_idx]
    bid = self.ids.block_body_ids[color]
    obj_pos = data.xpos[bid].copy()
    obj_yaw = _body_yaw_rad(data, bid)

    place_xy, z_box_hover, z_place, place_yaw, release_rad = (
        self._target_for_current_step(data)
    )
    z_pick_hover = 0.092
    z_grasp = 0.013

    q_pick_hover, e1 = solve_so101_ik(
        self.model, self.ids.ee_site_id, self.ids.arm_qpos_ids, self.ids.arm_dof_ids,
        self.ids.arm_q_min, self.ids.arm_q_max,
        np.array([obj_pos[0], obj_pos[1], z_pick_hover]),
        READY_Q_ARM, jaw_yaw_rad=obj_yaw,
    )
    q_pick_down, e2 = solve_so101_ik(
        self.model, self.ids.ee_site_id, self.ids.arm_qpos_ids, self.ids.arm_dof_ids,
        self.ids.arm_q_min, self.ids.arm_q_max,
        np.array([obj_pos[0], obj_pos[1], z_grasp]),
        q_pick_hover, jaw_yaw_rad=obj_yaw,
    )
    q_place_hover, e3 = solve_so101_ik(
        self.model, self.ids.ee_site_id, self.ids.arm_qpos_ids, self.ids.arm_dof_ids,
        self.ids.arm_q_min, self.ids.arm_q_max,
        np.array([place_xy[0], place_xy[1], z_box_hover]),
        q_pick_hover, jaw_yaw_rad=place_yaw,
    )
    q_place_down, e4 = solve_so101_ik(
        self.model, self.ids.ee_site_id, self.ids.arm_qpos_ids, self.ids.arm_dof_ids,
        self.ids.arm_q_min, self.ids.arm_q_max,
        np.array([place_xy[0], place_xy[1], z_place]),
        q_place_hover, jaw_yaw_rad=place_yaw,
    )
    max_err = max(e1, e2, e3, e4)
    if max_err > 0.022:
      self.phase = 'IK_FAIL'
      self.done = True
      self.success = False
      self._plan = None
      self.status_msg = f'[{color.upper()}] Unreachable target (IK {max_err*1000:.1f} mm).'
      return

    tag = f'[{self.step_idx + 1}/{self.total_steps} {color.upper()}]'
    segs: list[tuple[str, np.ndarray, float, float]] = []
    if self.step_idx == 0 and self._retry == 0:
      segs.append(
          (f'{tag} OPEN_READY', self._ctrl_vec(READY_Q_ARM, GRIPPER_OPEN_RAD), 0.75, 0.08)
      )
    descend_s = 1.15 if TASKS[self.cfg.task_id]['kind'] == 'stack' else 0.90
    segs.extend([
        (f'{tag} HOVER_PICK', self._ctrl_vec(q_pick_hover, GRIPPER_OPEN_RAD), 0.95, 0.12),
        (f'{tag} DESCEND_PICK', self._ctrl_vec(q_pick_down, GRIPPER_OPEN_RAD), 0.85, 0.15),
        (f'{tag} CLOSE_GRIP', self._ctrl_vec(q_pick_down, GRIPPER_CLOSED_RAD), 0.60, 0.28),
        (f'{tag} LIFT', self._ctrl_vec(q_pick_hover, GRIPPER_CLOSED_RAD), 0.85, 0.12),
        (f'{tag} TRANSIT', self._ctrl_vec(q_place_hover, GRIPPER_CLOSED_RAD), 1.20, 0.15),
        (f'{tag} DESCEND_PLACE', self._ctrl_vec(q_place_down, GRIPPER_CLOSED_RAD), descend_s, 0.18),
        (f'{tag} RELEASE', self._ctrl_vec(q_place_down, release_rad), 0.55, 0.25),
        (f'{tag} RETREAT', self._ctrl_vec(q_place_hover, release_rad), 0.85, 0.12),
    ])

    self._plan = segs
    self._seg_idx = 0
    self._seg_start_t = float(data.time)
    self._seg_start_ctrl = data.ctrl.copy()
    self.phase = segs[0][0]
    self.status_msg = (
        f'{TASKS[self.cfg.task_id]["instruction"]} '
        f'(step {self.step_idx + 1}/{self.total_steps}, IK {max_err*1000:.1f} mm)'
    )

  def _current_step_ok(self, data: mujoco.MjData) -> bool:
    spec = TASKS[self.cfg.task_id]
    if spec['kind'] == 'sequence':
      return is_block_in_box(data, self.ids, self._queue[self.step_idx], self.cfg)
    return check_task_success(data, self.ids, self.cfg)

  def step_ctrl(self, data: mujoco.MjData) -> np.ndarray:
    """Computes control vector for current simulation time and advances state machine."""
    if self._plan is not None and self._seg_idx < len(self._plan):
      name, target_ctrl, move_s, hold_s = self._plan[self._seg_idx]
      self.phase = name
      elapsed = float(data.time) - self._seg_start_t
      if elapsed <= move_s:
        u = max(0.0, min(1.0, elapsed / max(move_s, 1e-4)))
        ease = 0.5 * (1.0 - math.cos(math.pi * u))
        ctrl = self._seg_start_ctrl + ease * (target_ctrl - self._seg_start_ctrl)
      else:
        ctrl = target_ctrl
      self._hold_ctrl = ctrl.copy()

      if elapsed >= move_s + hold_s:
        self._seg_idx += 1
        self._seg_start_t = float(data.time)
        self._seg_start_ctrl = target_ctrl.copy()
        if self._seg_idx >= len(self._plan):
          self._on_step_finished(data)
      return ctrl

    if self._hold_ctrl is not None:
      return self._hold_ctrl.copy()
    return data.ctrl.copy()

  def _on_step_finished(self, data: mujoco.MjData) -> None:
    if self._parking_final:
      self._plan = None
      self._parking_final = False
      self.done = True
      self.success = check_task_success(data, self.ids, self.cfg)
      self.phase = 'SUCCESS' if self.success else 'FAILED'
      self.status_msg = (
          f'SUCCESS: {TASKS[self.cfg.task_id]["instruction"]}'
          if self.success
          else f'Finished without full success ({self.cfg.task_id}).'
      )
      return

    if self._current_step_ok(data):
      self.step_idx += 1
      self._retry = 0
      if self.step_idx < len(self._queue):
        self._plan_current_step(data)
      else:
        self._start_final_park(data, 'Task complete — parking arm...')
    elif self._retry < 1:
      self._retry += 1
      self.status_msg = f'Retrying {self._queue[self.step_idx]}...'
      self._plan_current_step(data)
    else:
      self._start_final_park(data, 'Retries exhausted — parking arm.')

  def _start_final_park(self, data: mujoco.MjData, msg: str) -> None:
    self._parking_final = True
    self._plan = [('PARK', self._ctrl_vec(PARK_Q_ARM, 0.05), 1.1, 0.35)]
    self._seg_idx = 0
    self._seg_start_t = float(data.time)
    self._seg_start_ctrl = data.ctrl.copy()
    self.phase = 'PARK'
    self.status_msg = msg
