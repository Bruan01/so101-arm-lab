"""Simulation-side MuJoCo Studio plugin for the SO-101 tabletop workbench.

Builds the SO-101 desk scene procedurally via MjSpec (attaching official
mujoco_menagerie robotstudio_so101/so101.xml) and runs a physically grounded
damped-least-squares IK controller supporting:
  1. 3-color sequential binning (Yellow -> Green -> Red into an open shallow box)
  2. Single green cube -> black mat (and slim cup -> black mat)
"""

from __future__ import annotations

import math
import os
import pathlib

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

SO101_XML = pathlib.Path(
    os.path.expanduser(
        '~/.cache/mujoco_menagerie/robotstudio_so101/so101.xml'
    )
)
SCENE_XML = pathlib.Path(__file__).resolve().parent / 'scene.xml'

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

# SO-101 MJCF gripper actuator range: -0.17453 (closed) .. +1.74533 (open).
GRIPPER_OPEN_RAD = 1.05
GRIPPER_BOX_RELEASE_RAD = 0.58  # Gentle micro-open inside box (clears walls).
GRIPPER_CLOSED_RAD = -0.08
GRIPPER_CUP_OPEN_RAD = 1.55

# Neutral ready / park joint angles (rad) in SO-101 MJCF frame.
PARK_Q_ARM = np.array([0.0, -1.25, 1.35, 0.55, 0.0], dtype=np.float64)
READY_Q_ARM = np.array([0.0, -0.45, 0.65, 0.95, 0.0], dtype=np.float64)

# Single-object black mat geometry.
MAT_HALF_X = 0.09
MAT_HALF_Y = 0.11
MAT_THICKNESS = 0.002

# Open shallow box geometry for 3-color sequential binning (walls < 5 cm).
CUBE_HALF = 0.014  # 28 mm cube.
BOX_INNER_X = 0.108
BOX_INNER_Y = 0.156
BOX_WALL_H = 0.036  # 3.6 cm shallow wall.
BOX_WALL_T = 0.005
BOX_FLOOR_T = 0.004
# 3 side-by-side slots along Y (perpendicular to jaw opening along X).
BOX_SLOT_OFFSETS_XY = (
    (0.0, -0.045),
    (0.0, 0.000),
    (0.0, +0.045),
)

BLOCK_COLORS: dict[str, tuple[float, float, float, float]] = {
    'yellow': (0.95, 0.78, 0.12, 1.0),
    'green': (0.18, 0.68, 0.34, 1.0),
    'red': (0.86, 0.20, 0.18, 1.0),
}
DEFAULT_BLOCK_XY: dict[str, tuple[float, float]] = {
    'yellow': (0.190, -0.115),
    'green': (0.245, -0.065),
    'red': (0.195, -0.020),
}


def _camera_xyaxes(pos: np.ndarray, target: np.ndarray) -> list[float]:
  """Computes MuJoCo camera xyaxes looking from pos toward target (+Z up)."""
  forward = np.asarray(target, dtype=np.float64) - np.asarray(
      pos, dtype=np.float64
  )
  forward /= max(float(np.linalg.norm(forward)), 1e-9)
  up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  if abs(float(np.dot(forward, up_hint))) > 0.98:
    # Overhead view: align image top (+Y_cam) toward -X (matching user desk).
    up_hint = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
  right = np.cross(forward, up_hint)
  right /= max(float(np.linalg.norm(right)), 1e-9)
  up = np.cross(right, forward)
  up /= max(float(np.linalg.norm(up)), 1e-9)
  return [*right.tolist(), *up.tolist()]


def _sample_block_poses(
    seed: int,
) -> dict[str, tuple[float, float, float]]:
  """Returns (x, y, yaw_rad) for yellow, green, and red cubes without overlap."""
  if seed == 0:
    return {
        c: (xy[0], xy[1], 0.0) for c, xy in DEFAULT_BLOCK_XY.items()
    }
  rng = np.random.default_rng(seed)
  chosen: list[tuple[float, float, float]] = []
  colors = ('yellow', 'green', 'red')
  for _ in colors:
    placed = None
    for _ in range(400):
      x = float(rng.uniform(0.180, 0.265))
      y = float(rng.uniform(-0.140, -0.020))
      if all(math.hypot(x - px, y - py) >= 0.066 for px, py, _ in chosen):
        yaw = float(rng.uniform(-math.radians(30.0), math.radians(30.0)))
        placed = (x, y, yaw)
        break
    if placed is None:
      return {c: (xy[0], xy[1], 0.0) for c, xy in DEFAULT_BLOCK_XY.items()}
    chosen.append(placed)
  return {c: pose for c, pose in zip(colors, chosen)}


def _body_yaw_rad(data: mujoco.MjData, body_id: int) -> float:
  """Extracts cube horizontal yaw (folded into [-pi/4, pi/4]) from xmat."""
  r = data.xmat[body_id].reshape(3, 3)
  yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
  # A square cube has 90-degree rotational symmetry.
  half_pi = 0.5 * math.pi
  yaw = ((yaw + 0.25 * math.pi) % half_pi) - 0.25 * math.pi
  return yaw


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
  # SO-101 shoulder_pan axis: +pan rotates toward -Y (right), so negate atan2.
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


class SimPlugin(plugin.SimPlugin):
  """SO-101 tabletop workbench simulation and sequential pick-and-place."""

  # Live scene parameters (controlled from viewer_plugin.py).
  task_mode: str = 'box_sequence'
  order: tuple[str, ...] = ('yellow', 'green', 'red')
  box_x: float = 0.215
  box_y: float = 0.105
  object_kind: str = 'cube'
  cube_x: float = 0.23
  cube_y: float = -0.06
  mat_x: float = 0.21
  mat_y: float = 0.12
  top_cam_tilt_deg: float = 0.0
  seed: int = 0

  # Runtime state (class-level defaults survive hot-reload).
  spec: mujoco.MjSpec | None = None
  reset_requested: bool = False
  phase: str = 'IDLE'
  status_msg: str = (
      'Ready. Click "Run Sequence" to move Yellow -> Green -> Red into box.'
  )
  success: bool = False

  # Multi-block sequential state machine.
  _queue: list[str] | None = None
  _step_idx: int = 0
  _placed_colors: list[str] | None = None
  _retry_count: int = 0
  _parking_final: bool = False

  # Active segment trajectory execution state.
  _plan: list[tuple[str, np.ndarray, float, float]] | None = None
  _seg_idx: int = 0
  _seg_start_t: float = 0.0
  _seg_start_ctrl: np.ndarray | None = None
  _hold_ctrl: np.ndarray | None = None
  _last_telemetry_t: float = -1.0

  # Cached MuJoCo indices refreshed in on_post_model.
  _arm_qpos_ids: list[int] | None = None
  _arm_dof_ids: list[int] | None = None
  _arm_act_ids: list[int] | None = None
  _grip_act_id: int = -1
  _grip_qpos_id: int = -1
  _ee_site_id: int = -1
  _obj_body_id: int = -1
  _block_body_ids: dict[str, int] | None = None
  _arm_q_min: np.ndarray | None = None
  _arm_q_max: np.ndarray | None = None

  def _add_shallow_box(self, world: mujoco.MjsBody) -> None:
    """Adds a 5-geom hollow shallow organizer box (floor + 4 walls)."""
    bx, by = float(self.box_x), float(self.box_y)
    hx = BOX_INNER_X * 0.5
    hy = BOX_INNER_Y * 0.5
    wt = BOX_WALL_T
    ft = BOX_FLOOR_T
    wh = BOX_WALL_H

    wall_rgba = [0.22, 0.27, 0.34, 1.0]
    floor_rgba = [0.14, 0.17, 0.21, 1.0]

    # Box floor (top surface at z = BOX_FLOOR_T).
    world.add_geom(
        name='box_floor',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[bx, by, ft * 0.5],
        size=[hx + wt, hy + wt, ft * 0.5],
        rgba=floor_rgba,
        condim=4,
        friction=[1.1, 0.01, 0.001],
        solref=[0.005, 1.0],
    )
    # Four perimeter walls (extending from z = ft to z = ft + wh).
    z_wall = ft + wh * 0.5
    walls = [
        ('box_wall_nx', [bx - hx - wt * 0.5, by, z_wall], [wt * 0.5, hy + wt, wh * 0.5]),
        ('box_wall_px', [bx + hx + wt * 0.5, by, z_wall], [wt * 0.5, hy + wt, wh * 0.5]),
        ('box_wall_ny', [bx, by - hy - wt * 0.5, z_wall], [hx, wt * 0.5, wh * 0.5]),
        ('box_wall_py', [bx, by + hy + wt * 0.5, z_wall], [hx, wt * 0.5, wh * 0.5]),
    ]
    for name, pos, size in walls:
      world.add_geom(
          name=name,
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=pos,
          size=size,
          rgba=wall_rgba,
          condim=4,
          friction=[0.6, 0.01, 0.001],
          solref=[0.005, 1.0],
      )

    # Subtle non-colliding color-coded slot markers on the box floor.
    for idx, ((dx, dy), color) in enumerate(
        zip(BOX_SLOT_OFFSETS_XY, self.order)
    ):
      c_rgba = BLOCK_COLORS.get(color, (0.7, 0.7, 0.7, 1.0))
      world.add_geom(
          name=f'box_slot_{idx}',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[bx + dx, by + dy, ft + 0.0004],
          size=[0.018, 0.018, 0.0004],
          rgba=[c_rgba[0], c_rgba[1], c_rgba[2], 0.40],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )

  def build_spec(self) -> mujoco.MjSpec:
    """Builds the SO-101 wooden desk + target container + blocks MjSpec."""
    if not SO101_XML.is_file():
      raise FileNotFoundError(
          f'SO-101 model not found at {SO101_XML}. Clone'
          ' google-deepmind/mujoco_menagerie robotstudio_so101 first.'
      )

    spec = mujoco.MjSpec()
    spec.modelname = 'so101_arm_lab_workbench'
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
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
    spec.add_texture(
        name='wood_tex',
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=[0.74, 0.62, 0.46],
        rgb2=[0.70, 0.58, 0.42],
        width=64,
        height=64,
    )
    wood_mat = spec.add_material(
        name='wood_desk', reflectance=0.04, shininess=0.1, specular=0.05
    )
    wood_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'wood_tex'

    world = spec.worldbody
    world.add_light(
        name='overhead_led',
        pos=[0.22, 0.0, 1.3],
        dir=[0.0, 0.0, -1.0],
        diffuse=[0.8, 0.8, 0.8],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )

    # Wood tabletop with top surface exactly at z = 0.0.
    world.add_geom(
        name='table_top',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.20, 0.0, -0.02],
        size=[0.42, 0.45, 0.02],
        material='wood_desk',
        condim=4,
        friction=[0.8, 0.01, 0.001],
        solref=[0.005, 1.0],
    )

    # Attach official SO-101 robot arm at world origin on table z = 0.0.
    robot_spec = mujoco.MjSpec.from_file(str(SO101_XML))
    for geom in robot_spec.geoms:
      if geom.contype != 0 or geom.conaffinity != 0:
        geom.condim = 4
        geom.friction = [1.4, 0.02, 0.001]
        geom.solref = [0.005, 1.0]
    robot_frame = world.add_frame(pos=[0.0, 0.0, 0.0])
    spec.attach(robot_spec, frame=robot_frame, prefix=ROBOT_PREFIX)

    if self.task_mode == 'box_sequence':
      self._add_shallow_box(world)
      poses = _sample_block_poses(self.seed)
      for color in ('yellow', 'green', 'red'):
        bx, by, yaw = poses[color]
        quat = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        body = world.add_body(
            name=f'cube_{color}',
            pos=[bx, by, CUBE_HALF + 0.001],
            quat=quat,
        )
        body.add_freejoint(name=f'cube_{color}_free')
        body.add_geom(
            name=f'cube_{color}_geom',
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            rgba=list(BLOCK_COLORS[color]),
            mass=0.018,
            condim=4,
            friction=[1.4, 0.02, 0.001],
            solref=[0.005, 1.0],
        )
    else:
      # Legacy single-object scene (green cube or slim cup -> black mat).
      world.add_geom(
          name='black_mat',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[self.mat_x, self.mat_y, MAT_THICKNESS * 0.5],
          size=[MAT_HALF_X, MAT_HALF_Y, MAT_THICKNESS * 0.5],
          rgba=[0.10, 0.10, 0.12, 1.0],
          condim=4,
          friction=[1.0, 0.01, 0.001],
          solref=[0.005, 1.0],
      )
      world.add_geom(
          name='start_marker',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[self.cube_x, self.cube_y, 0.0005],
          size=[0.025, 0.025, 0.0005],
          rgba=[0.95, 0.82, 0.20, 0.65],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      if self.task_mode == 'cup' or self.object_kind == 'cup':
        obj_h = 0.065
        obj_r = 0.016
        obj_body = world.add_body(
            name='target_object',
            pos=[self.cube_x, self.cube_y, obj_h * 0.5 + 0.001],
        )
        obj_body.add_freejoint(name='target_object_free')
        obj_body.add_geom(
            name='target_object_geom',
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[obj_r, obj_h * 0.5, 0.0],
            rgba=[0.92, 0.94, 0.96, 1.0],
            mass=0.022,
            condim=4,
            friction=[1.5, 0.02, 0.001],
            solref=[0.005, 1.0],
        )
      else:
        obj_body = world.add_body(
            name='target_object',
            pos=[self.cube_x, self.cube_y, CUBE_HALF + 0.001],
        )
        obj_body.add_freejoint(name='target_object_free')
        obj_body.add_geom(
            name='target_object_geom',
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            rgba=list(BLOCK_COLORS['green']),
            mass=0.018,
            condim=4,
            friction=[1.4, 0.02, 0.001],
            solref=[0.005, 1.0],
        )

    # Cameras for live comparison:
    tilt_rad = math.radians(float(np.clip(self.top_cam_tilt_deg, 0.0, 55.0)))
    cam_dist = 0.58
    look_at = np.array([0.21, 0.00, 0.02], dtype=np.float64)
    top_pos = np.array(
        [
            look_at[0] + cam_dist * math.sin(tilt_rad),
            look_at[1] + 0.15 * math.sin(tilt_rad),
            look_at[2] + cam_dist * math.cos(tilt_rad),
        ],
        dtype=np.float64,
    )
    world.add_camera(
        name='top_adjustable',
        pos=top_pos.tolist(),
        xyaxes=_camera_xyaxes(top_pos, look_at),
        fovy=52,
    )
    cam90_pos = np.array([0.20, 0.00, 0.56], dtype=np.float64)
    world.add_camera(
        name='top_90deg_current',
        pos=cam90_pos.tolist(),
        xyaxes=_camera_xyaxes(cam90_pos, np.array([0.20, 0.00, 0.0])),
        fovy=52,
    )
    cam45_pos = np.array([0.54, 0.24, 0.38], dtype=np.float64)
    world.add_camera(
        name='top_45deg_recommended',
        pos=cam45_pos.tolist(),
        xyaxes=_camera_xyaxes(cam45_pos, np.array([0.20, 0.00, 0.03])),
        fovy=50,
    )

    return spec

  def _cache_ids(self, model: mujoco.MjModel) -> None:
    self._arm_qpos_ids = [
        int(
            model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ]
        )
        for j in ARM_JOINTS
    ]
    self._arm_dof_ids = [
        int(
            model.jnt_dofadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ]
        )
        for j in ARM_JOINTS
    ]
    self._arm_act_ids = [
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j))
        for j in ARM_JOINTS
    ]
    self._grip_act_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_JOINT)
    )
    self._grip_qpos_id = int(
        model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT)
        ]
    )
    self._ee_site_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
    )
    self._obj_body_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'target_object')
    )
    self._block_body_ids = {}
    for color in ('yellow', 'green', 'red'):
      bid = int(
          mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'cube_{color}')
      )
      if bid >= 0:
        self._block_body_ids[color] = bid
    self._arm_q_min = np.array(
        [
            model.jnt_range[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ][0]
            for j in ARM_JOINTS
        ],
        dtype=np.float64,
    )
    self._arm_q_max = np.array(
        [
            model.jnt_range[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ][1]
            for j in ARM_JOINTS
        ],
        dtype=np.float64,
    )

  def _set_park_pose(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    for idx, qval in zip(self._arm_qpos_ids, PARK_Q_ARM):
      data.qpos[idx] = float(qval)
    data.qpos[self._grip_qpos_id] = 0.05
    ctrl = np.zeros(model.nu, dtype=np.float64)
    for aid, qval in zip(self._arm_act_ids, PARK_Q_ARM):
      ctrl[aid] = float(qval)
    ctrl[self._grip_act_id] = 0.05
    data.ctrl[:] = ctrl
    self._hold_ctrl = ctrl.copy()
    mujoco.mj_forward(model, data)

  def _ctrl_vec(
      self, model: mujoco.MjModel, q_arm: np.ndarray, grip_rad: float
  ) -> np.ndarray:
    ctrl = np.zeros(model.nu, dtype=np.float64)
    for aid, qv in zip(self._arm_act_ids, q_arm):
      ctrl[aid] = float(qv)
    ctrl[self._grip_act_id] = float(grip_rad)
    return ctrl

  def _is_block_in_box(self, data: mujoco.MjData, color: str) -> bool:
    if not self._block_body_ids or color not in self._block_body_ids:
      return False
    p = data.xpos[self._block_body_ids[color]]
    in_x = abs(float(p[0]) - self.box_x) <= (BOX_INNER_X * 0.5 - 0.004)
    in_y = abs(float(p[1]) - self.box_y) <= (BOX_INNER_Y * 0.5 - 0.004)
    in_z = (BOX_FLOOR_T + 0.004) <= float(p[2]) <= (BOX_FLOOR_T + BOX_WALL_H + 0.015)
    return bool(in_x and in_y and in_z)

  def _plan_single_block_in_sequence(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Plans live IK trajectory for the current target color in the sequence."""
    assert self._queue is not None and self._block_body_ids is not None
    color = self._queue[self._step_idx]
    bid = self._block_body_ids[color]
    obj_pos = data.xpos[bid].copy()
    obj_yaw = _body_yaw_rad(data, bid)
    slot_dx, slot_dy = BOX_SLOT_OFFSETS_XY[self._step_idx]
    slot_x = self.box_x + slot_dx
    slot_y = self.box_y + slot_dy

    z_grasp = 0.013
    z_pick_hover = 0.092
    z_box_hover = 0.092  # >40 mm clearance above 36 mm shallow box wall.
    z_place = BOX_FLOOR_T + 0.020  # Gentle drop right inside box floor.

    # Pick aligned to block yaw; place with jaws along X (yaw=pi/2) so jaws
    # stay perpendicular to the Y-aligned slot row and never bump neighbors.
    pick_yaw = obj_yaw
    place_yaw = math.pi * 0.5

    q_pick_hover, e1 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max,
        np.array([obj_pos[0], obj_pos[1], z_pick_hover]),
        READY_Q_ARM, jaw_yaw_rad=pick_yaw,
    )
    q_pick_down, e2 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max,
        np.array([obj_pos[0], obj_pos[1], z_grasp]),
        q_pick_hover, jaw_yaw_rad=pick_yaw,
    )
    q_place_hover, e3 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max,
        np.array([slot_x, slot_y, z_box_hover]),
        q_pick_hover, jaw_yaw_rad=place_yaw,
    )
    q_place_down, e4 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max,
        np.array([slot_x, slot_y, z_place]),
        q_place_hover, jaw_yaw_rad=place_yaw,
    )

    max_err = max(e1, e2, e3, e4)
    if max_err > 0.02:
      self.phase = 'IK_FAIL'
      self.status_msg = (
          f'[{color.upper()}] Unreachable (IK err={max_err*1000:.1f} mm). '
          'Adjust Box X/Y or click Randomize.'
      )
      self._plan = None
      self._queue = None
      return

    tag = f'[{self._step_idx + 1}/{len(self._queue)} {color.upper()}]'
    segs: list[tuple[str, np.ndarray, float, float]] = []
    if self._step_idx == 0 and self._retry_count == 0:
      segs.append(
          (f'{tag} OPEN_READY', self._ctrl_vec(model, READY_Q_ARM, GRIPPER_OPEN_RAD), 0.8, 0.1)
      )
    segs.extend([
        (f'{tag} HOVER_PICK', self._ctrl_vec(model, q_pick_hover, GRIPPER_OPEN_RAD), 1.0, 0.15),
        (f'{tag} DESCEND_PICK', self._ctrl_vec(model, q_pick_down, GRIPPER_OPEN_RAD), 0.9, 0.18),
        (f'{tag} CLOSE_GRIP', self._ctrl_vec(model, q_pick_down, GRIPPER_CLOSED_RAD), 0.65, 0.30),
        (f'{tag} LIFT', self._ctrl_vec(model, q_pick_hover, GRIPPER_CLOSED_RAD), 0.9, 0.15),
        (f'{tag} TRANSIT_BOX', self._ctrl_vec(model, q_place_hover, GRIPPER_CLOSED_RAD), 1.3, 0.15),
        (f'{tag} DESCEND_SLOT', self._ctrl_vec(model, q_place_down, GRIPPER_CLOSED_RAD), 0.95, 0.15),
        (f'{tag} MICRO_RELEASE', self._ctrl_vec(model, q_place_down, GRIPPER_BOX_RELEASE_RAD), 0.55, 0.25),
        (f'{tag} RETREAT_BOX', self._ctrl_vec(model, q_place_hover, GRIPPER_BOX_RELEASE_RAD), 0.85, 0.12),
    ])

    self._plan = segs
    self._seg_idx = 0
    self._seg_start_t = float(data.time)
    self._seg_start_ctrl = data.ctrl.copy()
    self.phase = segs[0][0]
    self.status_msg = (
        f'Picking {color} ({self._step_idx + 1}/{len(self._queue)}) -> '
        f'Box Slot {self._step_idx + 1} (IK {max_err*1000:.1f} mm)...'
    )

  def _plan_single_object(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Computes a smooth IK trajectory for legacy single cube/cup mode."""
    obj_pos = data.xpos[self._obj_body_id].copy()
    is_cup = self.task_mode == 'cup' or self.object_kind == 'cup'
    open_rad = GRIPPER_CUP_OPEN_RAD if is_cup else GRIPPER_OPEN_RAD
    z_grasp = 0.036 if is_cup else 0.013
    z_hover = 0.125 if is_cup else 0.095
    z_place = 0.040 if is_cup else 0.022

    pick_hover = np.array([obj_pos[0], obj_pos[1], z_hover], dtype=np.float64)
    pick_down = np.array([obj_pos[0], obj_pos[1], z_grasp], dtype=np.float64)
    place_hover = np.array([self.mat_x, self.mat_y, z_hover], dtype=np.float64)
    place_down = np.array([self.mat_x, self.mat_y, z_place], dtype=np.float64)

    q_pick_hover, err1 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max, pick_hover, READY_Q_ARM,
    )
    q_pick_down, err2 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max, pick_down, q_pick_hover,
    )
    q_place_hover, err3 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max, place_hover, q_pick_hover,
    )
    q_place_down, err4 = solve_so101_ik(
        model, self._ee_site_id, self._arm_qpos_ids, self._arm_dof_ids,
        self._arm_q_min, self._arm_q_max, place_down, q_place_hover,
    )

    max_err = max(err1, err2, err3, err4)
    if max_err > 0.02:
      self.phase = 'IK_FAIL'
      self.status_msg = (
          f'Target unreachable (IK err={max_err*1000:.1f} mm). Move object'
          ' closer to arm (x in [0.16, 0.29], y in [-0.16, 0.16]).'
      )
      self._plan = None
      return

    self._plan = [
        ('OPEN_READY', self._ctrl_vec(model, READY_Q_ARM, open_rad), 0.9, 0.1),
        ('HOVER_PICK', self._ctrl_vec(model, q_pick_hover, open_rad), 1.1, 0.15),
        ('DESCEND_PICK', self._ctrl_vec(model, q_pick_down, open_rad), 1.0, 0.2),
        ('CLOSE_GRIP', self._ctrl_vec(model, q_pick_down, GRIPPER_CLOSED_RAD), 0.7, 0.35),
        ('LIFT', self._ctrl_vec(model, q_pick_hover, GRIPPER_CLOSED_RAD), 1.0, 0.15),
        ('TRANSIT_MAT', self._ctrl_vec(model, q_place_hover, GRIPPER_CLOSED_RAD), 1.4, 0.15),
        ('DESCEND_PLACE', self._ctrl_vec(model, q_place_down, GRIPPER_CLOSED_RAD), 1.0, 0.15),
        ('RELEASE', self._ctrl_vec(model, q_place_down, open_rad), 0.6, 0.25),
        ('RETREAT', self._ctrl_vec(model, q_place_hover, open_rad), 0.9, 0.1),
        ('PARK', self._ctrl_vec(model, PARK_Q_ARM, 0.05), 1.2, 0.2),
    ]
    self._seg_idx = 0
    self._seg_start_t = float(data.time)
    self._seg_start_ctrl = data.ctrl.copy()
    self.phase = self._plan[0][0]
    self.success = False
    self.status_msg = (
        f'Executing IK pick-and-place (max IK err {max_err*1000:.1f} mm)...'
    )

  def _plan_pick_and_place(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Starts either 3-color sequential binning or single pick-and-place."""
    self.success = False
    self._parking_final = False
    if self.task_mode == 'box_sequence':
      self._queue = list(self.order)
      self._step_idx = 0
      self._placed_colors = []
      self._retry_count = 0
      self._plan_single_block_in_sequence(model, data)
    else:
      self._queue = None
      self._placed_colors = []
      self._plan_single_object(model, data)

  def _check_single_success(self, data: mujoco.MjData) -> bool:
    p = data.xpos[self._obj_body_id]
    in_x = abs(float(p[0]) - self.mat_x) <= MAT_HALF_X
    in_y = abs(float(p[1]) - self.mat_y) <= MAT_HALF_Y
    settled_z = 0.005 <= float(p[2]) <= 0.08
    return bool(in_x and in_y and settled_z)

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec = self.build_spec()
    self.handle.set_model(self.spec, watch=[str(SO101_XML)])
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self._cache_ids(event.model)
    self._plan = None
    self._queue = None
    self._placed_colors = []
    self._step_idx = 0
    self._retry_count = 0
    self._parking_final = False
    self.phase = 'IDLE'
    self.success = False
    self._last_telemetry_t = -1.0
    if self.reset_requested or float(event.data.time) == 0.0:
      self.reset_requested = False
      self._set_park_pose(event.model, event.data)
    else:
      self._hold_ctrl = event.data.ctrl.copy()
    if self.task_mode == 'box_sequence':
      seq = ' -> '.join(c.capitalize() for c in self.order)
      self.status_msg = f'Ready ({seq}). Click "Run Sequence" to start.'
    else:
      self.status_msg = 'Ready. Click "Run Sequence" to test in 3D.'

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.reset_requested = True
      self.handle.reload()

  @messages.handler
  def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
    self.task_mode = snapshot.task_mode
    self.order = tuple(snapshot.order)
    self.box_x = snapshot.box_x
    self.box_y = snapshot.box_y
    self.object_kind = snapshot.object_kind
    self.cube_x = snapshot.cube_x
    self.cube_y = snapshot.cube_y
    self.mat_x = snapshot.mat_x
    self.mat_y = snapshot.mat_y
    self.top_cam_tilt_deg = snapshot.top_cam_tilt_deg
    self.seed = snapshot.seed
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_reset_scene(self, event: user_messages.ResetSceneEvent) -> None:
    del event
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_start_pick_place(
      self, event: user_messages.StartPickPlaceEvent
  ) -> None:
    del event
    if self.handle.model is not None and self.handle.data is not None:
      self._plan_pick_and_place(self.handle.model, self.handle.data)

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    SCENE_XML.write_text(self.spec.to_xml(), encoding='utf-8')
    self.handle.dispatch(messages.LoadModelEvent(path=str(SCENE_XML)))

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    data = event.data
    model = event.model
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
      data.ctrl[:] = ctrl
      self._hold_ctrl = ctrl.copy()

      if elapsed >= move_s + hold_s:
        self._seg_idx += 1
        self._seg_start_t = float(data.time)
        self._seg_start_ctrl = target_ctrl.copy()
        if self._seg_idx >= len(self._plan):
          self._on_plan_segment_finished(model, data)
    elif self._hold_ctrl is not None:
      data.ctrl[:] = self._hold_ctrl

  def _on_plan_segment_finished(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Transitions between sequential blocks, retries, and final park."""
    if self.task_mode != 'box_sequence':
      self._plan = None
      self.success = self._check_single_success(data)
      self.phase = 'SUCCESS' if self.success else 'FINISHED'
      self.status_msg = (
          'SUCCESS: object placed inside black mat!'
          if self.success
          else 'Finished cycle — object outside mat; try tweaking pose.'
      )
      return

    if self._parking_final:
      self._plan = None
      self._queue = None
      self._parking_final = False
      in_box = [c for c in self.order if self._is_block_in_box(data, c)]
      self._placed_colors = in_box
      self.success = len(in_box) == len(self.order)
      self.phase = 'SUCCESS' if self.success else 'PARTIAL'
      seq = ' -> '.join(c.capitalize() for c in self.order)
      self.status_msg = (
          f'SUCCESS: all 3 blocks ({seq}) placed cleanly inside box!'
          if self.success
          else f'Finished with {len(in_box)}/{len(self.order)} blocks in box.'
      )
      return

    assert self._queue is not None
    cur_color = self._queue[self._step_idx]
    if self._is_block_in_box(data, cur_color):
      if self._placed_colors is None:
        self._placed_colors = []
      if cur_color not in self._placed_colors:
        self._placed_colors.append(cur_color)
      self._step_idx += 1
      self._retry_count = 0
      if self._step_idx < len(self._queue):
        self._plan_single_block_in_sequence(model, data)
      else:
        self._parking_final = True
        self._plan = [
            ('PARK', self._ctrl_vec(model, PARK_Q_ARM, 0.05), 1.2, 0.35),
        ]
        self._seg_idx = 0
        self._seg_start_t = float(data.time)
        self._seg_start_ctrl = data.ctrl.copy()
        self.phase = 'PARK'
        self.status_msg = 'All 3 blocks in box — parking arm...'
    elif self._retry_count < 2:
      self._retry_count += 1
      self.status_msg = f'Retrying {cur_color} (attempt {self._retry_count + 1})...'
      self._plan_single_block_in_sequence(model, data)
    else:
      self._parking_final = True
      self._plan = [
          ('PARK', self._ctrl_vec(model, PARK_Q_ARM, 0.05), 1.2, 0.3),
      ]
      self._seg_idx = 0
      self._seg_start_t = float(data.time)
      self._seg_start_ctrl = data.ctrl.copy()
      self.phase = 'PARK'
      self.status_msg = f'Failed placing {cur_color} after retries — parking.'

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    data = event.data
    now = float(data.time)
    if self._last_telemetry_t >= 0.0 and (now - self._last_telemetry_t) < 0.05:
      return
    self._last_telemetry_t = now
    ee_p = data.site_xpos[self._ee_site_id].copy()

    if self.task_mode == 'box_sequence' and self._block_body_ids:
      bpos = tuple(
          (
              c,
              float(data.xpos[self._block_body_ids[c]][0]),
              float(data.xpos[self._block_body_ids[c]][1]),
              float(data.xpos[self._block_body_ids[c]][2]),
          )
          for c in self.order
          if c in self._block_body_ids
      )
      cur_color = (
          self._queue[self._step_idx]
          if (self._queue is not None and self._step_idx < len(self._queue))
          else ''
      )
      placed_n = sum(1 for c in self.order if self._is_block_in_box(data, c))
      obj_p = (bpos[0][1], bpos[0][2], bpos[0][3]) if bpos else (0.0, 0.0, 0.0)
      total_n = len(self.order)
    else:
      bpos = ()
      cur_color = self.object_kind
      p = data.xpos[self._obj_body_id]
      obj_p = (float(p[0]), float(p[1]), float(p[2]))
      placed_n = 1 if self._check_single_success(data) else 0
      total_n = 1

    self.handle.send_to_viewer(
        user_messages.WorkbenchTelemetry(
            task_mode=self.task_mode,
            order=tuple(self.order),
            current_color=cur_color,
            placed_count=placed_n,
            total_count=total_n,
            phase=self.phase,
            sim_time=now,
            object_pos=obj_p,
            block_positions=bpos,
            ee_pos=(float(ee_p[0]), float(ee_p[1]), float(ee_p[2])),
            success=self.success,
            status_msg=self.status_msg,
        )
    )
