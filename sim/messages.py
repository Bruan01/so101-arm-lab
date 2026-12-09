"""Shared message definitions for SO-101 MuJoCo Studio workbench."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
  """UI -> sim: workbench scene parameters (rebuilds scene in place)."""

  task_mode: str = 'box_sequence'  # 'box_sequence', 'cube', or 'cup'
  order: tuple[str, ...] = ('yellow', 'green', 'red')
  box_x: float = 0.215
  box_y: float = 0.105
  object_kind: str = 'cube'  # Used when task_mode is 'cube' or 'cup'
  cube_x: float = 0.23
  cube_y: float = -0.06
  mat_x: float = 0.21
  mat_y: float = 0.12
  top_cam_tilt_deg: float = 0.0  # 0 = 90 deg overhead, 45 = angled front-top
  seed: int = 0


@dataclasses.dataclass(frozen=True)
class StartPickPlaceEvent(messages.Event):
  """UI -> sim: trigger autonomous IK pick-and-place / sequential binning."""


@dataclasses.dataclass(frozen=True)
class ResetSceneEvent(messages.Event):
  """UI -> sim: reset arm to park pose and return objects to start poses."""


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: bake current Python MjSpec scene into sim/scene.xml."""


@dataclasses.dataclass(frozen=True)
class WorkbenchTelemetry(messages.Snapshot):
  """sim -> UI: live status of the SO-101 sequential pick-and-place controller."""

  task_mode: str = 'box_sequence'
  order: tuple[str, ...] = ('yellow', 'green', 'red')
  current_color: str = ''
  placed_count: int = 0
  total_count: int = 3
  phase: str = 'IDLE'
  sim_time: float = 0.0
  object_pos: tuple[float, float, float] = (0.23, -0.06, 0.014)
  block_positions: tuple[tuple[str, float, float, float], ...] = ()
  ee_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
  success: bool = False
  status_msg: str = 'Ready. Click "Run Sequence" to start Yellow -> Green -> Red.'
