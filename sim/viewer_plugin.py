"""Viewer-side Dear ImGui control panel for the SO-101 MuJoCo workbench."""

from __future__ import annotations

import os
import pathlib

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins
import numpy as np

imgui = app_plugins.imgui

WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent

MODE_OPTIONS = ['box_sequence', 'cube', 'cup']
MODE_LABELS = [
    '3-Color Box Sequence (Y/G/R)',
    'Single Green Cube -> Mat',
    'Slim Cup -> Mat',
]

ORDER_OPTIONS: list[tuple[str, str, str]] = [
    ('yellow', 'green', 'red'),
    ('red', 'green', 'yellow'),
    ('green', 'yellow', 'red'),
    ('red', 'yellow', 'green'),
    ('yellow', 'red', 'green'),
    ('green', 'red', 'yellow'),
]
ORDER_LABELS = [
    ' -> '.join(c.capitalize() for c in seq) for seq in ORDER_OPTIONS
]


class ViewerPlugin(plugin.ViewerPlugin):
  """Interactive controls for SO-101 sequential binning and tabletop scenes."""

  mode_idx: int = 0
  order_idx: int = 0
  box_x: float = 0.215
  box_y: float = 0.105
  cube_x: float = 0.23
  cube_y: float = -0.06
  mat_x: float = 0.21
  mat_y: float = 0.12
  top_cam_tilt_deg: float = 0.0
  seed: int = 0
  telemetry: user_messages.WorkbenchTelemetry = (
      user_messages.WorkbenchTelemetry()
  )
  window_open: bool = True

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.WorkbenchTelemetry) -> None:
    self.telemetry = snapshot

  def _send_config(self) -> None:
    mode = MODE_OPTIONS[self.mode_idx]
    self.viewer.send_to_sim(
        user_messages.SceneConfig(
            task_mode=mode,
            order=ORDER_OPTIONS[self.order_idx],
            box_x=self.box_x,
            box_y=self.box_y,
            object_kind='cup' if mode == 'cup' else 'cube',
            cube_x=self.cube_x,
            cube_y=self.cube_y,
            mat_x=self.mat_x,
            mat_y=self.mat_y,
            top_cam_tilt_deg=self.top_cam_tilt_deg,
            seed=self.seed,
        )
    )

  def _build_scene_table_gui(self) -> bool:
    changed = False
    flags = int(imgui.TableFlags.SizingStretchProp) | int(
        imgui.TableFlags.NoPadOuterX
    )
    if imgui.BeginTable('##scene_params', 2, flags):
      imgui.TableSetupColumn('Label', int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn('Control', int(imgui.TableColumnFlags.WidthStretch))

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Task Mode:')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.mode_idx = imgui.Combo('##task_mode', self.mode_idx, MODE_LABELS)
      changed = changed or c

      mode = MODE_OPTIONS[self.mode_idx]
      if mode == 'box_sequence':
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Pick Order:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c, self.order_idx = imgui.Combo(
            '##pick_order', self.order_idx, ORDER_LABELS
        )
        changed = changed or c

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Box X (m):')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c, self.box_x = imgui.SliderFloat('##box_x', self.box_x, 0.19, 0.25)
        changed = changed or c

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Box Y (m):')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c, self.box_y = imgui.SliderFloat('##box_y', self.box_y, 0.085, 0.13)
        changed = changed or c
      else:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Object X (m):')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c, self.cube_x = imgui.SliderFloat('##cube_x', self.cube_x, 0.16, 0.28)
        changed = changed or c

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Object Y (m):')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c, self.cube_y = imgui.SliderFloat('##cube_y', self.cube_y, -0.15, 0.02)
        changed = changed or c

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Mat Y (m):')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c, self.mat_y = imgui.SliderFloat('##mat_y', self.mat_y, 0.06, 0.18)
        changed = changed or c

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Top Cam Tilt:')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.top_cam_tilt_deg = imgui.SliderFloat(
          '##cam_tilt', self.top_cam_tilt_deg, 0.0, 50.0, '%.0f deg'
      )
      changed = changed or c

      imgui.EndTable()
    return changed

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    expanded, self.window_open = imgui.Begin(
        'SO-101 Workbench###SO101WorkbenchWindow', self.window_open
    )
    try:
      if not expanded:
        return
      imgui.TextUnformatted('SO-101 Sim2Real Workbench (MuJoCo 4)')
      imgui.SetItemTooltip(
          '3-color sequential binning into shallow open box.\n'
          'Switch Camera in Studio toolbar to compare:\n'
          '  top_90deg_current vs top_45deg_recommended.'
      )
      imgui.Separator()

      if self._build_scene_table_gui():
        self._send_config()

      if imgui.Button('Run Sequence###RunPickPlaceBtn'):
        self.viewer.send_to_sim(user_messages.StartPickPlaceEvent())
      imgui.SameLine()
      if imgui.Button('Randomize###RandomizeBtn'):
        self.seed += 1
        if MODE_OPTIONS[self.mode_idx] != 'box_sequence':
          rng = np.random.default_rng(self.seed)
          self.cube_x = float(rng.uniform(0.18, 0.27))
          self.cube_y = float(rng.uniform(-0.13, -0.01))
        self._send_config()
      imgui.SameLine()
      if imgui.Button('Reset###ResetBtn'):
        self.viewer.send_to_sim(user_messages.ResetSceneEvent())

      imgui.Separator()
      t = self.telemetry
      imgui.TextUnformatted(f'Phase: {t.phase}   (t = {t.sim_time:.2f} s)')
      if t.task_mode == 'box_sequence':
        seq_str = ' -> '.join(c.capitalize() for c in t.order)
        imgui.TextUnformatted(
            f'Order: {seq_str}   |   In Box: {t.placed_count}/{t.total_count}'
        )
        for color, x, y, z in t.block_positions:
          imgui.TextUnformatted(
              f'  {color.capitalize():6s}: ({x:.3f}, {y:.3f}, {z:.3f}) m'
          )
      else:
        imgui.TextUnformatted(
            f'Object: ({t.object_pos[0]:.3f}, {t.object_pos[1]:.3f},'
            f' {t.object_pos[2]:.3f}) m'
        )
      imgui.TextUnformatted(
          f'Gripper: ({t.ee_pos[0]:.3f}, {t.ee_pos[1]:.3f},'
          f' {t.ee_pos[2]:.3f}) m'
      )
      imgui.TextUnformatted(f'Status: {t.status_msg}')

      imgui.Separator()
      if imgui.Button('Bake to scene.xml###BakeBtn'):
        self.viewer.send_to_sim(user_messages.BakeEvent())
      imgui.SetItemTooltip(
          'Export the current Python scene into sim/scene.xml.\n'
          'UI controls stop editing the scene once baked.'
      )
    finally:
      imgui.End()
