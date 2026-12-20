"""Unified MuJoCo workbench geometry & physics for SO101-Workcell-18.

All 18 ID tasks and 6 OOD tasks share ONE fixed workbench layout with 4 real
articulated/interactive MuJoCo fixtures and 7 movable rigid objects:

Fixtures (fixed to workbench, real physics joints):
  - sliding_drawer : Left-rear cabinet + slide-joint drawer (axis -X, 0..0.080m)
  - hinged_box     : Mid-rear storage box + hinge-joint lid (axis +Y, 0..1.85rad)
  - control_panel  : Far-left console with spring red_button (slide -Z) &
                     toggle_switch (hinge -X, -0.58..+0.58rad) + live status LEDs
  - peg_socket     : Right-rear chamfered vertical insertion socket
  - tray_a (blue), tray_b (amber), coaster (round green pad), push_zone (teal mat)

Movable objects (always present in scene for unified visual domain):
  - cube_red, cube_green, cube_blue, cube_yellow (28mm cubes)
  - white_cup (30mm x 58mm slim cylinder)
  - orange_peg (18mm x 56mm cylinder peg)
  - heavy_puck (56mm x 20mm wide puck — wider than SO-101 max jaw aperture)

Cameras:
  - top             : Overhead 640x480 workspace view
  - so101_wrist_cam : Built-in wrist camera on SO-101 gripper
  - overview        : Oblique 3/4 view for visualization and debugging
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from sim.mini_libero_env import (
    ARM_JOINTS,
    GRIPPER_JOINT,
    PARK_Q_ARM,
    ROBOT_PREFIX,
    SO101_XML,
    _camera_xyaxes,
)
from so101_lab.sim_green_cube_dataset import (
    LEROBOT_FEATURE_NAMES,
    lerobot_to_q_rad,
    q_rad_to_lerobot,
)

ROOT = pathlib.Path(__file__).resolve().parents[3]
WOOD_TEXTURE_PATH = (
    ROOT
    / "assets"
    / "mujoco"
    / "desk_workcell"
    / "textures"
    / "wood_table_001"
    / "wood_table_001_diff_1k.jpg"
)

CAM_WIDTH = 640
CAM_HEIGHT = 480
SIM_FPS = 30
TOP_CAM_NAME = "top"
WRIST_CAM_NAME = f"{ROBOT_PREFIX}wrist_cam"
OVERVIEW_CAM_NAME = "overview"
EE_SITE_NAME = f"{ROBOT_PREFIX}gripperframe"
PINCH_SITE_NAME = f"{ROBOT_PREFIX}pinch_site"

# --- Shared physical constants (meters / radians) ---
CUBE_HALF = 0.014  # 28 mm cube
CUP_RADIUS = 0.0145  # 29 mm diameter slim cup (fits SO-101 jaw comfortably)
CUP_HALF_H = 0.028  # 56 mm tall
PEG_RADIUS = 0.010  # 20 mm diameter shaft (stable upright on tabletop)
PEG_HALF_H = 0.025  # 50 mm tall
PUCK_RADIUS = 0.028  # 56 mm diameter (wider than ~40 mm SO-101 jaw opening)
PUCK_HALF_H = 0.010  # 20 mm tall

# Fixture world coordinates (all comfortably inside SO-101 0.13..0.28m reach)
DRAWER_CABINET_XY = (0.290, -0.095)
DRAWER_BODY_BASE_POS = (0.288, -0.095, 0.002)
DRAWER_SLIDE_MAX = 0.080
DRAWER_HANDLE_LOCAL_X = -0.064  # Protruding handle bar relative to drawer_body (24mm open hook slot)
DRAWER_HANDLE_Z = 0.034
DRAWER_FLOOR_TOP_Z = 0.008
DRAWER_INNER_HALF_X = 0.036
DRAWER_INNER_HALF_Y = 0.038

HINGED_BOX_XY = (0.248, 0.018)
HINGED_BOX_FLOOR_Z = 0.006
HINGED_BOX_INNER_HALF = 0.032
HINGED_BOX_WALL_H = 0.030
HINGED_LID_HINGE_POS = (0.284, 0.018, 0.037)
HINGED_LID_MAX_RAD = 1.48

PANEL_CENTER_XY = (0.118, -0.162)
BUTTON_XY = (0.098, -0.162)
BUTTON_TOP_Z = 0.044
BUTTON_SLIDE_MAX = 0.011
BUTTON_PRESS_THRESH = 0.0055

SWITCH_XY = (0.138, -0.155)
SWITCH_PIVOT_Z = 0.022
SWITCH_LEVER_LEN = 0.030
SWITCH_MAX_RAD = 0.58
SWITCH_ON_THRESH = 0.30

SOCKET_XY = (0.224, 0.102)
SOCKET_HOLE_HALF = 0.0155  # 31 mm square vertical cavity for 20 mm peg
SOCKET_FLOOR_Z = 0.004
SOCKET_WALL_H = 0.028

TRAY_A_XY = (0.205, 0.188)  # Blue tray
TRAY_B_XY = (0.120, 0.188)  # Amber tray
TRAY_INNER_HALF = 0.034
TRAY_WALL_H = 0.020
TRAY_FLOOR_Z = 0.004

COASTER_XY = (0.145, 0.105)
COASTER_RADIUS = 0.027
COASTER_TOP_Z = 0.004

PUSH_ZONE_XY = (0.185, -0.015)
PUSH_ZONE_HALF = 0.038

MOVABLE_OBJECT_NAMES: tuple[str, ...] = (
    "cube_red",
    "cube_green",
    "cube_blue",
    "cube_yellow",
    "white_cup",
    "orange_peg",
    "heavy_puck",
)

CUBE_COLORS: dict[str, tuple[float, float, float, float]] = {
    "cube_red": (0.86, 0.18, 0.18, 1.0),
    "cube_green": (0.16, 0.66, 0.30, 1.0),
    "cube_blue": (0.16, 0.42, 0.88, 1.0),
    "cube_yellow": (0.95, 0.78, 0.10, 1.0),
}

# Default tidy staging poses (used for objects not active in a specific task,
# parked neatly on the outer wood desk so the workbench always looks unified
# without interfering with the active central zone).
DEFAULT_OBJECT_POSES: dict[str, tuple[float, float, float, float]] = {
    # (x, y, z, yaw_rad)
    "cube_red": (0.155, 0.032, CUBE_HALF + 0.001, 0.0),
    "cube_green": (0.195, 0.048, CUBE_HALF + 0.001, 0.0),
    "cube_blue": (0.145, -0.042, CUBE_HALF + 0.001, 0.0),
    "cube_yellow": (0.205, 0.008, CUBE_HALF + 0.001, 0.0),
    "white_cup": (0.295, 0.195, CUP_HALF_H + 0.001, 0.0),
    "orange_peg": (0.295, 0.130, PEG_HALF_H + 0.001, 0.0),
    "heavy_puck": (0.310, -0.205, PUCK_HALF_H + 0.001, 0.0),
}


@dataclass
class WorkcellSceneState:
    """Initial physical state of fixtures and all 7 movable objects."""

    drawer_q: float = 0.0  # 0.0 = closed, ~0.078 = open
    lid_q: float = 0.0  # 0.0 = closed, ~1.70 = open
    switch_q: float = -0.50  # -0.50 = left (OFF), +0.50 = right (ON)
    object_poses: dict[str, tuple[float, float, float, float]] = field(
        default_factory=lambda: dict(DEFAULT_OBJECT_POSES)
    )
    light_diffuse: float = 0.68
    wood_tint: tuple[float, float, float] = (0.76, 0.67, 0.54)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drawer_q": float(self.drawer_q),
            "lid_q": float(self.lid_q),
            "switch_q": float(self.switch_q),
            "object_poses": {
                k: [float(v[0]), float(v[1]), float(v[2]), float(v[3])]
                for k, v in self.object_poses.items()
            },
            "light_diffuse": float(self.light_diffuse),
            "wood_tint": [float(c) for c in self.wood_tint],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorkcellSceneState":
        poses = {
            k: (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
            for k, v in d["object_poses"].items()
        }
        return cls(
            drawer_q=float(d.get("drawer_q", 0.0)),
            lid_q=float(d.get("lid_q", 0.0)),
            switch_q=float(d.get("switch_q", -0.50)),
            object_poses=poses,
            light_diffuse=float(d.get("light_diffuse", 0.68)),
            wood_tint=tuple(float(c) for c in d.get("wood_tint", (0.76, 0.67, 0.54))),
        )


def _add_static_box(
    world: mujoco.MjsBody,
    name: str,
    pos: tuple[float, float, float],
    half_size: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
    *,
    collision: bool = True,
    friction: tuple[float, float, float] = (0.8, 0.01, 0.001),
) -> None:
    world.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=list(pos),
        size=list(half_size),
        rgba=list(rgba),
        contype=1 if collision else 0,
        conaffinity=1 if collision else 0,
        condim=4,
        friction=list(friction),
        solref=[0.005, 1.0],
        mass=0.0,
    )


def _add_tray(
    world: mujoco.MjsBody,
    name: str,
    center: tuple[float, float],
    inner_half: float,
    wall_h: float,
    color: tuple[float, float, float, float],
) -> None:
    cx, cy = center
    wt = 0.004
    ft = TRAY_FLOOR_Z
    floor_rgba = (color[0] * 0.78, color[1] * 0.78, color[2] * 0.78, 1.0)
    _add_static_box(
        world,
        f"{name}_floor",
        (cx, cy, ft * 0.5),
        (inner_half + wt, inner_half + wt, ft * 0.5),
        floor_rgba,
        friction=(1.1, 0.01, 0.001),
    )
    wz = ft + wall_h * 0.5
    for suffix, pos, sz in (
        ("nx", (cx - inner_half - wt * 0.5, cy, wz), (wt * 0.5, inner_half + wt, wall_h * 0.5)),
        ("px", (cx + inner_half + wt * 0.5, cy, wz), (wt * 0.5, inner_half + wt, wall_h * 0.5)),
        ("ny", (cx, cy - inner_half - wt * 0.5, wz), (inner_half, wt * 0.5, wall_h * 0.5)),
        ("py", (cx, cy + inner_half + wt * 0.5, wz), (inner_half, wt * 0.5, wall_h * 0.5)),
    ):
        _add_static_box(world, f"{name}_{suffix}", pos, sz, color, friction=(0.6, 0.01, 0.001))


def _add_sliding_drawer(world: mujoco.MjsBody) -> None:
    """Adds a left-rear cabinet + sliding drawer with graspable front crossbar."""
    cx, cy = DRAWER_CABINET_XY
    cab_color = (0.28, 0.30, 0.34, 1.0)
    roof_color = (0.34, 0.36, 0.41, 1.0)
    wt = 0.004
    cab_h = 0.056
    # Cabinet outer shell: x in [0.248, 0.336], y in [-0.143, -0.047]
    _add_static_box(
        world, "drawer_cab_back", (0.336, cy, cab_h * 0.5), (wt * 0.5, 0.048, cab_h * 0.5), cab_color
    )
    _add_static_box(
        world, "drawer_cab_left", (0.292, cy - 0.046, cab_h * 0.5), (0.044, wt * 0.5, cab_h * 0.5), cab_color
    )
    _add_static_box(
        world, "drawer_cab_right", (0.292, cy + 0.046, cab_h * 0.5), (0.044, wt * 0.5, cab_h * 0.5), cab_color
    )
    # Roof starts at x=0.256 so open drawer cavity (x in [0.174, 0.246]) is 100% unobstructed from above!
    _add_static_box(
        world, "drawer_cab_roof", (0.296, cy, cab_h + 0.002), (0.040, 0.048, 0.0025), roof_color
    )

    # Moving drawer body
    drawer = world.add_body(name="drawer_body", pos=list(DRAWER_BODY_BASE_POS))
    drawer.add_joint(
        name="drawer_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[-1.0, 0.0, 0.0],
        limited=True,
        range=[0.0, DRAWER_SLIDE_MAX],
        damping=0.7,
        frictionloss=0.045,
    )
    drw_color = (0.82, 0.78, 0.70, 1.0)
    drw_floor = (0.68, 0.64, 0.56, 1.0)
    hx = DRAWER_INNER_HALF_X  # 0.034
    hy = DRAWER_INNER_HALF_Y  # 0.033
    wall_t = 0.0035
    wall_h = 0.034
    # Drawer floor (world z_top = 0.002 + 0.006 = 0.008)
    drawer.add_geom(
        name="drawer_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.003],
        size=[hx + wall_t, hy + wall_t, 0.003],
        rgba=list(drw_floor),
        mass=0.05,
        condim=4,
        friction=[1.1, 0.01, 0.001],
        solref=[0.005, 1.0],
    )
    wz = 0.006 + wall_h * 0.5
    for suffix, pos, sz in (
        ("nx", [-hx - wall_t * 0.5, 0.0, wz], [wall_t * 0.5, hy + wall_t, wall_h * 0.5]),
        ("px", [hx + wall_t * 0.5, 0.0, wz], [wall_t * 0.5, hy + wall_t, wall_h * 0.5]),
        ("ny", [0.0, -hy - wall_t * 0.5, wz], [hx, wall_t * 0.5, wall_h * 0.5]),
        ("py", [0.0, hy + wall_t * 0.5, wz], [hx, wall_t * 0.5, wall_h * 0.5]),
    ):
        drawer.add_geom(
            name=f"drawer_wall_{suffix}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=sz,
            rgba=list(drw_color),
            mass=0.015,
            condim=4,
            friction=[0.7, 0.01, 0.001],
            solref=[0.005, 1.0],
        )

    # Prominent front T-handle with generous 24mm open slot behind crossbar for hook-pulling
    handle_rgba = [0.85, 0.25, 0.18, 1.0]
    for side_y in (-0.020, 0.020):
        drawer.add_geom(
            name=f"drawer_handle_side_{'l' if side_y < 0 else 'r'}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-hx - wall_t - 0.012, side_y, DRAWER_HANDLE_Z - 0.002],
            size=[0.013, 0.003, 0.005],
            rgba=[0.35, 0.36, 0.40, 1.0],
            mass=0.004,
            contype=0,
            conaffinity=0,
        )
    drawer.add_geom(
        name="drawer_handle_bar",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[DRAWER_HANDLE_LOCAL_X, 0.0, DRAWER_HANDLE_Z - 0.002],
        size=[0.005, 0.024, 0.010],
        rgba=handle_rgba,
        mass=0.015,
        condim=4,
        friction=[1.5, 0.02, 0.001],
        solref=[0.005, 1.0],
    )


def _add_hinged_box(world: mujoco.MjsBody) -> None:
    """Adds a mid-rear open storage box with an articulated flip-open lid."""
    cx, cy = HINGED_BOX_XY
    ih = HINGED_BOX_INNER_HALF  # 0.032
    wt = 0.004
    ft = HINGED_BOX_FLOOR_Z  # 0.006
    wh = HINGED_BOX_WALL_H  # 0.030
    base_rgba = (0.20, 0.52, 0.56, 1.0)
    floor_rgba = (0.15, 0.39, 0.42, 1.0)

    _add_static_box(
        world,
        "hbox_floor",
        (cx, cy, ft * 0.5),
        (ih + wt, ih + wt, ft * 0.5),
        floor_rgba,
        friction=(1.1, 0.01, 0.001),
    )
    wz = ft + wh * 0.5
    for suffix, pos, sz in (
        ("nx", (cx - ih - wt * 0.5, cy, wz), (wt * 0.5, ih + wt, wh * 0.5)),
        ("px", (cx + ih + wt * 0.5, cy, wz), (wt * 0.5, ih + wt, wh * 0.5)),
        ("ny", (cx, cy - ih - wt * 0.5, wz), (ih, wt * 0.5, wh * 0.5)),
        ("py", (cx, cy + ih + wt * 0.5, wz), (ih, wt * 0.5, wh * 0.5)),
    ):
        _add_static_box(world, f"hbox_wall_{suffix}", pos, sz, base_rgba)

    # Articulated lid hinged along the +X back edge; axis +Y swings front (-X) UP and BACK.
    lid = world.add_body(name="lid_body", pos=list(HINGED_LID_HINGE_POS))
    lid.add_joint(
        name="lid_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        limited=True,
        range=[0.0, HINGED_LID_MAX_RAD],
        damping=0.018,
        frictionloss=0.006,
        solref_limit=[0.004, 1.0],
    )
    half_len = ih + wt  # 0.036
    lid.add_geom(
        name="lid_panel",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-half_len, 0.0, 0.003],
        size=[half_len, half_len, 0.003],
        rgba=[0.32, 0.72, 0.74, 1.0],
        mass=0.015,
        condim=4,
        friction=[1.0, 0.01, 0.001],
        solref=[0.005, 1.0],
    )
    # Prominent spherical front lift knob: allows lid to pivot freely around Y inside
    # the parallel gripper fingers while lifting along the full 0..100 deg opening arc!
    lid.add_geom(
        name="lid_tab_stem",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-2.0 * half_len - 0.003, 0.0, 0.005],
        size=[0.004, 0.005, 0.004],
        rgba=[0.32, 0.72, 0.74, 1.0],
        mass=0.002,
        contype=0,
        conaffinity=0,
    )
    lid.add_geom(
        name="lid_tab",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[-2.0 * half_len - 0.010, 0.0, 0.011],
        size=[0.012, 0.0, 0.0],
        rgba=[0.95, 0.88, 0.28, 1.0],
        mass=0.005,
        condim=4,
        friction=[1.5, 0.02, 0.001],
        solref=[0.005, 1.0],
    )


def _add_control_panel(world: mujoco.MjsBody) -> None:
    """Adds left-front control console with spring push-button, toggle switch & LEDs."""
    px, py = PANEL_CENTER_XY
    _add_static_box(
        world,
        "control_panel_base",
        (px, py, 0.010),
        (0.048, 0.044, 0.010),
        (0.22, 0.24, 0.27, 1.0),
    )

    # Red push button (slide along -Z with return spring; full 12mm travel above panel top z=0.020)
    bx, by = BUTTON_XY
    _add_static_box(
        world,
        "button_bezel",
        (bx, by, 0.022),
        (0.018, 0.018, 0.003),
        (0.12, 0.13, 0.15, 1.0),
        collision=False,
    )
    btn = world.add_body(name="button_body", pos=[bx, by, 0.038])
    btn.add_joint(
        name="button_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 0.0, -1.0],
        limited=True,
        range=[0.0, BUTTON_SLIDE_MAX],
        stiffness=45.0,
        damping=0.6,
        springref=0.0,
    )
    btn.add_geom(
        name="button_cap",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.015, 0.006, 0.0],
        rgba=[0.90, 0.15, 0.15, 1.0],
        mass=0.005,
        condim=4,
        friction=[0.8, 0.01, 0.001],
        solref=[0.005, 1.0],
    )
    # Button LED indicator (visual geom, turns bright green when latched)
    world.add_geom(
        name="button_led",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[bx, by + 0.021, 0.021],
        size=[0.0055, 0.0018, 0.0],
        rgba=[0.35, 0.10, 0.10, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # Toggle switch (hinge along -X so +q tilts tip toward +Y = RIGHT)
    sx, sy = SWITCH_XY
    _add_static_box(
        world,
        "switch_base_plate",
        (sx, sy, 0.021),
        (0.014, 0.020, 0.002),
        (0.14, 0.15, 0.18, 1.0),
        collision=False,
    )
    sw = world.add_body(name="switch_body", pos=[sx, sy, SWITCH_PIVOT_Z])
    sw.add_joint(
        name="switch_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[-1.0, 0.0, 0.0],
        limited=True,
        range=[-SWITCH_MAX_RAD, SWITCH_MAX_RAD],
        damping=0.03,
        frictionloss=0.006,
        solref_limit=[0.004, 1.0],
    )
    sw.add_geom(
        name="switch_stem",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, SWITCH_LEVER_LEN * 0.45],
        size=[0.004, SWITCH_LEVER_LEN * 0.45, 0.0],
        rgba=[0.78, 0.80, 0.84, 1.0],
        mass=0.008,
        condim=4,
        friction=[0.8, 0.01, 0.001],
    )
    sw.add_geom(
        name="switch_knob",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, SWITCH_LEVER_LEN],
        size=[0.014, 0.0055, 0.010],
        rgba=[0.96, 0.62, 0.12, 1.0],
        mass=0.010,
        condim=4,
        friction=[1.0, 0.01, 0.001],
    )
    # Switch LED indicator
    world.add_geom(
        name="switch_led",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[sx, sy + 0.026, 0.021],
        size=[0.0055, 0.0018, 0.0],
        rgba=[0.35, 0.10, 0.10, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )


def _add_peg_socket(world: mujoco.MjsBody) -> None:
    """Adds a precision vertical insertion socket with visual alignment rim."""
    sx, sy = SOCKET_XY
    ih = SOCKET_HOLE_HALF  # 0.0145 -> 29mm inner square opening for 17mm peg
    wt = 0.010
    ft = SOCKET_FLOOR_Z
    wh = SOCKET_WALL_H
    body_rgba = (0.30, 0.32, 0.38, 1.0)
    rim_rgba = (0.94, 0.56, 0.14, 1.0)

    _add_static_box(
        world,
        "socket_floor",
        (sx, sy, ft * 0.5),
        (ih + wt, ih + wt, ft * 0.5),
        (0.18, 0.19, 0.22, 1.0),
    )
    wz = ft + wh * 0.5
    for suffix, pos, sz in (
        ("nx", (sx - ih - wt * 0.5, sy, wz), (wt * 0.5, ih + wt, wh * 0.5)),
        ("px", (sx + ih + wt * 0.5, sy, wz), (wt * 0.5, ih + wt, wh * 0.5)),
        ("ny", (sx, sy - ih - wt * 0.5, wz), (ih, wt * 0.5, wh * 0.5)),
        ("py", (sx, sy + ih + wt * 0.5, wz), (ih, wt * 0.5, wh * 0.5)),
    ):
        _add_static_box(world, f"socket_wall_{suffix}", pos, sz, body_rgba, friction=(0.35, 0.005, 0.001))
    # Bright orange top collar visual markers so the socket is unmistakable in top & wrist cams
    rz = ft + wh + 0.001
    for suffix, pos, sz in (
        ("nx", (sx - ih - wt * 0.5, sy, rz), (0.0025, ih + wt, 0.001)),
        ("px", (sx + ih + wt * 0.5, sy, rz), (0.0025, ih + wt, 0.001)),
        ("ny", (sx, sy - ih - wt * 0.5, rz), (ih + wt, 0.0025, 0.001)),
        ("py", (sx, sy + ih + wt * 0.5, rz), (ih + wt, 0.0025, 0.001)),
    ):
        _add_static_box(world, f"socket_rim_{suffix}", pos, sz, rim_rgba, collision=False)


def _add_coaster_and_push_zone(world: mujoco.MjsBody) -> None:
    """Adds the round cup coaster and flat non-prehensile push target square."""
    cx, cy = COASTER_XY
    world.add_geom(
        name="coaster_pad",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[cx, cy, COASTER_TOP_Z * 0.5],
        size=[COASTER_RADIUS, COASTER_TOP_Z * 0.5, 0.0],
        rgba=[0.14, 0.44, 0.28, 1.0],
        condim=4,
        friction=[1.2, 0.01, 0.001],
        solref=[0.005, 1.0],
        mass=0.0,
    )
    world.add_geom(
        name="coaster_inner_ring",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[cx, cy, COASTER_TOP_Z + 0.0004],
        size=[COASTER_RADIUS * 0.72, 0.0004, 0.0],
        rgba=[0.88, 0.92, 0.88, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # Flush visual push target zone (zero collision so heavy_puck glides smoothly)
    zx, zy = PUSH_ZONE_XY
    zh = PUSH_ZONE_HALF
    _add_static_box(
        world,
        "push_zone_fill",
        (zx, zy, 0.0005),
        (zh, zh, 0.0005),
        (0.14, 0.56, 0.62, 0.45),
        collision=False,
    )
    bt = 0.003
    border_rgba = (0.10, 0.82, 0.86, 1.0)
    for suffix, pos, sz in (
        ("nx", (zx - zh, zy, 0.001), (bt * 0.5, zh + bt * 0.5, 0.0008)),
        ("px", (zx + zh, zy, 0.001), (bt * 0.5, zh + bt * 0.5, 0.0008)),
        ("ny", (zx, zy - zh, 0.001), (zh + bt * 0.5, bt * 0.5, 0.0008)),
        ("py", (zx, zy + zh, 0.001), (zh + bt * 0.5, bt * 0.5, 0.0008)),
    ):
        _add_static_box(world, f"push_zone_border_{suffix}", pos, sz, border_rgba, collision=False)


def _add_movable_objects(world: mujoco.MjsBody, state: WorkcellSceneState) -> None:
    """Adds all 7 movable objects at their initial poses."""
    # 4 colored cubes
    for name, rgba in CUBE_COLORS.items():
        x, y, z, yaw = state.object_poses[name]
        quat = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        body = world.add_body(name=name, pos=[x, y, z], quat=quat)
        body.add_freejoint(name=f"{name}_free")
        body.add_geom(
            name=f"{name}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
            rgba=list(rgba),
            mass=0.020,
            condim=4,
            friction=[1.4, 0.02, 0.001],
            solref=[0.005, 1.0],
        )

    # Slim white cup
    x, y, z, yaw = state.object_poses["white_cup"]
    cup = world.add_body(name="white_cup", pos=[x, y, z], quat=[math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])
    cup.add_freejoint(name="white_cup_free")
    cup.add_geom(
        name="white_cup_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CUP_RADIUS, CUP_HALF_H, 0.0],
        rgba=[0.93, 0.94, 0.96, 1.0],
        mass=0.036,
        condim=4,
        friction=[1.35, 0.02, 0.001],
        solref=[0.005, 1.0],
    )
    cup.add_geom(
        name="white_cup_rim",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, CUP_HALF_H - 0.003],
        size=[CUP_RADIUS + 0.0005, 0.003, 0.0],
        rgba=[0.18, 0.48, 0.82, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # Orange vertical insertion peg
    x, y, z, yaw = state.object_poses["orange_peg"]
    peg = world.add_body(name="orange_peg", pos=[x, y, z], quat=[math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])
    peg.add_freejoint(name="orange_peg_free")
    peg.add_geom(
        name="orange_peg_shaft",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[PEG_RADIUS, PEG_HALF_H, 0.0],
        rgba=[0.96, 0.45, 0.08, 1.0],
        mass=0.028,
        condim=4,
        friction=[1.3, 0.02, 0.001],
        solref=[0.005, 1.0],
    )
    peg.add_geom(
        name="orange_peg_band",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.015],
        size=[PEG_RADIUS + 0.0015, 0.004, 0.0],
        rgba=[0.22, 0.22, 0.25, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # Wide heavy gray puck (56mm dia — intentionally too wide for SO-101 jaw)
    x, y, z, yaw = state.object_poses["heavy_puck"]
    puck = world.add_body(name="heavy_puck", pos=[x, y, z], quat=[math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])
    puck.add_freejoint(name="heavy_puck_free")
    puck.add_geom(
        name="heavy_puck_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[PUCK_RADIUS, PUCK_HALF_H, 0.0],
        rgba=[0.36, 0.38, 0.42, 1.0],
        mass=0.080,
        condim=4,
        friction=[0.28, 0.005, 0.0005],
        solref=[0.005, 1.0],
    )
    puck.add_geom(
        name="heavy_puck_dot",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, PUCK_HALF_H + 0.0005],
        size=[0.009, 0.0005, 0.0],
        rgba=[0.96, 0.56, 0.14, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )


def build_workcell_spec(state: WorkcellSceneState | None = None) -> mujoco.MjSpec:
    """Builds the unified SO101-Workcell-18 MuJoCo MjSpec."""
    st = state if state is not None else WorkcellSceneState()

    spec = mujoco.MjSpec()
    spec.modelname = "so101_workcell18"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 4
    spec.compiler.degree = False
    spec.visual.global_.offwidth = CAM_WIDTH
    spec.visual.global_.offheight = CAM_HEIGHT
    spec.visual.headlight.diffuse = [0.42, 0.42, 0.42]
    spec.visual.headlight.ambient = [0.34, 0.34, 0.34]

    # Wood tabletop texture (use CC0 Poly Haven wood map if available, else procedural)
    if WOOD_TEXTURE_PATH.is_file():
        with Image.open(WOOD_TEXTURE_PATH) as img:
            rgb = img.convert("RGB")
        tex = spec.add_texture(
            name="wood_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_NONE,
            width=rgb.width,
            height=rgb.height,
            nchannel=3,
        )
        tex.data = rgb.tobytes()
    else:
        tex = spec.add_texture(
            name="wood_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=list(st.wood_tint),
            rgb2=[max(0.0, c - 0.04) for c in st.wood_tint],
            width=256,
            height=256,
        )
    wood_mat = spec.add_material(name="wood_desk")
    wood_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wood_tex"
    wood_mat.texrepeat = [1.5, 1.5]
    wood_mat.specular = 0.14
    wood_mat.shininess = 0.16

    world = spec.worldbody
    d = float(st.light_diffuse)
    world.add_light(
        name="workcell_overhead",
        pos=[0.22, 0.0, 1.35],
        dir=[0.0, 0.0, -1.0],
        diffuse=[d, d, d],
        ambient=[0.18, 0.18, 0.18],
        specular=[0.08, 0.08, 0.08],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )

    # Wood tabletop (top surface at z = 0.0)
    world.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.22, 0.0, -0.02],
        size=[0.44, 0.45, 0.02],
        material="wood_desk",
        condim=4,
        friction=[0.85, 0.01, 0.001],
        solref=[0.005, 1.0],
        mass=0.0,
    )

    # Attach official SO-101 robot arm (includes built-in so101_wrist_cam)
    spec.option.impratio = 10
    robot_spec = mujoco.MjSpec.from_file(str(SO101_XML))
    robot_spec.option.timestep = spec.option.timestep
    robot_spec.option.iterations = spec.option.iterations
    robot_spec.option.ls_iterations = spec.option.ls_iterations
    robot_spec.option.impratio = spec.option.impratio
    for geom in robot_spec.geoms:
        if geom.contype != 0 or geom.conaffinity != 0:
            geom.condim = 4
            geom.friction = [1.50, 0.02, 0.001]
            geom.solref = [0.005, 1.0]
    # Add exact closed-fingertip pinch site on the gripper body (same axes as gripperframe)
    gripper_body = robot_spec.body("gripper")
    gripper_body.add_site(
        name="pinch_site",
        pos=[0.000, -0.0002, -0.100],
        quat=[math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0],
        size=[0.002, 0.002, 0.002],
        rgba=[0.0, 1.0, 0.0, 0.0],
    )
    robot_frame = world.add_frame(pos=[0.0, 0.0, 0.0])
    spec.attach(robot_spec, frame=robot_frame, prefix=ROBOT_PREFIX)

    # Fixed workbench fixtures
    _add_sliding_drawer(world)
    _add_hinged_box(world)
    _add_control_panel(world)
    _add_peg_socket(world)
    _add_tray(world, "tray_a", TRAY_A_XY, TRAY_INNER_HALF, TRAY_WALL_H, (0.20, 0.44, 0.78, 1.0))
    _add_tray(world, "tray_b", TRAY_B_XY, TRAY_INNER_HALF, TRAY_WALL_H, (0.86, 0.62, 0.18, 1.0))
    _add_coaster_and_push_zone(world)

    # All 7 movable objects
    _add_movable_objects(world, st)

    # Overhead top camera covering the entire 18-task workbench cleanly
    top_pos = np.array([0.46, 0.0, 0.60], dtype=np.float64)
    top_look = np.array([0.195, 0.0, 0.015], dtype=np.float64)
    world.add_camera(
        name=TOP_CAM_NAME,
        pos=top_pos.tolist(),
        xyaxes=_camera_xyaxes(top_pos, top_look),
        fovy=48,
    )

    # Diagonal overview camera for human inspection / preview sheets
    ov_pos = np.array([0.52, -0.34, 0.42], dtype=np.float64)
    ov_look = np.array([0.19, 0.0, 0.03], dtype=np.float64)
    world.add_camera(
        name=OVERVIEW_CAM_NAME,
        pos=ov_pos.tolist(),
        xyaxes=_camera_xyaxes(ov_pos, ov_look),
        fovy=46,
    )

    return spec


def build_workcell_model(state: WorkcellSceneState | None = None) -> mujoco.MjModel:
    return build_workcell_spec(state).compile()


@dataclasses.dataclass
class WorkcellIndices:
    """Cached MuJoCo indices for fast control, IK, sensing, and LED feedback."""

    arm_qpos: list[int]
    arm_dof: list[int]
    arm_act: list[int]
    grip_qpos: int
    grip_act: int
    arm_q_min: np.ndarray
    arm_q_max: np.ndarray
    ee_site_id: int
    pinch_site_id: int
    drawer_qpos: int
    lid_qpos: int
    button_qpos: int
    switch_qpos: int
    button_led_geom: int
    switch_led_geom: int
    drawer_body_id: int
    lid_body_id: int
    object_body_ids: dict[str, int]
    object_qpos_adrs: dict[str, int]

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> "WorkcellIndices":
        def _jnt_qpos(name: str) -> int:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise KeyError(f"Joint not found: {name}")
            return int(model.jnt_qposadr[jid])

        def _jnt_dof(name: str) -> int:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            return int(model.jnt_dofadr[jid])

        def _act(name: str) -> int:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                raise KeyError(f"Actuator not found: {name}")
            return int(aid)

        def _body(name: str) -> int:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise KeyError(f"Body not found: {name}")
            return int(bid)

        def _geom(name: str) -> int:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise KeyError(f"Geom not found: {name}")
            return int(gid)

        arm_q_min = np.array(
            [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j), 0] for j in ARM_JOINTS],
            dtype=np.float64,
        )
        arm_q_max = np.array(
            [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j), 1] for j in ARM_JOINTS],
            dtype=np.float64,
        )
        obj_bodies = {n: _body(n) for n in MOVABLE_OBJECT_NAMES}
        obj_qpos = {n: _jnt_qpos(f"{n}_free") for n in MOVABLE_OBJECT_NAMES}

        return cls(
            arm_qpos=[_jnt_qpos(j) for j in ARM_JOINTS],
            arm_dof=[_jnt_dof(j) for j in ARM_JOINTS],
            arm_act=[_act(j) for j in ARM_JOINTS],
            grip_qpos=_jnt_qpos(GRIPPER_JOINT),
            grip_act=_act(GRIPPER_JOINT),
            arm_q_min=arm_q_min,
            arm_q_max=arm_q_max,
            ee_site_id=int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)),
            pinch_site_id=int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PINCH_SITE_NAME)),
            drawer_qpos=_jnt_qpos("drawer_slide"),
            lid_qpos=_jnt_qpos("lid_hinge"),
            button_qpos=_jnt_qpos("button_slide"),
            switch_qpos=_jnt_qpos("switch_hinge"),
            button_led_geom=_geom("button_led"),
            switch_led_geom=_geom("switch_led"),
            drawer_body_id=_body("drawer_body"),
            lid_body_id=_body("lid_body"),
            object_body_ids=obj_bodies,
            object_qpos_adrs=obj_qpos,
        )

    def make_ctrl(self, model: mujoco.MjModel, q_arm: np.ndarray, q_grip: float) -> np.ndarray:
        ctrl = np.zeros(model.nu, dtype=np.float64)
        for aid, qv in zip(self.arm_act, q_arm):
            ctrl[aid] = float(qv)
        ctrl[self.grip_act] = float(q_grip)
        return ctrl

    def read_arm_q(self, data: mujoco.MjData) -> np.ndarray:
        return np.array([data.qpos[qi] for qi in self.arm_qpos], dtype=np.float64)

    def read_state_lerobot(self, data: mujoco.MjData) -> np.ndarray:
        return q_rad_to_lerobot(self.read_arm_q(data), float(data.qpos[self.grip_qpos]))

    def obj_pos(self, data: mujoco.MjData, name: str) -> np.ndarray:
        return data.xpos[self.object_body_ids[name]].copy()

    def obj_up_cos(self, data: mujoco.MjData, name: str) -> float:
        """Cosine of angle between object local +Z axis and world +Z (1.0 = upright)."""
        rmat = data.xmat[self.object_body_ids[name]].reshape(3, 3)
        return float(rmat[2, 2])


def update_panel_leds(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    idx: WorkcellIndices,
    tracker: dict[str, Any],
) -> None:
    """Updates button latch state and visual LED colors on the control panel."""
    if float(data.qpos[idx.button_qpos]) >= BUTTON_PRESS_THRESH:
        tracker["button_pressed"] = True
        if tracker.get("button_press_step") is None:
            tracker["button_press_step"] = int(tracker.get("step", 0))

    if tracker.get("button_pressed", False):
        model.geom_rgba[idx.button_led_geom] = [0.10, 0.95, 0.28, 1.0]
    else:
        model.geom_rgba[idx.button_led_geom] = [0.35, 0.10, 0.10, 1.0]

    if float(data.qpos[idx.switch_qpos]) >= SWITCH_ON_THRESH:
        model.geom_rgba[idx.switch_led_geom] = [0.10, 0.95, 0.28, 1.0]
    else:
        model.geom_rgba[idx.switch_led_geom] = [0.35, 0.10, 0.10, 1.0]


def reset_workcell_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    idx: WorkcellIndices,
    state: WorkcellSceneState,
    settle_steps: int = 80,
) -> dict[str, Any]:
    """Resets robot, fixtures, and objects to `state`, settles physics, returns tracker."""
    mujoco.mj_resetData(model, data)

    # Robot park pose
    for qi, qv in zip(idx.arm_qpos, PARK_Q_ARM):
        data.qpos[qi] = float(qv)
    data.qpos[idx.grip_qpos] = 0.08
    data.ctrl[:] = idx.make_ctrl(model, PARK_Q_ARM, 0.08)

    # Fixtures initial state
    data.qpos[idx.drawer_qpos] = float(state.drawer_q)
    data.qpos[idx.lid_qpos] = float(state.lid_q)
    data.qpos[idx.button_qpos] = 0.0
    data.qpos[idx.switch_qpos] = float(state.switch_q)

    # Movable objects initial poses
    for name in MOVABLE_OBJECT_NAMES:
        x, y, z, yaw = state.object_poses[name]
        adr = idx.object_qpos_adrs[name]
        data.qpos[adr : adr + 3] = [x, y, z]
        data.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Settle objects under gravity while holding fixture initial joint targets softly
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)

    tracker: dict[str, Any] = {
        "step": 0,
        "button_pressed": False,
        "button_press_step": None,
        "tray_a_blue_step": None,
        "tray_b_yellow_step": None,
        "init_obj_poses": {n: idx.obj_pos(data, n).copy() for n in MOVABLE_OBJECT_NAMES},
    }
    update_panel_leds(model, data, idx, tracker)
    return tracker
