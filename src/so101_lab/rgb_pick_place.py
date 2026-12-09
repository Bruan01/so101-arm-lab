#!/usr/bin/env python3
"""Physical SO-101 overhead-RGB localization + IK pick-and-place controller.

Composes Google Robotics plugin helpers:
  - workspace-calibration (`calibration.py`: probe_surface_z, border_fingerprint)
  - rgb-object-localization (`rgb_localization.py`: fit_plane_homography, map_homography_xy_and_yaw)
  - pick-and-place (`grasp_helpers.py`: close_until_contact, verify_grasp)
  - MuJoCo `robotstudio_so101/so101.xml` FK/IK (identical kinematics to sim/)

Safety rules enforced (`physical_robot_safety.md` + `so101-bringup`):
  - Default max joint speed <= 0.50 rad/s (hard cap <= 0.85 rad/s), cosine-eased.
  - Safe two-step unfold/fold through cleared pre-park pose.
  - Drop-proof parking in `try/finally` + SIGINT/SIGTERM handlers before torque off.
  - Read-only `--mode check` inspects motors & camera detection without enabling torque.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import signal
import sys
import threading
import time
from typing import Any

import cv2
import mujoco
import numpy as np

# Import tested Robotics plugin helper modules.
_PLUGIN_SKILLS = pathlib.Path(
    os.path.expanduser("~/.gemini/config/plugins/robotics/skills")
)
for _sub in (
    "workspace-calibration/scripts",
    "rgb-object-localization/scripts",
    "pick-and-place/scripts",
):
  _p = str(_PLUGIN_SKILLS / _sub)
  if _p not in sys.path:
    sys.path.insert(0, _p)

import calibration as ws_cal  # noqa: E402
import grasp_helpers as gh  # noqa: E402
import rgb_localization as rgb_loc  # noqa: E402

SO101_XML = pathlib.Path(
    os.path.expanduser("~/.cache/mujoco_menagerie/robotstudio_so101/so101.xml")
)
DEFAULT_PORT = "/dev/tty.usbmodem5B901012121"
DEFAULT_CAL_FILE = pathlib.Path(".robot_calibration.json")

BODY_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_MOTORS = BODY_JOINTS + ("gripper",)
MOTOR_IDS = {name: idx for idx, name in enumerate(ALL_MOTORS, start=1)}

# Conservative real-robot limits per physical_robot_safety.md & so101-bringup.
DEFAULT_SPEED_RAD_S = 0.50
HARD_MAX_SPEED_RAD_S = 0.85
MAX_STEP_DEG = 12.0
JOINT_MARGIN_DEG = 5.0
REST_TOL_DEG = 12.0

# Feetech STS3215 registers (Protocol 0, 1 Mbps).
_ADDR_MIN_POS = 9
_ADDR_MAX_POS = 11
_ADDR_MAX_TORQUE = 16
_ADDR_P_COEFF = 21
_ADDR_D_COEFF = 22
_ADDR_I_COEFF = 23
_ADDR_PROT_CURRENT = 28
_ADDR_OP_MODE = 33
_ADDR_OVERLOAD_TORQUE = 36
_ADDR_TORQUE_ENABLE = 40
_ADDR_GOAL_POS = 42
_ADDR_LOCK = 55
_ADDR_PRESENT_POS = 56
_ADDR_PRESENT_VOLT = 62


class SO101Kinematics:
  """MuJoCo-backed FK & damped-least-squares IK matching so101.xml."""

  def __init__(self, xml_path: pathlib.Path = SO101_XML) -> None:
    if not xml_path.is_file():
      raise FileNotFoundError(f"SO-101 MJCF not found at {xml_path}")
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)
    self.qpos_ids = [
        int(
            self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ]
        )
        for j in BODY_JOINTS
    ]
    self.dof_ids = [
        int(
            self.model.jnt_dofadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ]
        )
        for j in BODY_JOINTS
    ]
    self.ee_site_id = int(
        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    )
    self.q_min = np.array(
        [
            self.model.jnt_range[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ][0]
            for j in BODY_JOINTS
        ],
        dtype=np.float64,
    )
    self.q_max = np.array(
        [
            self.model.jnt_range[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            ][1]
            for j in BODY_JOINTS
        ],
        dtype=np.float64,
    )

  def fk_deg(self, pose_deg: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Returns (ee_pos_m, ee_rot_3x3) in robot base frame from joint degrees."""
    self.data.qpos[:] = self.model.qpos0
    for idx, j in zip(self.qpos_ids, BODY_JOINTS):
      self.data.qpos[idx] = math.radians(float(pose_deg[j]))
    mujoco.mj_kinematics(self.model, self.data)
    mujoco.mj_comPos(self.model, self.data)
    return (
        self.data.site_xpos[self.ee_site_id].copy(),
        self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy(),
    )

  def solve_topdown_ik_deg(
      self,
      pos_base_m: np.ndarray,
      bounds_deg: dict[str, tuple[float, float]],
      seed_deg: dict[str, float] | None = None,
      jaw_yaw_rad: float = 0.0,
  ) -> tuple[dict[str, float], float]:
    """Solves 0-deg vertical pitch top-down IK clamped to calibrated bounds."""
    q_lo = np.maximum(
        self.q_min,
        np.array(
            [math.radians(bounds_deg[j][0] + JOINT_MARGIN_DEG) for j in BODY_JOINTS],
            dtype=np.float64,
        ),
    )
    q_hi = np.minimum(
        self.q_max,
        np.array(
            [math.radians(bounds_deg[j][1] - JOINT_MARGIN_DEG) for j in BODY_JOINTS],
            dtype=np.float64,
        ),
    )

    pos_des = np.asarray(pos_base_m, dtype=np.float64)[:3]
    ax_ee = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    pan_hint = float(np.arctan2(pos_des[1], max(pos_des[0], 0.05)))
    pan_seed = float(np.clip(-pan_hint, q_lo[0], q_hi[0]))
    heuristic = np.array([pan_seed, 0.20, 0.35, 1.00, 0.0], dtype=np.float64)

    seeds = [
        heuristic,
        np.array([pan_seed, 0.45, 0.15, 0.95, 0.0], dtype=np.float64),
        np.array([pan_seed, -0.10, 0.70, 0.90, 0.0], dtype=np.float64),
    ]
    if seed_deg is not None:
      seeds.insert(
          0,
          np.array(
              [math.radians(float(seed_deg[j])) for j in BODY_JOINTS],
              dtype=np.float64,
          ),
      )

    jacp = np.zeros((3, self.model.nv), dtype=np.float64)
    jacr = np.zeros((3, self.model.nv), dtype=np.float64)
    eye_5 = np.eye(len(self.dof_ids), dtype=np.float64)
    best_q = heuristic.copy()
    best_err = float("inf")

    for s in seeds:
      q = np.clip(s.copy(), q_lo, q_hi)
      for _ in range(180):
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        r_cur = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        e_pos = pos_des - self.data.site_xpos[self.ee_site_id]
        e_rot = np.cross(r_cur @ ax_ee, a_des)

        yd = np.array(
            [math.cos(jaw_yaw_rad), math.sin(jaw_yaw_rad), 0.0],
            dtype=np.float64,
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
          return {
              j: math.degrees(float(qv)) for j, qv in zip(BODY_JOINTS, q)
          }, p_err

        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        j_mat = np.vstack([jacp[:, self.dof_ids], 0.30 * jacr[:, self.dof_ids]])
        err = np.concatenate([e_pos, 0.30 * e_rot])
        jjt = j_mat @ j_mat.T + (2.5e-2**2) * np.eye(6, dtype=np.float64)
        j_pinv = j_mat.T @ np.linalg.solve(jjt, np.eye(6, dtype=np.float64))
        dq = j_pinv @ err + 0.03 * ((eye_5 - j_pinv @ j_mat) @ (heuristic - q))
        step = float(np.max(np.abs(dq)))
        if step > 0.15:
          dq *= 0.15 / step
        q = np.clip(q + dq, q_lo, q_hi)

    return {
        j: math.degrees(float(qv)) for j, qv in zip(BODY_JOINTS, best_q)
    }, best_err


class SafeSO101Bus:
  """Direct Feetech STS3215 driver with speed-clamped cosine motion & safe park."""

  def __init__(self, port: str, readonly: bool = False) -> None:
    import scservo_sdk as scs  # pylint: disable=import-outside-toplevel

    self._scs = scs
    self.port = port
    self.readonly = readonly
    self.ph = scs.PortHandler(port)
    self.pk = scs.PacketHandler(0)
    self.ranges: dict[str, tuple[int, int]] = {}
    self.bounds: dict[str, tuple[float, float]] = {}
    self._last_pose: dict[str, float] | None = None
    self.rest_pose: dict[str, float] | None = None
    self.aborted = False

  def _read1(self, mid: int, addr: int) -> int:
    for _ in range(5):
      val, res, _ = self.pk.read1ByteTxRx(self.ph, mid, addr)
      if res == self._scs.COMM_SUCCESS:
        return int(val)
      time.sleep(0.005)
    raise RuntimeError(f"Motor ID {mid} timed out reading addr={addr}")

  def _read2(self, mid: int, addr: int) -> int:
    for _ in range(5):
      val, res, _ = self.pk.read2ByteTxRx(self.ph, mid, addr)
      if res == self._scs.COMM_SUCCESS:
        return int(val)
      time.sleep(0.005)
    raise RuntimeError(f"Motor ID {mid} timed out reading addr={addr}")

  def _write1(self, mid: int, addr: int, val: int) -> None:
    for _ in range(4):
      res, _ = self.pk.write1ByteTxRx(self.ph, mid, addr, int(val))
      if res == self._scs.COMM_SUCCESS:
        if addr < 40:
          time.sleep(0.012)
        return
      time.sleep(0.015)
    raise RuntimeError(f"Motor ID {mid} timed out writing addr={addr}")

  def _write2(self, mid: int, addr: int, val: int) -> None:
    for _ in range(4):
      res, _ = self.pk.write2ByteTxRx(self.ph, mid, addr, int(val))
      if res == self._scs.COMM_SUCCESS:
        if addr < 40:
          time.sleep(0.012)
        return
      time.sleep(0.015)
    raise RuntimeError(f"Motor ID {mid} timed out writing addr={addr}")

  def _ensure_eeprom(self, mid: int, items: list[tuple[int, int, int]]) -> None:
    pending = []
    for addr, width, desired in items:
      curr = self._read1(mid, addr) if width == 1 else self._read2(mid, addr)
      if curr != desired:
        pending.append((addr, width, desired))
    if not pending:
      return
    self._write1(mid, _ADDR_LOCK, 0)
    try:
      for addr, width, desired in pending:
        if width == 1:
          self._write1(mid, addr, desired)
        else:
          self._write2(mid, addr, desired)
    finally:
      self._write1(mid, _ADDR_LOCK, 1)

  def _ticks_to_pose(self, ticks: dict[str, int]) -> dict[str, float]:
    pose: dict[str, float] = {}
    for j in BODY_JOINTS:
      r_min, r_max = self.ranges[j]
      mid = 0.5 * (r_min + r_max)
      pose[j] = (float(ticks[j]) - mid) * 360.0 / 4095.0
    g_min, g_max = self.ranges["gripper"]
    g_val = ((float(ticks["gripper"]) - g_min) / max(g_max - g_min, 1)) * 100.0
    pose["gripper"] = max(0.0, min(100.0, g_val))
    return pose

  def _pose_to_ticks(self, pose: dict[str, float]) -> dict[str, int]:
    ticks: dict[str, int] = {}
    for j in BODY_JOINTS:
      r_min, r_max = self.ranges[j]
      mid = 0.5 * (r_min + r_max)
      raw = int(round(mid + float(pose[j]) * 4095.0 / 360.0))
      ticks[j] = max(0, min(4095, raw))
    g_min, g_max = self.ranges["gripper"]
    frac = max(0.0, min(100.0, float(pose["gripper"]))) / 100.0
    ticks["gripper"] = max(
        0, min(4095, int(round(g_min + frac * (g_max - g_min))))
    )
    return ticks

  def connect(self) -> dict[str, float]:
    if not self.ph.openPort():
      raise RuntimeError(f"Failed to open serial port {self.port}")
    if not self.ph.setBaudRate(1_000_000):
      self.ph.closePort()
      raise RuntimeError(f"Failed to set 1 Mbps baud on {self.port}")

    raw_ticks: dict[str, int] = {}
    voltages: dict[str, float] = {}
    for name, mid in MOTOR_IDS.items():
      raw_ticks[name] = self._read2(mid, _ADDR_PRESENT_POS)
      voltages[name] = self._read1(mid, _ADDR_PRESENT_VOLT) / 10.0
      self.ranges[name] = (
          self._read2(mid, _ADDR_MIN_POS),
          self._read2(mid, _ADDR_MAX_POS),
      )

    for j in BODY_JOINTS:
      r_min, r_max = self.ranges[j]
      half = ((r_max - r_min) / 2.0) * 360.0 / 4095.0
      self.bounds[j] = (-half, half)
    self.bounds["gripper"] = (0.0, 100.0)

    print(
        f"[SO101] Connected on {self.port} "
        f"(voltage {min(voltages.values()):.1f}-{max(voltages.values()):.1f}V, "
        f"readonly={self.readonly})"
    )

    if not self.readonly:
      for name, mid in MOTOR_IDS.items():
        self._write1(mid, _ADDR_TORQUE_ENABLE, 0)
        targets = [
            (_ADDR_OP_MODE, 1, 0),
            (_ADDR_P_COEFF, 1, 16),
            (_ADDR_I_COEFF, 1, 0),
            (_ADDR_D_COEFF, 1, 32),
        ]
        if name == "gripper":
          targets.extend([
              (_ADDR_MAX_TORQUE, 2, 500),
              (_ADDR_PROT_CURRENT, 2, 250),
              (_ADDR_OVERLOAD_TORQUE, 1, 25),
          ])
        self._ensure_eeprom(mid, targets)
        self._write2(mid, _ADDR_GOAL_POS, raw_ticks[name])
        self._write1(mid, _ADDR_TORQUE_ENABLE, 1)

    self.rest_pose = self._ticks_to_pose(raw_ticks)
    self._last_pose = dict(self.rest_pose)
    return dict(self.rest_pose)

  def read_pose(self) -> dict[str, float]:
    raw = {
        name: self._read2(mid, _ADDR_PRESENT_POS)
        for name, mid in MOTOR_IDS.items()
    }
    pose = self._ticks_to_pose(raw)
    self._last_pose = pose
    return pose

  def send_pose(self, pose: dict[str, float]) -> None:
    if self.readonly:
      return
    safe = dict(pose)
    if self._last_pose is not None:
      for j in ALL_MOTORS:
        delta = safe[j] - self._last_pose[j]
        if abs(delta) > MAX_STEP_DEG:
          safe[j] = self._last_pose[j] + math.copysign(MAX_STEP_DEG, delta)
    ticks = self._pose_to_ticks(safe)
    for name, mid in MOTOR_IDS.items():
      self._write2(mid, _ADDR_GOAL_POS, ticks[name])
    self._last_pose = safe

  def move_smooth(
      self,
      target_pose: dict[str, float],
      *,
      max_speed_rad_s: float = DEFAULT_SPEED_RAD_S,
      hz: float = 30.0,
      min_duration_s: float = 0.5,
      allow_abort: bool = True,
  ) -> None:
    """Cosine-eased zero-endpoint-velocity motion bounded by max_speed_rad_s."""
    start = self.read_pose()
    end = dict(start)
    end.update(target_pose)
    speed_deg_s = math.degrees(min(max_speed_rad_s, HARD_MAX_SPEED_RAD_S))
    max_delta = max(abs(end[j] - start[j]) for j in ALL_MOTORS)
    if max_delta < 0.25:
      return
    dur = max(min_duration_s, (math.pi / 2.0) * max_delta / max(speed_deg_s * 0.9, 5.0))
    steps = max(
        3,
        int(round(dur * hz)),
        int(math.ceil((math.pi / 2.0) * max_delta / (MAX_STEP_DEG * 0.8))),
    )
    dt = 1.0 / hz
    for k in range(1, steps + 1):
      if allow_abort and self.aborted:
        raise KeyboardInterrupt("Motion aborted by signal")
      t0 = time.monotonic()
      ease = 0.5 * (1.0 - math.cos(math.pi * (k / steps)))
      wp = {j: start[j] + (end[j] - start[j]) * ease for j in ALL_MOTORS}
      self.send_pose(wp)
      rem = dt - (time.monotonic() - t0)
      if rem > 0:
        time.sleep(rem)

  def pre_park_pose(self) -> dict[str, float]:
    assert self.rest_pose is not None
    raw = {
        "shoulder_pan": self.rest_pose["shoulder_pan"],
        "shoulder_lift": -48.0,
        "elbow_flex": 48.0,
        "wrist_flex": 20.0,
        "wrist_roll": 0.0,
        "gripper": self.rest_pose["gripper"],
    }
    out = {}
    for j in BODY_JOINTS:
      lo, hi = self.bounds[j]
      out[j] = max(min(lo + JOINT_MARGIN_DEG, 0.0), min(max(hi - JOINT_MARGIN_DEG, 0.0), raw[j]))
    out["gripper"] = max(0.0, min(100.0, float(raw["gripper"])))
    return out

  def safe_park_and_close(self) -> None:
    """Guard-proof two-step parking before disabling motor torque."""
    disable_torque = self.readonly
    try:
      if not self.readonly and self.rest_pose is not None:
        curr = self.read_pose()
        err = max(abs(curr[j] - self.rest_pose[j]) for j in BODY_JOINTS)
        if err > 2.5:
          print(f"[SO101] Safe-parking via pre-park (max delta={err:.1f} deg)...")
          self.move_smooth(
              self.pre_park_pose(),
              max_speed_rad_s=0.45,
              min_duration_s=1.0,
              allow_abort=False,
          )
          self.move_smooth(
              self.rest_pose,
              max_speed_rad_s=0.40,
              min_duration_s=1.2,
              allow_abort=False,
          )
          time.sleep(0.25)
        final_pose = self.read_pose()
        final_err = max(
            abs(final_pose[j] - self.rest_pose[j]) for j in BODY_JOINTS
        )
        if final_err <= REST_TOL_DEG:
          print(f"[SO101] Parked cleanly (err={final_err:.2f} deg). Torque OFF.")
          disable_torque = True
        else:
          print(
              f"[SO101] WARNING: park residual {final_err:.1f} deg >"
              f" {REST_TOL_DEG} deg — keeping torque ON to prevent drop."
          )
    finally:
      if disable_torque and not self.readonly:
        for mid in MOTOR_IDS.values():
          try:
            self._write1(mid, _ADDR_TORQUE_ENABLE, 0)
          except Exception:  # pylint: disable=broad-exception-caught
            pass
      self.ph.closePort()


def capture_fresh_frame(cap: cv2.VideoCapture, flush: int = 8) -> np.ndarray:
  """Flushes stale OS camera buffers and returns one fresh BGR frame."""
  frame = None
  for _ in range(flush):
    ok, f = cap.read()
    if ok and f is not None:
      frame = f
    time.sleep(0.02)
  if frame is None:
    raise RuntimeError("Failed to read frame from camera.")
  return frame


def detect_green_cube_and_mat(
    bgr: np.ndarray,
) -> dict[str, Any]:
  """Segments the green cube and black matte desk mat from the overhead frame."""
  h, w = bgr.shape[:2]
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

  # Exclude left wall (u < 0.25*W) and top floor/chair region (v < 0.24*H).
  desk_roi = np.zeros((h, w), dtype=np.uint8)
  desk_roi[int(0.24 * h) : int(0.98 * h), int(0.25 * w) : int(0.96 * w)] = 255

  # Green cube in HSV: hue 38..92, moderate-high saturation.
  green_mask = cv2.inRange(
      hsv, np.array([38, 45, 35]), np.array([92, 255, 255])
  )
  green_mask = cv2.bitwise_and(green_mask, desk_roi)
  kernel = np.ones((5, 5), np.uint8)
  green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
  green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

  cube_uv = None
  cube_area = 0.0
  cnts, _ = cv2.findContours(
      green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  for c in cnts:
    area = float(cv2.contourArea(c))
    if 120.0 <= area <= 12000.0 and area > cube_area:
      m = cv2.moments(c)
      if m["m00"] > 0:
        cube_uv = (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))
        cube_area = area

  # Matte black mat: exposure- & AWB-invariant dark segmentation relative to
  # wood desk brightness (avoids HSV V<=78 / S<=95 knife-edge failures when
  # camera auto-exposure or cool white-balance shifts).
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
  chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
  roi_gray = gray[desk_roi > 0]
  desk_p75 = float(np.percentile(roi_gray, 75))
  otsu_t, _ = cv2.threshold(
      roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
  )
  dark_thr = min(float(otsu_t), 0.72 * desk_p75, 145.0)
  black_mask = (
      (gray < dark_thr)
      & (chroma < 75)
      & (desk_roi > 0)
      & (green_mask == 0)
  ).astype(np.uint8) * 255
  black_mask = cv2.morphologyEx(
      black_mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)
  )
  black_mask = cv2.morphologyEx(
      black_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)
  )

  mat_uv = None
  mat_area = 0.0
  mcnts, _ = cv2.findContours(
      black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  for c in mcnts:
    area = float(cv2.contourArea(c))
    if area <= 6000.0 or area <= mat_area:
      continue
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
    if area / hull_area < 0.65:
      continue
    c_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(c_mask, [c], -1, 255, -1)
    if float(np.median(gray[c_mask > 0])) >= 0.72 * desk_p75:
      continue
    m = cv2.moments(c)
    if m["m00"] > 0:
      mat_uv = (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))
      mat_area = area

  return {
      "cube_uv": cube_uv,
      "cube_area": cube_area,
      "mat_uv": mat_uv,
      "mat_area": mat_area,
  }


# Multi-color HSV ranges tuned for light yellow-tan wood desk (wood H~20, S~45).
# Yellow requires S >= 105 so warm wood grain never false-triggers.
COLOR_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "yellow": [((18, 105, 85), (37, 255, 255))],
    "green": [((38, 45, 35), (92, 255, 255))],
    "red": [((0, 105, 50), (9, 255, 255)), ((168, 105, 50), (180, 255, 255))],
}
COLOR_DRAW_BGR: dict[str, tuple[int, int, int]] = {
    "yellow": (0, 230, 255),
    "green": (0, 255, 0),
    "red": (40, 40, 255),
}


def detect_colored_cubes_and_mat(
    bgr: np.ndarray,
    colors: tuple[str, ...] = ("yellow", "green", "red"),
) -> dict[str, Any]:
  """Detects yellow/green/red ~28 mm cubes (with yaw) and dark mat/box region.

  Returns:
    {
      "blocks": {color: [{"uv": (u, v), "area": float, "yaw_deg": float}, ...]},
      "mat_uv": (u, v) | None,
      "mat_area": float,
    }
  """
  h, w = bgr.shape[:2]
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  desk_roi = np.zeros((h, w), dtype=np.uint8)
  desk_roi[int(0.24 * h) : int(0.98 * h), int(0.25 * w) : int(0.96 * w)] = 255
  # Exclude the SO-101 robot base / orange C-clamp footprint at top-right.
  desk_roi[: int(0.38 * h), int(0.60 * w) :] = 0

  k5 = np.ones((5, 5), np.uint8)
  blocks: dict[str, list[dict[str, Any]]] = {}
  all_color_mask = np.zeros((h, w), dtype=np.uint8)

  for color in colors:
    ranges = COLOR_HSV_RANGES.get(color)
    if not ranges:
      raise ValueError(
          f"Unsupported color '{color}'. Supported: {sorted(COLOR_HSV_RANGES)}"
      )
    mask = np.zeros((h, w), dtype=np.uint8)
    for lo, hi in ranges:
      mask = cv2.bitwise_or(
          mask, cv2.inRange(hsv, np.array(lo), np.array(hi))
      )
    mask = cv2.bitwise_and(mask, desk_roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    all_color_mask = cv2.bitwise_or(all_color_mask, mask)

    found: list[dict[str, Any]] = []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
      area = float(cv2.contourArea(c))
      if not (220.0 <= area <= 12000.0):
        continue
      hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
      if area / hull_area < 0.65:
        continue
      (_, _), (rw, rh), angle = cv2.minAreaRect(c)
      if min(rw, rh) < 6.0:
        continue
      aspect = max(rw, rh) / max(min(rw, rh), 1e-6)
      if aspect > 2.3:
        continue
      m = cv2.moments(c)
      if m["m00"] <= 0:
        continue
      uv = (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))
      # Fold square symmetry into [-45, +45] deg.
      yaw_deg = ((float(angle) + 45.0) % 90.0) - 45.0
      found.append({"uv": uv, "area": area, "yaw_deg": yaw_deg})
    found.sort(key=lambda item: item["area"], reverse=True)
    blocks[color] = found

  # Reuse exposure- & AWB-invariant dark mat segmentation, excluding all cubes.
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
  chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
  roi_gray = gray[desk_roi > 0]
  desk_p75 = float(np.percentile(roi_gray, 75))
  otsu_t, _ = cv2.threshold(
      roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
  )
  dark_thr = min(float(otsu_t), 0.72 * desk_p75, 145.0)
  black_mask = (
      (gray < dark_thr)
      & (chroma < 75)
      & (desk_roi > 0)
      & (all_color_mask == 0)
  ).astype(np.uint8) * 255
  black_mask = cv2.morphologyEx(
      black_mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)
  )
  black_mask = cv2.morphologyEx(
      black_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)
  )

  mat_uv = None
  mat_area = 0.0
  mcnts, _ = cv2.findContours(
      black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  for c in mcnts:
    area = float(cv2.contourArea(c))
    if area <= 6000.0 or area <= mat_area:
      continue
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
    if area / hull_area < 0.65:
      continue
    c_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(c_mask, [c], -1, 255, -1)
    if float(np.median(gray[c_mask > 0])) >= 0.72 * desk_p75:
      continue
    m = cv2.moments(c)
    if m["m00"] > 0:
      mat_uv = (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))
      mat_area = area

  return {"blocks": blocks, "mat_uv": mat_uv, "mat_area": mat_area}


def draw_detection_overlay(
    bgr: np.ndarray, det: dict[str, Any], out_path: pathlib.Path
) -> None:
  vis = bgr.copy()
  if "blocks" in det:
    for color, items in det["blocks"].items():
      bgr_c = COLOR_DRAW_BGR.get(color, (0, 255, 0))
      for idx, item in enumerate(items[:2]):
        u, v = int(round(item["uv"][0])), int(round(item["uv"][1]))
        tag = f"{color.upper()}" if idx == 0 else f"{color.upper()}#{idx+1}"
        cv2.circle(vis, (u, v), 10, bgr_c, 2)
        cv2.putText(
            vis, f"{tag} ({u},{v})", (u + 12, v),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, bgr_c, 2,
        )
  elif det.get("cube_uv") is not None:
    u, v = int(round(det["cube_uv"][0])), int(round(det["cube_uv"][1]))
    cv2.circle(vis, (u, v), 10, (0, 255, 0), 2)
    cv2.putText(
        vis, f"CUBE ({u},{v})", (u + 12, v),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
    )
  if det.get("mat_uv") is not None:
    u, v = int(round(det["mat_uv"][0])), int(round(det["mat_uv"][1]))
    cv2.circle(vis, (u, v), 12, (0, 200, 255), 2)
    cv2.putText(
        vis, f"MAT ({u},{v})", (u + 12, v),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2,
    )
  out_path.parent.mkdir(parents=True, exist_ok=True)
  cv2.imwrite(str(out_path), vis)


def open_camera(cam_index: int) -> cv2.VideoCapture:
  cap = cv2.VideoCapture(cam_index)
  cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
  cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
  if not cap.isOpened():
    raise RuntimeError(f"Failed to open camera index {cam_index}")
  # Actively drain ~15 frames so macOS AVFoundation / UVC auto-exposure and
  # auto-white-balance converge before the first detection frame is captured.
  for _ in range(15):
    cap.read()
    time.sleep(0.03)
  return cap


def _resolve_video_path(
    args: argparse.Namespace, mode_tag: str
) -> pathlib.Path | None:
  """Returns output MP4 path for automatic rollout recording, or None if disabled."""
  if getattr(args, "no_record_video", False):
    return None
  if getattr(args, "video_out", None):
    return pathlib.Path(args.video_out)
  video_dir = pathlib.Path(getattr(args, "video_dir", "outputs/videos"))
  stamp = time.strftime("%Y%m%d_%H%M%S")
  return video_dir / f"{mode_tag}_{stamp}.mp4"


class CameraRecorder:
  """Single-reader camera wrapper that records 1.0x real-time H.264 MP4 video.

  Owns all `cap.read()` calls in one background thread so main-thread
  `grab_fresh_frame()` never races with AVFoundation/OpenCV while video frames
  stream continuously throughout arm motion and safe-parking.
  """

  def __init__(
      self,
      cap: cv2.VideoCapture,
      video_path: pathlib.Path | None = None,
      fps: float = 20.0,
  ) -> None:
    self.cap = cap
    self.video_path = video_path
    self.fps = max(5.0, float(fps))
    self.codec_used = ""
    self.frames_written = 0

    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)
    self._latest_frame: np.ndarray | None = None
    self._frame_seq = 0
    self._label = "INIT"
    self._stop = False
    self._t0 = time.monotonic()
    self._writer: cv2.VideoWriter | None = None

    # Prime first frame so dimensions are known before opening VideoWriter.
    first = capture_fresh_frame(cap, flush=3)
    self._latest_frame = first
    self._frame_seq = 1
    h, w = first.shape[:2]

    if self.video_path is not None:
      self.video_path.parent.mkdir(parents=True, exist_ok=True)
      for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(self.video_path),
            cv2.VideoWriter_fourcc(*fourcc),
            self.fps,
            (w, h),
        )
        if writer.isOpened():
          self._writer = writer
          self.codec_used = fourcc
          break
        writer.release()
      if self._writer is None:
        print(
            f"[VIDEO] WARNING: could not open VideoWriter for {self.video_path}; "
            "continuing without video recording."
        )
      else:
        print(
            f"[VIDEO] Recording started -> {self.video_path} "
            f"({w}x{h} @ {self.fps:.0f} fps, {self.codec_used})"
        )

    self._thread = threading.Thread(
        target=self._run, name="so101-camera-recorder", daemon=True
    )
    self._thread.start()

  def set_label(self, label: str) -> None:
    with self._lock:
      self._label = label

  def grab_fresh_frame(
      self, wait_frames: int = 4, timeout_s: float = 3.0
  ) -> np.ndarray:
    """Waits for `wait_frames` fresh camera captures and returns raw BGR copy."""
    deadline = time.monotonic() + timeout_s
    with self._cond:
      target_seq = self._frame_seq + max(1, int(wait_frames))
      while self._frame_seq < target_seq and not self._stop:
        rem = deadline - time.monotonic()
        if rem <= 0:
          break
        self._cond.wait(timeout=rem)
      if self._latest_frame is None:
        raise RuntimeError("No camera frame available from CameraRecorder.")
      return self._latest_frame.copy()

  def _annotate_hud(self, bgr: np.ndarray, label: str, elapsed_s: float) -> np.ndarray:
    vis = bgr.copy()
    mins = int(elapsed_s // 60)
    secs = elapsed_s - 60 * mins
    hud = f"REC {mins:02d}:{secs:04.1f} | {label}"
    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 18 + 10 * len(hud)), 34), (18, 18, 22), -1)
    cv2.circle(vis, (20, 21), 5, (40, 40, 240), -1)
    cv2.putText(
        vis,
        hud,
        (32, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    return vis

  def _run(self) -> None:
    period = 1.0 / self.fps
    next_write_t = time.monotonic()
    while not self._stop:
      ok, frame = self.cap.read()
      now = time.monotonic()
      if ok and frame is not None:
        with self._cond:
          self._latest_frame = frame
          self._frame_seq += 1
          label = self._label
          self._cond.notify_all()

        if self._writer is not None and now >= next_write_t:
          # Pace writes to wall-clock time so playback is exact 1.0x speed.
          hud_frame = self._annotate_hud(frame, label, now - self._t0)
          catchup = 0
          while now >= next_write_t and catchup < 3:
            self._writer.write(hud_frame)
            self.frames_written += 1
            next_write_t += period
            catchup += 1
          if now > next_write_t:
            next_write_t = now + period
      else:
        time.sleep(0.01)

  def close(self) -> None:
    if self._stop:
      return
    self._stop = True
    with self._cond:
      self._cond.notify_all()
    if self._thread.is_alive():
      self._thread.join(timeout=3.0)
    if self._writer is not None:
      self._writer.release()
      self._writer = None
      dur_s = self.frames_written / self.fps
      print(
          f"[VIDEO] Saved rollout video -> {self.video_path} "
          f"({self.frames_written} frames, {dur_s:.1f} s, {self.codec_used})"
      )
    self.cap.release()


def cmd_check(args: argparse.Namespace) -> None:
  """Read-only hardware & multi-color perception check (torque stays OFF)."""
  kin = SO101Kinematics()
  bus = SafeSO101Bus(args.port, readonly=True)
  try:
    pose = bus.connect()
    ee_pos, _ = kin.fk_deg(pose)
    print("[CHECK] Current pose (deg):", {k: round(v, 1) for k, v in pose.items()})
    print("[CHECK] Calibrated bounds (deg):", {k: (round(v[0], 1), round(v[1], 1)) for k, v in bus.bounds.items()})
    print(f"[CHECK] Current MuJoCo FK gripperframe: {ee_pos.round(4).tolist()} m")
  finally:
    bus.safe_park_and_close()

  cap = open_camera(args.camera)
  try:
    frame = capture_fresh_frame(cap)
    det = detect_colored_cubes_and_mat(frame)
    out = pathlib.Path(args.preview_out)
    draw_detection_overlay(frame, det, out)
    summary = {
        c: (
            {
                "uv": tuple(round(v, 1) for v in items[0]["uv"]),
                "area": round(items[0]["area"], 0),
                "yaw_deg": round(items[0]["yaw_deg"], 1),
            }
            if items
            else None
        )
        for c, items in det["blocks"].items()
    }
    print(f"[CHECK] Multi-color blocks: {summary}")
    print(f"[CHECK] Dark mat: uv={det['mat_uv']}, area={det['mat_area']:.0f}")
    print(f"[CHECK] Saved annotated preview -> {out}")
  finally:
    cap.release()


def cmd_calibrate(args: argparse.Namespace) -> None:
  """Probes table Z (`probe_surface_z`), gripper empty_closed, and 5-pt homography H."""
  kin = SO101Kinematics()
  bus = SafeSO101Bus(args.port, readonly=False)
  cap = open_camera(args.camera)

  def _on_sig(signum: int, _frame: Any) -> None:
    bus.aborted = True
    print(f"\n[SO101] Signal {signum} received — aborting cleanly...")

  prev_int = signal.signal(signal.SIGINT, _on_sig)
  prev_term = signal.signal(signal.SIGTERM, _on_sig)
  try:
    bus.connect()
    bg_frame = capture_fresh_frame(cap)
    fp = ws_cal.border_fingerprint(bg_frame)

    # 1. Safe unfold via pre-park to clear hover pose.
    bus.move_smooth(bus.pre_park_pose(), max_speed_rad_s=0.45)

    # Measure empty_closed gripper reading in mid-air.
    bus.move_smooth({"gripper": 80.0}, max_speed_rad_s=0.6, min_duration_s=0.5)
    bus.move_smooth({"gripper": 2.0}, max_speed_rad_s=0.5, min_duration_s=0.7)
    time.sleep(0.25)
    empty_closed = float(bus.read_pose()["gripper"])
    print(f"[CAL] Measured gripper_empty_closed = {empty_closed:.2f}%")

    # 2. Guarded compliant surface-height probe over clear center wood desk.
    probe_x, probe_y = 0.20, -0.04
    seed = bus.read_pose()

    def _move_z(z_m: float) -> None:
      nonlocal seed
      q_deg, err = kin.solve_topdown_ik_deg(
          np.array([probe_x, probe_y, z_m]), bus.bounds, seed_deg=seed
      )
      if err > 0.02:
        raise RuntimeError(f"Probe IK err={err:.4f}m at z={z_m:.4f}m")
      q_deg["gripper"] = max(empty_closed, 5.0)
      bus.move_smooth(q_deg, max_speed_rad_s=0.35, min_duration_s=0.25)
      time.sleep(0.08)
      seed = bus.read_pose()

    def _read_z_fk() -> float:
      pos, _ = kin.fk_deg(bus.read_pose())
      return float(pos[2])

    def _move_z_logged(z_m: float) -> None:
      _move_z(z_m)
      zf = _read_z_fk()
      print(f"  [PROBE] z_cmd={z_m:+.4f} m -> z_fk={zf:+.4f} m (err={zf - z_m:+.4f} m)")

    if args.surface_z is not None:
      surface_z = float(args.surface_z)
      surface_z_cmd = surface_z
      z_info = {
          "surface_z": surface_z,
          "surface_z_cmd": surface_z_cmd,
          "free_air_droop_z": 0.0,
          "steps": 0,
      }
      print(f"[CAL] Using user-specified surface_z = {surface_z:+.4f} m")
    else:
      print("[CAL] Running guarded surface_z probe (12V stiff mode, step=3mm)...")
      z_info = ws_cal.probe_surface_z(
          _move_z_logged,
          _read_z_fk,
          z_start=0.030,
          z_min=-0.070,
          mode="stiff",
          step_m=0.003,
          min_upward_err_m=0.002,
          stall_steps=2,
          retreat_m=0.06,
      )
      surface_z = float(z_info["surface_z"])
      surface_z_cmd = float(z_info["surface_z_cmd"])
      print(f"[CAL] Surface Z result: {z_info}")

    # 3. 5-point planar homography calibration spanning both cube & black mat.
    z_cal = surface_z_cmd + 0.015
    cal_xy = [
        (0.17, -0.14),
        (0.25, -0.14),
        (0.25, 0.01),
        (0.17, 0.01),
        (0.21, -0.06),
    ]
    pts_uv: list[list[float]] = []
    pts_xy: list[list[float]] = []
    h_img, w_img = bg_frame.shape[:2]
    cal_roi = np.zeros((h_img, w_img), dtype=np.uint8)
    cal_roi[int(0.22 * h_img) : int(0.98 * h_img), int(0.22 * w_img) : int(0.90 * w_img)] = 255
    cal_vis = bg_frame.copy()

    for px, py in cal_xy:
      q_deg, err = kin.solve_topdown_ik_deg(
          np.array([px, py, z_cal]), bus.bounds, seed_deg=seed
      )
      if err > 0.015:
        print(f"[CAL] Skip ({px:.2f}, {py:.2f}) due to IK err={err:.3f}m")
        continue
      q_deg["gripper"] = 75.0
      bus.move_smooth(q_deg, max_speed_rad_s=0.45, min_duration_s=0.8)
      time.sleep(0.25)
      img_open = capture_fresh_frame(cap, flush=6)
      bus.move_smooth({"gripper": max(empty_closed + 2.0, 8.0)}, max_speed_rad_s=0.6, min_duration_s=0.5)
      time.sleep(0.25)
      img_closed = capture_fresh_frame(cap, flush=6)

      actual_pos, _ = kin.fk_deg(bus.read_pose())
      diff = cv2.absdiff(
          cv2.cvtColor(img_open, cv2.COLOR_BGR2GRAY),
          cv2.cvtColor(img_closed, cv2.COLOR_BGR2GRAY),
      )
      _, th = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
      th = cv2.bitwise_and(th, cal_roi)
      th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
      th = cv2.morphologyEx(th, cv2.MORPH_DILATE, np.ones((5, 5), np.uint8))
      cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
      best_c = max(cnts, key=cv2.contourArea, default=None)
      if best_c is None or cv2.contourArea(best_c) < 30.0:
        print(f"[CAL] WARNING: weak jaw motion diff at ({px:.2f},{py:.2f}); skipping")
        continue
      m = cv2.moments(best_c)
      if m["m00"] <= 0:
        continue
      u_px, v_px = float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])
      pts_uv.append([u_px, v_px])
      pts_xy.append([float(actual_pos[0]), float(actual_pos[1])])
      cv2.circle(cal_vis, (int(round(u_px)), int(round(v_px))), 7, (0, 255, 255), 2)
      cv2.putText(
          cal_vis,
          f"{len(pts_uv)}:({actual_pos[0]:.2f},{actual_pos[1]:.2f})",
          (int(round(u_px)) + 8, int(round(v_px))),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.45,
          (0, 255, 255),
          1,
      )
      seed = bus.read_pose()
      print(
          f"[CAL] Point {len(pts_uv)} uv=({u_px:.1f}, {v_px:.1f}) <-> "
          f"xy=({actual_pos[0]:.4f}, {actual_pos[1]:.4f}) m"
      )

    cal_vis_path = pathlib.Path(args.preview_out).with_name("rgb_cal_points.jpg")
    cal_vis_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cal_vis_path), cal_vis)
    print(f"[CAL] Saved calibration point overlay -> {cal_vis_path}")

    if len(pts_uv) < 4:
      raise RuntimeError(
          f"Only {len(pts_uv)} valid homography points found (need >= 4)."
      )
    h_mat = rgb_loc.fit_plane_homography(np.array(pts_uv), np.array(pts_xy))

    cal_data = ws_cal.load_calibration(args.cal_file)
    cal_data.update({
        "robot": "so101_follower",
        "port": args.port,
        "camera_index": args.camera,
        "camera_wh": [640, 480],
        "border_fingerprint": fp,
        "surface_z": surface_z,
        "surface_z_cmd": surface_z_cmd,
        "free_air_droop_z": float(z_info["free_air_droop_z"]),
        "gripper_empty_closed": empty_closed,
        "gripper_open_cmd": 82.0,
        "gripper_closed_cmd": max(0.0, empty_closed - 2.0),
        "homography_uv_to_xy": h_mat,
        "homography_z_cal": z_cal,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    ws_cal.save_calibration(args.cal_file, cal_data)
    print(f"[CAL] Saved workspace calibration -> {args.cal_file}")
  finally:
    cap.release()
    bus.safe_park_and_close()
    signal.signal(signal.SIGINT, prev_int)
    signal.signal(signal.SIGTERM, prev_term)


def fit_affine_homography(
    pts_uv: np.ndarray, pts_xy: np.ndarray
) -> list[list[float]]:
  """Fits a singularity-free 6-DoF affine UV->XY mapping embedded in 3x3 H.

  For a 90-degree overhead camera over a flat tabletop, affine avoids the
  0-DoF 4-point projective horizon blowup while exposing true mm residuals.
  """
  uv = np.asarray(pts_uv, dtype=np.float64)
  xy = np.asarray(pts_xy, dtype=np.float64)
  a_mat = np.hstack([uv, np.ones((len(uv), 1), dtype=np.float64)])
  coef, _, _, _ = np.linalg.lstsq(a_mat, xy, rcond=None)  # (3, 2)
  h_mat = np.eye(3, dtype=np.float64)
  h_mat[:2, :] = coef.T
  return h_mat.tolist()


def cmd_cal_touch(args: argparse.Namespace) -> None:
  """Zero-torque 4-point touch calibration (mm-accurate, zero shadow bias).

  For each of 4 wide rectangular corners on the desk:
    1. Place the green cube on the spot (arm folded back) -> press Enter to capture (u, v).
    2. Gently guide the limp arm so its fingertips straddle the green cube vertically -> press Enter to record FK (x, y, z).
  Fits a singularity-free 6-DoF affine 3x3 H and grasp Z with live tilt & residual checks.
  """
  kin = SO101Kinematics()
  bus = SafeSO101Bus(args.port, readonly=True)
  cap = open_camera(args.camera)
  spot_hints = [
      "点 1/4：绿方块放【右下方（当前黄方块偏下区域）】",
      "点 2/4：绿方块放【右上方（当前黄方块位置，距点 1 至少 8 cm）】",
      "点 3/4：绿方块放【左上方（当前红方块/盒子上方区域）】",
      "点 4/4：绿方块放【左下方（当前红方块偏下/黑垫子中下部，距点 3 至少 8 cm）】",
  ]
  pts_uv: list[list[float]] = []
  pts_xy: list[list[float]] = []
  pts_z: list[float] = []
  try:
    bus.connect()
    # Explicitly disable torque so human can guide the arm smoothly.
    for mid in MOTOR_IDS.values():
      bus._write1(mid, _ADDR_TORQUE_ENABLE, 0)

    cal_vis = None
    fp = None
    for idx, hint in enumerate(spot_hints, start=1):
      print(f"\n=== {hint} ===")
      while True:
        input(
            "  [A] 把从臂折回停靠位、绿方块放到该点、人手退出画面 -> 按 Enter 拍照识别方块: "
        )
        frame = capture_fresh_frame(cap, flush=8)
        if fp is None:
          fp = ws_cal.border_fingerprint(frame)
          cal_vis = frame.copy()
        det = detect_green_cube_and_mat(frame)
        if det["cube_uv"] is not None:
          u_px, v_px = det["cube_uv"]
          too_close = any(
              math.hypot(u_px - pu, v_px - pv) < 48.0 for pu, pv in pts_uv
          )
          if too_close:
            print(
                f"  [提示] 点 uv=({u_px:.1f},{v_px:.1f}) 离前面已采点太近 (<48 px)，"
                "请把绿方块挪开至少 6-8 cm 再按 Enter。"
            )
            continue
          print(f"  -> 识别到绿方块 uv=({u_px:.1f}, {v_px:.1f}), area={det['cube_area']:.0f}")
          break
        print("  [重试] 没识别到绿方块，确认光线和方块在桌面内后再按 Enter。")

      while True:
        input(
            "  [B] 用手轻扶从臂，让两片夹爪【严格垂直向下】刚好卡住绿方块两侧 -> 按 Enter 记录坐标: "
        )
        pose = bus.read_pose()
        pos_fk, _ = kin.fk_deg(pose)
        if pts_z and abs(float(pos_fk[2]) - pts_z[0]) > 0.016:
          ans = input(
              f"  [警告] 本点 Z={pos_fk[2]:+.4f} m 与第 1 点 ({pts_z[0]:+.4f} m) 差 "
              f"{abs(float(pos_fk[2]) - pts_z[0])*100:.1f} cm（手腕可能歪了）。"
              "按 Enter 重新调整该点，或输入 y 强制接受: "
          ).strip().lower()
          if ans != "y":
            continue
        break

      pts_uv.append([u_px, v_px])
      pts_xy.append([float(pos_fk[0]), float(pos_fk[1])])
      pts_z.append(float(pos_fk[2]))
      print(
          f"  -> 记录 FK xyz=({pos_fk[0]:.4f}, {pos_fk[1]:.4f}, {pos_fk[2]:.4f}) m"
      )
      assert cal_vis is not None
      cv2.circle(cal_vis, (int(round(u_px)), int(round(v_px))), 8, (0, 255, 255), 2)
      cv2.putText(
          cal_vis,
          f"{idx}:({pos_fk[0]:.2f},{pos_fk[1]:.2f})",
          (int(round(u_px)) + 8, int(round(v_px))),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.45,
          (0, 255, 255),
          1,
      )

    h_mat = fit_affine_homography(np.array(pts_uv), np.array(pts_xy))
    # Verify true physical residuals (mm) and pixel scale isotropy.
    errs_mm = []
    for (u, v), (gx, gy) in zip(pts_uv, pts_xy):
      pred = rgb_loc.map_homography_xy_and_yaw(u, v, h_mat)
      errs_mm.append(float(np.hypot(pred["x_m"] - gx, pred["y_m"] - gy) * 1000.0))
    h_np = np.asarray(h_mat, dtype=np.float64)
    scale_u = float(np.hypot(h_np[0, 0], h_np[1, 0]) * 1000.0)
    scale_v = float(np.hypot(h_np[0, 1], h_np[1, 1]) * 1000.0)
    print(f"\n[CAL-TOUCH] 4 点仿射拟合真实残差 (mm): {[round(e, 2) for e in errs_mm]}")
    print(
        f"[CAL-TOUCH] 像素比例尺: scale_u={scale_u:.3f} mm/px, "
        f"scale_v={scale_v:.3f} mm/px（90°顶视应接近 ~1.0-1.2 mm/px）"
    )
    surface_z = float(np.median(pts_z))
    print(f"[CAL-TOUCH] 实测抓取高度 surface_z = {surface_z:+.4f} m (4点: {[round(z, 4) for z in pts_z]})")

    cal_vis_path = pathlib.Path(args.preview_out).with_name("rgb_cal_points.jpg")
    cal_vis_path.parent.mkdir(parents=True, exist_ok=True)
    assert cal_vis is not None
    cv2.imwrite(str(cal_vis_path), cal_vis)

    prev_cal = ws_cal.load_calibration(args.cal_file)
    empty_closed = float(prev_cal.get("gripper_empty_closed", 2.5))
    cal_data = dict(prev_cal)
    cal_data.update({
        "robot": "so101_follower",
        "port": args.port,
        "camera_index": args.camera,
        "camera_wh": [640, 480],
        "border_fingerprint": fp,
        "surface_z": surface_z,
        "surface_z_cmd": surface_z,
        "free_air_droop_z": 0.0,
        "gripper_empty_closed": empty_closed,
        "gripper_open_cmd": 82.0,
        "gripper_closed_cmd": max(0.0, empty_closed - 2.0),
        "homography_uv_to_xy": h_mat,
        "homography_z_cal": surface_z,
        "cal_pts_uv": pts_uv,
        "cal_pts_xy": pts_xy,
        "cal_pts_z": pts_z,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    ws_cal.save_calibration(args.cal_file, cal_data)
    print(f"[CAL-TOUCH] 已保存无奇点高精度标定 -> {args.cal_file} & {cal_vis_path}")
    print("[CAL-TOUCH] 记得把从臂折回停靠位，即可运行 --mode cal-box 或 --mode sequence！")
  finally:
    cap.release()
    bus.safe_park_and_close()


def cmd_pick(args: argparse.Namespace) -> None:
  """Live overhead localization + closed-loop grasp verification pick-and-place."""
  cal = ws_cal.load_calibration(args.cal_file)
  if "homography_uv_to_xy" not in cal or "surface_z_cmd" not in cal:
    raise RuntimeError(
        f"Missing calibration in {args.cal_file}. Run `--mode calibrate` first."
    )

  h_mat = np.asarray(cal["homography_uv_to_xy"], dtype=np.float64)
  surface_z_cmd = float(cal["surface_z_cmd"])
  empty_closed = float(cal["gripper_empty_closed"])
  open_cmd = float(cal.get("gripper_open_cmd", 82.0))
  closed_cmd = float(cal.get("gripper_closed_cmd", 0.0))

  kin = SO101Kinematics()
  bus = SafeSO101Bus(args.port, readonly=False)
  cap = open_camera(args.camera)
  recorder = CameraRecorder(
      cap,
      video_path=_resolve_video_path(args, "pick"),
      fps=float(args.video_fps),
  )

  def _on_sig(signum: int, _frame: Any) -> None:
    bus.aborted = True
    recorder.set_label("ABORTING / SAFE_PARK")
    print(f"\n[SO101] Signal {signum} received — retreating & parking safely...")

  prev_int = signal.signal(signal.SIGINT, _on_sig)
  prev_term = signal.signal(signal.SIGTERM, _on_sig)

  try:
    recorder.set_label("CONNECT")
    bus.connect()
    for attempt in range(1, args.max_retries + 1):
      recorder.set_label(f"PICK #{attempt} DETECT")
      # Arm is parked out of the way — capture unobstructed overhead frame.
      frame = recorder.grab_fresh_frame(wait_frames=5)
      if ws_cal.is_border_stale(
          cal["border_fingerprint"], ws_cal.border_fingerprint(frame), threshold=28.0
      ):
        print(
            "[WARN] Camera border fingerprint changed notably — re-run "
            "`--mode calibrate` if camera moved."
        )

      det = detect_green_cube_and_mat(frame)
      draw_detection_overlay(frame, det, pathlib.Path(args.preview_out))
      if det["cube_uv"] is None or det["mat_uv"] is None:
        raise RuntimeError(f"Could not detect green cube or black mat: {det}")

      cube_xy = rgb_loc.map_homography_xy_and_yaw(
          det["cube_uv"][0], det["cube_uv"][1], h_mat
      )
      mat_xy = rgb_loc.map_homography_xy_and_yaw(
          det["mat_uv"][0], det["mat_uv"][1], h_mat
      )
      pick_x, pick_y = float(cube_xy["x_m"]), float(cube_xy["y_m"])
      place_x, place_y = float(mat_xy["x_m"]), float(mat_xy["y_m"])
      print(
          f"[PICK attempt {attempt}/{args.max_retries}] "
          f"cube=({pick_x:.3f}, {pick_y:.3f}) m -> "
          f"mat=({place_x:.3f}, {place_y:.3f}) m"
      )

      z_hover = surface_z_cmd + 0.085
      z_grasp = surface_z_cmd + float(args.grasp_z_offset)
      z_place = surface_z_cmd + 0.012

      # Solve all IK waypoints upfront to fail fast before moving.
      pre_park = bus.pre_park_pose()
      q_pick_hover, e1 = kin.solve_topdown_ik_deg(
          np.array([pick_x, pick_y, z_hover]), bus.bounds, seed_deg=pre_park
      )
      q_pick_down, e2 = kin.solve_topdown_ik_deg(
          np.array([pick_x, pick_y, z_grasp]), bus.bounds, seed_deg=q_pick_hover
      )
      q_place_hover, e3 = kin.solve_topdown_ik_deg(
          np.array([place_x, place_y, z_hover]), bus.bounds, seed_deg=q_pick_hover
      )
      q_place_down, e4 = kin.solve_topdown_ik_deg(
          np.array([place_x, place_y, z_place]), bus.bounds, seed_deg=q_place_hover
      )
      if max(e1, e2, e3, e4) > 0.02:
        raise RuntimeError(
            f"Unreachable target (IK errs: {[round(x*1000,1) for x in (e1,e2,e3,e4)]} mm)"
        )

      # Execute pick sequence safely.
      recorder.set_label(f"PICK #{attempt} HOVER_PICK")
      bus.move_smooth(pre_park, max_speed_rad_s=0.45)
      q_pick_hover["gripper"] = open_cmd
      bus.move_smooth(q_pick_hover, max_speed_rad_s=0.50)
      recorder.set_label(f"PICK #{attempt} DESCEND_PICK")
      q_pick_down["gripper"] = open_cmd
      bus.move_smooth(q_pick_down, max_speed_rad_s=0.35, min_duration_s=0.9)

      # Gentle contact-based closure + post-close verification.
      recorder.set_label(f"PICK #{attempt} CLOSE_GRIP")
      grip_res = gh.close_until_contact(
          cmd_grip_fn=lambda g: bus.send_pose({**bus.read_pose(), "gripper": g}),
          read_grip_fn=lambda: float(bus.read_pose()["gripper"]),
          open_cmd=open_cmd,
          closed_cmd=closed_cmd,
          empty_closed=empty_closed,
          n_steps=18,
          settle_s=0.04,
          tol_frac=0.02,
      )
      print(f"[PICK] Post-close grasp check: {grip_res}")
      if not grip_res["grasped"]:
        recorder.set_label(f"PICK #{attempt} MISSED_RETRY")
        print("[PICK] Missed on close — retreating vertically to retry...")
        bus.move_smooth(q_pick_hover, max_speed_rad_s=0.45)
        bus.move_smooth(pre_park, max_speed_rad_s=0.45)
        bus.move_smooth(bus.rest_pose, max_speed_rad_s=0.40)
        continue

      # Lift vertically & re-verify grasp post-lift.
      recorder.set_label(f"PICK #{attempt} LIFT")
      g_hold = float(grip_res["g_hold"])
      q_pick_hover["gripper"] = g_hold
      bus.move_smooth(q_pick_hover, max_speed_rad_s=0.45)
      post_lift = gh.verify_grasp(
          lambda: float(bus.read_pose()["gripper"]),
          empty_closed=empty_closed,
          open_cmd=open_cmd,
          tol_frac=0.02,
      )
      print(f"[PICK] Post-lift grasp check: {post_lift}")
      if not post_lift["grasped"]:
        recorder.set_label(f"PICK #{attempt} DROPPED_RETRY")
        print("[PICK] Dropped during lift — parking to retry...")
        bus.move_smooth(pre_park, max_speed_rad_s=0.45)
        bus.move_smooth(bus.rest_pose, max_speed_rad_s=0.40)
        continue

      # Transit, place, release, vertical retreat, and park.
      recorder.set_label(f"PICK #{attempt} TRANSIT_PLACE")
      q_place_hover["gripper"] = g_hold
      q_place_down["gripper"] = g_hold
      bus.move_smooth(q_place_hover, max_speed_rad_s=0.50)
      bus.move_smooth(q_place_down, max_speed_rad_s=0.35, min_duration_s=0.9)
      recorder.set_label(f"PICK #{attempt} RELEASE_PARK")
      bus.move_smooth({"gripper": open_cmd}, max_speed_rad_s=0.60, min_duration_s=0.5)
      time.sleep(0.25)
      q_place_hover["gripper"] = open_cmd
      bus.move_smooth(q_place_hover, max_speed_rad_s=0.45)
      bus.move_smooth(pre_park, max_speed_rad_s=0.45)
      bus.move_smooth(bus.rest_pose, max_speed_rad_s=0.40)

      # Capture final visual confirmation frame.
      recorder.set_label("DONE")
      after = recorder.grab_fresh_frame(wait_frames=6)
      after_det = detect_green_cube_and_mat(after)
      after_path = pathlib.Path(args.preview_out).with_name("rgb_after_place.jpg")
      draw_detection_overlay(after, after_det, after_path)
      print(f"[PICK] Completed! Post-place snapshot saved -> {after_path}")
      return

    print("[PICK] Exhausted retry cap without confirmed grasp.")
  finally:
    recorder.set_label("SAFE_PARK")
    bus.safe_park_and_close()
    recorder.close()
    signal.signal(signal.SIGINT, prev_int)
    signal.signal(signal.SIGTERM, prev_term)


def _parse_order(order_str: str) -> tuple[str, ...]:
  order = tuple(c.strip().lower() for c in order_str.split(",") if c.strip())
  if not order:
    raise ValueError("--order must contain at least one color.")
  for c in order:
    if c not in COLOR_HSV_RANGES:
      raise ValueError(
          f"Unknown color '{c}' in --order. Supported: {sorted(COLOR_HSV_RANGES)}"
      )
  return order


def _interpolate_slots(
    p_start: tuple[float, float], p_end: tuple[float, float], n_slots: int
) -> tuple[list[tuple[float, float]], float]:
  """Returns n_slots evenly spaced XY points from p_start to p_end and row yaw."""
  if n_slots <= 1:
    mid = (0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1]))
    return [mid], math.pi * 0.5
  slots = []
  for i in range(n_slots):
    t = i / (n_slots - 1)
    slots.append((
        p_start[0] + t * (p_end[0] - p_start[0]),
        p_start[1] + t * (p_end[1] - p_start[1]),
    ))
  row_yaw = math.atan2(p_end[1] - p_start[1], p_end[0] - p_start[0])
  return slots, row_yaw


def cmd_cal_box(args: argparse.Namespace) -> None:
  """Zero-torque shallow-box calibration (Slot 1, Slot N, and optional box rim).

  Records exact interior box slot endpoints, floor Z, wall height, and row
  orientation into `.robot_calibration.json` without enabling motor torque.
  """
  kin = SO101Kinematics()
  bus = SafeSO101Bus(args.port, readonly=True)
  try:
    bus.connect()
    for mid in MOTOR_IDS.values():
      bus._write1(mid, _ADDR_TORQUE_ENABLE, 0)

    print("\n=== 浅盒零力矩标定（3 步，共约 15 秒，电机全程无力矩） ===")
    input(
        "  [1/3] 轻扶从臂，让夹爪垂直向下、指尖轻触【盒子内第 1 个槽位底面】-> 按 Enter: "
    )
    pos1, _ = kin.fk_deg(bus.read_pose())
    print(f"  -> Slot 1 FK xyz = ({pos1[0]:.4f}, {pos1[1]:.4f}, {pos1[2]:.4f}) m")

    input(
        "  [2/3] 轻扶从臂，让夹爪垂直向下、指尖轻触【盒子内最后一个槽位底面】-> 按 Enter: "
    )
    pos2, _ = kin.fk_deg(bus.read_pose())
    print(f"  -> Slot N FK xyz = ({pos2[0]:.4f}, {pos2[1]:.4f}, {pos2[2]:.4f}) m")

    span_m = float(math.hypot(pos2[0] - pos1[0], pos2[1] - pos1[1]))
    floor_z = 0.5 * (float(pos1[2]) + float(pos2[2]))
    if args.box_wall_h is not None:
      wall_h = float(args.box_wall_h)
      print(f"  [3/3] 使用命令行指定的盒壁高度 box_wall_h = {wall_h*100:.1f} cm")
    else:
      input(
          "  [3/3] 轻扶从臂，让指尖轻触【盒子上沿最高处】以自动测量盒壁高度 -> 按 Enter: "
      )
      pos_rim, _ = kin.fk_deg(bus.read_pose())
      wall_h = max(0.015, float(pos_rim[2]) - floor_z)
      print(
          f"  -> Rim FK z = {pos_rim[2]:.4f} m -> 实测盒壁高度 wall_h = {wall_h*100:.1f} cm"
      )

    row_yaw = math.atan2(float(pos2[1] - pos1[1]), float(pos2[0] - pos1[0]))
    box_cal = {
        "slot_start_xy": [float(pos1[0]), float(pos1[1])],
        "slot_end_xy": [float(pos2[0]), float(pos2[1])],
        "floor_z": float(floor_z),
        "wall_h": float(wall_h),
        "row_yaw_rad": float(row_yaw),
        "span_m": span_m,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    cal_data = ws_cal.load_calibration(args.cal_file)
    cal_data["box_calibration"] = box_cal
    ws_cal.save_calibration(args.cal_file, cal_data)
    print(
        f"\n[CAL-BOX] 已保存盒子标定 -> {args.cal_file}\n"
        f"  槽位跨度 = {span_m*100:.1f} cm | 盒底 Z = {floor_z:+.4f} m | "
        f"盒壁高 = {wall_h*100:.1f} cm | 排布方向 = {math.degrees(row_yaw):.1f} deg"
    )
  finally:
    bus.safe_park_and_close()


def cmd_sequence(args: argparse.Namespace) -> None:
  """Ordered multi-color sequential pick-and-place into shallow box slots."""
  order = _parse_order(args.order)
  cal = ws_cal.load_calibration(args.cal_file)
  if "homography_uv_to_xy" not in cal or "surface_z_cmd" not in cal:
    raise RuntimeError(
        f"Calibration file {args.cal_file} missing or incomplete. "
        "Run `--mode cal-touch` first."
    )
  h_mat = np.asarray(cal["homography_uv_to_xy"], dtype=np.float64)
  surface_z_cmd = float(cal["surface_z_cmd"])
  empty_closed = float(cal.get("gripper_empty_closed", 3.0))
  open_cmd = float(cal.get("gripper_open_cmd", 82.0))
  closed_cmd = float(cal.get("gripper_closed_cmd", 0.0))
  box_cal = cal.get("box_calibration")

  kin = SO101Kinematics()
  bus = SafeSO101Bus(args.port, readonly=False)
  cap = open_camera(args.camera)
  order_tag = "_".join(c[0] for c in order)
  recorder = CameraRecorder(
      cap,
      video_path=_resolve_video_path(args, f"sequence_{order_tag}"),
      fps=float(args.video_fps),
  )

  def _on_sig(signum: int, _frame: Any) -> None:
    bus.aborted = True
    recorder.set_label("ABORTING / SAFE_PARK")
    print(f"\n[SO101] Signal {signum} received — retreating & parking safely...")

  prev_int = signal.signal(signal.SIGINT, _on_sig)
  prev_term = signal.signal(signal.SIGTERM, _on_sig)

  placed_colors: list[str] = []
  try:
    recorder.set_label("CONNECT")
    bus.connect()
    # Capture initial unobstructed frame to verify border and resolve fallback slots.
    init_frame = recorder.grab_fresh_frame(wait_frames=5)
    if ws_cal.is_border_stale(
        cal["border_fingerprint"],
        ws_cal.border_fingerprint(init_frame),
        threshold=28.0,
    ):
      print(
          "[WARN] Camera border fingerprint changed notably — re-run "
          "`--mode cal-touch` if camera moved."
      )

    if box_cal is not None:
      slots_xy, place_yaw_rad = _interpolate_slots(
          tuple(box_cal["slot_start_xy"]),
          tuple(box_cal["slot_end_xy"]),
          len(order),
      )
      box_floor_z = float(box_cal["floor_z"])
      box_wall_h = (
          float(args.box_wall_h)
          if args.box_wall_h is not None
          else float(box_cal.get("wall_h", 0.036))
      )
      print(
          f"[SEQ] Using calibrated box: floor_z={box_floor_z:+.4f} m, "
          f"wall_h={box_wall_h*100:.1f} cm, slots={[(round(x,3), round(y,3)) for x,y in slots_xy]}"
      )
    else:
      init_det = detect_colored_cubes_and_mat(init_frame, colors=order)
      if init_det["mat_uv"] is None:
        raise RuntimeError(
            "No `box_calibration` saved and dark mat not detected. "
            "Run `--mode cal-box` (recommended for physical box) first."
        )
      mat_xy = rgb_loc.map_homography_xy_and_yaw(
          init_det["mat_uv"][0], init_det["mat_uv"][1], h_mat
      )
      mx, my = float(mat_xy["x_m"]), float(mat_xy["y_m"])
      half_span = 0.5 * float(args.slot_spacing) * max(len(order) - 1, 0)
      slots_xy, place_yaw_rad = _interpolate_slots(
          (mx, my - half_span), (mx, my + half_span), len(order)
      )
      box_floor_z = surface_z_cmd
      box_wall_h = (
          float(args.box_wall_h) if args.box_wall_h is not None else 0.036
      )
      print(
          f"[SEQ] No box calibration found — falling back to dark mat slots: "
          f"{[(round(x,3), round(y,3)) for x,y in slots_xy]}"
      )

    # Heights with box-wall clearance.
    z_pick_hover = surface_z_cmd + 0.085
    z_grasp = surface_z_cmd + float(args.grasp_z_offset)
    z_box_hover = min(
        max(surface_z_cmd + 0.085, box_floor_z + box_wall_h + 0.052),
        0.095,
    )
    z_place = box_floor_z + 0.015
    pre_park = bus.pre_park_pose()

    for idx, color in enumerate(order):
      slot_x, slot_y = slots_xy[idx]
      step_done = False
      print(
          f"\n========== [SEQ {idx+1}/{len(order)}] "
          f"Target: {color.upper()} -> Slot {idx+1} ({slot_x:.3f}, {slot_y:.3f}) m =========="
      )

      for attempt in range(1, args.max_retries + 1):
        if bus.aborted:
          raise KeyboardInterrupt("Aborted by signal")

        step_tag = f"[{idx+1}/{len(order)} {color.upper()}]"
        recorder.set_label(f"{step_tag} DETECT")
        # Arm is parked out of the way — capture unobstructed overhead frame.
        frame = recorder.grab_fresh_frame(wait_frames=5)
        det = detect_colored_cubes_and_mat(frame, colors=order)
        step_preview = pathlib.Path(args.preview_out).with_name(
            f"rgb_seq_step{idx+1}_{color}.jpg"
        )
        draw_detection_overlay(frame, det, step_preview)

        # Select largest candidate of `color` that is still outside the box.
        pick_item = None
        pick_xy_m = None
        for item in det["blocks"].get(color, []):
          mapped = rgb_loc.map_homography_xy_and_yaw(
              item["uv"][0], item["uv"][1], h_mat
          )
          cx, cy = float(mapped["x_m"]), float(mapped["y_m"])
          min_slot_d = min(
              math.hypot(cx - sx, cy - sy) for sx, sy in slots_xy
          )
          if min_slot_d >= 0.038:
            pick_item = item
            pick_xy_m = (cx, cy)
            break

        if pick_item is None or pick_xy_m is None:
          raise RuntimeError(
              f"[SEQ {idx+1}/{len(order)}] Could not find '{color}' cube "
              f"outside box (preview saved -> {step_preview}). "
              f"Detected: {det['blocks']}"
          )

        pick_x, pick_y = pick_xy_m
        print(
            f"[SEQ {idx+1}/{len(order)} attempt {attempt}/{args.max_retries}] "
            f"{color.upper()} uv={tuple(round(v,1) for v in pick_item['uv'])} "
            f"-> ({pick_x:.3f}, {pick_y:.3f}) m | "
            f"slot=({slot_x:.3f}, {slot_y:.3f}) m"
        )

        # Pre-solve all 4 IK waypoints upfront to fail fast before moving.
        q_pick_hover, e1 = kin.solve_topdown_ik_deg(
            np.array([pick_x, pick_y, z_pick_hover]),
            bus.bounds,
            seed_deg=pre_park,
        )
        q_pick_down, e2 = kin.solve_topdown_ik_deg(
            np.array([pick_x, pick_y, z_grasp]),
            bus.bounds,
            seed_deg=q_pick_hover,
        )
        q_place_hover, e3 = kin.solve_topdown_ik_deg(
            np.array([slot_x, slot_y, z_box_hover]),
            bus.bounds,
            jaw_yaw_rad=place_yaw_rad,
            seed_deg=q_pick_hover,
        )
        q_place_down, e4 = kin.solve_topdown_ik_deg(
            np.array([slot_x, slot_y, z_place]),
            bus.bounds,
            jaw_yaw_rad=place_yaw_rad,
            seed_deg=q_place_hover,
        )
        if max(e1, e2, e3, e4) > 0.02:
          raise RuntimeError(
              f"[{color.upper()}] Unreachable waypoint (IK errs mm: "
              f"{[round(x*1000,1) for x in (e1, e2, e3, e4)]})"
          )

        # Unfold, descend with compact ~58% jaw opening (avoids brushing adjacent cubes),
        # gentle contact close + post-close verification.
        pick_open_cmd = min(open_cmd, 58.0)
        recorder.set_label(f"{step_tag} HOVER_PICK")
        bus.move_smooth(pre_park, max_speed_rad_s=0.45)
        q_pick_hover["gripper"] = pick_open_cmd
        bus.move_smooth(q_pick_hover, max_speed_rad_s=0.50)
        recorder.set_label(f"{step_tag} DESCEND_PICK")
        q_pick_down["gripper"] = pick_open_cmd
        bus.move_smooth(q_pick_down, max_speed_rad_s=0.35, min_duration_s=0.9)

        recorder.set_label(f"{step_tag} CLOSE_GRIP")
        grip_res = gh.close_until_contact(
            cmd_grip_fn=lambda g: bus.send_pose({**bus.read_pose(), "gripper": g}),
            read_grip_fn=lambda: float(bus.read_pose()["gripper"]),
            open_cmd=pick_open_cmd,
            closed_cmd=closed_cmd,
            empty_closed=empty_closed,
            n_steps=18,
            settle_s=0.04,
            tol_frac=0.02,
        )
        print(f"[SEQ {color.upper()}] Post-close check: {grip_res}")
        if not grip_res["grasped"]:
          recorder.set_label(f"{step_tag} MISSED_RETRY")
          print(f"[SEQ {color.upper()}] Missed on close — retreating to retry...")
          bus.move_smooth(q_pick_hover, max_speed_rad_s=0.45)
          bus.move_smooth(pre_park, max_speed_rad_s=0.45)
          bus.move_smooth(bus.rest_pose, max_speed_rad_s=0.40)
          continue

        # Vertical lift + post-lift verification.
        recorder.set_label(f"{step_tag} LIFT")
        g_hold = float(grip_res["g_hold"])
        q_pick_hover["gripper"] = g_hold
        bus.move_smooth(q_pick_hover, max_speed_rad_s=0.45)
        post_lift = gh.verify_grasp(
            lambda: float(bus.read_pose()["gripper"]),
            empty_closed=empty_closed,
            open_cmd=open_cmd,
            tol_frac=0.02,
        )
        print(f"[SEQ {color.upper()}] Post-lift check: {post_lift}")
        if not post_lift["grasped"]:
          recorder.set_label(f"{step_tag} DROPPED_RETRY")
          print(f"[SEQ {color.upper()}] Dropped during lift — parking to retry...")
          bus.move_smooth(pre_park, max_speed_rad_s=0.45)
          bus.move_smooth(bus.rest_pose, max_speed_rad_s=0.40)
          continue

        # High transit over box wall -> vertical descent into slot ->
        # gentle micro-open release (clears walls & adjacent blocks) -> vertical retreat.
        recorder.set_label(f"{step_tag} TRANSIT_BOX")
        q_place_hover["gripper"] = g_hold
        q_place_down["gripper"] = g_hold
        bus.move_smooth(q_place_hover, max_speed_rad_s=0.50)
        recorder.set_label(f"{step_tag} DESCEND_SLOT")
        bus.move_smooth(q_place_down, max_speed_rad_s=0.35, min_duration_s=0.9)

        recorder.set_label(f"{step_tag} MICRO_RELEASE")
        g_release = min(open_cmd, g_hold + float(args.box_release_delta))
        bus.move_smooth(
            {"gripper": g_release}, max_speed_rad_s=0.55, min_duration_s=0.45
        )
        time.sleep(0.25)
        recorder.set_label(f"{step_tag} RETREAT_BOX")
        q_place_hover["gripper"] = g_release
        bus.move_smooth(q_place_hover, max_speed_rad_s=0.45)

        # Park cleanly out of overhead FOV before verifying & planning next block.
        recorder.set_label(f"{step_tag} PARK_VERIFY")
        bus.move_smooth(pre_park, max_speed_rad_s=0.45)
        bus.move_smooth(bus.rest_pose, max_speed_rad_s=0.40)

        after = recorder.grab_fresh_frame(wait_frames=6)
        after_det = detect_colored_cubes_and_mat(after, colors=order)
        after_path = pathlib.Path(args.preview_out).with_name(
            f"rgb_seq_after_{idx+1}_{color}.jpg"
        )
        draw_detection_overlay(after, after_det, after_path)

        # Confirm block is no longer sitting at its old pick spot.
        still_at_pick = False
        for item in after_det["blocks"].get(color, []):
          mapped = rgb_loc.map_homography_xy_and_yaw(
              item["uv"][0], item["uv"][1], h_mat
          )
          if math.hypot(mapped["x_m"] - pick_x, mapped["y_m"] - pick_y) < 0.032:
            still_at_pick = True
            break
        if still_at_pick:
          print(
              f"[SEQ {color.upper()}] Visual check shows cube still at pick spot — retrying..."
          )
          continue

        placed_colors.append(color)
        step_done = True
        print(
            f"[SEQ {idx+1}/{len(order)}] {color.upper()} placed cleanly! "
            f"Snapshot -> {after_path}"
        )
        break

      if not step_done:
        raise RuntimeError(
            f"[SEQ] Failed to place '{color}' after {args.max_retries} attempts. "
            f"Placed so far: {placed_colors}"
        )

    recorder.set_label("ALL DONE")
    time.sleep(0.4)
    print(
        f"\n[SEQ] ALL DONE! Placed {len(placed_colors)}/{len(order)} blocks "
        f"in order: {' -> '.join(c.upper() for c in placed_colors)}"
    )
  finally:
    recorder.set_label("SAFE_PARK")
    bus.safe_park_and_close()
    recorder.close()
    signal.signal(signal.SIGINT, prev_int)
    signal.signal(signal.SIGTERM, prev_term)


def cmd_dry_run() -> None:
  """Offline check that MuJoCo FK/IK, multi-color slots, and Robotics helpers load cleanly."""
  kin = SO101Kinematics()
  bounds = {j: (-105.0, 105.0) for j in BODY_JOINTS}
  bounds["gripper"] = (0.0, 100.0)
  slots, place_yaw = _interpolate_slots((0.215, 0.060), (0.215, 0.150), 3)
  errs_mm = []
  for sx, sy in slots:
    _, e_hi = kin.solve_topdown_ik_deg(
        np.array([sx, sy, 0.065]), bounds, jaw_yaw_rad=place_yaw
    )
    _, e_lo = kin.solve_topdown_ik_deg(
        np.array([sx, sy, -0.010]), bounds, jaw_yaw_rad=place_yaw
    )
    errs_mm.append((round(e_hi * 1000, 2), round(e_lo * 1000, 2)))
  q_deg, err = kin.solve_topdown_ik_deg(np.array([0.23, -0.06, 0.015]), bounds)
  pos_fk, _ = kin.fk_deg(q_deg)
  print(
      f"[DRY-RUN] OK: pick IK err={err*1000:.2f} mm | "
      f"FK={pos_fk.round(4).tolist()} m | "
      f"3-slot box (hover, place) IK errs mm={errs_mm}"
  )


def main() -> None:
  ap = argparse.ArgumentParser(
      description="SO-101 overhead-RGB localization + IK single & sequential binning."
  )
  ap.add_argument(
      "--mode",
      choices=(
          "dry-run",
          "check",
          "calibrate",
          "cal-touch",
          "cal-box",
          "pick",
          "sequence",
      ),
      default="check",
  )
  ap.add_argument("--port", default=DEFAULT_PORT)
  ap.add_argument("--camera", type=int, default=0)
  ap.add_argument("--cal-file", type=pathlib.Path, default=DEFAULT_CAL_FILE)
  ap.add_argument("--preview-out", default="outputs/rgb_detect_preview.jpg")
  ap.add_argument("--grasp-z-offset", type=float, default=0.0)
  ap.add_argument("--surface-z", type=float, default=None)
  ap.add_argument("--max-retries", type=int, default=3)
  ap.add_argument(
      "--order",
      default="yellow,green,red",
      help="Comma-separated pick order for --mode sequence (e.g. yellow,green,red).",
  )
  ap.add_argument(
      "--box-wall-h",
      type=float,
      default=None,
      help="Optional box wall height in meters (e.g. 0.04 for 4 cm wall).",
  )
  ap.add_argument(
      "--slot-spacing",
      type=float,
      default=0.042,
      help="Slot spacing in meters when using fallback mat slots without cal-box.",
  )
  ap.add_argument(
      "--box-release-delta",
      type=float,
      default=18.0,
      help="Micro-open gripper delta (%) inside box to clear walls before vertical lift.",
  )
  ap.add_argument(
      "--no-record-video",
      action="store_true",
      help="Disable automatic MP4 rollout video recording in --mode pick / sequence.",
  )
  ap.add_argument(
      "--video-out",
      default=None,
      help="Optional exact output .mp4 path (default: outputs/videos/<mode>_<timestamp>.mp4).",
  )
  ap.add_argument(
      "--video-dir",
      default="outputs/videos",
      help="Directory for auto-named rollout MP4 videos.",
  )
  ap.add_argument(
      "--video-fps",
      type=float,
      default=20.0,
      help="Target FPS for recorded rollout video (wall-clock paced 1.0x speed).",
  )
  args = ap.parse_args()

  if args.mode == "dry-run":
    cmd_dry_run()
  elif args.mode == "check":
    cmd_check(args)
  elif args.mode == "calibrate":
    cmd_calibrate(args)
  elif args.mode == "cal-touch":
    cmd_cal_touch(args)
  elif args.mode == "cal-box":
    cmd_cal_box(args)
  elif args.mode == "pick":
    cmd_pick(args)
  elif args.mode == "sequence":
    cmd_sequence(args)


if __name__ == "__main__":
  main()
