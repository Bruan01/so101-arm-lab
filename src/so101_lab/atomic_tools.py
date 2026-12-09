#!/usr/bin/env python3
"""Pure atomic hardware & kinematics tools for SO-101 agentic control (Route 1).

Design principle ("zero-cheat" atomic layer):
  1. USB Camera: captures raw fresh frames (no color/object detectors, no pixel->XY homography).
  2. Kinematics: pure MuJoCo FK / damped-least-squares IK matching so101.xml.
  3. Robot State: read-only Feetech STS3215 telemetry (never turns on torque).
  4. Safe Actuation: low-level cosine-eased joint moves, contact-aware gripper control,
     two-step safe park, thermal/floor safety guards, and idle auto-park watchdog.

This module intentionally does NOT read homography matrices, task coordinates, or
object-detection priors from `.robot_calibration.json`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import pathlib
import sys
import threading
import time
from typing import Any

import cv2
import mujoco
import numpy as np

SO101_XML = pathlib.Path(
    os.environ.get(
        "SO101_MJCF_PATH",
        os.path.expanduser(
            "~/.cache/mujoco_menagerie/robotstudio_so101/so101.xml"
        ),
    )
)
REPO_ROOT = pathlib.Path(
    os.environ.get(
        "SO101_REPO_ROOT",
        str(pathlib.Path(__file__).resolve().parents[2]),
    )
)
DEFAULT_PORT = os.environ.get("SO101_PORT", "/dev/tty.usbmodem5B901012121")
DEFAULT_CAMERA_INDEX = int(os.environ.get("SO101_CAMERA_INDEX", "0"))
DEFAULT_CAMERA_WIDTH = int(os.environ.get("SO101_CAMERA_WIDTH", "640"))
DEFAULT_CAMERA_HEIGHT = int(os.environ.get("SO101_CAMERA_HEIGHT", "480"))
DEFAULT_Z_FLOOR_M = float(os.environ.get("SO101_Z_FLOOR_M", "-0.055"))
DEFAULT_IDLE_PARK_S = float(os.environ.get("SO101_IDLE_PARK_S", "180.0"))
DEFAULT_FRAME_DIR = pathlib.Path(
    os.environ.get(
        "SO101_FRAME_DIR",
        str(REPO_ROOT / "outputs" / "mcp_frames"),
    )
)

BODY_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_MOTORS = BODY_JOINTS + ("gripper",)
MOTOR_IDS = {name: idx for idx, name in enumerate(ALL_MOTORS, start=1)}

# Safety limits per physical_robot_safety.md & so101-bringup.
DEFAULT_SPEED_RAD_S = 0.45
MIN_SPEED_RAD_S = 0.10
HARD_MAX_SPEED_RAD_S = 0.70
MAX_STEP_DEG = 12.0
JOINT_MARGIN_DEG = 5.0
REST_TOL_DEG = 12.0
MAX_SAFE_TEMP_C = 65
GRIPPER_CONTACT_LOAD_RAW = 350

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
_ADDR_PRESENT_LOAD = 60
_ADDR_PRESENT_VOLT = 62
_ADDR_PRESENT_TEMP = 63

# Fallback joint bounds when running IK purely offline (before reading motor EEPROM).
DEFAULT_OFFLINE_BOUNDS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-105.0, 105.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-95.0, 95.0),
    "wrist_flex": (-95.0, 95.0),
    "wrist_roll": (-155.0, 155.0),
    "gripper": (0.0, 100.0),
}


def _log(msg: str) -> None:
  """Always log to stderr so MCP stdio stdout stays pristine."""
  sys.stderr.write(f"[so101-atomic] {msg}\n")
  sys.stderr.flush()


def _decode_sts_load(raw: int) -> tuple[int, int]:
  """Decodes STS3215 10-bit sign-magnitude Present_Load into (magnitude, signed)."""
  mag = int(raw) & 0x3FF
  signed = -mag if (int(raw) & 0x400) else mag
  return mag, signed


def list_candidate_serial_ports() -> list[dict[str, str]]:
  """Lists available serial ports for diagnostics or auto-detection."""
  from serial.tools import list_ports  # pylint: disable=import-outside-toplevel

  ports = []
  for p in list_ports.comports():
    ports.append({
        "device": str(p.device),
        "description": str(p.description or ""),
        "hwid": str(p.hwid or ""),
    })
  return ports


def resolve_serial_port(configured: str = DEFAULT_PORT) -> str:
  """Resolves configured port, falling back to single USB modem port if needed."""
  if configured and configured.lower() != "auto" and os.path.exists(configured):
    return configured

  candidates = []
  for info in list_candidate_serial_ports():
    dev = info["device"]
    text = f"{dev} {info['description']} {info['hwid']}".lower()
    if any(
        k in text
        for k in ("usbmodem", "ttyacm", "ttyusb", "ch340", "ftdi", "cp210", "wch")
    ):
      candidates.append(dev)

  if len(candidates) == 1:
    return candidates[0]
  if configured and configured.lower() != "auto":
    raise RuntimeError(
        f"Configured serial port '{configured}' not found. "
        f"Detected USB serial candidates: {candidates or 'none'}."
    )
  raise RuntimeError(
      f"Cannot auto-select SO-101 port; detected candidates: {candidates or 'none'}. "
      "Set SO101_PORT explicitly."
  )


class SO101Kinematics:
  """MuJoCo-backed FK & damped-least-squares IK matching so101.xml."""

  def __init__(self, xml_path: pathlib.Path = SO101_XML) -> None:
    if not xml_path.is_file():
      raise FileNotFoundError(
          f"SO-101 MJCF not found at {xml_path}. "
          "Set SO101_MJCF_PATH to a valid so101.xml path."
      )
    self.xml_path = xml_path
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)
    self._lock = threading.Lock()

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

  def fk_deg(self, pose_deg: dict[str, float]) -> dict[str, Any]:
    """Computes gripperframe FK in robot base frame (+X forward, +Y left, +Z up)."""
    with self._lock:
      self.data.qpos[:] = self.model.qpos0
      for idx, j in zip(self.qpos_ids, BODY_JOINTS):
        self.data.qpos[idx] = math.radians(float(pose_deg[j]))
      mujoco.mj_kinematics(self.model, self.data)
      mujoco.mj_comPos(self.model, self.data)
      pos = self.data.site_xpos[self.ee_site_id].copy()
      rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    # In so101.xml gripperframe: local +X points along fingers; local +Y is jaw axis.
    finger_axis = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    jaw_axis = rot @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    down_dot = float(np.clip(np.dot(finger_axis, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))
    pitch_from_vert_deg = math.degrees(math.acos(down_dot))

    return {
        "ee_xyz_m": [round(float(v), 5) for v in pos],
        "finger_axis": [round(float(v), 4) for v in finger_axis],
        "jaw_axis": [round(float(v), 4) for v in jaw_axis],
        "pitch_from_vertical_deg": round(pitch_from_vert_deg, 2),
    }

  def solve_ik_deg(
      self,
      pos_base_m: list[float] | np.ndarray,
      bounds_deg: dict[str, tuple[float, float]] | None = None,
      *,
      seed_deg: dict[str, float] | None = None,
      jaw_yaw_rad: float = 0.0,
      pitch_from_vertical_deg: float = 0.0,
      z_floor_m: float = DEFAULT_Z_FLOOR_M,
  ) -> dict[str, Any]:
    """Solves damped-least-squares IK clamped to safe joint bounds.

    Default `pitch_from_vertical_deg=0.0` solves 0-deg vertical top-down grasp
    orientation (`finger_axis = [0, 0, -1]`). Positive `pitch_from_vertical_deg`
    tilts the gripper forward radially away from the robot base.
    """
    pos_des = np.asarray(pos_base_m, dtype=np.float64)
    if pos_des.shape != (3,):
      raise ValueError("pos_base_m must have exactly 3 elements [x_m, y_m, z_m].")
    if float(pos_des[2]) < float(z_floor_m):
      raise ValueError(
          f"Requested z_m={pos_des[2]:.4f} is below hardware safety floor "
          f"z_floor_m={z_floor_m:.4f}."
      )

    pitch_deg = float(np.clip(pitch_from_vertical_deg, -45.0, 85.0))
    pitch_rad = math.radians(pitch_deg)
    eff_bounds = bounds_deg or DEFAULT_OFFLINE_BOUNDS_DEG

    q_lo = np.maximum(
        self.q_min,
        np.array(
            [
                math.radians(eff_bounds[j][0] + JOINT_MARGIN_DEG)
                for j in BODY_JOINTS
            ],
            dtype=np.float64,
        ),
    )
    q_hi = np.minimum(
        self.q_max,
        np.array(
            [
                math.radians(eff_bounds[j][1] - JOINT_MARGIN_DEG)
                for j in BODY_JOINTS
            ],
            dtype=np.float64,
        ),
    )

    ax_ee = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    xy_norm = math.hypot(float(pos_des[0]), float(pos_des[1]))
    if xy_norm > 1e-6:
      r_hat = np.array(
          [float(pos_des[0]) / xy_norm, float(pos_des[1]) / xy_norm, 0.0],
          dtype=np.float64,
      )
    else:
      r_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a_des = math.sin(pitch_rad) * r_hat + math.cos(pitch_rad) * np.array(
        [0.0, 0.0, -1.0], dtype=np.float64
    )
    a_des /= max(float(np.linalg.norm(a_des)), 1e-9)

    pan_hint = float(np.arctan2(pos_des[1], max(pos_des[0], 0.05)))
    pan_seed = float(np.clip(-pan_hint, q_lo[0], q_hi[0]))
    heuristic = np.array([pan_seed, 0.20, 0.35, 1.00 - pitch_rad * 0.8, 0.0], dtype=np.float64)

    seeds = [
        heuristic,
        np.array([pan_seed, 0.45, 0.15, 0.95 - pitch_rad * 0.8, 0.0], dtype=np.float64),
        np.array([pan_seed, -0.10, 0.70, 0.90 - pitch_rad * 0.8, 0.0], dtype=np.float64),
    ]
    if seed_deg is not None:
      seeds.insert(
          0,
          np.array(
              [math.radians(float(seed_deg[j])) for j in BODY_JOINTS],
              dtype=np.float64,
          ),
      )

    with self._lock:
      jacp = np.zeros((3, self.model.nv), dtype=np.float64)
      jacr = np.zeros((3, self.model.nv), dtype=np.float64)
      eye_5 = np.eye(len(self.dof_ids), dtype=np.float64)
      best_q = np.clip(heuristic.copy(), q_lo, q_hi)
      best_score = float("inf")
      best_p_err = float("inf")
      best_r_err = float("inf")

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

          # Jaw yaw alignment around desired finger axis (180-deg symmetric jaws).
          yd_raw = np.array(
              [math.cos(jaw_yaw_rad), math.sin(jaw_yaw_rad), 0.0],
              dtype=np.float64,
          )
          yd = yd_raw - float(np.dot(yd_raw, a_des)) * a_des
          yd_norm = float(np.linalg.norm(yd))
          if yd_norm > 1e-6:
            yd /= yd_norm
            pa = r_cur @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if float(np.dot(pa, yd)) < 0.0:
              yd = -yd
            e_rot = e_rot + 0.4 * float(np.dot(np.cross(pa, yd), a_des)) * a_des

          p_err = float(np.linalg.norm(e_pos))
          r_err = float(np.linalg.norm(e_rot))
          score = p_err + 0.02 * r_err
          if score < best_score:
            best_score = score
            best_p_err = p_err
            best_r_err = r_err
            best_q = q.copy()
          if p_err <= 2.0e-3 and r_err <= 3.0e-2:
            best_q = q.copy()
            best_p_err = p_err
            best_r_err = r_err
            break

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

        if best_p_err <= 2.0e-3 and best_r_err <= 3.0e-2:
          break

    joints_deg = {
        j: round(math.degrees(float(qv)), 3) for j, qv in zip(BODY_JOINTS, best_q)
    }
    fk = self.fk_deg(joints_deg)
    clamped = [
        j
        for j, qv, lo, hi in zip(BODY_JOINTS, best_q, q_lo, q_hi)
        if abs(qv - lo) < 1e-3 or abs(qv - hi) < 1e-3
    ]
    reachable = bool(best_p_err <= 0.005 and best_r_err <= 0.15)
    return {
        "joints_deg": joints_deg,
        "fk_achieved_xyz_m": fk["ee_xyz_m"],
        "fk_pitch_from_vertical_deg": fk["pitch_from_vertical_deg"],
        "position_error_mm": round(best_p_err * 1000.0, 2),
        "orientation_error_rad": round(best_r_err, 4),
        "reachable": reachable,
        "clamped_joints": clamped,
        "requested_xyz_m": [round(float(v), 5) for v in pos_des],
        "requested_pitch_from_vertical_deg": round(pitch_deg, 2),
        "requested_jaw_yaw_rad": round(float(jaw_yaw_rad), 4),
    }


class USBCameraController:
  """Persistent, thread-safe USB camera capture returning raw frames."""

  def __init__(
      self,
      default_index: int = DEFAULT_CAMERA_INDEX,
      width: int = DEFAULT_CAMERA_WIDTH,
      height: int = DEFAULT_CAMERA_HEIGHT,
      frame_dir: pathlib.Path = DEFAULT_FRAME_DIR,
  ) -> None:
    self.default_index = int(default_index)
    self.width = int(width)
    self.height = int(height)
    self.frame_dir = frame_dir
    self._lock = threading.Lock()
    self._cap: cv2.VideoCapture | None = None
    self._open_index: int | None = None
    self._recorder: Any = None

  def _ensure_open(self, index: int) -> cv2.VideoCapture:
    if self._cap is not None and self._open_index == index and self._cap.isOpened():
      return self._cap
    self._release_locked()

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
      cap.release()
      raise RuntimeError(
          f"Failed to open USB camera index {index}. Check USB connection and "
          "macOS Camera privacy permissions."
      )
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
    # Give auto-exposure / white-balance a brief settle window on fresh open.
    for _ in range(10):
      cap.read()
      time.sleep(0.05)

    self._cap = cap
    self._open_index = index
    return cap

  def _release_locked(self) -> None:
    if self._recorder is not None:
      try:
        self._recorder.stop()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      self._recorder = None
    if self._cap is not None:
      try:
        self._cap.release()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    self._cap = None
    self._open_index = None

  def start_recording(
      self,
      raw_video_path: pathlib.Path,
      *,
      tag: str,
      camera_index: int | None = None,
      fps: float = 20.0,
      speed_factor: float = 2.0,
      initial_phase: str = "START",
  ) -> dict[str, Any]:
    """Starts single-reader background video recording on the active camera."""
    from so101_lab.harness_archive import ContinuousRecorder  # pylint: disable=import-outside-toplevel

    idx = self.default_index if camera_index is None else int(camera_index)
    with self._lock:
      if self._recorder is not None:
        raise RuntimeError("A video recording is already active.")
      cap = self._ensure_open(idx)
      self._recorder = ContinuousRecorder(
          cap,
          raw_video_path,
          tag=tag,
          fps=fps,
          speed_factor=speed_factor,
          initial_phase=initial_phase,
      )
      return {
          "camera_index": idx,
          "raw_video_path": str(raw_video_path),
          "fps": self._recorder.fps,
          "codec": self._recorder.codec_used,
      }

  def set_recording_phase(self, phase: str) -> None:
    with self._lock:
      if self._recorder is not None:
        self._recorder.set_phase(phase)

  def stop_recording(self) -> dict[str, Any] | None:
    with self._lock:
      if self._recorder is None:
        return None
      rec = self._recorder
      self._recorder = None
    return rec.stop()

  def close(self) -> None:
    with self._lock:
      self._release_locked()

  def _prune_old_frames(self, keep: int = 80) -> None:
    try:
      files = sorted(
          self.frame_dir.glob("frame_*.jpg"),
          key=lambda p: p.stat().st_mtime,
      )
      for old in files[:-keep]:
        old.unlink(missing_ok=True)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  @staticmethod
  def _draw_pixel_grid(img: np.ndarray, x0: int = 0, y0: int = 0) -> np.ndarray:
    """Draws pure pixel-coordinate ticks (no physical/world calibration)."""
    vis = img.copy()
    h, w = vis.shape[:2]
    step = 100 if max(w, h) >= 300 else 50
    start_x = ((x0 + step - 1) // step) * step
    start_y = ((y0 + step - 1) // step) * step
    for gx in range(start_x, x0 + w, step):
      lx = gx - x0
      cv2.line(vis, (lx, 0), (lx, h - 1), (200, 200, 200), 1)
      cv2.putText(
          vis,
          f"u={gx}",
          (min(lx + 3, max(0, w - 58)), 16),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.42,
          (0, 0, 0),
          2,
          cv2.LINE_AA,
      )
      cv2.putText(
          vis,
          f"u={gx}",
          (min(lx + 3, max(0, w - 58)), 16),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.42,
          (255, 255, 255),
          1,
          cv2.LINE_AA,
      )
    for gy in range(start_y, y0 + h, step):
      ly = gy - y0
      cv2.line(vis, (0, ly), (w - 1, ly), (200, 200, 200), 1)
      cv2.putText(
          vis,
          f"v={gy}",
          (4, max(14, ly - 4)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.42,
          (0, 0, 0),
          2,
          cv2.LINE_AA,
      )
      cv2.putText(
          vis,
          f"v={gy}",
          (4, max(14, ly - 4)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.42,
          (255, 255, 255),
          1,
          cv2.LINE_AA,
      )
    return vis

  def capture(
      self,
      *,
      camera_index: int | None = None,
      flush_frames: int = 8,
      crop_box: list[int] | None = None,
      show_pixel_grid: bool = False,
      jpeg_quality: int = 85,
  ) -> tuple[dict[str, Any], bytes]:
    """Flushes stale OS frames and captures one fresh JPEG frame."""
    idx = self.default_index if camera_index is None else int(camera_index)
    flushes = max(1, min(30, int(flush_frames)))

    with self._lock:
      rec = self._recorder if (self._recorder is not None and self._open_index == idx) else None
    if rec is not None:
      frame = rec.grab_fresh_frame(wait_frames=min(flushes, 6))
    else:
      with self._lock:
        cap = self._ensure_open(idx)
        frame = None
        for _ in range(flushes):
          ok, f = cap.read()
          if ok and f is not None:
            frame = f
          time.sleep(0.015)

        # One automatic reopen retry if USB hiccuped.
        if frame is None:
          self._release_locked()
          cap = self._ensure_open(idx)
          for _ in range(flushes):
            ok, f = cap.read()
            if ok and f is not None:
              frame = f
            time.sleep(0.02)

    if frame is None:
      raise RuntimeError(f"Failed to read frame from camera index {idx}.")

    full_h, full_w = frame.shape[:2]
    applied_crop: list[int] | None = None
    x0, y0 = 0, 0
    out_img = frame

    if crop_box is not None:
      if len(crop_box) != 4:
        raise ValueError("crop_box must be [x1, y1, x2, y2] in pixel coordinates.")
      x1 = max(0, min(full_w - 2, int(crop_box[0])))
      y1 = max(0, min(full_h - 2, int(crop_box[1])))
      x2 = max(x1 + 2, min(full_w, int(crop_box[2])))
      y2 = max(y1 + 2, min(full_h, int(crop_box[3])))
      out_img = frame[y1:y2, x1:x2]
      x0, y0 = x1, y1
      applied_crop = [x1, y1, x2, y2]

    if show_pixel_grid:
      out_img = self._draw_pixel_grid(out_img, x0=x0, y0=y0)

    ok, enc = cv2.imencode(
        ".jpg",
        out_img,
        [int(cv2.IMWRITE_JPEG_QUALITY), max(40, min(95, int(jpeg_quality)))],
    )
    if not ok:
      raise RuntimeError("OpenCV JPEG encoding failed.")
    jpeg_bytes = enc.tobytes()

    self.frame_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
    frame_path = self.frame_dir / f"frame_{ts}.jpg"
    latest_path = self.frame_dir / "latest.jpg"
    frame_path.write_bytes(jpeg_bytes)
    latest_path.write_bytes(jpeg_bytes)
    self._prune_old_frames()

    out_h, out_w = out_img.shape[:2]
    meta = {
        "camera_index": idx,
        "full_resolution": [full_w, full_h],
        "output_resolution": [out_w, out_h],
        "crop_box_xyxy": applied_crop,
        "pixel_grid_drawn": bool(show_pixel_grid),
        "timestamp": ts,
        "image_path": str(frame_path),
        "latest_path": str(latest_path),
        "jpeg_bytes": len(jpeg_bytes),
    }
    return meta, jpeg_bytes


class SafeSO101Robot:
  """Persistent, thread-safe Feetech STS3215 controller for SO-101 follower arm.

  Safety invariants:
    - Read-only state queries NEVER enable motor torque.
    - First motion from folded rest auto-unfolds via cleared `pre_park_pose`.
    - All joint moves are cosine-eased, bounded by `<= 0.70 rad/s` (default 0.45),
      clamped to calibrated EEPROM bounds with 5 deg margin, and checked against
      the FK hardware safety floor `z_floor_m`.
    - `safe_park()` performs two-step folding via `pre_park_pose` before disabling
      torque, and refuses to cut torque if residual error > `REST_TOL_DEG`.
    - Background watchdog auto-parks if left elevated idle beyond `idle_park_s`.
  """

  def __init__(
      self,
      kinematics: SO101Kinematics,
      *,
      port: str = DEFAULT_PORT,
      z_floor_m: float = DEFAULT_Z_FLOOR_M,
      idle_park_s: float = DEFAULT_IDLE_PARK_S,
  ) -> None:
    self.kin = kinematics
    self.configured_port = port
    self.resolved_port: str | None = None
    self.z_floor_m = float(z_floor_m)
    self.idle_park_s = float(idle_park_s)

    self._lock = threading.RLock()
    self._scs: Any = None
    self._ph: Any = None
    self._pk: Any = None
    self._connected = False
    self._torque_enabled = False
    self._unfolded = False

    self.ranges: dict[str, tuple[int, int]] = {}
    self.bounds: dict[str, tuple[float, float]] = dict(DEFAULT_OFFLINE_BOUNDS_DEG)
    self.rest_pose: dict[str, float] | None = None
    self._last_pose: dict[str, float] | None = None
    self._last_activity_t = time.monotonic()

    self._stop_event = threading.Event()
    self._watchdog_thread: threading.Thread | None = None
    if self.idle_park_s > 0:
      self._watchdog_thread = threading.Thread(
          target=self._watchdog_loop,
          name="so101-idle-watchdog",
          daemon=True,
      )
      self._watchdog_thread.start()

  def touch_activity(self) -> None:
    self._last_activity_t = time.monotonic()

  def _watchdog_loop(self) -> None:
    while not self._stop_event.wait(5.0):
      with self._lock:
        if (
            self._connected
            and self._torque_enabled
            and (time.monotonic() - self._last_activity_t) > self.idle_park_s
        ):
          _log(
              f"Idle timeout ({self.idle_park_s:.0f}s) while torque enabled — "
              "auto-parking arm safely."
          )
          try:
            self.safe_park()
          except Exception as exc:  # pylint: disable=broad-exception-caught
            _log(f"Idle auto-park failed: {exc}")

  def _read1(self, mid: int, addr: int) -> int:
    for _ in range(5):
      val, res, _ = self._pk.read1ByteTxRx(self._ph, mid, addr)
      if res == self._scs.COMM_SUCCESS:
        return int(val)
      time.sleep(0.005)
    raise RuntimeError(f"Motor ID {mid} timed out reading 1B addr={addr}")

  def _read2(self, mid: int, addr: int) -> int:
    for _ in range(5):
      val, res, _ = self._pk.read2ByteTxRx(self._ph, mid, addr)
      if res == self._scs.COMM_SUCCESS:
        return int(val)
      time.sleep(0.005)
    raise RuntimeError(f"Motor ID {mid} timed out reading 2B addr={addr}")

  def _write1(self, mid: int, addr: int, val: int) -> None:
    for _ in range(4):
      res, _ = self._pk.write1ByteTxRx(self._ph, mid, addr, int(val))
      if res == self._scs.COMM_SUCCESS:
        if addr < 40:
          time.sleep(0.012)
        return
      time.sleep(0.015)
    raise RuntimeError(f"Motor ID {mid} timed out writing 1B addr={addr}")

  def _write2(self, mid: int, addr: int, val: int) -> None:
    for _ in range(4):
      res, _ = self._pk.write2ByteTxRx(self._ph, mid, addr, int(val))
      if res == self._scs.COMM_SUCCESS:
        if addr < 40:
          time.sleep(0.012)
        return
      time.sleep(0.015)
    raise RuntimeError(f"Motor ID {mid} timed out writing 2B addr={addr}")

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

  def _ensure_connected_locked(self) -> None:
    """Opens serial port and reads EEPROM limits WITHOUT turning on torque."""
    if self._connected:
      return
    import scservo_sdk as scs  # pylint: disable=import-outside-toplevel

    port = resolve_serial_port(self.configured_port)
    ph = scs.PortHandler(port)
    pk = scs.PacketHandler(0)
    if not ph.openPort():
      raise RuntimeError(f"Failed to open serial port {port}")
    if not ph.setBaudRate(1_000_000):
      ph.closePort()
      raise RuntimeError(f"Failed to set 1 Mbps baud on {port}")

    self._scs = scs
    self._ph = ph
    self._pk = pk
    self.resolved_port = port

    try:
      raw_ticks: dict[str, int] = {}
      torque_flags: list[bool] = []
      for name, mid in MOTOR_IDS.items():
        raw_ticks[name] = self._read2(mid, _ADDR_PRESENT_POS)
        torque_flags.append(bool(self._read1(mid, _ADDR_TORQUE_ENABLE)))
        self.ranges[name] = (
            self._read2(mid, _ADDR_MIN_POS),
            self._read2(mid, _ADDR_MAX_POS),
        )
      for j in BODY_JOINTS:
        r_min, r_max = self.ranges[j]
        half = ((r_max - r_min) / 2.0) * 360.0 / 4095.0
        self.bounds[j] = (-half, half)
      self.bounds["gripper"] = (0.0, 100.0)

      pose = self._ticks_to_pose(raw_ticks)
      self._last_pose = dict(pose)
      if self.rest_pose is None:
        self.rest_pose = dict(pose)
      self._torque_enabled = any(torque_flags)
      self._connected = True
      _log(
          f"Connected read-only on {port} "
          f"(torque_enabled={self._torque_enabled})"
      )
    except Exception:
      ph.closePort()
      self._ph = None
      self._pk = None
      self._connected = False
      raise

  def _read_pose_locked(self) -> dict[str, float]:
    raw = {
        name: self._read2(mid, _ADDR_PRESENT_POS)
        for name, mid in MOTOR_IDS.items()
    }
    pose = self._ticks_to_pose(raw)
    self._last_pose = pose
    return pose

  def _check_thermal_locked(self) -> dict[str, int]:
    temps = {
        name: self._read1(mid, _ADDR_PRESENT_TEMP)
        for name, mid in MOTOR_IDS.items()
    }
    hot = {k: v for k, v in temps.items() if v >= MAX_SAFE_TEMP_C}
    if hot:
      raise RuntimeError(
          f"Thermal safety limit reached (>= {MAX_SAFE_TEMP_C} C): {hot}. "
          "Let motors cool down before commanding motion."
      )
    return temps

  def get_state(self) -> dict[str, Any]:
    """Read-only full telemetry snapshot (never turns torque on)."""
    with self._lock:
      self.touch_activity()
      self._ensure_connected_locked()

      raw_ticks: dict[str, int] = {}
      voltages: dict[str, float] = {}
      loads_mag: dict[str, int] = {}
      loads_signed: dict[str, int] = {}
      temps_c: dict[str, int] = {}
      torque_map: dict[str, bool] = {}

      for name, mid in MOTOR_IDS.items():
        raw_ticks[name] = self._read2(mid, _ADDR_PRESENT_POS)
        voltages[name] = round(self._read1(mid, _ADDR_PRESENT_VOLT) / 10.0, 2)
        mag, signed = _decode_sts_load(self._read2(mid, _ADDR_PRESENT_LOAD))
        loads_mag[name] = mag
        loads_signed[name] = signed
        temps_c[name] = self._read1(mid, _ADDR_PRESENT_TEMP)
        torque_map[name] = bool(self._read1(mid, _ADDR_TORQUE_ENABLE))

      pose = self._ticks_to_pose(raw_ticks)
      self._last_pose = pose
      self._torque_enabled = any(torque_map.values())

      fk = self.kin.fk_deg(pose)
      parked = False
      if self.rest_pose is not None:
        max_rest_err = max(
            abs(pose[j] - self.rest_pose[j]) for j in BODY_JOINTS
        )
        parked = max_rest_err <= REST_TOL_DEG

      safe_bounds = {
          j: [
              round(self.bounds[j][0] + JOINT_MARGIN_DEG, 1),
              round(self.bounds[j][1] - JOINT_MARGIN_DEG, 1),
          ]
          for j in BODY_JOINTS
      }
      return {
          "port": self.resolved_port,
          "joints_deg": {j: round(pose[j], 2) for j in BODY_JOINTS},
          "gripper_pct": round(pose["gripper"], 2),
          "ee_xyz_m": fk["ee_xyz_m"],
          "ee_pitch_from_vertical_deg": fk["pitch_from_vertical_deg"],
          "ee_finger_axis": fk["finger_axis"],
          "ee_jaw_axis": fk["jaw_axis"],
          "torque_enabled": self._torque_enabled,
          "torque_per_motor": torque_map,
          "parked_near_rest": parked,
          "voltages_v": voltages,
          "loads_magnitude": loads_mag,
          "loads_signed": loads_signed,
          "temperatures_c": temps_c,
          "safe_joint_bounds_deg": safe_bounds,
          "z_floor_m": self.z_floor_m,
      }

  def _pre_park_pose_locked(self) -> dict[str, float]:
    assert self.rest_pose is not None
    raw = {
        "shoulder_pan": self.rest_pose["shoulder_pan"],
        "shoulder_lift": -48.0,
        "elbow_flex": 48.0,
        "wrist_flex": 20.0,
        "wrist_roll": 0.0,
        "gripper": self._last_pose["gripper"]
        if self._last_pose is not None
        else self.rest_pose["gripper"],
    }
    out: dict[str, float] = {}
    for j in BODY_JOINTS:
      lo, hi = self.bounds[j]
      out[j] = max(
          min(lo + JOINT_MARGIN_DEG, 0.0),
          min(max(hi - JOINT_MARGIN_DEG, 0.0), raw[j]),
      )
    out["gripper"] = max(0.0, min(100.0, float(raw["gripper"])))
    return out

  def _is_tucked_locked(self, pose: dict[str, float]) -> bool:
    if self.rest_pose is None:
      return False
    near_rest = (
        max(abs(pose[j] - self.rest_pose[j]) for j in BODY_JOINTS) <= REST_TOL_DEG
    )
    folded_shape = (
        pose["shoulder_lift"] < -60.0
        and pose["elbow_flex"] > 55.0
    )
    return near_rest and folded_shape

  def _ensure_torque_enabled_locked(self) -> None:
    self._ensure_connected_locked()
    self._check_thermal_locked()
    if self._torque_enabled:
      return

    raw_ticks = {
        name: self._read2(mid, _ADDR_PRESENT_POS)
        for name, mid in MOTOR_IDS.items()
    }
    curr_pose = self._ticks_to_pose(raw_ticks)
    if self.rest_pose is None or not self._unfolded:
      self.rest_pose = dict(curr_pose)
    self._last_pose = dict(curr_pose)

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
      # Sync Goal_Position to Present_Position BEFORE enabling torque (zero snap).
      self._write2(mid, _ADDR_GOAL_POS, raw_ticks[name])
      self._write1(mid, _ADDR_TORQUE_ENABLE, 1)

    self._torque_enabled = True
    _log("Torque enabled smoothly at current pose.")

  def _send_pose_locked(self, pose: dict[str, float]) -> None:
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

  def _move_smooth_locked(
      self,
      target_pose: dict[str, float],
      *,
      max_speed_rad_s: float = DEFAULT_SPEED_RAD_S,
      hz: float = 30.0,
      min_duration_s: float = 0.45,
  ) -> None:
    start = self._read_pose_locked()
    end = dict(start)
    end.update(target_pose)

    clamped_speed = max(
        MIN_SPEED_RAD_S, min(float(max_speed_rad_s), HARD_MAX_SPEED_RAD_S)
    )
    speed_deg_s = math.degrees(clamped_speed)
    max_delta = max(abs(end[j] - start[j]) for j in ALL_MOTORS)
    if max_delta < 0.25:
      return

    dur = max(
        min_duration_s,
        (math.pi / 2.0) * max_delta / max(speed_deg_s * 0.9, 5.0),
    )
    steps = max(
        3,
        int(round(dur * hz)),
        int(math.ceil((math.pi / 2.0) * max_delta / (MAX_STEP_DEG * 0.8))),
    )
    dt = 1.0 / hz
    for k in range(1, steps + 1):
      t0 = time.monotonic()
      ease = 0.5 * (1.0 - math.cos(math.pi * (k / steps)))
      wp = {j: start[j] + (end[j] - start[j]) * ease for j in ALL_MOTORS}
      self._send_pose_locked(wp)
      rem = dt - (time.monotonic() - t0)
      if rem > 0:
        time.sleep(rem)

  def _validate_body_target_locked(
      self, start_pose: dict[str, float], target_pose: dict[str, float]
  ) -> None:
    # 1. Check calibrated joint bounds with safety margin.
    violations = []
    for j in BODY_JOINTS:
      lo, hi = self.bounds[j]
      s_lo, s_hi = lo + JOINT_MARGIN_DEG, hi - JOINT_MARGIN_DEG
      val = float(target_pose[j])
      if val < s_lo or val > s_hi:
        violations.append(f"{j}={val:.1f} deg outside [{s_lo:.1f}, {s_hi:.1f}]")
    if violations:
      raise ValueError(
          "Joint limit violation: " + "; ".join(violations)
      )

    # 2. Check FK crash-prevention floor at target AND along interpolated path.
    for alpha in (0.25, 0.5, 0.75, 1.0):
      sample = {
          j: start_pose[j] + (target_pose[j] - start_pose[j]) * alpha
          for j in BODY_JOINTS
      }
      z_m = float(self.kin.fk_deg(sample)["ee_xyz_m"][2])
      if z_m < self.z_floor_m:
        raise ValueError(
            f"Safety floor violation along path (alpha={alpha:.2f}): "
            f"FK z={z_m:.4f} m < z_floor_m={self.z_floor_m:.4f} m."
        )

  def move_joints(
      self,
      joints_deg: dict[str, float],
      *,
      speed_rad_s: float = DEFAULT_SPEED_RAD_S,
  ) -> dict[str, Any]:
    """Smoothly moves specified body joints (cosine-eased, speed & floor guarded)."""
    unknown = [k for k in joints_deg if k not in BODY_JOINTS]
    if unknown:
      raise ValueError(
          f"Unknown body joints {unknown}. Valid joints: {list(BODY_JOINTS)}. "
          "Use robot_set_gripper for gripper."
      )
    if not joints_deg:
      raise ValueError("joints_deg must contain at least one body joint.")

    with self._lock:
      self.touch_activity()
      self._ensure_torque_enabled_locked()

      curr = self._read_pose_locked()
      unfolded_now = False
      if not self._unfolded and self._is_tucked_locked(curr):
        _log("Auto-unfolding safely via pre-park pose before target move.")
        self._move_smooth_locked(
            self._pre_park_pose_locked(),
            max_speed_rad_s=min(0.45, float(speed_rad_s)),
            min_duration_s=1.0,
        )
        curr = self._read_pose_locked()
        unfolded_now = True
      self._unfolded = True

      target = dict(curr)
      for j, v in joints_deg.items():
        target[j] = float(v)

      self._validate_body_target_locked(curr, target)
      self._move_smooth_locked(target, max_speed_rad_s=speed_rad_s)
      time.sleep(0.08)

      measured = self._read_pose_locked()
      fk = self.kin.fk_deg(measured)
      max_track_err = max(
          abs(measured[j] - target[j]) for j in BODY_JOINTS
      )
      loads = {
          name: _decode_sts_load(self._read2(mid, _ADDR_PRESENT_LOAD))[0]
          for name, mid in MOTOR_IDS.items()
      }
      self.touch_activity()

      return {
          "status": "ok",
          "auto_unfolded_via_pre_park": unfolded_now,
          "target_joints_deg": {j: round(target[j], 2) for j in BODY_JOINTS},
          "measured_joints_deg": {
              j: round(measured[j], 2) for j in BODY_JOINTS
          },
          "gripper_pct": round(measured["gripper"], 2),
          "ee_xyz_m": fk["ee_xyz_m"],
          "ee_pitch_from_vertical_deg": fk["pitch_from_vertical_deg"],
          "max_tracking_error_deg": round(max_track_err, 2),
          "loads_magnitude": loads,
      }

  def set_gripper(
      self,
      open_pct: float,
      *,
      stop_on_contact: bool = True,
      speed_pct_s: float = 45.0,
  ) -> dict[str, Any]:
    """Smoothly opens or closes gripper with optional contact-stall protection."""
    target_pct = max(0.0, min(100.0, float(open_pct)))

    with self._lock:
      self.touch_activity()
      self._ensure_torque_enabled_locked()

      curr = self._read_pose_locked()
      start_pct = float(curr["gripper"])
      closing = target_pct < start_pct - 0.5
      contact_detected = False
      cmd_final = target_pct

      if closing and stop_on_contact:
        span = start_pct - target_pct
        n_steps = max(4, min(35, int(math.ceil(span / 2.5))))
        step_dt = max(0.035, (span / max(15.0, min(90.0, float(speed_pct_s)))) / n_steps)
        cmds = np.linspace(start_pct, target_pct, n_steps + 1)[1:]
        prev_q = start_pct
        stalls = 0

        for c in cmds:
          c_val = float(c)
          pose_step = dict(curr)
          pose_step["gripper"] = c_val
          self._send_pose_locked(pose_step)
          time.sleep(step_dt)

          q_now = float(self._read_pose_locked()["gripper"])
          load_mag, _ = _decode_sts_load(
              self._read2(MOTOR_IDS["gripper"], _ADDR_PRESENT_LOAD)
          )
          progress = prev_q - q_now
          lag = q_now - c_val

          if load_mag >= GRIPPER_CONTACT_LOAD_RAW:
            contact_detected = True
            cmd_final = max(target_pct, q_now - 3.5)
            break
          if progress <= 0.65 and lag >= 1.8:
            stalls += 1
          else:
            stalls = 0
          if stalls >= 2:
            contact_detected = True
            cmd_final = max(target_pct, q_now - 4.0)
            break
          prev_q = q_now

        # Settle at gentle holding command (prevents hard clamping/overheating).
        hold_pose = dict(curr)
        hold_pose["gripper"] = cmd_final
        self._send_pose_locked(hold_pose)
        time.sleep(0.08)
      else:
        pose_end = dict(curr)
        pose_end["gripper"] = target_pct
        dur = max(0.35, abs(target_pct - start_pct) / max(15.0, min(90.0, float(speed_pct_s))))
        self._move_smooth_locked(pose_end, max_speed_rad_s=0.50, min_duration_s=dur)
        time.sleep(0.06)

      after = self._read_pose_locked()
      load_mag, _ = _decode_sts_load(
          self._read2(MOTOR_IDS["gripper"], _ADDR_PRESENT_LOAD)
      )
      temp_c = self._read1(MOTOR_IDS["gripper"], _ADDR_PRESENT_TEMP)
      self.touch_activity()

      return {
          "status": "ok",
          "requested_open_pct": round(target_pct, 2),
          "commanded_hold_pct": round(cmd_final, 2),
          "measured_open_pct": round(after["gripper"], 2),
          "contact_detected": contact_detected,
          "gripper_load_magnitude": load_mag,
          "gripper_temperature_c": temp_c,
      }

  def safe_park(self) -> dict[str, Any]:
    """Two-step safe park via pre_park_pose, then disables torque if cleanly parked."""
    with self._lock:
      self.touch_activity()
      if not self._connected:
        return {
            "status": "already_disconnected",
            "torque_enabled": False,
            "parked": True,
        }

      if not self._torque_enabled:
        self._unfolded = False
        return {
            "status": "already_torque_off",
            "torque_enabled": False,
            "parked": True,
        }

      assert self.rest_pose is not None
      park_target = {
          j: max(
              self.bounds[j][0],
              min(self.bounds[j][1], float(self.rest_pose[j])),
          )
          for j in BODY_JOINTS
      }
      park_target["gripper"] = max(
          0.0, min(100.0, float(self.rest_pose["gripper"]))
      )

      curr = self._read_pose_locked()
      err = max(abs(curr[j] - park_target[j]) for j in BODY_JOINTS)
      if err > 2.5:
        _log(f"Safe-parking via pre-park (max delta={err:.1f} deg)...")
        self._move_smooth_locked(
            self._pre_park_pose_locked(),
            max_speed_rad_s=0.45,
            min_duration_s=1.0,
        )
        self._move_smooth_locked(
            park_target,
            max_speed_rad_s=0.40,
            min_duration_s=1.2,
        )
        time.sleep(0.25)

      final_pose = self._read_pose_locked()
      final_err = max(
          abs(final_pose[j] - park_target[j]) for j in BODY_JOINTS
      )
      if final_err <= REST_TOL_DEG:
        for mid in MOTOR_IDS.values():
          try:
            self._write1(mid, _ADDR_TORQUE_ENABLE, 0)
          except Exception:  # pylint: disable=broad-exception-caught
            pass
        self._torque_enabled = False
        self._unfolded = False
        _log(f"Parked cleanly (err={final_err:.2f} deg). Torque OFF.")
        return {
            "status": "parked_torque_off",
            "residual_error_deg": round(final_err, 2),
            "torque_enabled": False,
            "parked": True,
        }

      _log(
          f"WARNING: park residual {final_err:.1f} deg > {REST_TOL_DEG} deg — "
          "keeping torque ON to prevent arm drop."
      )
      return {
          "status": "park_incomplete_torque_kept_on",
          "residual_error_deg": round(final_err, 2),
          "torque_enabled": True,
          "parked": False,
      }

  def close(self) -> None:
    """Safe teardown: parks arm before closing serial port."""
    self._stop_event.set()
    with self._lock:
      try:
        if self._connected and self._torque_enabled:
          self.safe_park()
      except Exception as exc:  # pylint: disable=broad-exception-caught
        _log(f"Error during teardown safe_park: {exc}")
      finally:
        if self._ph is not None:
          try:
            self._ph.closePort()
          except Exception:  # pylint: disable=broad-exception-caught
            pass
        self._ph = None
        self._pk = None
        self._connected = False


def _cli() -> None:
  ap = argparse.ArgumentParser(
      description="CLI diagnostics for SO-101 pure atomic tools (Route 1)."
  )
  ap.add_argument(
      "--dry-run",
      action="store_true",
      help="Offline verification of MuJoCo FK/IK without hardware.",
  )
  ap.add_argument(
      "--state",
      action="store_true",
      help="Read-only SO-101 motor & FK state (keeps torque OFF).",
  )
  ap.add_argument(
      "--capture",
      action="store_true",
      help="Capture one fresh frame from USB camera.",
  )
  ap.add_argument(
      "--ik",
      nargs=3,
      type=float,
      metavar=("X_M", "Y_M", "Z_M"),
      help="Solve top-down IK for target [x, y, z] in meters.",
  )
  ap.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
  ap.add_argument("--port", default=DEFAULT_PORT)
  args = ap.parse_args()

  kin = SO101Kinematics()

  if args.dry_run:
    ik = kin.solve_ik_deg([0.22, 0.0, 0.06])
    fk = kin.fk_deg(ik["joints_deg"])
    print(
        json.dumps(
            {
                "dry_run": "ok",
                "mjcf": str(kin.xml_path),
                "sample_ik": ik,
                "fk_check": fk,
            },
            indent=2,
        )
    )
    return

  if args.ik is not None:
    res = kin.solve_ik_deg(args.ik)
    print(json.dumps(res, indent=2))
    return

  if args.capture:
    cam = USBCameraController(default_index=args.camera)
    try:
      meta, _ = cam.capture()
      print(json.dumps(meta, indent=2))
    finally:
      cam.close()
    return

  if args.state:
    robot = SafeSO101Robot(kin, port=args.port, idle_park_s=0)
    try:
      print(json.dumps(robot.get_state(), indent=2))
    finally:
      robot.close()
    return

  ap.print_help()


if __name__ == "__main__":
  _cli()
