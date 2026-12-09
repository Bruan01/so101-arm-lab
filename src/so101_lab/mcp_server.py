#!/usr/bin/env python3
"""Antigravity local Stdio MCP Server for SO-101 pure atomic tools (Route 1).

Exposes ONLY minimal, zero-cheat hardware & math primitives + task archive recording:
  1. camera_capture     — Raw USB camera frame (inline JPEG + saved file path).
  2. solve_ik           — Pure MuJoCo inverse kinematics (target XYZ/yaw/pitch -> joints).
  3. compute_fk         — Pure MuJoCo forward kinematics (joints -> gripper XYZ/axis).
  4. robot_get_state    — Read-only SO-101 motor & FK telemetry (never enables torque).
  5. robot_move_joints  — Safe cosine-eased speed-limited joint move (+ floor/limit guards).
  6. robot_set_gripper  — Safe gripper open/close with contact-stall protection.
  7. robot_safe_park    — Two-step safe fold via pre-park pose before torque off.
  8. task_record_start  — Start continuous video recording + auto-incremented archive run.
  9. task_record_note   — Update live video HUD phase & log reasoning / trade-offs / keyframe.
 10. task_record_stop   — Stop recording, encode 2x MP4, delete raw 1x, write report & index.

No pixel-to-world homography, no object/color detectors, no pre-recorded task points.
"""

from __future__ import annotations

import atexit
import base64
from contextlib import asynccontextmanager
import json
import os
import signal
import time
from typing import Any, Callable

# Keep stdout strictly reserved for MCP JSON-RPC frames.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("MUJOCO_GL", "disable")

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations

from so101_lab.atomic_tools import (
    BODY_JOINTS,
    DEFAULT_SPEED_RAD_S,
    SO101Kinematics,
    SafeSO101Robot,
    USBCameraController,
    _log,
)
from so101_lab.harness_archive import (
    HarnessRunArchive,
    transcode_to_speed_and_delete_raw,
)


class _Runtime:
  """Singleton owning the MuJoCo model, USB camera, serial bus, and active archive."""

  def __init__(self) -> None:
    self.kin = SO101Kinematics()
    self.camera = USBCameraController()
    self.robot = SafeSO101Robot(self.kin)
    self.archive: HarnessRunArchive | None = None
    self._closed = False

  def close(self) -> None:
    if self._closed:
      return
    self._closed = True
    _log("Shutting down SO-101 MCP runtime (safe-parking & finalizing archive if active)...")
    try:
      self.robot.close()
    finally:
      if self.archive is not None:
        try:
          self.camera.stop_recording()
          vid_info = None
          if self.archive.raw_video_path.is_file():
            vid_info = transcode_to_speed_and_delete_raw(
                self.archive.raw_video_path,
                self.archive.final_video_path,
                speed_factor=self.archive.speed_factor,
            )
          self.archive.finalize(
              status="aborted",
              summary="Session closed before task_record_stop was called.",
              video_info=vid_info,
          )
        except Exception as exc:  # pylint: disable=broad-exception-caught
          _log(f"Error finalizing active archive on shutdown: {exc}")
        self.archive = None
      self.camera.close()


_runtime: _Runtime | None = None


def _get_runtime() -> _Runtime:
  global _runtime
  if _runtime is None:
    _runtime = _Runtime()
  return _runtime


def _atexit_cleanup() -> None:
  if _runtime is not None:
    _runtime.close()


def _signal_exit(_signum: int, _frame: Any) -> None:
  raise SystemExit(0)


atexit.register(_atexit_cleanup)


@asynccontextmanager
async def _lifespan(_server: MCPServer):
  rt = _get_runtime()
  try:
    yield rt
  finally:
    rt.close()


def _run_traced(
    rt: _Runtime,
    tool_name: str,
    args: dict[str, Any],
    fn: Callable[[], Any],
    summary_fn: Callable[[Any], Any] | None = None,
) -> Any:
  t0 = time.monotonic()
  try:
    out = fn()
    dt_ms = (time.monotonic() - t0) * 1000.0
    if rt.archive is not None:
      summary = summary_fn(out) if summary_fn is not None else out
      rt.archive.log_tool_call(
          tool_name, args, ok=True, duration_ms=dt_ms, result_summary=summary
      )
    return out
  except Exception as exc:
    dt_ms = (time.monotonic() - t0) * 1000.0
    if rt.archive is not None:
      rt.archive.log_tool_call(
          tool_name, args, ok=False, duration_ms=dt_ms, result_summary=str(exc)
      )
    raise ToolError(f"{tool_name} failed: {exc}") from exc


SERVER_INSTRUCTIONS = (
    "Pure atomic SO-101 robotics tools (Route 1: zero-cheat closed-loop visual servoing) "
    "with automatic 2x video recording and experiment archiving. "
    "Before executing any physical manipulation task, call task_record_start(task_definition), "
    "use task_record_note(phase, thought, decision) at key reasoning/trade-off points, "
    "and finish by calling robot_safe_park() followed by task_record_stop(status, summary). "
    "Base frame convention: +X forward away from base, +Y left, +Z up."
)

mcp = MCPServer(
    name="so101-atomic-tools",
    title="SO-101 Atomic Robotics Tools",
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_lifespan,
)


@mcp.tool(
    title="Capture USB Camera Frame",
    annotations=ToolAnnotations(
        title="Capture USB Camera Frame",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
    structured_output=False,
)
def camera_capture(
    camera_index: int | None = None,
    flush_frames: int = 8,
    crop_box: list[int] | None = None,
    show_pixel_grid: bool = False,
) -> CallToolResult:
  """Captures one fresh raw JPEG frame from the USB workbench camera.

  Flushes stale OS buffer frames before returning so the image reflects the
  current physical state after arm movement. Returns both JSON metadata (with
  `image_path` readable via `read_file`) and the inline JPEG image.
  """
  rt = _get_runtime()
  rt.robot.touch_activity()
  meta, jpeg_bytes = _run_traced(
      rt,
      "camera_capture",
      {
          "camera_index": camera_index,
          "flush_frames": flush_frames,
          "crop_box": crop_box,
          "show_pixel_grid": show_pixel_grid,
      },
      lambda: rt.camera.capture(
          camera_index=camera_index,
          flush_frames=flush_frames,
          crop_box=crop_box,
          show_pixel_grid=show_pixel_grid,
      ),
      summary_fn=lambda pair: {
          "res": pair[0]["output_resolution"],
          "crop": pair[0]["crop_box_xyxy"],
          "image": os.path.basename(pair[0]["image_path"]),
      },
  )
  b64 = base64.b64encode(jpeg_bytes).decode("ascii")
  return CallToolResult(
      content=[
          TextContent(type="text", text=json.dumps(meta, indent=2)),
          ImageContent(type="image", data=b64, mimeType="image/jpeg"),
      ]
  )


@mcp.tool(
    title="Solve SO-101 Inverse Kinematics",
    annotations=ToolAnnotations(
        title="Solve SO-101 Inverse Kinematics",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def solve_ik(
    x_m: float,
    y_m: float,
    z_m: float,
    jaw_yaw_rad: float = 0.0,
    pitch_from_vertical_deg: float = 0.0,
    seed_joints_deg: dict[str, float] | None = None,
) -> dict[str, Any]:
  """Pure MuJoCo inverse kinematics for the SO-101 arm (does NOT move motors)."""
  rt = _get_runtime()
  rt.robot.touch_activity()

  def _do() -> dict[str, Any]:
    seed = seed_joints_deg
    if seed is None and rt.robot._last_pose is not None:  # pylint: disable=protected-access
      seed = {j: rt.robot._last_pose[j] for j in BODY_JOINTS}  # pylint: disable=protected-access
    bounds = rt.robot.bounds if rt.robot._connected else None  # pylint: disable=protected-access
    return rt.kin.solve_ik_deg(
        [x_m, y_m, z_m],
        bounds_deg=bounds,
        seed_deg=seed,
        jaw_yaw_rad=jaw_yaw_rad,
        pitch_from_vertical_deg=pitch_from_vertical_deg,
        z_floor_m=rt.robot.z_floor_m,
    )

  return _run_traced(
      rt,
      "solve_ik",
      {
          "xyz": [x_m, y_m, z_m],
          "yaw": jaw_yaw_rad,
          "pitch_deg": pitch_from_vertical_deg,
      },
      _do,
      summary_fn=lambda r: {
          "reachable": r["reachable"],
          "err_mm": r["position_error_mm"],
          "clamped": r["clamped_joints"],
      },
  )


@mcp.tool(
    title="Compute SO-101 Forward Kinematics",
    annotations=ToolAnnotations(
        title="Compute SO-101 Forward Kinematics",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def compute_fk(joints_deg: dict[str, float]) -> dict[str, Any]:
  """Pure MuJoCo forward kinematics for the SO-101 arm (does NOT touch motors)."""
  rt = _get_runtime()

  def _do() -> dict[str, Any]:
    missing = [j for j in BODY_JOINTS if j not in joints_deg]
    if missing:
      raise ValueError(f"missing required body joints: {missing}")
    return rt.kin.fk_deg(joints_deg)

  return _run_traced(
      rt,
      "compute_fk",
      {"joints_deg": joints_deg},
      _do,
      summary_fn=lambda r: {
          "ee_xyz_m": r["ee_xyz_m"],
          "pitch_deg": r["pitch_from_vertical_deg"],
      },
  )


@mcp.tool(
    title="Read SO-101 Robot State",
    annotations=ToolAnnotations(
        title="Read SO-101 Robot State",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def robot_get_state() -> dict[str, Any]:
  """Reads live SO-101 telemetry (angles, gripper %, FK XYZ, voltages, loads, temps).

  Safe and strictly read-only: NEVER enables motor torque.
  """
  rt = _get_runtime()
  return _run_traced(
      rt,
      "robot_get_state",
      {},
      rt.robot.get_state,
      summary_fn=lambda r: {
          "ee_xyz_m": r["ee_xyz_m"],
          "gripper_pct": r["gripper_pct"],
          "torque": r["torque_enabled"],
          "max_temp": max(r["temperatures_c"].values()),
      },
  )


@mcp.tool(
    title="Move SO-101 Body Joints",
    annotations=ToolAnnotations(
        title="Move SO-101 Body Joints",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
def robot_move_joints(
    joints_deg: dict[str, float],
    speed_rad_s: float = DEFAULT_SPEED_RAD_S,
) -> dict[str, Any]:
  """Smoothly moves SO-101 body joints with cosine easing and hardware safety guards."""
  rt = _get_runtime()
  return _run_traced(
      rt,
      "robot_move_joints",
      {"joints_deg": joints_deg, "speed_rad_s": speed_rad_s},
      lambda: rt.robot.move_joints(joints_deg, speed_rad_s=speed_rad_s),
      summary_fn=lambda r: {
          "ee_xyz_m": r["ee_xyz_m"],
          "track_err_deg": r["max_tracking_error_deg"],
          "max_load": max(r["loads_magnitude"].values()),
      },
  )


@mcp.tool(
    title="Set SO-101 Gripper",
    annotations=ToolAnnotations(
        title="Set SO-101 Gripper",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
def robot_set_gripper(
    open_pct: float,
    stop_on_contact: bool = True,
    speed_pct_s: float = 45.0,
) -> dict[str, Any]:
  """Smoothly opens or closes the SO-101 gripper with optional contact-stall protection."""
  rt = _get_runtime()
  return _run_traced(
      rt,
      "robot_set_gripper",
      {
          "open_pct": open_pct,
          "stop_on_contact": stop_on_contact,
          "speed_pct_s": speed_pct_s,
      },
      lambda: rt.robot.set_gripper(
          open_pct,
          stop_on_contact=stop_on_contact,
          speed_pct_s=speed_pct_s,
      ),
      summary_fn=lambda r: {
          "measured_pct": r["measured_open_pct"],
          "contact": r["contact_detected"],
          "load": r["gripper_load_magnitude"],
      },
  )


@mcp.tool(
    title="Safe-Park SO-101 Arm",
    annotations=ToolAnnotations(
        title="Safe-Park SO-101 Arm",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
def robot_safe_park() -> dict[str, Any]:
  """Smoothly folds the SO-101 arm via cleared pre-park pose to rest_pose, then disables torque."""
  rt = _get_runtime()
  if rt.archive is not None:
    rt.camera.set_recording_phase("SAFE PARK")
  return _run_traced(
      rt,
      "robot_safe_park",
      {},
      rt.robot.safe_park,
      summary_fn=lambda r: {
          "status": r["status"],
          "err_deg": r.get("residual_error_deg"),
          "torque": r["torque_enabled"],
      },
  )


@mcp.tool(
    title="Start Task Video Recording & Archive",
    annotations=ToolAnnotations(
        title="Start Task Video Recording & Archive",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def task_record_start(
    task_definition: str,
    speed_factor: float = 2.0,
    fps: float = 20.0,
    camera_index: int | None = None,
) -> dict[str, Any]:
  """Starts a tagged harness test archive (`robot harness-test-NNN`) and continuous camera recording.

  Every subsequent MCP tool call is automatically traced to `tool_trace.jsonl`.
  On `task_record_stop`, the video is accelerated to `speed_factor` (default 2x)
  and the original 1x raw video is deleted automatically.
  """
  rt = _get_runtime()
  if rt.archive is not None:
    raise ToolError(
        f"Archive '{rt.archive.test_tag}' is already active. Call task_record_stop first."
    )
  try:
    arc = HarnessRunArchive(
        task_definition=task_definition,
        speed_factor=speed_factor,
    )
    rec_info = rt.camera.start_recording(
        arc.raw_video_path,
        tag=arc.test_tag,
        camera_index=camera_index,
        fps=fps,
        speed_factor=speed_factor,
        initial_phase="START",
    )
    rt.archive = arc
    return {
        "status": "recording",
        "test_id": arc.test_id,
        "test_tag": arc.test_tag,
        "run_dir": str(arc.run_dir),
        "final_video_path": str(arc.final_video_path),
        "speed_factor": arc.speed_factor,
        "camera_recording": rec_info,
    }
  except Exception as exc:
    raise ToolError(f"task_record_start failed: {exc}") from exc


@mcp.tool(
    title="Log Phase, Reasoning & Keyframe",
    annotations=ToolAnnotations(
        title="Log Phase, Reasoning & Keyframe",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def task_record_note(
    phase: str,
    thought: str,
    decision: str = "",
    keyframe_path: str | None = None,
    keyframe_label: str | None = None,
) -> dict[str, Any]:
  """Updates the live video HUD phase label and logs a concise reasoning / trade-off checkpoint."""
  rt = _get_runtime()
  if rt.archive is None:
    raise ToolError("No active recording archive. Call task_record_start first.")
  rt.camera.set_recording_phase(phase)
  entry = rt.archive.log_thought(phase=phase, thought=thought, decision=decision)
  saved_kf = ""
  if keyframe_path:
    saved_kf = rt.archive.save_keyframe(keyframe_path, keyframe_label or phase)
  return {
      "test_tag": rt.archive.test_tag,
      "logged": entry,
      "saved_keyframe": saved_kf,
  }


@mcp.tool(
    title="Stop Recording, Encode 2x Video & Write Archive",
    annotations=ToolAnnotations(
        title="Stop Recording, Encode 2x Video & Write Archive",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def task_record_stop(
    status: str = "success",
    summary: str = "",
    extra_notes: str = "",
) -> dict[str, Any]:
  """Stops recording, encodes 2x video, deletes original 1x raw video, writes report.md and updates index."""
  rt = _get_runtime()
  if rt.archive is None:
    raise ToolError("No active recording archive to stop.")
  arc = rt.archive
  rt.archive = None
  try:
    rec_stats = rt.camera.stop_recording()
    vid_info = transcode_to_speed_and_delete_raw(
        arc.raw_video_path,
        arc.final_video_path,
        speed_factor=arc.speed_factor,
    )
    if rec_stats:
      vid_info["raw_frames_written"] = rec_stats.get("frames_written", 0)
    meta = arc.finalize(
        status=status,
        summary=summary,
        video_info=vid_info,
        extra_notes=extra_notes,
    )
    return {
        "status": "archived",
        "test_tag": arc.test_tag,
        "run_dir": str(arc.run_dir),
        "video_2x_path": str(arc.final_video_path),
        "raw_video_deleted": vid_info.get("raw_video_deleted", False),
        "report_path": str(arc.report_path),
        "index_md": str(arc.archive_root / "INDEX.md"),
        "index_csv": str(arc.archive_root / "index.csv"),
        "metadata": meta,
    }
  except Exception as exc:
    raise ToolError(f"task_record_stop failed: {exc}") from exc


def main() -> None:
  signal.signal(signal.SIGTERM, _signal_exit)
  signal.signal(signal.SIGINT, _signal_exit)
  mcp.run(transport="stdio")


if __name__ == "__main__":
  main()
