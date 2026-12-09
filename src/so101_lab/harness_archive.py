#!/usr/bin/env python3
"""Video recording (2x speed, auto-delete raw 1x) and structured archive manager
for SO-101 Antigravity harness experiments (`experiments/harness_runs/`).

Each run receives an auto-incremented tag `robot harness-test-NNN` and folder:
  experiments/harness_runs/robot_harness_test_NNN/
    ├── robot_harness_test_NNN_2x.mp4   (2x H.264 video with HUD; raw 1x deleted)
    ├── metadata.json                   (task definition, timings, metrics)
    ├── tool_trace.jsonl                (every tool call with elapsed_s & summary)
    ├── thinking_log.jsonl              (reasoning & trade-off checkpoints)
    ├── report.md                       (human-readable summary for comparison)
    └── keyframes/                      (key visual frames copied for quick scan)

Top-level comparison tables are maintained at:
  experiments/harness_runs/index.csv
  experiments/harness_runs/INDEX.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = pathlib.Path(
    os.environ.get(
        "SO101_REPO_ROOT",
        str(pathlib.Path(__file__).resolve().parents[2]),
    )
)
ARCHIVE_ROOT = pathlib.Path(
    os.environ.get(
        "SO101_HARNESS_ARCHIVE_DIR",
        str(REPO_ROOT / "experiments" / "harness_runs"),
    )
)
RUN_DIR_RE = re.compile(r"^robot_harness_test_(\d+)$")


def _log(msg: str) -> None:
  sys.stderr.write(f"[harness-archive] {msg}\n")
  sys.stderr.flush()


def next_test_number(archive_root: pathlib.Path = ARCHIVE_ROOT) -> int:
  """Returns next sequential integer ID (1, 2, 3, ...)."""
  archive_root.mkdir(parents=True, exist_ok=True)
  highest = 0
  for p in archive_root.iterdir():
    if p.is_dir():
      m = RUN_DIR_RE.match(p.name)
      if m:
        highest = max(highest, int(m.group(1)))
  return highest + 1


def format_duration(seconds: float) -> str:
  total = max(0.0, float(seconds))
  mins = int(total // 60)
  secs = total - 60 * mins
  if mins > 0:
    return f"{mins}m {secs:04.1f}s"
  return f"{secs:.1f}s"


def transcode_to_speed_and_delete_raw(
    raw_mp4: pathlib.Path,
    out_mp4: pathlib.Path,
    *,
    speed_factor: float = 2.0,
    out_fps: float = 24.0,
) -> dict[str, Any]:
  """Accelerates `raw_mp4` by `speed_factor` into `out_mp4`, then deletes `raw_mp4`."""
  if not raw_mp4.is_file() or raw_mp4.stat().st_size < 1024:
    raise RuntimeError(f"Raw video missing or empty: {raw_mp4}")

  speed = max(0.5, float(speed_factor))
  pts_scale = 1.0 / speed
  out_mp4.parent.mkdir(parents=True, exist_ok=True)

  ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
  used_ffmpeg = False
  if os.path.isfile(ffmpeg) and os.access(ffmpeg, os.X_OK):
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(raw_mp4),
        "-filter:v",
        f"setpts={pts_scale:.6f}*PTS",
        "-r",
        f"{out_fps:.2f}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 2048:
      used_ffmpeg = True
    else:
      _log(f"ffmpeg 2x failed (rc={res.returncode}): {res.stderr.strip()}")

  if not used_ffmpeg:
    # OpenCV fallback if ffmpeg unavailable.
    cap = cv2.VideoCapture(str(raw_mp4))
    in_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(speed)))
    writer = None
    for fourcc in ("avc1", "mp4v"):
      cand = cv2.VideoWriter(
          str(out_mp4),
          cv2.VideoWriter_fourcc(*fourcc),
          in_fps,
          (w, h),
      )
      if cand.isOpened():
        writer = cand
        break
      cand.release()
    if writer is None:
      cap.release()
      raise RuntimeError("Failed to open OpenCV fallback VideoWriter.")
    idx = 0
    while True:
      ok, frame = cap.read()
      if not ok or frame is None:
        break
      if idx % stride == 0:
        writer.write(frame)
      idx += 1
    cap.release()
    writer.release()

  if not out_mp4.is_file() or out_mp4.stat().st_size < 2048:
    raise RuntimeError(f"Accelerated video was not created properly: {out_mp4}")

  # Probe output duration.
  cap_out = cv2.VideoCapture(str(out_mp4))
  fps_out = cap_out.get(cv2.CAP_PROP_FPS) or out_fps
  n_frames_out = cap_out.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
  cap_out.release()
  out_dur_s = round(n_frames_out / max(fps_out, 1.0), 2)

  # Delete original 1x raw video ONLY after verifying accelerated video exists.
  raw_mp4.unlink(missing_ok=True)
  raw_deleted = not raw_mp4.exists()

  return {
      "video_path": str(out_mp4),
      "speed_factor": speed,
      "duration_s": out_dur_s,
      "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
      "encoder": "ffmpeg-h264" if used_ffmpeg else "opencv-fallback",
      "raw_video_deleted": raw_deleted,
  }


def draw_hud(
    bgr: np.ndarray,
    *,
    tag: str,
    phase: str,
    elapsed_s: float,
    speed_factor: float = 2.0,
) -> np.ndarray:
  """Draws clean top HUD bar with test tag, speed badge, real elapsed clock, and phase."""
  vis = bgr.copy()
  h, w = vis.shape[:2]
  mins = int(max(0.0, elapsed_s) // 60)
  secs = max(0.0, elapsed_s) - 60 * mins
  # Strip non-ASCII for cv2.putText safety.
  safe_phase = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in phase).strip()
  if len(safe_phase) > 36:
    safe_phase = safe_phase[:33] + "..."
  hud = f"{tag} [{speed_factor:g}x] | {mins:02d}:{secs:04.1f} | {safe_phase or 'RUNNING'}"

  overlay = vis.copy()
  cv2.rectangle(overlay, (0, 0), (w, 30), (16, 18, 22), -1)
  cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0, vis)
  cv2.circle(vis, (14, 15), 5, (40, 50, 245), -1)
  cv2.putText(
      vis,
      hud,
      (26, 20),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.47,
      (245, 248, 252),
      1,
      cv2.LINE_AA,
  )
  return vis


class ContinuousRecorder:
  """Single-reader background camera thread recording 1.0x wall-clock paced video."""

  def __init__(
      self,
      cap: cv2.VideoCapture,
      raw_video_path: pathlib.Path,
      *,
      tag: str,
      fps: float = 20.0,
      speed_factor: float = 2.0,
      initial_phase: str = "START",
  ) -> None:
    self.cap = cap
    self.raw_video_path = raw_video_path
    self.tag = tag
    self.fps = max(5.0, float(fps))
    self.speed_factor = float(speed_factor)

    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)
    self._latest_frame: np.ndarray | None = None
    self._frame_seq = 0
    self._phase = initial_phase
    self._stop = False
    self._t0 = time.monotonic()
    self.frames_written = 0
    self.codec_used = ""
    self._writer: cv2.VideoWriter | None = None

    # Prime frame to discover resolution.
    first = None
    for _ in range(8):
      ok, f = cap.read()
      if ok and f is not None:
        first = f
      time.sleep(0.015)
    if first is None:
      raise RuntimeError("Failed to read initial frame for video recorder.")
    self._latest_frame = first
    self._frame_seq = 1
    h, w = first.shape[:2]

    self.raw_video_path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("mp4v", "avc1"):
      cand = cv2.VideoWriter(
          str(self.raw_video_path),
          cv2.VideoWriter_fourcc(*fourcc),
          self.fps,
          (w, h),
      )
      if cand.isOpened():
        self._writer = cand
        self.codec_used = fourcc
        break
      cand.release()
    if self._writer is None:
      raise RuntimeError(f"Unable to open VideoWriter for {self.raw_video_path}")

    self._thread = threading.Thread(
        target=self._run,
        name=f"recorder-{tag}",
        daemon=True,
    )
    self._thread.start()

  def set_phase(self, phase: str) -> None:
    with self._lock:
      self._phase = phase

  def grab_fresh_frame(self, wait_frames: int = 4, timeout_s: float = 3.0) -> np.ndarray:
    deadline = time.monotonic() + timeout_s
    with self._cond:
      target_seq = self._frame_seq + max(1, int(wait_frames))
      while self._frame_seq < target_seq and not self._stop:
        rem = deadline - time.monotonic()
        if rem <= 0:
          break
        self._cond.wait(timeout=rem)
      if self._latest_frame is None:
        raise RuntimeError("No camera frame available while recording.")
      return self._latest_frame.copy()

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
          phase = self._phase
          self._cond.notify_all()
        if self._writer is not None and now >= next_write_t:
          hud = draw_hud(
              frame,
              tag=self.tag,
              phase=phase,
              elapsed_s=now - self._t0,
              speed_factor=self.speed_factor,
          )
          catchup = 0
          while now >= next_write_t and catchup < 3:
            self._writer.write(hud)
            self.frames_written += 1
            next_write_t += period
            catchup += 1
          if now > next_write_t:
            next_write_t = now + period
      else:
        time.sleep(0.01)

  def stop(self) -> dict[str, Any]:
    if not self._stop:
      self._stop = True
      self._thread.join(timeout=3.0)
    if self._writer is not None:
      try:
        self._writer.release()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      self._writer = None
    return {
        "frames_written": self.frames_written,
        "codec": self.codec_used,
        "raw_elapsed_s": round(time.monotonic() - self._t0, 2),
    }


def _summarize_value(val: Any, max_len: int = 180) -> str:
  text = json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val
  if len(text) > max_len:
    return text[: max_len - 3] + "..."
  return text


def rebuild_top_level_indexes(archive_root: pathlib.Path = ARCHIVE_ROOT) -> None:
  """Rebuilds `index.csv` and `INDEX.md` from all run `metadata.json` files."""
  archive_root.mkdir(parents=True, exist_ok=True)
  rows: list[dict[str, Any]] = []
  for run_dir in sorted(archive_root.iterdir()):
    if not run_dir.is_dir() or not RUN_DIR_RE.match(run_dir.name):
      continue
    meta_path = run_dir / "metadata.json"
    if not meta_path.is_file():
      continue
    try:
      meta = json.loads(meta_path.read_text(encoding="utf-8"))
      rows.append(meta)
    except Exception:  # pylint: disable=broad-exception-caught
      continue

  rows.sort(key=lambda r: int(r.get("test_id", 0)))

  csv_path = archive_root / "index.csv"
  fields = [
      "test_tag",
      "started_at",
      "status",
      "duration_s",
      "video_speed",
      "video_duration_s",
      "video_size_mb",
      "total_tool_calls",
      "task_definition",
      "video_file",
      "report_file",
  ]
  with csv_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for r in rows:
      writer.writerow({k: r.get(k, "") for k in fields})

  md_lines = [
      "# Robot Harness Test Archive Index",
      "",
      "所有 Antigravity 原子工具真机闭环测试归档（默认保留 2× 加速视频，自动删除原 1× 视频，记录完整工具调用与思考权衡）。",
      "",
      "| 编号标记 | 日期时间 | 状态 | 真实耗时 | 2× 视频时长 | 工具调用数 | 任务定义 | 归档文件 |",
      "| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
  ]
  for r in rows:
    tag = r.get("test_tag", "")
    run_folder = r.get("run_dir_name", "")
    vid_rel = f"./{run_folder}/{r.get('video_file', '')}" if r.get("video_file") else ""
    rep_rel = f"./{run_folder}/report.md"
    links = f"[report]({rep_rel})" + (f" · [2x video]({vid_rel})" if vid_rel else "")
    task_esc = str(r.get("task_definition", "")).replace("|", "\\|")
    md_lines.append(
        f"| `{tag}` | {r.get('started_at', '')} | {r.get('status', '')} | "
        f"{r.get('duration_human', '')} | {r.get('video_duration_s', '')}s | "
        f"{r.get('total_tool_calls', 0)} | {task_esc} | {links} |"
    )
  md_lines.append("")
  (archive_root / "INDEX.md").write_text("\n".join(md_lines), encoding="utf-8")


class HarnessRunArchive:
  """Manages one active recorded & traced harness run."""

  def __init__(
      self,
      task_definition: str,
      *,
      archive_root: pathlib.Path = ARCHIVE_ROOT,
      speed_factor: float = 2.0,
      test_id: int | None = None,
  ) -> None:
    self.archive_root = archive_root
    self.test_id = int(test_id) if test_id is not None else next_test_number(archive_root)
    self.test_tag = f"robot harness-test-{self.test_id:03d}"
    self.run_dir_name = f"robot_harness_test_{self.test_id:03d}"
    self.run_dir = archive_root / self.run_dir_name
    self.keyframes_dir = self.run_dir / "keyframes"
    self.run_dir.mkdir(parents=True, exist_ok=True)
    self.keyframes_dir.mkdir(parents=True, exist_ok=True)

    self.task_definition = task_definition
    self.speed_factor = float(speed_factor)
    self.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    self._t0 = time.monotonic()
    self._lock = threading.Lock()
    self.tool_seq = 0
    self.tool_records: list[dict[str, Any]] = []
    self.thoughts: list[dict[str, Any]] = []
    self.keyframes: list[dict[str, str]] = []

    self.raw_video_path = self.run_dir / "_raw_1x_tmp.mp4"
    self.final_video_name = f"{self.run_dir_name}_{self.speed_factor:g}x.mp4"
    self.final_video_path = self.run_dir / self.final_video_name
    self.tool_trace_path = self.run_dir / "tool_trace.jsonl"
    self.thinking_log_path = self.run_dir / "thinking_log.jsonl"
    self.metadata_path = self.run_dir / "metadata.json"
    self.report_path = self.run_dir / "report.md"

  def elapsed_s(self) -> float:
    return round(time.monotonic() - self._t0, 2)

  def log_tool_call(
      self,
      tool: str,
      args: dict[str, Any],
      *,
      ok: bool,
      duration_ms: float,
      result_summary: Any,
  ) -> dict[str, Any]:
    with self._lock:
      self.tool_seq += 1
      rec = {
          "seq": self.tool_seq,
          "timestamp": time.strftime("%H:%M:%S"),
          "elapsed_s": self.elapsed_s(),
          "tool": tool,
          "args": args,
          "duration_ms": round(float(duration_ms), 1),
          "ok": bool(ok),
          "result_summary": _summarize_value(result_summary, max_len=240),
      }
      self.tool_records.append(rec)
      with self.tool_trace_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
      return rec

  def log_thought(
      self,
      phase: str,
      thought: str,
      decision: str = "",
  ) -> dict[str, Any]:
    with self._lock:
      entry = {
          "timestamp": time.strftime("%H:%M:%S"),
          "elapsed_s": self.elapsed_s(),
          "phase": phase,
          "thought": thought,
          "decision": decision,
      }
      self.thoughts.append(entry)
      with self.thinking_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
      return entry

  def save_keyframe(self, src_path: str | pathlib.Path, label: str) -> str:
    src = pathlib.Path(src_path)
    if not src.is_file():
      return ""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip()).strip("_") or "frame"
    idx = len(self.keyframes) + 1
    dst_name = f"{idx:02d}_{slug}.jpg"
    dst = self.keyframes_dir / dst_name
    shutil.copy2(src, dst)
    self.keyframes.append({"label": label, "file": f"keyframes/{dst_name}"})
    return str(dst)

  def finalize(
      self,
      *,
      status: str,
      summary: str = "",
      video_info: dict[str, Any] | None = None,
      extra_notes: str = "",
  ) -> dict[str, Any]:
    ended_at = time.strftime("%Y-%m-%d %H:%M:%S")
    duration_s = self.elapsed_s()
    duration_human = format_duration(duration_s)

    tool_counts: dict[str, int] = {}
    for rec in self.tool_records:
      t = rec["tool"]
      tool_counts[t] = tool_counts.get(t, 0) + 1

    meta = {
        "test_id": self.test_id,
        "test_tag": self.test_tag,
        "run_dir_name": self.run_dir_name,
        "task_definition": self.task_definition,
        "status": status,
        "started_at": self.started_at,
        "ended_at": ended_at,
        "duration_s": duration_s,
        "duration_human": duration_human,
        "video_speed": self.speed_factor,
        "video_file": self.final_video_name if video_info else "",
        "video_duration_s": video_info.get("duration_s", "") if video_info else "",
        "video_size_mb": video_info.get("size_mb", "") if video_info else "",
        "raw_video_deleted": video_info.get("raw_video_deleted", False)
        if video_info
        else False,
        "total_tool_calls": len(self.tool_records),
        "tool_counts": tool_counts,
        "report_file": "report.md",
        "summary": summary,
    }
    self.metadata_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        f"# {self.test_tag}",
        "",
        "## 1. 任务元信息",
        "",
        f"- **测试标记**：`{self.test_tag}`",
        f"- **任务定义**：{self.task_definition}",
        f"- **执行结果**：`{status}`",
        f"- **开始 / 结束时间**：{self.started_at} ~ {ended_at}",
        f"- **真实任务耗时**：`{duration_human}`（`{duration_s} s`）",
        f"- **总工具调用次数**：`{len(self.tool_records)}`（分布：`{json.dumps(tool_counts, ensure_ascii=False)}`）",
    ]
    if video_info:
      lines.append(
          f"- **对比视频（{self.speed_factor:g}× 加速，原 1× 已删除）**："
          f"[{self.final_video_name}](./{self.final_video_name})"
          f"（时长 `{video_info.get('duration_s')} s`，大小 `{video_info.get('size_mb')} MB`，"
          f"原视频删除=`{video_info.get('raw_video_deleted')}`）"
      )
    if summary:
      lines.extend(["", "## 2. 执行结论摘要", "", summary])

    lines.extend(["", "## 3. 思考与权衡流程", ""])
    if self.thoughts:
      for i, th in enumerate(self.thoughts, start=1):
        dec = f" → **决策**：{th['decision']}" if th.get("decision") else ""
        lines.append(
            f"{i}. **[{th['elapsed_s']:05.1f}s | {th['phase']}]** "
            f"{th['thought']}{dec}"
        )
    else:
      lines.append("- （无额外记录）")

    if extra_notes:
      lines.extend(["", extra_notes])

    if self.keyframes:
      lines.extend(["", "## 4. 关键帧存档", ""])
      for kf in self.keyframes:
        lines.append(f"- **{kf['label']}**：[{kf['file']}](./{kf['file']})")

    lines.extend([
        "",
        "## 5. 工具调用流程明细",
        "",
        "| # | 耗时偏移 | 工具 | 耗时(ms) | 状态 | 入参摘要 | 返回摘要 |",
        "| ---: | ---: | :--- | ---: | :---: | :--- | :--- |",
    ])
    for rec in self.tool_records:
      args_s = _summarize_value(rec["args"], 90).replace("|", "\\|")
      res_s = str(rec["result_summary"]).replace("|", "\\|")
      ok_s = "OK" if rec["ok"] else "ERR"
      lines.append(
          f"| {rec['seq']} | {rec['elapsed_s']:.1f}s | `{rec['tool']}` | "
          f"{rec['duration_ms']:.0f} | {ok_s} | `{args_s}` | {res_s} |"
      )
    lines.append("")

    self.report_path.write_text("\n".join(lines), encoding="utf-8")
    rebuild_top_level_indexes(self.archive_root)
    return meta


def _cli() -> None:
  """Standalone helper CLI (e.g., transcode raw video or run standalone camera recorder)."""
  ap = argparse.ArgumentParser(description="SO-101 harness video & archive helper.")
  sub = ap.add_subparsers(dest="cmd", required=True)

  p_rec = sub.add_parser("record", help="Standalone background camera recorder (writes raw 1x then 2x on SIGINT/SIGTERM).")
  p_rec.add_argument("--camera", type=int, default=0)
  p_rec.add_argument("--tag", required=True)
  p_rec.add_argument("--raw-out", type=pathlib.Path, required=True)
  p_rec.add_argument("--final-out", type=pathlib.Path, required=True)
  p_rec.add_argument("--phase-file", type=pathlib.Path, required=True)
  p_rec.add_argument("--speed", type=float, default=2.0)
  p_rec.add_argument("--fps", type=float, default=20.0)

  p_tr = sub.add_parser("transcode", help="Transcode raw 1x video to 2x and delete original.")
  p_tr.add_argument("--raw", type=pathlib.Path, required=True)
  p_tr.add_argument("--out", type=pathlib.Path, required=True)
  p_tr.add_argument("--speed", type=float, default=2.0)

  args = ap.parse_args()
  if args.cmd == "transcode":
    info = transcode_to_speed_and_delete_raw(args.raw, args.out, speed_factor=args.speed)
    print(json.dumps(info, indent=2))
    return

  if args.cmd == "record":
    stop_flag = threading.Event()

    def _on_sig(_s: int, _f: Any) -> None:
      stop_flag.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
      raise RuntimeError(f"Failed to open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    rec = ContinuousRecorder(
        cap,
        args.raw_out,
        tag=args.tag,
        fps=args.fps,
        speed_factor=args.speed,
        initial_phase="START",
    )
    print(f"RECORDING_STARTED {args.raw_out}", flush=True)
    try:
      while not stop_flag.is_set():
        if args.phase_file.is_file():
          txt = args.phase_file.read_text(encoding="utf-8").strip()
          if txt:
            rec.set_phase(txt)
        stop_flag.wait(0.25)
    finally:
      rec_stats = rec.stop()
      cap.release()
      info = transcode_to_speed_and_delete_raw(
          args.raw_out, args.final_out, speed_factor=args.speed
      )
      info.update(rec_stats)
      print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
  _cli()
