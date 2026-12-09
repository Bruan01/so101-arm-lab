#!/usr/bin/env python3
"""Generates an illustrated, publication-grade A4 PDF work report for a
SO-101 Antigravity harness test run (architecture + execution flow + visuals).

Usage:
  .venv-mcp/bin/python -m so101_lab.build_harness_report_pdf \
      --run-dir experiments/harness_runs/robot_harness_test_001
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import pathlib
import subprocess
import sys
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CHROME_BIN = pathlib.Path(
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)


def _img_data_uri(path: pathlib.Path) -> str:
  if not path.is_file():
    raise FileNotFoundError(f"Required report image not found: {path}")
  b64 = base64.b64encode(path.read_bytes()).decode("ascii")
  mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
  return f"data:{mime};base64,{b64}"


def _esc(text: Any) -> str:
  return html.escape(str(text))


def _build_arch_svg() -> str:
  """Crisp 4-layer system architecture vector diagram."""
  return """
<svg viewBox="0 0 740 318" width="100%" xmlns="http://www.w3.org/2000/svg"
     style="display:block;font-family:'PingFang SC','SF Pro Text',sans-serif;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1D4ED8"/>
    </marker>
    <marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#059669"/>
    </marker>
  </defs>

  <!-- Layer 1: Antigravity Harness -->
  <rect x="6" y="4" width="728" height="62" rx="10" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.3"/>
  <rect x="16" y="13" width="136" height="20" rx="4" fill="#1D4ED8"/>
  <text x="84" y="27" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="600">Layer 1 · Agent Harness</text>
  <text x="164" y="27" fill="#0F172A" font-size="12.5" font-weight="700">Antigravity 2.0（原生多模态大脑 · 零外部 API Key）</text>

  <rect x="18" y="38" width="218" height="22" rx="5" fill="#FFFFFF" stroke="#BFDBFE"/>
  <text x="127" y="53" text-anchor="middle" fill="#1E3A8A" font-size="10">多模态看图 · 视差估计 · 避障决策循环</text>
  <rect x="248" y="38" width="234" height="22" rx="5" fill="#FFFFFF" stroke="#BFDBFE"/>
  <text x="365" y="53" text-anchor="middle" fill="#1E3A8A" font-size="9.5">Workspace Plugin (so101-atomic-tools)</text>
  <rect x="494" y="38" width="228" height="22" rx="5" fill="#FFFFFF" stroke="#BFDBFE"/>
  <text x="608" y="53" text-anchor="middle" fill="#1E3A8A" font-size="10">Skill: so101-visual-servoing-agent (零作弊 SOP)</text>

  <!-- Bidirectional Stdio MCP Arrow -->
  <line x1="370" y1="66" x2="370" y2="90" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arr)" marker-start="url(#arr)"/>
  <rect x="380" y="69" width="245" height="17" rx="4" fill="#FFFFFF" stroke="#DBEAFE"/>
  <text x="502" y="81" text-anchor="middle" fill="#1D4ED8" font-size="9.5" font-weight="600">MCP JSON-RPC 2.0 over Local Stdio（10 个原子工具）</text>

  <!-- Layer 2: Persistent MCP Server -->
  <rect x="6" y="92" width="728" height="58" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="16" y="101" width="136" height="20" rx="4" fill="#334155"/>
  <text x="84" y="115" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="600">Layer 2 · MCP Server</text>
  <text x="164" y="115" fill="#0F172A" font-size="12" font-weight="700">so101_lab.mcp_server（常驻单进程 · 单串口独占 · 防掉臂看门狗）</text>

  <rect x="18" y="125" width="226" height="19" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="131" y="138" text-anchor="middle" fill="#334155" font-size="9.5">自动调用拦截追踪 → tool_trace.jsonl</text>
  <rect x="256" y="125" width="228" height="19" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="370" y="138" text-anchor="middle" fill="#334155" font-size="9.5">Lifespan / SIGTERM / 180s 空闲自动安全归位</text>
  <rect x="496" y="125" width="226" height="19" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="609" y="138" text-anchor="middle" fill="#334155" font-size="9.5">严格隔离 stdout（仅 JSON-RPC），日志走 stderr</text>

  <!-- 3 Arrows down to Core Engines -->
  <line x1="128" y1="150" x2="128" y2="173" stroke="#475569" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="370" y1="150" x2="370" y2="173" stroke="#475569" stroke-width="1.5" marker-end="url(#arr-gray)"/>
  <line x1="612" y1="150" x2="612" y2="173" stroke="#475569" stroke-width="1.5" marker-end="url(#arr-gray)"/>

  <!-- Layer 3: 3 Core Engine Cards -->
  <!-- Card A: Camera & Recorder -->
  <rect x="6" y="175" width="236" height="74" rx="9" fill="#ECFDF5" stroke="#6EE7B7" stroke-width="1.2"/>
  <text x="16" y="193" fill="#065F46" font-size="10.2" font-weight="700">① 视觉与录屏 (USBCamera + Recorder)</text>
  <text x="18" y="209" fill="#064E3B" font-size="9.5">• 单读后台线程 20fps 连续录屏 + HUD 水印</text>
  <text x="18" y="223" fill="#064E3B" font-size="9.5">• camera_capture 共享帧流（零相机冲突）</text>
  <text x="18" y="237" fill="#064E3B" font-size="9.5">• 纯原始图 / 像素裁剪 / 可选像素刻度</text>

  <!-- Card B: MuJoCo Kinematics -->
  <rect x="252" y="175" width="236" height="74" rx="9" fill="#FEF3C7" stroke="#FCD34D" stroke-width="1.2"/>
  <text x="264" y="193" fill="#92400E" font-size="11" font-weight="700">② 运动学解算引擎 (SO101Kinematics)</text>
  <text x="264" y="209" fill="#78350F" font-size="9.5">• MuJoCo so101.xml (gripperframe)</text>
  <text x="264" y="223" fill="#78350F" font-size="9.5">• 多初值阻尼最小二乘 IK（平均 5.5 ms）</text>
  <text x="264" y="237" fill="#78350F" font-size="9.5">• 实测 EEPROM 关节限位 + 5° 安全边距</text>

  <!-- Card C: Safe Robot Bus -->
  <rect x="498" y="175" width="236" height="74" rx="9" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.2"/>
  <text x="510" y="193" fill="#991B1B" font-size="11" font-weight="700">③ 安全总线驱动 (SafeSO101Robot)</text>
  <text x="510" y="209" fill="#7F1D1D" font-size="9.5">• 只读遥测绝不上力矩；首次自动 pre_park 展开</text>
  <text x="510" y="223" fill="#7F1D1D" font-size="9.5">• 余弦平滑 ≤0.7rad/s · 底线 z≥-0.055m · 65°C</text>
  <text x="510" y="237" fill="#7F1D1D" font-size="9.5">• 接触停滞轻握夹爪 + 两步归位断力</text>

  <!-- Arrows down to Hardware / Archive -->
  <line x1="76" y1="249" x2="76" y2="270" stroke="#059669" stroke-width="1.4" marker-end="url(#arr-green)"/>
  <line x1="178" y1="249" x2="178" y2="270" stroke="#059669" stroke-width="1.4" marker-end="url(#arr-green)"/>
  <line x1="616" y1="249" x2="616" y2="270" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-gray)"/>

  <!-- Layer 4: Physical Hardware & Archive -->
  <rect x="6" y="272" width="142" height="40" rx="8" fill="#FFFFFF" stroke="#10B981" stroke-width="1.2"/>
  <text x="77" y="289" text-anchor="middle" fill="#065F46" font-size="10.5" font-weight="700">俯视 USB 相机 (index 0)</text>
  <text x="77" y="303" text-anchor="middle" fill="#475569" font-size="9">640×480 MJPG · 无外参标定</text>

  <rect x="158" y="272" width="330" height="40" rx="8" fill="#FFFFFF" stroke="#10B981" stroke-width="1.2"/>
  <text x="323" y="289" text-anchor="middle" fill="#065F46" font-size="10.5" font-weight="700">自动化实验对比归档 (experiments/harness_runs/)</text>
  <text x="323" y="303" text-anchor="middle" fill="#475569" font-size="9">ffmpeg 2× H.264 视频（删原 1×）· report.md · tool_trace · INDEX.md</text>

  <rect x="498" y="272" width="236" height="40" rx="8" fill="#FFFFFF" stroke="#EF4444" stroke-width="1.2"/>
  <text x="616" y="289" text-anchor="middle" fill="#991B1B" font-size="10.5" font-weight="700">SO-101 6-DoF 实体机械臂</text>
  <text x="616" y="303" text-anchor="middle" fill="#475569" font-size="9">6× Feetech STS3215 · 1Mbps USB 串口</text>
</svg>
"""


def _build_workflow_svg() -> str:
  """End-to-end 6-stage mission pipeline + inner closed-loop visual servoing SVG."""
  return """
<svg viewBox="0 0 740 218" width="100%" xmlns="http://www.w3.org/2000/svg"
     style="display:block;font-family:'PingFang SC','SF Pro Text',sans-serif;">
  <defs>
    <marker id="w-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1D4ED8"/>
    </marker>
    <marker id="w-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#D97706"/>
    </marker>
  </defs>

  <!-- Outer 6-stage Mission Flow -->
  <text x="6" y="14" fill="#334155" font-size="10.5" font-weight="700">A. 端到端六阶段任务主流程（robot harness-test-001 实际执行路径）</text>

  <!-- Stage boxes -->
  <rect x="6" y="22" width="112" height="58" rx="7" fill="#EFF6FF" stroke="#93C5FD"/>
  <text x="62" y="37" text-anchor="middle" fill="#1D4ED8" font-size="9.5" font-weight="700">1. 启动与自检</text>
  <text x="62" y="51" text-anchor="middle" fill="#334155" font-size="8.5">开录 20fps + 只读状态</text>
  <text x="62" y="63" text-anchor="middle" fill="#334155" font-size="8.5">定位绿/红/黄方块</text>
  <text x="62" y="74" text-anchor="middle" fill="#64748B" font-size="8">0s ~ 38.7s</text>

  <line x1="118" y1="51" x2="130" y2="51" stroke="#1D4ED8" stroke-width="1.4" marker-end="url(#w-arr)"/>

  <rect x="131" y="22" width="112" height="58" rx="7" fill="#FEF2F2" stroke="#FCA5A5"/>
  <text x="187" y="37" text-anchor="middle" fill="#B91C1C" font-size="9.5" font-weight="700">2. 红块闭环抓取</text>
  <text x="187" y="51" text-anchor="middle" fill="#334155" font-size="8.5">视差射线两步下探</text>
  <text x="187" y="63" text-anchor="middle" fill="#334155" font-size="8.5">接触轻握 12.1% 抬起</text>
  <text x="187" y="74" text-anchor="middle" fill="#64748B" font-size="8">38.7s ~ 235.0s</text>

  <line x1="243" y1="51" x2="255" y2="51" stroke="#1D4ED8" stroke-width="1.4" marker-end="url(#w-arr)"/>

  <rect x="256" y="22" width="112" height="58" rx="7" fill="#ECFDF5" stroke="#6EE7B7"/>
  <text x="312" y="37" text-anchor="middle" fill="#047857" font-size="9.5" font-weight="700">3. 红块叠放绿块</text>
  <text x="312" y="51" text-anchor="middle" fill="#334155" font-size="8.5">低空特写纠偏 (-10,-12px)</text>
  <text x="312" y="63" text-anchor="middle" fill="#334155" font-size="8.5">z=+0.1mm 轻放 55% 撤离</text>
  <text x="312" y="74" text-anchor="middle" fill="#64748B" font-size="8">235.0s ~ 401.8s</text>

  <line x1="368" y1="51" x2="380" y2="51" stroke="#1D4ED8" stroke-width="1.4" marker-end="url(#w-arr)"/>

  <rect x="381" y="22" width="112" height="58" rx="7" fill="#FEFCE8" stroke="#FDE047"/>
  <text x="437" y="37" text-anchor="middle" fill="#A16207" font-size="9.5" font-weight="700">4. 黄块换向抓取</text>
  <text x="437" y="51" text-anchor="middle" fill="#334155" font-size="8.5">yaw +0.65→-0.70 避遮挡</text>
  <text x="437" y="63" text-anchor="middle" fill="#334155" font-size="8.5">补肘垂 12mm · 12.2% 抓起</text>
  <text x="437" y="74" text-anchor="middle" fill="#64748B" font-size="8">401.8s ~ 768.0s</text>

  <line x1="493" y1="51" x2="505" y2="51" stroke="#1D4ED8" stroke-width="1.4" marker-end="url(#w-arr)"/>

  <rect x="506" y="22" width="112" height="58" rx="7" fill="#F5F3FF" stroke="#C4B5FD"/>
  <text x="562" y="37" text-anchor="middle" fill="#6D28D9" font-size="9.5" font-weight="700">5. 避撞置左黑垫</text>
  <text x="562" y="51" text-anchor="middle" fill="#334155" font-size="8.5">yaw=1.57 前后张爪避塔</text>
  <text x="562" y="63" text-anchor="middle" fill="#334155" font-size="8.5">3cm 净空 · 45% 微张高撤</text>
  <text x="562" y="74" text-anchor="middle" fill="#64748B" font-size="8">768.0s ~ 953.0s</text>

  <line x1="618" y1="51" x2="630" y2="51" stroke="#1D4ED8" stroke-width="1.4" marker-end="url(#w-arr)"/>

  <rect x="631" y="22" width="103" height="58" rx="7" fill="#F1F5F9" stroke="#94A3B8"/>
  <text x="682" y="37" text-anchor="middle" fill="#0F172A" font-size="9.5" font-weight="700">6. 归位与归档</text>
  <text x="682" y="51" text-anchor="middle" fill="#334155" font-size="8.5">两步断力 (0.44°)</text>
  <text x="682" y="63" text-anchor="middle" fill="#334155" font-size="8.5">2× 转码 + 删原片</text>
  <text x="682" y="74" text-anchor="middle" fill="#64748B" font-size="8">953.0s ~ 1052.5s</text>

  <!-- Inner Visual Servoing Loop -->
  <rect x="6" y="96" width="728" height="116" rx="10" fill="#FFFBEB" stroke="#FCD34D" stroke-width="1.2"/>
  <text x="18" y="114" fill="#92400E" font-size="10.5" font-weight="700">B. 单步视觉闭环伺服微循环（每个抓取 / 叠放阶段内部重复 2–4 轮，零手眼标定矩阵）</text>

  <rect x="18" y="124" width="124" height="52" rx="7" fill="#FFFFFF" stroke="#F59E0B"/>
  <text x="80" y="141" text-anchor="middle" fill="#92400E" font-size="9.5" font-weight="700">① 局部裁剪采图</text>
  <text x="80" y="155" text-anchor="middle" fill="#475569" font-size="8.5">camera_capture</text>
  <text x="80" y="168" text-anchor="middle" fill="#64748B" font-size="8">crop_box + pixel_grid</text>

  <line x1="142" y1="150" x2="158" y2="150" stroke="#D97706" stroke-width="1.5" marker-end="url(#w-arr-amber)"/>

  <rect x="160" y="124" width="144" height="52" rx="7" fill="#FFFFFF" stroke="#F59E0B"/>
  <text x="232" y="141" text-anchor="middle" fill="#92400E" font-size="9.5" font-weight="700">② 视觉偏差与视差推理</text>
  <text x="232" y="155" text-anchor="middle" fill="#475569" font-size="8.5">估爪尖-目标 (Δu, Δv)</text>
  <text x="232" y="168" text-anchor="middle" fill="#64748B" font-size="8">抵消 ∂(u,v)/∂z 与柔顺下垂</text>

  <line x1="304" y1="150" x2="320" y2="150" stroke="#D97706" stroke-width="1.5" marker-end="url(#w-arr-amber)"/>

  <rect x="322" y="124" width="126" height="52" rx="7" fill="#FFFFFF" stroke="#F59E0B"/>
  <text x="385" y="141" text-anchor="middle" fill="#92400E" font-size="9.5" font-weight="700">③ 纯数学 IK 预演</text>
  <text x="385" y="155" text-anchor="middle" fill="#475569" font-size="8.5">solve_ik (5.5ms)</text>
  <text x="385" y="168" text-anchor="middle" fill="#64748B" font-size="8">校验可达性 / 限位 / 误差</text>

  <line x1="448" y1="150" x2="464" y2="150" stroke="#D97706" stroke-width="1.5" marker-end="url(#w-arr-amber)"/>

  <rect x="466" y="124" width="124" height="52" rx="7" fill="#FFFFFF" stroke="#F59E0B"/>
  <text x="528" y="141" text-anchor="middle" fill="#92400E" font-size="9.5" font-weight="700">④ 安全平滑执行</text>
  <text x="528" y="155" text-anchor="middle" fill="#475569" font-size="8.5">robot_move_joints</text>
  <text x="528" y="168" text-anchor="middle" fill="#64748B" font-size="8">余弦限速 + FK 实测回传</text>

  <line x1="590" y1="150" x2="606" y2="150" stroke="#D97706" stroke-width="1.5" marker-end="url(#w-arr-amber)"/>

  <rect x="608" y="124" width="114" height="52" rx="7" fill="#ECFDF5" stroke="#10B981"/>
  <text x="665" y="141" text-anchor="middle" fill="#065F46" font-size="9.5" font-weight="700">⑤ 双重收敛验收</text>
  <text x="665" y="155" text-anchor="middle" fill="#064E3B" font-size="8.5">视觉贴齐 ≤ 3mm</text>
  <text x="665" y="168" text-anchor="middle" fill="#047857" font-size="8">+ 舵机负载无撞桌</text>

  <!-- Feedback return arrow -->
  <path d="M 665 176 L 665 198 L 80 198 L 80 179" fill="none" stroke="#D97706" stroke-width="1.4" stroke-dasharray="4 3" marker-end="url(#w-arr-amber)"/>
  <rect x="260" y="189" width="232" height="16" rx="4" fill="#FFFBEB"/>
  <text x="376" y="200" text-anchor="middle" fill="#B45309" font-size="8.5" font-weight="600">若存在偏差 / 视野遮挡 / 关节下垂 → 进入下一轮闭环修正</text>
</svg>
"""


def _build_charts_svg(traces: list[dict[str, Any]], total_dur_s: float) -> str:
  """Generates side-by-side data charts directly from real tool_trace.jsonl."""
  counts: dict[str, int] = {}
  times_s: dict[str, float] = {}
  for t in traces:
    k = t["tool"]
    counts[k] = counts.get(k, 0) + 1
    times_s[k] = times_s.get(k, 0.0) + t["duration_ms"] / 1000.0

  total_tool_s = sum(times_s.values())
  think_s = max(0.0, total_dur_s - total_tool_s)

  # Left chart: tool call counts (ordered)
  tool_order = [
      ("solve_ik", "#1D4ED8"),
      ("robot_move_joints", "#2563EB"),
      ("camera_capture", "#059669"),
      ("robot_set_gripper", "#D97706"),
      ("robot_get_state", "#64748B"),
      ("compute_fk", "#64748B"),
      ("robot_safe_park", "#DC2626"),
  ]
  max_c = max(counts.values()) if counts else 1

  left_bars = []
  y = 32
  for name, color in tool_order:
    c = counts.get(name, 0)
    ts = times_s.get(name, 0.0)
    bw = max(4.0, (c / max_c) * 165.0)
    left_bars.append(
        f'<text x="112" y="{y+11}" text-anchor="end" fill="#334155" font-size="9" font-family="SF Mono,Menlo,monospace">{name}</text>'
        f'<rect x="118" y="{y}" width="{bw:.1f}" height="14" rx="3" fill="{color}" opacity="0.88"/>'
        f'<text x="{123 + bw:.1f}" y="{y+11}" fill="#0F172A" font-size="8.8" font-weight="600">{c}次 ({ts:.2f}s)</text>'
    )
    y += 22

  # Right chart: phase timeline + wall-clock breakdown
  phases = [
      ("1. 初始化与规划", 38.7, "#3B82F6"),
      ("2. 红块抓取", 196.3, "#EF4444"),
      ("3. 红叠绿堆叠", 166.8, "#10B981"),
      ("4. 黄块换向抓取", 366.2, "#F59E0B"),
      ("5. 黄放左 & 归位", 284.5, "#8B5CF6"),
  ]
  max_p = max(p[1] for p in phases)
  right_bars = []
  py = 32
  for label, dur, color in phases:
    pw = max(6.0, (dur / max_p) * 162.0)
    pct = dur / total_dur_s * 100.0
    right_bars.append(
        f'<text x="96" y="{py+11}" text-anchor="end" fill="#334155" font-size="9">{label}</text>'
        f'<rect x="102" y="{py}" width="{pw:.1f}" height="14" rx="3" fill="{color}" opacity="0.88"/>'
        f'<text x="{107 + pw:.1f}" y="{py+11}" fill="#0F172A" font-size="8.8" font-weight="600">{dur:.0f}s ({pct:.0f}%)</text>'
    )
    py += 23

  # Stacked composition bar (tool exec vs VLM reasoning)
  exec_w = max(8.0, (total_tool_s / total_dur_s) * 320.0)
  think_w = 320.0 - exec_w
  exec_pct = total_tool_s / total_dur_s * 100.0
  think_pct = 100.0 - exec_pct

  return f"""
<svg viewBox="0 0 740 210" width="100%" xmlns="http://www.w3.org/2000/svg"
     style="display:block;font-family:'PingFang SC','SF Pro Text',sans-serif;">
  <!-- Left Panel -->
  <rect x="0" y="0" width="362" height="206" rx="9" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="14" y="20" fill="#0F172A" font-size="10.5" font-weight="700">图 1 · 73 次 MCP 原子工具调用分布与累计执行耗时</text>
  {''.join(left_bars)}
  <text x="14" y="196" fill="#64748B" font-size="8.3">注：73 次工具调用成功率 100%，IK 平均仅 5.5ms，采图平均 185.6ms。</text>

  <!-- Right Panel -->
  <rect x="374" y="0" width="366" height="206" rx="9" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="388" y="20" fill="#0F172A" font-size="10.5" font-weight="700">图 2 · 各阶段耗时分布与总耗时结构拆解 (总计 1052.5s)</text>
  <g transform="translate(378, 0)">
    {''.join(right_bars)}
  </g>

  <!-- Stacked composition bar -->
  <text x="392" y="160" fill="#334155" font-size="9" font-weight="700">总时间构成：工具物理/计算执行 vs 多轮 VLM 视觉推理回合</text>
  <rect x="392" y="166" width="{exec_w:.1f}" height="16" rx="3" fill="#1D4ED8"/>
  <rect x="{392 + exec_w:.1f}" y="166" width="{think_w:.1f}" height="16" rx="3" fill="#94A3B8"/>
  <text x="392" y="196" fill="#1D4ED8" font-size="8.5" font-weight="600">■ 工具执行 {total_tool_s:.1f}s ({exec_pct:.1f}%)</text>
  <text x="530" y="196" fill="#475569" font-size="8.5" font-weight="600">■ VLM 视觉推理与回合通信 {think_s:.1f}s ({think_pct:.1f}%)</text>
</svg>
"""


def build_report_html(run_dir: pathlib.Path) -> str:
  meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
  traces = [
      json.loads(line)
      for line in (run_dir / "tool_trace.jsonl").read_text(encoding="utf-8").splitlines()
      if line.strip()
  ]

  kf_dir = run_dir / "keyframes"
  mcp_frames = REPO_ROOT / "outputs" / "mcp_frames"

  imgs = {
      "init": _img_data_uri(kf_dir / "01_01_init_workbench.jpg"),
      "red_pre": _img_data_uri(kf_dir / "02_02_red_pregrasp.jpg"),
      "red_lift": _img_data_uri(kf_dir / "03_03_red_lifted.jpg"),
      "stack_off": _img_data_uri(kf_dir / "04_04_stack_offset_check.jpg"),
      "stack_ok_crop": _img_data_uri(mcp_frames / "frame_20261209_160236_329.jpg"),
      "red_stacked": _img_data_uri(kf_dir / "05_05_red_stacked_on_green.jpg"),
      "yel_occ": _img_data_uri(mcp_frames / "frame_20261209_160532_781.jpg"),
      "yel_clear": _img_data_uri(mcp_frames / "frame_20261209_160629_478.jpg"),
      "yel_pre": _img_data_uri(kf_dir / "06_06_yellow_pregrasp.jpg"),
      "yel_lift": _img_data_uri(kf_dir / "07_07_yellow_lifted.jpg"),
      "yel_clearance": _img_data_uri(mcp_frames / "frame_20261209_161031_684.jpg"),
      "final": _img_data_uri(kf_dir / "08_08_final_verified_parked.jpg"),
  }

  arch_svg = _build_arch_svg()
  workflow_svg = _build_workflow_svg()
  charts_svg = _build_charts_svg(traces, float(meta["duration_s"]))

  tool_counts = meta["tool_counts"]
  total_pages = 6

  def _footer(page_no: int) -> str:
    return (
        f'<div class="page-footer">'
        f'<span>SO101 Arm Lab · Antigravity Native Harness Report · <code>{_esc(meta["test_tag"])}</code></span>'
        f'<span>第 {page_no} / {total_pages} 页</span>'
        f'</div>'
    )

  def _header(section_label: str) -> str:
    return (
        f'<div class="page-header">'
        f'<span class="ph-left">{_esc(meta["test_tag"]).upper()} · 工作报告</span>'
        f'<span class="ph-right">{_esc(section_label)}</span>'
        f'</div>'
    )

  return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{_esc(meta["test_tag"])} 工作报告</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: #0F172A;
    font-family: "PingFang SC", "Hiragino Sans GB", "SF Pro Text", -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 9.4pt;
    line-height: 1.5;
  }}
  .page {{
    width: 210mm;
    height: 297mm;
    padding: 12mm 14mm 14mm 14mm;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    background: #FFFFFF;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}

  /* Running Header & Footer */
  .page-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 5px;
    margin-bottom: 10px;
    border-bottom: 1px solid #E2E8F0;
    font-size: 8pt;
    color: #64748B;
  }}
  .ph-left {{ font-weight: 600; letter-spacing: 0.4px; color: #1D4ED8; }}
  .ph-right {{ font-weight: 500; }}
  .page-footer {{
    position: absolute;
    left: 14mm;
    right: 14mm;
    bottom: 8mm;
    display: flex;
    justify-content: space-between;
    font-size: 7.8pt;
    color: #94A3B8;
    border-top: 1px solid #F1F5F9;
    padding-top: 5px;
  }}
  code {{
    font-family: "SF Mono", "Menlo", "Monaco", monospace;
    font-size: 8.3pt;
    background: #F1F5F9;
    color: #1E293B;
    padding: 1px 4px;
    border-radius: 3px;
  }}

  /* Cover Masthead */
  .masthead {{
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
    color: #FFFFFF;
    border-radius: 12px;
    padding: 16px 20px 15px 20px;
    margin-bottom: 12px;
  }}
  .tag-row {{
    display: flex;
    gap: 8px;
    align-items: center;
    margin-bottom: 8px;
  }}
  .pill {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 7.8pt;
    font-weight: 600;
    letter-spacing: 0.3px;
  }}
  .pill-blue {{ background: rgba(147,197,253,0.22); color: #DBEAFE; border: 1px solid rgba(147,197,253,0.45); }}
  .pill-green {{ background: rgba(16,185,129,0.22); color: #A7F3D0; border: 1px solid rgba(52,211,153,0.45); }}
  .masthead h1 {{
    margin: 0 0 6px 0;
    font-size: 16.5pt;
    line-height: 1.28;
    font-weight: 700;
    letter-spacing: -0.2px;
  }}
  .masthead .subtitle {{
    margin: 0;
    font-size: 9.3pt;
    color: #CBD5E1;
    line-height: 1.45;
  }}

  /* Section Headings */
  h2 {{
    font-size: 12pt;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 7px 0;
    padding-left: 9px;
    border-left: 3.5px solid #1D4ED8;
    line-height: 1.25;
  }}
  h3 {{
    font-size: 9.8pt;
    font-weight: 700;
    color: #1E293B;
    margin: 9px 0 4px 0;
  }}
  p {{ margin: 0 0 6px 0; }}

  /* KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin-bottom: 12px;
  }}
  .kpi-card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 8px 9px;
    text-align: center;
  }}
  .kpi-card.ok {{
    background: #ECFDF5;
    border-color: #A7F3D0;
  }}
  .kpi-label {{
    font-size: 7.5pt;
    color: #64748B;
    margin-bottom: 2px;
  }}
  .kpi-val {{
    font-size: 12.2pt;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
  }}
  .kpi-card.ok .kpi-val {{ color: #047857; }}
  .kpi-sub {{
    font-size: 7.2pt;
    color: #64748B;
    margin-top: 2px;
  }}

  /* Hero Before/After */
  .hero-compare {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .photo-card {{
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    overflow: hidden;
    background: #FFFFFF;
  }}
  .photo-card img {{
    width: 100%;
    height: 58mm;
    object-fit: cover;
    display: block;
    background: #0F172A;
  }}
  .photo-cap {{
    padding: 6px 9px;
    background: #F8FAFC;
    border-top: 1px solid #E2E8F0;
    font-size: 8.1pt;
    color: #334155;
  }}
  .photo-cap strong {{ color: #0F172A; }}

  /* Callout Boxes */
  .callout {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 4px solid #1D4ED8;
    border-radius: 7px;
    padding: 9px 12px;
    margin-bottom: 10px;
  }}
  .callout-title {{
    font-size: 9.4pt;
    font-weight: 700;
    color: #1E3A8A;
    margin-bottom: 4px;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .info-box {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 8px 11px;
  }}
  .info-box ul {{
    margin: 4px 0 0 0;
    padding-left: 15px;
    font-size: 8.4pt;
    color: #334155;
  }}
  .info-box li {{ margin-bottom: 3px; }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8pt;
    margin-top: 5px;
  }}
  th {{
    background: #F1F5F9;
    color: #0F172A;
    font-weight: 700;
    text-align: left;
    padding: 5px 7px;
    border-bottom: 1.5px solid #CBD5E1;
  }}
  td {{
    padding: 4.5px 7px;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
    color: #334155;
  }}
  tr:nth-child(even) td {{ background: #FAFBFD; }}
  .badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 7.2pt;
    font-weight: 600;
    white-space: nowrap;
  }}
  .b-ro {{ background: #DBEAFE; color: #1E40AF; }}
  .b-act {{ background: #FEE2E2; color: #991B1B; }}
  .b-rec {{ background: #D1FAE5; color: #065F46; }}
  .b-ok {{ background: #D1FAE5; color: #047857; }}

  /* Storyboard 2x4 Grid */
  .storyboard {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .sb-card {{
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    overflow: hidden;
    background: #FFFFFF;
    display: flex;
    flex-direction: column;
  }}
  .sb-img-wrap {{
    position: relative;
    height: 44mm;
    background: #0F172A;
  }}
  .sb-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }}
  .sb-badge {{
    position: absolute;
    top: 5px;
    left: 6px;
    background: rgba(15,23,42,0.82);
    color: #FFFFFF;
    font-size: 7.2pt;
    font-weight: 600;
    padding: 1.5px 6px;
    border-radius: 4px;
    font-family: "SF Mono", "Menlo", monospace;
  }}
  .sb-body {{
    padding: 5px 8px;
    background: #F8FAFC;
    border-top: 1px solid #E2E8F0;
    font-size: 7.7pt;
    line-height: 1.38;
    color: #334155;
    flex: 1;
  }}
  .sb-body strong {{ color: #0F172A; }}

  /* Tradeoff cards on Page 5 */
  .tradeoff-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
    margin-bottom: 9px;
  }}
  .mini-compare {{
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 7px 8px;
    background: #F8FAFC;
  }}
  .mini-compare-title {{
    font-size: 8.6pt;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 5px;
  }}
  .mini-imgs {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    margin-bottom: 5px;
  }}
  .mini-imgs figure {{
    margin: 0;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    overflow: hidden;
    background: #FFFFFF;
  }}
  .mini-imgs img {{
    width: 100%;
    height: 28mm;
    object-fit: cover;
    display: block;
  }}
  .mini-imgs figcaption {{
    font-size: 7pt;
    padding: 2px 5px;
    text-align: center;
    color: #334155;
    background: #FFFFFF;
  }}
  .mini-desc {{
    font-size: 7.8pt;
    color: #334155;
    line-height: 1.4;
  }}

  .decision-list {{
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-bottom: 9px;
  }}
  .dec-item {{
    display: grid;
    grid-template-columns: 20px 1fr;
    gap: 7px;
    align-items: start;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 7px;
    padding: 6px 9px;
    font-size: 8.1pt;
  }}
  .dec-num {{
    width: 19px;
    height: 19px;
    border-radius: 50%;
    background: #1D4ED8;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 8pt;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
  }}

  .safety-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 7px;
  }}
  .safety-pill {{
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 7.8pt;
  }}
  .safety-pill strong {{ color: #065F46; display: block; margin-bottom: 2px; }}

  .tree-box {{
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 7.1pt;
    line-height: 1.48;
    background: #0F172A;
    color: #E2E8F0;
    border-radius: 8px;
    padding: 8px 10px;
    white-space: pre;
    margin-top: 4px;
  }}
  .p2-table {{
    font-size: 7.5pt;
    margin-top: 4px;
  }}
  .p2-table th {{
    padding: 3.8px 6px;
  }}
  .p2-table td {{
    padding: 3.2px 6px;
    line-height: 1.35;
  }}
  .p2-table code {{
    font-size: 7.3pt;
  }}
  .nowrap {{ white-space: nowrap; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER & EXECUTIVE SUMMARY ==================== -->
<section class="page">
  <div class="masthead">
    <div class="tag-row">
      <span class="pill pill-blue">ROBOT HARNESS-TEST-001</span>
      <span class="pill pill-green">✓ 一次成功 · ZERO RETRIES</span>
      <span class="pill pill-blue">SO101 ARM LAB · 2026-12-09</span>
    </div>
    <h1>基于 Antigravity 原生 Harness 与零作弊原子工具的<br/>SO-101 机械臂视觉闭环操控工作报告</h1>
    <p class="subtitle">
      任务定义：「{_esc(meta["task_definition"])}」<br/>
      实验范围：架构设计、本地 MCP 工具实现、纯视觉闭环伺服运行全流程、关键物理权衡与量化复盘
    </p>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card ok">
      <div class="kpi-label">任务执行状态</div>
      <div class="kpi-val">SUCCESS</div>
      <div class="kpi-sub">零重试 · 零掉落 · 零碰撞</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">真实任务耗时</div>
      <div class="kpi-val">{_esc(meta["duration_human"])}</div>
      <div class="kpi-sub">工具执行 101.5s (9.6%)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">MCP 工具调用</div>
      <div class="kpi-val">{meta["total_tool_calls"]} 次</div>
      <div class="kpi-sub">100% 调用成功</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">2× 对比视频</div>
      <div class="kpi-val">517.8 s</div>
      <div class="kpi-sub">25.3 MB · 原 1× 已删</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">安全归位残差</div>
      <div class="kpi-val">0.44°</div>
      <div class="kpi-sub">两步折叠 · 扭矩已关</div>
    </div>
  </div>

  <h2>任务实机验收对比（初始态 vs. 终态归位）</h2>
  <div class="hero-compare">
    <div class="photo-card">
      <img src="{imgs['init']}" alt="初始工作台"/>
      <div class="photo-cap">
        <strong>初始工作台 [010.3s]</strong>：绿块位于黑垫右上 (u≈306, v≈290)，红块 (u≈457, v≈304) 与 45° 斜放黄块 (u≈481, v≈361) 位于木桌，机械臂断力折叠停泊。
      </div>
    </div>
    <div class="photo-card">
      <img src="{imgs['final']}" alt="终态验收"/>
      <div class="photo-cap">
        <strong>终态验收 [988.1s]</strong>：红块稳稳同心叠放于黑垫绿块正上方，黄块方正置入左侧黑垫并保留约 2cm 净空；SO-101 已两步安全归位并断力。
      </div>
    </div>
  </div>

  <div class="callout">
    <div class="callout-title">核心设计原则：路线 1 ——「零作弊、零外部 API、纯原子工具闭环」</div>
    <div style="font-size:8.4pt;color:#1E293B;line-height:1.48;">
      本次工作直接以 <strong>Antigravity 2.0</strong> 作为 Agent Harness（无需额外申请/配置模型 API Key），将 SO-101 机械臂与俯视 USB 摄像头封装为本地 Stdio <strong>MCP Server</strong> 仓库级插件。严格遵循零作弊原则：<strong>不读取任何手眼标定单应矩阵（无 <code>pixel_to_table_xy</code>）、不使用硬编码 HSV/YOLO 目标检测器、不写死任务坐标</strong>。物体识别、画面轴向与 3D 视差估计、堆叠同心度纠偏、斜块抓角换向及避撞策略全部由模型在闭环内自主推理完成。
    </div>
  </div>

  <div class="grid-2">
    <div class="info-box">
      <h3>硬件与软件运行环境</h3>
      <ul>
        <li><strong>机械臂</strong>：SO-101 Follower 6-DoF（6× Feetech STS3215，1 Mbps，<code>/dev/tty.usbmodem5B901012121</code>）</li>
        <li><strong>视觉输入</strong>：单目俯视 2MP USB 相机（<code>index 0</code>，<code>640×480</code> MJPG，无深度信息）</li>
        <li><strong>运动学模型</strong>：MuJoCo <code>robotstudio_so101/so101.xml</code>（<code>gripperframe</code> 阻尼最小二乘 IK/FK）</li>
        <li><strong>隔离运行环境</strong>：仓库内 <code>uv</code> 独立环境 <code>.venv-mcp</code>（Python 3.12 + <code>mcp 2.3</code> + <code>mujoco</code> + <code>opencv</code> + <code>feetech-servo-sdk</code>）</li>
      </ul>
    </div>
    <div class="info-box">
      <h3>本次交付成果清单</h3>
      <ul>
        <li><strong>原子工具核心</strong>：<code>src/so101_lab/atomic_tools.py</code>（相机/IK/FK/安全总线）</li>
        <li><strong>录屏归档引擎</strong>：<code>src/so101_lab/harness_archive.py</code>（20fps HUD + ffmpeg 2× 删原片）</li>
        <li><strong>本地 MCP Server</strong>：<code>src/so101_lab/mcp_server.py</code>（10 个原生工具 + 自动全链路追踪）</li>
        <li><strong>工作区插件</strong>：<code>.agents/plugins/so101-atomic-tools/</code>（含 <code>SKILL.md</code> 纯视觉伺服规范）</li>
        <li><strong>归档索引</strong>：<code>experiments/harness_runs/INDEX.md</code> &amp; <code>index.csv</code>（支持后续多轮横向对比）</li>
      </ul>
    </div>
  </div>

  {_footer(1)}
</section>

<!-- ==================== PAGE 2: SYSTEM ARCHITECTURE ==================== -->
<section class="page">
  {_header("系统架构与 10 个原生 MCP 原子工具设计")}

  <h2>系统分层架构图（Antigravity Harness → MCP Server → 实体硬件与归档）</h2>
  <div style="border:1px solid #E2E8F0;border-radius:9px;padding:6px 8px;background:#FFFFFF;margin-bottom:7px;">
    {arch_svg}
  </div>

  <div class="grid-2" style="margin-bottom:8px;">
    <div class="info-box" style="padding:6px 9px;">
      <h3 style="margin:0 0 3px 0;font-size:9pt;">为何必须采用「常驻单进程 MCP Server」？</h3>
      <ul style="font-size:7.8pt;line-height:1.38;">
        <li><strong>防空中掉臂</strong>：串口由唯一常驻进程持有，避免脚本退出丢扭矩或双进程抢占串口。</li>
        <li><strong>防相机争抢</strong>：录屏与 <code>camera_capture</code> 共享单读线程，20fps 录屏与抓拍零冲突。</li>
        <li><strong>硬安全兜底</strong>：退出信号、异常及 180s 空闲看门狗均自动触发两步安全归位断力。</li>
      </ul>
    </div>
    <div class="info-box" style="padding:6px 9px;">
      <h3 style="margin:0 0 3px 0;font-size:9pt;">零作弊边界与硬件安全硬约束</h3>
      <ul style="font-size:7.8pt;line-height:1.38;">
        <li><strong>严格零外挂</strong>：绝不加载单应矩阵或色块阈值，仅读舵机 EEPROM 自身物理限位。</li>
        <li><strong>速度与底线保护</strong>：余弦平滑 ≤0.70 rad/s，轨迹逐点校验 FK 防撞底线 <code>z ≥ -0.055m</code>。</li>
        <li><strong>过热与归位校验</strong>：65°C 热保护；归位目标钳位到可达限位，残差 ≤12° 方可断力。</li>
      </ul>
    </div>
  </div>

  <h2>MCP 原子工具接口清单（共 10 个工具，本次调用 73 次，成功率 100%）</h2>
  <table class="p2-table">
    <thead>
      <tr>
        <th style="width:18%;">工具名称</th>
        <th style="width:11%;">分类</th>
        <th style="width:48%;">功能与安全机制说明</th>
        <th style="width:10%;">调用</th>
        <th style="width:13%;">平均耗时</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="nowrap"><code>camera_capture</code></td>
        <td><span class="badge b-ro">视觉 · 只读</span></td>
        <td>清缓存抓拍最新 JPEG（内联+落盘），支持纯像素裁剪 <code>crop_box</code> 与纯像素标尺</td>
        <td class="nowrap">{tool_counts.get('camera_capture', 0)} 次</td>
        <td class="nowrap">185.6 ms</td>
      </tr>
      <tr>
        <td class="nowrap"><code>solve_ik</code></td>
        <td><span class="badge b-ro">运动学 · 只读</span></td>
        <td>MuJoCo 多初值阻尼最小二乘 IK（XYZ/偏航/俯仰 → 5 关节角、误差 mm、可达性）</td>
        <td class="nowrap">{tool_counts.get('solve_ik', 0)} 次</td>
        <td class="nowrap">5.5 ms</td>
      </tr>
      <tr>
        <td class="nowrap"><code>compute_fk</code></td>
        <td><span class="badge b-ro">运动学 · 只读</span></td>
        <td>纯正运动学验算（5 关节角 → 末端 XYZ、指尖朝向、垂直俯仰角），越障前预检</td>
        <td class="nowrap">{tool_counts.get('compute_fk', 0)} 次</td>
        <td class="nowrap">0.5 ms</td>
      </tr>
      <tr>
        <td class="nowrap"><code>robot_get_state</code></td>
        <td><span class="badge b-ro">状态 · 只读</span></td>
        <td>读取 6 舵机角度、夹爪开度、FK 坐标、电压、负载、温度与 EEPROM 限位；<strong>绝不上力矩</strong></td>
        <td class="nowrap">{tool_counts.get('robot_get_state', 0)} 次</td>
        <td class="nowrap">94.6 ms</td>
      </tr>
      <tr>
        <td class="nowrap"><code>robot_move_joints</code></td>
        <td><span class="badge b-act">执行 · 限速</span></td>
        <td>余弦平滑插值移动，首次自动经 <code>pre_park</code> 展开；校验 5° 边距、FK 底线及温度</td>
        <td class="nowrap">{tool_counts.get('robot_move_joints', 0)} 次</td>
        <td class="nowrap">3,071.5 ms</td>
      </tr>
      <tr>
        <td class="nowrap"><code>robot_set_gripper</code></td>
        <td><span class="badge b-act">执行 · 轻握</span></td>
        <td>平滑开合夹爪（0–100%）；闭合默认开启 <code>stop_on_contact</code>，触停轻握防烧毁</td>
        <td class="nowrap">{tool_counts.get('robot_set_gripper', 0)} 次</td>
        <td class="nowrap">2,717.6 ms</td>
      </tr>
      <tr>
        <td class="nowrap"><code>robot_safe_park</code></td>
        <td><span class="badge b-act">安全 · 归位</span></td>
        <td>两步经 <code>pre_park</code> 折回可达停泊位，残差 ≤12° 后关闭全部力矩（本次 0.44°）</td>
        <td class="nowrap">{tool_counts.get('robot_safe_park', 0)} 次</td>
        <td class="nowrap">11,204 ms</td>
      </tr>
      <tr>
        <td class="nowrap"><code>task_record_start</code></td>
        <td><span class="badge b-rec">归档 · 控制</span></td>
        <td>自动分配递增编号 <code>robot harness-test-NNN</code>，开启 20fps HUD 录屏与自动追踪</td>
        <td class="nowrap">1 次</td>
        <td class="nowrap">启动会话</td>
      </tr>
      <tr>
        <td class="nowrap"><code>task_record_note</code></td>
        <td><span class="badge b-rec">归档 · 日志</span></td>
        <td>刷新视频顶栏 HUD 阶段标签，记录思考权衡至 <code>thinking_log.jsonl</code> 并存关键帧</td>
        <td class="nowrap">10 次</td>
        <td class="nowrap">实时记录</td>
      </tr>
      <tr>
        <td class="nowrap"><code>task_record_stop</code></td>
        <td><span class="badge b-rec">归档 · 封装</span></td>
        <td>停录 → <code>ffmpeg</code> 2× 转码 → 删除原 1× 视频 → 生成 <code>report.md</code> 与总表 <code>INDEX.md</code></td>
        <td class="nowrap">1 次</td>
        <td class="nowrap">~14 s 转码</td>
      </tr>
    </tbody>
  </table>

  {_footer(2)}
</section>

<!-- ==================== PAGE 3: WORKFLOW & TELEMETRY ==================== -->
<section class="page">
  {_header("闭环运行流程与量化遥测分析")}

  <h2>闭环视觉伺服与六阶段任务运行流程图</h2>
  <div style="border:1px solid #E2E8F0;border-radius:10px;padding:9px;background:#FFFFFF;margin-bottom:11px;">
    {workflow_svg}
  </div>

  <h2>任务量化遥测与耗时构成分析（基于 <code>tool_trace.jsonl</code> 实测）</h2>
  <div style="margin-bottom:10px;">
    {charts_svg}
  </div>

  <div class="callout" style="margin-bottom:9px;">
    <div class="callout-title">关键量化洞察：真实瓶颈不在物理速度或算法，而在「多轮串行推理回合」</div>
    <div style="font-size:8.3pt;color:#1E293B;line-height:1.48;">
      从 73 次工具调用的毫秒级追踪可见：<strong>物理硬件与本地计算总耗时仅 <code>101.54 s</code>（占 <code>1052.54 s</code> 总时长的 <code>9.6%</code>）</strong>，其中 MuJoCo IK 解算平均仅 <code>5.5 ms</code>、相机采图平均 <code>185.6 ms</code>、机械臂 23 次平滑移动累计 <code>70.65 s</code>；其余 <strong><code>951.0 s</code>（<code>90.4%</code>）</strong> 消耗在多轮 VLM 看图思考与谨慎串行确认回合上。这为后续 <code>robot harness-test-002+</code> 提速指明了明确方向：在保证零碰撞前提下，通过并行批算相邻 IK、减少低风险区中间确认帧，可将同类复合任务耗时压降至 4–6 分钟。
    </div>
  </div>

  <div class="grid-2">
    <div class="info-box">
      <h3>单目俯视 3D 视差自建模规律</h3>
      <ul>
        <li><strong>平面雅可比</strong>：+X（臂向前）对应画面向下 (+v, ~973 px/m)；+Y（臂向左）对应画面向右 (+u, ~1270 px/m)。</li>
        <li><strong>高度视差斜率</strong>：由于单目相机略斜俯视，夹爪纯粹垂直下探 (Δz &lt; 0) 时在画面中会向<strong>左下漂移</strong>（∂u/∂z ≈ +390 px/m, ∂v/∂z ≈ -540 px/m）。</li>
        <li><strong>闭环对策</strong>：下探时不走盲目纯垂直一步到底，而是<strong>沿视差射线分两步下探</strong>并实时用 <code>crop_box</code> 锁定爪尖。</li>
      </ul>
    </div>
    <div class="info-box">
      <h3>实体机械臂柔顺下垂与接触感知实测</h3>
      <ul>
        <li><strong>肘部柔顺下垂</strong>：臂伸长至 x≈0.23m 区域时，实测 <code>elbow_flex</code> 与 <code>shoulder_lift</code> 存在约 <code>1.8°–3.2°</code> 重力追踪偏差（对应末端偏短 ~8–12mm），通过回传 FK 实测坐标及时补齐。</li>
        <li><strong>接触轻握特征</strong>：空夹开度 <code>5.76%</code>；两次夹方块均由 <code>stop_on_contact</code> 在 <code>12.10%–12.16%</code> 触发停滞（负载 184–192），抬升后维持 <code>12.95%–13.67%</code>，全程温度稳定 32–35°C。</li>
      </ul>
    </div>
  </div>

  {_footer(3)}
</section>

<!-- ==================== PAGE 4: VISUAL STORYBOARD ==================== -->
<section class="page">
  {_header("实机运行关键帧全流程可视化（8 帧实拍存档）")}

  <h2>实机执行关键帧故事板（<code>robot_harness_test_001/keyframes/</code>）</h2>
  <div class="storyboard">
    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['init']}" alt="01"/>
        <span class="sb-badge">01 · 010.3s · PLAN &amp; INIT</span>
      </div>
      <div class="sb-body">
        <strong>初始全局感知</strong>：只读自检 6 舵机健康（11.8–11.9V, 32–34°C），目视定位绿(306,290)、红(457,304)、黄(481,361)三块并锁定「先红叠绿、再黄置左」顺序。
      </div>
    </div>

    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['red_pre']}" alt="02"/>
        <span class="sb-badge">02 · 181.6s · RED PRE-GRASP</span>
      </div>
      <div class="sb-body">
        <strong>红块抓取前特写 (z=-0.028m)</strong>：经两步视差补偿下探，固定爪精准贴齐红块左侧面中心 (u≈445, v≈301)，肩肘负载 20–36（零撞桌），随即触发接触轻握。
      </div>
    </div>

    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['red_lift']}" alt="03"/>
        <span class="sb-badge">03 · 235.0s · RED LIFTED</span>
      </div>
      <div class="sb-body">
        <strong>红块一次抓起双重验收</strong>：夹爪触停于 12.10%（抬升后 12.95%），画面确认红块方正悬空离桌，下方木桌原位清空，准备高空移向黑垫绿块上方。
      </div>
    </div>

    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['stack_off']}" alt="04"/>
        <span class="sb-badge">04 · 294.7s · STACK CHECK</span>
      </div>
      <div class="sb-body">
        <strong>堆叠前低空特写纠偏 (z=+0.017m)</strong>：在距绿块顶面 ~1.5cm 处局部放大，敏锐发现红块偏右 10px、偏下 12px，避免盲放滑落，立即发起 Δx=-13mm、Δy=-11mm 精修。
      </div>
    </div>

    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['red_stacked']}" alt="05"/>
        <span class="sb-badge">05 · 401.8s · RED ON GREEN</span>
      </div>
      <div class="sb-body">
        <strong>红块一次稳叠绿块验收</strong>：二次特写确认像素级同心后，慢降 5mm 至 z=+0.0001m、温和开爪至 55% 并垂直撤离，红绿两层叠柱方正稳固。
      </div>
    </div>

    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['yel_pre']}" alt="06"/>
        <span class="sb-badge">06 · 698.0s · YELLOW PRE-GRASP</span>
      </div>
      <div class="sb-body">
        <strong>黄块换向后贴边特写 (z=-0.030m)</strong>：切换 <code>jaw_yaw=-0.70 rad</code> 消除壳体遮挡并补齐肘部下垂 12mm，固定爪完全贴齐黄块 45° 左上平面，随即合爪。
      </div>
    </div>

    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['yel_lift']}" alt="07"/>
        <span class="sb-badge">07 · 768.0s · YELLOW LIFTED</span>
      </div>
      <div class="sb-body">
        <strong>黄块一次抓起悬空验收</strong>：夹爪触停于 12.16%（抬升后 12.95%），红绿叠柱完好未扰动；随即规划 <code>jaw_yaw=1.57 rad</code> 前后张爪策略避撞叠柱。
      </div>
    </div>

    <div class="sb-card">
      <div class="sb-img-wrap">
        <img src="{imgs['final']}" alt="08"/>
        <span class="sb-badge">08 · 988.1s · FINAL PARKED</span>
      </div>
      <div class="sb-body">
        <strong>终态验收与安全归位</strong>：黄块稳落红绿叠柱左侧黑垫，垂直高撤至 z=+0.102m 越塔后两步归位断力（残差 0.44°），双子任务一次全部达标。
      </div>
    </div>
  </div>

  {_footer(4)}
</section>

<!-- ==================== PAGE 5: ENGINEERING DECISIONS & SAFETY ==================== -->
<section class="page">
  {_header("核心工程权衡、视觉纠偏实证与安全机制验证")}

  <h2>两大关键视觉闭环纠偏实证（纠正前 vs. 纠正后实拍对比）</h2>
  <div class="tradeoff-pair">
    <div class="mini-compare">
      <div class="mini-compare-title">实证 A · 堆叠同心度亚厘米纠偏（避免红块滑落）</div>
      <div class="mini-imgs">
        <figure>
          <img src="{imgs['stack_off']}" alt="offset"/>
          <figcaption>纠偏前 [294.7s]：偏 (+10, +12px)</figcaption>
        </figure>
        <figure>
          <img src="{imgs['stack_ok_crop']}" alt="aligned"/>
          <figcaption>纠偏后 [331.1s]：像素级同心对正</figcaption>
        </figure>
      </div>
      <div class="mini-desc">
        在 z=+0.017m 局部特写中发现偏差后，不冒险直接松爪，按自建雅可比微调至 (0.199, -0.139, 0.012) 并复拍确认红块完全覆齐绿块顶面，再慢降 5mm 至 z=+0.0001m 轻放。
      </div>
    </div>

    <div class="mini-compare">
      <div class="mini-compare-title">实证 B · 45° 斜块换向去遮挡（主动退回重规划）</div>
      <div class="mini-imgs">
        <figure>
          <img src="{imgs['yel_occ']}" alt="occluded"/>
          <figcaption>yaw=+0.65 [507.6s]：壳体遮挡</figcaption>
        </figure>
        <figure>
          <img src="{imgs['yel_clear']}" alt="clear"/>
          <figcaption>yaw=-0.70 [564.2s]：视野全开</figcaption>
        </figure>
      </div>
      <div class="mini-desc">
        初试 <code>jaw_yaw=+0.65 rad</code> 导致夹爪外壳从右上方斜盖住黄块，继续下探有压块风险；果断抬升换向为 <code>jaw_yaw=-0.70 rad</code>，彻底打开俯视视野并顺势贴齐左上斜边。
      </div>
    </div>
  </div>

  <h2>全程五大思考与权衡决策脉络</h2>
  <div class="decision-list">
    <div class="dec-item">
      <div class="dec-num">1</div>
      <div><strong>子任务执行顺序权衡</strong>：先完成高精度「红叠绿」，再搬运黄块至左侧黑垫；反向顺序会让黄块提前占据工作区或被堆叠时的夹爪动作碰移。</div>
    </div>
    <div class="dec-item">
      <div class="dec-num">2</div>
      <div><strong>单目视差与柔顺下垂双补偿</strong>：抓红块与黄块均采用「高悬停 → 低空裁剪 → 沿视差射线分两步下探」；抓黄块首次下探因肘部顺应偏短 ~12mm，立即结合特写与 FK 实测外推至 x=0.250m 精准补偿。</div>
    </div>
    <div class="dec-item">
      <div class="dec-num">3</div>
      <div><strong>堆叠轻放防反弹策略</strong>：放弃常规 80% 快速张爪，先微降至距绿块顶面 ~0.1mm，再以低速 <code>25%/s</code> 温和张开至 <code>55%</code> 并严格垂直撤离，杜绝横向蹭倒上层方块。</div>
    </div>
    <div class="dec-item">
      <div class="dec-num">4</div>
      <div><strong>紧邻堆叠塔的避撞开爪权衡</strong>：SO-101 活动爪默认向右侧 (+u) 大幅甩出，若在红绿叠柱左侧按 0° 偏航张爪必会扫倒叠柱！低空特写检查 [806.4s] 发现右侧爪靠近红块后，主动改用 <code>jaw_yaw=1.57 rad</code>（前后开合）+ 额外左移 1.5cm（净空 &gt; 3cm）+ 仅微张至 <code>45%</code>。</div>
    </div>
    <div class="dec-item">
      <div class="dec-num">5</div>
      <div><strong>越塔垂直高撤后再归位</strong>：放完黄块后先调用 <code>compute_fk</code> 验算纯抬升姿态，在不旋转底盘的前提下先垂直拉高至 <code>z=+0.102m</code>（远高于 5cm 两层叠柱），再触发 <code>robot_safe_park()</code>。</div>
    </div>
  </div>

  <h2>硬件安全机制实机验证清单（<code>physical_robot_safety.md</code> 合规）</h2>
  <div class="safety-grid">
    <div class="safety-pill">
      <strong>✓ 只读遥测零误动</strong>
      <code>robot_get_state</code> 全程保持力矩关闭，无上电弹跳。
    </div>
    <div class="safety-pill">
      <strong>✓ 平滑限速与热保护</strong>
      全程 ≤0.45 rad/s 余弦加减速；最高舵机温度仅 35°C（阈值 65°C）。
    </div>
    <div class="safety-pill">
      <strong>✓ 接触停滞防烧爪</strong>
      红/黄两块均自动触停轻握（12.1%–12.2%，负载 &lt; 200）。
    </div>
    <div class="safety-pill">
      <strong>✓ 硬件底线与限位校验</strong>
      24 次 IK 误差均 ≤ 2.07mm，路径全程通过 z≥-0.055m 底线校验。
    </div>
    <div class="safety-pill">
      <strong>✓ 两步防碰安全归位</strong>
      经 <code>pre_park</code> 折回可达停泊位，终态残差 0.44° 后可靠断力。
    </div>
    <div class="safety-pill">
      <strong>✓ 2× 归档与原片清理</strong>
      单读线程无丢帧，2× H.264 验存后自动删除原 1× 临时文件。
    </div>
  </div>

  {_footer(5)}
</section>

<!-- ==================== PAGE 6: EXECUTION LEDGER & ROADMAP ==================== -->
<section class="page">
  {_header("工具调用里程碑明细、归档规范与下阶段优化建议")}

  <h2>全流程工具调用里程碑汇总（73 次 MCP 调用压缩索引，完整 JSONL 见归档）</h2>
  <table>
    <thead>
      <tr>
        <th style="width:11%;">调用序号</th>
        <th style="width:13%;">时间窗口</th>
        <th style="width:15%;">任务阶段</th>
        <th style="width:43%;">核心动作与关键参数</th>
        <th style="width:18%;">实测遥测 / 结果</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="nowrap"><code>#1–#2</code></td>
        <td class="nowrap">9.9–10.3s</td>
        <td>初始化自检</td>
        <td><code>robot_get_state</code> 只读巡检 + <code>camera_capture(grid)</code> 全局初拍</td>
        <td><span class="badge b-ok">OK</span> 11.9V · 34°C</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#3–#5</code></td>
        <td class="nowrap">38.7–73.6s</td>
        <td>安全展开悬停</td>
        <td><code>solve_ik(0.21, 0, 0.07)</code> → 自动经 <code>pre_park</code> 展开 → 开爪 80%</td>
        <td><span class="badge b-ok">OK</span> 79.7% 开度</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#6–#14</code></td>
        <td class="nowrap">82.3–181.6s</td>
        <td>红块视差下探</td>
        <td>三步由 z=0.015 → -0.008 → -0.028m + 3 次局部裁剪追踪爪尖</td>
        <td><span class="badge b-ok">OK</span> 跟踪误差 0.52°</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#15–#18</code></td>
        <td class="nowrap">204.1–235.0s</td>
        <td>红块轻握抬升</td>
        <td><code>set_gripper(2%, contact)</code> → 垂直抬升至 (0.17, 0.012, 0.07) + 验帧</td>
        <td><span class="badge b-ok">OK</span> 12.1% 触停抓牢</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#19–#26</code></td>
        <td class="nowrap">247.0–331.1s</td>
        <td>堆叠搬运纠偏</td>
        <td>移至绿块上方 z=0.06→0.018m，特写纠偏 (-13, -11mm) 至同心</td>
        <td><span class="badge b-ok">OK</span> 复拍像素级同心</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#27–#32</code></td>
        <td class="nowrap">361.3–401.8s</td>
        <td>轻放叠堆验收</td>
        <td>慢降 z=+0.0001m → 25%/s 轻张至 55% → 垂直撤离至 z=0.054m</td>
        <td><span class="badge b-ok">OK</span> 红块稳叠绿块</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#33–#41</code></td>
        <td class="nowrap">428.7–507.6s</td>
        <td>黄块初探 (遮挡)</td>
        <td>高位过障至 (0.245, 0.034, 0.07)，<code>yaw=+0.65</code> 下探发现外壳遮挡</td>
        <td><span class="badge b-ok">OK</span> 主动触发换向</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#42–#54</code></td>
        <td class="nowrap">532.9–698.0s</td>
        <td>黄块换向贴边</td>
        <td>切换 <code>yaw=-0.70</code> 去遮挡；两步下探并补偿 12mm 肘部下垂至 z=-0.030m</td>
        <td><span class="badge b-ok">OK</span> 贴齐 45° 斜面</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#55–#58</code></td>
        <td class="nowrap">719.1–768.0s</td>
        <td>黄块轻握抬升</td>
        <td><code>set_gripper(2%, contact)</code> → 垂直拉升至 z=0.065m + 全景验收</td>
        <td><span class="badge b-ok">OK</span> 12.2% 触停抓牢</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#59–#69</code></td>
        <td class="nowrap">768.2–877.2s</td>
        <td>避撞放置左侧</td>
        <td><code>yaw=1.57</code> 前后张爪 + 左移至 y=-0.195m 留 3cm 净空 + 45% 微张</td>
        <td><span class="badge b-ok">OK</span> 零碰撞稳放黑垫</td>
      </tr>
      <tr>
        <td class="nowrap"><code>#70–#73</code></td>
        <td class="nowrap">935.9–988.1s</td>
        <td>越塔归位验收</td>
        <td><code>compute_fk</code> 验算垂直拉高 z=0.102m → <code>robot_safe_park</code> → 终帧</td>
        <td><span class="badge b-ok">OK</span> 残差 0.44° 断力</td>
      </tr>
    </tbody>
  </table>

  <div class="grid-2" style="margin-top:11px;">
    <div>
      <h2>实验文件归档结构（可直接横向对比）</h2>
      <div class="tree-box">experiments/harness_runs/
├── INDEX.md                 # 所有测试横向对比总表
├── index.csv                # 机器可读量化指标表
└── robot_harness_test_001/  # 自动按序号递增归档
    ├── robot_harness_test_001_2x.mp4   (25.3MB · 删原1×)
    ├── robot_harness_test_001_report.pdf  (本图文报告)
    ├── report.md            # Markdown 全量执行报告
    ├── metadata.json        # 任务定义/耗时/统计元数据
    ├── tool_trace.jsonl     # 73 条毫秒级工具调用轨迹
    ├── thinking_log.jsonl   # 10 条阶段思考与权衡日志
    └── keyframes/           # 8 张关键节点实拍帧</div>
    </div>

    <div>
      <h2>下阶段迭代与对比评测建议</h2>
      <div class="info-box" style="margin-top:4px;height:calc(100% - 26px);">
        <ul style="margin-top:2px;">
          <li><strong>提速空间（目标 17m → 5m）</strong>：工具执行仅占 9.6% (101.5s)，90.4% 为多轮回合等待；下轮可在同一回合批量并行解算连续航点 IK，并在无障碍悬停过渡期省去冗余确认帧。</li>
          <li><strong>同会话自标定复用</strong>：保持跨任务零预标定前提下，在同一长程任务的多个物体间直接复用本轮首物体已验证的视差系数与肘部下垂补偿，减少探测步数。</li>
          <li><strong>横向对比基线设计</strong>：后续 <code>robot harness-test-002+</code> 可与仓库内 <strong>ACT / SmolVLA</strong> 策略按 <code>index.csv</code> 统一对比四维指标：<em>零样本泛化能力、一次成功率、真实耗时、安全避撞率</em>。</li>
          <li><strong>复杂任务拓展</strong>：已验证「堆叠 + 相对方位摆放 + 斜块抓角」，下一步可测试三层叠塔、非规则物体（纸杯/工具）及人为中途扰动恢复。</li>
        </ul>
      </div>
    </div>
  </div>

  {_footer(6)}
</section>

</body>
</html>
"""


def render_pdf(
    run_dir: pathlib.Path,
    pdf_out: pathlib.Path,
    html_out: pathlib.Path,
) -> pathlib.Path:
  if not CHROME_BIN.is_file():
    raise FileNotFoundError(f"Google Chrome not found at {CHROME_BIN}")

  html_text = build_report_html(run_dir)
  html_out.parent.mkdir(parents=True, exist_ok=True)
  html_out.write_text(html_text, encoding="utf-8")

  pdf_out.parent.mkdir(parents=True, exist_ok=True)
  cmd = [
      str(CHROME_BIN),
      "--headless=new",
      "--disable-gpu",
      "--no-sandbox",
      "--disable-crash-reporter",
      "--user-data-dir=/tmp/so101_chrome_pdf_profile",
      "--no-pdf-header-footer",
      f"--print-to-pdf={pdf_out}",
      html_out.resolve().as_uri(),
  ]
  res = subprocess.run(cmd, capture_output=True, text=True, check=False)
  if res.returncode != 0 or not pdf_out.is_file() or pdf_out.stat().st_size < 10_000:
    raise RuntimeError(
        f"Chrome print-to-pdf failed (rc={res.returncode}): {res.stderr.strip()}"
    )
  return pdf_out


def main() -> None:
  ap = argparse.ArgumentParser(
      description="Generate illustrated A4 PDF work report for a harness test run."
  )
  ap.add_argument(
      "--run-dir",
      type=pathlib.Path,
      default=REPO_ROOT / "experiments" / "harness_runs" / "robot_harness_test_001",
  )
  ap.add_argument("--pdf-out", type=pathlib.Path, default=None)
  ap.add_argument("--html-out", type=pathlib.Path, default=None)
  args = ap.parse_args()

  run_dir = args.run_dir.resolve()
  pdf_out = args.pdf_out or (run_dir / f"{run_dir.name}_report.pdf")
  html_out = args.html_out or pathlib.Path("/tmp") / f"{run_dir.name}_report.html"
  out = render_pdf(run_dir, pdf_out, html_out)
  print(
      json.dumps(
          {
              "status": "ok",
              "pdf_path": str(out),
              "size_kb": round(out.stat().st_size / 1024.0, 1),
          },
          indent=2,
      )
  )


if __name__ == "__main__":
  main()
