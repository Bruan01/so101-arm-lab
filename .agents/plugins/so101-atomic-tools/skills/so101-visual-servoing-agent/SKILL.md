---
name: so101-visual-servoing-agent
description: >-
  Guides closed-loop tabletop manipulation on the physical SO-101 arm using ONLY
  the pure zero-cheat atomic MCP tools (camera_capture, solve_ik, compute_fk,
  robot_get_state, robot_move_joints, robot_set_gripper, robot_safe_park). Use
  when the user asks the agent to observe the workbench and pick/move objects
  through atomic tool calling without pre-calibrated homography or hardcoded
  object detectors.
---

# SO-101 Pure Visual-Servoing Agent SOP (Route 1 — Zero-Cheat)

Operate the SO-101 follower arm using **only** the pure atomic MCP tools from
`so101-atomic-tools`:

- Vision: `camera_capture`
- Kinematics: `solve_ik`, `compute_fk`
- Read-only telemetry: `robot_get_state`
- Safe low-level actuation: `robot_move_joints`, `robot_set_gripper`, `robot_safe_park`
- Recording & Experiment Archive: `task_record_start`, `task_record_note`, `task_record_stop`

**Zero-cheat rule:** Do **not** read `homography_uv_to_xy` or task coordinates
from `.robot_calibration.json`, and do **not** run hardcoded HSV/YOLO detection
scripts. Perform object recognition, camera-to-base axis discovery, and
alignment purely through iterative vision + kinematics + actuation.

**Mandatory Recording & Archiving rule:**
- At the start of every manipulation task, call `task_record_start(task_definition=..., speed_factor=2.0)` so the run is tagged `robot harness-test-NNN`, recorded continuously, and every MCP tool call is traced automatically.
- At each phase transition or key decision/trade-off (axis discovery, parallax compensation, grasp/stack adjustment, retry), call `task_record_note(phase=..., thought=..., decision=..., keyframe_path=..., keyframe_label=...)`.
- After `robot_safe_park()` and final visual verification, ALWAYS call `task_record_stop(status=..., summary=...)` to produce the 2× accelerated MP4 (auto-deleting the 1× raw video), write `report.md`, and update `experiments/harness_runs/INDEX.md` and `index.csv`.

## Closed-Loop Workflow

1. **Initial Read-Only Inspection**
   - Call `camera_capture()` to inspect the workbench. If the inline image is
     not directly rendered in your context, immediately call `read_file` on the
     returned `image_path` (or `latest_path`).
   - Call `robot_get_state()` (read-only; torque stays OFF) to verify motor
     voltages, temperatures, current joint angles, and FK `ee_xyz_m`.
   - Confirm the target object is visible and the workspace is clear.

2. **Self-Discover Camera ↔ Base Axes (No Pre-Calibration Needed)**
   - Compute a safe top-down hover pose near the center of the workspace, e.g.,
     `solve_ik(x_m=0.20, y_m=0.0, z_m=0.09)` (`pitch_from_vertical_deg=0.0`).
   - Verify `reachable == true` and `position_error_mm <= 3.0`, then move there
     with `robot_move_joints(joints_deg=..., speed_rad_s=0.40)`.
   - Capture Frame A (`camera_capture()`). Note where the gripper jaws sit in
     the image relative to the target object.
   - Perform two small orthogonal probe steps at the same safe hover height
     (`z_m = 0.09`):
     - Probe +X: `solve_ik(0.23, 0.0, 0.09)` → `robot_move_joints` → capture Frame B.
     - Probe +Y: `solve_ik(0.20, 0.03, 0.09)` → `robot_move_joints` → capture Frame C.
   - Visually compare Frames A, B, and C to infer:
     - Which image direction corresponds to robot `+X` (forward) and `+Y` (left).
     - Approximate visual scale (pixels per cm) at hover height.
   - *(Tip: You can pass `show_pixel_grid=True` to `camera_capture` for pure
     pixel-ruler reference, or `crop_box=[x1, y1, x2, y2]` to zoom in on the
     gripper + object.)*

3. **Iterative Closed-Loop XY Alignment at Hover Height**
   - Loop (typically 2–5 iterations) while keeping `z_m` at safe hover height
     (`0.07–0.09 m`):
     1. Look at the latest frame: compare the **midpoint between the two gripper
        jaws** against the **target object center**.
     2. Estimate `(dx_m, dy_m)` in robot base frame. Dampen steps near the
        target (keep single corrective moves `<= 0.04 m` once close to prevent
        overshoot).
     3. Call `solve_ik(x_new, y_new, z_hover, jaw_yaw_rad=...)` → check
        `reachable` → `robot_move_joints(...)`.
     4. Call `camera_capture()` (optionally zoomed via `crop_box`) and confirm
        alignment.
   - Stop XY servoing once the jaws are visibly centered over the target and
     oriented to close across the object's narrow width.

4. **Cautious Vertical Descent, Grasp & Lift**
   - Open the gripper wide first: `robot_set_gripper(open_pct=80.0)`.
   - Because a single overhead camera lacks metric depth, descend vertically in
     controlled steps (e.g., `z = 0.05 → 0.02 → 0.00 → -0.015 → -0.025 m`),
     keeping `(x, y)` fixed and `pitch_from_vertical_deg = 0.0`.
   - After low steps, check `camera_capture()` (for visual overlap/shadow and
     jaw framing around the object) and `loads_magnitude` in the move response
     (stop descending immediately if shoulder/elbow/wrist loads spike unexpectedly
     or the jaw tips reach the support plane).
   - Close gently: `robot_set_gripper(open_pct=2.0, stop_on_contact=True)`.
   - Lift vertically back to hover (`z_m = 0.09`) via `solve_ik` → `robot_move_joints`.

5. **Dual Grasp Verification**
   - Check BOTH:
     - **Proprioception** (`robot_get_state()`): `gripper_pct` remained well
       above empty-closed (e.g., `> 8%` for a cube) and `contact_detected` was true.
     - **Vision** (`camera_capture()`): the object is visibly held between the
       jaws / gone from its original tabletop spot.
   - If the grasp failed, open the gripper, return to hover, re-align visually,
     and retry (cap retries at `<= 3`).

6. **Safe Placement & Mandatory Safe Park**
   - If the task asks to place the object somewhere, align over the destination
     visually at hover height, descend cautiously, open gripper
     (`robot_set_gripper(open_pct=75.0)`), retreat vertically first, and confirm
     placement via `camera_capture()`.
   - **Always call `robot_safe_park()`** at the end of the task or immediately
     if any error/abort occurs. Never leave the arm elevated or hard-clamped.
