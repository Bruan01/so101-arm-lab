"""Closed-loop IK & state-machine scripted experts for all 18 ID + 6 OOD Workcell-18 tasks.

Generates clean, physically verified demonstrations in LeRobot v3 units
(6-DOF state/action + dual-camera 640x480@30fps top & wrist frames).
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from sim.mini_libero_env import PARK_Q_ARM
from so101_lab.sim_green_cube_dataset import q_rad_to_lerobot
from so101_lab.workcell18.scene import (
    BUTTON_TOP_Z,
    BUTTON_XY,
    CAM_HEIGHT,
    CAM_WIDTH,
    COASTER_TOP_Z,
    COASTER_XY,
    CUBE_HALF,
    CUP_HALF_H,
    DRAWER_BODY_BASE_POS,
    DRAWER_FLOOR_TOP_Z,
    DRAWER_HANDLE_LOCAL_X,
    DRAWER_HANDLE_Z,
    HINGED_BOX_FLOOR_Z,
    HINGED_BOX_XY,
    HINGED_LID_HINGE_POS,
    PEG_HALF_H,
    PUCK_HALF_H,
    PUCK_RADIUS,
    PUSH_ZONE_XY,
    SIM_FPS,
    SOCKET_FLOOR_Z,
    SOCKET_XY,
    SWITCH_LEVER_LEN,
    SWITCH_PIVOT_Z,
    SWITCH_XY,
    TOP_CAM_NAME,
    TRAY_A_XY,
    TRAY_B_XY,
    TRAY_FLOOR_Z,
    WRIST_CAM_NAME,
    WorkcellIndices,
    build_workcell_model,
    reset_workcell_state,
    update_panel_leds,
)
from so101_lab.workcell18.tasks import (
    TaskInstance,
    check_task_progress,
    update_task_tracker,
)


def solve_workcell_ik(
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
    max_iters: int = 160,
    damping: float = 2.0e-2,
) -> tuple[np.ndarray, float]:
    """Elbow-up multi-seed damped-LS 5-DOF IK covering close (0.12m) to far (0.28m) reach."""
    ik_data = mujoco.MjData(model)
    pos_des = np.asarray(pos_world, dtype=np.float64)[:3]
    ax_ee = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a_des = np.asarray(approach_dir, dtype=np.float64)
    a_des /= float(np.linalg.norm(a_des))

    # Enforce elbow-up configuration (elbow_flex >= -0.05) to prevent tabletop-crashing flips
    ql = q_min.copy()
    ql[2] = max(float(ql[2]), -0.05)
    qh = q_max.copy()

    pan_hint = float(np.arctan2(pos_des[1], max(pos_des[0], 0.05)))
    pan_seed = float(np.clip(-pan_hint, ql[0], qh[0]))
    r_xy = float(math.hypot(pos_des[0], pos_des[1]))

    # Choose primary heuristic matching radial distance so close/mid/far all converge < 1mm
    if r_xy < 0.18:
        heuristic = np.array([pan_seed, -0.60, 1.00, 1.15, -1.55], dtype=np.float64)
    elif r_xy < 0.23:
        heuristic = np.array([pan_seed, -0.15, 0.65, 1.08, -1.55], dtype=np.float64)
    else:
        heuristic = np.array([pan_seed, 0.22, 0.22, 1.15, -1.55], dtype=np.float64)

    seed0 = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), ql, qh)
    seeds = [
        seed0,
        heuristic,
        np.array([pan_seed, -0.65, 1.08, 1.15, 0.0], dtype=np.float64),
        np.array([pan_seed, -0.25, 0.72, 1.10, 0.0], dtype=np.float64),
        np.array([pan_seed, 0.18, 0.28, 1.15, 0.0], dtype=np.float64),
        np.array([pan_seed, 0.32, 0.05, 1.22, -1.50], dtype=np.float64),
    ]

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    eye_5 = np.eye(len(dof_indices), dtype=np.float64)
    best_q = seed0.copy()
    best_cost = float("inf")
    best_perr = float("inf")

    for s in seeds:
        q = np.clip(s.copy(), ql, qh)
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
            cost = p_err + 0.02 * r_err
            if cost < best_cost:
                best_cost = cost
                best_perr = p_err
                best_q = q.copy()
            if p_err <= 1.8e-3 and r_err <= 3.0e-2:
                return q, p_err

            mujoco.mj_jacSite(model, ik_data, jacp, jacr, site_id)
            jp = jacp[:, dof_indices]
            jr = jacr[:, dof_indices]
            j_mat = np.vstack([jp, 0.30 * jr])
            err = np.concatenate([e_pos, 0.30 * e_rot])
            jjt = j_mat @ j_mat.T + (damping**2) * np.eye(6, dtype=np.float64)
            j_pinv = j_mat.T @ np.linalg.solve(jjt, np.eye(6, dtype=np.float64))
            dq = j_pinv @ err + 0.02 * ((eye_5 - j_pinv @ j_mat) @ (heuristic - q))
            step = float(np.max(np.abs(dq)))
            if step > 0.16:
                dq *= 0.16 / step
            q = np.clip(q + dq, ql, qh)

    return best_q, best_perr


class _ExpertRunner:
    """Stateful trajectory executor with optional dual-camera frame capture."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        idx: WorkcellIndices,
        inst: TaskInstance,
        tracker: dict[str, Any],
        *,
        render_frames: bool = False,
        render_wrist: bool = True,
    ) -> None:
        self.model = model
        self.data = data
        self.idx = idx
        self.inst = inst
        self.tracker = tracker
        self.render_frames = render_frames
        self.render_wrist = render_wrist
        self.steps_per_frame = max(1, int(round(1.0 / (SIM_FPS * model.opt.timestep))))
        self.q_arm_cmd = idx.read_arm_q(data).copy()
        self.q_grip_cmd = float(data.qpos[idx.grip_qpos])
        self.frames: list[dict[str, Any]] = []
        self.renderer: mujoco.Renderer | None = (
            mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
            if render_frames
            else None
        )

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _step_and_record(self, q_arm_target: np.ndarray, q_grip_target: float) -> None:
        state_lr = self.idx.read_state_lerobot(self.data)
        action_lr = q_rad_to_lerobot(q_arm_target, q_grip_target)

        frame: dict[str, Any] = {
            "observation.state": state_lr,
            "action": action_lr,
        }
        if self.renderer is not None:
            self.renderer.update_scene(self.data, camera=TOP_CAM_NAME)
            frame["observation.images.top"] = self.renderer.render().copy()
            if self.render_wrist:
                self.renderer.update_scene(self.data, camera=WRIST_CAM_NAME)
                frame["observation.images.wrist"] = self.renderer.render().copy()
        self.frames.append(frame)

        self.data.ctrl[:] = self.idx.make_ctrl(self.model, q_arm_target, q_grip_target)
        for _ in range(self.steps_per_frame):
            mujoco.mj_step(self.model, self.data)
        self.tracker["step"] = int(self.tracker.get("step", 0)) + 1
        update_panel_leds(self.model, self.data, self.idx, self.tracker)
        update_task_tracker(self.data, self.idx, self.inst, self.tracker)

        self.q_arm_cmd = q_arm_target.copy()
        self.q_grip_cmd = float(q_grip_target)

    def move_q(
        self,
        q_arm_target: np.ndarray,
        q_grip_target: float,
        duration_s: float,
    ) -> None:
        n_frames = max(2, int(round(duration_s * SIM_FPS)))
        q0 = self.q_arm_cmd.copy()
        g0 = float(self.q_grip_cmd)
        q1 = np.asarray(q_arm_target, dtype=np.float64)
        g1 = float(q_grip_target)
        for i in range(1, n_frames + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / n_frames))
            q_i = (1.0 - alpha) * q0 + alpha * q1
            g_i = (1.0 - alpha) * g0 + alpha * g1
            self._step_and_record(q_i, g_i)

    def hold(self, duration_s: float) -> None:
        n_frames = max(1, int(round(duration_s * SIM_FPS)))
        for _ in range(n_frames):
            self._step_and_record(self.q_arm_cmd, self.q_grip_cmd)

    def solve_ik(
        self,
        pos_xyz: tuple[float, float, float] | np.ndarray,
        *,
        approach_dir: tuple[float, float, float] = (0.0, 0.0, -1.0),
        jaw_yaw: float | None = 0.0,
        use_pinch_site: bool = False,
    ) -> np.ndarray:
        site_id = self.idx.pinch_site_id if use_pinch_site else self.idx.ee_site_id
        q, _err = solve_workcell_ik(
            self.model,
            site_id,
            self.idx.arm_qpos,
            self.idx.arm_dof,
            self.idx.arm_q_min,
            self.idx.arm_q_max,
            np.asarray(pos_xyz, dtype=np.float64),
            self.q_arm_cmd,
            approach_dir=approach_dir,
            jaw_yaw_rad=jaw_yaw,
        )
        return q

    def move_ee(
        self,
        pos_xyz: tuple[float, float, float] | np.ndarray,
        q_grip: float,
        duration_s: float,
        *,
        approach_dir: tuple[float, float, float] = (0.0, 0.0, -1.0),
        jaw_yaw: float | None = 0.0,
        use_pinch_site: bool = False,
    ) -> None:
        q = self.solve_ik(
            pos_xyz,
            approach_dir=approach_dir,
            jaw_yaw=jaw_yaw,
            use_pinch_site=use_pinch_site,
        )
        self.move_q(q, q_grip, duration_s)

    def move_ee_linear(
        self,
        start_xyz: tuple[float, float, float] | np.ndarray,
        end_xyz: tuple[float, float, float] | np.ndarray,
        q_grip: float,
        duration_s: float,
        *,
        waypoints: int = 5,
        approach_dir: tuple[float, float, float] = (0.0, 0.0, -1.0),
        jaw_yaw: float | None = 0.0,
        use_pinch_site: bool = False,
    ) -> None:
        p0 = np.asarray(start_xyz, dtype=np.float64)
        p1 = np.asarray(end_xyz, dtype=np.float64)
        seg_dt = max(0.08, duration_s / waypoints)
        for i in range(1, waypoints + 1):
            frac = i / waypoints
            pt = (1.0 - frac) * p0 + frac * p1
            self.move_ee(
                pt,
                q_grip,
                seg_dt,
                approach_dir=approach_dir,
                jaw_yaw=jaw_yaw,
                use_pinch_site=use_pinch_site,
            )

    # ------------------------------------------------------------------
    # Reusable manipulation primitives
    # ------------------------------------------------------------------

    def pick_cube(
        self,
        obj_name: str,
        *,
        hover_z: float = 0.105,
        jaw_yaw: float = 0.0,
        open_rad: float = 0.50,
        close_rad: float = -0.10,
    ) -> None:
        p = self.idx.obj_pos(self.data, obj_name)
        grasp_z = max(0.011, float(p[2]) - 0.002)
        self.move_ee((p[0], p[1], hover_z), open_rad, 0.48, jaw_yaw=jaw_yaw)
        self.move_ee((p[0], p[1], grasp_z), open_rad, 0.35, jaw_yaw=jaw_yaw)
        self.move_q(self.q_arm_cmd, close_rad, 0.24)
        self.hold(0.06)
        self.move_ee((p[0], p[1], hover_z), close_rad, 0.38, jaw_yaw=jaw_yaw)

    def place_cube(
        self,
        target_xy: tuple[float, float],
        place_z: float,
        *,
        obj_name: str | None = None,
        hover_z: float = 0.110,
        release_rad: float = 0.56,
        close_rad: float = -0.10,
        jaw_yaw: float = 0.0,
    ) -> None:
        tx, ty = float(target_xy[0]), float(target_xy[1])
        self.move_ee((tx, ty, hover_z), close_rad, 0.46, jaw_yaw=jaw_yaw)
        # Re-align in hover at final wrist orientation so held object sits dead-center (<1mm)!
        if obj_name is not None:
            obj_cur = self.idx.obj_pos(self.data, obj_name)
            ee_cur = self.data.site_xpos[self.idx.ee_site_id]
            dx = float(np.clip(tx - obj_cur[0], -0.024, 0.024))
            dy = float(np.clip(ty - obj_cur[1], -0.024, 0.024))
            tx = float(ee_cur[0]) + dx
            ty = float(ee_cur[1]) + dy
            self.move_ee((tx, ty, hover_z), close_rad, 0.18, jaw_yaw=jaw_yaw)
        self.move_ee((tx, ty, place_z), close_rad, 0.38, jaw_yaw=jaw_yaw)
        self.hold(0.06)
        self.move_q(self.q_arm_cmd, release_rad, 0.22)
        self.hold(0.08)
        self.move_ee((tx, ty, hover_z), release_rad, 0.32, jaw_yaw=jaw_yaw)

    def pick_cup(self, hover_z: float = 0.145) -> None:
        p = self.idx.obj_pos(self.data, "white_cup")
        open_rad = 0.80
        close_rad = -0.12
        grasp_z = float(p[2]) + 0.004
        # Approach well above the 56mm tall cup, then descend centered on the open jaw pocket
        self.move_ee((p[0], p[1], hover_z), open_rad, 0.55, jaw_yaw=0.0)
        # Check live fixed-jaw side in world XY and offset 5mm away from fixed_jaw for huge cup clearance
        rmat = self.data.site_xmat[self.idx.ee_site_id].reshape(3, 3)
        z_axis = rmat[:, 2]  # Points from fixed_jaw toward moving_jaw
        cx = float(p[0]) - 0.005 * float(z_axis[0])
        cy = float(p[1]) - 0.005 * float(z_axis[1])
        self.move_ee((cx, cy, hover_z), open_rad, 0.16, jaw_yaw=0.0)
        self.move_ee((cx, cy, grasp_z), open_rad, 0.45, jaw_yaw=0.0)
        self.move_q(self.q_arm_cmd, close_rad, 0.30)
        self.hold(0.08)
        self.move_ee((cx, cy, hover_z), close_rad, 0.44, jaw_yaw=0.0)

    def place_cup(self, target_xy: tuple[float, float], hover_z: float = 0.135) -> None:
        tx, ty = float(target_xy[0]), float(target_xy[1])
        close_rad = -0.12
        release_rad = 0.88
        place_z = COASTER_TOP_Z + CUP_HALF_H + 0.002
        self.move_ee((tx, ty, hover_z), close_rad, 0.50, jaw_yaw=0.0)
        # Re-align cup center over coaster at final hover orientation
        obj_cur = self.idx.obj_pos(self.data, "white_cup")
        ee_cur = self.data.site_xpos[self.idx.ee_site_id]
        tx = float(ee_cur[0]) + float(np.clip(tx - obj_cur[0], -0.024, 0.024))
        ty = float(ee_cur[1]) + float(np.clip(ty - obj_cur[1], -0.024, 0.024))
        self.move_ee((tx, ty, hover_z), close_rad, 0.18, jaw_yaw=0.0)
        self.move_ee((tx, ty, place_z), close_rad, 0.44, jaw_yaw=0.0)
        self.hold(0.10)
        self.move_q(self.q_arm_cmd, release_rad, 0.24)
        self.hold(0.08)
        self.move_ee((tx, ty, hover_z), release_rad, 0.35, jaw_yaw=0.0)

    def pick_and_insert_peg(self) -> None:
        p = self.idx.obj_pos(self.data, "orange_peg")
        open_rad = 0.52
        close_rad = -0.12
        hover_z = 0.130
        grasp_z = float(p[2]) + 0.011
        self.move_ee((p[0], p[1], hover_z), open_rad, 0.50, jaw_yaw=0.0)
        self.move_ee((p[0], p[1], grasp_z), open_rad, 0.40, jaw_yaw=0.0)
        self.move_q(self.q_arm_cmd, close_rad, 0.26)
        self.hold(0.06)
        self.move_ee((p[0], p[1], hover_z), close_rad, 0.42, jaw_yaw=0.0)

        sx, sy = SOCKET_XY
        # Move to hover over socket, THEN measure live peg XY at final orientation and fine-align!
        self.move_ee((sx, sy, hover_z), close_rad, 0.50, jaw_yaw=0.0)
        peg_cur = self.idx.obj_pos(self.data, "orange_peg")
        ee_cur = self.data.site_xpos[self.idx.ee_site_id]
        tx = float(ee_cur[0]) + float(np.clip(sx - peg_cur[0], -0.024, 0.024))
        ty = float(ee_cur[1]) + float(np.clip(sy - peg_cur[1], -0.024, 0.024))
        self.move_ee((tx, ty, hover_z), close_rad, 0.20, jaw_yaw=0.0)
        self.move_ee((tx, ty, 0.075), close_rad, 0.32, jaw_yaw=0.0)
        # Re-align a second time right above socket rim (z=0.075) for <0.5mm vertical drop-in!
        peg_cur2 = self.idx.obj_pos(self.data, "orange_peg")
        ee_cur2 = self.data.site_xpos[self.idx.ee_site_id]
        tx = float(ee_cur2[0]) + float(np.clip(sx - peg_cur2[0], -0.015, 0.015))
        ty = float(ee_cur2[1]) + float(np.clip(sy - peg_cur2[1], -0.015, 0.015))
        self.move_ee((tx, ty, 0.075), close_rad, 0.16, jaw_yaw=0.0)
        insert_z = SOCKET_FLOOR_Z + PEG_HALF_H + 0.006
        self.move_ee((tx, ty, insert_z), close_rad, 0.46, jaw_yaw=0.0)
        self.hold(0.10)
        self.move_q(self.q_arm_cmd, 0.62, 0.22)
        self.hold(0.08)
        self.move_ee((tx, ty, hover_z), 0.62, 0.35, jaw_yaw=0.0)

    def open_drawer(self) -> None:
        drw_pos = self.data.xpos[self.idx.drawer_body_id].copy()
        hx = float(drw_pos[0]) + DRAWER_HANDLE_LOCAL_X
        hy = float(drw_pos[1])
        hz = DRAWER_HANDLE_Z
        # Hook closed fingers cleanly into the 24mm slot behind the handle bar and pull -X!
        slot_x = hx + 0.014
        target_x = DRAWER_BODY_BASE_POS[0] + DRAWER_HANDLE_LOCAL_X + 0.014 - 0.082
        self.move_ee((slot_x, hy, 0.105), -0.08, 0.48, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee((slot_x, hy, hz - 0.004), -0.08, 0.34, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee_linear(
            (slot_x, hy, hz - 0.004),
            (target_x, hy, hz - 0.004),
            -0.08,
            0.72,
            waypoints=6,
            jaw_yaw=0.0,
            use_pinch_site=True,
        )
        self.hold(0.05)
        self.move_ee((target_x + 0.005, hy, 0.115), -0.08, 0.30, jaw_yaw=0.0, use_pinch_site=True)

    def close_drawer(self) -> None:
        drw_pos = self.data.xpos[self.idx.drawer_body_id].copy()
        hx = float(drw_pos[0]) + DRAWER_HANDLE_LOCAL_X
        hy = float(drw_pos[1])
        hz = DRAWER_HANDLE_Z
        start_x = max(0.110, hx - 0.024)
        end_x = DRAWER_BODY_BASE_POS[0] + DRAWER_HANDLE_LOCAL_X - 0.005
        self.move_ee((start_x, hy, 0.105), -0.08, 0.45, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee((start_x, hy, hz - 0.004), -0.08, 0.30, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee_linear(
            (start_x, hy, hz - 0.004),
            (end_x, hy, hz - 0.004),
            -0.08,
            0.68,
            waypoints=6,
            jaw_yaw=0.0,
            use_pinch_site=True,
        )
        self.hold(0.06)
        self.move_ee((end_x - 0.015, hy, 0.105), -0.08, 0.30, jaw_yaw=0.0, use_pinch_site=True)

    def press_button(self) -> None:
        bx, by = BUTTON_XY
        self.move_ee((bx, by, 0.095), -0.08, 0.48, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee((bx, by, BUTTON_TOP_Z - 0.013), -0.08, 0.38, jaw_yaw=0.0, use_pinch_site=True)
        self.hold(0.18)
        self.move_ee((bx, by, 0.095), -0.08, 0.30, jaw_yaw=0.0, use_pinch_site=True)

    def flip_switch(self) -> None:
        sx, sy = SWITCH_XY
        # SWITCH_XY = (0.138, -0.155) -> sweep y in [-0.198, -0.105] stays cleanly inside r <= 0.242m!
        z_sweep = SWITCH_PIVOT_Z + 0.018
        self.move_ee((sx, sy - 0.042, 0.095), -0.08, 0.42, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee((sx, sy - 0.042, z_sweep), -0.08, 0.28, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee_linear(
            (sx, sy - 0.042, z_sweep),
            (sx, sy + 0.048, z_sweep),
            -0.08,
            0.58,
            waypoints=6,
            jaw_yaw=0.0,
            use_pinch_site=True,
        )
        self.hold(0.06)
        self.move_ee((sx, sy + 0.048, 0.100), -0.08, 0.28, jaw_yaw=0.0, use_pinch_site=True)

    def open_hinged_box(self) -> None:
        hx, hy, hz = HINGED_LID_HINGE_POS
        r_tab = 0.082  # Distance from hinge to spherical front lift knob
        tab0 = (hx - r_tab, hy, hz + 0.011)
        self.move_ee((tab0[0], tab0[1], 0.105), 0.55, 0.48, jaw_yaw=0.0)
        self.move_ee(tab0, 0.55, 0.35, jaw_yaw=0.0)
        self.move_q(self.q_arm_cmd, -0.10, 0.24)
        self.hold(0.05)

        # Follow circular arc to 1.46 rad (~84 deg); friction detent holds it wide open!
        n_arc = 7
        for i in range(1, n_arc + 1):
            theta = 1.46 * (i / n_arc)
            px = hx - r_tab * math.cos(theta)
            pz = hz + r_tab * math.sin(theta) + 0.011 * math.cos(theta)
            tilt = 0.48 * math.sin(min(theta, math.pi / 2.0))
            self.move_ee(
                (px, hy, pz),
                -0.10,
                0.16,
                approach_dir=(tilt, 0.0, -1.0),
                jaw_yaw=0.0,
            )

        self.move_q(self.q_arm_cmd, 0.55, 0.18)
        self.move_ee((hx - 0.04, hy, 0.155), 0.55, 0.30, jaw_yaw=0.0)

    def close_hinged_box(self) -> None:
        hx, hy, hz = HINGED_LID_HINGE_POS
        # Open lid rests at ~1.45 rad (tab at x~0.275, z~0.118). Approach high at (hx+0.015, 0.155),
        # dip just behind top edge (hx+0.015, 0.110), then sweep forward-and-down to shut!
        tilt_dir = (0.70, 0.0, -0.71)
        self.move_ee((hx - 0.030, hy, 0.165), -0.08, 0.32, approach_dir=(0.35, 0.0, -0.94), jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee((hx + 0.012, hy, 0.145), -0.08, 0.32, approach_dir=tilt_dir, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee((hx + 0.012, hy, 0.105), -0.08, 0.25, approach_dir=tilt_dir, jaw_yaw=0.0, use_pinch_site=True)
        self.move_ee_linear(
            (hx + 0.012, hy, 0.105),
            (hx - 0.065, hy, 0.062),
            -0.08,
            0.55,
            waypoints=5,
            approach_dir=(0.35, 0.0, -0.94),
            jaw_yaw=0.0,
            use_pinch_site=True,
        )
        self.move_ee((HINGED_BOX_XY[0], hy, 0.048), -0.08, 0.26, jaw_yaw=0.0, use_pinch_site=True)
        self.hold(0.06)
        self.move_ee((HINGED_BOX_XY[0], hy, 0.115), -0.08, 0.28, jaw_yaw=0.0, use_pinch_site=True)

    def push_puck(self) -> None:
        p = self.idx.obj_pos(self.data, "heavy_puck")
        tx, ty = PUSH_ZONE_XY
        vec = np.array([tx - p[0], ty - p[1]], dtype=np.float64)
        dist = max(float(np.linalg.norm(vec)), 1e-6)
        d = vec / dist
        start_xy = np.array([p[0], p[1]]) - d * (PUCK_RADIUS + 0.022)
        end_xy = np.array([tx, ty]) - d * (PUCK_RADIUS * 0.72)
        z_push = PUCK_HALF_H + 0.004
        yaw = math.pi / 2.0
        self.move_ee((start_xy[0], start_xy[1], 0.090), -0.08, 0.48, jaw_yaw=yaw, use_pinch_site=True)
        self.move_ee((start_xy[0], start_xy[1], z_push), -0.08, 0.34, jaw_yaw=yaw, use_pinch_site=True)
        self.move_ee_linear(
            (start_xy[0], start_xy[1], z_push),
            (end_xy[0], end_xy[1], z_push),
            -0.08,
            0.78,
            waypoints=6,
            jaw_yaw=yaw,
            use_pinch_site=True,
        )
        self.hold(0.08)
        self.move_ee((end_xy[0], end_xy[1], 0.095), -0.08, 0.30, jaw_yaw=yaw, use_pinch_site=True)


def run_workcell_expert(
    inst: TaskInstance,
    *,
    render_frames: bool = False,
    render_wrist: bool = True,
) -> tuple[bool, float, list[dict[str, Any]]]:
    """Runs the scripted expert for `inst`.

    Returns:
      (success, subgoal_fraction, frames)
    """
    model = build_workcell_model(inst.scene_state)
    data = mujoco.MjData(model)
    idx = WorkcellIndices.from_model(model)
    tracker = reset_workcell_state(model, data, idx, inst.scene_state)

    runner = _ExpertRunner(
        model,
        data,
        idx,
        inst,
        tracker,
        render_frames=render_frames,
        render_wrist=render_wrist,
    )
    tid = inst.task_id
    try:
        # Brief initial settle frames
        runner.hold(0.10)

        if tid == "T01_open_drawer":
            runner.open_drawer()

        elif tid == "T02_close_drawer":
            runner.close_drawer()

        elif tid == "T03_press_button":
            runner.press_button()

        elif tid == "T04_toggle_switch":
            runner.flip_switch()

        elif tid == "T05_open_hinged_box":
            runner.open_hinged_box()

        elif tid in ("T06_stack_two_cubes", "OOD03_stack_yellow_on_blue"):
            top_name, bot_name = (
                ("cube_red", "cube_green")
                if tid == "T06_stack_two_cubes"
                else ("cube_yellow", "cube_blue")
            )
            runner.pick_cube(top_name, hover_z=0.105)
            bot_p = idx.obj_pos(data, bot_name)
            runner.place_cube(
                (bot_p[0], bot_p[1]),
                float(bot_p[2]) + 2.0 * CUBE_HALF + 0.004,
                obj_name=top_name,
                hover_z=0.115,
                release_rad=0.52,
            )

        elif tid == "T07_insert_peg_in_socket":
            runner.pick_and_insert_peg()

        elif tid == "T08_push_puck_to_target":
            runner.push_puck()

        elif tid in ("T09_sort_color_clutter", "OOD06_red_clutter_to_tray_a"):
            target = "cube_blue" if tid == "T09_sort_color_clutter" else "cube_red"
            runner.pick_cube(target, hover_z=0.105, open_rad=0.46)
            runner.place_cube(
                TRAY_A_XY,
                TRAY_FLOOR_Z + CUBE_HALF + 0.012,
                obj_name=target,
                hover_z=0.110,
            )

        elif tid in ("T10_place_relative_left_of", "OOD02_green_left_of_cup"):
            target = "cube_yellow" if tid == "T10_place_relative_left_of" else "cube_green"
            runner.pick_cube(target, hover_z=0.120, open_rad=0.46, jaw_yaw=0.0)
            cp = idx.obj_pos(data, "white_cup")
            # Left of cup is -Y by 5.6 cm
            runner.place_cube(
                (float(cp[0]), float(cp[1]) - 0.056),
                CUBE_HALF + 0.005,
                obj_name=target,
                hover_z=0.120,
                jaw_yaw=0.0,
            )

        elif tid == "T11_cup_on_coaster_upright":
            runner.pick_cup(hover_z=0.130)
            runner.place_cup(COASTER_XY, hover_z=0.130)

        elif tid == "T12_unblock_and_pick":
            # Step 1: pick the blocking yellow cube off the red cube and place it aside
            runner.pick_cube("cube_yellow", hover_z=0.120)
            rp_init = idx.obj_pos(data, "cube_red")
            aside_y = -0.045 if rp_init[1] >= 0.010 else 0.062
            runner.place_cube((0.150, aside_y), CUBE_HALF + 0.005, obj_name="cube_yellow", hover_z=0.115)
            # Step 2: pick the unblocked red cube into tray B
            runner.pick_cube("cube_red", hover_z=0.105)
            runner.place_cube(TRAY_B_XY, TRAY_FLOOR_Z + CUBE_HALF + 0.012, obj_name="cube_red", hover_z=0.110)

        elif tid in ("T13_store_in_drawer", "OOD01_blue_in_drawer"):
            target = "cube_green" if tid == "T13_store_in_drawer" else "cube_blue"
            runner.open_drawer()
            runner.pick_cube(target, hover_z=0.105)
            drw_pos = data.xpos[idx.drawer_body_id].copy()
            runner.place_cube(
                (float(drw_pos[0]), float(drw_pos[1])),
                DRAWER_FLOOR_TOP_Z + CUBE_HALF + 0.016,
                obj_name=target,
                hover_z=0.115,
                release_rad=0.52,
            )
            runner.close_drawer()

        elif tid in ("T14_retrieve_from_drawer", "OOD05_retrieve_green_to_tray_b"):
            target, tray = (
                ("cube_red", TRAY_A_XY)
                if tid == "T14_retrieve_from_drawer"
                else ("cube_green", TRAY_B_XY)
            )
            runner.open_drawer()
            # Compact opening fits cleanly inside the 76mm wide open drawer cavity!
            runner.pick_cube(target, hover_z=0.115, open_rad=0.42, jaw_yaw=0.0)
            runner.place_cube(tray, TRAY_FLOOR_Z + CUBE_HALF + 0.012, obj_name=target, hover_z=0.115)

        elif tid == "T15_box_pack_and_close":
            runner.open_hinged_box()
            runner.pick_cube("cube_yellow", hover_z=0.110)
            runner.place_cube(
                HINGED_BOX_XY,
                HINGED_BOX_FLOOR_Z + CUBE_HALF + 0.016,
                obj_name="cube_yellow",
                hover_z=0.120,
                release_rad=0.52,
            )
            runner.close_hinged_box()

        elif tid in ("T16_load_and_activate", "OOD04_yellow_to_tray_b_and_press"):
            target, tray = (
                ("cube_blue", TRAY_A_XY)
                if tid == "T16_load_and_activate"
                else ("cube_yellow", TRAY_B_XY)
            )
            runner.pick_cube(target, hover_z=0.105)
            runner.place_cube(tray, TRAY_FLOOR_Z + CUBE_HALF + 0.012, obj_name=target, hover_z=0.110)
            runner.press_button()

        elif tid == "T17_three_block_tower":
            # Step 1: green on red
            runner.pick_cube("cube_green", hover_z=0.110, open_rad=0.46)
            rp = idx.obj_pos(data, "cube_red")
            runner.place_cube(
                (float(rp[0]), float(rp[1])),
                float(rp[2]) + 2.0 * CUBE_HALF + 0.004,
                obj_name="cube_green",
                hover_z=0.120,
                release_rad=0.52,
            )
            # Step 2: yellow on green
            runner.pick_cube("cube_yellow", hover_z=0.125, open_rad=0.46)
            gp = idx.obj_pos(data, "cube_green")
            runner.place_cube(
                (float(gp[0]), float(gp[1])),
                float(gp[2]) + 2.0 * CUBE_HALF + 0.004,
                obj_name="cube_yellow",
                hover_z=0.135,
                release_rad=0.52,
            )

        elif tid == "T18_workcell_kitting_cycle":
            # Step 1: red -> tray A
            runner.pick_cube("cube_red", hover_z=0.105, open_rad=0.46)
            runner.place_cube(TRAY_A_XY, TRAY_FLOOR_Z + CUBE_HALF + 0.012, obj_name="cube_red", hover_z=0.110)
            # Step 2: blue -> tray B
            runner.pick_cube("cube_blue", hover_z=0.105, open_rad=0.46)
            runner.place_cube(TRAY_B_XY, TRAY_FLOOR_Z + CUBE_HALF + 0.012, obj_name="cube_blue", hover_z=0.110)
            # Step 3: flip toggle switch right
            runner.flip_switch()

        else:
            raise KeyError(f"No expert implemented for task_id={tid}")

        # Return gently toward neutral hover & settle for physics verification
        runner.hold(0.25)
        ok, frac = check_task_progress(data, idx, inst, tracker)
        return ok, frac, runner.frames
    finally:
        runner.close()
