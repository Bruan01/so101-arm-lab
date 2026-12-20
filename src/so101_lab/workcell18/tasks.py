"""Task registry, deterministic samplers, and physics-verified predicates for SO101-Workcell-18.

Defines 18 ID tasks across 5 progressive capability tiers plus 6 held-out OOD
compositional generalization tasks, all sharing the exact same unified MuJoCo
workbench (`so101_lab.workcell18.scene`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from so101_lab.workcell18.scene import (
    COASTER_XY,
    CUBE_HALF,
    CUP_HALF_H,
    DEFAULT_OBJECT_POSES,
    DRAWER_BODY_BASE_POS,
    DRAWER_FLOOR_TOP_Z,
    DRAWER_INNER_HALF_X,
    DRAWER_INNER_HALF_Y,
    HINGED_BOX_FLOOR_Z,
    HINGED_BOX_INNER_HALF,
    HINGED_BOX_XY,
    PEG_HALF_H,
    PUCK_HALF_H,
    PUSH_ZONE_HALF,
    PUSH_ZONE_XY,
    SOCKET_FLOOR_Z,
    SOCKET_HOLE_HALF,
    SOCKET_XY,
    SWITCH_ON_THRESH,
    TRAY_A_XY,
    TRAY_B_XY,
    TRAY_INNER_HALF,
    WorkcellIndices,
    WorkcellSceneState,
)


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    tier: int  # 1..5 for ID tasks, 0 for OOD tasks
    skill: str
    instruction: str
    paraphrases: tuple[str, ...]
    max_steps: int
    num_subgoals: int
    is_ood: bool = False
    ood_axis: str = ""


@dataclass
class TaskInstance:
    task_id: str
    split: str  # train | eval | ood_eval
    instance_id: int
    seed: int
    instruction: str
    scene_state: WorkcellSceneState

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "split": self.split,
            "instance_id": self.instance_id,
            "seed": self.seed,
            "instruction": self.instruction,
            "scene_state": self.scene_state.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskInstance":
        return cls(
            task_id=str(d["task_id"]),
            split=str(d["split"]),
            instance_id=int(d["instance_id"]),
            seed=int(d["seed"]),
            instruction=str(d["instruction"]),
            scene_state=WorkcellSceneState.from_dict(d["scene_state"]),
        )


WORKCELL_TASKS: dict[str, TaskSpec] = {
    # --- Tier 1: Articulated & Non-Prehensile Interaction (4) ---
    "T01_open_drawer": TaskSpec(
        task_id="T01_open_drawer",
        tier=1,
        skill="articulated_pull",
        instruction="Open the sliding drawer.",
        paraphrases=(
            "Pull the sliding drawer open.",
            "Slide the drawer out by its handle.",
        ),
        max_steps=260,
        num_subgoals=1,
    ),
    "T02_close_drawer": TaskSpec(
        task_id="T02_close_drawer",
        tier=1,
        skill="articulated_push",
        instruction="Close the open drawer.",
        paraphrases=(
            "Push the sliding drawer shut.",
            "Slide the drawer back in.",
        ),
        max_steps=240,
        num_subgoals=1,
    ),
    "T03_press_button": TaskSpec(
        task_id="T03_press_button",
        tier=1,
        skill="contact_press",
        instruction="Press the red button.",
        paraphrases=(
            "Push down the red start button.",
            "Activate the red button on the control panel.",
        ),
        max_steps=200,
        num_subgoals=1,
    ),
    "T04_toggle_switch": TaskSpec(
        task_id="T04_toggle_switch",
        tier=1,
        skill="lateral_sweep",
        instruction="Flip the toggle switch to the right.",
        paraphrases=(
            "Push the toggle lever to the right position.",
            "Turn on the toggle switch by flipping it right.",
        ),
        max_steps=220,
        num_subgoals=1,
    ),
    # --- Tier 2: Precision Stacking, Arc Trajectory, Insertion & Pushing (4) ---
    "T05_open_hinged_box": TaskSpec(
        task_id="T05_open_hinged_box",
        tier=2,
        skill="arc_articulated",
        instruction="Open the lid of the hinged box.",
        paraphrases=(
            "Flip open the hinged storage box lid.",
            "Lift the lid of the storage box.",
        ),
        max_steps=260,
        num_subgoals=1,
    ),
    "T06_stack_two_cubes": TaskSpec(
        task_id="T06_stack_two_cubes",
        tier=2,
        skill="precision_stack",
        instruction="Stack the red cube on top of the green cube.",
        paraphrases=(
            "Pick up the red block and stack it on the green block.",
            "Place the red cube neatly atop the green cube.",
        ),
        max_steps=320,
        num_subgoals=1,
    ),
    "T07_insert_peg_in_socket": TaskSpec(
        task_id="T07_insert_peg_in_socket",
        tier=2,
        skill="precision_insertion",
        instruction="Pick up the orange peg and insert it into the socket.",
        paraphrases=(
            "Place the orange peg vertically into the socket hole.",
            "Insert the orange cylinder peg into the fixture socket.",
        ),
        max_steps=340,
        num_subgoals=1,
    ),
    "T08_push_puck_to_target": TaskSpec(
        task_id="T08_push_puck_to_target",
        tier=2,
        skill="non_prehensile_push",
        instruction="Push the heavy gray puck into the target zone.",
        paraphrases=(
            "Slide the gray puck across the table into the marked target square.",
            "Nudge the heavy puck inside the target zone.",
        ),
        max_steps=280,
        num_subgoals=1,
    ),
    # --- Tier 3: Language Grounding, Clutter, Spatial & Causal Unblocking (4) ---
    "T09_sort_color_clutter": TaskSpec(
        task_id="T09_sort_color_clutter",
        tier=3,
        skill="clutter_grounding",
        instruction="Pick the blue cube among the distractors and place it in tray A.",
        paraphrases=(
            "Find the blue block in the clutter and put it into blue tray A.",
            "Sort the blue cube into tray A without moving the others.",
        ),
        max_steps=320,
        num_subgoals=1,
    ),
    "T10_place_relative_left_of": TaskSpec(
        task_id="T10_place_relative_left_of",
        tier=3,
        skill="relational_spatial",
        instruction="Place the yellow cube to the left of the white cup.",
        paraphrases=(
            "Pick up the yellow block and set it on the left side of the white cup.",
            "Move the yellow cube right next to the left of the cup.",
        ),
        max_steps=320,
        num_subgoals=1,
    ),
    "T11_cup_on_coaster_upright": TaskSpec(
        task_id="T11_cup_on_coaster_upright",
        tier=3,
        skill="upright_geometry",
        instruction="Pick up the white cup and place it upright on the coaster.",
        paraphrases=(
            "Set the white cup standing upright on the round green coaster.",
            "Move the cup onto the circular coaster without tipping it.",
        ),
        max_steps=340,
        num_subgoals=1,
    ),
    "T12_unblock_and_pick": TaskSpec(
        task_id="T12_unblock_and_pick",
        tier=3,
        skill="causal_unblocking",
        instruction="Move the blocking cube aside and put the red cube into tray B.",
        paraphrases=(
            "First clear the yellow cube off the red cube, then place the red cube in tray B.",
            "Unblock the red cube and transfer it to tray B.",
        ),
        max_steps=560,
        num_subgoals=2,
    ),
    # --- Tier 4: Long-Horizon Articulated + Pick-Place Chaining (4) ---
    "T13_store_in_drawer": TaskSpec(
        task_id="T13_store_in_drawer",
        tier=4,
        skill="chain_store_drawer",
        instruction="Open the drawer, put the green cube inside, and close the drawer.",
        paraphrases=(
            "Store the green cube inside the sliding drawer and shut it.",
            "Pull the drawer open, drop the green block in, then push the drawer closed.",
        ),
        max_steps=720,
        num_subgoals=3,
    ),
    "T14_retrieve_from_drawer": TaskSpec(
        task_id="T14_retrieve_from_drawer",
        tier=4,
        skill="pomdp_retrieve_drawer",
        instruction="Open the drawer and move the red cube into tray A.",
        paraphrases=(
            "Pull open the drawer, take out the hidden red cube, and place it in tray A.",
            "Retrieve the red block from inside the drawer and put it in tray A.",
        ),
        max_steps=580,
        num_subgoals=2,
    ),
    "T15_box_pack_and_close": TaskSpec(
        task_id="T15_box_pack_and_close",
        tier=4,
        skill="chain_pack_box",
        instruction="Open the hinged box, put the yellow cube inside, and close the lid.",
        paraphrases=(
            "Lift the box lid, place the yellow block inside, and shut the lid.",
            "Pack the yellow cube into the hinged storage box and close it.",
        ),
        max_steps=720,
        num_subgoals=3,
    ),
    "T16_load_and_activate": TaskSpec(
        task_id="T16_load_and_activate",
        tier=4,
        skill="chain_load_activate",
        instruction="Put the blue cube into tray A and press the red button.",
        paraphrases=(
            "Load the blue block into tray A, then push the red start button.",
            "Place the blue cube in tray A and activate the red button.",
        ),
        max_steps=540,
        num_subgoals=2,
    ),
    # --- Tier 5: Master Multi-Step Assembly & Workcell Cycle (2) ---
    "T17_three_block_tower": TaskSpec(
        task_id="T17_three_block_tower",
        tier=5,
        skill="multi_stack_tower",
        instruction="Build a three-cube tower: green on red, then yellow on green.",
        paraphrases=(
            "Stack the green cube on the red cube, and then stack the yellow cube on top.",
            "Assemble a three-level tower from bottom to top: red, green, yellow.",
        ),
        max_steps=660,
        num_subgoals=2,
    ),
    "T18_workcell_kitting_cycle": TaskSpec(
        task_id="T18_workcell_kitting_cycle",
        tier=5,
        skill="full_kitting_cycle",
        instruction="Sort the red cube into tray A, the blue cube into tray B, and flip the switch.",
        paraphrases=(
            "Put the red block in tray A, the blue block in tray B, then flip the toggle switch right.",
            "Complete the kitting cycle: red to tray A, blue to tray B, and turn on the switch.",
        ),
        max_steps=820,
        num_subgoals=3,
    ),
}

OOD_TASKS: dict[str, TaskSpec] = {
    "OOD01_blue_in_drawer": TaskSpec(
        task_id="OOD01_blue_in_drawer",
        tier=0,
        skill="chain_store_drawer",
        instruction="Open the drawer, put the blue cube inside, and close the drawer.",
        paraphrases=(),
        max_steps=720,
        num_subgoals=3,
        is_ood=True,
        ood_axis="unseen_object_fixture_combination",
    ),
    "OOD02_green_left_of_cup": TaskSpec(
        task_id="OOD02_green_left_of_cup",
        tier=0,
        skill="relational_spatial",
        instruction="Place the green cube to the left of the white cup.",
        paraphrases=(),
        max_steps=320,
        num_subgoals=1,
        is_ood=True,
        ood_axis="unseen_spatial_color_binding",
    ),
    "OOD03_stack_yellow_on_blue": TaskSpec(
        task_id="OOD03_stack_yellow_on_blue",
        tier=0,
        skill="precision_stack",
        instruction="Stack the yellow cube on top of the blue cube.",
        paraphrases=(),
        max_steps=320,
        num_subgoals=1,
        is_ood=True,
        ood_axis="unseen_stack_pair",
    ),
    "OOD04_yellow_to_tray_b_and_press": TaskSpec(
        task_id="OOD04_yellow_to_tray_b_and_press",
        tier=0,
        skill="chain_load_activate",
        instruction="Put the yellow cube into tray B and press the red button.",
        paraphrases=(),
        max_steps=540,
        num_subgoals=2,
        is_ood=True,
        ood_axis="unseen_chain_combination",
    ),
    "OOD05_retrieve_green_to_tray_b": TaskSpec(
        task_id="OOD05_retrieve_green_to_tray_b",
        tier=0,
        skill="pomdp_retrieve_drawer",
        instruction="Open the drawer and move the green cube into tray B.",
        paraphrases=(),
        max_steps=580,
        num_subgoals=2,
        is_ood=True,
        ood_axis="unseen_pomdp_target_goal",
    ),
    "OOD06_red_clutter_to_tray_a": TaskSpec(
        task_id="OOD06_red_clutter_to_tray_a",
        tier=0,
        skill="clutter_grounding",
        instruction="Pick the red cube among the distractors and place it in tray A.",
        paraphrases=(),
        max_steps=320,
        num_subgoals=1,
        is_ood=True,
        ood_axis="unseen_clutter_target",
    ),
}

ALL_TASKS: dict[str, TaskSpec] = {**WORKCELL_TASKS, **OOD_TASKS}
TASK_ORDER: tuple[str, ...] = tuple(WORKCELL_TASKS.keys())
OOD_TASK_ORDER: tuple[str, ...] = tuple(OOD_TASKS.keys())

# Clean outer parking slots for objects that are not the primary active targets of an episode.
# Always visible in top camera so every episode shares the exact same 7-object visual inventory.
PARK_SLOTS: dict[str, tuple[float, float]] = {
    "cube_red": (0.315, 0.068),
    "cube_green": (0.315, -0.015),
    "cube_blue": (0.275, -0.195),
    "cube_yellow": (0.275, -0.240),
    "white_cup": (0.305, 0.195),
    "orange_peg": (0.300, 0.128),
    "heavy_puck": (0.320, -0.215),
}


def _sample_points_with_clearance(
    rng: np.random.Generator,
    count: int,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    min_dist: float = 0.048,
    avoid: list[tuple[float, float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Rejection-samples 2D points with pairwise and obstacle clearances."""
    avoid_list = avoid or []
    for _attempt in range(300):
        pts: list[tuple[float, float]] = []
        ok = True
        for _ in range(count):
            found = False
            for _inner in range(80):
                x = float(rng.uniform(x_bounds[0], x_bounds[1]))
                y = float(rng.uniform(y_bounds[0], y_bounds[1]))
                if any(math.hypot(x - px, y - py) < min_dist for px, py in pts):
                    continue
                if any(math.hypot(x - ax, y - ay) < ar for ax, ay, ar in avoid_list):
                    continue
                pts.append((x, y))
                found = True
                break
            if not found:
                ok = False
                break
        if ok:
            return pts
    raise RuntimeError(f"Failed to sample {count} non-overlapping points in {x_bounds}x{y_bounds}")


def _base_parked_poses(rng: np.random.Generator) -> dict[str, tuple[float, float, float, float]]:
    """Returns all 7 objects neatly placed in outer staging slots with tiny jitter."""
    poses: dict[str, tuple[float, float, float, float]] = {}
    z_map = {
        "cube_red": CUBE_HALF + 0.001,
        "cube_green": CUBE_HALF + 0.001,
        "cube_blue": CUBE_HALF + 0.001,
        "cube_yellow": CUBE_HALF + 0.001,
        "white_cup": CUP_HALF_H + 0.001,
        "orange_peg": PEG_HALF_H + 0.001,
        "heavy_puck": PUCK_HALF_H + 0.001,
    }
    for name, (px, py) in PARK_SLOTS.items():
        jx = float(rng.uniform(-0.005, 0.005))
        jy = float(rng.uniform(-0.005, 0.005))
        yaw = float(rng.uniform(-0.3, 0.3))
        poses[name] = (px + jx, py + jy, z_map[name], yaw)
    return poses


def sample_task_instance(
    task_id: str,
    split: str,
    instance_id: int,
    seed: int,
    *,
    use_paraphrase: bool = False,
) -> TaskInstance:
    """Deterministically samples a physically feasible initial scene for any task."""
    spec = ALL_TASKS[task_id]
    rng = np.random.default_rng(seed)

    # Instruction selection (canonical for eval, optional paraphrase for train)
    if use_paraphrase and spec.paraphrases and split == "train":
        choices = (spec.instruction, *spec.paraphrases)
        instruction = str(choices[int(rng.integers(0, len(choices)))])
    else:
        instruction = spec.instruction

    poses = _base_parked_poses(rng)
    drawer_q = 0.0
    lid_q = 0.0
    switch_q = -0.50

    # Mild visual lighting jitter for robustness
    light_diffuse = float(rng.uniform(0.60, 0.78))

    # Central open wood workspace: x in [0.134, 0.176], y in [-0.036, 0.060]
    # Completely clear of open drawer, hinged box front knob (x=0.202), peg socket, coaster, and trays.
    if task_id == "T01_open_drawer":
        drawer_q = 0.0
        pts = _sample_points_with_clearance(rng, 2, (0.138, 0.174), (-0.015, 0.055), 0.046)
        poses["cube_red"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))
        poses["cube_blue"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T02_close_drawer":
        drawer_q = float(rng.uniform(0.068, 0.078))
        pts = _sample_points_with_clearance(rng, 2, (0.138, 0.174), (-0.010, 0.055), 0.046)
        poses["cube_green"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))
        poses["cube_yellow"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T03_press_button":
        pts = _sample_points_with_clearance(rng, 2, (0.138, 0.174), (-0.025, 0.055), 0.046)
        poses["cube_red"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))
        poses["cube_green"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T04_toggle_switch":
        switch_q = float(rng.uniform(-0.54, -0.44))
        pts = _sample_points_with_clearance(rng, 2, (0.138, 0.174), (-0.025, 0.055), 0.046)
        poses["cube_blue"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))
        poses["cube_yellow"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T05_open_hinged_box":
        lid_q = 0.0
        pts = _sample_points_with_clearance(rng, 2, (0.136, 0.170), (-0.025, 0.055), 0.046)
        poses["cube_red"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))
        poses["cube_yellow"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id in ("T06_stack_two_cubes", "OOD03_stack_yellow_on_blue"):
        pts = _sample_points_with_clearance(rng, 3, (0.136, 0.176), (-0.032, 0.056), 0.046)
        if task_id == "T06_stack_two_cubes":
            a, b, dist = "cube_red", "cube_green", "cube_blue"
        else:
            a, b, dist = "cube_yellow", "cube_blue", "cube_red"
        poses[a] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.25, 0.25)))
        poses[b] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.15, 0.15)))
        poses[dist] = (pts[2][0], pts[2][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T07_insert_peg_in_socket":
        pts = _sample_points_with_clearance(rng, 2, (0.140, 0.176), (-0.025, 0.048), 0.052)
        poses["orange_peg"] = (pts[0][0], pts[0][1], PEG_HALF_H + 0.0005, 0.0)
        poses["cube_green"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T08_push_puck_to_target":
        px = float(rng.uniform(0.168, 0.184))
        py = float(rng.uniform(0.044, 0.056))
        poses["heavy_puck"] = (px, py, PUCK_HALF_H + 0.001, 0.0)

    elif task_id in ("T09_sort_color_clutter", "OOD06_red_clutter_to_tray_a"):
        pts = _sample_points_with_clearance(rng, 4, (0.134, 0.178), (-0.036, 0.062), 0.043)
        for name, (x, y) in zip(("cube_red", "cube_green", "cube_blue", "cube_yellow"), pts):
            poses[name] = (x, y, CUBE_HALF + 0.001, float(rng.uniform(-0.25, 0.25)))

    elif task_id in ("T10_place_relative_left_of", "OOD02_green_left_of_cup"):
        cup_x = float(rng.uniform(0.152, 0.176))
        cup_y = float(rng.uniform(-0.004, 0.012))
        poses["white_cup"] = (cup_x, cup_y, CUP_HALF_H + 0.0005, 0.0)
        target_cube = "cube_yellow" if task_id == "T10_place_relative_left_of" else "cube_green"
        cube_x = float(rng.uniform(0.144, 0.174))
        cube_y = float(rng.uniform(0.056, 0.068))
        poses[target_cube] = (cube_x, cube_y, CUBE_HALF + 0.001, float(rng.uniform(-0.20, 0.20)))

    elif task_id == "T11_cup_on_coaster_upright":
        pts = _sample_points_with_clearance(rng, 2, (0.140, 0.176), (-0.028, 0.042), 0.052)
        poses["white_cup"] = (pts[0][0], pts[0][1], CUP_HALF_H + 0.0005, 0.0)
        poses["cube_blue"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T12_unblock_and_pick":
        rx = float(rng.uniform(0.142, 0.174))
        ry = float(rng.uniform(-0.015, 0.045))
        poses["cube_red"] = (rx, ry, CUBE_HALF + 0.001, 0.0)
        poses["cube_yellow"] = (
            rx + float(rng.uniform(-0.002, 0.002)),
            ry + float(rng.uniform(-0.002, 0.002)),
            3.0 * CUBE_HALF + 0.002,
            0.0,
        )

    elif task_id in ("T13_store_in_drawer", "OOD01_blue_in_drawer"):
        drawer_q = 0.0
        target = "cube_green" if task_id == "T13_store_in_drawer" else "cube_blue"
        dist = "cube_red" if target == "cube_green" else "cube_yellow"
        pts = _sample_points_with_clearance(rng, 2, (0.140, 0.175), (-0.015, 0.055), 0.046)
        poses[target] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.25, 0.25)))
        poses[dist] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id in ("T14_retrieve_from_drawer", "OOD05_retrieve_green_to_tray_b"):
        drawer_q = 0.0
        target = "cube_red" if task_id == "T14_retrieve_from_drawer" else "cube_green"
        dx = DRAWER_BODY_BASE_POS[0] + float(rng.uniform(-0.008, 0.008))
        dy = DRAWER_BODY_BASE_POS[1] + float(rng.uniform(-0.008, 0.008))
        poses[target] = (dx, dy, DRAWER_FLOOR_TOP_Z + CUBE_HALF + 0.001, 0.0)
        dist = "cube_yellow" if target == "cube_red" else "cube_blue"
        poses[dist] = (float(rng.uniform(0.145, 0.172)), float(rng.uniform(0.005, 0.050)), CUBE_HALF + 0.001, 0.2)

    elif task_id == "T15_box_pack_and_close":
        lid_q = 0.0
        pts = _sample_points_with_clearance(rng, 2, (0.138, 0.172), (-0.025, 0.055), 0.046)
        poses["cube_yellow"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.25, 0.25)))
        poses["cube_blue"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id in ("T16_load_and_activate", "OOD04_yellow_to_tray_b_and_press"):
        target = "cube_blue" if task_id == "T16_load_and_activate" else "cube_yellow"
        dist = "cube_green" if target == "cube_blue" else "cube_red"
        pts = _sample_points_with_clearance(rng, 2, (0.138, 0.175), (-0.025, 0.055), 0.046)
        poses[target] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.25, 0.25)))
        poses[dist] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    elif task_id == "T17_three_block_tower":
        pts = _sample_points_with_clearance(rng, 3, (0.136, 0.175), (-0.032, 0.058), 0.046)
        poses["cube_red"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, 0.0)
        poses["cube_green"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.20, 0.20)))
        poses["cube_yellow"] = (pts[2][0], pts[2][1], CUBE_HALF + 0.001, float(rng.uniform(-0.20, 0.20)))

    elif task_id == "T18_workcell_kitting_cycle":
        switch_q = -0.50
        pts = _sample_points_with_clearance(rng, 3, (0.136, 0.175), (-0.032, 0.058), 0.046)
        poses["cube_red"] = (pts[0][0], pts[0][1], CUBE_HALF + 0.001, float(rng.uniform(-0.25, 0.25)))
        poses["cube_blue"] = (pts[1][0], pts[1][1], CUBE_HALF + 0.001, float(rng.uniform(-0.25, 0.25)))
        poses["cube_green"] = (pts[2][0], pts[2][1], CUBE_HALF + 0.001, float(rng.uniform(-0.35, 0.35)))

    else:
        raise KeyError(f"Unknown task_id: {task_id}")

    return TaskInstance(
        task_id=task_id,
        split=split,
        instance_id=instance_id,
        seed=seed,
        instruction=instruction,
        scene_state=WorkcellSceneState(
            drawer_q=drawer_q,
            lid_q=lid_q,
            switch_q=switch_q,
            object_poses=poses,
            light_diffuse=light_diffuse,
        ),
    )


# ---------------------------------------------------------------------------
# Geometric & physical helper predicates
# ---------------------------------------------------------------------------

def _in_tray(pos: np.ndarray, tray_xy: tuple[float, float], z_max: float = 0.042) -> bool:
    return (
        abs(float(pos[0]) - tray_xy[0]) <= TRAY_INNER_HALF - 0.004
        and abs(float(pos[1]) - tray_xy[1]) <= TRAY_INNER_HALF - 0.004
        and 0.008 <= float(pos[2]) <= z_max
    )


def _in_drawer(data: mujoco.MjData, idx: WorkcellIndices, obj_name: str) -> bool:
    drw_pos = data.xpos[idx.drawer_body_id]
    p = idx.obj_pos(data, obj_name)
    return (
        abs(float(p[0] - drw_pos[0])) <= DRAWER_INNER_HALF_X - 0.002
        and abs(float(p[1] - drw_pos[1])) <= DRAWER_INNER_HALF_Y - 0.002
        and DRAWER_FLOOR_TOP_Z <= float(p[2]) <= 0.042
    )


def _in_hinged_box(pos: np.ndarray) -> bool:
    return (
        abs(float(pos[0]) - HINGED_BOX_XY[0]) <= HINGED_BOX_INNER_HALF - 0.002
        and abs(float(pos[1]) - HINGED_BOX_XY[1]) <= HINGED_BOX_INNER_HALF - 0.002
        and HINGED_BOX_FLOOR_Z <= float(pos[2]) <= 0.038
    )


def _is_stacked(top_pos: np.ndarray, bot_pos: np.ndarray) -> bool:
    xy = math.hypot(float(top_pos[0] - bot_pos[0]), float(top_pos[1] - bot_pos[1]))
    dz = float(top_pos[2] - bot_pos[2])
    return xy <= 0.020 and 0.021 <= dz <= 0.036


def _ee_clear_of(data: mujoco.MjData, idx: WorkcellIndices, pos: np.ndarray, min_dist: float = 0.024) -> bool:
    ee = data.site_xpos[idx.ee_site_id]
    return float(np.linalg.norm(ee - pos)) >= min_dist


def update_task_tracker(
    data: mujoco.MjData,
    idx: WorkcellIndices,
    inst: TaskInstance,
    tracker: dict[str, Any],
) -> None:
    """Tracks ordered/temporal milestones during an episode."""
    step = int(tracker.get("step", 0))
    if _in_tray(idx.obj_pos(data, "cube_blue"), TRAY_A_XY):
        if tracker.get("tray_a_blue_step") is None:
            tracker["tray_a_blue_step"] = step
    if _in_tray(idx.obj_pos(data, "cube_yellow"), TRAY_B_XY):
        if tracker.get("tray_b_yellow_step") is None:
            tracker["tray_b_yellow_step"] = step
    if float(data.qpos[idx.drawer_qpos]) >= 0.060:
        tracker["drawer_was_opened"] = True
    if float(data.qpos[idx.lid_qpos]) >= 1.10:
        tracker["lid_was_opened"] = True


def check_task_progress(
    data: mujoco.MjData,
    idx: WorkcellIndices,
    inst: TaskInstance,
    tracker: dict[str, Any],
) -> tuple[bool, float]:
    """Returns (full_success, subgoal_fraction in [0.0, 1.0])."""
    tid = inst.task_id
    drw_q = float(data.qpos[idx.drawer_qpos])
    lid_q = float(data.qpos[idx.lid_qpos])
    sw_q = float(data.qpos[idx.switch_qpos])
    btn_latched = bool(tracker.get("button_pressed", False))

    if tid == "T01_open_drawer":
        ok = drw_q >= 0.066
        return ok, min(1.0, max(0.0, drw_q / 0.066))

    if tid == "T02_close_drawer":
        ok = drw_q <= 0.012
        return ok, 1.0 if ok else min(0.95, max(0.0, (0.075 - drw_q) / 0.063))

    if tid == "T03_press_button":
        return btn_latched, 1.0 if btn_latched else 0.0

    if tid == "T04_toggle_switch":
        ok = sw_q >= SWITCH_ON_THRESH
        return ok, 1.0 if ok else max(0.0, (sw_q + 0.50) / (SWITCH_ON_THRESH + 0.50))

    if tid == "T05_open_hinged_box":
        ok = lid_q >= 1.25
        return ok, min(1.0, max(0.0, lid_q / 1.25))

    if tid in ("T06_stack_two_cubes", "OOD03_stack_yellow_on_blue"):
        top_name, bot_name = ("cube_red", "cube_green") if tid == "T06_stack_two_cubes" else ("cube_yellow", "cube_blue")
        top_p, bot_p = idx.obj_pos(data, top_name), idx.obj_pos(data, bot_name)
        ok = _is_stacked(top_p, bot_p) and _ee_clear_of(data, idx, top_p, 0.022)
        return ok, 1.0 if ok else 0.0

    if tid == "T07_insert_peg_in_socket":
        p = idx.obj_pos(data, "orange_peg")
        in_xy = (
            abs(float(p[0]) - SOCKET_XY[0]) <= SOCKET_HOLE_HALF + 0.002
            and abs(float(p[1]) - SOCKET_XY[1]) <= SOCKET_HOLE_HALF + 0.002
        )
        seated_z = SOCKET_FLOOR_Z + PEG_HALF_H - 0.006 <= float(p[2]) <= SOCKET_FLOOR_Z + PEG_HALF_H + 0.012
        upright = idx.obj_up_cos(data, "orange_peg") >= 0.93
        ok = in_xy and seated_z and upright and _ee_clear_of(data, idx, p, 0.022)
        return ok, 1.0 if ok else (0.5 if in_xy else 0.0)

    if tid == "T08_push_puck_to_target":
        p = idx.obj_pos(data, "heavy_puck")
        in_xy = (
            abs(float(p[0]) - PUSH_ZONE_XY[0]) <= PUSH_ZONE_HALF - 0.002
            and abs(float(p[1]) - PUSH_ZONE_XY[1]) <= PUSH_ZONE_HALF - 0.002
        )
        on_table = float(p[2]) <= PUCK_HALF_H + 0.006
        ok = in_xy and on_table
        return ok, 1.0 if ok else 0.0

    if tid in ("T09_sort_color_clutter", "OOD06_red_clutter_to_tray_a"):
        target = "cube_blue" if tid == "T09_sort_color_clutter" else "cube_red"
        others = [c for c in ("cube_red", "cube_green", "cube_blue", "cube_yellow") if c != target]
        tp = idx.obj_pos(data, target)
        target_in = _in_tray(tp, TRAY_A_XY) and _ee_clear_of(data, idx, tp, 0.022)
        no_intruder = not any(_in_tray(idx.obj_pos(data, o), TRAY_A_XY) for o in others)
        ok = target_in and no_intruder
        return ok, 1.0 if ok else 0.0

    if tid in ("T10_place_relative_left_of", "OOD02_green_left_of_cup"):
        target = "cube_yellow" if tid == "T10_place_relative_left_of" else "cube_green"
        tp = idx.obj_pos(data, target)
        cp = idx.obj_pos(data, "white_cup")
        dx = abs(float(tp[0] - cp[0]))
        dy_left = float(cp[1] - tp[1])  # left is -Y relative to cup
        cup_upright = idx.obj_up_cos(data, "white_cup") >= 0.92
        ok = (
            dx <= 0.032
            and 0.032 <= dy_left <= 0.090
            and float(tp[2]) <= CUBE_HALF + 0.008
            and cup_upright
            and _ee_clear_of(data, idx, tp, 0.022)
        )
        return ok, 1.0 if ok else 0.0

    if tid == "T11_cup_on_coaster_upright":
        cp = idx.obj_pos(data, "white_cup")
        dist = math.hypot(float(cp[0]) - COASTER_XY[0], float(cp[1]) - COASTER_XY[1])
        upright = idx.obj_up_cos(data, "white_cup") >= 0.95
        ok = dist <= 0.026 and upright and float(cp[2]) <= CUP_HALF_H + 0.012 and _ee_clear_of(data, idx, cp, 0.025)
        return ok, 1.0 if ok else 0.0

    if tid == "T12_unblock_and_pick":
        init_red = tracker["init_obj_poses"]["cube_red"]
        yp = idx.obj_pos(data, "cube_yellow")
        rp = idx.obj_pos(data, "cube_red")
        s1 = (
            math.hypot(float(yp[0] - init_red[0]), float(yp[1] - init_red[1])) >= 0.040
            and float(yp[2]) <= CUBE_HALF + 0.010
        )
        s2 = _in_tray(rp, TRAY_B_XY) and not _in_tray(yp, TRAY_B_XY) and _ee_clear_of(data, idx, rp, 0.022)
        frac = (float(s1) + float(s2)) / 2.0
        return (s1 and s2), frac

    if tid in ("T13_store_in_drawer", "OOD01_blue_in_drawer"):
        target = "cube_green" if tid == "T13_store_in_drawer" else "cube_blue"
        s1 = bool(tracker.get("drawer_was_opened", False)) or drw_q >= 0.055
        s2 = _in_drawer(data, idx, target)
        s3 = s2 and drw_q <= 0.016
        frac = (float(s1) + float(s2) + float(s3)) / 3.0
        return (s1 and s2 and s3), frac

    if tid in ("T14_retrieve_from_drawer", "OOD05_retrieve_green_to_tray_b"):
        target, tray = ("cube_red", TRAY_A_XY) if tid == "T14_retrieve_from_drawer" else ("cube_green", TRAY_B_XY)
        tp = idx.obj_pos(data, target)
        s1 = bool(tracker.get("drawer_was_opened", False)) or drw_q >= 0.060
        s2 = _in_tray(tp, tray) and _ee_clear_of(data, idx, tp, 0.022)
        frac = (float(s1) + float(s2)) / 2.0
        return (s1 and s2), frac

    if tid == "T15_box_pack_and_close":
        yp = idx.obj_pos(data, "cube_yellow")
        s1 = bool(tracker.get("lid_was_opened", False)) or lid_q >= 1.10
        s2 = _in_hinged_box(yp)
        s3 = s2 and lid_q <= 0.25
        frac = (float(s1) + float(s2) + float(s3)) / 3.0
        return (s1 and s2 and s3), frac

    if tid in ("T16_load_and_activate", "OOD04_yellow_to_tray_b_and_press"):
        if tid == "T16_load_and_activate":
            target, tray, step_key = "cube_blue", TRAY_A_XY, "tray_a_blue_step"
        else:
            target, tray, step_key = "cube_yellow", TRAY_B_XY, "tray_b_yellow_step"
        s1 = _in_tray(idx.obj_pos(data, target), tray)
        load_step = tracker.get(step_key)
        btn_step = tracker.get("button_press_step")
        ordered = (
            btn_latched
            and load_step is not None
            and btn_step is not None
            and int(btn_step) >= int(load_step) - 5
        )
        s2 = s1 and ordered
        frac = (float(s1) + float(s2)) / 2.0
        return (s1 and s2), frac

    if tid == "T17_three_block_tower":
        rp = idx.obj_pos(data, "cube_red")
        gp = idx.obj_pos(data, "cube_green")
        yp = idx.obj_pos(data, "cube_yellow")
        s1 = _is_stacked(gp, rp)
        s2 = s1 and _is_stacked(yp, gp) and _ee_clear_of(data, idx, yp, 0.022)
        frac = (float(s1) + float(s2)) / 2.0
        return (s1 and s2), frac

    if tid == "T18_workcell_kitting_cycle":
        rp = idx.obj_pos(data, "cube_red")
        bp = idx.obj_pos(data, "cube_blue")
        s1 = _in_tray(rp, TRAY_A_XY)
        s2 = _in_tray(bp, TRAY_B_XY)
        s3 = sw_q >= SWITCH_ON_THRESH
        frac = (float(s1) + float(s2) + float(s3)) / 3.0
        return (s1 and s2 and s3), frac

    raise KeyError(f"Unknown task_id: {tid}")


def check_task_success(
    data: mujoco.MjData,
    idx: WorkcellIndices,
    inst: TaskInstance,
    tracker: dict[str, Any],
) -> bool:
    ok, _ = check_task_progress(data, idx, inst, tracker)
    return ok
