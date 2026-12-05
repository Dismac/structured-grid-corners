from __future__ import annotations

import random


POSITION_ANCHORS = [
    {"name": "center"},
    {"name": "left_upper"},
    {"name": "right_upper"},
    {"name": "left_lower"},
    {"name": "right_lower"},
    {"name": "top_mid"},
    {"name": "bottom_mid"},
    {"name": "left_mid"},
    {"name": "right_mid"},
]


def _sample_single_axis_angles(rng: random.Random, max_angle_deg: float) -> tuple[str, float, float, float]:
    axis = rng.choice(["yaw", "pitch", "roll"])
    magnitude = rng.uniform(0.0, max_angle_deg)
    signed = -magnitude if rng.random() < 0.5 else magnitude
    yaw = 0.0
    pitch = 0.0
    roll_delta = 0.0
    if axis == "yaw":
        yaw = signed
    elif axis == "pitch":
        pitch = signed
    else:
        roll_delta = signed
    return axis, float(yaw), float(pitch), float(roll_delta)


def _sample_combo_angles(rng: random.Random, min_angle_deg: float, max_angle_deg: float) -> tuple[float, float, float]:
    while True:
        yaw = rng.uniform(-max_angle_deg, max_angle_deg)
        pitch = rng.uniform(-max_angle_deg, max_angle_deg)
        roll_delta = rng.uniform(-max_angle_deg, max_angle_deg)
        if max(abs(yaw), abs(pitch), abs(roll_delta)) >= min_angle_deg:
            return float(yaw), float(pitch), float(roll_delta)


def _build_anchor_sequence(session_size: int, rng: random.Random) -> list[dict]:
    guaranteed = [dict(item) for item in POSITION_ANCHORS]
    rng.shuffle(guaranteed)
    sequence: list[dict] = guaranteed[: min(len(guaranteed), session_size)]
    while len(sequence) < session_size:
        sequence.append({"name": "random"})
    return sequence[:session_size]


def _interleaved_area_targets(session_size: int, min_ratio: float, max_ratio: float) -> list[float]:
    if session_size <= 0:
        return []
    if session_size == 1:
        return [float(max_ratio)]
    descending = [
        float(max_ratio - (max_ratio - min_ratio) * idx / float(session_size - 1))
        for idx in range(session_size)
    ]
    interleaved: list[float] = []
    left = 0
    right = session_size - 1
    while left <= right:
        interleaved.append(descending[left])
        if left != right:
            interleaved.append(descending[right])
        left += 1
        right -= 1
    return interleaved[:session_size]


def _sample_area_targets(session_size: int, min_ratio: float, max_ratio: float, rng: random.Random) -> list[float]:
    if session_size <= 0:
        return []
    if session_size == 1:
        return [float(rng.uniform(min_ratio, max_ratio))]
    deterministic = _interleaved_area_targets(session_size, min_ratio, max_ratio)
    span = max_ratio - min_ratio
    jitter = 0.08 * span
    sampled = [
        float(max(min_ratio, min(max_ratio, target + rng.uniform(-jitter, jitter))))
        for target in deterministic
    ]
    return sampled


def _interleaved_cam_x_targets(session_size: int, far_abs: float, near_abs: float) -> list[float]:
    if session_size <= 0:
        return []
    if session_size == 1:
        return [-0.5 * (far_abs + near_abs)]
    abs_values = [
        float(far_abs - (far_abs - near_abs) * idx / float(session_size - 1))
        for idx in range(session_size)
    ]
    interleaved: list[float] = []
    left = 0
    right = session_size - 1
    while left <= right:
        interleaved.append(-abs_values[left])
        if left != right:
            interleaved.append(-abs_values[right])
        left += 1
        right -= 1
    return interleaved[:session_size]


def _sample_cam_x_targets(session_size: int, far_abs: float, near_abs: float, rng: random.Random) -> list[float]:
    if session_size <= 0:
        return []
    deterministic = _interleaved_cam_x_targets(session_size, far_abs, near_abs)
    span = max(far_abs - near_abs, 1e-6)
    jitter = 0.04 * span
    sampled = []
    for target in deterministic:
        abs_target = abs(target) + rng.uniform(-jitter, jitter)
        abs_target = max(near_abs, min(far_abs, abs_target))
        sampled.append(float(-abs_target))
    return sampled


def build_session_pose_plan(
    session_size: int,
    rng: random.Random,
    *,
    frontal_views: int = 6,
    single_axis_views: int = 12,
    single_axis_max_angle_deg: float = 45.0,
    combo_min_angle_deg: float = 10.0,
    combo_max_angle_deg: float = 35.0,
    area_ratio_min: float = 0.03,
    area_ratio_max: float = 0.40,
    base_roll_deg: float = 90.0,
    cam_x_far_abs: float = 20.0,
    cam_x_near_abs: float = 3.25,
) -> list[dict]:
    plan: list[dict] = []
    anchors = _build_anchor_sequence(session_size, rng)
    area_targets = _sample_area_targets(session_size, area_ratio_min, area_ratio_max, rng)
    cam_x_targets = _sample_cam_x_targets(session_size, cam_x_far_abs, cam_x_near_abs, rng)

    effective_front = max(0, min(frontal_views, session_size))
    remaining = max(0, session_size - effective_front)
    effective_single_axis = max(0, min(single_axis_views, remaining))
    effective_combo = max(0, remaining - effective_single_axis)

    for local_index in range(effective_front):
        plan.append(
            {
                "orientation_index": local_index,
                "orientation_type": "front",
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": base_roll_deg,
                "roll_name": 0.0,
            }
        )

    for _ in range(effective_single_axis):
        axis, yaw, pitch, roll_delta = _sample_single_axis_angles(rng, single_axis_max_angle_deg)
        plan.append(
            {
                "orientation_index": len(plan),
                "orientation_type": f"single_{axis}",
                "yaw": yaw,
                "pitch": pitch,
                "roll": base_roll_deg + roll_delta,
                "roll_name": roll_delta,
            }
        )

    for _ in range(effective_combo):
        yaw, pitch, roll_delta = _sample_combo_angles(rng, combo_min_angle_deg, combo_max_angle_deg)
        plan.append(
            {
                "orientation_index": len(plan),
                "orientation_type": "combo",
                "yaw": yaw,
                "pitch": pitch,
                "roll": base_roll_deg + roll_delta,
                "roll_name": roll_delta,
            }
        )

    while len(plan) < session_size:
        yaw, pitch, roll_delta = _sample_combo_angles(rng, combo_min_angle_deg, combo_max_angle_deg)
        plan.append(
            {
                "orientation_index": len(plan),
                "orientation_type": "combo_extra",
                "yaw": yaw,
                "pitch": pitch,
                "roll": base_roll_deg + roll_delta,
                "roll_name": roll_delta,
            }
        )

    for local_index, pose in enumerate(plan[:session_size]):
        anchor = anchors[local_index]
        pose["orientation_index"] = local_index
        pose["position_anchor"] = anchor["name"]
        pose["target_board_area_ratio"] = area_targets[local_index]
        pose["target_cam_x"] = cam_x_targets[local_index]

    return plan[:session_size]
