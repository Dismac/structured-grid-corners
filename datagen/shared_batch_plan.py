from __future__ import annotations

import json
import random
from pathlib import Path

from session_pose_plan import build_session_pose_plan


PLAN_FAMILY = "full_noise_defocus_shared_v1"
PLAN_ROOT = Path(__file__).resolve().parent / "_shared_batch_plans"


def _quantized_equal_focal(
    rng: random.Random,
    focal_base: float,
    *,
    scale_low: float = 0.80,
    scale_high: float = 1.20,
    quantum: float = 10.0,
) -> float:
    sampled = focal_base * rng.uniform(scale_low, scale_high)
    quantized = round(sampled / quantum) * quantum
    return float(max(quantum, quantized))


def _build_plan_path(seed: int, batch_index: int) -> Path:
    return PLAN_ROOT / f"{PLAN_FAMILY}_seed{seed}" / f"batch_{batch_index:03d}.json"


def load_or_create_shared_batch_plan(
    *,
    seed: int,
    batch_index: int,
    sample_count: int,
    board_row_options: list[int],
    board_col_options: list[int],
    base_camera_matrix: list[list[float]],
    base_distortion_coefficients: list[float],
    cam_x_far_abs: float,
    cam_x_near_abs: float,
) -> dict:
    plan_path = _build_plan_path(seed, batch_index)
    if plan_path.exists():
        with plan_path.open("r", encoding="utf-8") as f:
            plan = json.load(f)
        if int(plan.get("sample_count", -1)) != int(sample_count):
            raise RuntimeError(
                f"Shared batch plan sample_count mismatch for {plan_path}: "
                f"stored={plan.get('sample_count')} requested={sample_count}"
            )
        return plan

    batch_rng = random.Random(seed + batch_index * 1000)
    board_rows = int(batch_rng.choice(board_row_options))
    board_cols = int(batch_rng.choice(board_col_options))

    focal_base = float(base_camera_matrix[0][0])
    cx = float(base_camera_matrix[0][2])
    cy = float(base_camera_matrix[1][2])
    fx = _quantized_equal_focal(batch_rng, focal_base)
    fy = fx

    session_pose_plan = build_session_pose_plan(
        sample_count,
        random.Random(seed + batch_index * 1000 + 17),
        cam_x_far_abs=abs(float(cam_x_far_abs)),
        cam_x_near_abs=abs(float(cam_x_near_abs)),
    )

    plan = {
        "plan_family": PLAN_FAMILY,
        "seed": int(seed),
        "batch_index": int(batch_index),
        "sample_count": int(sample_count),
        "board_spec": {
            "board_rows": board_rows,
            "board_cols": board_cols,
        },
        "camera_profile": {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "distortion_coefficients": [float(v) for v in base_distortion_coefficients],
        },
        "session_pose_plan": session_pose_plan,
    }

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with plan_path.open("w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=True, indent=2)
    return plan
