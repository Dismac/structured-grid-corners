"""Numerical defocus settings; importing this module does not start Isaac Sim.

blur_target is |1 / focus_distance - 1 / subject_distance| / f_stop,
in inverse metres. It is not a Gaussian sigma or a pixel blur radius.
"""

import math


SESSION_FSTOP_CANDIDATES = [0.8, 1.0, 1.2, 1.4]
PRESETS = {
    "normal": {
        "ranges": [(0.070, 0.105), (0.130, 0.180), (0.220, 0.300)],
        "probabilities": [0.35, 0.40, 0.25],
    },
    "enhanced": {
        # A small increase over the original: every bound is multiplied by 1.2.
        "ranges": [(0.084, 0.126), (0.156, 0.216), (0.264, 0.360)],
        "probabilities": [0.35, 0.40, 0.25],
    },
    "extreme": {
        "ranges": [(0.45, 0.70), (0.75, 1.10), (1.20, 1.80)],
        "probabilities": [0.20, 0.40, 0.40],
    },
    "ultra": {
        "ranges": [(0.90, 1.40), (1.50, 2.30), (2.40, 3.20)],
        "probabilities": [0.20, 0.40, 0.40],
    },
}
LEVEL_NAMES = ["mild", "moderate", "strong"]
MIN_FOCUS_DISTANCE_M = 0.05
MAX_FOCUS_DISTANCE_M = 1000.0


def positive_finite(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return value


def build_level_specs(preset, scale=1.0):
    scale = positive_finite(scale, "defocus scale")
    settings = PRESETS[preset]
    specs = []
    for name, bounds in zip(LEVEL_NAMES, settings["ranges"]):
        lo, hi = (positive_finite(bound * scale, "scaled blur target") for bound in bounds)
        # Reject scales exceeding the inverse-distance budget even at infinity.
        # The solver also checks the limit for each actual subject distance.
        if hi * max(SESSION_FSTOP_CANDIDATES) >= 1.0 / MIN_FOCUS_DISTANCE_M:
            raise ValueError("Defocus scale is too large for the 0.05 m focus limit")
        specs.append({"name": name, "blur_target_range": (lo, hi)})
    return specs, list(settings["probabilities"])


def make_metadata(preset, scale=1.0, focus_side="mixed"):
    specs, probabilities = build_level_specs(preset, scale)
    return {
        "defocus_strength": preset,
        "defocus_scale": float(scale),
        "defocus_parameterization": "delta_diopter_scaled_by_session_f_stop",
        "blur_target_units": "inverse_meters",
        "focus_side_policy": focus_side,
        "focus_side_fallback_policy": "far_to_near_if_out_of_range; never_clamp",
        "session_f_stop_candidates": list(SESSION_FSTOP_CANDIDATES),
        "defocus_levels": [
            {**spec, "probability": probability}
            for spec, probability in zip(specs, probabilities)
        ],
    }


def compute_focus_parameters(subject_distance, blur_target, session_f_stop, requested_side):
    """Solve focus distance without silently reducing requested defocus.

    Far-focus solutions can require zero or negative inverse distance for severe
    defocus. Switch those samples to near focus and record that switch explicitly.
    """
    subject_distance = positive_finite(subject_distance, "subject distance")
    blur_target = positive_finite(blur_target, "blur target")
    session_f_stop = positive_finite(session_f_stop, "session f-stop")
    if requested_side not in ("near", "far"):
        raise ValueError("requested_side must be near or far")

    subject_diopter = 1.0 / subject_distance
    delta_magnitude = blur_target * session_f_stop
    side = requested_side
    focus_diopter = subject_diopter + (delta_magnitude if side == "near" else -delta_magnitude)
    if side == "far" and focus_diopter < 1.0 / MAX_FOCUS_DISTANCE_M:
        side = "near"
        focus_diopter = subject_diopter + delta_magnitude

    focus_distance = 1.0 / focus_diopter
    if not MIN_FOCUS_DISTANCE_M <= focus_distance <= MAX_FOCUS_DISTANCE_M:
        raise ValueError(
            f"Focus distance {focus_distance:.6g} m is outside "
            f"[{MIN_FOCUS_DISTANCE_M}, {MAX_FOCUS_DISTANCE_M}]; reduce --defocus-scale"
        )
    delta_diopter = delta_magnitude if side == "near" else -delta_magnitude
    focus_offset = focus_distance - subject_distance
    return {
        "subject_distance": subject_distance,
        "focus_distance": focus_distance,
        "focus_offset": focus_offset,
        "focus_offset_fraction": focus_offset / subject_distance,
        "delta_diopter": delta_diopter,
        "blur_target": blur_target,
        "effective_blur_target": abs(1.0 / focus_distance - subject_diopter) / session_f_stop,
        "session_f_stop": session_f_stop,
        "lens_aperture_f_stop": session_f_stop,
        "requested_focus_side": requested_side,
        "focus_side": side,
        "focus_side_fallback": side != requested_side,
        "defocus_sign": "front" if side == "near" else "back",
    }
