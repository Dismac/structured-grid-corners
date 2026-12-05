from __future__ import annotations

import random


def get_default_board_material_profile() -> dict:
    return {
        "black_color": [0.02, 0.02, 0.02],
        "white_color": [0.98, 0.98, 0.98],
        "roughness": 0.4,
        "metallic": 0.0,
        "ior": 1.46,
    }


def _jitter_triplet(base, rng: random.Random, delta: float, lo: float, hi: float) -> list[float]:
    return [float(min(hi, max(lo, channel + rng.uniform(-delta, delta)))) for channel in base]


def randomize_board_material_profile(rng: random.Random) -> dict:
    black_color = _jitter_triplet([0.02, 0.02, 0.02], rng, delta=0.045, lo=0.0, hi=0.14)
    white_color = _jitter_triplet([0.98, 0.98, 0.98], rng, delta=0.06, lo=0.86, hi=1.0)
    roughness = float(rng.uniform(0.18, 0.68))
    metallic = float(rng.uniform(0.0, 0.06))
    ior = float(rng.uniform(1.38, 1.58))
    return {
        "black_color": black_color,
        "white_color": white_color,
        "roughness": roughness,
        "metallic": metallic,
        "ior": ior,
    }
