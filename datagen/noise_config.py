"""Session noise presets and the image operation used by the actual generator.

Sigma values use 8-bit DN (0..255); shot scale is in normalized signal units.
"""


NOISE_PRESETS = {
    "normal": [
        {"name": "low", "shot": (0.0015, 0.0035), "read": (1.5, 3.0), "row": (0.0, 0.4)},
        {"name": "medium", "shot": (0.0035, 0.0075), "read": (3.0, 6.0), "row": (0.4, 0.9)},
        {"name": "high", "shot": (0.0075, 0.014), "read": (6.0, 10.0), "row": (0.9, 1.8)},
    ],
    "strong": [
        {"name": "high", "shot": (0.010, 0.018), "read": (8.0, 14.0), "row": (1.2, 2.4)},
        {"name": "extreme", "shot": (0.018, 0.030), "read": (14.0, 22.0), "row": (2.4, 4.0)},
    ],
    "super": [
        {"name": "super_low", "shot": (0.04, 0.07), "read": (24.0, 36.0), "row": (5.0, 9.0), "column": (3.0, 6.0), "fixed": (2.0, 4.0), "impulse": (0.001, 0.003)},
        {"name": "super_medium", "shot": (0.07, 0.11), "read": (36.0, 50.0), "row": (9.0, 14.0), "column": (6.0, 10.0), "fixed": (4.0, 7.0), "impulse": (0.003, 0.006)},
        {"name": "super_high", "shot": (0.11, 0.16), "read": (50.0, 65.0), "row": (14.0, 20.0), "column": (10.0, 14.0), "fixed": (7.0, 10.0), "impulse": (0.006, 0.012)},
    ],
}


def noise_metadata(strength):
    return {"noise_strength": strength, "noise_profile_mode": "per_session", "noise_level_specs": NOISE_PRESETS[strength]}


def sample_noise_profile(rng, strength):
    spec = rng.choice(NOISE_PRESETS[strength])
    profile = {
        "noise_strength": strength,
        "noise_level": spec["name"],
        "shot_noise_scale": rng.uniform(*spec["shot"]),
        "read_noise_sigma_dn": rng.uniform(*spec["read"]),
        "row_noise_sigma_dn": rng.uniform(*spec["row"]),
    }
    # Keep the original normal/strong distributions and RNG consumption intact.
    if strength == "super":
        profile.update({
            "column_noise_sigma_dn": rng.uniform(*spec["column"]),
            "fixed_pattern_sigma_dn": rng.uniform(*spec["fixed"]),
            "salt_pepper_probability": rng.uniform(*spec["impulse"]),
            "fixed_pattern_seed": rng.randrange(2**32),
        })
    return profile


def apply_sensor_noise(image_bgr, noise_profile, rng):
    import numpy as np

    image = image_bgr.astype(np.float32) / 255.0
    shot_scale = float(noise_profile["shot_noise_scale"])
    read_sigma = float(noise_profile["read_noise_sigma_dn"]) / 255.0
    row_sigma = float(noise_profile["row_noise_sigma_dn"]) / 255.0
    signal_variance = np.clip(image, 0.0, 1.0) * shot_scale
    total_sigma = np.sqrt(signal_variance + read_sigma * read_sigma, dtype=np.float32)
    noisy = image + rng.normal(0.0, 1.0, size=image.shape).astype(np.float32) * total_sigma
    if row_sigma > 0.0:
        noisy += rng.normal(0.0, row_sigma, size=(image.shape[0], 1, 1)).astype(np.float32)

    # These sensor offsets stay identical across all views in one session.
    column_sigma = float(noise_profile.get("column_noise_sigma_dn", 0.0)) / 255.0
    fixed_sigma = float(noise_profile.get("fixed_pattern_sigma_dn", 0.0)) / 255.0
    if column_sigma > 0.0 or fixed_sigma > 0.0:
        pattern_rng = np.random.default_rng(noise_profile["fixed_pattern_seed"])
        noisy += pattern_rng.normal(0.0, column_sigma, size=(1, image.shape[1], 1)).astype(np.float32)
        noisy += pattern_rng.normal(0.0, fixed_sigma, size=(*image.shape[:2], 1)).astype(np.float32)

    probability = float(noise_profile.get("salt_pepper_probability", 0.0))
    if probability > 0.0:
        impulse = rng.random(image.shape[:2])
        noisy[impulse < probability * 0.5] = 0.0
        noisy[(impulse >= probability * 0.5) & (impulse < probability)] = 1.0
    return np.round(np.clip(noisy, 0.0, 1.0) * 255.0).astype(np.uint8)
