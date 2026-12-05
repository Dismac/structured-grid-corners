from __future__ import annotations

import random

import cv2
import numpy as np


IR_DOMAINS = (
    "none",
    "ir_gray_normal",
    "ir_low_contrast",
    "ir_hotspot_vignette",
    "ir_mixed_hard",
    "ir_thermal_realistic",
)


def make_ir_like_profile(domain: str, seed: int) -> dict | None:
    if domain == "none":
        return None
    if domain not in IR_DOMAINS:
        raise ValueError(f"Unknown IR-like domain: {domain}")

    rng = random.Random(seed)
    profile = {
        "domain": domain,
        "seed": int(seed),
        "gray_weights_bgr": [
            rng.uniform(0.22, 0.38),
            rng.uniform(0.38, 0.55),
            rng.uniform(0.10, 0.25),
        ],
        "gamma": rng.uniform(0.85, 1.25),
        "black_level": rng.uniform(18.0, 42.0),
        "white_level": rng.uniform(135.0, 210.0),
        "contrast_scale": rng.uniform(0.55, 0.95),
        "vignette_strength": 0.0,
        "hotspot_strength": 0.0,
        "read_noise_sigma": 0.0,
        "row_noise_sigma": 0.0,
        "blur_sigma": 0.0,
        "thermal_mode": False,
        "thermal_downsample": 1,
        "thermal_diffusion_sigma": 0.0,
        "thermal_halo_sigma": 0.0,
        "thermal_halo_strength": 0.0,
        "thermal_checker_contrast": 1.0,
        "thermal_background_strength": 0.0,
        "thermal_board_cool": False,
        "thermal_board_blob_strength": 0.0,
        "thermal_cell_spot_sigma": 0.0,
        "thermal_cell_spot_strength": 0.0,
        "thermal_final_blur_sigma": 0.0,
        "fixed_pattern_sigma": 0.0,
        "dead_pixel_prob": 0.0,
    }

    if domain == "ir_gray_normal":
        profile["contrast_scale"] = rng.uniform(0.60, 0.90)
        profile["read_noise_sigma"] = rng.uniform(1.0, 3.5)
        profile["row_noise_sigma"] = rng.uniform(0.0, 0.8)
    elif domain == "ir_low_contrast":
        center = rng.uniform(80.0, 145.0)
        span = rng.uniform(22.0, 65.0)
        profile["black_level"] = center - 0.5 * span
        profile["white_level"] = center + 0.5 * span
        profile["contrast_scale"] = rng.uniform(0.35, 0.65)
        profile["read_noise_sigma"] = rng.uniform(1.5, 4.5)
        profile["row_noise_sigma"] = rng.uniform(0.2, 1.2)
    elif domain == "ir_hotspot_vignette":
        profile["contrast_scale"] = rng.uniform(0.50, 0.85)
        profile["vignette_strength"] = rng.uniform(0.25, 0.55)
        profile["hotspot_strength"] = rng.uniform(35.0, 95.0)
        profile["read_noise_sigma"] = rng.uniform(1.0, 3.0)
        profile["row_noise_sigma"] = rng.uniform(0.0, 0.8)
    elif domain == "ir_mixed_hard":
        center = rng.uniform(70.0, 155.0)
        span = rng.uniform(20.0, 90.0)
        profile["black_level"] = center - 0.5 * span
        profile["white_level"] = center + 0.5 * span
        profile["contrast_scale"] = rng.uniform(0.30, 0.80)
        profile["vignette_strength"] = rng.uniform(0.15, 0.55)
        profile["hotspot_strength"] = rng.uniform(0.0, 85.0)
        profile["read_noise_sigma"] = rng.uniform(2.0, 6.0)
        profile["row_noise_sigma"] = rng.uniform(0.3, 1.6)
        profile["blur_sigma"] = rng.choice([0.0, rng.uniform(0.35, 0.95)])
    elif domain == "ir_thermal_realistic":
        # Real thermal chessboard images look like a diffused temperature field,
        # not a sharp visible-light grayscale image.
        center = rng.uniform(125.0, 178.0)
        span = rng.uniform(12.0, 32.0)
        profile["black_level"] = center - 0.5 * span
        profile["white_level"] = center + 0.5 * span
        profile["contrast_scale"] = rng.uniform(0.10, 0.28)
        profile["gamma"] = rng.uniform(0.88, 1.18)
        profile["thermal_mode"] = True
        profile["thermal_downsample"] = rng.choice([3, 4, 4, 5])
        profile["thermal_diffusion_sigma"] = rng.uniform(3.6, 6.4)
        profile["thermal_halo_sigma"] = rng.uniform(10.0, 20.0)
        profile["thermal_halo_strength"] = rng.uniform(12.0, 34.0)
        profile["thermal_checker_contrast"] = rng.uniform(0.08, 0.18)
        profile["thermal_background_strength"] = rng.uniform(6.0, 18.0)
        profile["thermal_board_cool"] = True
        profile["thermal_board_blob_strength"] = rng.uniform(42.0, 78.0)
        profile["thermal_cell_spot_sigma"] = rng.uniform(4.0, 7.5)
        profile["thermal_cell_spot_strength"] = rng.uniform(22.0, 44.0)
        profile["thermal_final_blur_sigma"] = rng.uniform(1.0, 2.2)
        profile["vignette_strength"] = rng.uniform(0.02, 0.18)
        profile["hotspot_strength"] = rng.uniform(0.0, 36.0)
        profile["read_noise_sigma"] = rng.uniform(1.8, 4.8)
        profile["row_noise_sigma"] = rng.uniform(0.2, 1.1)
        profile["fixed_pattern_sigma"] = rng.uniform(1.0, 3.5)
        profile["dead_pixel_prob"] = rng.uniform(0.00005, 0.00035)

    weights = np.asarray(profile["gray_weights_bgr"], dtype=np.float32)
    weights = weights / max(float(weights.sum()), 1e-6)
    profile["gray_weights_bgr"] = weights.astype(float).tolist()
    return profile


def _low_frequency_field(shape: tuple[int, int], rng: np.random.Generator, strength: float) -> np.ndarray:
    h, w = shape
    small_h = max(8, h // 96)
    small_w = max(8, w // 96)
    coarse = rng.normal(0.0, 1.0, size=(small_h, small_w)).astype(np.float32)
    field = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=max(w, h) / 18.0)
    field -= float(field.mean())
    field /= max(float(field.std()), 1e-6)
    return field * float(strength)


def _estimate_board_mask(gray_norm: np.ndarray) -> np.ndarray:
    smooth = cv2.GaussianBlur(gray_norm.astype(np.float32), (0, 0), sigmaX=5.0)
    local_mean = cv2.GaussianBlur(smooth, (0, 0), sigmaX=22.0)
    local_var = cv2.GaussianBlur((smooth - local_mean) ** 2, (0, 0), sigmaX=18.0)
    score = local_var / max(float(np.percentile(local_var, 98.0)), 1e-6)
    binary = (score > 0.18).astype(np.uint8)
    h, w = binary.shape
    close_size = max(21, int(round(min(h, w) * 0.055)) | 1)
    dilate_size = max(15, int(round(min(h, w) * 0.035)) | 1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    binary = cv2.dilate(binary, dilate_kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray_norm, dtype=np.float32)
    if contours:
        image_area = float(h * w)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if image_area * 0.03 <= area <= image_area * 0.75:
                cv2.drawContours(mask, [contour], -1, 1.0, thickness=-1)
                break
    if float(mask.max()) <= 0.0:
        mask = np.clip(score, 0.0, 1.0).astype(np.float32)

    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(10.0, min(h, w) / 38.0))
    mask /= max(float(mask.max()), 1e-6)
    return mask.astype(np.float32)


def _thermal_spot_response(gray_norm: np.ndarray, sigma: float) -> np.ndarray:
    smooth = cv2.GaussianBlur(gray_norm.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    base = cv2.GaussianBlur(gray_norm.astype(np.float32), (0, 0), sigmaX=sigma * 2.2, sigmaY=sigma * 2.2)
    response = smooth - base
    response = np.tanh(response * 4.5)
    return response.astype(np.float32)


def _apply_thermal_sensor_artifacts(ir: np.ndarray, profile: dict, rng: np.random.Generator) -> np.ndarray:
    h, w = ir.shape
    downsample = int(profile.get("thermal_downsample", 1))
    if downsample > 1:
        small = cv2.resize(ir, (max(1, w // downsample), max(1, h // downsample)), interpolation=cv2.INTER_AREA)
        ir = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    fixed_pattern_sigma = float(profile.get("fixed_pattern_sigma", 0.0))
    if fixed_pattern_sigma > 0.0:
        col_bias = rng.normal(0.0, fixed_pattern_sigma, size=(1, w)).astype(np.float32)
        row_bias = rng.normal(0.0, fixed_pattern_sigma * 0.45, size=(h, 1)).astype(np.float32)
        ir = ir + col_bias + row_bias

    dead_pixel_prob = float(profile.get("dead_pixel_prob", 0.0))
    if dead_pixel_prob > 0.0:
        mask = rng.random(size=ir.shape) < dead_pixel_prob
        if np.any(mask):
            ir = ir.copy()
            ir[mask] = rng.choice([0.0, 255.0], size=int(mask.sum())).astype(np.float32)

    return ir


def apply_ir_like_postprocess(image_bgr: np.ndarray, profile: dict | None) -> np.ndarray:
    if profile is None:
        return image_bgr

    rng = np.random.default_rng(int(profile["seed"]))
    image = image_bgr.astype(np.float32)
    weights = np.asarray(profile["gray_weights_bgr"], dtype=np.float32).reshape(1, 1, 3)
    gray = np.sum(image * weights, axis=2)

    low = float(np.percentile(gray, 2.0))
    high = float(np.percentile(gray, 98.0))
    gray_norm = (gray - low) / max(high - low, 1.0)
    gray_norm = np.clip(gray_norm, 0.0, 1.0)
    gray_norm = np.power(gray_norm, float(profile["gamma"]))

    black_level = float(profile["black_level"])
    white_level = float(profile["white_level"])
    center = 0.5 * (black_level + white_level)
    span = (white_level - black_level) * float(profile["contrast_scale"])
    if bool(profile.get("thermal_mode", False)):
        spot = _thermal_spot_response(gray_norm, float(profile.get("thermal_cell_spot_sigma", 7.0)))
        local = spot * float(profile.get("thermal_cell_spot_strength", 24.0))
        local += (cv2.GaussianBlur(gray_norm, (0, 0), sigmaX=3.0) - 0.5) * span * float(
            profile.get("thermal_checker_contrast", 0.2)
        )
        diffusion_sigma = float(profile.get("thermal_diffusion_sigma", 0.0))
        if diffusion_sigma > 0.0:
            local = cv2.GaussianBlur(local, (0, 0), sigmaX=diffusion_sigma, sigmaY=diffusion_sigma)

        edge = cv2.Laplacian(gray_norm.astype(np.float32), cv2.CV_32F, ksize=3)
        edge = cv2.GaussianBlur(np.abs(edge), (0, 0), sigmaX=float(profile.get("thermal_halo_sigma", 12.0)))
        edge /= max(float(edge.max()), 1e-6)
        halo_sign = -1.0 if bool(profile.get("thermal_board_cool", False)) else 1.0
        halo = halo_sign * float(profile.get("thermal_halo_strength", 0.0)) * edge

        board_mask = _estimate_board_mask(gray_norm)
        local *= board_mask
        halo *= board_mask

        background = _low_frequency_field(
            gray.shape,
            rng,
            float(profile.get("thermal_background_strength", 0.0)),
        )
        ir = center + background + local + halo
        blob_sign = -1.0 if bool(profile.get("thermal_board_cool", False)) else 1.0
        ir += blob_sign * float(profile.get("thermal_board_blob_strength", 0.0)) * board_mask
    else:
        ir = center + (gray_norm - 0.5) * span

    h, w = ir.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * rng.uniform(0.35, 0.65)
    cy = h * rng.uniform(0.35, 0.65)
    rr = ((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2

    vignette_strength = float(profile.get("vignette_strength", 0.0))
    if vignette_strength > 0.0:
        vignette = 1.0 - vignette_strength * np.clip(rr / max(float(rr.max()), 1e-6), 0.0, 1.0)
        ir *= vignette

    hotspot_strength = float(profile.get("hotspot_strength", 0.0))
    if hotspot_strength > 0.0:
        sigma = rng.uniform(0.12, 0.30)
        hotspot = np.exp(-rr / max(sigma * sigma, 1e-6))
        ir += hotspot_strength * hotspot

    read_noise_sigma = float(profile.get("read_noise_sigma", 0.0))
    if read_noise_sigma > 0.0:
        ir += rng.normal(0.0, read_noise_sigma, size=ir.shape).astype(np.float32)

    row_noise_sigma = float(profile.get("row_noise_sigma", 0.0))
    if row_noise_sigma > 0.0:
        ir += rng.normal(0.0, row_noise_sigma, size=(h, 1)).astype(np.float32)

    blur_sigma = float(profile.get("blur_sigma", 0.0))
    if blur_sigma > 0.0:
        ir = cv2.GaussianBlur(ir, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    if bool(profile.get("thermal_mode", False)):
        final_blur_sigma = float(profile.get("thermal_final_blur_sigma", 0.0))
        if final_blur_sigma > 0.0:
            ir = cv2.GaussianBlur(ir, (0, 0), sigmaX=final_blur_sigma, sigmaY=final_blur_sigma)
        ir = _apply_thermal_sensor_artifacts(ir, profile, rng)

    ir_u8 = np.clip(ir, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(ir_u8, cv2.COLOR_GRAY2BGR)
