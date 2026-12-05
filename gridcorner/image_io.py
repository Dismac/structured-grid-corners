from __future__ import annotations

import cv2
import numpy as np


def read_image(path):
    original = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if original is None:
        raise RuntimeError(f"Cannot read {path}")
    if np.issubdtype(original.dtype, np.integer):
        scale = float(np.iinfo(original.dtype).max)
    else:
        scale = 1.0
    if original.ndim == 2:
        gray = original
    elif original.shape[2] == 3:
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    elif original.shape[2] == 4:
        gray = cv2.cvtColor(original, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape {original.shape}: {path}")
    normalized = np.clip(gray.astype(np.float32) / scale, 0, 1)
    if not np.isfinite(normalized).all():
        raise ValueError(f"Non-finite image values: {path}")
    display = np.clip(original.astype(np.float32) / scale * 255, 0, 255).astype(np.uint8)
    if display.ndim == 2:
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    elif display.shape[2] == 4:
        display = cv2.cvtColor(display, cv2.COLOR_BGRA2BGR)
    return normalized, display
