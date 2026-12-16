"""Input validation shared by all descriptors."""

from __future__ import annotations

import numpy as np


def as_surface(z, *, min_size: int = 4) -> np.ndarray:
    """Return ``z`` as a float64 2-D array, or raise ``ValueError``.

    Rejects non-2-D input, images smaller than ``min_size`` along either axis,
    and any NaN or infinite values (AFM exports often contain them; the caller
    should decide how to fill or crop rather than have them silently propagate).
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"surface must be 2-D, got shape {z.shape}")
    if min(z.shape) < min_size:
        raise ValueError(f"surface must be at least {min_size}x{min_size}, got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("surface contains NaN or infinite values")
    return z


def check_pixel_size(pixel_size: float) -> float:
    pixel_size = float(pixel_size)
    if not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError(f"pixel_size must be a positive finite number, got {pixel_size}")
    return pixel_size
