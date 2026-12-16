"""Preprocessing: remove tilt and offset before computing descriptors."""

from __future__ import annotations

import numpy as np

from ._validate import as_surface


def level_plane(z) -> np.ndarray:
    """Subtract the least-squares best-fit plane ``a + b*x + c*y``.

    AFM images usually carry a sample tilt that dominates height statistics.
    The returned surface has zero mean and no linear trend.
    """
    z = as_surface(z)
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    design = np.column_stack([np.ones(z.size), xx.ravel(), yy.ravel()])
    coef, *_ = np.linalg.lstsq(design, z.ravel(), rcond=None)
    residual = z - (design @ coef).reshape(z.shape)
    # A residual at floating-point round-off level means the input was a plane; return
    # exact zeros so downstream descriptors see a flat surface rather than fit noise.
    # The tolerance is relative to the input's own height range, so it works in any unit.
    scale = np.max(np.abs(z - z.mean()))
    if np.max(np.abs(residual)) <= 1e-10 * scale:
        return np.zeros_like(z)
    return residual
