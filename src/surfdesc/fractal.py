"""Fractal dimension of a surface from its structure function (variogram).

For a self-affine surface with Hurst exponent H, the mean squared height
difference at lag r scales as S(r) ~ r^(2H), and the fractal dimension is
D = 3 - H (between 2 for a smooth surface and 3 for a space-filling one).
"""

from __future__ import annotations

import numpy as np

from ._validate import as_surface


def structure_function(z, lags=None) -> tuple[np.ndarray, np.ndarray]:
    """Mean squared height difference along x and y at integer pixel lags."""
    z = as_surface(z)
    if lags is None:
        n = min(z.shape)
        lags = np.unique(np.round(np.geomspace(1, max(2, n // 8), 12)).astype(int))
    lags = np.asarray(lags, dtype=int)
    if np.any(lags < 1) or np.any(lags >= min(z.shape)):
        raise ValueError("lags must be in [1, min(shape) - 1]")
    s = np.empty(len(lags))
    for j, r in enumerate(lags):
        dx = z[:, r:] - z[:, :-r]
        dy = z[r:, :] - z[:-r, :]
        s[j] = 0.5 * (np.mean(dx**2) + np.mean(dy**2))
    return lags.astype(float), s


def fractal_dimension(z, lags=None) -> dict[str, float]:
    """Hurst exponent and fractal dimension from a log-log fit of the structure function.

    Returns ``{"hurst": H, "fractal_dimension": 3 - H}``. A surface with no height
    variation at any lag (e.g. a constant) is treated as perfectly smooth: H = 1, D = 2.
    H is clipped to [0, 1]. Remove tilt first (``level_plane``): a plane is smooth,
    but its variogram grows as r^2 and would otherwise bias the fit.
    """
    r, s = structure_function(z, lags)
    if np.all(s <= np.finfo(float).tiny):
        return {"hurst": 1.0, "fractal_dimension": 2.0}
    pos = s > 0
    if pos.sum() < 2:
        return {"hurst": 1.0, "fractal_dimension": 2.0}
    slope = np.polyfit(np.log(r[pos]), np.log(s[pos]), 1)[0]
    h = float(np.clip(slope / 2.0, 0.0, 1.0))
    return {"hurst": h, "fractal_dimension": 3.0 - h}
