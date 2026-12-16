"""Amplitude (height) parameters in the style of ISO 25178-2."""

from __future__ import annotations

import numpy as np
from scipy import stats

from ._validate import as_surface


def height_parameters(z) -> dict[str, float]:
    """Height statistics of a surface, computed about its mean.

    Returns ``Sa`` (mean absolute height), ``Sq`` (RMS height), ``Ssk`` (skewness),
    ``Sku`` (kurtosis, 3 for a Gaussian surface), ``Sp`` (max peak height),
    ``Sv`` (max pit depth, positive) and ``Sz = Sp + Sv``.

    ``Ssk`` and ``Sku`` are NaN for a perfectly flat surface, where they are undefined.
    """
    z = as_surface(z)
    d = z - z.mean()
    sq = float(np.sqrt(np.mean(d**2)))
    flat = sq == 0.0
    sp = float(d.max())
    sv = float(-d.min())
    return {
        "Sa": float(np.mean(np.abs(d))),
        "Sq": sq,
        "Ssk": float("nan") if flat else float(stats.skew(d, axis=None)),
        "Sku": float("nan") if flat else float(stats.kurtosis(d, axis=None, fisher=False)),
        "Sp": sp,
        "Sv": sv,
        "Sz": sp + sv,
    }
