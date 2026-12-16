"""Abbott-Firestone (bearing-area / material-ratio) curve and functional parameters.

The functional parameters follow the construction of ISO 13565-2 / ISO 25178-2:
a secant spanning 40% of material ratio is placed where the curve is flattest,
the line through it is extended to 0% and 100%, and the peak and valley zones
above and below the core are summarised by equivalent-area triangles.
"""

from __future__ import annotations

import numpy as np

from ._validate import as_surface


def abbott_curve(z, n_points: int = 1001) -> tuple[np.ndarray, np.ndarray]:
    """Material ratio (0..1) and the corresponding height, highest point first.

    ``height[i]`` is the level at which a fraction ``ratio[i]`` of the surface lies above it.
    """
    z = as_surface(z)
    ratio = np.linspace(0.0, 1.0, n_points)
    height = np.quantile(z.ravel(), 1.0 - ratio)
    return ratio, height


def abbott_parameters(z, n_points: int = 1001, window: float = 0.40) -> dict[str, float]:
    """Functional parameters of the Abbott-Firestone curve.

    Returns ``Sk`` (core height), ``Smr1``/``Smr2`` (material ratios, 0..1, bounding
    the core), ``Spk`` (reduced peak height) and ``Svk`` (reduced valley depth).
    For a flat surface all heights are 0, ``Smr1`` is 0 and ``Smr2`` is 1.
    """
    if not 0.0 < window < 1.0:
        raise ValueError("window must lie strictly between 0 and 1")
    ratio, h = abbott_curve(z, n_points)
    if h[0] == h[-1]:
        return {"Sk": 0.0, "Smr1": 0.0, "Smr2": 1.0, "Spk": 0.0, "Svk": 0.0}

    # Flattest 40% secant: smallest height drop across a window of material ratio.
    step = ratio[1] - ratio[0]
    w = int(round(window / step))
    drops = h[:-w] - h[w:]
    i = int(np.argmin(drops))
    slope = (h[i + w] - h[i]) / (ratio[i + w] - ratio[i])  # <= 0
    intercept = h[i] - slope * ratio[i]
    top = intercept  # line at ratio 0
    bottom = intercept + slope  # line at ratio 1
    sk = float(top - bottom)

    # Smr1/Smr2: where the curve crosses the core limits (h decreases with ratio).
    smr1 = float(np.interp(-top, -h, ratio))
    smr2 = float(np.interp(-bottom, -h, ratio))

    # Equivalent triangles: area between curve and core limit, over the peak/valley zone.
    peak = ratio <= smr1
    valley = ratio >= smr2
    a1 = np.trapezoid(np.clip(h[peak] - top, 0, None), ratio[peak]) if peak.sum() > 1 else 0.0
    a2 = (
        np.trapezoid(np.clip(bottom - h[valley], 0, None), ratio[valley])
        if valley.sum() > 1
        else 0.0
    )
    spk = 2.0 * a1 / smr1 if smr1 > 0 else 0.0
    svk = 2.0 * a2 / (1.0 - smr2) if smr2 < 1 else 0.0
    return {"Sk": sk, "Smr1": smr1, "Smr2": smr2, "Spk": float(spk), "Svk": float(svk)}
