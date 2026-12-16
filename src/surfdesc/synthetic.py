"""Synthetic surfaces with known properties, for tests, examples and benchmarking."""

from __future__ import annotations

import numpy as np


def fbm_surface(n: int, hurst: float, rng=None) -> np.ndarray:
    """Periodic fractional-Brownian-like surface by spectral synthesis.

    Power spectrum ~ k^-(2H + 2), so the expected fractal dimension is 3 - H.
    Returned with zero mean and unit RMS height.
    """
    if not 0.0 < hurst < 1.0:
        raise ValueError("hurst must lie strictly between 0 and 1")
    rng = np.random.default_rng(rng)
    k = np.fft.fftfreq(n)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    kr[0, 0] = 1.0
    amp = kr ** (-(hurst + 1.0))
    amp[0, 0] = 0.0
    phase = np.exp(2j * np.pi * rng.random((n, n)))
    z = np.real(np.fft.ifft2(amp * phase))
    z -= z.mean()
    return z / z.std()


def sine_surface(n: int, cycles: int, amplitude: float = 1.0, axis: int = 1) -> np.ndarray:
    """Exactly periodic sinusoidal ripple with ``cycles`` periods across the image."""
    x = np.arange(n) / n
    line = amplitude * np.sin(2 * np.pi * cycles * x)
    return np.tile(line, (n, 1)) if axis == 1 else np.tile(line[:, None], (1, n))
