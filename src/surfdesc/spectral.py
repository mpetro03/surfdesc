"""Spectral (Fourier) descriptors based on the radially averaged power spectrum."""

from __future__ import annotations

import numpy as np

from ._validate import as_surface, check_pixel_size


def radial_psd(z, pixel_size: float = 1.0, window: bool = True):
    """Radially averaged power spectral density.

    Returns ``(k, psd)``: spatial frequency in cycles per unit length (unit of
    ``pixel_size``), excluding k = 0, and the mean power in each radial bin.
    A Hann window reduces edge leakage; disable it for exactly periodic test surfaces.
    """
    z = as_surface(z)
    pixel_size = check_pixel_size(pixel_size)
    d = z - z.mean()
    if window:
        d = d * np.outer(np.hanning(d.shape[0]), np.hanning(d.shape[1]))
    power = np.abs(np.fft.fft2(d)) ** 2
    ky = np.fft.fftfreq(d.shape[0], d=pixel_size)
    kx = np.fft.fftfreq(d.shape[1], d=pixel_size)
    kr = np.hypot(*np.meshgrid(ky, kx, indexing="ij"))

    dk = 1.0 / (max(d.shape) * pixel_size)
    k_max = 0.5 / pixel_size
    edges = np.arange(0.5 * dk, k_max + dk, dk)
    idx = np.digitize(kr.ravel(), edges)
    sums = np.bincount(idx, weights=power.ravel(), minlength=len(edges) + 1)
    counts = np.bincount(idx, minlength=len(edges) + 1)
    valid = counts[1:-1] > 0
    centers = 0.5 * (edges[:-1] + edges[1:])
    psd = np.zeros_like(centers)
    psd[valid] = sums[1:-1][valid] / counts[1:-1][valid]
    return centers[valid], psd[valid]


def spectral_features(z, pixel_size: float = 1.0) -> dict[str, float]:
    """Dominant frequency/wavelength, spectral centroid and log-log PSD slope.

    For a flat surface the spectrum is empty and all features are NaN.
    """
    k, psd = radial_psd(z, pixel_size)
    total = psd.sum()
    if total == 0.0:
        nan = float("nan")
        return {"k_dominant": nan, "wavelength_dominant": nan, "k_centroid": nan, "psd_slope": nan}
    k_dom = float(k[np.argmax(psd)])
    pos = psd > 0
    slope = float(np.polyfit(np.log(k[pos]), np.log(psd[pos]), 1)[0]) if pos.sum() > 2 else np.nan
    return {
        "k_dominant": k_dom,
        "wavelength_dominant": 1.0 / k_dom,
        "k_centroid": float(np.sum(k * psd) / total),
        "psd_slope": slope,
    }
