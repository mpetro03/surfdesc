"""surfdesc: interpretable descriptors of surface topography images."""

from __future__ import annotations

from .abbott import abbott_curve, abbott_parameters
from .fractal import fractal_dimension, structure_function
from .height import height_parameters
from .preprocess import level_plane
from .spectral import radial_psd, spectral_features

__version__ = "0.1.0"

__all__ = [
    "abbott_curve",
    "abbott_parameters",
    "extract_all",
    "fractal_dimension",
    "height_parameters",
    "level_plane",
    "radial_psd",
    "spectral_features",
    "structure_function",
]


def extract_all(z, pixel_size: float = 1.0, level: bool = True) -> dict[str, float]:
    """All descriptors in one flat dict, optionally after plane leveling."""
    surface = level_plane(z) if level else z
    out: dict[str, float] = {}
    out.update(height_parameters(surface))
    out.update(abbott_parameters(surface))
    out.update(spectral_features(surface, pixel_size))
    out.update(fractal_dimension(surface))
    return out
