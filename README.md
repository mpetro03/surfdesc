# surfdesc

[![CI](https://github.com/mpetro03/surfdesc/actions/workflows/ci.yml/badge.svg)](https://github.com/mpetro03/surfdesc/actions/workflows/ci.yml)

Deterministic, interpretable descriptors of surface topography images: AFM height maps,
profilometry, or any 2-D field where the value is a height. Each descriptor has a
physical meaning, so models built on them can be inspected, not just scored.

| Group | Descriptors |
|---|---|
| Height (ISO 25178-style) | `Sa`, `Sq`, `Ssk`, `Sku`, `Sp`, `Sv`, `Sz` |
| Abbott–Firestone (material ratio) | `Sk`, `Smr1`, `Smr2`, `Spk`, `Svk` |
| Spectral | dominant frequency and wavelength, spectral centroid, log-log PSD slope |
| Fractal | Hurst exponent, fractal dimension (structure-function method) |

## Install

```bash
pip install git+https://github.com/mpetro03/surfdesc
```

## Use

```python
import numpy as np
import surfdesc as sd

z = np.load("height_map.npy")  # 2-D array of heights
features = sd.extract_all(z, pixel_size=20.0)  # e.g. nm per pixel; levels the plane first
features["fractal_dimension"], features["Spk"], features["wavelength_dominant"]
```

Individual groups: `sd.level_plane`, `sd.height_parameters`, `sd.abbott_parameters`,
`sd.spectral_features`, `sd.fractal_dimension`, plus `sd.abbott_curve` and `sd.radial_psd`
for the underlying curves.

Input is validated: non-2-D arrays, images smaller than 4×4 and any NaN or infinite value
raise `ValueError`, so gaps in an AFM export are never silently averaged in.

## How it is tested

The tests check results against known answers, not just that the code runs:

- **Analytic surfaces.** A plane (after leveling) has fractal dimension exactly 2; a sine
  ripple's spectral peak sits at the input frequency and its `Sa` and `Sq` match `2A/π`
  and `A/√2`; uniformly distributed heights give a linear Abbott–Firestone curve with no
  peak or valley zone.
- **Synthetic fractal surfaces** with known Hurst exponent H (`surfdesc.synthetic.fbm_surface`):
  estimated fractal dimension matches 3 − H within 0.1, and the PSD slope matches −(2H + 2).
- **Invariances.** Shape features (`Ssk`, `Sku`, material ratios, spectral peak, fractal
  dimension) do not change when heights are rescaled; amplitude features scale linearly;
  nothing changes under a height offset; circular shifts leave heights and the unwindowed
  spectrum unchanged.
- **Edge cases.** Flat surfaces, non-square images, NaNs, invalid pixel sizes.

CI runs lint (ruff), the test suite on Python 3.10–3.13 (Linux) and on macOS and Windows,
then builds the wheel, installs it and imports it.

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## Known limitations

- The structure-function fractal estimate is biased slightly low on synthetic surfaces
  (about 0.03–0.08 in D for H = 0.3–0.8 at 256×256). Use it to compare surfaces measured
  the same way, not as an absolute value.
- Abbott–Firestone functional parameters follow the ISO 13565-2 construction (flattest 40%
  secant, equivalent-area triangles) but are not certified against reference software.
- Plane leveling removes first-order tilt only; strong bow or scanner artefacts need
  higher-order flattening before feature extraction.

## Background

The descriptor families are standard in surface metrology (ISO 25178-2, ISO 13565-2) and
have been used as interpretable features for machine-learning classification of AFM images
of cells, e.g. Petrov & Sokolov, *Biomedicines* 11(1), 2023 and *Cells* 12(21), 2536, 2023.
This package is an independent, clean implementation.

## License

MIT
