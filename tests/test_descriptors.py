"""Tests against analytic expectations, invariances and edge cases."""

import numpy as np
import pytest

import surfdesc as sd
from surfdesc.synthetic import fbm_surface, sine_surface

# ---------------------------------------------------------------- fixtures


@pytest.fixture
def plane():
    yy, xx = np.mgrid[0:64, 0:64]
    return 3.0 + 0.2 * xx - 0.5 * yy


@pytest.fixture
def rough():
    return fbm_surface(256, hurst=0.5, rng=0)


# ---------------------------------------------------------------- preprocessing


def test_level_plane_removes_a_pure_plane(plane):
    assert np.allclose(sd.level_plane(plane), 0.0, atol=1e-10)


def test_level_plane_keeps_roughness(rough, plane):
    tilted = rough[:64, :64] + plane
    leveled = sd.level_plane(tilted)
    assert np.allclose(leveled, sd.level_plane(rough[:64, :64]), atol=1e-10)


# ---------------------------------------------------------------- fractal dimension


def test_flat_surface_has_dimension_two():
    out = sd.fractal_dimension(np.zeros((64, 64)))
    assert out["fractal_dimension"] == 2.0


def test_leveled_plane_has_dimension_two(plane):
    assert sd.fractal_dimension(sd.level_plane(plane))["fractal_dimension"] == 2.0


@pytest.mark.parametrize("hurst", [0.3, 0.5, 0.8])
def test_fbm_dimension_matches_three_minus_hurst(hurst):
    estimates = [
        sd.fractal_dimension(fbm_surface(256, hurst, rng=seed))["fractal_dimension"]
        for seed in range(3)
    ]
    assert np.mean(estimates) == pytest.approx(3.0 - hurst, abs=0.1)


def test_rougher_surface_has_higher_dimension():
    smooth = sd.fractal_dimension(fbm_surface(256, 0.8, rng=1))["fractal_dimension"]
    rough = sd.fractal_dimension(fbm_surface(256, 0.2, rng=1))["fractal_dimension"]
    assert rough > smooth


# ---------------------------------------------------------------- spectral


@pytest.mark.parametrize("cycles", [4, 10, 25])
def test_sine_peak_is_at_input_frequency(cycles):
    n, pixel = 128, 0.5
    out = sd.spectral_features(sine_surface(n, cycles), pixel_size=pixel)
    assert out["k_dominant"] == pytest.approx(cycles / (n * pixel), rel=0.06)
    assert out["wavelength_dominant"] == pytest.approx(n * pixel / cycles, rel=0.06)


def test_sine_peak_is_rotation_invariant():
    a = sd.spectral_features(sine_surface(128, 10, axis=0))["k_dominant"]
    b = sd.spectral_features(sine_surface(128, 10, axis=1))["k_dominant"]
    assert a == pytest.approx(b)


def test_fbm_psd_slope_matches_synthesis_exponent():
    hurst = 0.5
    slopes = [sd.spectral_features(fbm_surface(256, hurst, rng=s))["psd_slope"] for s in range(3)]
    assert np.mean(slopes) == pytest.approx(-(2 * hurst + 2), abs=0.4)


def test_flat_surface_spectral_features_are_nan():
    out = sd.spectral_features(np.ones((32, 32)))
    assert all(np.isnan(v) for v in out.values())


# ---------------------------------------------------------------- height


def test_gaussian_like_surface_moments(rough):
    out = sd.height_parameters(rough)
    assert out["Sq"] == pytest.approx(1.0, rel=1e-6)  # fbm_surface returns unit RMS
    assert abs(out["Ssk"]) < 0.3
    assert out["Sku"] == pytest.approx(3.0, abs=0.5)
    assert out["Sz"] == pytest.approx(out["Sp"] + out["Sv"])


def test_sine_mean_absolute_height():
    out = sd.height_parameters(sine_surface(200, 5, amplitude=2.0))
    # Continuous values A*2/pi and A/sqrt(2); sampling at 40 points per period costs ~0.2% in Sa.
    assert out["Sa"] == pytest.approx(2.0 * 2 / np.pi, rel=5e-3)
    assert out["Sq"] == pytest.approx(2.0 / np.sqrt(2), rel=1e-3)


def test_flat_surface_shape_moments_are_nan():
    out = sd.height_parameters(np.full((16, 16), 5.0))
    assert out["Sq"] == 0.0 and np.isnan(out["Ssk"]) and np.isnan(out["Sku"])


# ---------------------------------------------------------------- Abbott-Firestone


def test_abbott_curve_is_monotone(rough):
    ratio, h = sd.abbott_curve(rough)
    assert ratio[0] == 0.0 and ratio[-1] == 1.0
    assert np.all(np.diff(h) <= 0)


def test_uniform_heights_give_linear_curve_and_no_peak_or_valley_zone():
    rng = np.random.default_rng(0)
    z = rng.permutation(np.linspace(-1.0, 1.0, 128 * 128)).reshape(128, 128)
    ratio, h = sd.abbott_curve(z)
    assert np.allclose(h, 1.0 - 2.0 * ratio, atol=1e-3)
    out = sd.abbott_parameters(z)
    assert out["Sk"] == pytest.approx(2.0, abs=0.01)
    assert out["Spk"] == pytest.approx(0.0, abs=0.01)
    assert out["Svk"] == pytest.approx(0.0, abs=0.01)


def test_spiky_surface_has_larger_peak_zone(rough):
    spiky = rough.copy()
    spiky.flat[::97] += 6.0  # sparse tall peaks
    assert sd.abbott_parameters(spiky)["Spk"] > sd.abbott_parameters(rough)["Spk"]


def test_flat_surface_abbott_parameters():
    out = sd.abbott_parameters(np.zeros((16, 16)))
    assert out == {"Sk": 0.0, "Smr1": 0.0, "Smr2": 1.0, "Spk": 0.0, "Svk": 0.0}


# ---------------------------------------------------------------- invariances


def test_scale_invariant_features(rough):
    a = sd.extract_all(rough, level=False)
    b = sd.extract_all(7.0 * rough, level=False)
    for key in ["Ssk", "Sku", "Smr1", "Smr2", "k_dominant", "psd_slope", "fractal_dimension"]:
        assert b[key] == pytest.approx(a[key], rel=1e-6, abs=1e-9), key
    for key in ["Sa", "Sq", "Sk", "Spk", "Svk"]:
        assert b[key] == pytest.approx(7.0 * a[key], rel=1e-6), key


def test_offset_invariance(rough):
    a = sd.extract_all(rough, level=False)
    b = sd.extract_all(rough + 123.0, level=False)
    for key, value in a.items():
        assert b[key] == pytest.approx(value, rel=1e-6, abs=1e-9), key


def test_circular_shift_preserves_height_and_unwindowed_spectrum(rough):
    shifted = np.roll(rough, (17, 41), axis=(0, 1))
    assert sd.height_parameters(shifted) == pytest.approx(sd.height_parameters(rough))
    k1, p1 = sd.radial_psd(rough, window=False)
    k2, p2 = sd.radial_psd(shifted, window=False)
    assert np.allclose(k1, k2) and np.allclose(p1, p2)


def test_non_square_input(rough):
    out = sd.extract_all(rough[:100, :180])
    assert all(np.isfinite(v) for v in out.values())


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "bad",
    [np.zeros(10), np.zeros((2, 50)), np.array([[1.0, np.nan], [0.0, 0.0]] * 4)],
)
def test_invalid_surfaces_raise(bad):
    with pytest.raises(ValueError):
        sd.height_parameters(bad)


def test_nan_raises(rough):
    z = rough.copy()
    z[3, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        sd.extract_all(z)


@pytest.mark.parametrize("pixel", [0.0, -1.0, np.inf])
def test_invalid_pixel_size_raises(rough, pixel):
    with pytest.raises(ValueError):
        sd.spectral_features(rough, pixel_size=pixel)


def test_extract_all_keys(rough):
    keys = set(sd.extract_all(rough))
    assert {"Sa", "Sq", "Sk", "Spk", "k_dominant", "fractal_dimension", "hurst"} <= keys
