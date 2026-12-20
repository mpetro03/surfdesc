"""API tests. Skipped when the service extra is not installed, so the library
test matrix runs with numpy and scipy only."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import surfdesc  # noqa: E402
from service import app as service_module  # noqa: E402

client = TestClient(service_module.app)


def _npy_bytes(z: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, z)
    return buf.getvalue()


def _post(filename: str, content: bytes, **params):
    return client.post("/descriptors", files={"file": (filename, content)}, params=params)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": surfdesc.__version__}


def test_npy_matches_library():
    z = np.random.default_rng(0).normal(size=(64, 64))
    r = _post("surface.npy", _npy_bytes(z), pixel_size=2.0)
    assert r.status_code == 200
    body = r.json()
    assert body["shape"] == [64, 64]
    expected = surfdesc.extract_all(z, pixel_size=2.0)
    for key, value in expected.items():
        assert math.isclose(body["descriptors"][key], value, rel_tol=1e-12, abs_tol=1e-12)


def test_text_and_csv_give_same_result_as_npy():
    z = np.random.default_rng(1).normal(size=(32, 48))
    ref = _post("s.npy", _npy_bytes(z)).json()["descriptors"]
    for name, delim in [("s.txt", " "), ("s.csv", ",")]:
        buf = io.StringIO()
        np.savetxt(buf, z, delimiter=delim, fmt="%.17g")
        r = _post(name, buf.getvalue().encode())
        assert r.status_code == 200, r.text
        got = r.json()["descriptors"]
        for key in ref:
            assert math.isclose(got[key], ref[key], rel_tol=1e-9, abs_tol=1e-12)


def test_level_flag_is_passed_through():
    yy, xx = np.mgrid[0:32, 0:32].astype(float)
    tilted = 0.5 * xx + 0.2 * yy
    leveled = _post("t.npy", _npy_bytes(tilted), level=True).json()["descriptors"]
    raw = _post("t.npy", _npy_bytes(tilted), level=False).json()["descriptors"]
    assert leveled["Sa"] < 1e-6 * raw["Sa"]


def test_flat_surface_returns_null_not_nan():
    # Ssk/Sku are undefined for zero variance; JSON cannot carry NaN.
    r = _post("flat.npy", _npy_bytes(np.zeros((32, 32))))
    assert r.status_code == 200
    assert r.json()["descriptors"]["Ssk"] is None


@pytest.mark.parametrize(
    "filename, content",
    [
        ("s.png", b"not an image we accept"),
        ("s.npy", b"garbage bytes"),
        ("s.txt", b"1 2 3\n4 5\n"),  # ragged rows
        ("s.txt", b"\xff\xfe\x00"),  # not UTF-8
    ],
)
def test_unreadable_files_are_422(filename, content):
    r = _post(filename, content)
    assert r.status_code == 422


def test_library_validation_errors_are_422():
    z = np.random.default_rng(2).normal(size=(32, 32))
    z[3, 3] = np.nan
    assert _post("nan.npy", _npy_bytes(z)).status_code == 422
    assert _post("1d.npy", _npy_bytes(np.arange(100.0))).status_code == 422
    assert _post("tiny.npy", _npy_bytes(np.zeros((2, 2)))).status_code == 422


def test_pickled_npy_is_rejected():
    buf = io.BytesIO()
    np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    assert _post("evil.npy", buf.getvalue()).status_code == 422


def test_bad_pixel_size_is_422():
    z = np.random.default_rng(3).normal(size=(16, 16))
    assert _post("s.npy", _npy_bytes(z), pixel_size=0).status_code == 422
    assert _post("s.npy", _npy_bytes(z), pixel_size=-1).status_code == 422


def test_oversized_upload_is_413(monkeypatch):
    monkeypatch.setattr(service_module, "MAX_UPLOAD_BYTES", 1000)
    z = np.zeros((64, 64))
    assert _post("big.npy", _npy_bytes(z)).status_code == 413


def test_oversized_side_is_413(monkeypatch):
    monkeypatch.setattr(service_module, "MAX_SIDE", 32)
    assert _post("wide.npy", _npy_bytes(np.zeros((8, 64)))).status_code == 413


def test_openapi_schema_lists_endpoints():
    paths = client.get("/openapi.json").json()["paths"]
    assert "/health" in paths and "/descriptors" in paths


def test_root_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/docs"
