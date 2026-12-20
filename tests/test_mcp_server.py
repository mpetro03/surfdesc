"""MCP server tests: a real MCP client talks to the server in-process, and the server's
HTTP calls go to the FastAPI app in-process too, so no network is needed."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")

import httpx  # noqa: E402
from mcp import Client  # noqa: E402

import surfdesc  # noqa: E402
from mcp_server import server  # noqa: E402
from service.app import app as api_app  # noqa: E402

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def api_in_process(monkeypatch):
    """Route the MCP server's HTTP calls to the FastAPI app, without a network."""

    def client():
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app), base_url="http://surfdesc.test"
        )

    monkeypatch.setattr(server, "_http_client", client)
    monkeypatch.delenv("SURFDESC_ALLOWED_DIR", raising=False)


def _payload(result):
    assert not result.is_error, result.content
    if result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc)
    return json.loads(result.content[0].text)


async def _call(name, args=None):
    async with Client(server.mcp) as c:
        return await c.call_tool(name, args or {})


async def test_lists_three_tools():
    async with Client(server.mcp) as c:
        names = {t.name for t in (await c.list_tools()).tools}
    assert names == {"compute_surface_descriptors", "describe_descriptors", "check_service"}


async def test_check_service():
    out = _payload(await _call("check_service"))
    assert out["status"] == "ok"
    assert out["version"] == surfdesc.__version__


async def test_compute_matches_library(tmp_path):
    z = np.random.default_rng(0).normal(size=(64, 64))
    f = tmp_path / "s.npy"
    np.save(f, z)
    out = _payload(
        await _call("compute_surface_descriptors", {"file_path": str(f), "pixel_size": 0.5})
    )
    expected = surfdesc.extract_all(z, pixel_size=0.5)
    for key, value in expected.items():
        assert math.isclose(out["descriptors"][key], value, rel_tol=1e-12, abs_tol=1e-12)


async def test_every_returned_descriptor_is_documented(tmp_path):
    f = tmp_path / "s.npy"
    np.save(f, np.random.default_rng(1).normal(size=(32, 32)))
    computed = _payload(await _call("compute_surface_descriptors", {"file_path": str(f)}))
    documented = _payload(await _call("describe_descriptors"))
    assert set(computed["descriptors"]) == set(documented)


async def test_api_error_reaches_agent_as_tool_error(tmp_path):
    z = np.random.default_rng(2).normal(size=(32, 32))
    z[0, 0] = np.nan
    f = tmp_path / "nan.npy"
    np.save(f, z)
    result = await _call("compute_surface_descriptors", {"file_path": str(f)})
    assert result.is_error
    assert "422" in result.content[0].text


@pytest.mark.parametrize("name", ["secrets.env", "id_rsa", "notes.pdf"])
async def test_refuses_non_height_map_files(tmp_path, name):
    f = tmp_path / name
    f.write_text("do not upload me")
    result = await _call("compute_surface_descriptors", {"file_path": str(f)})
    assert result.is_error
    assert "unsupported file type" in result.content[0].text


async def test_allowed_dir_is_enforced(tmp_path, monkeypatch):
    inside, outside = tmp_path / "data", tmp_path / "other"
    inside.mkdir()
    outside.mkdir()
    np.save(inside / "ok.npy", np.random.default_rng(3).normal(size=(16, 16)))
    np.save(outside / "no.npy", np.random.default_rng(3).normal(size=(16, 16)))
    monkeypatch.setenv("SURFDESC_ALLOWED_DIR", str(inside))
    ok = await _call("compute_surface_descriptors", {"file_path": str(inside / "ok.npy")})
    assert not ok.is_error
    no = await _call("compute_surface_descriptors", {"file_path": str(outside / "no.npy")})
    assert no.is_error and "outside the allowed folder" in no.content[0].text


async def test_missing_file_and_bad_pixel_size(tmp_path):
    missing = await _call("compute_surface_descriptors", {"file_path": str(tmp_path / "x.npy")})
    assert missing.is_error and "not found" in missing.content[0].text
    f = tmp_path / "s.npy"
    np.save(f, np.zeros((16, 16)))
    bad = await _call("compute_surface_descriptors", {"file_path": str(f), "pixel_size": 0})
    assert bad.is_error
