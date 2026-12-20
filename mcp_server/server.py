"""MCP server that lets an LLM agent call the deployed surfdesc API.

The agent gets three tools:
  - compute_surface_descriptors: upload a height-map file to the API, get descriptors back
  - describe_descriptors:        what each descriptor means and its units
  - check_service:               is the API up, and which version is deployed

The server runs locally (stdio) and forwards requests to the HTTP service, by default
the Azure deployment. Set SURFDESC_API_URL to point it elsewhere (e.g. a local uvicorn).
Set SURFDESC_ALLOWED_DIR to restrict which folder the agent may read files from.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

DEFAULT_API_URL = "https://surfdesc.blackhill-d00e2a0c.eastus.azurecontainerapps.io"
ALLOWED_SUFFIXES = {".npy", ".txt", ".csv", ".tsv", ".asc"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # same cap as the API
TIMEOUT_S = 60.0  # generous: the container may be waking from scale-to-zero

DESCRIPTORS = {
    "Sa": "Arithmetic mean height: mean |z| after leveling. Height units.",
    "Sq": "Root-mean-square height (RMS roughness). Height units.",
    "Ssk": "Skewness of heights: >0 peaks dominate, <0 valleys/pits dominate. Unitless.",
    "Sku": "Kurtosis of heights: 3 for Gaussian; >3 sharp peaks/pits, <3 bumpy. Unitless.",
    "Sp": "Maximum peak height above the mean plane. Height units.",
    "Sv": "Maximum valley depth below the mean plane (positive number). Height units.",
    "Sz": "Maximum height range, Sp + Sv. Height units.",
    "Sk": "Core roughness depth from the Abbott-Firestone curve (ISO 25178). Height units.",
    "Smr1": "Material ratio separating peaks from the core (fraction, 0-1).",
    "Smr2": "Material ratio separating the core from valleys (fraction, 0-1).",
    "Spk": "Reduced peak height: peaks above the core. Height units.",
    "Svk": "Reduced valley depth: valleys below the core. Height units.",
    "k_dominant": "Spatial frequency of the strongest radial PSD peak. 1 / lateral units.",
    "wavelength_dominant": "Wavelength of that peak, 1/k_dominant. Lateral units.",
    "k_centroid": "Power-weighted mean spatial frequency. 1 / lateral units.",
    "psd_slope": "Log-log slope of the radial power spectrum.",
    "hurst": "Hurst exponent H estimated from the structure function (0-1).",
    "fractal_dimension": "Fractal dimension, 3 - H (2 = smooth, 3 = space-filling). "
    "Known to run ~0.03-0.08 low.",
}

mcp = MCPServer(
    "surfdesc",
    instructions=(
        "Tools for surface-topography analysis (AFM and similar height maps). "
        "Use compute_surface_descriptors on a height-map file, and describe_descriptors "
        "to interpret the numbers. Height descriptors are in the file's height units; "
        "spectral ones depend on pixel_size, so ask the user for it if unknown. "
        "null values mean a descriptor is undefined for that surface."
    ),
)


def _api_url() -> str:
    return os.environ.get("SURFDESC_API_URL", DEFAULT_API_URL).rstrip("/")


def _http_client() -> httpx.AsyncClient:
    """Separate function so tests can swap in a client wired to the app in-process."""
    return httpx.AsyncClient(base_url=_api_url(), timeout=TIMEOUT_S)


def _resolve_input(file_path: str) -> Path:
    """Validate a path before its contents leave this machine.

    Raises ToolError: unlike other exceptions, its message is shown to the agent.

    An agent can be talked into reading files it shouldn't (prompt injection), and this
    tool uploads what it reads to a remote server, so only height-map file types are
    accepted, and optionally only inside SURFDESC_ALLOWED_DIR.
    """
    path = Path(file_path).expanduser().resolve()
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ToolError(
            f"unsupported file type {path.suffix!r}; use one of {sorted(ALLOWED_SUFFIXES)}"
        )
    allowed_dir = os.environ.get("SURFDESC_ALLOWED_DIR")
    if allowed_dir:
        root = Path(allowed_dir).expanduser().resolve()
        if not path.is_relative_to(root):
            raise ToolError(f"file is outside the allowed folder {root}")
    if not path.is_file():
        raise ToolError(f"file not found: {path}")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ToolError(f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    return path


def _raise_for_api_error(r: httpx.Response) -> None:
    if r.is_success:
        return
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    raise ToolError(f"surfdesc API returned {r.status_code}: {detail}")


@mcp.tool(
    annotations=ToolAnnotations(
        title="Compute surface descriptors",
        read_only_hint=True,
        open_world_hint=True,  # sends the file to a remote service
    )
)
async def compute_surface_descriptors(
    file_path: str, pixel_size: float = 1.0, level: bool = True
) -> dict:
    """Compute roughness, Abbott-Firestone, spectral and fractal descriptors of a height map.

    Args:
        file_path: Path to a height map on this machine: .npy (2-D array) or a text grid
            (.txt, .csv, .tsv, .asc), one image row per line.
        pixel_size: Lateral size of one pixel (e.g. scan size / pixels). Sets the units of
            the spectral descriptors; height descriptors don't depend on it.
        level: Subtract a best-fit plane first (usual for raw AFM scans).
    """
    if pixel_size <= 0:
        raise ToolError("pixel_size must be positive")
    path = _resolve_input(file_path)
    async with _http_client() as client:
        r = await client.post(
            "/descriptors",
            params={"pixel_size": pixel_size, "level": str(level).lower()},
            files={"file": (path.name, path.read_bytes())},
        )
    _raise_for_api_error(r)
    return {"file": str(path), **r.json()}


@mcp.tool(annotations=ToolAnnotations(title="Explain descriptors", read_only_hint=True))
def describe_descriptors() -> dict:
    """Meaning and units of every descriptor that compute_surface_descriptors returns."""
    return DESCRIPTORS


@mcp.tool(
    annotations=ToolAnnotations(
        title="Check surfdesc service", read_only_hint=True, open_world_hint=True
    )
)
async def check_service() -> dict:
    """Check that the surfdesc API is reachable and report the deployed version."""
    async with _http_client() as client:
        r = await client.get("/health")
    _raise_for_api_error(r)
    return {"api_url": _api_url(), **r.json()}


def main() -> None:
    mcp.run()  # stdio: the agent app starts this process and talks over stdin/stdout


if __name__ == "__main__":
    main()
