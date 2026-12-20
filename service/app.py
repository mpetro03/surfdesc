"""HTTP service around ``surfdesc.extract_all``.

Run locally:
    pip install -e ".[service]"
    uvicorn service.app:app --reload
then open http://127.0.0.1:8000/docs for the interactive API page.
"""

from __future__ import annotations

import io
import math
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse

import surfdesc

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB: a 1024x1024 float64 map is ~8 MB
MAX_SIDE = 4096  # pixels per axis; bounds the FFT cost of one request

app = FastAPI(
    title="surfdesc",
    version=surfdesc.__version__,
    description="Surface-topography descriptors (height, Abbott-Firestone, spectral, fractal) "
    "for AFM and similar height maps.",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check for the hosting platform; does no real work."""
    return {"status": "ok", "version": surfdesc.__version__}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send visitors of the bare URL to the interactive API page."""
    return RedirectResponse(url="/docs")


def _load_height_map(filename: str, data: bytes) -> np.ndarray:
    """Parse an uploaded file into a 2-D array. Raises ValueError on bad input."""
    name = filename.lower()
    if name.endswith(".npy"):
        # allow_pickle=False: a pickled .npy can execute arbitrary code when loaded.
        return np.load(io.BytesIO(data), allow_pickle=False)
    if name.endswith((".txt", ".csv", ".tsv", ".asc")):
        text = data.decode("utf-8")
        delimiter = "," if name.endswith(".csv") else None
        return np.loadtxt(io.StringIO(text), delimiter=delimiter, ndmin=2)
    raise ValueError("unsupported file type; upload .npy, or a text grid (.txt, .csv, .tsv, .asc)")


def _json_safe(values: dict[str, float]) -> dict[str, float | None]:
    """JSON has no NaN/inf; report undefined descriptors (e.g. Ssk of a flat surface) as null."""
    return {k: (float(v) if math.isfinite(v) else None) for k, v in values.items()}


@app.post("/descriptors")
async def descriptors(
    file: Annotated[
        UploadFile, File(description="Height map: .npy, or a whitespace/comma text grid")
    ],
    pixel_size: Annotated[
        float, Query(gt=0, description="Lateral pixel size (sets spectral units)")
    ] = 1.0,
    level: Annotated[bool, Query(description="Subtract a best-fit plane before computing")] = True,
) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")

    try:
        z = _load_height_map(file.filename or "", data)
    except ValueError as exc:  # also covers UnicodeDecodeError
        raise HTTPException(422, f"could not read height map: {exc}") from exc

    if z.ndim == 2 and max(z.shape) > MAX_SIDE:
        raise HTTPException(413, f"image side exceeds {MAX_SIDE} pixels")

    try:
        result = surfdesc.extract_all(z, pixel_size=pixel_size, level=level)
    except ValueError as exc:  # library validation: not 2-D, too small, NaN/inf, ...
        raise HTTPException(422, str(exc)) from exc

    return {
        "shape": list(z.shape),
        "pixel_size": pixel_size,
        "leveled": level,
        "surfdesc_version": surfdesc.__version__,
        "descriptors": _json_safe(result),
    }
