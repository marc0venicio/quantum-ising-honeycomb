"""HTTP API for the qih framework (spin-coherent-state path integral of the
antiferromagnetic transverse-field Ising model on the honeycomb lattice).

Run locally:  uvicorn app.main:app --reload   (from the ``api/`` directory)
Interactive documentation: /docs (Swagger) and /redoc.

Quantum Monte Carlo is intentionally not exposed: its cost per request is
minutes to hours and would need an asynchronous job queue.
"""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import services
from .schemas import (
    DispersionRequest,
    DispersionResponse,
    PhaseDiagramRequest,
    PhaseDiagramResponse,
    SaddlePointRequest,
    SaddlePointResponse,
    ThermodynamicsRequest,
    ThermodynamicsResponse,
    TransverseScanRequest,
    TransverseScanResponse,
)

try:
    QIH_VERSION = version("quantum-ising-honeycomb")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    QIH_VERSION = "unknown"

app = FastAPI(
    title="qih API",
    version="0.1.0",
    description=(
        "Saddle point, phase diagram, Gaussian dispersion and fixed-saddle "
        "thermodynamics of the AF transverse-field Ising model on the honeycomb "
        "lattice, H = J Σ σᶻσᶻ − h Σ σᶻ − Ω Σ σˣ (Pauli matrices, z = 3)."
    ),
    root_path=os.environ.get("QIH_API_ROOT_PATH", ""),
)

# Behind CloudFront the API is reachable only with the secret header that the
# distribution adds to every origin request (QIH_ORIGIN_SECRET); a direct call
# to the Lambda URL is refused.  Unset locally, so nothing changes there.
_ORIGIN_SECRET = os.environ.get("QIH_ORIGIN_SECRET", "")


@app.middleware("http")
async def _require_origin_header(request, call_next):
    if _ORIGIN_SECRET and request.url.path != "/api/health":
        if request.headers.get("x-origin-verify") != _ORIGIN_SECRET:
            return JSONResponse({"detail": "forbidden"}, status_code=403)
    return await call_next(request)


_origins = [o for o in os.environ.get("QIH_CORS_ORIGINS", "").split(",") if o]
if _origins:
    app.add_middleware(
        CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"], allow_headers=["*"]
    )


async def _call(fn, *args):
    """Run a (CPU-bound) framework call off the event loop; map numerical
    failures to HTTP 422 so the frontend can show the message."""
    try:
        return await run_in_threadpool(fn, *args)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "qih": QIH_VERSION}


@app.get("/api/info")
def info() -> dict:
    return {
        "model": "H = J Σ_<ij> σᶻ_i σᶻ_j − h Σ_i σᶻ_i − Ω Σ_i σˣ_i",
        "lattice": "honeycomb",
        "z": services.Z,
        "method": "spin-coherent-state path integral: two-sublattice saddle point "
        "+ Gaussian fluctuations",
        "omega_critical_h0_over_J": float(services.Z),
        "qih_version": QIH_VERSION,
        "endpoints": [
            "/api/saddle-point",
            "/api/phase-diagram",
            "/api/transverse-scan",
            "/api/dispersion",
            "/api/thermodynamics",
        ],
    }


@app.post("/api/saddle-point", response_model=SaddlePointResponse)
async def saddle_point(req: SaddlePointRequest):
    return await _call(services.saddle_point, req.J, req.h, req.Omega)


@app.post("/api/phase-diagram", response_model=PhaseDiagramResponse)
async def phase_diagram(req: PhaseDiagramRequest):
    return await _call(services.phase_diagram, req.J, req.points)


@app.post("/api/transverse-scan", response_model=TransverseScanResponse)
async def transverse_scan(req: TransverseScanRequest):
    return await _call(services.transverse_scan, req.J, req.h, req.omega_max, req.points)


@app.post("/api/dispersion", response_model=DispersionResponse)
async def dispersion(req: DispersionRequest):
    return await _call(services.dispersion_path, req.J, req.h, req.Omega, req.points_per_segment)


@app.post("/api/thermodynamics", response_model=ThermodynamicsResponse)
async def thermodynamics(req: ThermodynamicsRequest):
    return await _call(
        services.thermodynamics,
        req.J, req.h, req.Omega, req.t_min, req.t_max, req.points, req.grid_size,
    )
