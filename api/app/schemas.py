"""Request and response models of the qih HTTP API.

Energies and fields are in the same units as ``J`` (the API never rescales);
the frontend works with ``J = 1``.  The limits below keep every request in the
range where the numerics are validated by the qih test-suite and bound the
cost of a single call.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------- common ----

J_FIELD = Field(1.0, gt=0.0, le=10.0, description="AF coupling J > 0")
H_FIELD = Field(0.0, ge=0.0, le=50.0, description="longitudinal field h")
OMEGA_FIELD = Field(1.0, ge=0.0, le=50.0, description="transverse field Omega")


class ModelPoint(BaseModel):
    J: float = J_FIELD
    h: float = H_FIELD
    Omega: float = OMEGA_FIELD


# ------------------------------------------------------------- requests ----


class SaddlePointRequest(ModelPoint):
    pass


class PhaseDiagramRequest(BaseModel):
    J: float = J_FIELD
    points: int = Field(401, ge=21, le=2001)


class TransverseScanRequest(BaseModel):
    J: float = J_FIELD
    h: float = H_FIELD
    omega_max: float | None = Field(
        None, gt=0.0, le=50.0, description="upper end of the scan; default 1.2 zJ"
    )
    points: int = Field(201, ge=11, le=801)


class DispersionRequest(ModelPoint):
    points_per_segment: int = Field(120, ge=10, le=400)


class ThermodynamicsRequest(ModelPoint):
    t_min: float = Field(0.02, gt=0.0, le=20.0)
    t_max: float = Field(4.0, gt=0.0, le=20.0)
    points: int = Field(150, ge=10, le=300)
    grid_size: int = Field(128, ge=16, le=200, description="Brillouin-zone grid N (N^2 points)")

    @model_validator(mode="after")
    def _check_range(self) -> "ThermodynamicsRequest":
        if self.t_max <= self.t_min:
            raise ValueError("t_max must be larger than t_min")
        return self


# ------------------------------------------------------------ responses ----


class SaddlePointResponse(BaseModel):
    parameters: dict[str, float]
    phase: str = Field(description="'neel' (m_s != 0) or 'paramagnetic'")
    theta_A: float
    theta_B: float
    m_A: float
    m_B: float
    m_uniform: float
    m_staggered: float
    m_transverse: float
    energy_per_site: float
    converged: bool
    is_local_minimum: bool
    gap: float | None = Field(description="minimum of the lower Gaussian branch")
    stable: bool
    omega_critical_h0: float = Field(description="zJ, transition at h = 0")


class PhaseDiagramResponse(BaseModel):
    J: float
    z: int
    Omega_c: list[float]
    h_c: list[float]
    maximum: dict[str, float]
    omega_critical_h0: float


class TransverseScanResponse(BaseModel):
    J: float
    h: float
    Omega: list[float]
    m_staggered: list[float | None]
    m_uniform: list[float | None]
    m_transverse: list[float | None]
    energy_per_site: list[float | None]
    m_staggered_analytic: list[float | None] | None
    converged: list[bool]


class DispersionResponse(BaseModel):
    parameters: dict[str, float]
    distance: list[float]
    omega_minus: list[float | None]
    omega_plus: list[float | None]
    labels: list[str]
    tick_positions: list[float]
    stable: bool
    gap: float | None
    high_symmetry: dict[str, dict[str, float | None]]


class ThermodynamicsResponse(BaseModel):
    parameters: dict[str, float]
    T: list[float]
    m_s: list[float | None]
    m: list[float | None]
    chi_s: list[float | None]
    chi: list[float | None]
    u: list[float | None]
    c_v: list[float | None]
    S: list[float | None]
    f: list[float | None]
    saddle: dict[str, float]
    grid_size: int
    notes: list[str]
