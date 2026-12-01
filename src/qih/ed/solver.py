"""Exact Diagonalization of the model Hamiltonian on periodic honeycomb clusters.

What is computed
----------------
For a cluster of ``N`` spins and parameters ``(J, h, Omega)`` the lowest
eigenpairs of the many-body Hamiltonian are obtained by Lanczos
(``scipy.sparse.linalg.eigsh``) acting on the matrix-free operator of
:mod:`qih.ed.hamiltonian`.  From the ground state ``|0>`` the following
quantities are evaluated **exactly** (up to Lanczos convergence):

* energy per site ``e_0 = E_0 / N``;
* excitation gap ``Delta_N = E_1 - E_0`` (finite-size analogue of the Gaussian gap);
* staggered-magnetization moments ``<m_s^2>``, ``<m_s^4>`` with
  ``m_s = (1/N) sum_i epsilon_i sigma^z_i`` (finite-cluster version of the saddle-point ``m_s``;
  ``<m_s>`` itself vanishes on a finite cluster at ``h = 0`` because the ground
  state is symmetric under the global spin flip, so the order parameter is
  estimated from ``sqrt(<m_s^2>)``);
* Binder cumulant ``U = 1 - <m_s^4> / (3 <m_s^2>^2)``;
* transverse magnetization ``m_x = (1/N) <sum_i sigma^x_i>``;
* the ``sigma^z`` structure factor ``S(k) = (1/N) <|sum_i e^{i k r_i} sigma^z_i|^2>``;
* the fidelity susceptibility
  ``chi_F = (2/N) [1 - |<0(Omega - d/2)|0(Omega + d/2)>|] / d^2``.

Relation to the saddle-point theory
-----------------------------------
These are the natural benchmarks for the saddle-point predictions,
summarised in :func:`qih.ed.benchmarks`.  On a finite cluster:

* in the ordered phase the gap ``Delta_N`` closes exponentially with ``N``
  (tunnelling between the two Néel states), so it is **not** the Gaussian gap
  ``Delta = 2 sqrt((zJ)^2 - Omega^2)`` — the latter corresponds to the second excitation of the symmetric
  sector; the comparison that makes sense is ``Delta_N`` vs. ``Omega`` *across
  clusters*, where the crossover to a finite gap marks the transition;
* ``sqrt(<m_s^2>)`` overestimates ``m_s`` for small ``N`` and must be
  extrapolated;
* the Binder crossing and the fidelity peak give cluster-size estimates of
  ``Omega_c`` that approach the thermodynamic value from above or below
  depending on the cluster family.

Numerical details
-----------------
At ``h = 0`` the global spin flip ``P = prod_i sigma^x_i`` (index reversal in
the computational basis) is an exact symmetry.  Lanczos started from a single
vector cannot resolve the (quasi-)degenerate pair of Néel states reliably, so
the two parity sectors are diagonalised separately through projected operators
``P_s H P_s``: the ground state and ``E_1^even`` come from the even sector, the
lowest odd level gives the gap.  ``eigsh(which="SA")`` with a tight tolerance;
the previous ground state is reused as the starting vector during a scan.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.linalg import LinearOperator, eigsh

from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER, ModelParameters
from .cluster import HoneycombCluster
from .hamiltonian import IsingHamiltonian

__all__ = [
    "GroundStateResult",
    "ExactDiagonalization",
    "EDScan",
    "scan_transverse_field_ed",
    "load_ed_scan",
]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundStateResult:
    """Lowest eigenpairs of one cluster at one parameter point.

    At ``h = 0`` the global spin flip ``P = prod_i sigma^x_i`` commutes with
    the model Hamiltonian and the diagonalisation is done **per parity sector**:
    ``energies`` holds the lowest ``n_eigen`` levels of the even sector (the
    ground state is even for ``Omega > 0``) and ``energy_odd`` the lowest odd
    level.  At ``h != 0`` there is no such symmetry, ``energies`` holds the
    lowest levels of the full Hamiltonian and ``energy_odd`` is ``nan``.
    """

    parameters: ModelParameters
    n_sites: int
    energies: NDArray[np.float64]
    ground_state: NDArray[np.float64] = field(repr=False)
    converged: bool
    iterations_hint: int
    wall_time_s: float
    energy_odd: float = math.nan
    sector_resolved: bool = False

    @property
    def energy(self) -> float:
        return float(self.energies[0])

    @property
    def energy_per_site(self) -> float:
        return self.energy / self.n_sites

    @property
    def gap(self) -> float:
        """Lowest excitation energy above the ground state.

        Sector-resolved (``h = 0``): ``E_0^odd - E_0^even``.  This is the
        standard ED estimator for the transverse-field Ising model: in the
        ordered phase it is the tunnelling splitting of the two Néel states
        (exponentially small in ``N``), in the polarized phase it is the
        single-flip gap.  Otherwise ``E_1 - E_0`` of the full spectrum.
        """
        if self.sector_resolved:
            return float(self.energy_odd - self.energy)
        return float(self.energies[1] - self.energies[0]) if self.energies.size > 1 else math.nan

    @property
    def gap_even(self) -> float:
        """``E_1 - E_0`` inside the even sector (``nan`` if not available)."""
        if self.energies.size > 1:
            return float(self.energies[1] - self.energies[0])
        return math.nan

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.parameters.as_dict(),
            "n_sites": self.n_sites,
            "energy": self.energy,
            "energy_per_site": self.energy_per_site,
            "gap": self.gap,
            "gap_even": self.gap_even,
            "energy_odd": self.energy_odd,
            "sector_resolved": self.sector_resolved,
            "converged": self.converged,
            "wall_time_s": self.wall_time_s,
        }


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


class ExactDiagonalization:
    """Exact Diagonalization of the model Hamiltonian on a periodic honeycomb cluster.

    Parameters
    ----------
    cluster:
        A :class:`HoneycombCluster`.
    parameters:
        Model parameters.  ``z`` is taken from the cluster (always 3).
    n_eigen:
        Number of lowest eigenvalues to compute (``>= 2`` to obtain the gap).
    tol:
        Lanczos tolerance passed to ``eigsh``.
    """

    def __init__(
        self,
        cluster: HoneycombCluster,
        parameters: ModelParameters,
        *,
        n_eigen: int = 2,
        tol: float = 1e-10,
    ) -> None:
        if n_eigen < 1:
            raise ValueError("n_eigen must be >= 1")
        if cluster.n_sites > 26:
            raise ValueError("clusters above 26 sites are not supported in this implementation")
        self.cluster = cluster
        self.parameters = parameters.with_(z=HONEYCOMB_COORDINATION_NUMBER)
        self.n_eigen = int(n_eigen)
        self.tol = float(tol)
        self.hamiltonian = IsingHamiltonian(cluster.n_sites, cluster.bonds, self.parameters)
        self._result: GroundStateResult | None = None

    # -- diagonalisation ------------------------------------------------------

    @staticmethod
    def _parity_projection(psi: NDArray[np.float64], sign: float) -> NDArray[np.float64]:
        """``(psi + sign * P psi) / 2`` with ``P`` the global spin flip (index reversal)."""
        return 0.5 * (psi + sign * psi[::-1])

    def _sector_operator(self, sign: float) -> LinearOperator:
        """``P_s H P_s + c (1 - P_s)``: ``H`` restricted to one parity sector.

        The complementary sector is pushed to the large positive constant ``c``
        so that ``which="SA"`` can never pick it up.
        """
        H = self.hamiltonian
        shift = float(np.abs(H.diagonal).max()) + abs(self.parameters.Omega) * self.cluster.n_sites + 10.0
        dim = H.dimension

        def matvec(psi: NDArray[np.float64]) -> NDArray[np.float64]:
            psi = np.asarray(psi, dtype=np.float64).reshape(-1)
            projected = self._parity_projection(psi, sign)
            out = self._parity_projection(H.matvec(projected), sign)
            out += shift * (psi - projected)
            return out

        return LinearOperator(shape=(dim, dim), matvec=matvec, rmatvec=matvec, dtype=np.float64)

    def _lowest(
        self,
        operator: LinearOperator,
        k: int,
        v0: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
        dim = operator.shape[0]
        ncv = min(dim - 1, max(2 * k + 1, 20))
        values, vectors = eigsh(
            operator, k=k, which="SA", tol=self.tol, v0=v0, ncv=ncv, maxiter=20000
        )
        order = np.argsort(values)
        return values[order], vectors[:, order], ncv

    def ground_state(self, v0: NDArray[np.float64] | None = None) -> GroundStateResult:
        """Compute (and cache) the lowest eigenpairs (per parity sector when ``h = 0``)."""
        if self._result is not None:
            return self._result
        H = self.hamiltonian
        start = time.perf_counter()
        sector_resolved = self.parameters.h == 0.0
        energy_odd = math.nan
        rng = np.random.default_rng(12345)

        if H.dimension <= 64 or self.n_eigen >= H.dimension // 2 - 1:
            # Tiny problems: dense diagonalisation, sectors by projection.
            values_all, vectors_all = np.linalg.eigh(H.dense())
            if sector_resolved:
                parity = np.array([
                    float(np.dot(vec, vec[::-1])) for vec in vectors_all.T
                ])
                even = parity > 0.0
                values, vectors = values_all[even][: self.n_eigen], vectors_all[:, even][:, : self.n_eigen]
                energy_odd = float(values_all[~even][0])
            else:
                values, vectors = values_all[: self.n_eigen], vectors_all[:, : self.n_eigen]
            converged, ncv = True, 0
        elif sector_resolved:
            start_even = self._parity_projection(
                rng.normal(size=H.dimension) if v0 is None else np.asarray(v0, dtype=float), +1.0
            )
            if np.linalg.norm(start_even) < 1e-12:
                start_even = self._parity_projection(rng.normal(size=H.dimension), +1.0)
            values, vectors, ncv = self._lowest(self._sector_operator(+1.0), self.n_eigen, start_even)
            start_odd = self._parity_projection(rng.normal(size=H.dimension), -1.0)
            odd_values, _, _ = self._lowest(self._sector_operator(-1.0), 1, start_odd)
            energy_odd = float(odd_values[0])
            converged = bool(np.all(np.isfinite(values)) and np.isfinite(energy_odd))
        else:
            values, vectors, ncv = self._lowest(H.as_linear_operator(), self.n_eigen, v0)
            converged = bool(np.all(np.isfinite(values)))

        psi = np.ascontiguousarray(vectors[:, 0], dtype=np.float64)
        if sector_resolved:
            psi = self._parity_projection(psi, +1.0)
        psi /= np.linalg.norm(psi)
        # Fix the global sign so that overlaps between neighbouring parameter
        # points are positive (needed for the fidelity).
        if psi[np.argmax(np.abs(psi))] < 0.0:
            psi = -psi
        self._result = GroundStateResult(
            parameters=self.parameters,
            n_sites=self.cluster.n_sites,
            energies=np.asarray(values, dtype=np.float64),
            ground_state=psi,
            converged=converged,
            iterations_hint=ncv,
            wall_time_s=time.perf_counter() - start,
            energy_odd=energy_odd,
            sector_resolved=sector_resolved,
        )
        return self._result

    # -- observables ----------------------------------------------------------

    def _psi2(self) -> NDArray[np.float64]:
        psi = self.ground_state().ground_state
        return psi * psi

    def staggered_moments(self) -> tuple[float, float]:
        """``(<m_s^2>, <m_s^4>)`` with ``m_s = (1/N) sum_i epsilon_i sigma^z_i``."""
        N = self.cluster.n_sites
        ms = self.hamiltonian.weighted_sum_z(self.cluster.staggered_sign() / N)
        w = self._psi2()
        m2 = float(np.dot(w, ms * ms))
        m4 = float(np.dot(w, ms**4))
        return m2, m4

    def staggered_magnetization_rms(self) -> float:
        """``sqrt(<m_s^2>)``, the finite-cluster estimator of the Néel order parameter."""
        return math.sqrt(self.staggered_moments()[0])

    def binder_cumulant(self) -> float:
        """``U = 1 - <m_s^4> / (3 <m_s^2>^2)``."""
        m2, m4 = self.staggered_moments()
        return 1.0 - m4 / (3.0 * m2 * m2)

    def uniform_magnetization(self) -> float:
        """``(1/N) <sum_i sigma^z_i>`` (zero at ``h = 0`` by symmetry)."""
        N = self.cluster.n_sites
        mz = self.hamiltonian.weighted_sum_z(np.full(N, 1.0 / N))
        return float(np.dot(self._psi2(), mz))

    def transverse_magnetization(self) -> float:
        """``m_x = (1/N) <sum_i sigma^x_i>``, finite-cluster analogue of the transverse magnetisation m_x."""
        psi = self.ground_state().ground_state
        return self.hamiltonian.expectation_transverse(psi) / self.cluster.n_sites

    def structure_factor(self, k: ArrayLike, *, staggered: bool = False) -> float:
        """``S(k) = (1/N) <|sum_i w_i e^{i k . r_i} sigma^z_i|^2>``.

        With ``staggered=True`` the weights ``w_i = epsilon_i`` are included, so
        that ``S_staggered(0) = N <m_s^2>`` is the Néel peak.
        """
        N = self.cluster.n_sites
        r = self.cluster.positions()
        phases = np.exp(1j * (r @ np.asarray(k, dtype=float)))
        if staggered:
            phases = phases * self.cluster.staggered_sign()
        amplitude = self.hamiltonian.weighted_sum_z_complex(phases.astype(np.complex128))
        return float(np.dot(self._psi2(), np.abs(amplitude) ** 2)) / N

    def fidelity_susceptibility(self, delta: float = 1e-3) -> float:
        """``chi_F = (2/N) [1 - |<0(Omega - d/2)|0(Omega + d/2)>|] / d^2``.

        Two extra diagonalisations are performed at ``Omega -+ delta/2``, both
        started from the current ground state.
        """
        if delta <= 0.0:
            raise ValueError("delta must be positive")
        base = self.ground_state()
        omega = self.parameters.Omega
        lo = max(omega - 0.5 * delta, 0.0)
        hi = lo + delta
        states = []
        for value in (lo, hi):
            ed = ExactDiagonalization(
                self.cluster, self.parameters.with_(Omega=value), n_eigen=1, tol=self.tol
            )
            states.append(ed.ground_state(v0=base.ground_state).ground_state)
        overlap = abs(float(np.dot(states[0], states[1])))
        return 2.0 * (1.0 - overlap) / (delta * delta) / self.cluster.n_sites

    def observables(self, *, fidelity_delta: float | None = None) -> dict[str, float]:
        """Every scalar observable in one mapping (used by the scans)."""
        result = self.ground_state()
        m2, m4 = self.staggered_moments()
        out = {
            "energy": result.energy,
            "energy_per_site": result.energy_per_site,
            "gap": result.gap,
            "gap_even": result.gap_even,
            "m_staggered_sq": m2,
            "m_staggered_rms": math.sqrt(m2),
            "binder": 1.0 - m4 / (3.0 * m2 * m2),
            "m_uniform": self.uniform_magnetization(),
            "m_transverse": self.transverse_magnetization(),
            "structure_factor_neel": self.cluster.n_sites * m2,
        }
        if fidelity_delta is not None:
            out["fidelity_susceptibility"] = self.fidelity_susceptibility(fidelity_delta)
        return out


# ---------------------------------------------------------------------------
# Scans
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EDScan:
    """Ground-state observables of one cluster along a sweep in ``Omega``."""

    cluster: HoneycombCluster
    J: float
    h: float
    Omega: NDArray[np.float64]
    energy_per_site: NDArray[np.float64]
    gap: NDArray[np.float64]
    gap_even: NDArray[np.float64]
    m_staggered_rms: NDArray[np.float64]
    m_staggered_sq: NDArray[np.float64]
    binder: NDArray[np.float64]
    m_uniform: NDArray[np.float64]
    m_transverse: NDArray[np.float64]
    fidelity_susceptibility: NDArray[np.float64]
    converged: NDArray[np.bool_]
    wall_time_s: NDArray[np.float64]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def omega_over_J(self) -> NDArray[np.float64]:
        return self.Omega / self.J

    @property
    def n_sites(self) -> int:
        return self.cluster.n_sites

    def fidelity_peak(self) -> float:
        """``Omega`` at the maximum of ``chi_F`` (``nan`` if it was not computed)."""
        if not np.isfinite(self.fidelity_susceptibility).any():
            return math.nan
        return float(self.Omega[int(np.nanargmax(self.fidelity_susceptibility))])

    def columns(self) -> dict[str, NDArray[Any]]:
        return {
            "Omega": self.Omega,
            "Omega_over_J": self.omega_over_J,
            "energy_per_site": self.energy_per_site,
            "gap": self.gap,
            "gap_even": self.gap_even,
            "m_staggered_rms": self.m_staggered_rms,
            "m_staggered_sq": self.m_staggered_sq,
            "binder": self.binder,
            "m_uniform": self.m_uniform,
            "m_transverse": self.m_transverse,
            "fidelity_susceptibility": self.fidelity_susceptibility,
            "converged": self.converged,
            "wall_time_s": self.wall_time_s,
        }

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(self.columns())


def scan_transverse_field_ed(
    cluster: HoneycombCluster,
    *,
    J: float = 1.0,
    h: float = 0.0,
    omega_values: Iterable[float] | None = None,
    omega_min: float = 0.0,
    omega_max: float | None = None,
    points: int = 31,
    tol: float = 1e-10,
    fidelity_delta: float | None = 1e-3,
    progress: bool = False,
) -> EDScan:
    """Sweep ``Omega`` on one cluster and collect the ground-state observables.

    Parameters
    ----------
    omega_values:
        Explicit values; otherwise ``points`` values between ``omega_min`` and
        ``omega_max`` (default ``1.5 z J``).
    fidelity_delta:
        Step for the fidelity susceptibility (``None`` skips it; it costs two
        extra diagonalisations per point).
    """
    if omega_values is None:
        if omega_max is None:
            omega_max = 1.5 * HONEYCOMB_COORDINATION_NUMBER * J
        omegas = np.linspace(omega_min, omega_max, points)
    else:
        omegas = np.asarray(list(omega_values), dtype=float)
    if omegas.size == 0:
        raise ValueError("the Omega sweep is empty")

    keys = (
        "energy_per_site",
        "gap",
        "gap_even",
        "m_staggered_rms",
        "m_staggered_sq",
        "binder",
        "m_uniform",
        "m_transverse",
        "fidelity_susceptibility",
    )
    data: dict[str, list[float]] = {key: [] for key in keys}
    converged: list[bool] = []
    times: list[float] = []
    v0: NDArray[np.float64] | None = None
    for index, omega in enumerate(omegas):
        ed = ExactDiagonalization(cluster, ModelParameters(J=J, h=h, Omega=float(omega)), tol=tol)
        result = ed.ground_state(v0=v0)
        v0 = result.ground_state
        obs = ed.observables(fidelity_delta=fidelity_delta)
        for key in keys:
            data[key].append(obs.get(key, math.nan))
        converged.append(result.converged)
        times.append(result.wall_time_s)
        if progress:
            print(
                f"[{cluster.label()}] {index + 1:>3}/{omegas.size}  Omega/J = {omega / J:7.4f}  "
                f"e0 = {obs['energy_per_site']:+.8f}  gap = {obs['gap']:.6f}  "
                f"m_s(rms) = {obs['m_staggered_rms']:.6f}  ({result.wall_time_s:.1f} s)",
                flush=True,
            )

    return EDScan(
        cluster=cluster,
        J=J,
        h=h,
        Omega=omegas,
        energy_per_site=np.asarray(data["energy_per_site"]),
        gap=np.asarray(data["gap"]),
        gap_even=np.asarray(data["gap_even"]),
        m_staggered_rms=np.asarray(data["m_staggered_rms"]),
        m_staggered_sq=np.asarray(data["m_staggered_sq"]),
        binder=np.asarray(data["binder"]),
        m_uniform=np.asarray(data["m_uniform"]),
        m_transverse=np.asarray(data["m_transverse"]),
        fidelity_susceptibility=np.asarray(data["fidelity_susceptibility"]),
        converged=np.asarray(converged, dtype=bool),
        wall_time_s=np.asarray(times),
        metadata={
            "method": "Lanczos (scipy eigsh, which='SA') on a matrix-free operator",
            "tol": tol,
            "fidelity_delta": fidelity_delta,
            "n_eigen": 2,
            **{f"cluster_{k}": v for k, v in cluster.as_dict().items()},
            "equations": (
                "the model Hamiltonian diagonalised exactly; observables compared with "
                "the saddle-point benchmarks (m_s, m_x and the Gaussian gap)"
            ),
        },
    )


def load_ed_scan(path: "str | Path") -> EDScan:
    """Rebuild an :class:`EDScan` from a JSON table written by the CLI or ``scripts/plot_ed.py``.

    Expensive clusters (``N = 24`` takes about an hour) are computed once and
    re-plotted from disk through this function.
    """
    import json
    from pathlib import Path as _Path

    payload = json.loads(_Path(path).read_text(encoding="utf-8"))
    meta, data = payload["metadata"], payload["data"]
    cluster = HoneycombCluster(
        int(meta["cluster_n1"]), int(meta["cluster_n2"]), float(meta.get("cluster_lattice_constant", 1.0))
    )

    def column(name: str, default: float = math.nan) -> NDArray[np.float64]:
        values = data.get(name)
        if values is None:
            return np.full(len(data["Omega"]), default, dtype=float)
        return np.asarray([math.nan if v is None else v for v in values], dtype=float)

    return EDScan(
        cluster=cluster,
        J=float(meta["J"]),
        h=float(meta["h"]),
        Omega=column("Omega"),
        energy_per_site=column("energy_per_site"),
        gap=column("gap"),
        gap_even=column("gap_even"),
        m_staggered_rms=column("m_staggered_rms"),
        m_staggered_sq=column("m_staggered_sq"),
        binder=column("binder"),
        m_uniform=column("m_uniform"),
        m_transverse=column("m_transverse"),
        fidelity_susceptibility=column("fidelity_susceptibility"),
        converged=np.asarray(data.get("converged", [True] * len(data["Omega"])), dtype=bool),
        wall_time_s=column("wall_time_s", 0.0),
        metadata={k: v for k, v in meta.items() if k not in ("created_utc", "qih_version", "n_rows")},
    )
