"""Quantum Monte Carlo of the model Hamiltonian at ``h = 0`` on periodic honeycomb clusters.

A run (:func:`run_qmc`) simulates the Suzuki–Trotter image of
:class:`qih.ed.HoneycombCluster` (same geometry as the Exact Diagonalization,
so both methods can be compared on identical clusters) with Wolff cluster
updates and returns :class:`QMCResult` with means, autocorrelation-corrected
errors and ``tau_int``.  A sweep in ``Omega`` (:func:`scan_transverse_field_qmc`)
collects :class:`QMCScan`, optionally with one process per field value.

Observables (``m`` is the uniform magnetization of the rotated model, i.e. the
Néel order parameter ``m_s``):

``m_abs, m2, m4``
    moments of the *imaginary-time averaged* ``m = (1/M) sum_tau m_tau``;
    ``binder = 1 - m4 / (3 m2^2)`` from these is the standard crossing
    estimator of ``Omega_c``.
``m2_equal_time, m4_equal_time, binder_equal_time``
    slice-averaged moments of ``m_tau``: the thermal expectation values of
    ``m_s^2`` and ``m_s^4`` of the model Hamiltonian, directly comparable with ``qih.ed``.
``susceptibility``
    ``beta N (m2 - m_abs^2)``, the static Néel susceptibility.
``energy_zz, m_transverse, energy``
    ``+J <sigma^z sigma^z>`` per site, ``<sigma^x>`` and the energy per site of
    the model Hamiltonian; see :mod:`.trotter` for the estimators.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from numpy.typing import NDArray

from ..ed.cluster import HoneycombCluster
from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER
from .statistics import binning_analysis, jackknife
from .trotter import TrotterCouplings, trotter_couplings

__all__ = [
    "OBSERVABLES",
    "QMCResult",
    "QMCScan",
    "load_qmc_scan",
    "run_qmc",
    "scan_transverse_field_qmc",
    "space_neighbor_table",
]

#: Observables reported by :func:`run_qmc`, in column order.
OBSERVABLES: tuple[str, ...] = (
    "m_abs",
    "m2",
    "m4",
    "binder",
    "m2_equal_time",
    "m4_equal_time",
    "binder_equal_time",
    "susceptibility",
    "energy_zz",
    "m_transverse",
    "energy",
)


def space_neighbor_table(cluster: HoneycombCluster) -> NDArray[np.int64]:
    """``(N, 3)`` table of same-slice neighbours built from the cluster bonds."""
    n = cluster.n_sites
    lists: list[list[int]] = [[] for _ in range(n)]
    for a, b in cluster.bonds.tolist():
        lists[a].append(b)
        lists[b].append(a)
    degrees = {len(lst) for lst in lists}
    if degrees != {HONEYCOMB_COORDINATION_NUMBER}:
        raise ValueError(f"every site must have 3 neighbours, found degrees {sorted(degrees)}")
    return np.asarray(lists, dtype=np.int64)


def _binder(m2: float, m4: float) -> float:
    return 1.0 - m4 / (3.0 * m2 * m2) if m2 > 0.0 else math.nan


@dataclass(frozen=True)
class QMCResult:
    """Means and errors of one QMC run (see the module docstring for the keys)."""

    cluster: HoneycombCluster
    couplings: TrotterCouplings
    n_thermalization: int
    n_measurements: int
    seed: int
    values: dict[str, float]
    errors: dict[str, float]
    tau_int: dict[str, float]
    bin_size: int
    cluster_size_mean: float
    clusters_per_sweep: float
    wall_time_s: float
    samples: NDArray[np.float64] | None = field(default=None, repr=False, compare=False)

    # convenience accessors ---------------------------------------------------
    @property
    def J(self) -> float:
        return self.couplings.J

    @property
    def Omega(self) -> float:
        return self.couplings.Omega

    @property
    def beta(self) -> float:
        return self.couplings.beta

    @property
    def n_slices(self) -> int:
        return self.couplings.n_slices

    @property
    def delta_tau(self) -> float:
        return self.couplings.delta_tau

    @property
    def n_sites(self) -> int:
        return self.cluster.n_sites

    def __getitem__(self, key: str) -> tuple[float, float]:
        return self.values[key], self.errors[key]

    @property
    def m_staggered_rms(self) -> float:
        """``sqrt(<m_s^2>)`` from the equal-time moment (comparable with ``qih.ed``)."""
        return math.sqrt(max(self.values["m2_equal_time"], 0.0))

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            **{f"cluster_{k}": v for k, v in self.cluster.as_dict().items()},
            **self.couplings.as_dict(),
            "n_thermalization": self.n_thermalization,
            "n_measurements": self.n_measurements,
            "seed": self.seed,
            "bin_size": self.bin_size,
            "cluster_size_mean": self.cluster_size_mean,
            "clusters_per_sweep": self.clusters_per_sweep,
            "wall_time_s": self.wall_time_s,
        }
        for key in OBSERVABLES:
            out[key] = self.values[key]
            out[f"{key}_err"] = self.errors[key]
        out["tau_int_m2"] = self.tau_int["m2"]
        out["tau_int_energy"] = self.tau_int["energy"]
        return out

    def summary(self) -> str:
        lines = [
            f"cluster {self.cluster.label()}, Omega/J = {self.Omega / self.J:g}, beta J = {self.beta * self.J:g}, "
            f"M = {self.n_slices}, delta_tau = {self.delta_tau:.4g}",
            f"{self.n_thermalization} thermalization + {self.n_measurements} measurement sweeps, "
            f"<cluster size> = {self.cluster_size_mean:.1f} spins, {self.clusters_per_sweep:.1f} clusters/sweep, "
            f"{self.wall_time_s:.1f} s",
        ]
        for key in OBSERVABLES:
            lines.append(f"{key:>20} = {self.values[key]: .6f} +- {self.errors[key]:.6f}"
                         f"   (tau_int {self.tau_int[key]:.2f})")
        return "\n".join(lines)


def _analyse(
    samples: NDArray[np.float64], couplings: TrotterCouplings, n_sites: int, *, min_bins: int
) -> tuple[dict[str, float], dict[str, float], dict[str, float], int]:
    """Means, errors and ``tau_int`` of every observable from the raw samples."""
    M = couplings.n_slices
    NM = n_sites * M
    m_avg, m2_eq, m4_eq, s_space, s_time = (samples[:, k] for k in range(5))
    m_abs = np.abs(m_avg)
    m2 = m_avg**2
    m4 = m_avg**4
    e_zz = -couplings.J * s_space / NM
    if couplings.Omega == 0.0:
        m_x = np.zeros_like(s_time)
    else:
        m_x = couplings.transverse_offset - couplings.transverse_slope * s_time / NM
    energy = e_zz - couplings.Omega * m_x

    series = {
        "m_abs": m_abs,
        "m2": m2,
        "m4": m4,
        "m2_equal_time": m2_eq,
        "m4_equal_time": m4_eq,
        "energy_zz": e_zz,
        "m_transverse": m_x,
        "energy": energy,
    }
    values: dict[str, float] = {}
    errors: dict[str, float] = {}
    taus: dict[str, float] = {}
    bin_size = 1
    for key, arr in series.items():
        res = binning_analysis(arr, min_bins=min_bins)
        values[key], errors[key], taus[key] = res.mean, res.error, res.tau_int
        bin_size = max(bin_size, res.bin_size)

    beta_n = couplings.beta * n_sites
    derived: dict[str, tuple[Callable[..., float], tuple[NDArray[np.float64], ...], str]] = {
        "binder": (_binder, (m2, m4), "m2"),
        "binder_equal_time": (_binder, (m2_eq, m4_eq), "m2_equal_time"),
        "susceptibility": (lambda a, b: beta_n * (a - b * b), (m2, m_abs), "m2"),
    }
    for key, (func, cols, tau_key) in derived.items():
        try:
            values[key], errors[key] = jackknife(func, cols, bin_size=bin_size)
        except ValueError:
            values[key], errors[key] = func(*[float(c.mean()) for c in cols]), math.nan
        taus[key] = taus[tau_key]
    ordered = {k: values[k] for k in OBSERVABLES}
    return ordered, {k: errors[k] for k in OBSERVABLES}, {k: taus[k] for k in OBSERVABLES}, bin_size


def run_qmc(
    cluster: HoneycombCluster,
    *,
    J: float = 1.0,
    Omega: float = 1.0,
    beta: float = 10.0,
    delta_tau: float | None = None,
    n_slices: int | None = None,
    n_thermalization: int = 1000,
    n_measurements: int = 10000,
    seed: int = 1,
    min_bins: int = 32,
    keep_samples: bool = False,
) -> QMCResult:
    """Wolff QMC of the model Hamiltonian at ``h = 0`` on ``cluster``; see the module docstring.

    ``beta`` is the inverse temperature (``1/k_B T`` with ``k_B = 1``); ground
    state properties need ``beta`` well above ``1/gap``, and finite-size
    scaling at the critical point uses ``beta proportional to L`` (``z = 1``).
    Give ``delta_tau`` (default ``0.1``) or ``n_slices``; ``n_slices = 1`` is the
    classical honeycomb Ising model at ``K = beta J``.
    """
    from .kernels import simulate

    if delta_tau is None and n_slices is None:
        delta_tau = 0.1

    if n_thermalization < 0 or n_measurements < 2:
        raise ValueError("need n_thermalization >= 0 and n_measurements >= 2")
    couplings = trotter_couplings(J, Omega, beta, delta_tau=delta_tau, n_slices=n_slices)
    n_sites = cluster.n_sites
    neighbors = space_neighbor_table(cluster)
    bonds = np.ascontiguousarray(cluster.bonds, dtype=np.int64)
    spins = np.ones(n_sites * couplings.n_slices, dtype=np.int8)
    started = time.perf_counter()
    samples, flipped, clusters, clusters_per_sweep = simulate(
        spins, neighbors, bonds, n_sites, couplings.n_slices,
        couplings.p_space, couplings.p_time, int(n_thermalization), int(n_measurements), int(seed),
    )
    wall = time.perf_counter() - started
    values, errors, taus, bin_size = _analyse(samples, couplings, n_sites, min_bins=min_bins)
    return QMCResult(
        cluster=cluster,
        couplings=couplings,
        n_thermalization=int(n_thermalization),
        n_measurements=int(n_measurements),
        seed=int(seed),
        values=values,
        errors=errors,
        tau_int=taus,
        bin_size=bin_size,
        cluster_size_mean=flipped / max(clusters, 1),
        clusters_per_sweep=float(clusters_per_sweep),
        wall_time_s=wall,
        samples=samples if keep_samples else None,
    )


# ---------------------------------------------------------------------------
# Scans in Omega
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QMCScan:
    """QMC observables of one cluster along a sweep in ``Omega`` at fixed ``beta``."""

    cluster: HoneycombCluster
    J: float
    beta: float
    Omega: NDArray[np.float64]
    n_slices: NDArray[np.int64]
    values: dict[str, NDArray[np.float64]]
    errors: dict[str, NDArray[np.float64]]
    tau_int_m2: NDArray[np.float64]
    cluster_size_mean: NDArray[np.float64]
    wall_time_s: NDArray[np.float64]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def omega_over_J(self) -> NDArray[np.float64]:
        return self.Omega / self.J

    @property
    def n_sites(self) -> int:
        return self.cluster.n_sites

    @property
    def linear_size(self) -> int:
        """``L = max(n1, n2)`` used for ``beta = c L``."""
        return max(self.cluster.n1, self.cluster.n2)

    @property
    def delta_tau(self) -> NDArray[np.float64]:
        return self.beta / self.n_slices

    @property
    def m_staggered_rms(self) -> NDArray[np.float64]:
        return np.sqrt(np.maximum(self.values["m2_equal_time"], 0.0))

    @property
    def m_staggered_rms_err(self) -> NDArray[np.float64]:
        rms = self.m_staggered_rms
        return np.where(rms > 0.0, 0.5 * self.errors["m2_equal_time"] / np.maximum(rms, 1e-300), math.nan)

    def __getitem__(self, key: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self.values[key], self.errors[key]

    def columns(self) -> dict[str, NDArray[Any]]:
        out: dict[str, NDArray[Any]] = {
            "Omega": self.Omega,
            "Omega_over_J": self.omega_over_J,
            "beta": np.full_like(self.Omega, self.beta),
            "n_slices": self.n_slices,
            "delta_tau": self.delta_tau,
        }
        for key in OBSERVABLES:
            out[key] = self.values[key]
            out[f"{key}_err"] = self.errors[key]
        out["m_staggered_rms"] = self.m_staggered_rms
        out["m_staggered_rms_err"] = self.m_staggered_rms_err
        out["tau_int_m2"] = self.tau_int_m2
        out["cluster_size_mean"] = self.cluster_size_mean
        out["wall_time_s"] = self.wall_time_s
        return out

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(self.columns())


def _run_point(task: dict[str, Any]) -> QMCResult:
    cluster = HoneycombCluster(task["n1"], task["n2"])
    return run_qmc(
        cluster,
        J=task["J"],
        Omega=task["Omega"],
        beta=task["beta"],
        delta_tau=task["delta_tau"],
        n_slices=task["n_slices"],
        n_thermalization=task["n_thermalization"],
        n_measurements=task["n_measurements"],
        seed=task["seed"],
        min_bins=task["min_bins"],
    )


def scan_transverse_field_qmc(
    cluster: HoneycombCluster,
    *,
    J: float = 1.0,
    omega_values: Iterable[float] | None = None,
    omega_min: float = 0.0,
    omega_max: float | None = None,
    points: int = 21,
    beta: float = 10.0,
    delta_tau: float | None = None,
    n_slices: int | None = None,
    n_thermalization: int = 1000,
    n_measurements: int = 10000,
    seed: int = 1,
    min_bins: int = 32,
    workers: int | None = 1,
    progress: bool = False,
) -> QMCScan:
    """Sweep ``Omega`` on one cluster at fixed ``beta``; one process per point if ``workers > 1``.

    Point ``k`` uses the seed ``seed + k`` so that the runs are independent and
    reproducible.  ``workers=None`` uses every available core.
    """
    if omega_values is None:
        if omega_max is None:
            omega_max = 1.5 * HONEYCOMB_COORDINATION_NUMBER * J
        omegas = np.linspace(omega_min, omega_max, points)
    else:
        omegas = np.asarray(list(omega_values), dtype=float)
    if omegas.size == 0:
        raise ValueError("no Omega values to scan")
    if delta_tau is None and n_slices is None:
        delta_tau = 0.1
    tasks = [
        {
            "n1": cluster.n1, "n2": cluster.n2, "J": J, "Omega": float(w), "beta": beta,
            "delta_tau": delta_tau, "n_slices": n_slices, "n_thermalization": n_thermalization,
            "n_measurements": n_measurements, "seed": seed + k, "min_bins": min_bins,
        }
        for k, w in enumerate(omegas)
    ]
    if workers is None:
        workers = os.cpu_count() or 1
    results: list[QMCResult] = []
    if workers > 1 and len(tasks) > 1:
        # Compile the kernels once in the parent so forked workers inherit them.
        from .kernels import simulate  # noqa: F401

        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for k, res in enumerate(pool.map(_run_point, tasks)):
                results.append(res)
                if progress:
                    print(f"  Omega/J = {res.Omega / J:7.4f}  m2_eq = {res.values['m2_equal_time']:.4f}"
                          f" +- {res.errors['m2_equal_time']:.4f}  U = {res.values['binder']:.4f}"
                          f"  ({res.wall_time_s:.1f} s)", flush=True)
    else:
        for task in tasks:
            res = _run_point(task)
            results.append(res)
            if progress:
                print(f"  Omega/J = {res.Omega / J:7.4f}  m2_eq = {res.values['m2_equal_time']:.4f}"
                      f" +- {res.errors['m2_equal_time']:.4f}  U = {res.values['binder']:.4f}"
                      f"  ({res.wall_time_s:.1f} s)", flush=True)

    values = {key: np.array([r.values[key] for r in results]) for key in OBSERVABLES}
    errors = {key: np.array([r.errors[key] for r in results]) for key in OBSERVABLES}
    return QMCScan(
        cluster=cluster,
        J=J,
        beta=beta,
        Omega=omegas,
        n_slices=np.array([r.n_slices for r in results], dtype=np.int64),
        values=values,
        errors=errors,
        tau_int_m2=np.array([r.tau_int["m2"] for r in results]),
        cluster_size_mean=np.array([r.cluster_size_mean for r in results]),
        wall_time_s=np.array([r.wall_time_s for r in results]),
        metadata={
            **{f"cluster_{k}": v for k, v in cluster.as_dict().items()},
            "h": 0.0,
            "beta": beta,
            "delta_tau_requested": delta_tau,
            "n_thermalization": n_thermalization,
            "n_measurements": n_measurements,
            "seed": seed,
            "min_bins": min_bins,
            "algorithm": "Suzuki-Trotter + Wolff clusters (sublattice-rotated ferromagnet)",
            "equations": ["model Hamiltonian at h = 0", "staggered magnetisation m_s"],
        },
    )


def load_qmc_scan(path: "str | Path") -> QMCScan:
    """Rebuild a :class:`QMCScan` from a JSON table written by the CLI or ``scripts/plot_qmc.py``."""
    import json

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    meta, data = payload["metadata"], payload["data"]
    cluster = HoneycombCluster(
        int(meta["cluster_n1"]), int(meta["cluster_n2"]), float(meta.get("cluster_lattice_constant", 1.0))
    )
    n = len(data["Omega"])

    def column(name: str, default: float = math.nan) -> NDArray[np.float64]:
        vals = data.get(name)
        if vals is None:
            return np.full(n, default, dtype=float)
        return np.asarray([math.nan if v is None else v for v in vals], dtype=float)

    return QMCScan(
        cluster=cluster,
        J=float(meta["J"]),
        beta=float(meta["beta"]),
        Omega=column("Omega"),
        n_slices=np.asarray(data["n_slices"], dtype=np.int64),
        values={key: column(key) for key in OBSERVABLES},
        errors={key: column(f"{key}_err") for key in OBSERVABLES},
        tau_int_m2=column("tau_int_m2"),
        cluster_size_mean=column("cluster_size_mean"),
        wall_time_s=column("wall_time_s", 0.0),
        metadata={k: v for k, v in meta.items() if k not in ("created_utc", "qih_version", "n_rows")},
    )
