"""Quantum Monte Carlo (Suzuki–Trotter + Wolff) of the model Hamiltonian at ``h = 0``.

Added after ``qih.ed`` as the second controlled numerical method of the
framework (decision of 2026-10-25).  See ``README.md`` in this directory.
"""

from __future__ import annotations

from ..ed.cluster import HoneycombCluster
from .analysis import binder_crossing, extrapolate_trotter
from .validation import ThermalReference, exact_thermal_reference
from .simulation import (
    OBSERVABLES,
    QMCResult,
    QMCScan,
    load_qmc_scan,
    run_qmc,
    scan_transverse_field_qmc,
    space_neighbor_table,
)
from .statistics import BinningResult, bin_series, binning_analysis, jackknife
from .trotter import TrotterCouplings, temporal_coupling, trotter_couplings

__all__ = [
    "OBSERVABLES",
    "BinningResult",
    "HoneycombCluster",
    "QMCResult",
    "QMCScan",
    "ThermalReference",
    "TrotterCouplings",
    "bin_series",
    "exact_thermal_reference",
    "binder_crossing",
    "binning_analysis",
    "extrapolate_trotter",
    "jackknife",
    "load_qmc_scan",
    "run_qmc",
    "scan_transverse_field_qmc",
    "space_neighbor_table",
    "temporal_coupling",
    "trotter_couplings",
]
