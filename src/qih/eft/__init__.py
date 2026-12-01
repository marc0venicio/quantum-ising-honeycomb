"""One-site-cluster effective-field theory (EFT) of the same Hamiltonian.

Ground state: Neto and de Sousa, Phys. Lett. A 330, 322 (2004), Eqs. (9)-(16).
Finite temperature: Neto *et al.*, Physica B 742, 419323 (2026), Appendices A-B.

Provided as the comparison theory for the coherent-state path-integral
(CSPI) results of the rest of the package; it shares the Pauli-matrix
convention, ``z = 3`` and the energy unit ``J``.
"""

from .differential_operator import OperatorExpansion, operator_expansion, shift_weights
from .finite_temperature import (
    EFTState,
    EFTThermoCurves,
    critical_temperature,
    eft_coefficients_t,
    internal_energy,
    one_site_function,
    solve_magnetizations,
    thermodynamic_curves_eft,
    transverse_one_site_function,
)
from .ground_state import (
    EFTGroundState,
    EFTPhaseBoundary,
    critical_longitudinal_field,
    critical_transverse_field_eft,
    eft_coefficients,
    ground_state_magnetizations,
    newton_pair,
    one_site_function_t0,
    phase_boundary,
    symmetric_fixed_point,
    x0,
    x1,
)

__all__ = [
    "EFTGroundState",
    "EFTPhaseBoundary",
    "EFTState",
    "EFTThermoCurves",
    "critical_temperature",
    "eft_coefficients_t",
    "internal_energy",
    "one_site_function",
    "solve_magnetizations",
    "thermodynamic_curves_eft",
    "transverse_one_site_function",
    "OperatorExpansion",
    "critical_longitudinal_field",
    "critical_transverse_field_eft",
    "eft_coefficients",
    "ground_state_magnetizations",
    "newton_pair",
    "one_site_function_t0",
    "operator_expansion",
    "phase_boundary",
    "shift_weights",
    "symmetric_fixed_point",
    "x0",
    "x1",
]
