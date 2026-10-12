"""Visualization layer.

These functions only *consume* result objects produced by the scientific
modules; no physics is computed here (PRD Sec. 11.4).
"""

from .dispersion import (
    plot_bands,
    plot_brillouin_zone,
    plot_gap_vs_field,
    plot_structure_factor_map,
)
from .phase_diagram import (
    plot_angles,
    plot_honeycomb_lattice,
    plot_instability_line,
    plot_phase_transition_summary,
    plot_staggered_magnetization,
    plot_uniform_magnetization,
)
from .style import mark_critical_field, new_axes, scientific_style
from .thermodynamics import (
    plot_entropy,
    plot_field_scan,
    plot_free_energy,
    plot_specific_heat,
    plot_temperature_summary,
)

__all__ = [
    "mark_critical_field",
    "new_axes",
    "plot_angles",
    "plot_bands",
    "plot_brillouin_zone",
    "plot_entropy",
    "plot_field_scan",
    "plot_free_energy",
    "plot_gap_vs_field",
    "plot_honeycomb_lattice",
    "plot_instability_line",
    "plot_phase_transition_summary",
    "plot_specific_heat",
    "plot_staggered_magnetization",
    "plot_structure_factor_map",
    "plot_temperature_summary",
    "plot_uniform_magnetization",
    "scientific_style",
]
