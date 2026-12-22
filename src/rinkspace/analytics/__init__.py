"""Modular single-programme 3D figure skating kinematics analytics subpackage."""
from __future__ import annotations

from .common import (
    GRAVITY_M_S2,
    SCHEMA_VERSION,
    TIER_DEFINITIONS,
    _classify_flight,
    _exposure_events,
    _exposure_provenance,
    _interp_vec,
    _jump_element_titles,
    _metric,
    _neutral_jump_code,
    _neutral_single_jump_code,
    _nominal_jump_revolutions,
    _normalize_spin_code,
    _parse_isu_jump,
    _refine_flight_boundary_time,
    _round,
    _safe_corr,
    _single_jump_titles,
    _spin_titles,
    _tilt_resolved_phase,
    _turn_support,
    mounted_blade_axes,
)
from .footwork import FootworkResult, analyze_footwork
from .hops import detect_hops_and_leaps
from .jumps import analyze_jumps
from .kinematics import (
    ProgrammeKinematics,
    _detect_stationary_intervals,
    _evaluate_fk_mass,
    build_programme_kinematics,
)
from .skating_quality import (
    SkatingQualityResult,
    SupportEdgeworkState,
    compute_support_and_edgework,
    finalize_skating_quality,
)
from .spatial import (
    _compute_ice_coverage,
    _stadium_signed_distance,
    analyze_spatial_and_expression,
    build_pacing_and_overview,
    build_timeline,
)
from .spins import analyze_spins

__all__ = [
    "GRAVITY_M_S2",
    "SCHEMA_VERSION",
    "TIER_DEFINITIONS",
    "ProgrammeKinematics",
    "SupportEdgeworkState",
    "FootworkResult",
    "SkatingQualityResult",
    "mounted_blade_axes",
    "build_programme_kinematics",
    "compute_support_and_edgework",
    "analyze_footwork",
    "finalize_skating_quality",
    "analyze_jumps",
    "analyze_spins",
    "analyze_spatial_and_expression",
    "build_pacing_and_overview",
    "build_timeline",
]
