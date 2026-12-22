"""Single-programme 3D figure skating kinematics analytics & tiered report builder.

Thin orchestration facade over `rinkspace.analytics` submodules:
  - `analytics.common`: shared constants, ISU naming, contact utilities, exposure provenance
  - `analytics.kinematics`: clocks, FK/CoM/yaw, phase segmentation (`ProgrammeKinematics`)
  - `analytics.skating_quality`: 4-state foot support, decoupled edgework, crossovers, pushes
  - `analytics.footwork`: non-scored hops/choreo jumps, one-foot & foot-change turns, clusters
  - `analytics.jumps`: scored jumps, combinations, ballistic fits, T4 boundary probes
  - `analytics.spins`: spin holds, steady-core rocker centering, 10 Hz bullseye profiles
  - `analytics.spatial`: ice coverage, pacing/overview, 3D expression, 10 Hz timeline

Design principles:
  - Strictly single-programme: no cross-programme ranking or comparison logic.
  - Zero event/athlete hardcoding: all geometry, clock, and event inputs are
    read from data files or explicit arguments.
  - Explicit Tier 1..4 transparency: every metric carries a confidence tier,
    uncertainty/sensitivity bound, and structured methodology card.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

if not __package__:  # Direct execution of this file.
    _src_dir = str(Path(__file__).resolve().parent.parent)
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)

from rinkspace.analytics import (
    GRAVITY_M_S2,
    SCHEMA_VERSION,
    TIER_DEFINITIONS,
    _classify_flight,
    _compute_ice_coverage,
    _detect_stationary_intervals,
    _evaluate_fk_mass,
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
    _stadium_signed_distance,
    _tilt_resolved_phase,
    _turn_support,
    analyze_footwork,
    analyze_jumps,
    analyze_spatial_and_expression,
    analyze_spins,
    build_pacing_and_overview,
    build_programme_kinematics,
    build_timeline,
    compute_support_and_edgework,
    finalize_skating_quality,
    mounted_blade_axes,
)
from rinkspace.programme_spin import _analyze_spin_hold, _auto_segment_spin_holds, _resolve_spin_hold_posture
from rinkspace.public_results import validate_inputs


def build_programme_report(
    packet: dict[str, np.ndarray],
    events: dict[str, Any] | None = None,
    *,
    programme_id: str | None = None,
    parameter_sha256: str = "",
    camera_centers_m: np.ndarray | None = None,
    stream_drop_mask: np.ndarray | None = None,
    stream_drop_mult: np.ndarray | None = None,
    rink_geometry_m: dict[str, float] | None = None,
    judges_side_y_sign: int | None = None,
    timeline_hz: float = 10.0,
    exposure_camera=None,
    trajectory_out: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute a single-programme report, optionally exporting the exact integration samples.

    Rows follow motion time. The representative source PTS can be out of order
    across camera changes. Distances accrue only over pairs of active endpoints.
    """
    kin = build_programme_kinematics(
        packet,
        events,
        programme_id=programme_id,
        camera_centers_m=camera_centers_m,
        stream_drop_mask=stream_drop_mask,
        stream_drop_mult=stream_drop_mult,
        exposure_camera=exposure_camera,
        trajectory_out=trajectory_out,
    )
    rg = rink_geometry_m or {"length": 60.0, "width": 30.0, "corner_radius": 8.5}
    cov = _compute_ice_coverage(
        kin.com_sm[:, :2],
        kin.spd_xy,
        kin.active_mask,
        kin.dt_node,
        rink_len=float(rg["length"]),
        rink_wid=float(rg["width"]),
        corner_r=float(rg["corner_radius"]),
    )

    se = compute_support_and_edgework(kin)
    fw = analyze_footwork(kin, se)
    sq = finalize_skating_quality(kin, se, fw)
    jumps_out, jump_elements = analyze_jumps(kin, se, fw, sq)
    spins_out = analyze_spins(kin)
    spatial_expr, distal_r = analyze_spatial_and_expression(kin, se, judges_side_y_sign)
    overview, pacing_dist = build_pacing_and_overview(kin, fw, cov, rg)
    timeline = build_timeline(kin, se, distal_r, timeline_hz=timeline_hz)

    report = {
        "schema": SCHEMA_VERSION,
        "policy": {
            "single_programme_only": True,
            "accuracy_statement": "T1–T4 describe evidence and sensitivity, not calibrated probabilities.",
            "active_includes_flight": True,
            "cross_programme_comparison_allowed": False,
            "tier_definitions": TIER_DEFINITIONS,
        },
        "provenance": {
            "programme_id": kin.programme_id,
            "parameter_sha256": parameter_sha256,
            "source_sha256": str(packet["source_sha256"]) if "source_sha256" in packet else "",
            "camera_sha256": str(packet["camera_sha256"]) if "camera_sha256" in packet else "",
            "has_camera_los": kin.camera_centers_m is not None,
            "stream_drop_frames_count": int(kin.stream_drops.sum()),
            "clock_policy": "native_integer_pts",
            "suspect_step_end_pts": kin.pts[kin.stream_drops].tolist(),
            "inferred_extra_time_s_not_applied": round(float(kin.dt_pts @ (kin.drop_mult[1:] - 1)), 6),
            "lower_body_inferred_count": int(kin.lower_inferred.sum()),
            "identity_suspect_count": int(kin.suspect.sum()),
            "geometry_review_count": int(kin.review_mask.sum()),
            "roll_reference": "mounted_blade_plane" if se.runner_up is not None else "origin_chord",
            "non_glide_knee_samples": int(kin.slides.sum()),
            "airborne_samples": int(kin.flight_mask.sum()),
            "peak_sample_count": int(kin.peak_pool.sum()),
            "metric_scale_verified": False,
            "accuracy_accepted": False,
            "frames": kin.n,
            "native_fps": round(kin.native_fps, 2),
            "time_base": [int(kin.tb[0]), int(kin.tb[1])],
            "source_pts_range": [int(kin.pts[0]), int(kin.pts[-1])],
            "source_seconds_range": [round(float(kin.t[0]), 3), round(float(kin.t[-1]), 3)],
            "duration_s": round(kin.total_dur_s, 2),
            "physical_kinematic_duration_s": round(kin.total_phys_dur_s, 2),
            "stature_barefoot_m": round(kin.stature, 4),
            "rink_geometry_m": {**rg, "ice_area_m2": cov["ice_area_m2"]},
        },
        "segmentation": {
            "total_duration_s": round(kin.total_dur_s, 2),
            "spin_duration_s": round(kin.spin_dur_s, 2),
            "stationary_duration_s": round(kin.stat_dur_s, 2),
            "active_skating_duration_s": round(
                round(kin.total_dur_s, 2) - round(kin.spin_dur_s, 2) - round(kin.stat_dur_s, 2), 2
            ),
            "spin_intervals": kin.spin_intervals,
            "stationary_intervals": kin.stat_intervals,
            "stationary_rule": {
                "v_max_m_s": 0.60,
                "min_duration_s": 0.50,
                "merge_gap_s": 0.50,
                "merge_max_disp_m": 0.35,
            },
        },
        "overview": overview,
        "pacing_and_distribution": pacing_dist,
        "jumps": jumps_out,
        "jump_elements": jump_elements,
        "spins": spins_out,
        "skating_quality": {
            "foot_support": sq.foot_support_metric,
            "edgework": sq.edgework_metric,
            "efficiency": sq.efficiency_metric,
            "footwork_and_turns": fw.footwork_metric,
        },
        "spatial_and_3d_expression": spatial_expr,
        "speed_series": {
            "m_s": np.round(kin.spd_xy, 6).tolist(),
            "valid": kin.speed_ok.tolist(),
            "valid_scope": "analytical_selection_only",
            "display": "continuous_all_exposures",
            "peak_pool": kin.peak_pool.tolist(),
            "filter_sigma_s": [0.08, 0.14],
            "suspect_step_padding_s": 0.32,
        },
        "timeline": timeline,
    }
    if kin.exposure_camera is not None:
        return _exposure_provenance(report, kin.exposure_camera, kin.camera_rows)
    return report


def _try_load_camera_info(
    camera_reg_path: Path | None,
    target_pts: np.ndarray,
    pelvis_world_m: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load calibrated camera centres (m) and camera-only multi-frame broadcast drop multipliers.

    Uses exact registered shot boundaries and background-calibrated camera rotation steps only
    (never circularly conditioning `dt` on reconstructed `pelvis_world_m` displacement).
    """
    _ = pelvis_world_m
    if camera_reg_path is None or not camera_reg_path.is_file():
        return None, None
    try:
        import sys

        repo_root = Path(__file__).resolve().parents[2]
        if (repo_root / "calibration").is_dir() and str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from calibration.program_tracking.body_tracking.programme_world_fit import calibration

        _, all_pts, shot_names, cam = calibration(camera_reg_path)
        scale = float(cam.info["metres_per_scene_unit"])
        idx = np.searchsorted(all_pts, target_pts)
        if np.any(idx >= len(all_pts)) or not np.array_equal(all_pts[idx], target_pts):
            return None, None
        if "centre" in cam.midpoint:
            centres = np.asarray(cam.midpoint["centre"], dtype=np.float64)[idx] * scale
        else:
            centres = np.asarray(cam.midpoint["values"], dtype=np.float64)[idx, 13:16] * scale

        shot_seq: np.ndarray | None = None
        for attr in ("shot_ids", "shots", "shot_names"):
            val = getattr(cam, attr, None)
            if val is not None and len(val) == len(all_pts):
                shot_seq = np.asarray(val)[idx]
                break
        if shot_seq is None:
            try:
                from calibration.program_tracking.body_tracking.programme_world_fit import read_binding

                _, b_pts, b_offsets, b_names = read_binding(camera_reg_path)
                if len(b_pts) == len(all_pts):
                    shot_seq = np.repeat(b_names, np.diff(b_offsets))[idx]
            except Exception:
                shot_seq = None

        cam_drop_mult: np.ndarray | None = None
        if "rotation" in cam.midpoint and "fx" in cam.midpoint and len(target_pts) >= 5:
            R = np.asarray(cam.midpoint["rotation"], dtype=np.float64)[idx]
            fx = np.asarray(cam.midpoint["fx"], dtype=np.float64)[idx]
            dR = np.einsum("nij,njk->nik", R[:-1].transpose(0, 2, 1), R[1:])
            ang_rad = np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
            pan_px = ang_rad * 0.5 * (fx[:-1] + fx[1:])
            dpts = np.diff(target_pts)
            dpts_med = int(np.median(dpts)) if len(dpts) else 256
            if shot_seq is not None:
                same_shot = (shot_seq[1:] == shot_seq[:-1]) & (dpts == dpts_med)
            else:
                dC = np.linalg.norm(np.diff(centres, axis=0), axis=-1)
                dfx = np.abs(np.diff(fx)) / np.maximum(np.minimum(fx[:-1], fx[1:]), 1.0)
                same_shot = (dC <= 0.25) & (np.degrees(ang_rad) <= 2.0) & (dfx <= 0.12) & (dpts == dpts_med)

            mult = np.ones(len(target_pts), dtype=np.int32)
            n_steps = len(pan_px)
            for k in range(n_steps):
                if not same_shot[k] or pan_px[k] < 11.0:
                    continue
                cut_adjacent = (k == 0) or (k == n_steps - 1) or (not same_shot[k - 1]) or (not same_shot[k + 1])
                nbr_c: list[float] = []
                for sgn in (-1, 1):
                    for step in (1, 2, 3, 4):
                        j = k + sgn * step
                        if 0 <= j < n_steps and same_shot[j]:
                            nbr_c.append(float(pan_px[j]))
                        else:
                            break
                if len(nbr_c) >= 3:
                    med_c = float(np.median(nbr_c))
                    ratio_c = pan_px[k] / max(med_c, 1e-6)
                    if med_c >= 3.5 and ratio_c >= 1.75 and (pan_px[k] - med_c) >= 6.0:
                        max_m = 2 if cut_adjacent else 4
                        mult[k + 1] = int(np.clip(np.round(ratio_c), 2, max_m))
            if np.any(mult > 1):
                cam_drop_mult = mult
        return centres, cam_drop_mult
    except Exception:
        return None, None


def _try_load_camera_centers(camera_reg_path: Path | None, target_pts: np.ndarray) -> np.ndarray | None:
    """Optionally load calibrated per-exposure camera centres (in metres) aligned to `target_pts`."""
    centres, _ = _try_load_camera_info(camera_reg_path, target_pts, pelvis_world_m=None)
    return centres


def _try_load_stream_drops(bundle_npz: Path | None, target_pts: np.ndarray) -> np.ndarray | None:
    """Optionally load suspect broadcast step mask aligned to `target_pts`."""
    if bundle_npz is None or not bundle_npz.is_file():
        return None
    try:
        with np.load(bundle_npz, allow_pickle=False) as zb:
            if "stream_drop_mask" not in zb.files or "pts" not in zb.files:
                return None
            b_pts = np.asarray(zb["pts"], dtype=np.int64)
            b_drops = np.asarray(zb["stream_drop_mask"], dtype=bool)
        idx = np.searchsorted(b_pts, target_pts)
        if np.any(idx >= len(b_pts)) or not np.array_equal(b_pts[idx], target_pts):
            return None
        return b_drops[idx]
    except Exception:
        return None


def compute_report_from_files(
    motion_npz: Path,
    *,
    events_json: Path | None = None,
    camera_reg_json: Path | None = None,
    bundle_npz: Path | None = None,
    programme_id: str | None = None,
    rink_geometry_m: dict[str, float] | None = None,
    judges_side_y_sign: int | None = None,
) -> dict[str, Any]:
    """Load motion packet & optional event/camera/bundle files and build the analysis report."""
    motion_npz = Path(motion_npz).resolve()
    param_hash = sha256(motion_npz.read_bytes()).hexdigest()
    with np.load(motion_npz, allow_pickle=False) as z:
        packet = {k: z[k] for k in z.files}
    event_bytes = Path(events_json).read_bytes() if events_json is not None else None
    events = json.loads(event_bytes) if event_bytes is not None else {}
    if not isinstance(events, dict):
        raise ValueError("Expected a JSON object for event annotations")
    if event_bytes is not None and "source_sha256" in packet and not events.get("source_sha256"):
        raise ValueError("Missing annotation source_sha256")
    if camera_reg_json is not None or bundle_npz is not None:
        validate_inputs(packet, events, programme_id)
    target_pts = packet["pts"]
    for supplied in (camera_reg_json, bundle_npz):
        if supplied is not None and not Path(supplied).is_file():
            raise FileNotFoundError(supplied)
    if camera_reg_json is not None and "camera_sha256" in packet:
        binding = json.loads(Path(camera_reg_json).read_text(encoding="utf-8-sig"))
        if binding.get("camera", {}).get("sha256") != str(packet["camera_sha256"]):
            raise ValueError("Camera registration does not match the motion packet")
    cam_centers, cam_drop_mult = _try_load_camera_info(camera_reg_json, target_pts)
    if camera_reg_json is not None and cam_centers is None:
        raise ValueError("Supplied camera is unreadable or does not cover the motion PTS")
    stream_drops = _try_load_stream_drops(bundle_npz, target_pts)
    if bundle_npz is not None and stream_drops is None:
        raise ValueError("Supplied source bundle has missing or unaligned timing flags")
    if bundle_npz is not None and Path(bundle_npz).is_file():
        with np.load(bundle_npz, allow_pickle=False) as data:
            if "boots_offscreen_mask" in data:
                idx = np.searchsorted(data["pts"], target_pts)
                if np.any(idx >= len(data["pts"])) or not np.array_equal(data["pts"][idx], target_pts):
                    raise ValueError("Visibility observations do not cover the motion PTS")
                packet["source_lower_body_inferred"] = np.logical_or(
                    packet.get("source_lower_body_inferred", False), data["boots_offscreen_mask"][idx]
                )
    if judges_side_y_sign is None and events.get("judges_side_y_sign") in (-1, 1):
        judges_side_y_sign = int(events["judges_side_y_sign"])
    report = build_programme_report(
        packet,
        events,
        programme_id=programme_id,
        parameter_sha256=param_hash,
        camera_centers_m=cam_centers,
        stream_drop_mask=stream_drops,
        stream_drop_mult=cam_drop_mult,
        rink_geometry_m=rink_geometry_m,
        judges_side_y_sign=judges_side_y_sign,
    )
    report["provenance"]["input_sha256"] = {
        key: sha256(Path(path).read_bytes()).hexdigest()
        for key, path in (("camera_registration", camera_reg_json), ("source_observations", bundle_npz))
        if path is not None
    }
    if event_bytes is not None:
        report["provenance"]["input_sha256"]["events"] = sha256(event_bytes).hexdigest()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate single-programme 3D skating analysis report JSON (and optional preview HTML)."
    )
    parser.add_argument("--motion", type=Path, required=True, help="Path to coupled_motion.npz / body_provisional_final*.npz")
    parser.add_argument("--events", type=Path, default=None, help="Optional body_events*.json")
    parser.add_argument("--camera-reg", type=Path, default=None, help="Optional camera registration JSON for spin LOS decomposition")
    parser.add_argument("--bundle", type=Path, default=None, help="Optional solver bundle NPZ (for stream_drop_mask physical clock)")
    parser.add_argument("--programme-id", type=str, default=None)
    parser.add_argument("--judges-side-y-sign", type=int, choices=[-1, 1], default=None, help="Event rink judges long-side Y sign (-1 or +1)")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-html", type=Path, default=None, help="Optional self-contained offline HTML preview")
    args = parser.parse_args(argv)
    if argv is None:
        import sys
        from rinkspace.experiment_runner import local_cli
        return local_cli("rinkspace.programme_analytics", sys.argv[1:], lambda: _generate(args))
    return _generate(args)


def _generate(args: argparse.Namespace) -> int:
    report = compute_report_from_files(
        args.motion,
        events_json=args.events,
        camera_reg_json=args.camera_reg,
        bundle_npz=args.bundle,
        programme_id=args.programme_id,
        judges_side_y_sign=args.judges_side_y_sign,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")

    if args.out_html is not None:
        from rinkspace.programme_report_html import render_report_html

        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(render_report_html(report), encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
