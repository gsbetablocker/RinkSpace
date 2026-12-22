"""Four-state foot support, decoupled edgework, crossovers, propulsion pushes, passive glide, and knee bend."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .common import GRAVITY_M_S2, _metric, _round, _safe_corr, mounted_blade_axes
from .kinematics import ProgrammeKinematics


@dataclass
class SupportEdgeworkState:
    """Four-state foot support and decoupled blade-roll / kinematic-lean signals."""

    flat_on: np.ndarray
    clear_off: np.ndarray
    sustained_both: np.ndarray
    clear_L: np.ndarray
    clear_R: np.ndarray
    unverified_2f: np.ndarray
    trans_support: np.ndarray
    ga_dt: float
    four_state_pct: dict[str, float]
    tri_pct: dict[str, float]
    sens_2f: dict[str, float]
    foot_support_tier: str
    one_foot_clear_total: float
    one_foot_upper_bound: float
    sust_2f_pct: float
    unver_2f_pct: float
    sup_foot_all: np.ndarray
    one_foot_any: np.ndarray
    longest_1f_info: dict[str, Any] | None

    # Blade axes & decoupled edgework signals
    b_fwd_3d: np.ndarray
    runner_up: np.ndarray | None
    b_fwd_xy: np.ndarray
    b_fwd_xy_u: np.ndarray
    v_xy_u: np.ndarray
    v_left: np.ndarray
    body_lean_deg: np.ndarray
    boot_lean_deg: np.ndarray
    dot_bv: np.ndarray
    slip_deg: np.ndarray
    moving_1f: np.ndarray
    m1_dt: float

    r_body: float
    r_boot: float
    mae_body: float
    mae_boot: float
    body_minus_boot_deg: float
    agree_pct: float
    agree_boot_pct: float
    in_plane_phys: dict[str, float] | None

    deep_gt20_pct: float
    deep_gt25_pct: float
    lean_p95: float
    boot_deep_gt20_pct: float
    boot_deep_gt25_pct: float
    boot_lean_p95: float
    body_deep_gt20_pct: float
    body_lean_p95: float
    skate_roll_tier: str
    has_3d_boot_roll: bool
    los_depth_degraded: np.ndarray
    los_unresolved_pct: float
    fused_lean: np.ndarray
    fwd_pct: float
    bwd_pct: float
    ccw_pct: float
    cw_pct: float
    flat_curve_pct: float
    edge_code: np.ndarray
    b_yaw: np.ndarray


@dataclass
class SkatingQualityResult:
    """Final skating quality metrics plus intermediate arrays needed by jump analysis."""

    foot_support_metric: dict[str, Any]
    edgework_metric: dict[str, Any]
    efficiency_metric: dict[str, Any]
    valid_cross: list[tuple[int, int, int, int]]
    debounced_foot_switches_t: list[float]
    knee_flex_L: np.ndarray
    knee_flex_R: np.ndarray


def compute_support_and_edgework(kin: ProgrammeKinematics) -> SupportEdgeworkState:
    """Compute flat-blade 4-state foot support and decoupled kinematic vs 3D geometric edgework."""
    n = kin.n
    t = kin.t
    t_prog = kin.t_prog
    t_phys = kin.t_phys
    dt_med = kin.dt_med
    dt_node = kin.dt_node
    be = kin.be
    O_sk = kin.O_sk
    com = kin.com
    com_sm = kin.com_sm
    vel_sm = kin.vel_sm
    acc_sm = kin.acc_sm
    spd_xy = kin.spd_xy
    spd_sm_xy = kin.spd_sm_xy
    lean_theory_deg = kin.lean_theory_deg
    z_low = kin.z_low
    z_mid = kin.z_mid
    z_hi = kin.z_hi
    blade_pitch_deg = kin.blade_pitch_deg
    glide_active = kin.glide_active
    st_hmm = kin.st_hmm
    ds_all = kin.ds_all
    packet = kin.packet

    flat_on = (z_low < 0.020) & (z_mid < 0.025) & (np.abs(blade_pitch_deg) < 10.0)
    clear_off = (z_low >= 0.035) | (z_mid >= 0.030) | (z_hi >= 0.045) | (np.abs(blade_pitch_deg) >= 12.0)

    sig_ft = max(0.05 / max(dt_med, 1e-6), 1.0)
    sig_cg = max(0.08 / max(dt_med, 1e-6), 1.0)
    bL_xy = gaussian_filter1d(be[:, 0, 1, :2], sigma=sig_ft, axis=0)
    bR_xy = gaussian_filter1d(be[:, 1, 1, :2], sigma=sig_ft, axis=0)
    vL_xy = np.gradient(bL_xy, t_phys, axis=0)
    vR_xy = np.gradient(bR_xy, t_phys, axis=0)
    om_hip_rad = gaussian_filter1d(np.gradient(kin.hip_yaw, t_phys), sigma=sig_ft)
    dr_lr = bL_xy - bR_xy
    v_rigid_diff = np.column_stack([-om_hip_rad * dr_lr[:, 1], om_hip_rad * dr_lr[:, 0]])
    v_nonrigid_sm = gaussian_filter1d(np.linalg.norm((vL_xy - vR_xy) - v_rigid_diff, axis=-1), sigma=sig_cg)

    p_zmp = com_sm[:, :2] - (np.clip(com_sm[:, 2], 0.45, 1.35)[:, None] / GRAVITY_M_S2) * np.clip(acc_sm[:, :2], -9.0, 9.0)
    d_zmp_L = np.linalg.norm(bL_xy - p_zmp, axis=-1)
    d_zmp_R = np.linalg.norm(bR_xy - p_zmp, axis=-1)
    zmp_ratio_sm = gaussian_filter1d(np.maximum(d_zmp_L, d_zmp_R) / np.maximum(np.minimum(d_zmp_L, d_zmp_R), 0.06), sigma=sig_cg)

    both_flat_raw = glide_active & flat_on[:, 0] & flat_on[:, 1]
    coglide_ok = both_flat_raw & (v_nonrigid_sm < 1.90) & (zmp_ratio_sm < 2.40)

    sustained_both = np.zeros(n, dtype=bool)
    db = np.diff(coglide_ok.astype(int), prepend=0, append=0)
    for s, e in zip(np.flatnonzero(db == 1), np.flatnonzero(db == -1) - 1):
        if float(t[e] - t[s]) >= 0.24:
            sustained_both[s : e + 1] = True

    clear_L = glide_active & (~sustained_both) & flat_on[:, 0] & clear_off[:, 1]
    clear_R = glide_active & (~sustained_both) & flat_on[:, 1] & clear_off[:, 0]
    unverified_2f = glide_active & (~sustained_both) & (~clear_L) & (~clear_R) & both_flat_raw & (~coglide_ok)
    trans_support = glide_active & (~sustained_both) & (~clear_L) & (~clear_R) & (~unverified_2f)

    ga_dt = float(dt_node[glide_active].sum())
    clear_L_pct = round(float(dt_node[clear_L].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    clear_R_pct = round(float(dt_node[clear_R].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    trans_pct = round(float(dt_node[trans_support].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    sust_2f_pct = round(float(dt_node[sustained_both].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    unver_2f_pct = round(float(dt_node[unverified_2f].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    four_state_pct = {
        "clear_one_foot_left": clear_L_pct,
        "clear_one_foot_right": clear_R_pct,
        "transition_low_free_foot": trans_pct,
        "unverified_near_ice_two_foot": unver_2f_pct,
        "sustained_two_foot": sust_2f_pct,
    }
    tri_pct = {
        "clear_one_foot_left": clear_L_pct,
        "clear_one_foot_right": clear_R_pct,
        "transition_low_free_foot": round(trans_pct + unver_2f_pct, 1),
        "sustained_two_foot": sust_2f_pct,
    }
    sens_2f = {
        f"{mm}mm": round(
            float(
                dt_node[
                    glide_active
                    & (z_mid[:, 0] < mm / 1000.0)
                    & (z_mid[:, 1] < mm / 1000.0)
                    & (np.abs(blade_pitch_deg[:, 0]) < 10.0)
                    & (np.abs(blade_pitch_deg[:, 1]) < 10.0)
                ].sum()
                / max(ga_dt, 1e-6)
                * 100.0
            ),
            1,
        )
        for mm in (10, 20, 40, 50)
    }
    foot_support_tier = "T2" if unver_2f_pct < 2 and trans_pct < 2 and not kin.leg_unknown.any() else "T3"
    one_foot_clear_total = round(clear_L_pct + clear_R_pct, 1)
    one_foot_upper_bound = round(min(100.0, clear_L_pct + clear_R_pct + unver_2f_pct), 1)

    sup_foot_geom = np.where(
        flat_on[:, 0] & (~flat_on[:, 1]),
        0,
        np.where(flat_on[:, 1] & (~flat_on[:, 0]), 1, np.where(z_mid[:, 1] < z_mid[:, 0], 1, 0)),
    )
    sup_foot_all = np.where(st_hmm == 2, 1, np.where(st_hmm == 1, 0, sup_foot_geom))
    one_foot_any = clear_L | clear_R
    sup_foot_all = np.where(clear_L, 0, np.where(clear_R, 1, sup_foot_all))
    longest_1f_m = 0.0
    longest_1f_info = None
    for f_id in (0, 1):
        fm = one_foot_any & (sup_foot_all == f_id)
        df = np.diff(fm.astype(int), prepend=0, append=0)
        for s, e in zip(np.flatnonzero(df == 1), np.flatnonzero(df == -1) - 1):
            dur = float(t[e] - t[s])
            dist = float(ds_all[s:e].sum())
            if dist > longest_1f_m:
                longest_1f_m = dist
                longest_1f_info = {
                    "foot": "left" if f_id == 0 else "right",
                    "frame_range": [int(s), int(e)],
                    "t_prog_range": [round(float(t_prog[s]), 2), round(float(t_prog[e]), 2)],
                    "duration_s": round(dur, 2),
                    "distance_m": round(dist, 1),
                    "mean_kmh": round(dist / max(dur, 1e-6) * 3.6, 1),
                }

    idx_n = np.arange(n)
    b_fwd_3d = be[:, :, 2, :] - be[:, :, 0, :]
    runner_up = None
    if "mounted_blade_world_basis" in packet:
        b_fwd_3d, runner_up = mounted_blade_axes(packet["mounted_blade_world_basis"])
        if runner_up.shape != (n, 2, 3):
            raise ValueError("Unknown mounted blade axes")
    b_fwd_xy = b_fwd_3d[:, :, :2]
    b_fwd_xy_u = b_fwd_xy / np.maximum(np.linalg.norm(b_fwd_xy, axis=-1, keepdims=True), 1e-6)
    v_xy_u = vel_sm[:, :2] / np.maximum(spd_sm_xy[:, None], 1e-6)
    v_left = np.column_stack([-v_xy_u[:, 1], v_xy_u[:, 0], np.zeros(n)])

    sup_b_mid = be[idx_n, sup_foot_all, 1]
    com_vec = com - sup_b_mid
    body_lean_deg = np.degrees(np.arctan2((com_vec * v_left).sum(-1), np.maximum(com_vec[:, 2], 0.1)))

    boot_up = O_sk[idx_n, sup_foot_all] - sup_b_mid if runner_up is None else runner_up[idx_n, sup_foot_all]
    boot_up_u = boot_up / np.maximum(np.linalg.norm(boot_up, axis=-1, keepdims=True), 1e-6)
    b_fwd_sup_3d = b_fwd_3d[idx_n, sup_foot_all]
    b_fwd_sup_3d_u = b_fwd_sup_3d / np.maximum(np.linalg.norm(b_fwd_sup_3d, axis=-1, keepdims=True), 1e-6)
    boot_perp = boot_up_u - (boot_up_u * b_fwd_sup_3d_u).sum(-1, keepdims=True) * b_fwd_sup_3d_u
    boot_perp /= np.maximum(np.linalg.norm(boot_perp, axis=-1, keepdims=True), 1e-6)
    boot_lean_deg = np.degrees(np.arctan2((boot_perp * v_left).sum(-1), np.maximum(boot_perp[:, 2], 0.05)))

    dot_bv = (b_fwd_xy_u[idx_n, sup_foot_all] * v_xy_u).sum(axis=-1)
    slip_deg = np.degrees(np.arccos(np.clip(np.abs(dot_bv), 0.0, 1.0)))

    moving_1f = one_foot_any & (spd_xy > 1.5) & kin.speed_ok
    clean_glide = moving_1f & (spd_xy > 2.5) & (slip_deg < 15.0)
    if clean_glide.sum() >= 30:
        r_body = _safe_corr(lean_theory_deg[clean_glide], body_lean_deg[clean_glide])
        r_boot = _safe_corr(lean_theory_deg[clean_glide], boot_lean_deg[clean_glide])
        mae_body = float(np.median(np.abs(lean_theory_deg[clean_glide] - body_lean_deg[clean_glide])))
        mae_boot = float(np.median(np.abs(lean_theory_deg[clean_glide] - boot_lean_deg[clean_glide])))
        body_minus_boot_deg = float(np.median(np.abs(body_lean_deg[clean_glide]) - np.abs(boot_lean_deg[clean_glide])))
        deep10 = clean_glide & (np.abs(lean_theory_deg) > 10.0)
        agree_pct = float((np.sign(lean_theory_deg[deep10]) == np.sign(body_lean_deg[deep10])).mean() * 100.0) if deep10.sum() >= 10 else 0.0
        agree_boot_pct = float((np.sign(lean_theory_deg[deep10]) == np.sign(boot_lean_deg[deep10])).mean() * 100.0) if deep10.sum() >= 10 else 0.0
    else:
        r_body, r_boot, mae_body, mae_boot, body_minus_boot_deg, agree_pct, agree_boot_pct = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    lean_los_align = np.zeros(n, dtype=np.float64)
    in_plane_phys: dict[str, float] | None = None
    if kin.camera_centers_m is not None:
        los_xy_e = com_sm[:, :2] - kin.camera_centers_m[:, :2]
        los_n_e = np.linalg.norm(los_xy_e, axis=-1, keepdims=True)
        los_u_e = los_xy_e / np.maximum(los_n_e, 1e-6)
        lean_los_align = np.where(los_n_e[:, 0] > 1.0, np.abs((v_left[:, :2] * los_u_e).sum(axis=-1)), 0.0)
        cg_inplane = clean_glide & (lean_los_align < 0.80)
        if cg_inplane.sum() >= 30:
            ip_d10 = cg_inplane & (np.abs(lean_theory_deg) > 10.0)
            in_plane_phys = {
                "corr_theory_vs_body_lean": round(_safe_corr(lean_theory_deg[cg_inplane], body_lean_deg[cg_inplane]), 3),
                "corr_theory_vs_boot_lean": round(_safe_corr(lean_theory_deg[cg_inplane], boot_lean_deg[cg_inplane]), 3),
                "median_abs_diff_body_deg": round(float(np.median(np.abs(lean_theory_deg[cg_inplane] - body_lean_deg[cg_inplane]))), 1),
                "median_abs_diff_boot_deg": round(float(np.median(np.abs(lean_theory_deg[cg_inplane] - boot_lean_deg[cg_inplane]))), 1),
                "deep_edge_gt10deg_sign_agreement_pct": round(
                    float((np.sign(lean_theory_deg[ip_d10]) == np.sign(body_lean_deg[ip_d10])).mean() * 100.0), 1
                ) if ip_d10.sum() >= 10 else 0.0,
                "deep_edge_gt10deg_boot_sign_agreement_pct": round(
                    float((np.sign(lean_theory_deg[ip_d10]) == np.sign(boot_lean_deg[ip_d10])).mean() * 100.0), 1
                ) if ip_d10.sum() >= 10 else 0.0,
            }

    m1_dt = float(dt_node[moving_1f].sum())
    abs_theory_lean = np.abs(lean_theory_deg)
    deep_gt20_pct = float(dt_node[moving_1f & (abs_theory_lean >= 20.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    deep_gt25_pct = float(dt_node[moving_1f & (abs_theory_lean >= 25.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    lean_p95 = float(np.percentile(abs_theory_lean[moving_1f], 95)) if moving_1f.any() else 0.0

    abs_boot_lean = np.abs(boot_lean_deg)
    abs_body_lean = np.abs(body_lean_deg)
    boot_deep_gt20_pct = float(dt_node[moving_1f & (abs_boot_lean >= 20.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    boot_deep_gt25_pct = float(dt_node[moving_1f & (abs_boot_lean >= 25.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    boot_lean_p95 = float(np.percentile(abs_boot_lean[moving_1f], 95)) if moving_1f.any() else 0.0
    body_deep_gt20_pct = float(dt_node[moving_1f & (abs_body_lean >= 20.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    body_lean_p95 = float(np.percentile(abs_body_lean[moving_1f], 95)) if moving_1f.any() else 0.0
    skate_roll_tier = "T2" if (r_boot >= 0.80 and agree_boot_pct >= 90.0) else "T3"

    has_3d_boot_roll = bool(np.percentile(abs_boot_lean[moving_1f], 90) > 1.0) if moving_1f.any() else False
    geom_3d_lean = (0.5 * boot_lean_deg + 0.5 * body_lean_deg) if has_3d_boot_roll else body_lean_deg
    los_depth_degraded = (kin.camera_centers_m is not None) & (lean_los_align >= 0.78)
    los_unresolved_pct = float(dt_node[moving_1f & los_depth_degraded].sum() / max(m1_dt, 1e-6) * 100.0)
    fused_lean = geom_3d_lean
    abs_lean = np.abs(geom_3d_lean)

    fwd_pct = float(dt_node[moving_1f & (dot_bv >= 0)].sum() / max(m1_dt, 1e-6) * 100.0)
    bwd_pct = 100.0 - fwd_pct
    ccw_pct = float(dt_node[moving_1f & (lean_theory_deg >= 8.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    cw_pct = float(dt_node[moving_1f & (lean_theory_deg <= -8.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    flat_curve_pct = max(0.0, 100.0 - ccw_pct - cw_pct)

    edge_code = np.zeros(n, dtype=np.int32)
    s_foot = np.where(sup_foot_all == 0, 1.0, -1.0)
    s_dir = np.where(dot_bv >= 0.0, 1.0, -1.0)
    s_lean = np.sign(fused_lean)
    clear_edge = moving_1f & (abs_lean >= 8.0) & (slip_deg < 35.0) & ~los_depth_degraded
    if has_3d_boot_roll:
        clear_edge &= (np.sign(boot_lean_deg) == np.sign(body_lean_deg)) & (abs_boot_lean >= 5.0)
    is_out = (s_foot * s_dir * s_lean) > 0.0
    edge_code[clear_edge & (s_dir > 0) & is_out] = 1
    edge_code[clear_edge & (s_dir > 0) & (~is_out)] = 2
    edge_code[clear_edge & (s_dir < 0) & is_out] = 3
    edge_code[clear_edge & (s_dir < 0) & (~is_out)] = 4

    b_yaw = np.unwrap(np.arctan2(b_fwd_xy[:, :, 1], b_fwd_xy[:, :, 0]), axis=0)

    return SupportEdgeworkState(
        flat_on=flat_on,
        clear_off=clear_off,
        sustained_both=sustained_both,
        clear_L=clear_L,
        clear_R=clear_R,
        unverified_2f=unverified_2f,
        trans_support=trans_support,
        ga_dt=ga_dt,
        four_state_pct=four_state_pct,
        tri_pct=tri_pct,
        sens_2f=sens_2f,
        foot_support_tier=foot_support_tier,
        one_foot_clear_total=one_foot_clear_total,
        one_foot_upper_bound=one_foot_upper_bound,
        sust_2f_pct=sust_2f_pct,
        unver_2f_pct=unver_2f_pct,
        sup_foot_all=sup_foot_all,
        one_foot_any=one_foot_any,
        longest_1f_info=longest_1f_info,
        b_fwd_3d=b_fwd_3d,
        runner_up=runner_up,
        b_fwd_xy=b_fwd_xy,
        b_fwd_xy_u=b_fwd_xy_u,
        v_xy_u=v_xy_u,
        v_left=v_left,
        body_lean_deg=body_lean_deg,
        boot_lean_deg=boot_lean_deg,
        dot_bv=dot_bv,
        slip_deg=slip_deg,
        moving_1f=moving_1f,
        m1_dt=m1_dt,
        r_body=r_body,
        r_boot=r_boot,
        mae_body=mae_body,
        mae_boot=mae_boot,
        body_minus_boot_deg=body_minus_boot_deg,
        agree_pct=agree_pct,
        agree_boot_pct=agree_boot_pct,
        in_plane_phys=in_plane_phys,
        deep_gt20_pct=deep_gt20_pct,
        deep_gt25_pct=deep_gt25_pct,
        lean_p95=lean_p95,
        boot_deep_gt20_pct=boot_deep_gt20_pct,
        boot_deep_gt25_pct=boot_deep_gt25_pct,
        boot_lean_p95=boot_lean_p95,
        body_deep_gt20_pct=body_deep_gt20_pct,
        body_lean_p95=body_lean_p95,
        skate_roll_tier=skate_roll_tier,
        has_3d_boot_roll=has_3d_boot_roll,
        los_depth_degraded=los_depth_degraded,
        los_unresolved_pct=los_unresolved_pct,
        fused_lean=fused_lean,
        fwd_pct=fwd_pct,
        bwd_pct=bwd_pct,
        ccw_pct=ccw_pct,
        cw_pct=cw_pct,
        flat_curve_pct=flat_curve_pct,
        edge_code=edge_code,
        b_yaw=b_yaw,
    )


def finalize_skating_quality(
    kin: ProgrammeKinematics,
    se: SupportEdgeworkState,
    fw: Any,
) -> SkatingQualityResult:
    """Refine edgework with turn cores and compute crossovers, pushes, passive glide, and knee bend."""
    n = kin.n
    t = kin.t
    t_phys = kin.t_phys
    dt_med = kin.dt_med
    dt_node = kin.dt_node
    joints = kin.joints
    be = kin.be
    O_sk = kin.O_sk
    spd_xy = kin.spd_xy
    active_mask = kin.active_mask
    flight_mask = kin.flight_mask
    spin_mask = kin.spin_mask
    spin_guard_mask = kin.spin_guard_mask
    spin_io_mask = kin.spin_io_mask
    jump_guard_mask = kin.jump_guard_mask
    glide_active = kin.glide_active
    speed_ok = kin.speed_ok
    z_low = kin.z_low
    z_mid = kin.z_mid
    sup_foot_all = se.sup_foot_all
    moving_1f = se.moving_1f
    m1_dt = se.m1_dt
    edge_code = se.edge_code
    slip_deg = se.slip_deg
    turn_core_mask = fw.turn_core_mask
    one_foot_turn_core_mask = fw.one_foot_turn_core_mask
    turn_wide_mask = fw.turn_wide_mask
    dense_fw_mask = fw.dense_fw_mask

    # E2: Separate turn-transition frames from genuine shallow/flat gliding in four_edges_pct
    in_turn_unclass = moving_1f & (edge_code == 0) & (turn_core_mask | ((slip_deg >= 35.0) & turn_wide_mask))
    flat_unclass = moving_1f & (edge_code == 0) & (~in_turn_unclass)
    four_edges = {
        "FO": round(float(dt_node[moving_1f & (edge_code == 1)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "FI": round(float(dt_node[moving_1f & (edge_code == 2)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "BO": round(float(dt_node[moving_1f & (edge_code == 3)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "BI": round(float(dt_node[moving_1f & (edge_code == 4)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "neutral_or_flat": round(float(dt_node[flat_unclass].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "in_turn_transition": round(float(dt_node[in_turn_unclass].sum() / max(m1_dt, 1e-6) * 100.0), 1),
    }
    m1_noturn = moving_1f & (~turn_core_mask)
    m1_nt_dt = float(dt_node[m1_noturn].sum())
    if m1_nt_dt > 0.2:
        non_turn_four_edges = {
            "FO": round(float(dt_node[m1_noturn & (edge_code == 1)].sum() / m1_nt_dt * 100.0), 1),
            "FI": round(float(dt_node[m1_noturn & (edge_code == 2)].sum() / m1_nt_dt * 100.0), 1),
            "BO": round(float(dt_node[m1_noturn & (edge_code == 3)].sum() / m1_nt_dt * 100.0), 1),
            "BI": round(float(dt_node[m1_noturn & (edge_code == 4)].sum() / m1_nt_dt * 100.0), 1),
            "neutral_or_flat": round(float(dt_node[m1_noturn & (edge_code == 0)].sum() / m1_nt_dt * 100.0), 1),
        }
    else:
        non_turn_four_edges = None

    # E3: Carving slip on non-turn single-foot gliding
    slip_eval_mask = m1_noturn if m1_noturn.any() else moving_1f
    slip_eval_dt = float(dt_node[slip_eval_mask].sum())
    carving_slip_p50 = round(float(np.median(slip_deg[slip_eval_mask])), 1) if slip_eval_mask.any() else None
    clean_carve_lt15 = round(
        float(dt_node[slip_eval_mask & (slip_deg < 15.0)].sum() / max(slip_eval_dt, 1e-6) * 100.0), 1
    )

    # C1-C3: Geometric Crossover Ratio (T3)
    hip_lr_xy = joints[:, 1, :2] - joints[:, 2, :2]
    hip_u_xy = hip_lr_xy / np.maximum(np.linalg.norm(hip_lr_xy, axis=-1, keepdims=True), 1e-6)
    lat_sep_o = ((O_sk[:, 0, :2] - O_sk[:, 1, :2]) * hip_u_xy).sum(axis=-1)
    lat_sep_b = ((be[:, 0, 1, :2] - be[:, 1, 1, :2]) * hip_u_xy).sum(axis=-1)
    lat_sep_eff = np.minimum(lat_sep_o, lat_sep_b)
    free_z_low_sup = np.where(sup_foot_all == 0, z_low[:, 1], z_low[:, 0])

    spd_cr_min = np.where(dense_fw_mask, 4.0, 3.2)
    lean_cr_min = np.where(dense_fw_mask, 12.0, 9.0)
    crossed_pt = (
        glide_active
        & (~jump_guard_mask)
        & (~spin_guard_mask)
        & (~turn_core_mask)
        & (lat_sep_eff <= -0.035)
        & (spd_xy >= spd_cr_min)
        & (np.abs(se.fused_lean) >= lean_cr_min)
    )
    valid_cross: list[tuple[int, int, int, int]] = []
    cd = np.diff(crossed_pt.astype(int), prepend=0, append=0)
    for s, e in zip(np.flatnonzero(cd == 1), np.flatnonzero(cd == -1) - 1):
        if float(t[e] - t[s]) < 0.08:
            continue
        if float(np.median(free_z_low_sup[s : e + 1])) > 0.16:
            continue
        w0 = max(0, int(np.searchsorted(t, t[s] - 0.50)))
        w1 = min(n - 1, int(np.searchsorted(t, t[e] + 0.50)))
        has_ft_swap = bool((sup_foot_all[w0 + 1 : w1 + 1] != sup_foot_all[w0:w1]).any()) if w1 > w0 else False
        lean_sgn = int(np.sign(np.median(se.fused_lean[s : e + 1])))
        fb_sgn = 1 if float(np.median(se.dot_bv[s : e + 1])) >= 0.0 else -1
        if has_ft_swap and lean_sgn != 0:
            valid_cross.append((int(s), int(e), lean_sgn, fb_sgn))

    crossover_mask = np.zeros(n, dtype=bool)
    core_cross_mask = np.zeros(n, dtype=bool)
    for s_c, e_c, _, _ in valid_cross:
        core_cross_mask[s_c : e_c + 1] = True
    multi_stroke_runs = 0
    ci = 0
    while ci < len(valid_cross):
        cj = ci
        while (
            cj + 1 < len(valid_cross)
            and (t[valid_cross[cj + 1][0]] - t[valid_cross[cj][1]]) <= 1.35
            and valid_cross[cj + 1][2] == valid_cross[ci][2]
            and valid_cross[cj + 1][3] == valid_cross[ci][3]
        ):
            cj += 1
        if cj > ci:
            multi_stroke_runs += 1
        s0 = max(0, int(np.searchsorted(t, t[valid_cross[ci][0]] - 0.22)))
        e0 = min(n - 1, int(np.searchsorted(t, t[valid_cross[cj][1]] + 0.22)))
        crossover_mask[s0 : e0 + 1] = True
        ci = cj + 1
    crossover_mask &= active_mask & (~flight_mask)
    core_cross_mask &= active_mask & (~flight_mask)
    crossover_pct = float(dt_node[crossover_mask].sum() / max(kin.active_dur_s, 1e-6) * 100.0)
    core_cross_pct = float(dt_node[core_cross_mask].sum() / max(kin.active_dur_s, 1e-6) * 100.0)
    crossover_strokes_count = len(valid_cross)
    forward_crossover_strokes = sum(1 for x in valid_cross if x[3] > 0)
    backward_crossover_strokes = sum(1 for x in valid_cross if x[3] < 0)
    crossover_mean_kmh = float(spd_xy[crossover_mask].mean() * 3.6) if crossover_mask.any() else None

    # P1: Blade-Verified Propulsion Strokes
    raw_sup_runs: list[list[int]] = []
    rs_0 = 0
    for ri in range(1, n + 1):
        if ri == n or int(sup_foot_all[ri]) != int(sup_foot_all[rs_0]):
            raw_sup_runs.append([rs_0, ri - 1, int(sup_foot_all[rs_0])])
            rs_0 = ri
    deb_runs = [r[:] for r in raw_sup_runs]
    changed_deb = True
    while changed_deb and len(deb_runs) > 1:
        changed_deb = False
        nxt_runs: list[list[int]] = []
        idx_r = 0
        while idx_r < len(deb_runs):
            s_r, e_r, f_r = deb_runs[idx_r]
            dur_r = float(t[e_r] - t[s_r])
            has_elem_r = bool(flight_mask[s_r : e_r + 1].any() or spin_mask[s_r : e_r + 1].any())
            if dur_r < 0.22 and (not has_elem_r) and len(deb_runs) > 1:
                if nxt_runs:
                    nxt_runs[-1][1] = e_r
                    if idx_r + 1 < len(deb_runs) and deb_runs[idx_r + 1][2] == nxt_runs[-1][2]:
                        nxt_runs[-1][1] = deb_runs[idx_r + 1][1]
                        idx_r += 2
                        changed_deb = True
                        continue
                elif idx_r + 1 < len(deb_runs):
                    deb_runs[idx_r + 1][0] = s_r
                changed_deb = True
                idx_r += 1
                continue
            if nxt_runs and nxt_runs[-1][2] == f_r:
                nxt_runs[-1][1] = e_r
                changed_deb = True
            else:
                nxt_runs.append([s_r, e_r, f_r])
            idx_r += 1
        deb_runs = nxt_runs

    debounced_foot_switches_t: list[float] = [float(t[r[0]]) for r in deb_runs[1:]]
    valid_foot_stroke_indices: list[int] = []
    for rk_i in range(1, len(deb_runs)):
        prev_s, prev_e, _ = deb_runs[rk_i - 1]
        cur_s, cur_e, _ = deb_runs[rk_i]
        if not (speed_ok[cur_s] and active_mask[cur_s] and (not jump_guard_mask[cur_s]) and (not spin_guard_mask[cur_s]) and (not flight_mask[cur_s])):
            continue
        if float(spd_xy[cur_s]) < 1.40:
            continue
        if spin_mask[max(0, prev_e - 1) : min(n, cur_s + 2)].any() or flight_mask[max(0, prev_e - 1) : min(n, cur_s + 2)].any():
            continue
        prev_act_s = float(dt_node[prev_s : prev_e + 1][active_mask[prev_s : prev_e + 1] & (~flight_mask[prev_s : prev_e + 1])].sum())
        cur_act_s = float(dt_node[cur_s : cur_e + 1][active_mask[cur_s : cur_e + 1] & (~flight_mask[cur_s : cur_e + 1])].sum())
        if prev_act_s >= 0.22 and cur_act_s >= 0.22:
            valid_foot_stroke_indices.append(int(cur_s))

    a_tan = np.gradient(spd_xy, t_phys)
    spec_power = spd_xy * a_tan
    min_dist_frames = max(int(round(0.35 / dt_med)), 3)
    peaks, _ = find_peaks(a_tan, height=0.78, distance=min_dist_frames)
    accel_surge_indices: list[int] = []
    w_half_dv = int(round(0.25 / dt_med))
    w_half_sw = int(round(0.35 / dt_med))
    w_post_touch = max(int(round(0.12 / dt_med)), 2)
    for pk in peaks:
        if not active_mask[pk] or jump_guard_mask[pk] or spin_guard_mask[pk]:
            continue
        if not (a_tan[pk] >= 1.05 or (a_tan[pk] >= 0.78 and spec_power[pk] >= 4.2)):
            continue
        w0 = max(0, pk - w_half_dv)
        w1 = min(n - 1, pk + w_half_dv)
        if float(spd_xy[w1] - spd_xy[w0]) < 0.30 or float(spd_xy[w1]) < 1.8:
            continue
        ws0 = max(0, pk - w_half_sw)
        ws1 = min(n - 1, pk + w_half_sw)
        has_swap_pk = bool((sup_foot_all[ws0 + 1 : ws1 + 1] != sup_foot_all[ws0:ws1]).any()) if ws1 > ws0 else False
        free_pk = 1 - int(sup_foot_all[pk])
        wt1 = min(n, pk + w_post_touch)
        free_touch_push = bool(
            (not one_foot_turn_core_mask[pk])
            and (z_low[ws0:wt1, free_pk] <= 0.028).any()
            and (z_mid[ws0:wt1, free_pk] <= 0.045).any()
        )
        if has_swap_pk or free_touch_push:
            accel_surge_indices.append(int(pk))

    push_indices = list(valid_foot_stroke_indices)
    for pk in accel_surge_indices:
        if speed_ok[pk] and all(abs(float(t[pk] - t[sw_i])) >= 0.35 for sw_i in valid_foot_stroke_indices):
            push_indices.append(int(pk))
    push_indices.sort()
    pushes_count = len(push_indices)
    accel_surges_count = len(accel_surge_indices)
    crossover_pushes_count = sum(1 for pk in push_indices if crossover_mask[pk])
    pushes_per_100m = pushes_count / max(kin.active_dist_m / 100.0, 1e-6)
    meters_per_push = kin.active_dist_m / max(pushes_count, 1)

    # P2: Strict Same-Foot Passive Free-Glide Deceleration
    push_near = np.zeros(n, dtype=bool)
    for pk in accel_surge_indices:
        push_near[max(0, pk - int(round(0.30 / dt_med))) : min(n, pk + int(round(0.32 / dt_med)))] = True
    sf_sw_frames = np.flatnonzero(sup_foot_all[1:] != sup_foot_all[:-1]) + 1
    sw_settle_fr = max(int(round(0.16 / dt_med)), 2)
    for sw_i in sf_sw_frames:
        push_near[max(0, sw_i - 2) : min(n, sw_i + sw_settle_fr)] = True
    decels: list[float] = []
    fg_total_dur_s = 0.0
    for f_id in (0, 1):
        fg_sf = (
            se.one_foot_any
            & (sup_foot_all == f_id)
            & (spd_xy >= 2.5)
            & (~push_near)
            & (~jump_guard_mask)
            & (~spin_io_mask)
            & (~turn_core_mask)
            & (~crossover_mask)
        )
        fg_d = np.diff(fg_sf.astype(int), prepend=0, append=0)
        for s, e in zip(np.flatnonzero(fg_d == 1), np.flatnonzero(fg_d == -1) - 1):
            dur_fg = float(t_phys[e] - t_phys[s])
            if dur_fg >= 0.70:
                seg_v = spd_xy[s : e + 1]
                slope = float(np.polyfit(t_phys[s : e + 1] - t_phys[s], seg_v, 1)[0])
                if -2.8 <= slope <= 0.0 and float(seg_v[-1] - seg_v[0]) <= 0.03:
                    decels.append(max(0.0, -slope))
                    fg_total_dur_s += dur_fg
    fg_segments_count = len(decels)
    free_glide_decel = float(np.median(decels)) if fg_segments_count >= 3 else None
    fg_iqr = [round(float(x), 2) for x in np.percentile(decels, [25, 75])] if fg_segments_count >= 3 else None

    # P3: Clean Gliding Support Knee-Bend Pumping Range
    def _knee_flex_deg(hip_j: int, knee_j: int, ank_j: int) -> np.ndarray:
        v1 = joints[:, hip_j] - joints[:, knee_j]
        v2 = joints[:, ank_j] - joints[:, knee_j]
        cos_a = (v1 * v2).sum(-1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-6)
        return 180.0 - np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

    knee_flex_L = _knee_flex_deg(1, 4, 7)
    knee_flex_R = _knee_flex_deg(2, 5, 8)
    knee_sup = np.where(sup_foot_all == 0, knee_flex_L, knee_flex_R)
    knee_glide_mask = (
        glide_active
        & (~jump_guard_mask)
        & (~spin_guard_mask)
        & (np.minimum(joints[:, 4, 2], joints[:, 5, 2]) >= 0.18)
    )
    knee_eval_mask = knee_glide_mask if int(knee_glide_mask.sum()) >= 10 else glide_active
    knee_p10, knee_p90 = (
        (float(np.percentile(knee_sup[knee_eval_mask], 10)), float(np.percentile(knee_sup[knee_eval_mask], 90)))
        if knee_eval_mask.any()
        else (0.0, 0.0)
    )

    one_foot_mean_kmh = float(spd_xy[se.one_foot_any].mean() * 3.6) if se.one_foot_any.any() else 0.0
    lr_sum = se.tri_pct["clear_one_foot_left"] + se.tri_pct["clear_one_foot_right"]
    lr_balance = round(se.tri_pct["clear_one_foot_left"] / max(lr_sum, 1e-6) * 100.0, 1)

    foot_support_metric = _metric(
        se.one_foot_clear_total, "%", se.foot_support_tier,
        uncertainty=(
            f"单足分类情景 [{se.one_foot_clear_total}%, {se.one_foot_upper_bound}%]"
            f"（贴冰存疑 {se.unver_2f_pct}%；双刃平贴 10–50 mm 敏感 [{se.sens_2f['10mm']}%, {se.sens_2f['50mm']}%]）"
        ),
        definition="采用平刃四态分级：明确单足（单刃平贴且浮脚刀中≥3 cm / 任一刃端≥4.5 cm / 俯仰≥12°）/ 换足过渡带 / 双刀近冰存疑（双刃平贴但不满足共滑动力学）/ 稳态共滑双足（≥0.24 s 且双脚非刚体相对速度<1.9 m/s、ZMP比<2.4）。",
        inputs_priors="刚体双钢刃四站世界高度、刀身俯仰角、非刚体相对足速与动力学 ZMP 承重比。",
        uncertainty_basis=f"持续双足 {se.sust_2f_pct}%，双刀近冰存疑 {se.unver_2f_pct}%。两种单足情景均不含过渡状态。",
        upgrade_path="用同片独立接触读点、遮挡顺序和不同拟合版本对照。",
        extra={
            "four_state_active_pct": se.four_state_pct,
            "tri_state_active_pct": se.tri_pct,
            "eligible_duration_s": round(se.ga_dt, 3),
            "excluded_unknown_frames": int(kin.leg_unknown.sum()),
            "one_foot_scenario_pct": [se.one_foot_clear_total, se.one_foot_upper_bound],
            "threshold_sensitivity_two_foot_pct": se.sens_2f,
            "left_share_of_clear_one_foot_pct": lr_balance,
            "one_foot_mean_kmh": round(one_foot_mean_kmh, 1),
            "longest_one_foot_glide": se.longest_1f_info,
        },
    )

    edgework_metric = _metric(
        round(se.deep_gt20_pct, 1), "%", "T3",
        uncertainty=f"纯轨迹动力学 arctan(v²κ/g) · P95={round(se.lean_p95, 1)}°（≥25° 占 {round(se.deep_gt25_pct, 1)}%）",
        definition="有效单足滑行（>1.5 m/s）中，完全由质心冰面轨迹速度与曲率导出的向心等效倾角 |arctan(v²κ/g)| ≥ 20° 时间占比（0% 混入 3D 姿态或鞋刀滚转先验）。",
        inputs_priors=f"{kin.native_fps:g} Hz 质心平滑冰面速度 v(t) 与水平轨迹曲率 κ(t)，与 3D 肢体/冰鞋倾角完全解耦。",
        uncertainty_basis=(
            f"同源模型对照：与纯 3D 冰鞋滚转角相关 r={round(se.r_boot, 3)}（中位差 {round(se.mae_boot, 1)}°、>10° 符号一致率 {round(se.agree_boot_pct, 1)}%），"
            f"与纯 3D 质心体倾相关 r={round(se.r_body, 3)}（中位差 {round(se.mae_body, 1)}°、上身相对冰鞋额外内倾中位数 {round(se.body_minus_boot_deg, 1)}°）；"
            + (
                f"四刃内外符号在视线退化段（|v_left·LOS|≥0.78，占 {round(se.los_unresolved_pct, 1)}%）不分配内外刃。"
                if kin.camera_centers_m is not None
                else "四刃内外符号完全取自 3D 几何倾角。"
            )
        ),
        upgrade_path="按平滑尺度和支撑样本选择复算，同时披露不能区分刃向的占比。",
        extra={
            "decoupled_kinematic_vs_geometric": True,
            "los_weighted_fusion": False,
            "los_unresolved_pct": round(se.los_unresolved_pct, 1),
            "physics_consistency": {
                "corr_theory_vs_body_lean": round(se.r_body, 3),
                "corr_theory_vs_boot_lean": round(se.r_boot, 3),
                "deep_edge_gt10deg_sign_agreement_pct": round(se.agree_pct, 1),
                "deep_edge_gt10deg_boot_sign_agreement_pct": round(se.agree_boot_pct, 1),
                "median_abs_diff_deg": round(se.mae_body, 1),
                "median_abs_diff_boot_deg": round(se.mae_boot, 1),
                "body_minus_boot_lean_p50_deg": round(se.body_minus_boot_deg, 1),
                **({"in_plane_los_lt08": se.in_plane_phys} if se.in_plane_phys else {}),
            },
            "deep_edge_gt20_pct": round(se.deep_gt20_pct, 1),
            "deep_edge_gt25_pct": round(se.deep_gt25_pct, 1),
            "lean_p95_deg": round(se.lean_p95, 1),
            "skate_geometric_roll": _metric(
                round(se.boot_deep_gt20_pct, 1), "%", se.skate_roll_tier,
                uncertainty=(
                    f"与鞋刀倾角的中位绝对差 {round(se.mae_boot, 1)}°（P95={round(se.boot_lean_p95, 1)}° · >10° 符号一致率 {round(se.agree_boot_pct, 1)}% · 3D 体倾≥20° 为 {round(se.body_deep_gt20_pct, 1)}%）"
                ),
                definition="有效单足滑行（>1.5 m/s）中，纯 3D 支撑冰鞋/钢刃法向相对铅垂面的模型估计几何滚转角 |θ_boot| ≥ 20° 时间占比（0% 混入轨迹曲率向心倾角）。",
                inputs_priors=(
                    "以安装后的钢片平面与冰面的交线为前向，取钢片平面内的向上方向计算横向倾角。"
                    if se.runner_up is not None
                    else "刚体支撑冰鞋原点至钢刃中点轴（扣除刀身俯仰分量）在横切面内的模型估计 3D 滚转角。"
                ),
                uncertainty_basis=(
                    f"与轨迹向心角相关 r={round(se.r_boot, 3)}（像面可见段 r={se.in_plane_phys['corr_theory_vs_boot_lean']}）；"
                    f"纯 3D 质心—冰刀体倾 ≥20° 占 {round(se.body_deep_gt20_pct, 1)}%（P95={round(se.body_lean_p95, 1)}°），上身相对冰鞋额外内倾中位数 {round(se.body_minus_boot_deg, 1)}°。"
                    if se.in_plane_phys
                    else f"与轨迹向心角相关 r={round(se.r_boot, 3)}；纯 3D 质心—冰刀体倾 ≥20° 占 {round(se.body_deep_gt20_pct, 1)}%（P95={round(se.body_lean_p95, 1)}°）。"
                ),
                upgrade_path="可结合已同步和标定的多视角足靴轮廓复核横滚。",
                extra={
                    "boot_deep_edge_gt20_pct": round(se.boot_deep_gt20_pct, 1),
                    "boot_deep_edge_gt25_pct": round(se.boot_deep_gt25_pct, 1),
                    "boot_lean_p95_deg": round(se.boot_lean_p95, 1),
                    "body_deep_edge_gt20_pct": round(se.body_deep_gt20_pct, 1),
                    "body_lean_p95_deg": round(se.body_lean_p95, 1),
                    "body_minus_boot_lean_p50_deg": round(se.body_minus_boot_deg, 1),
                },
            ),
            "forward_vs_backward_pct": {"forward": round(se.fwd_pct, 1), "backward": round(se.bwd_pct, 1)},
            "curve_direction_pct": {"left_ccw": round(se.ccw_pct, 1), "right_cw": round(se.cw_pct, 1), "neutral_lt8deg": round(se.flat_curve_pct, 1)},
            "four_edges_pct": four_edges,
            "non_turn_four_edges_pct": non_turn_four_edges,
            "carving_slip_p50_deg": carving_slip_p50,
            "clean_carve_lt15deg_pct": clean_carve_lt15,
            "carving_alignment_t3": _metric(
                carving_slip_p50, "deg", "T3",
                uncertainty=f"<15° 占比 {clean_carve_lt15}%（已剔除步法转体核心；含弯道质心—冰刀约 5°–7° 视差）",
                definition="非转体单足滑行中，支撑冰刀纵轴与质心平滑水平速度方向的夹角中位数（探索性对齐探针，不等同于冰刀真实侧滑角）。",
                inputs_priors="刚体支撑冰刀纵轴向量 + 质心平滑水平速度；已排除已检出步法转体核心窗。",
                uncertainty_basis="弯道倾角变化时质心速度与支撑刃速度天然存在约 5°–7° 几何视差，且着冰刃自身速度受求解器无侧滑先验强约束，故定级 T3。",
                upgrade_path="需近景高帧率冰痕/多视角足部追踪方可独立测量真实冰刃侧滑。",
                extra={"clean_carve_lt15deg_pct": clean_carve_lt15},
            ),
        },
    )

    efficiency_metric = _metric(
        round(meters_per_push, 1) if pushes_count else None, "m/push", "T3",
        uncertainty="受换足和加速阈值、接触推断以及分段影响",
        definition="有效移动总距离除以推定推进事件数量。连续支撑换足与间隔至少 0.35 s 的额外加速峰并入计数。",
        inputs_priors="消抖左右支撑足切换（v≥5 km/h、每侧持续 ≥0.22 s）+ 平滑切向加速度/机械比功率脉冲（已排除旋转/跳跃缓冲与站立微动）。",
        uncertainty_basis=(
            f"共检出 {pushes_count} 次推进蹬冰（{round(pushes_per_100m, 1)} 次/百米，压步区 {crossover_pushes_count} 次，其中强加速脉冲 {accel_surges_count} 次）；"
            + (
                f"筛选后的单足减速自由滑行减速(T3)中位 {round(free_glide_decel, 2)} m/s²（{fg_segments_count} 段）。"
                if free_glide_decel is not None
                else f"筛选后的单足减速自由滑行段不足（仅 {fg_segments_count} 段）。"
            )
        ),
        upgrade_path="结合冰刀压力/高频足部近景可进一步量化每次换足蹬冰的法向冲量。",
        extra={
            "pushes_count": pushes_count,
            "accel_surges_count": accel_surges_count,
            "foot_transfer_strokes_count": len(valid_foot_stroke_indices),
            "crossover_pushes_count": crossover_pushes_count,
            "open_stroke_pushes_count": pushes_count - crossover_pushes_count,
            "pushes_per_100m": round(pushes_per_100m, 1),
            "free_glide_decel_m_s2": _round(free_glide_decel, 2),
            "free_glide_decel_t3": _metric(
                _round(free_glide_decel, 2), "m/s²", "T3",
                uncertainty=(
                    f"IQR [{fg_iqr[0]}, {fg_iqr[1]}] m/s²（{fg_segments_count} 段共 {round(fg_total_dur_s, 1)} s）"
                    if fg_iqr is not None
                    else f"干净无推单足长滑段不足 3 段（仅 {fg_segments_count} 段）"
                ),
                definition="严格按同一支撑足切分、且同时排除推冰、压步、步法转体及旋转/跳跃进出窗口后（单段 ≥0.70 s、滑速 ≥9 km/h）的自由滑行线性减速率中位数。",
                inputs_priors="平滑质心速度线性斜率 + 同足连续单足掩码 + 全动作排除门控。",
                uncertainty_basis="短节目高密编排下干净无推单足长滑样本有限，且单目短时速度抖动与深刃弧线阻力并存，故定级 T3。",
                upgrade_path="在长直线滑行测试或长节目长展滑段配合多机位测速可收窄至 T2。",
                extra={
                    "segments_count": fg_segments_count,
                    "iqr_m_s2": fg_iqr,
                    "total_sample_duration_s": round(fg_total_dur_s, 2),
                },
            ),
            "knee_bend_p10_p90_deg": [round(knee_p10, 1), round(knee_p90, 1)],
            "knee_action_range_deg": round(knee_p90 - knee_p10, 1),
            "crossover_ratio_t3": _metric(
                round(crossover_pct, 1), "%", "T3",
                uncertainty=f"共检出 {crossover_strokes_count} 次几何压步（正 {forward_crossover_strokes} / 倒 {backward_crossover_strokes} · 同向连续串 {multi_stroke_runs} 组 · 核心交叉 {round(core_cross_pct, 1)}%）",
                definition="基于 3D 几何腿交叉判据（弧线倾角≥9°、滑速≥11.5 km/h、鞋原点/钢刃中点横向负交叉、浮脚近身跨步且伴随换足，仅屏蔽真实检出步法候选核心，按同前/后向与同弧向拼接压步串）统计的压步时间占比。",
                inputs_priors="3D 骨盆左右轴 + 双鞋原点/双钢刃中点横向交错 + 跨步距离与浮脚高度门控 + 同向成串(≤1.35 s, ±0.22 s)。",
                uncertainty_basis="用真实步法核心掩码取代宽幅角速度模糊，找回高速正/倒压步串并减少前后向跨段误拼；步法区高速交叉步仍具语义过渡性，保持 T3。",
                upgrade_path="结合冰刀内/外刃压步后推相位与步法区标注可升级为 T2。",
                extra={
                    "crossover_strokes_count": crossover_strokes_count,
                    "forward_strokes_count": forward_crossover_strokes,
                    "backward_strokes_count": backward_crossover_strokes,
                    "multi_stroke_runs_count": multi_stroke_runs,
                    "core_crossing_pct": round(core_cross_pct, 1),
                    "mean_crossover_kmh": _round(crossover_mean_kmh, 1),
                },
            ),
        },
    )

    return SkatingQualityResult(
        foot_support_metric=foot_support_metric,
        edgework_metric=edgework_metric,
        efficiency_metric=efficiency_metric,
        valid_cross=valid_cross,
        debounced_foot_switches_t=debounced_foot_switches_t,
        knee_flex_L=knee_flex_L,
        knee_flex_R=knee_flex_R,
    )
