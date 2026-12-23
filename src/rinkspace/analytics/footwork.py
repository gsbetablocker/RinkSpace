"""One-foot/foot-change turns, difficult clusters, non-scored choreo jumps/hops, and dense footwork window."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .common import GRAVITY_M_S2, _classify_flight, _metric, _turn_support
from .step_sequence import TURNS, review_sequences
from .turn_evidence import (
    arc_reading, assess_transfer, body_motion, interpret, loop_shape, rotation_boundary, transfer_arc,
    transfer_context, traveling_rotation, turn_name,
)
from .hops import detect_hops_and_leaps, non_blade_support
from .footwork_identity import resolve_actions
from .kinematics import ProgrammeKinematics
from .skating_quality import SupportEdgeworkState


@dataclass
class FootworkResult:
    """Footwork turns, non-scored hops/choreo leaps, clusters, and downstream masks."""

    turn_events: list[dict[str, Any]]
    hops_and_leaps: list[dict[str, Any]]
    one_foot_clusters: list[dict[str, Any]]
    one_foot_turn_core_mask: np.ndarray
    turn_core_mask: np.ndarray
    turn_wide_mask: np.ndarray
    dense_fw_mask: np.ndarray
    best_fw_cnt: int
    best_fw_ta: float
    best_fw_tb: float
    reg_stsq: list[dict[str, Any]]
    footwork_metric: dict[str, Any]


def _local_arc_curvature(pts2: np.ndarray, t_arr: np.ndarray) -> tuple[float, float, float]:
    """Strictly one-sided chord-frame quadratic signed curvature (no cross-cusp bleed).

    Returns (k_1m, lean_deg, chord_m) where positive k_1m = CCW (curving left of travel).
    """
    if len(pts2) < 4:
        return 0.0, 0.0, 0.0
    chord = pts2[-1] - pts2[0]
    L = float(np.linalg.norm(chord))
    if L < 0.25:
        return 0.0, 0.0, L
    ex = chord / L
    ey = np.array([-ex[1], ex[0]], dtype=np.float64)
    rel = pts2 - 0.5 * (pts2[0] + pts2[-1])
    xl = rel @ ex
    yl = rel @ ey
    if float(np.ptp(xl)) < 0.20:
        return 0.0, 0.0, L
    A = np.column_stack([xl * xl, xl, np.ones_like(xl)])
    coef, _, _, _ = np.linalg.lstsq(A, yl, rcond=None)
    k_val = float(2.0 * coef[0])
    dur_a = max(float(t_arr[-1] - t_arr[0]), 1e-4)
    arc_len = float(np.sum(np.linalg.norm(np.diff(pts2, axis=0), axis=1)))
    v_arc = arc_len / dur_a
    lean_a = float(np.degrees(np.arctan2(v_arc * v_arc * k_val, GRAVITY_M_S2)))
    return k_val, lean_a, L


def analyze_footwork(kin: ProgrammeKinematics, se: SupportEdgeworkState) -> FootworkResult:
    """Detect non-scored hops/leaps, one-foot & foot-change turns, clusters, and dense footwork window."""
    n = kin.n
    t = kin.t
    t0 = kin.t0
    t_prog = kin.t_prog
    t_phys = kin.t_phys
    dt_med = kin.dt_med
    com = kin.com
    be = kin.be
    O_sk = kin.O_sk
    spd_xy = kin.spd_xy
    kappa = kin.kappa
    lean_theory_deg = kin.lean_theory_deg
    active_mask = kin.active_mask
    flight_mask = kin.flight_mask
    spin_mask = kin.spin_mask
    spin_guard_mask = kin.spin_guard_mask
    jump_guard_mask = kin.jump_guard_mask
    glide_active = kin.glide_active
    leg_unknown = kin.leg_unknown
    slides = kin.slides
    z_low = kin.z_low
    events = kin.events
    exposure_camera = kin.exposure_camera

    sup_foot_all = se.sup_foot_all
    sustained_both = se.sustained_both
    clear_L = se.clear_L
    clear_R = se.clear_R
    b_fwd_3d = se.b_fwd_3d
    runner_up = se.runner_up
    b_fwd_xy_u = se.b_fwd_xy_u
    v_xy_u = se.v_xy_u
    v_left = se.v_left
    has_3d_boot_roll = se.has_3d_boot_roll
    los_depth_degraded = se.los_depth_degraded
    b_yaw = se.b_yaw

    b_yaw_sm = kin.smooth_phys(b_yaw, 0.03)
    b_omega_dps = np.degrees(np.gradient(b_yaw_sm, t_phys, axis=0))
    hip_yaw_sm = kin.smooth_phys(kin.hip_yaw, 0.03)
    hip_omega_dps = np.degrees(np.gradient(hip_yaw_sm, t_phys))

    rejected = []

    def reject(k, reason, family="transfer", start=None, end=None, hypotheses=()):
        row = dict(source_pts=int(kin.pts[k]), reason=reason, family=family)
        if start is not None:
            row["span_pts"] = [int(kin.pts[start]), int(kin.pts[end])]
        if hypotheses:
            row["alternatives"] = list(hypotheses)
        rejected.append(row)

    hops_and_leaps, hop_mask = detect_hops_and_leaps(kin, se, hip_yaw_sm, rejected=reject)
    contact = non_blade_support(kin, pad=False)
    weak_air = np.zeros(n, dtype=bool)
    for h in hops_and_leaps:
        if h["air_status"] == "review":
            a, b = h["frame_range"]
            weak_air[a:b + 1] = True
    weak_air &= ~jump_guard_mask
    flight_mask = flight_mask & ~weak_air
    glide_active = glide_active | (weak_air & active_mask & ~leg_unknown & ~slides)

    phases = kin.smooth_phys(np.column_stack((kin.spin_hip, kin.spin_shoulder)), 0.035)
    motion_break = flight_mask | hop_mask | spin_mask | slides | ~active_mask
    unavailable = motion_break | leg_unknown
    post_spin_exit_mask = np.zeros(n, dtype=bool)
    for sp_iv in kin.spin_intervals:
        sp_e = float(sp_iv["source_range_s"][1])
        post_spin_exit_mask |= (t > sp_e + 0.80) & (t <= sp_e + 1.80)

    def _contiguous_turn_arc(
        anchor: int, step: int, f_id: int, max_s: float = 0.32, stop_omega_dps: float = 380.0
    ) -> np.ndarray:
        out_idx: list[int] = []
        k_cur = anchor + step
        other_f = 1 - f_id
        while 0 <= k_cur < n:
            dt_rel = abs(float(t[k_cur] - t[anchor]))
            if dt_rel > max_s:
                break
            if unavailable[k_cur]:
                break
            f_on_ice = (z_low[k_cur, f_id] < 0.025) and not (
                z_low[k_cur, other_f] < 0.012 and z_low[k_cur, f_id] > 0.018
            )
            if not f_on_ice:
                break
            if exposure_camera is None and sup_foot_all[k_cur] != f_id:
                break
            if len(out_idx) >= 2 and abs(float(b_omega_dps[k_cur, f_id])) >= stop_omega_dps:
                break
            out_idx.append(k_cur)
            k_cur += step
        if step < 0:
            out_idx.reverse()
        arr = np.asarray(out_idx, dtype=np.int64)
        if len(arr) >= 5:
            far = arr[np.abs(t[arr] - t[anchor]) >= 0.04]
            if len(far) >= 4:
                arr = far
        return arr

    def _turn_arc_context(idx_arr: np.ndarray, f_id: int, evidence=None):
        dot_v = float(np.median((b_fwd_xy_u[idx_arr, f_id] * v_xy_u[idx_arr]).sum(axis=-1)))
        s_dir_l = 1.0 if dot_v >= 0.0 else -1.0
        s_foot_l = 1.0 if f_id == 0 else -1.0
        side_l = "L" if f_id == 0 else "R"
        fb_l = "F" if s_dir_l > 0.0 else "B"

        cv_l = com[idx_arr] - be[idx_arr, f_id, 1]
        bl_l = np.degrees(np.arctan2((cv_l * v_left[idx_arr]).sum(-1), np.maximum(cv_l[:, 2], 0.1)))
        if has_3d_boot_roll:
            bup_f = (O_sk[idx_arr, f_id] - be[idx_arr, f_id, 1]) if runner_up is None else runner_up[idx_arr, f_id]
            bup_u = bup_f / np.maximum(np.linalg.norm(bup_f, axis=-1, keepdims=True), 1e-6)
            bf_f = b_fwd_3d[idx_arr, f_id]
            bf_u = bf_f / np.maximum(np.linalg.norm(bf_f, axis=-1, keepdims=True), 1e-6)
            bp_f = bup_u - (bup_u * bf_u).sum(-1, keepdims=True) * bf_u
            bp_f /= np.maximum(np.linalg.norm(bp_f, axis=-1, keepdims=True), 1e-6)
            bt_l = np.degrees(np.arctan2((bp_f * v_left[idx_arr]).sum(-1), np.maximum(bp_f[:, 2], 0.05)))
            geom_l = 0.5 * bl_l + 0.5 * bt_l
        else:
            bt_l = bl_l
            geom_l = bl_l

        valid_leg = ~leg_unknown[idx_arr]
        non_los = (~los_depth_degraded[idx_arr]) & valid_leg
        non_los_cnt = int(non_los.sum())
        non_los_frac = float(non_los.mean()) if len(idx_arr) else 0.0
        lean_non_los = float(np.median(geom_l[non_los])) if non_los_cnt > 0 else 0.0
        bl_all = float(np.median(bl_l[valid_leg])) if valid_leg.any() else 0.0
        bt_all = float(np.median(bt_l[valid_leg])) if valid_leg.any() else 0.0
        lean_all_3d = float(np.median(geom_l[valid_leg])) if valid_leg.any() else 0.0
        deep_coherent_3d = (
            abs(bl_all) >= 15.0
            and abs(bt_all) >= 15.0
            and (np.sign(bl_all) == np.sign(bt_all))
        )

        k_blade, lean_blade, chord = _local_arc_curvature(be[idx_arr, f_id, 1, :2], t_phys[idx_arr])
        k_com_loc, lean_com, _ = _local_arc_curvature(com[idx_arr, :2], t_phys[idx_arr])
        k_sm_med = float(np.median(kappa[idx_arr])) if len(idx_arr) >= 2 else 0.0
        lean_sm_med = float(np.median(lean_theory_deg[idx_arr])) if len(idx_arr) >= 2 else 0.0

        c_sgn = 0
        eff_lean = 0.0
        k_eff = k_blade if abs(k_blade) >= 0.05 else k_com_loc
        edge_q = "flat"
        method = "unresolved"

        has_non_los = (non_los_cnt >= 2) or (non_los_frac >= 0.35)
        if has_non_los and abs(lean_non_los) >= 5.0:
            c_sgn = 1 if lean_non_los > 0.0 else -1
            eff_lean = lean_non_los
            edge_q = "clear"
            method = "inclination"
        elif has_non_los:
            nl_vals = geom_l[non_los]
            same_pos = float((nl_vals > 0.0).mean()) if len(nl_vals) else 0.0
            same_neg = float((nl_vals < 0.0).mean()) if len(nl_vals) else 0.0
            p75_abs = float(np.percentile(np.abs(nl_vals), 75)) if len(nl_vals) >= 3 else 0.0
            max_abs = float(np.max(np.abs(nl_vals))) if len(nl_vals) >= 3 else 0.0
            if (max(same_pos, same_neg) >= 0.75 and p75_abs >= 5.0) or (max(same_pos, same_neg) >= 0.85 and max_abs >= 6.0):
                c_sgn = 1 if same_pos > same_neg else -1
                eff_lean = float(c_sgn) * max(p75_abs, 0.7 * max_abs)
                method = "brief_inclination"
                edge_q = "shallow_or_brief"
            else:
                def _lean_agrees(k_cand: float) -> bool:
                    return (abs(lean_non_los) < 1.0) or (np.sign(k_cand) == np.sign(lean_non_los))

                if (
                    abs(k_blade) >= 0.08
                    and abs(lean_blade) >= 6.0
                    and _lean_agrees(k_blade)
                    and (abs(k_com_loc) < 0.04 or np.sign(k_blade) == np.sign(k_com_loc))
                ):
                    c_sgn = 1 if k_blade > 0.0 else -1
                    eff_lean = lean_blade
                    method = "blade_path"
                    k_eff = k_blade
                    edge_q = "shallow_or_brief"
                elif abs(k_com_loc) >= 0.08 and abs(lean_com) >= 6.0 and _lean_agrees(k_com_loc):
                    c_sgn = 1 if k_com_loc > 0.0 else -1
                    eff_lean = lean_com
                    method = "com_path"
                    k_eff = k_com_loc
                    edge_q = "shallow_or_brief"
                elif abs(k_sm_med) >= 0.12 and abs(lean_sm_med) >= 8.0 and _lean_agrees(k_sm_med):
                    c_sgn = 1 if k_sm_med > 0.0 else -1
                    eff_lean = lean_sm_med
                    method = "smoothed_com"
                    k_eff = k_sm_med
                    edge_q = "shallow_or_brief"
                else:
                    eff_lean = lean_non_los
                    edge_q = "flat"
        else:
            blade_ok = (abs(k_blade) >= 0.07) and (abs(lean_blade) >= 5.0)
            com_ok = (abs(k_com_loc) >= 0.07) and (abs(lean_com) >= 5.0)
            blade_contra_deep = deep_coherent_3d and (abs(k_blade) < 0.15) and (np.sign(k_blade) != np.sign(bl_all))
            com_contra_deep = deep_coherent_3d and (abs(k_com_loc) < 0.15) and (np.sign(k_com_loc) != np.sign(bl_all))
            blade_corrob = (
                (not com_ok)
                or (np.sign(k_blade) == np.sign(k_com_loc))
                or (abs(bl_all) >= 5.0 and np.sign(k_blade) == np.sign(bl_all))
            )
            if blade_ok and blade_corrob and (not blade_contra_deep):
                c_sgn = 1 if k_blade > 0.0 else -1
                eff_lean = lean_blade
                method = "blade_path"
                k_eff = k_blade
                edge_q = "los_ice_trace"
            elif com_ok and (not com_contra_deep):
                c_sgn = 1 if k_com_loc > 0.0 else -1
                eff_lean = lean_com
                method = "com_path"
                k_eff = k_com_loc
                edge_q = "los_ice_trace"
            elif deep_coherent_3d:
                c_sgn = 1 if bl_all > 0.0 else -1
                eff_lean = lean_all_3d
                method = "inclination_fallback"
                edge_q = "los_ice_trace"
            else:
                edge_q = "short_or_flat"

        if evidence is not None:
            evidence.update(method=method, samples=len(idx_arr),
                            source_pts=[int(kin.pts[idx_arr[0]]), int(kin.pts[idx_arr[-1]])],
                            duration_s=round(float(t_phys[idx_arr[-1]] - t_phys[idx_arr[0]]), 4),
                            forward_dot=round(dot_v, 3), chord_m=round(chord, 3),
                            body_deg=round(bl_all, 2), boot_deg=round(bt_all, 2) if has_3d_boot_roll else None,
                            blade_k=round(k_blade, 4), com_k=round(k_com_loc, 4),
                            non_los_samples=non_los_cnt)
        if c_sgn == 0:
            oi_l = "f"
        else:
            oi_l = "O" if (s_foot_l * s_dir_l * float(c_sgn)) > 0.0 else "I"
        return f"{side_l}{fb_l}{oi_l}", fb_l, oi_l, c_sgn, eff_lean, k_eff, edge_q

    def arc(indices, fi, *, incoming, contiguous=True):
        details = {}
        primary = _turn_arc_context(indices, fi, details)
        near = None
        if len(indices) >= 5 and contiguous:
            anchor = indices[-1] if incoming else indices[0]
            short = indices[np.abs(t_phys[indices] - t_phys[anchor]) <= 0.145]
            if 3 <= len(short) < len(indices):
                near = _turn_arc_context(short, fi)
                details["near_samples"] = len(short)
        return primary, arc_reading(primary, near, details, contiguous)

    raw_turn_spans: list[tuple[int, int, int, dict[str, Any]]] = []
    turn_ground = (glide_active if exposure_camera is not None else active_mask) & ~unavailable
    b_path_hdg = np.zeros((n, 2), dtype=np.float64)
    for _fi in (0, 1):
        _bp = gaussian_filter1d(be[:, _fi, 1, :2], sigma=max(0.06 / dt_med, 1.0), axis=0)
        _bv = np.gradient(_bp, t_phys, axis=0)
        b_path_hdg[:, _fi] = np.unwrap(np.arctan2(_bv[:, 1], _bv[:, 0]))
    com_path_hdg = np.unwrap(np.arctan2(kin.vel_sm[:, 1], kin.vel_sm[:, 0]))

    # Preserve masked proposals for the blind review without producing a
    # per-frame log. One record per continuous burst, including its peak PTS.
    speed = np.abs(b_omega_dps[np.arange(n), sup_foot_all])
    for reason, mask in (("jump", jump_guard_mask), ("spin", spin_guard_mask), ("non_blade", contact),
                         ("air", hop_mask | flight_mask), ("two_feet", sustained_both),
                         ("support_unseen", leg_unknown)):
        spans = np.diff((mask & (speed >= 200)).astype(int), prepend=0, append=0)
        for a, b in zip(np.flatnonzero(spans == 1), np.flatnonzero(spans == -1)):
            if speed[a:b] @ kin.dt_node[a:b] >= 60:
                reject(a + np.argmax(speed[a:b]), reason, "turn", a, b - 1)

    for f_id in (0, 1):
        is_sup_f = glide_active & ~unavailable & (~sustained_both) & (sup_foot_all == f_id) & (~jump_guard_mask) & (~spin_guard_mask)
        for rot_sgn in (1.0, -1.0):
            fast_turn = is_sup_f & ((rot_sgn * b_omega_dps[:, f_id]) >= 200.0)
            td = np.diff(fast_turn.astype(int), prepend=0, append=0)
            spans = []
            for s, e in zip(np.flatnonzero(td == 1), np.flatnonzero(td == -1) - 1):
                s0 = max(0, s - 3)
                e0 = min(n - 1, e + 3)
                if not is_sup_f[s0 : e0 + 1].all():
                    s0, e0 = int(s), int(e)
                split = None
                # Propose lobe boundaries before naming the whole rotation.
                # Shorter continuous turns are compared again in resolve_actions.
                if e0 - s0 >= 5:
                    whole = body_motion(kin, phases, s0, e0, f_id, is_sup_f)
                    trace = loop_shape(be[s0:e0 + 1, f_id, 1, :2], dt_med)
                    split = rotation_boundary(t_phys, b_yaw_sm[:, f_id], b_omega_dps[:, f_id], s0, e0, whole, trace)
                if split is None:
                    spans.append((s0, e0, None))
                else:
                    boundary = dict(parent_states=[int(s0), int(e0)], boundary_pts=int(kin.pts[split]),
                                    transition=whole["transition"], transition_pts=whole["transition_pts"],
                                    valley_dps=round(abs(float(b_omega_dps[split, f_id])), 1))
                    spans.extend(((s0, split, boundary), (split, e0, boundary)))
            for s0, e0, boundary in spans:
                signed_deg = float(np.degrees(b_yaw_sm[e0, f_id] - b_yaw_sm[s0, f_id]))
                d_deg = abs(signed_deg)
                if d_deg < 110.0:
                    if d_deg >= 45:
                        reject((s0 + e0) // 2, "partial_rotation", "turn", s0, e0)
                    continue
                dur_t = max(float(t[e0] - t[s0]), 1e-4)
                dur_t_phys = max(float(t_phys[e0] - t_phys[s0]), 1e-4)
                disp_t = float(np.linalg.norm(be[e0, f_id, 1, :2] - be[s0, f_id, 1, :2]))
                t_mid = float(0.5 * (t_prog[s0] + t_prog[e0]))
                i_mid = int((s0 + e0) // 2)
                peak_dps = float(np.max(np.abs(b_omega_dps[s0 : e0 + 1, f_id])))
                mean_dps = d_deg / dur_t_phys
                mean_turn_kmh = float(spd_xy[s0 : e0 + 1].mean() * 3.6)

                om_core = np.abs(b_omega_dps[s0 : e0 + 1, f_id])
                core_idx = np.flatnonzero(om_core >= max(260.0, 0.40 * peak_dps))
                sc = s0 + int(core_idx[0]) if len(core_idx) else s0
                ec = s0 + int(core_idx[-1]) if len(core_idx) else e0

                pre_grounded = _contiguous_turn_arc(sc, -1, f_id, max_s=0.32)
                post_grounded = _contiguous_turn_arc(ec, +1, f_id, max_s=0.32)
                pre_dir_idx = pre_grounded if len(pre_grounded) >= 2 else np.arange(s0, min(e0 + 1, s0 + 3))
                post_dir_idx = post_grounded if len(post_grounded) >= 2 else np.arange(max(s0, e0 - 2), e0 + 1)

                (in_edge, in_fb, in_oi, c_in, _, _, q_in), entry = arc(
                    pre_dir_idx, f_id, incoming=True, contiguous=len(pre_grounded) >= 2)
                (out_edge, out_fb, out_oi, c_out, _, _, q_out), exit_ = arc(
                    post_dir_idx, f_id, incoming=False, contiguous=len(post_grounded) >= 2)

                fb_flip = (in_fb in ("F", "B")) and (out_fb in ("F", "B")) and (in_fb != out_fb)

                # Rule A: Pure tight-curve carving is NOT a turn
                path_hdg_deg = float(np.degrees(b_path_hdg[e0, f_id] - b_path_hdg[s0, f_id]))
                com_hdg_deg = float(np.degrees(com_path_hdg[e0] - com_path_hdg[s0]))
                rel_turn_deg = min(abs(signed_deg - path_hdg_deg), abs(signed_deg - com_hdg_deg))
                if d_deg < 300.0 and (not fb_flip) and mean_turn_kmh >= 4.0 and disp_t >= 0.40 and rel_turn_deg < 65.0:
                    reject(i_mid, "carve", "turn", s0, e0)
                    continue

                # Rule B: Hop takeoff pre-rotation belongs to that hop rather than a standalone turn
                post_glide_s = float(t[post_grounded[-1]] - t[ec]) if len(post_grounded) else 0.0
                if d_deg < 300.0 and post_glide_s < 0.09:
                    next_sl = slice(e0, min(n, int(np.searchsorted(t, t[e0] + 0.09, side="right"))))
                    if hop_mask[next_sl].any():
                        reject(i_mid, "hop_takeoff", "turn", s0, e0)
                        continue

                if "shallow_or_brief" in (q_in, q_out):
                    edge_quality = "shallow_or_brief"
                elif "los_ice_trace" in (q_in, q_out):
                    edge_quality = "los_ice_trace"
                elif q_in == "clear" and q_out == "clear":
                    edge_quality = "clear"
                else:
                    edge_quality = "partial_or_flat"
                curve_chg = bool(c_in != 0 and c_out != 0 and c_in != c_out)
                if in_oi in ("O", "I") and out_oi in ("O", "I"):
                    edge_chg = bool(in_oi != out_oi)
                else:
                    edge_chg = bool(fb_flip and (not curve_chg) and c_in != 0 and c_out != 0)

                is_low_exit_or_choreo = bool(
                    (post_spin_exit_mask[i_mid] and mean_turn_kmh < 6.5)
                    or (mean_turn_kmh < 4.5 and disp_t < 0.65 and d_deg >= 260.0)
                    or (t_mid < 3.0 and mean_turn_kmh < 5.0 and d_deg >= 260.0)
                )
                if (post_spin_exit_mask[i_mid] and is_low_exit_or_choreo and d_deg < 300
                        and not entry["contiguous"] and not exit_["contiguous"]):
                    reject(i_mid, "spin_exit", "turn", s0, e0)
                    continue
                shape = loop_shape(be[s0:e0 + 1, f_id, 1, :2], dt_med) if d_deg >= 300 else None
                motion = body_motion(kin, phases, s0, e0, f_id, is_sup_f)
                if d_deg >= 450 and peak_dps >= 650:
                    traveling_rotation(kin, phases, s0, e0, f_id, sup_foot_all, motion_break, motion)
                if is_low_exit_or_choreo:
                    kind = "multi_turn_or_pivot"
                elif d_deg >= 720.0 and peak_dps >= 650.0 and mean_dps >= 420.0 and mean_turn_kmh >= 5.0 and disp_t >= 0.75:
                    kind = "twizzle"
                elif d_deg >= 300.0:
                    same_fb_loop = (in_fb in ("F", "B")) and (in_fb == out_fb)
                    same_nonflat_oi = (
                        (in_oi in ("O", "I"))
                        and (in_oi == out_oi)
                    )
                    same_curve_rot = (c_in != 0) and (c_in == c_out) and ((np.sign(signed_deg) * c_in) > 0)
                    if (
                        d_deg <= 520.0
                        and mean_turn_kmh >= 3.6
                        and disp_t >= 0.35
                        and same_fb_loop
                        and same_nonflat_oi
                        and same_curve_rot
                        and shape["stable"]
                        and shape["signed_area_m2"] * signed_deg > 0
                    ):
                        kind = "loop"
                    elif mean_turn_kmh >= 4.2 and disp_t >= 0.40:
                        kind = "multi_turn_or_slow_twizzle"
                    else:
                        kind = "multi_turn_or_pivot"
                elif fb_flip and c_in != 0 and c_out != 0:
                    kind = turn_name(c_in, c_out, np.sign(signed_deg))
                else:
                    # A missing side cannot distinguish a bracket from a
                    # counter, or a three from a rocker. Keep the family below.
                    kind = "unclassified_turn"

                ev_dict = {
                    "frame": int(i_mid),
                    "core_states": [int(sc), int(ec)],
                    "t_prog_s": round(t_mid, 2),
                    "foot": "L" if f_id == 0 else "R",
                    "foot_mode": "one_foot",
                    "duration_s": round(dur_t, 2),
                    "turn_deg": round(d_deg, 0),
                    "direction": "CCW" if signed_deg > 0 else "CW",
                    "peak_dps": round(peak_dps, 0),
                    "mean_dps": round(mean_dps, 0),
                    "speed_kmh": round(mean_turn_kmh, 1),
                    "xy_m": [round(float(be[i_mid, f_id, 1, 0]), 2), round(float(be[i_mid, f_id, 1, 1]), 2)],
                    "entry_edge": in_edge,
                    "exit_edge": out_edge,
                    "edge_quality": edge_quality,
                    "kind": kind,
                    "edge_change_detected": edge_chg,
                    "curve_change_detected": curve_chg,
                }
                if boundary is not None:
                    ev_dict["segmentation"] = boundary
                interpret(ev_dict, entry, exit_, motion, shape)
                raw_turn_spans.append((s0, e0, f_id, ev_dict))

    # F2: Foot-change turns (Mohawk / Choctaw / flat step-turn)
    one_foot_ts = [item[3]["t_prog_s"] for item in raw_turn_spans]
    hop_ts = [h["t_prog_s"] for h in hops_and_leaps if h["air_status"] != "review"]
    foot_change_candidates: list[tuple[float, dict[str, Any]]] = []
    sf_change_idx = np.flatnonzero(sup_foot_all[1:] != sup_foot_all[:-1]) + 1
    context_candidates = []
    weak_rotations = set()
    barrier = motion_break | jump_guard_mask | spin_guard_mask | contact
    for k_sw in sf_change_idx:
        if not turn_ground[k_sw] or jump_guard_mask[k_sw] or spin_guard_mask[k_sw]:
            reject(k_sw, "jump" if jump_guard_mask[k_sw] else "spin" if spin_guard_mask[k_sw]
                   else "non_blade" if contact[k_sw] else "support_unseen" if leg_unknown[k_sw] else "off_ice")
            continue
        if not turn_ground[k_sw - 1:k_sw + 2].all() or kin.z_min[k_sw] >= 0.018:
            reject(k_sw, "off_ice")
            continue
        t_sw = float(t[k_sw])
        t_sw_prog = t_sw - t0
        if t_sw_prog < 1.5 or t_sw_prog > kin.total_dur_s - 1.2:
            reject(k_sw, "programme_boundary")
            continue
        if any(abs(ot - t_sw_prog) < 0.35 for ot in one_foot_ts):
            reject(k_sw, "near_one_foot_turn")
            continue
        f_pre = int(sup_foot_all[k_sw - 1])
        f_post = int(sup_foot_all[k_sw])
        pre_fc = transfer_arc(kin, sup_foot_all, turn_ground, b_omega_dps, k_sw, f_pre, -1)
        post_fc = transfer_arc(kin, sup_foot_all, turn_ground, b_omega_dps, k_sw, f_post, +1)
        if len(pre_fc) < 2 or len(post_fc) < 2:
            reject(k_sw, "missing_arc")
            continue
        dot_pre = float(np.median((b_fwd_xy_u[pre_fc, f_pre] * v_xy_u[pre_fc]).sum(axis=-1)))
        dot_post = float(np.median((b_fwd_xy_u[post_fc, f_post] * v_xy_u[post_fc]).sum(axis=-1)))
        if abs(dot_pre) < 0.40 or abs(dot_post) < 0.40 or (dot_pre * dot_post) >= 0.0:
            reject(k_sw, "no_travel_reversal")
            continue
        w_fc = np.flatnonzero((t >= t_sw - 0.36) & (t <= t_sw + 0.36))
        if len(w_fc) < 5:
            reject(k_sw, "missing_context")
            continue
        d_hip_fc = float(np.degrees(hip_yaw_sm[w_fc[-1]] - hip_yaw_sm[w_fc[0]]))
        pk_hip_fc = float(np.max(np.abs(hip_omega_dps[w_fc])))
        spd_fc = float(spd_xy[w_fc].mean() * 3.6)
        context_only = len(pre_fc) + len(post_fc) < 5
        if abs(d_hip_fc) < 95.0 or pk_hip_fc < 150.0 or spd_fc < 4.0:
            d_shoulder = float(np.degrees(phases[w_fc[-1], 1] - phases[w_fc[0], 1]))
            if (d_shoulder * d_hip_fc <= 0 or abs(d_shoulder) < 100 or abs(d_hip_fc) < 65
                    or min(abs(dot_pre), abs(dot_post)) < .75 or spd_fc < 4):
                weak_rotations.add(k_sw)
                reject(k_sw, "weak_rotation")
                continue
            context_only = True
        (in_e_fc, _, in_oi_fc, c_in_fc, _, _, q_in_fc), entry = arc(pre_fc, f_pre, incoming=True)
        (out_e_fc, _, out_oi_fc, c_out_fc, _, _, q_out_fc), exit_ = arc(post_fc, f_post, incoming=False)
        near_hop = any(abs(ht - t_sw_prog) < 0.35 for ht in hop_ts)
        if in_oi_fc in ("O", "I") and out_oi_fc in ("O", "I"):
            if in_oi_fc == out_oi_fc:
                fc_kind = "mohawk"
                fc_edge_chg = False
            else:
                fc_kind = "choctaw"
                fc_edge_chg = True
        else:
            if near_hop:
                reject(k_sw, "hop_takeoff")
                continue
            fc_kind = "step_turn_flat"
            fc_edge_chg = False
        if "shallow_or_brief" in (q_in_fc, q_out_fc):
            fc_edge_q = "shallow_or_brief"
        elif "los_ice_trace" in (q_in_fc, q_out_fc):
            fc_edge_q = "los_ice_trace"
        elif q_in_fc == "clear" and q_out_fc == "clear":
            fc_edge_q = "clear"
        else:
            fc_edge_q = "partial_or_flat"
        fc_curve_chg = bool(c_in_fc != 0 and c_out_fc != 0 and c_in_fc != c_out_fc)
        fc_ev = {
            "frame": int(k_sw),
            "t_prog_s": round(t_sw_prog, 2),
            "foot": f"{'L' if f_pre == 0 else 'R'}→{'L' if f_post == 0 else 'R'}",
            "foot_mode": "foot_change",
            "duration_s": round(float(t[w_fc[-1]] - t[w_fc[0]]), 2),
            "turn_deg": round(abs(d_hip_fc), 0),
            "direction": "CCW" if d_hip_fc > 0 else "CW",
            "peak_dps": round(pk_hip_fc, 0),
            "mean_dps": round(abs(d_hip_fc) / max(float(t[w_fc[-1]] - t[w_fc[0]]), 1e-4), 0),
            "speed_kmh": round(spd_fc, 1),
            "xy_m": [round(float(com[k_sw, 0]), 2), round(float(com[k_sw, 1]), 2)],
            "entry_edge": in_e_fc,
            "exit_edge": out_e_fc,
            "edge_quality": fc_edge_q,
            "kind": fc_kind,
            "edge_change_detected": fc_edge_chg,
            "curve_change_detected": fc_curve_chg,
        }
        fc_motion = body_motion(kin, phases, w_fc[0], w_fc[-1], None, turn_ground)
        interpret(fc_ev, entry, exit_, fc_motion)
        assess_transfer(kin, sup_foot_all, turn_ground, k_sw, fc_ev)
        if context_only:
            context_candidates.append(fc_ev)
        else:
            foot_change_candidates.append((pk_hip_fc, fc_ev))

    foot_change_events: list[dict[str, Any]] = []
    for _, fc_ev in sorted(foot_change_candidates, key=lambda x: -x[0]):
        if all(abs(fc_ev["t_prog_s"] - kept["t_prog_s"]) >= 0.45 for kept in foot_change_events):
            foot_change_events.append(fc_ev)
        else:
            reject(fc_ev["frame"], "duplicate_transfer", hypotheses=fc_ev["movement_hypotheses"])
    foot_change_events.sort(key=lambda x: x["t_prog_s"])

    one_foot_spans_sorted = sorted(raw_turn_spans, key=lambda x: x[3]["t_prog_s"])
    turn_events: list[dict[str, Any]] = sorted(
        [x[3] for x in one_foot_spans_sorted] + foot_change_events,
        key=lambda x: x["t_prog_s"],
    )

    for a, b, side, ev in one_foot_spans_sorted:
        ev.update(_turn_support(z_low, clear_L if side == 0 else clear_R, t_phys, a, b))
        if ev["foot_mode"] != "one_foot":
            ev["review_reasons"].append("support_unclear")
        elif ev["central_both_near_ice"]:
            ev["review_reasons"].append("possible_touch")
    for ev in turn_events:
        ii = int(ev["frame"])
        ev["source_pts"] = int(kin.pts[ii])
        ev["in_registered_step_sequence"] = any(
            a["range"][0] <= t[ii] <= a["range"][1] for a in events.get("step_sequences", [])
        )
        ev["review_only"] = True
        ev["tier"] = "T3"
        blocked = {"support_unclear", "bilateral_transfer", "transfer_unclear", "body_opposes",
                   "rotation_mismatch", "mixed_rotation"}
        if ev["kind"] != "twizzle":
            blocked.update(("short_arc", "unclear_edge", "direction_unclear", "window_conflict", "signal_conflict"))
        ev["is_difficult_candidate"] = bool(
            ev["kind"] in (*TURNS, "choctaw") and not contact[ii]
            and not blocked.intersection(ev["review_reasons"])
        )
    one_foot_clusters, sequence_reviews = review_sequences(kin, se, hop_mask, turn_events)

    # Revisit interrupted transfers after the primary pass. The extra
    # proposals must not displace a strict candidate or change its links.
    occupied = [e["frame"] for e in turn_events + hops_and_leaps]
    for k in sf_change_idx:
        if barrier[k] or any(abs(t_phys[k] - t_phys[j]) < .45 for j in occupied):
            continue
        ids = np.flatnonzero(abs(t_phys - t_phys[k]) <= .24)
        isolated = not leg_unknown[ids].any() and np.count_nonzero(np.diff(sup_foot_all[ids])) == 1
        # A clean change can finish rotating outside the short hip window.
        # Revisit only a measured reversal, using the longer settled arcs
        # and independent support on BOTH sides. Keep the first-pass reason.
        if isolated and k not in weak_rotations:
            continue
        sides = transfer_context(kin, se, phases, k, barrier)
        if sides is None:
            continue
        left, right = sides
        pre, post = int(sup_foot_all[k - 1]), int(sup_foot_all[k])
        _, entry = arc(left, pre, incoming=True)
        _, exit_ = arc(right, post, incoming=False)
        body = body_motion(kin, phases, left[0], right[-1], None, ~barrier)
        recovered = dict(frame=int(k), foot="LR"[pre] + "→" + "LR"[post], foot_mode="foot_change",
                         entry_edge=entry["edge"], exit_edge=exit_["edge"], kind="step_turn_flat",
                         t_prog_s=round(float(t_prog[k]), 2), direction=body["direction"],
                         turn_deg=abs(body["hip_deg"]), settled_support=True)
        interpret(recovered, entry, exit_, body)
        assess_transfer(kin, sup_foot_all, turn_ground, k, recovered)
        if isolated:
            recovered["extended_transfer"] = True
            transfer = recovered["transfer"]
            # Require at least a quarter turn of BOTH trunk axes over the
            # settled glides. Do not infer the second edge from the hip alone.
            sweep = np.degrees(phases[right[-1]] - phases[left[0]])
            if (np.min(abs(sweep)) < 90
                    or min(transfer["before_s"], transfer["after_s"]) < .10
                    or min(abs(entry["forward_dot"]), abs(exit_["forward_dot"])) < .75):
                continue
        if leg_unknown[ids].any():
            recovered["review_reasons"].append("support_unseen")
        context_candidates.append(recovered)
    recovered_events = []
    for ev in context_candidates:
        k = ev["frame"]
        if barrier[k] or any(abs(t_phys[k] - t_phys[j]) < .45 for j in occupied):
            reject(k, "duplicate_transfer", hypotheses=ev["movement_hypotheses"])
            continue
        ev.update(source_pts=int(kin.pts[k]), is_difficult_candidate=False, context_only=True,
                  in_registered_step_sequence=any(s["range"][0] <= t[k] <= s["range"][1]
                                                  for s in events.get("step_sequences", [])))
        if "transfer_unclear" not in ev["review_reasons"]:
            ev["review_reasons"].append("transfer_unclear")
        occupied.append(k)
        recovered_events.append(ev)

    proposals = sorted(turn_events + recovered_events, key=lambda e: e["frame"])
    actions = resolve_actions(kin, se, proposals, hops_and_leaps, phases, b_yaw_sm, b_omega_dps,
                              motion_break, contact, reject)

    turn_counts = {kind: 0 for kind in (
        *TURNS, "choctaw", "mohawk", "three_turn", "step_turn_flat", "two_foot_transition",
        "compound_turn", "multi_turn_or_slow_twizzle", "multi_turn_or_pivot", "unclassified_turn",
    )}
    for ev in turn_events:
        turn_counts[ev["kind"]] += 1
    hop_summary: dict[str, int] = {}
    for h_ev in hops_and_leaps:
        hk = str(h_ev["kind"])
        hop_summary[hk] = hop_summary.get(hk, 0) + 1
    difficult_turn_count = sum(1 for x in turn_events if x.get("is_difficult_candidate"))
    one_foot_turn_count = sum(1 for x in turn_events if x.get("foot_mode") == "one_foot")
    foot_change_turn_count = sum(1 for x in turn_events if x.get("foot_mode") == "foot_change")
    near_ice_count = sum(x.get("foot_mode") == "both_near_ice" for x in turn_events)
    unclear_count = sum(x.get("foot_mode") == "uncertain_support" for x in turn_events)
    contact_note = (
        f" + 双刀近冰 {near_ice_count} 次 + 支撑待定 {unclear_count} 次"
        if near_ice_count + unclear_count
        else ""
    )

    # F5: Adaptive Density-Based Footwork-Zone
    scored_jump_mask = np.zeros(n, dtype=bool)
    for fl_s in events.get("flights", []):
        if _classify_flight(str(fl_s.get("name", ""))) == "scored_jump":
            scored_jump_mask |= (t >= float(fl_s["takeoff"][0]) - 0.15) & (t <= float(fl_s["landing"][1]) + 0.15)

    fw_turn_ts = np.array(
        [x["t_prog_s"] for x in turn_events if x["kind"] != "multi_turn_or_pivot"],
        dtype=np.float64,
    )
    best_fw_cnt, best_fw_ta, best_fw_tb = 0, 0.0, 0.0
    reg_stsq = list(events.get("step_sequences", []))
    if reg_stsq:
        st0 = max(0.0, float(reg_stsq[0]["range"][0]) - t0)
        st1 = min(kin.total_dur_s, float(reg_stsq[0]["range"][1]) - t0)
        if st1 > st0 + 5.0:
            best_fw_ta, best_fw_tb = st0, st1
            best_fw_cnt = int(((fw_turn_ts >= st0) & (fw_turn_ts <= st1)).sum())
    elif len(fw_turn_ts) >= 6 and kin.total_dur_s >= 35.0:
        clusters_fw: list[list[float]] = [[float(fw_turn_ts[0])]]
        for tv in fw_turn_ts[1:]:
            tv_f = float(tv)
            prev_f = clusters_fw[-1][-1]
            m_between = (t_prog >= prev_f) & (t_prog <= tv_f)
            if (tv_f - prev_f) <= 8.2 and (not spin_mask[m_between].any()) and (not scored_jump_mask[m_between].any()):
                clusters_fw[-1].append(tv_f)
            else:
                clusters_fw.append([tv_f])
        for cl_ts in clusters_fw:
            ta_c = max(0.0, cl_ts[0] - 0.6)
            tb_c = min(kin.total_dur_s, cl_ts[-1] + 0.6)
            dur_c = tb_c - ta_c
            if dur_c > 46.0:
                sub_best_n, sub_ta = 0, ta_c
                cl_arr = np.asarray(cl_ts, dtype=np.float64)
                for ta_s in np.arange(ta_c, tb_c - 38.0 + 0.5, 1.0):
                    cn_s = int(((cl_arr >= ta_s) & (cl_arr <= ta_s + 38.0)).sum())
                    if cn_s > sub_best_n:
                        sub_best_n, sub_ta = cn_s, float(ta_s)
                ta_c, tb_c = sub_ta, min(kin.total_dur_s, sub_ta + 38.0)
                cnt_c = sub_best_n
            else:
                cnt_c = len(cl_ts)
            if cnt_c >= 6 and (tb_c - ta_c) >= 10.0 and cnt_c > best_fw_cnt:
                best_fw_cnt, best_fw_ta, best_fw_tb = cnt_c, ta_c, tb_c
    dense_fw_mask = (
        (t_prog >= best_fw_ta) & (t_prog <= best_fw_tb)
        if best_fw_cnt >= 6
        else np.zeros(n, dtype=bool)
    )

    # Exact Turn Core Masks
    one_foot_turn_core_mask = np.zeros(n, dtype=bool)
    turn_core_mask = np.zeros(n, dtype=bool)
    turn_wide_mask = np.zeros(n, dtype=bool)
    pad_1f_fr = max(int(round(0.06 / max(dt_med, 1e-6))), 2)
    for s_t, e_t, _, candidate in one_foot_spans_sorted:
        tmp = slice(max(0, s_t - pad_1f_fr), min(n, e_t + pad_1f_fr + 1))
        turn_core_mask[tmp] = True
        if candidate["foot_mode"] == "one_foot":
            one_foot_turn_core_mask[tmp] = True
        turn_wide_mask |= (t >= t[s_t] - 0.35) & (t <= t[e_t] + 0.35)
    turn_core_mask |= one_foot_turn_core_mask
    for fc_ev in foot_change_events:
        t_fc_src = float(fc_ev["t_prog_s"]) + t0
        turn_core_mask |= (t >= t_fc_src - 0.14) & (t <= t_fc_src + 0.14)
        turn_wide_mask |= (t >= t_fc_src - 0.35) & (t <= t_fc_src + 0.35)

    footwork_metric = _metric(
        len(turn_events), "turns", "T3",
        uncertainty=f"单足 {one_foot_turn_count} 次 + 换足 {foot_change_turn_count} 次{contact_note}（难度动作候选 {difficult_turn_count} 次 · 单足难度串 {len(one_foot_clusters)} 组）",
        definition="依据支撑、冰刀航向转动、入出方向和轨迹弧形推断的转体或换足候选。全片计数与接续步窗内候选分列。",
        inputs_priors="刚体支撑冰刀前后纵轴偏航角速度 + 接地入出刃向心/3D 融合倾角 + 轨迹曲率 (k_in, k_out) + 骨盆偏航。",
        uncertainty_basis="全身动作推测与执行候选分列。捻转难度候选要求刀轴净转至少 720°。组合检查同足连续三步、接刃、可能触冰及重复类型。原片复核干净刃、流畅性和首次尝试。",
        upgrade_path="结合多视角冰刀滚转角可将浅刃(<5°)换足/单足步法由 T3 提升至 T2。",
        extra={
            "turns_per_active_minute": round(len(turn_events) / max(kin.active_dur_s / 60.0, 1e-6), 1),
            "one_foot_turn_count": one_foot_turn_count,
            "foot_change_turn_count": foot_change_turn_count,
            "near_ice_turn_count": near_ice_count,
            "uncertain_support_turn_count": unclear_count,
            "difficult_candidate_count": difficult_turn_count,
            "step_sequence_candidate_count": sum(e["is_difficult_candidate"] and e["in_registered_step_sequence"] for e in turn_events),
            "one_foot_difficult_clusters": one_foot_clusters,
            "step_sequence_reviews": sequence_reviews,
            "classification_summary": turn_counts,
            "events": turn_events,
            "actions": actions,
            "context_candidates": recovered_events,
            "rejected_candidates": rejected,
            "hop_count": len(hops_and_leaps),
            "uncertain_air_count": sum(h["air_status"] == "review" for h in hops_and_leaps),
            "step_sequence_hop_count": sum(1 for h in hops_and_leaps if h["in_registered_step_sequence"]),
            "hop_summary": hop_summary,
            "hops_and_leaps": hops_and_leaps,
        },
    )

    return FootworkResult(
        turn_events=turn_events,
        hops_and_leaps=hops_and_leaps,
        one_foot_clusters=one_foot_clusters,
        one_foot_turn_core_mask=one_foot_turn_core_mask,
        turn_core_mask=turn_core_mask,
        turn_wide_mask=turn_wide_mask,
        dense_fw_mask=dense_fw_mask,
        best_fw_cnt=best_fw_cnt,
        best_fw_ta=best_fw_ta,
        best_fw_tb=best_fw_tb,
        reg_stsq=reg_stsq,
        footwork_metric=footwork_metric,
    )
