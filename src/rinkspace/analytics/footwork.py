"""One-foot/foot-change turns, difficult clusters, non-scored choreo jumps/hops, and dense footwork window."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .common import GRAVITY_M_S2, _classify_flight, _metric, _turn_support
from .hops import detect_hops_and_leaps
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
    dt_node = kin.dt_node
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
    one_foot_any = se.one_foot_any
    b_fwd_3d = se.b_fwd_3d
    runner_up = se.runner_up
    b_fwd_xy_u = se.b_fwd_xy_u
    v_xy_u = se.v_xy_u
    v_left = se.v_left
    has_3d_boot_roll = se.has_3d_boot_roll
    los_depth_degraded = se.los_depth_degraded
    b_yaw = se.b_yaw

    b_yaw_sm = gaussian_filter1d(b_yaw, sigma=max(0.03 / dt_med, 1.0), axis=0)
    b_omega_dps = np.degrees(np.gradient(b_yaw_sm, t_phys, axis=0))
    hip_yaw_sm = gaussian_filter1d(kin.hip_yaw, sigma=max(0.03 / dt_med, 1.0))
    hip_omega_dps = np.degrees(np.gradient(hip_yaw_sm, t_phys))

    hops_and_leaps, hop_mask = detect_hops_and_leaps(kin, se, hip_yaw_sm)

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
            if (not active_mask[k_cur]) or flight_mask[k_cur] or spin_mask[k_cur] or leg_unknown[k_cur] or slides[k_cur]:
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

    def _turn_arc_context(idx_arr: np.ndarray, f_id: int) -> tuple[str, str, str, int, float, float, str]:
        if len(idx_arr) == 0:
            return "NA", "?", "?", 0, 0.0, 0.0, "empty"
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

        k_blade, lean_blade, _ = _local_arc_curvature(be[idx_arr, f_id, 1, :2], t_phys[idx_arr])
        k_com_loc, lean_com, _ = _local_arc_curvature(com[idx_arr, :2], t_phys[idx_arr])
        k_sm_med = float(np.median(kappa[idx_arr])) if len(idx_arr) >= 2 else 0.0
        lean_sm_med = float(np.median(lean_theory_deg[idx_arr])) if len(idx_arr) >= 2 else 0.0

        c_sgn = 0
        eff_lean = 0.0
        k_eff = k_blade if abs(k_blade) >= 0.05 else k_com_loc
        edge_q = "flat"

        has_non_los = (non_los_cnt >= 2) or (non_los_frac >= 0.35)
        if has_non_los and abs(lean_non_los) >= 5.0:
            c_sgn = 1 if lean_non_los > 0.0 else -1
            eff_lean = lean_non_los
            edge_q = "clear"
        elif has_non_los:
            nl_vals = geom_l[non_los]
            same_pos = float((nl_vals > 0.0).mean()) if len(nl_vals) else 0.0
            same_neg = float((nl_vals < 0.0).mean()) if len(nl_vals) else 0.0
            p75_abs = float(np.percentile(np.abs(nl_vals), 75)) if len(nl_vals) >= 3 else 0.0
            max_abs = float(np.max(np.abs(nl_vals))) if len(nl_vals) >= 3 else 0.0
            if (max(same_pos, same_neg) >= 0.75 and p75_abs >= 5.0) or (max(same_pos, same_neg) >= 0.85 and max_abs >= 6.0):
                c_sgn = 1 if same_pos > same_neg else -1
                eff_lean = float(c_sgn) * max(p75_abs, 0.7 * max_abs)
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
                    k_eff = k_blade
                    edge_q = "shallow_or_brief"
                elif abs(k_com_loc) >= 0.08 and abs(lean_com) >= 6.0 and _lean_agrees(k_com_loc):
                    c_sgn = 1 if k_com_loc > 0.0 else -1
                    eff_lean = lean_com
                    k_eff = k_com_loc
                    edge_q = "shallow_or_brief"
                elif abs(k_sm_med) >= 0.12 and abs(lean_sm_med) >= 8.0 and _lean_agrees(k_sm_med):
                    c_sgn = 1 if k_sm_med > 0.0 else -1
                    eff_lean = lean_sm_med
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
                k_eff = k_blade
                edge_q = "los_ice_trace"
            elif com_ok and (not com_contra_deep):
                c_sgn = 1 if k_com_loc > 0.0 else -1
                eff_lean = lean_com
                k_eff = k_com_loc
                edge_q = "los_ice_trace"
            elif deep_coherent_3d:
                c_sgn = 1 if bl_all > 0.0 else -1
                eff_lean = lean_all_3d
                edge_q = "los_ice_trace"
            else:
                edge_q = "short_or_flat"

        if c_sgn == 0:
            oi_l = "f"
        else:
            oi_l = "O" if (s_foot_l * s_dir_l * float(c_sgn)) > 0.0 else "I"
        return f"{side_l}{fb_l}{oi_l}", fb_l, oi_l, c_sgn, eff_lean, k_eff, edge_q

    raw_turn_spans: list[tuple[int, int, int, dict[str, Any]]] = []
    turn_ground = glide_active if exposure_camera is not None else active_mask
    b_path_hdg = np.zeros((n, 2), dtype=np.float64)
    for _fi in (0, 1):
        _bp = gaussian_filter1d(be[:, _fi, 1, :2], sigma=max(0.06 / dt_med, 1.0), axis=0)
        _bv = np.gradient(_bp, t_phys, axis=0)
        b_path_hdg[:, _fi] = np.unwrap(np.arctan2(_bv[:, 1], _bv[:, 0]))
    com_path_hdg = np.unwrap(np.arctan2(kin.vel_sm[:, 1], kin.vel_sm[:, 0]))

    for f_id in (0, 1):
        is_sup_f = glide_active & (~sustained_both) & (sup_foot_all == f_id) & (~jump_guard_mask) & (~spin_guard_mask)
        for rot_sgn in (1.0, -1.0):
            fast_turn = is_sup_f & ((rot_sgn * b_omega_dps[:, f_id]) >= 200.0)
            td = np.diff(fast_turn.astype(int), prepend=0, append=0)
            for s, e in zip(np.flatnonzero(td == 1), np.flatnonzero(td == -1) - 1):
                s0 = max(0, s - 3)
                e0 = min(n - 1, e + 3)
                if not is_sup_f[s0 : e0 + 1].all():
                    s0, e0 = int(s), int(e)
                signed_deg = float(np.degrees(b_yaw_sm[e0, f_id] - b_yaw_sm[s0, f_id]))
                d_deg = abs(signed_deg)
                if d_deg < 110.0:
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

                in_edge, in_fb, in_oi, c_in, lean_in, k_in, q_in = _turn_arc_context(pre_dir_idx, f_id)
                out_edge, out_fb, out_oi, c_out, lean_out, k_out, q_out = _turn_arc_context(post_dir_idx, f_id)

                fb_flip = (in_fb in ("F", "B")) and (out_fb in ("F", "B")) and (in_fb != out_fb)

                # Rule A: Pure tight-curve carving is NOT a turn
                path_hdg_deg = float(np.degrees(b_path_hdg[e0, f_id] - b_path_hdg[s0, f_id]))
                com_hdg_deg = float(np.degrees(com_path_hdg[e0] - com_path_hdg[s0]))
                rel_turn_deg = min(abs(signed_deg - path_hdg_deg), abs(signed_deg - com_hdg_deg))
                if d_deg < 300.0 and (not fb_flip) and mean_turn_kmh >= 4.0 and disp_t >= 0.40 and rel_turn_deg < 65.0:
                    continue

                # Rule B: Hop takeoff pre-rotation belongs to that hop rather than a standalone turn
                post_glide_s = float(t[post_grounded[-1]] - t[ec]) if len(post_grounded) else 0.0
                if d_deg < 300.0 and post_glide_s < 0.09:
                    next_sl = slice(e0, min(n, int(np.searchsorted(t, t[e0] + 0.09, side="right"))))
                    if hop_mask[next_sl].any():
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
                is_difficult_isu = False
                if is_low_exit_or_choreo:
                    kind = "multi_turn_or_pivot"
                    t_tier = "T3"
                elif d_deg >= 720.0 and peak_dps >= 650.0 and mean_dps >= 420.0 and mean_turn_kmh >= 5.0 and disp_t >= 0.75:
                    kind = "twizzle"
                    t_tier = "T2"
                    is_difficult_isu = True
                elif d_deg >= 300.0:
                    same_fb_loop = (in_fb in ("F", "B")) and (in_fb == out_fb)
                    same_nonflat_oi = (
                        (in_oi in ("O", "I"))
                        and (in_oi == out_oi)
                        and (q_in != "los_ice_trace")
                        and (q_out != "los_ice_trace")
                    )
                    same_curve_rot = (c_in != 0) and (c_in == c_out) and ((np.sign(signed_deg) * c_in) > 0)
                    peak_k_loop = float(np.max(np.abs(kappa[s0 : e0 + 1]))) if e0 >= s0 else 0.0
                    min_v_loop = float(np.min(spd_xy[s0 : e0 + 1])) if e0 >= s0 else 0.0
                    edge_v_loop = max(float(spd_xy[s0]), float(spd_xy[e0]), 1e-3)
                    has_loop_cusp = (peak_k_loop >= 0.14) or (min_v_loop <= 0.92 * edge_v_loop)
                    if (
                        d_deg <= 520.0
                        and mean_turn_kmh >= 3.6
                        and disp_t >= 0.35
                        and same_fb_loop
                        and same_nonflat_oi
                        and same_curve_rot
                        and has_loop_cusp
                    ):
                        kind = "loop"
                        t_tier = "T2"
                        is_difficult_isu = True
                    elif mean_turn_kmh >= 4.2 and disp_t >= 0.40:
                        kind = "multi_turn_or_slow_twizzle"
                        t_tier = "T3"
                    else:
                        kind = "multi_turn_or_pivot"
                        t_tier = "T3"
                elif fb_flip and c_in != 0 and c_out != 0:
                    with_in = (np.sign(signed_deg) * c_in) > 0
                    if c_in == c_out:
                        kind = "three_turn" if with_in else "bracket"
                        is_difficult_isu = kind == "bracket"
                    else:
                        kind = "rocker" if with_in else "counter"
                        is_difficult_isu = True
                    t_tier = "T2"
                elif fb_flip and c_in != 0:
                    with_in = (np.sign(signed_deg) * c_in) > 0
                    kind = "three_turn" if with_in else "bracket"
                    is_difficult_isu = kind == "bracket"
                    t_tier = "T3"
                elif fb_flip and c_out != 0:
                    with_out = (np.sign(signed_deg) * c_out) > 0
                    kind = "three_turn" if with_out else "bracket"
                    is_difficult_isu = False
                    t_tier = "T3"
                else:
                    kind = "unclassified_turn"
                    t_tier = "T3"

                ev_dict = {
                    "frame": int(i_mid),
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
                    "is_difficult_isu": is_difficult_isu,
                    "edge_change_detected": edge_chg,
                    "curve_change_detected": curve_chg,
                    "tier": t_tier,
                }
                raw_turn_spans.append((s0, e0, f_id, ev_dict))

    # F2: Foot-change turns (Mohawk / Choctaw / flat step-turn)
    one_foot_ts = [item[3]["t_prog_s"] for item in raw_turn_spans]
    hop_ts = [h["t_prog_s"] for h in hops_and_leaps]
    foot_change_candidates: list[tuple[float, dict[str, Any]]] = []
    sf_change_idx = np.flatnonzero(sup_foot_all[1:] != sup_foot_all[:-1]) + 1
    for k_sw in sf_change_idx:
        if not (turn_ground[k_sw] and (not jump_guard_mask[k_sw]) and (not spin_guard_mask[k_sw])):
            continue
        if exposure_camera is not None and not turn_ground[max(k_sw - 1, 0) : k_sw + 2].all():
            continue
        t_sw = float(t[k_sw])
        t_sw_prog = t_sw - t0
        if t_sw_prog < 1.5 or t_sw_prog > kin.total_dur_s - 1.2:
            continue
        if any(abs(ot - t_sw_prog) < 0.35 for ot in one_foot_ts):
            continue
        f_pre = int(sup_foot_all[k_sw - 1])
        f_post = int(sup_foot_all[k_sw])
        k_pre_start = int(np.searchsorted(t, t_sw - 0.08, side="right")) - 1
        k_post_start = int(np.searchsorted(t, t_sw + 0.08, side="left"))
        pre_fc = _contiguous_turn_arc(min(k_pre_start + 1, int(k_sw)), -1, f_pre, max_s=0.36, stop_omega_dps=320.0)
        post_fc = _contiguous_turn_arc(max(k_post_start - 1, int(k_sw) - 1), +1, f_post, max_s=0.36, stop_omega_dps=320.0)
        if len(pre_fc) < 3:
            pre_fc = np.flatnonzero((t >= t_sw - 0.38) & (t <= t_sw - 0.04) & turn_ground & (sup_foot_all == f_pre))
        if len(post_fc) < 3:
            post_fc = np.flatnonzero((t >= t_sw + 0.04) & (t <= t_sw + 0.38) & turn_ground & (sup_foot_all == f_post))
        if len(pre_fc) < 2 or len(post_fc) < 2 or (len(pre_fc) + len(post_fc)) < 5:
            continue
        dot_pre = float(np.median((b_fwd_xy_u[pre_fc, f_pre] * v_xy_u[pre_fc]).sum(axis=-1)))
        dot_post = float(np.median((b_fwd_xy_u[post_fc, f_post] * v_xy_u[post_fc]).sum(axis=-1)))
        if abs(dot_pre) < 0.40 or abs(dot_post) < 0.40 or (dot_pre * dot_post) >= 0.0:
            continue
        w_fc = np.flatnonzero((t >= t_sw - 0.36) & (t <= t_sw + 0.36))
        if len(w_fc) < 5:
            continue
        d_hip_fc = float(np.degrees(hip_yaw_sm[w_fc[-1]] - hip_yaw_sm[w_fc[0]]))
        pk_hip_fc = float(np.max(np.abs(hip_omega_dps[w_fc])))
        spd_fc = float(spd_xy[w_fc].mean() * 3.6)
        if abs(d_hip_fc) < 95.0 or pk_hip_fc < 150.0 or spd_fc < 4.0:
            continue
        in_e_fc, _, in_oi_fc, c_in_fc, lean_in_fc, _, q_in_fc = _turn_arc_context(pre_fc, f_pre)
        out_e_fc, _, out_oi_fc, c_out_fc, lean_out_fc, _, q_out_fc = _turn_arc_context(post_fc, f_post)
        near_hop = any(abs(ht - t_sw_prog) < 0.35 for ht in hop_ts)
        if in_oi_fc in ("O", "I") and out_oi_fc in ("O", "I"):
            if in_oi_fc == out_oi_fc:
                fc_kind = "mohawk"
                fc_edge_chg = False
                fc_diff = False
            else:
                fc_kind = "choctaw"
                fc_edge_chg = True
                fc_diff = True
            fc_tier = "T2"
        else:
            if near_hop:
                continue
            fc_kind = "step_turn_flat"
            fc_edge_chg = False
            fc_diff = False
            fc_tier = "T3"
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
            "is_difficult_isu": fc_diff,
            "edge_change_detected": fc_edge_chg,
            "curve_change_detected": fc_curve_chg,
            "tier": fc_tier,
        }
        foot_change_candidates.append((pk_hip_fc, fc_ev))

    foot_change_events: list[dict[str, Any]] = []
    for _, fc_ev in sorted(foot_change_candidates, key=lambda x: -x[0]):
        if all(abs(fc_ev["t_prog_s"] - kept["t_prog_s"]) >= 0.45 for kept in foot_change_events):
            foot_change_events.append(fc_ev)
    foot_change_events.sort(key=lambda x: x["t_prog_s"])

    one_foot_spans_sorted = sorted(raw_turn_spans, key=lambda x: x[3]["t_prog_s"])
    turn_events: list[dict[str, Any]] = sorted(
        [x[3] for x in one_foot_spans_sorted] + foot_change_events,
        key=lambda x: x["t_prog_s"],
    )

    if exposure_camera is not None and kin.contact_geometry == "steel_and_pick_vertices":
        for a, b, side, ev in one_foot_spans_sorted:
            ev.update(_turn_support(z_low, clear_L if side == 0 else clear_R, t_phys, a, b))
            if ev["foot_mode"] != "one_foot":
                ev["is_difficult_isu"] = False
    for ev in turn_events:
        ii = int(ev["frame"])
        ev["in_registered_step_sequence"] = any(
            a["range"][0] <= t[ii] <= a["range"][1] for a in events.get("step_sequences", [])
        )
        ev["review_only"] = True
        ev["tier"] = "T3"
        eq_ev = ev.get("edge_quality", "partial_or_flat")
        if ev["kind"] in ("twizzle", "loop"):
            reliable = not leg_unknown[ii]
        else:
            reliable = (not leg_unknown[ii]) and (eq_ev in ("clear", "los_ice_trace", "shallow_or_brief"))
        if ev["foot_mode"] == "one_foot":
            reliable = reliable and one_foot_any[ii]
        ev["is_difficult_candidate"] = bool(ev.pop("is_difficult_isu") and reliable)

    difficult_1f_kinds = {"rocker", "counter", "bracket", "loop", "twizzle"}
    one_foot_clusters: list[dict[str, Any]] = []
    diff_1f_items = [
        item for item in one_foot_spans_sorted
        if item[3]["kind"] in difficult_1f_kinds
        and item[3]["is_difficult_candidate"]
        and item[3]["in_registered_step_sequence"]
    ]
    ci_cl = 0
    while ci_cl < len(diff_1f_items):
        chain_cl = [diff_1f_items[ci_cl]]
        while ci_cl + 1 < len(diff_1f_items):
            nxt_item = diff_1f_items[ci_cl + 1]
            prev_s0, prev_e0, prev_f, _ = chain_cl[-1]
            nxt_s0, nxt_e0, nxt_f, _ = nxt_item
            gap_s = float(t[nxt_s0] - t[prev_e0])
            if nxt_f != prev_f or gap_s > 3.5 or gap_s < -0.1:
                break
            other_f = 1 - prev_f
            if nxt_s0 > prev_e0 + 1:
                mid_sl = slice(prev_e0 + 1, nxt_s0)
                other_sup_s = float(dt_node[mid_sl][sup_foot_all[mid_sl] == other_f].sum())
                if other_sup_s >= 0.12 or spin_mask[mid_sl].any() or flight_mask[mid_sl].any():
                    break
            chain_cl.append(nxt_item)
            ci_cl += 1
        if len(chain_cl) >= 3 and len({item[3]["kind"] for item in chain_cl}) >= 3:
            s_first = chain_cl[0][0]
            e_last = chain_cl[-1][1]
            seq_labels = [f"{it[3]['entry_edge']} {it[3]['kind']}" for it in chain_cl]
            distinct_types = sorted({it[3]["kind"] for it in chain_cl})
            one_foot_clusters.append({
                "foot": "L" if chain_cl[0][2] == 0 else "R",
                "frame_range": [int(s_first), int(e_last)],
                "t_prog_range": [round(float(t_prog[s_first]), 2), round(float(t_prog[e_last]), 2)],
                "duration_s": round(float(t[e_last] - t[s_first]), 2),
                "count": len(chain_cl),
                "distinct_types": distinct_types,
                "sequence": seq_labels,
                "mean_kmh": round(float(spd_xy[s_first : e_last + 1].mean() * 3.6), 1),
            })
        ci_cl += 1

    turn_counts = {
        "twizzle": sum(1 for x in turn_events if x["kind"] == "twizzle"),
        "loop": sum(1 for x in turn_events if x["kind"] == "loop"),
        "rocker": sum(1 for x in turn_events if x["kind"] == "rocker"),
        "counter": sum(1 for x in turn_events if x["kind"] == "counter"),
        "bracket": sum(1 for x in turn_events if x["kind"] == "bracket"),
        "three_turn": sum(1 for x in turn_events if x["kind"] == "three_turn"),
        "choctaw": sum(1 for x in turn_events if x["kind"] == "choctaw"),
        "mohawk": sum(1 for x in turn_events if x["kind"] == "mohawk"),
        "step_turn_flat": sum(1 for x in turn_events if x["kind"] == "step_turn_flat"),
        "multi_turn_or_slow_twizzle": sum(1 for x in turn_events if x["kind"] == "multi_turn_or_slow_twizzle"),
        "multi_turn_or_pivot": sum(1 for x in turn_events if x["kind"] == "multi_turn_or_pivot"),
        "unclassified_turn": sum(1 for x in turn_events if x["kind"] == "unclassified_turn"),
    }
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
        uncertainty_basis="Twizzle 检测窗要求净角至少 720°，连续串筛选至少三种难度转体。完成质量、干净刃及规则计数需人工判断。",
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
            "classification_summary": turn_counts,
            "events": turn_events,
            "hop_count": len(hops_and_leaps),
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
