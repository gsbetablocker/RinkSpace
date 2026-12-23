"""Non-scored hop & choreographic jump detection and sub-classification (with non-blade ice contact guard)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .common import _classify_flight
from .kinematics import ProgrammeKinematics
from .skating_quality import SupportEdgeworkState


def non_blade_support(kin, *, pad=True):
    """Non-skating contacts, shared by hop detection and the turn veto."""
    t, dt_med, joints, events, n = kin.t, kin.dt_med, kin.joints, kin.events, kin.n
    # Exclude non-blade body support on ice (cartwheel / handstand / palm support / knee slide / ice split)
    min_knee_z = np.minimum(joints[:, 4, 2], joints[:, 5, 2])
    min_wrist_z = np.minimum(joints[:, 20, 2], joints[:, 21, 2])
    head_z = joints[:, 15, 2]
    pelvis_z = joints[:, 0, 2]
    body_ice_contact_mask = (
        kin.slides
        | (min_knee_z < 0.14)
        | (pelvis_z < 0.50)
        | (min_wrist_z < 0.25)
        | ((head_z < pelvis_z + 0.05) & (min_wrist_z < 0.35))
    )
    if not pad:
        # A low pose or a hand passing close to the ice is not proof of
        # support. Only direct contacts suppress a grounded turn.
        body_ice_contact_mask = kin.slides | (min_knee_z < .10) | (min_wrist_z < .12)
    margin = .12 if pad else 0.
    for ev_key in ("palm_support", "blades_off_during_hand_support", "knee_contacts"):
        for item in events.get(ev_key, []) or []:
            rng = item.get("range") if isinstance(item, dict) else item
            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                body_ice_contact_mask |= (t >= float(rng[0]) - margin) & (t <= float(rng[1]) + margin)
    pad_bc = max(1, int(round(0.10 / max(dt_med, 1e-6))))
    if pad and body_ice_contact_mask.any():
        bc_dil = body_ice_contact_mask.copy()
        for k_bc in np.flatnonzero(body_ice_contact_mask):
            bc_dil[max(0, k_bc - pad_bc) : min(n, k_bc + pad_bc + 1)] = True
        body_ice_contact_mask = bc_dil

    return body_ice_contact_mask


def detect_hops_and_leaps(
    kin: ProgrammeKinematics,
    se: SupportEdgeworkState,
    hip_yaw_sm: np.ndarray,
    *, rejected=None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect and sub-classify non-scored hops and choreographic jumps outside scored jumps/spins."""
    n = kin.n
    t = kin.t
    t_prog = kin.t_prog
    dt_med = kin.dt_med
    joints = kin.joints
    com = kin.com
    be = kin.be
    z_low = kin.z_low
    z_min = kin.z_min
    z_max = kin.z_max
    blade_pitch_deg = kin.blade_pitch_deg
    active_mask = kin.active_mask
    jump_guard_mask = kin.jump_guard_mask
    spin_mask = kin.spin_mask
    leg_unknown = kin.leg_unknown
    events = kin.events
    b_fwd_xy_u = se.b_fwd_xy_u
    v_xy_u = se.v_xy_u
    v_left = se.v_left
    los_depth_degraded = se.los_depth_degraded

    body_ice_contact_mask = non_blade_support(kin)

    geom_hop_raw = (
        active_mask
        & (~jump_guard_mask)
        & (~spin_mask)
        & (~leg_unknown)
        & (~body_ice_contact_mask)
        & (z_min >= 0.025)
    )
    ann_hop_raw = kin.short_air & (~jump_guard_mask) & (~spin_mask) & (~leg_unknown) & (~body_ice_contact_mask)
    # The jump guard covers *all* registered flights, including choreographic
    # ones. Restore those from their own brackets, once, on the motion axis.
    registered = np.zeros(n, dtype=bool)
    named = []
    for flight in events.get("flights", []):
        name = str(flight.get("name", ""))
        if _classify_flight(name) != "choreo_leap_or_hop":
            continue
        start, end = (float(np.mean(flight[key])) for key in ("takeoff", "landing"))
        span = (t >= start) & (t <= end)
        if not span.any() or (spin_mask[span] | body_ice_contact_mask[span]).any():
            continue
        registered |= span
        named.append((start, end, name))
    hop_union = geom_hop_raw | ann_hop_raw | registered

    hop_merged = hop_union.copy()
    hop_gaps = np.diff((~hop_merged).astype(int), prepend=0, append=0)
    for gs, ge in zip(np.flatnonzero(hop_gaps == 1), np.flatnonzero(hop_gaps == -1) - 1):
        if (gs > 0 and ge < n - 1 and float(kin.dt_node[gs:ge + 1].sum()) <= 0.08
                and not (jump_guard_mask | spin_mask | leg_unknown | body_ice_contact_mask)[gs:ge + 1].any()
                and not (z_min[gs:ge + 1] < 0.010).any()):
            hop_merged[gs : ge + 1] = True

    leg_L_vec = joints[:, 7] - joints[:, 1]
    leg_R_vec = joints[:, 8] - joints[:, 2]
    leg_L_u = leg_L_vec / np.maximum(np.linalg.norm(leg_L_vec, axis=-1, keepdims=True), 1e-6)
    leg_R_u = leg_R_vec / np.maximum(np.linalg.norm(leg_R_vec, axis=-1, keepdims=True), 1e-6)
    leg_split_deg = np.degrees(np.arccos(np.clip((leg_L_u * leg_R_u).sum(-1), -1.0, 1.0)))

    hops_and_leaps: list[dict[str, Any]] = []
    hop_mask = np.zeros(n, dtype=bool)
    dh = np.diff(hop_merged.astype(int), prepend=0, append=0)
    for hs, he in zip(np.flatnonzero(dh == 1), np.flatnonzero(dh == -1) - 1):
        span = slice(hs, he + 1)
        names = [name for start, end, name in named if start <= t[he] and end >= t[hs]]
        is_ann = bool(kin.short_air[span].any())
        dur_h = float(kin.dt_node[span].sum())
        pk_h = hs + int(np.argmax(z_min[hs : he + 1]))
        max_clear_m = float(z_min[pk_h])
        max_free_m = float(np.max(z_max[hs : he + 1]))
        pre_sl = slice(np.searchsorted(t, t[hs] - 0.16), hs + 1)
        post_sl = slice(he, np.searchsorted(t, t[he] + 0.16, side="right"))
        base_pelvis = min(float(np.min(joints[pre_sl, 0, 2])), float(np.min(joints[post_sl, 0, 2])))
        pelvis_rise_m = float(np.max(joints[hs : he + 1, 0, 2]) - base_pelvis)
        # Very short springs need both a release and a return, plus a rise
        # of the body. A high free leg alone cannot trigger this branch.
        rise_fall = max_clear_m - max(float(z_min[pre_sl].min()), float(z_min[post_sl].min()))
        short_spring = he - hs >= 2 and dur_h >= 0.055 and rise_fall >= 0.025
        if not names and not is_ann:
            if (dur_h < 0.075 and not short_spring) or max_clear_m < 0.030 or pelvis_rise_m < 0.045:
                if rejected is not None:
                    rejected(pk_h, "weak_release", "hop", hs, he)
                continue

        # Frame-rate-invariant takeoff approach gliding foot & landing foot
        to_app_idx = np.flatnonzero((t >= t[hs] - 0.24) & (t <= t[hs] - 0.03) & (~hop_merged) & (z_min < 0.035))
        if len(to_app_idx) == 0:
            to_app_idx = np.flatnonzero((t >= t[hs] - 0.24) & (t < t[hs]) & (~hop_merged))
        if len(to_app_idx) == 0:
            to_app_idx = np.array([max(0, hs - 1)], dtype=np.int64)

        zL_app = float(np.median(z_low[to_app_idx, 0]))
        zR_app = float(np.median(z_low[to_app_idx, 1]))
        pL_app = float(np.median(np.abs(blade_pitch_deg[to_app_idx, 0])))
        pR_app = float(np.median(np.abs(blade_pitch_deg[to_app_idx, 1])))
        if abs(zL_app - zR_app) < 0.015 and max(zL_app, zR_app) < 0.025 and abs(pL_app - pR_app) < 10.0:
            f_to = "both"
            g_fid = 0 if (zL_app + 0.001 * pL_app) <= (zR_app + 0.001 * pR_app) else 1
        elif zL_app < 0.030 and zR_app < 0.030 and abs(pL_app - pR_app) >= 10.0:
            g_fid = 0 if pL_app <= pR_app else 1
            f_to = "L" if g_fid == 0 else "R"
        else:
            g_fid = 0 if zL_app <= zR_app else 1
            f_to = "L" if g_fid == 0 else "R"

        la_post_all = np.flatnonzero((t > t[he]) & (t <= t[he] + 0.24) & (~hop_merged) & (z_min < 0.030))
        if len(la_post_all) == 0:
            la_post_all = np.flatnonzero((t > t[he]) & (t <= t[he] + 0.24) & (~hop_merged))
        if len(la_post_all) == 0:
            la_post_all = np.array([min(n - 1, he + 1)], dtype=np.int64)
        k_la_ref = int(la_post_all[0])
        if abs(z_low[k_la_ref, 0] - z_low[k_la_ref, 1]) < 0.015 and z_max[k_la_ref] < 0.025:
            f_la = "both"
            la_fid = 0 if z_low[k_la_ref, 0] <= z_low[k_la_ref, 1] else 1
        else:
            la_fid = 0 if z_low[k_la_ref, 0] <= z_low[k_la_ref, 1] else 1
            f_la = "L" if la_fid == 0 else "R"

        # Distinguish true non-gliding free-foot toe-pick strike from normal edge push-off roll-through
        pick_idx = np.flatnonzero((t >= t[hs] - 0.16) & (t <= t[hs]))
        if len(pick_idx) == 0:
            pick_idx = np.array([hs], dtype=np.int64)
        pick_L = bool(((blade_pitch_deg[pick_idx, 0] <= -22.0) & (z_low[pick_idx, 0] < 0.035)).any())
        pick_R = bool(((blade_pitch_deg[pick_idx, 1] <= -22.0) & (z_low[pick_idx, 1] < 0.035)).any())
        other_g = 1 - g_fid
        other_picked = pick_R if other_g == 1 else pick_L
        if f_to in ("L", "R"):
            is_toe_pick = bool(other_picked)
            pick_foot = ("R" if other_g == 1 else "L") if is_toe_pick else None
        else:
            if pick_L ^ pick_R:
                is_toe_pick = True
                pick_foot = "L" if pick_L else "R"
                g_fid = 1 if pick_L else 0
                f_to = "R" if pick_L else "L"
            else:
                is_toe_pick = False
                pick_foot = None

        to_dot = float(np.median((b_fwd_xy_u[to_app_idx, g_fid] * v_xy_u[to_app_idx]).sum(-1)))
        la_dot = float(np.median((b_fwd_xy_u[la_post_all, la_fid] * v_xy_u[la_post_all]).sum(-1)))
        to_fb = "F" if to_dot >= 0.0 else "B"
        la_fb = "F" if la_dot >= 0.0 else "B"

        air_w0, air_w1 = max(0, hs - 1), min(n - 1, he + 1)
        tot_w0 = int(np.searchsorted(t, t[hs] - 0.16, side="left"))
        tot_w1 = min(n - 1, int(np.searchsorted(t, t[he] + 0.08, side="right")))
        d_yaw_air = float(np.degrees(hip_yaw_sm[air_w1] - hip_yaw_sm[air_w0]))
        d_yaw_tot = float(np.degrees(hip_yaw_sm[tot_w1] - hip_yaw_sm[tot_w0]))
        d_yaw_eff = d_yaw_tot if (d_yaw_air * d_yaw_tot >= 0.0 and abs(d_yaw_tot) > abs(d_yaw_air)) else d_yaw_air
        abs_air = abs(d_yaw_air)
        abs_tot = abs(d_yaw_eff)
        rot_dir = "CCW" if d_yaw_eff > 25.0 else ("CW" if d_yaw_eff < -25.0 else "—")
        is_ccw = d_yaw_eff > 0.0

        max_split = float(np.max(leg_split_deg[hs : he + 1]))
        h_dist = float(np.linalg.norm(com[he, :2] - com[hs, :2]))
        foot_chg_h = bool(f_to in ("L", "R") and f_la in ("L", "R") and f_to != f_la)

        waltz_feet = (f_to == "L" and f_la == "R") if is_ccw else (f_to == "R" and f_la == "L")
        euler_feet = (f_to == "R" and f_la == "L") if is_ccw else (f_to == "L" and f_la == "R")
        loop_feet = (f_to == "R" and f_la == "R") if is_ccw else (f_to == "L" and f_la == "L")
        sal_feet = (f_to == "L" and f_la == "R") if is_ccw else (f_to == "R" and f_la == "L")
        toe_pick_is_toeloop = (pick_foot == ("L" if is_ccw else "R")) and (f_la == ("R" if is_ccw else "L"))
        toe_pick_is_flip_lutz = (pick_foot == ("R" if is_ccw else "L")) and (f_la == ("R" if is_ccw else "L"))
        compact_air = max_split < 80.0

        if (
            to_fb == "F" and la_fb == "B" and waltz_feet and (not is_toe_pick) and compact_air
            and 440.0 <= abs_tot <= 640.0 and abs_air >= 300.0 and dur_h >= 0.28 and max_clear_m >= 0.12
        ):
            h_kind = "single_axel"
        elif (
            to_fb == "F" and la_fb == "B" and waltz_feet and (not is_toe_pick) and compact_air
            and 130.0 <= abs_tot <= 250.0 and abs_air >= 70.0 and dur_h >= 0.20 and max_clear_m >= 0.08
        ):
            h_kind = "waltz_jump"
        elif (
            to_fb == "B" and la_fb == "B" and (not is_toe_pick) and compact_air
            and 270.0 <= abs_tot <= 430.0 and abs_air >= 180.0 and dur_h >= 0.20 and max_clear_m >= 0.08
            and (euler_feet or loop_feet or sal_feet)
        ):
            if euler_feet:
                h_kind = "euler_hop"
            elif loop_feet:
                h_kind = "single_loop"
            else:
                h_kind = "single_salchow"
        elif (
            to_fb == "B" and la_fb == "B" and is_toe_pick and compact_air
            and 270.0 <= abs_tot <= 430.0 and abs_air >= 180.0 and dur_h >= 0.20 and max_clear_m >= 0.08
            and (toe_pick_is_toeloop or toe_pick_is_flip_lutz)
        ):
            if toe_pick_is_toeloop:
                h_kind = "single_toe_loop"
            else:
                glide_f = 0 if is_ccw else 1
                g_pre = np.flatnonzero((t >= t[hs] - 0.35) & (t <= t[hs] - 0.04) & active_mask & (~leg_unknown))
                if len(g_pre) >= 3 and (~los_depth_degraded[g_pre]).mean() >= 0.35:
                    cv_g = com[g_pre] - be[g_pre, glide_f, 1]
                    bl_g = np.degrees(np.arctan2((cv_g * v_left[g_pre]).sum(-1), np.maximum(cv_g[:, 2], 0.1)))
                    bl_med = float(np.median(bl_g[~los_depth_degraded[g_pre]]))
                    s_g = 1.0 if glide_f == 0 else -1.0
                    if abs(bl_med) >= 6.0:
                        h_kind = "single_lutz" if (s_g * (-1.0) * bl_med) > 0.0 else "single_flip"
                    else:
                        h_kind = "single_toe_jump"
                else:
                    h_kind = "single_toe_jump"
        elif abs_tot >= 650.0 and abs_air >= 500.0 and dur_h >= 0.36 and max_clear_m >= 0.15:
            h_kind = "unannotated_multi_rev_jump"
        elif max_split >= 85.0 and dur_h >= 0.20:
            h_kind = "split_or_stag_leap"
        elif is_toe_pick and 110.0 <= abs_tot <= 265.0 and dur_h >= 0.14 and max_clear_m >= 0.05:
            h_kind = "half_toe_jump"
        elif dur_h >= 0.25 or max_clear_m >= 0.20 or max_free_m >= 0.50:
            h_kind = "choreo_leap"
        elif abs_tot >= 110.0 or abs_air >= 75.0:
            h_kind = "turning_hop"
        else:
            h_kind = "hop_step"

        in_stsq_h = any(a["range"][0] <= t[pk_h] <= a["range"][1] for a in events.get("step_sequences", []))
        weak_air = bool(he == hs or max_clear_m < .025 or leg_unknown[span].any())
        if not weak_air:
            hop_mask[hs : he + 1] = True
        hops_and_leaps.append({
            "frame": int(pk_h),
            "source_pts": int(kin.pts[pk_h]),
            "registered_names": names,
            "air_status": "review" if weak_air else "candidate",
            "evidence": (["registered"] if names else []) + (["motion_air"] if is_ann else [])
                        + (["geometry"] if (z_min[span] >= 0.025).any() else []),
            "sample_count": int(he - hs + 1),
            "review_reasons": (["short_air"] if dur_h < 0.075 or he == hs else [])
                              + (["low_clearance"] if max_clear_m < 0.025 else [])
                              + (["inferred_legs"] if leg_unknown[span].any() else []),
            "frame_range": [int(hs), int(he)],
            "t_prog_s": round(float(t_prog[pk_h]), 2),
            "duration_s": round(dur_h, 3),
            "kind": h_kind,
            "takeoff_foot": f_to,
            "landing_foot": f_la,
            "takeoff_fb": to_fb,
            "landing_fb": la_fb,
            "toe_pick_takeoff": is_toe_pick,
            "pick_foot": pick_foot,
            "foot": f"{f_to}→{f_la}" if f_to != f_la else f_to,
            "foot_change": foot_chg_h,
            "turn_deg": round(abs_tot, 0),
            "air_turn_deg": round(abs_air, 0),
            "direction": rot_dir,
            "max_split_deg": round(max_split, 0),
            "max_blade_clear_cm": round(max_clear_m * 100.0, 1),
            "max_free_blade_cm": round(max_free_m * 100.0, 1),
            "pelvis_rise_cm": round(pelvis_rise_m * 100.0, 1),
            "horizontal_dist_m": round(h_dist, 2),
            "xy_m": [round(float(com[pk_h, 0]), 2), round(float(com[pk_h, 1]), 2)],
            "in_registered_step_sequence": in_stsq_h,
            "source_annotated": bool(names),
        })

    return hops_and_leaps, hop_mask
