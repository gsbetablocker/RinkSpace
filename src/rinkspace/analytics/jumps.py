"""Scored jump & combination biomechanics, ballistic air fits, LOS uncertainty, and T4 boundary probes."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from .common import (
    GRAVITY_M_S2,
    _classify_flight,
    _interp_vec,
    _jump_element_titles,
    _metric,
    _neutral_jump_code,
    _neutral_single_jump_code,
    _nominal_jump_revolutions,
    _parse_isu_jump,
    _refine_flight_boundary_time,
    _round,
)
from .footwork import FootworkResult
from .footwork_terms import HOPS, named_hop
from .kinematics import ProgrammeKinematics
from .skating_quality import SkatingQualityResult, SupportEdgeworkState


def analyze_jumps(
    kin: ProgrammeKinematics,
    se: SupportEdgeworkState,
    fw: FootworkResult,
    sq: SkatingQualityResult,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Analyze registered flights and aggregate scored combinations into `jump_elements`."""
    n = kin.n
    t = kin.t
    t0 = kin.t0
    t_phys = kin.t_phys
    dt_med = kin.dt_med
    native_fps = kin.native_fps
    joints = kin.joints
    com = kin.com
    I_zz = kin.I_zz
    be = kin.be
    O_sk = kin.O_sk
    spd_xy = kin.spd_xy
    vel_sm = kin.vel_sm
    hip_yaw = kin.hip_yaw
    sh_yaw = kin.sh_yaw
    omega_hip_rps = kin.omega_hip_rps
    spin_mask = kin.spin_mask
    stream_drops = kin.stream_drops
    lower_inferred = kin.lower_inferred
    suspect = kin.suspect
    review_mask = kin.review_mask
    speed_ok = kin.speed_ok
    leg_unknown = kin.leg_unknown
    z_low = kin.z_low
    z_mid = kin.z_mid
    z_min = kin.z_min
    camera_centers_m = kin.camera_centers_m
    runner_up = se.runner_up
    b_fwd_3d = se.b_fwd_3d
    v_xy_u = se.v_xy_u
    b_yaw = se.b_yaw
    turn_events = fw.turn_events
    valid_cross = sq.valid_cross
    debounced_foot_switches_t = sq.debounced_foot_switches_t
    knee_flex_L = sq.knee_flex_L
    knee_flex_R = sq.knee_flex_R

    flights_raw = list(kin.events.get("flights", []))
    flights_raw.sort(key=lambda fl: float(fl["takeoff"][0]))
    combo_groups: list[str | None] = [None] * len(flights_raw)
    combo_pos: list[int] = [1] * len(flights_raw)
    combo_gap_prev_s: list[float | None] = [None] * len(flights_raw)
    k_c = 0
    while k_c < len(flights_raw):
        if _classify_flight(flights_raw[k_c]["name"]) != "scored_jump":
            k_c += 1
            continue
        chain = [k_c]
        grp_head = str(flights_raw[k_c].get("group") or flights_raw[k_c].get("combo_group") or "").strip()
        while chain[-1] + 1 < len(flights_raw):
            nxt = chain[-1] + 1
            if _classify_flight(flights_raw[nxt]["name"]) != "scored_jump":
                break
            grp_nxt = str(flights_raw[nxt].get("group") or flights_raw[nxt].get("combo_group") or "").strip()
            if grp_head and grp_nxt:
                if grp_head == grp_nxt:
                    chain.append(nxt)
                    continue
                break
            t_prev_end = float(flights_raw[chain[-1]]["landing"][1])
            t_nxt_start = float(flights_raw[nxt]["takeoff"][0])
            gap = t_nxt_start - t_prev_end
            m_inter = (t >= t_prev_end) & (t <= t_nxt_start)
            has_inter_spin = bool(spin_mask[m_inter].any()) if m_inter.any() else False
            if -1e-6 <= gap <= (2.0 + 1e-6) and (not has_inter_spin):
                chain.append(nxt)
            else:
                break
        if len(chain) >= 2:
            grp_name = str(
                flights_raw[chain[0]].get("group")
                or flights_raw[chain[0]].get("combo_group")
                or "+".join(str(flights_raw[c]["name"]) for c in chain)
            )
            for pos_i, c_idx in enumerate(chain):
                combo_groups[c_idx] = grp_name
                combo_pos[c_idx] = pos_i + 1
                if pos_i > 0:
                    prev_la_m = 0.5 * (float(flights_raw[chain[pos_i - 1]]["landing"][0]) + float(flights_raw[chain[pos_i - 1]]["landing"][1]))
                    cur_to_m = 0.5 * (float(flights_raw[c_idx]["takeoff"][0]) + float(flights_raw[c_idx]["takeoff"][1]))
                    combo_gap_prev_s[c_idx] = max(0.0, cur_to_m - prev_la_m)
        elif grp_head:
            combo_groups[k_c] = grp_head
        k_c = chain[-1] + 1

    prior_element_ends_t: list[float] = [float(sp_iv["source_range_s"][1]) for sp_iv in kin.spin_intervals]
    com_fast_xy = kin.smooth_phys(com[:, :2], 0.04)
    spd_fast_xy = kin.smooth_phys(np.linalg.norm(np.gradient(com_fast_xy, t_phys, axis=0), axis=-1), 0.04)

    jumps_out: list[dict[str, Any]] = []
    for idx_f, fl in enumerate(flights_raw):
        name = str(fl["name"])
        cat = _classify_flight(name)
        t0_a, t0_b = float(fl["takeoff"][0]), float(fl["takeoff"][1])
        t1_a, t1_b = float(fl["landing"][0]), float(fl["landing"][1])

        t_to, to_subframe = _refine_flight_boundary_time(t, z_min, t0_a, t0_b, rising=True, z_thr=0.010)
        t_la, la_subframe = _refine_flight_boundary_time(t, z_min, t1_a, t1_b, rising=False, z_thr=0.010)
        t_to_phys = float(np.interp(t_to, t, t_phys))
        t_la_phys = float(np.interp(t_la, t, t_phys))
        T = t_la_phys - t_to_phys
        boundary_scenarios = {}
        for mm in (5, 10, 15, 20):
            a_to, ok_to = _refine_flight_boundary_time(t, z_min, t0_a, t0_b, rising=True, z_thr=mm / 1000)
            a_la, ok_la = _refine_flight_boundary_time(t, z_min, t1_a, t1_b, rising=False, z_thr=mm / 1000)
            boundary_scenarios[str(mm)] = round(a_la - a_to, 4) if ok_to and ok_la else None
        near_flight = (t >= t0_a - 0.04) & (t <= t1_b + 0.04)
        review_reasons = [
            reason
            for reason, mask in (
                ("image_step", stream_drops),
                ("visibility", lower_inferred),
                ("identity", suspect),
                ("local_pose", review_mask),
            )
            if mask[near_flight].any()
        ]
        if not (to_subframe and la_subframe):
            review_reasons.append("no_clear_crossing")
        if T <= 0.04:
            continue
        in_air = (t >= t_to + 0.004) & (t <= t_la - 0.004)
        if int(in_air.sum()) < 3:
            in_air = (t >= t0_b) & (t <= t1_a)
        if int(in_air.sum()) < 3:
            continue
        i_to = int(np.argmin(np.abs(t - t_to)))
        i_la = int(np.argmin(np.abs(t - t_la)))
        com_to = _interp_vec(t_to, t, com)
        com_la = _interp_vec(t_la, t, com)
        if combo_pos[idx_f] > 1 and jumps_out:
            prev_t_la_src = float(jumps_out[-1]["t_prog_landing_s"]) + t0
            combo_gap_prev_s[idx_f] = max(0.0, t_to - prev_t_la_src)

        t_air_phys_mean = float(t_phys[in_air].mean())
        t_rel_air = t_phys[in_air] - t_air_phys_mean
        com_air = com[in_air]
        ff = com_air - np.column_stack([np.zeros_like(t_rel_air), np.zeros_like(t_rel_air), -0.5 * GRAVITY_M_S2 * t_rel_air ** 2])
        A_b = np.column_stack([np.ones_like(t_rel_air), t_rel_air])
        coef_b, *_ = np.linalg.lstsq(A_b, ff, rcond=None)
        pred_b = A_b @ coef_b + np.column_stack([np.zeros_like(t_rel_air), np.zeros_like(t_rel_air), -0.5 * GRAVITY_M_S2 * t_rel_air ** 2])
        rms_mm = float(np.sqrt(np.mean(np.sum((com_air - pred_b) ** 2, axis=-1))) * 1000.0)

        z_apex_fit = float(coef_b[0, 2] + (coef_b[1, 2] ** 2) / (2.0 * GRAVITY_M_S2))
        h_com_rise_m = z_apex_fit - 0.5 * (float(com_to[2]) + float(com_la[2]))
        h_ballistic_m = 0.125 * GRAVITY_M_S2 * (T ** 2)
        dt_unc_base = max(dt_med, 0.5 * max(t0_b - t0_a, t1_b - t1_a))
        dt_unc = dt_med if (to_subframe and la_subframe) else dt_unc_base
        blade_peak_cm = float(np.max(z_min[in_air]) * 100.0)

        ballistic_valid = bool(cat == "scored_jump" or (T >= 0.20 and blade_peak_cm >= 5.0 and h_com_rise_m > 0.02))

        raw_to_ft = fl.get("takeoff_foot")
        if raw_to_ft:
            takeoff_foot_resolved = "left" if str(raw_to_ft).lower().startswith("l") else "right"
        else:
            m_to_ft = (t >= t_to - 0.06) & (t <= t_to + 0.01)
            sl_to = np.flatnonzero(m_to_ft) if m_to_ft.any() else np.array([max(0, i_to - 1), i_to])
            takeoff_foot_resolved = "left" if float(np.min(z_low[sl_to, 0])) <= float(np.min(z_low[sl_to, 1])) else "right"
        raw_la_ft = fl.get("landing_foot")
        if raw_la_ft:
            land_foot_str = "left" if str(raw_la_ft).lower().startswith("l") else "right"
        else:
            m_la_ft = (t >= t_la - 0.01) & (t <= t_la + 0.08)
            sl_la = np.flatnonzero(m_la_ft) if m_la_ft.any() else np.array([i_la, min(n - 1, i_la + 1)])
            land_foot_str = "left" if float(np.median(z_low[sl_la, 0])) <= float(np.median(z_low[sl_la, 1])) else "right"
        land_f = 0 if land_foot_str.startswith("l") else 1
        prev_jump_la_t = (
            float(jumps_out[-1]["_fit_meta"]["t_la"])
            if (combo_pos[idx_f] > 1 and jumps_out)
            else float(t[0])
        )

        d_vec = com_la[:2] - com_to[:2]
        dist_m = float(np.linalg.norm(d_vec))
        v_xy_air = float(np.linalg.norm(coef_b[1, :2]))
        v_air_kmh = v_xy_air * 3.6
        v_z_takeoff = float(coef_b[1, 2] + GRAVITY_M_S2 * (t_air_phys_mean - t_to_phys))
        takeoff_angle_deg = float(np.degrees(np.arctan2(max(v_z_takeoff, 0.0), max(v_xy_air, 1e-4))))

        m_in = (t >= max(prev_jump_la_t + 0.05, t_to - 0.45)) & (t <= t_to - 0.12)
        if not m_in.any():
            m_in = (t >= t0_a - 0.45) & (t <= t0_a - 0.10)
        free_la_f = 1 - land_f
        cand_out = np.flatnonzero((t >= t_la + 0.05) & (t <= t_la + 0.32))
        out_keep: list[int] = []
        for ci_o in cand_out:
            if z_low[ci_o, free_la_f] < 0.022 or leg_unknown[ci_o] or not speed_ok[ci_o]:
                break
            out_keep.append(int(ci_o))
        approach_window = _round(float(spd_fast_xy[m_in].mean() * 3.6), 1) if m_in.any() else None
        landing_window = _round(float(spd_fast_xy[cand_out].mean() * 3.6), 1) if cand_out.size else None
        m_in &= speed_ok
        v_in_kmh = float(spd_fast_xy[m_in].mean() * 3.6) if m_in.sum() >= 3 else None
        if len(out_keep) >= 3:
            v_out_kmh: float | None = float(spd_fast_xy[out_keep].mean() * 3.6)
        else:
            v_out_kmh = None
        is_scored_jump = cat == "scored_jump"
        exit_ratio = (
            (v_out_kmh / v_in_kmh * 100.0)
            if (is_scored_jump and v_in_kmh and v_out_kmh and v_in_kmh > 0.5)
            else None
        )

        dist_tier = "T1"
        takeoff_angle_tier = "T2"
        dist_unc_m = 0.12
        cam_dist_xy = 0.0
        cos_los = 0.0
        dist_los_extra: dict[str, Any] = {}
        dist_unc_basis = "假设起落时刻变化 10 ms 和尺度变化 3%，用于情景分析。"
        if camera_centers_m is not None:
            i_mid_fl = int(np.argmin(np.abs(t - 0.5 * (t_to + t_la))))
            cam_pos_fl = camera_centers_m[i_mid_fl]
            los_xy = 0.5 * (com_to[:2] + com_la[:2]) - cam_pos_fl[:2]
            cam_dist_xy = float(np.linalg.norm(los_xy))
            if cam_dist_xy > 1.0 and dist_m > 0.15:
                u_los_fl = los_xy / cam_dist_xy
                u_fl = d_vec / dist_m
                cos_los = float(np.clip(abs(np.dot(u_fl, u_los_fl)), 0.0, 1.0))
                fl_vs_los_deg = float(np.degrees(np.arccos(cos_los)))
                sigma_trans = float(np.sqrt((v_xy_air * min(dt_unc, 0.02) * 0.7) ** 2 + (0.03 * dist_m) ** 2 + 0.06 ** 2))
                cam_elev_tan = max(abs(float(cam_pos_fl[2])) / cam_dist_xy, 0.12)
                sigma_los = float(np.clip(0.0018 * cam_dist_xy / cam_elev_tan, 0.12, 0.60))
                dist_unc_m = round(float(np.sqrt((sigma_trans * np.sqrt(max(0.0, 1.0 - cos_los ** 2))) ** 2 + (sigma_los * cos_los) ** 2)), 2)
                dist_unc_m = max(dist_unc_m, 0.09)
                if cos_los >= 0.70 or dist_unc_m >= 0.20:
                    dist_tier = "T2"
                dist_los_extra = {
                    "flight_vs_los_deg": round(fl_vs_los_deg, 1),
                    "cam_distance_m": round(cam_dist_xy, 1),
                }
                dist_unc_basis = (
                    f"飞行方向与相机视线夹角 {round(fl_vs_los_deg, 1)}°（机距 {round(cam_dist_xy, 1)} m）："
                    f"合成计时、尺度与深度的经验量级 {dist_unc_m:.2f} m，仅作敏感性提示。"
                )
        los_depth_degraded_jump = bool(
            dist_unc_m >= 0.35
            or (camera_centers_m is not None and cam_dist_xy >= 42.0 and cos_los >= 0.45)
            or (
                ballistic_valid
                and is_scored_jump
                and (
                    takeoff_angle_deg >= 42.5
                    or (
                        v_in_kmh is not None
                        and v_out_kmh is not None
                        and (v_air_kmh < 0.78 * min(v_in_kmh, v_out_kmh) or v_air_kmh > 1.15 * max(v_in_kmh, v_out_kmh))
                    )
                )
            )
        )
        if los_depth_degraded_jump:
            dist_tier = "T3"
            takeoff_angle_tier = "T3"
            dist_unc_m = max(dist_unc_m, 0.38)
            dist_unc_basis += f" 远景/沿视线单目纵深对水平跨度敏感（空中水平均速 {round(v_air_kmh, 1)} km/h），降阶为 T3。"
        angle_unc_str = "对速度比、离冰时间与视线深度敏感" if ballistic_valid else "不适用"
        angle_unc_basis = (
            (
                "在远景或沿视线的经验敏感性情景下，水平初速度分量存在透视压缩/拉伸敏感性，降阶为 T3。"
                if takeoff_angle_tier == "T3"
                else "依赖腾空段水平与竖直初速度比值，对绝对米制尺度不敏感。"
            )
            if ballistic_valid
            else "短促低幅衔接小跳不适用抛物线初速度仰角反演。"
        )

        parsed_jump = _parse_isu_jump(name)
        is_toe_jump = bool(parsed_jump is not None and parsed_jump[1].upper() in ("T", "F", "LZ"))
        m_pre_gl = (t >= max(prev_jump_la_t + 0.06, t_to - 0.44)) & (t <= t_to - 0.18)
        if int(m_pre_gl.sum()) < 3:
            m_pre_gl = (t >= t_to - 0.28) & (t <= t_to - 0.08)
        if m_pre_gl.any():
            glide_f = 0 if float(np.median(z_mid[m_pre_gl, 0])) <= float(np.median(z_mid[m_pre_gl, 1])) else 1
        else:
            glide_f = 0 if takeoff_foot_resolved.startswith("l") else 1
        pick_f = 1 - glide_f
        t_probe_end = t_to - 0.04
        if is_toe_jump:
            cand_pk = np.flatnonzero((t >= max(prev_jump_la_t + 0.08, t_to - 0.36)) & (t <= t_to - 0.01))
            was_pick_up = False
            found_pick_plant = False
            for ci_p in cand_pk:
                if float(z_low[ci_p, pick_f]) > 0.050:
                    was_pick_up = True
                elif was_pick_up and float(z_low[ci_p, pick_f]) <= 0.045:
                    t_probe_end = min(float(t[ci_p]) - 0.02, t_to - 0.16)
                    found_pick_plant = True
                    break
            if not found_pick_plant:
                t_probe_end = min(t_probe_end, t_to - 0.23)
            t_probe_end = max(t_probe_end, prev_jump_la_t + 0.12)

        in_spin_hop = bool(cat != "scored_jump" and (spin_mask[i_to] or spin_mask[i_la]))
        if combo_pos[idx_f] > 1:
            prep_dur: float | None = None
            prep_extra: dict[str, Any] = {
                "applicable": False,
                "reason": "combo_subsequent_jump",
                "combo_position": combo_pos[idx_f],
                "combo_transition_s": _round(combo_gap_prev_s[idx_f], 2),
            }
            prep_unc_basis = f"连跳第 {combo_pos[idx_f]} 跳无独立助滑前奏；距前一跳落冰衔接 {_round(combo_gap_prev_s[idx_f], 2)} s。"
        elif in_spin_hop:
            prep_dur = None
            prep_extra = {"applicable": False, "reason": "in_spin_hop"}
            prep_unc_basis = "位于旋转内部的换足/衔接小跳，不适用跳跃长助滑时长口径。"
        else:
            t_setup_start = max(float(t[0]), t_to - 5.0)
            t_setup_cut = min(t_probe_end - 0.06, t_to - 0.22)
            prev_turns = [ev["t_prog_s"] + t0 for ev in turn_events if (ev["t_prog_s"] + t0) < t_to - 0.15]
            prev_elems = [te for te in prior_element_ends_t if te < t_to - 0.15]
            prev_swaps = [tsw for tsw in debounced_foot_switches_t if tsw < t_setup_cut]
            prev_cross = [float(t[e_c]) for _, e_c, _, _ in valid_cross if float(t[e_c]) < t_setup_cut]
            last_boundary = max([t_setup_start] + prev_turns + prev_elems + prev_swaps + prev_cross)
            prep_dur = float(max(0.0, min(t_to - last_boundary, 5.0)))
            prep_extra = {"applicable": True}
            prep_unc_basis = "自最近一次换足上刃、压步结束、单足转体或前序技术动作结束起算的起跳前连续单足稳态滑行时长。"

        hip_yaw_to = float(np.interp(t_to, t, hip_yaw))
        hip_yaw_la = float(np.interp(t_la, t, hip_yaw))
        sh_yaw_to = float(np.interp(t_to, t, sh_yaw))
        sh_yaw_la = float(np.interp(t_la, t, sh_yaw))
        air_rev_hip = abs(hip_yaw_la - hip_yaw_to) / (2.0 * np.pi)
        air_rev_sh = abs(sh_yaw_la - sh_yaw_to) / (2.0 * np.pi)
        t_to_in = min(t_to + dt_med, t_la)
        t_la_in = max(t_la - dt_med, t_to)
        t_to_out = max(t_to - dt_med, float(t[0]))
        t_la_out = min(t_la + dt_med, float(t[-1]))
        rev_lo = abs(float(np.interp(t_la_in, t, hip_yaw)) - float(np.interp(t_to_in, t, hip_yaw))) / (2.0 * np.pi)
        rev_hi = abs(float(np.interp(t_la_out, t, hip_yaw)) - float(np.interp(t_to_out, t, hip_yaw))) / (2.0 * np.pi)
        peak_rps = float(np.max(np.abs(omega_hip_rps[in_air])))
        mean_rps = air_rev_hip / max(T, 1e-6)
        nom_revs = _nominal_jump_revolutions(name)
        implied_on_ice = (nom_revs - air_rev_hip) if nom_revs is not None else None

        t_air_arr = t_phys[in_air]
        I_air = I_zz[in_air]
        i_min_rel = int(np.argmin(I_air))
        I_min = float(I_air[i_min_rel])
        I_to_val = float(np.interp(t_to, t, I_zz))
        I_start = max(I_to_val, float(I_air[0]))
        m_i_pre = (t >= max(prev_jump_la_t + 0.15, float(t[0]), t_to - 0.14)) & (t <= t_la - 0.004)
        I_pre_max = float(I_zz[m_i_pre].max()) if m_i_pre.any() else I_to_val
        I_comp = max(I_to_val, I_pre_max, float(I_air.max())) / max(I_min, 1e-5)
        t_imin_ms = float(max(0.0, (t_air_arr[i_min_rel] - t_to_phys) * 1000.0))
        if I_start > I_min * 1.15:
            I_thr = max(I_min + 0.20 * (I_start - I_min), 1.15 * I_min)
            hit_idx = np.flatnonzero(I_air <= I_thr)
            if len(hit_idx) > 0:
                k_hit = int(hit_idx[0])
                if k_hit == 0:
                    t_tight = float(t_air_arr[0])
                else:
                    ia_prev, ia_cur = float(I_air[k_hit - 1]), float(I_air[k_hit])
                    frac = (ia_prev - I_thr) / max(ia_prev - ia_cur, 1e-9)
                    t_tight = float(t_air_arr[k_hit - 1] + np.clip(frac, 0.0, 1.0) * (t_air_arr[k_hit] - t_air_arr[k_hit - 1]))
                t_tight_ms = float(max(0.0, (t_tight - t_to_phys) * 1000.0))
            else:
                t_tight_ms = t_imin_ms
        else:
            t_tight_ms = t_imin_ms

        trunk_air = joints[in_air, 9] - joints[in_air, 0]
        tilt_air = np.degrees(np.arccos(np.clip(trunk_air[:, 2] / np.maximum(np.linalg.norm(trunk_air, axis=-1), 1e-6), -1.0, 1.0)))

        m_xf = (t >= t_to - 0.25) & (t <= t_to + 0.05)
        xf_deg = float(np.max(np.abs(np.degrees((sh_yaw[m_xf] - hip_yaw[m_xf] + np.pi) % (2.0 * np.pi) - np.pi)))) if m_xf.any() else 0.0

        m_cush = (t >= t_la) & (t <= min(t[-1], t_la + 0.35))
        if ballistic_valid and m_cush.sum() >= 3:
            c_idx = np.flatnonzero(m_cush)
            com_z_cush = com[c_idx, 2]
            dz_cush_raw = float(com_la[2] - com_z_cush.min())
            kf_land = knee_flex_L if land_f == 0 else knee_flex_R
            kf_la = float(np.interp(t_la, t, kf_land))
            knee_cush_deg = float(max(0.0, kf_land[c_idx].max() - kf_la))
            if dz_cush_raw >= 0.035:
                v_z_land = float(np.sqrt(2.0 * GRAVITY_M_S2 * max(h_com_rise_m, 0.02)))
                equiv_g = float(1.0 + (v_z_land ** 2) / (2.0 * GRAVITY_M_S2 * dz_cush_raw))
            else:
                equiv_g = None
            dz_cush = max(dz_cush_raw, 0.0)
        else:
            dz_cush, equiv_g, knee_cush_deg = 0.0, None, None

        m_prof = (t >= t_to - 0.30) & (t <= t_la + 0.40)
        p_idx = np.flatnonzero(m_prof)
        d_dir = d_vec / max(dist_m, 1e-6)
        s_horiz = (com[p_idx, :2] - com_to[:2]) @ d_dir
        t_prof_rel = t_phys[p_idx] - t_to_phys
        ballistic_z_prof = coef_b[0, 2] + coef_b[1, 2] * (t_phys[p_idx] - t_air_phys_mean) - 0.5 * GRAVITY_M_S2 * (t_phys[p_idx] - t_air_phys_mean) ** 2

        z_min_glide = z_low[:, glide_f]
        cand_pr = np.flatnonzero((t >= max(prev_jump_la_t + 0.05, t_probe_end - 0.26)) & (t <= t_probe_end))
        if len(cand_pr) < 3:
            cand_pr = np.flatnonzero((t >= t_to - 0.26) & (t <= t_to - 0.04))
        pr_keep_rev: list[int] = []
        for ci in reversed(cand_pr):
            if float(z_min_glide[ci]) < 0.028:
                pr_keep_rev.append(int(ci))
            elif pr_keep_rev:
                break
        pr_keep = list(reversed(pr_keep_rev)) if pr_keep_rev else [int(ci) for ci in cand_pr]
        pr_idx = np.asarray(pr_keep, dtype=np.int64)
        bu_gl = O_sk[pr_idx, glide_f] - be[pr_idx, glide_f, 1] if runner_up is None else runner_up[pr_idx, glide_f]
        bu_gl_u = bu_gl / np.maximum(np.linalg.norm(bu_gl, axis=-1, keepdims=True), 1e-6)
        bf_gl = b_fwd_3d[pr_idx, glide_f]
        bf_gl_u = bf_gl / np.maximum(np.linalg.norm(bf_gl, axis=-1, keepdims=True), 1e-6)
        bf_xy_gl = bf_gl[:, :2]
        bf_xy_gl_u = bf_xy_gl / np.maximum(np.linalg.norm(bf_xy_gl, axis=-1, keepdims=True), 1e-6)
        b_left_gl = np.column_stack([-bf_xy_gl_u[:, 1], bf_xy_gl_u[:, 0], np.zeros(len(pr_idx))])
        bp_gl = bu_gl_u - (bu_gl_u * bf_gl_u).sum(-1, keepdims=True) * bf_gl_u
        bp_gl /= np.maximum(np.linalg.norm(bp_gl, axis=-1, keepdims=True), 1e-6)
        s_foot_gl = 1.0 if glide_f == 0 else -1.0
        raw_roll_gl = s_foot_gl * np.degrees(np.arctan2((bp_gl * b_left_gl).sum(-1), np.maximum(bp_gl[:, 2], 0.20)))
        edge_seq = [round(float(np.clip(x, -45.0, 45.0)), 1) for x in raw_roll_gl]
        s_dir_gl = 1.0 if float(np.median((bf_xy_gl_u * v_xy_u[pr_idx]).sum(axis=-1))) >= 0.0 else -1.0
        probe_phase_zh = "点冰撑跳前" if is_toe_jump else "离冰前"
        takeoff_probe = {
            "gliding_foot": "left" if glide_f == 0 else "right",
            "glide_direction": "forward" if s_dir_gl > 0.0 else "backward",
            "edge_sign_convention": "outside_positive_inside_negative",
            "t_rel_to_s": [round(float(t[ci] - t_to), 3) for ci in pr_idx],
            "signed_edge_deg": edge_seq,
            "boot_lean_deg": edge_seq,
            "last_sample_before_takeoff_ms": round((t_to - t[pr_idx[-1]]) * 1000),
            "note_zh": f"进跳{probe_phase_zh}刀身横滚，正为外刃，负为内刃。相对过阈时间见 t_rel_to_s。只分析已取样区间。",
        }

        la_sl = slice(max(0, i_la - 2), min(n, i_la + 4))
        v_exit_dir = vel_sm[min(n - 1, i_la + 6), :2]
        v_exit_u = v_exit_dir / max(float(np.linalg.norm(v_exit_dir)), 1e-6)
        ideal_yaw = float(np.arctan2(-v_exit_u[1], -v_exit_u[0]))
        rel_yaw_la = np.degrees((b_yaw[la_sl, land_f] - ideal_yaw + np.pi) % (2.0 * np.pi) - np.pi)
        b_yaw_at_td = float(np.interp(t_la, t, b_yaw[:, land_f]))
        td_yaw_deg = float(np.degrees((b_yaw_at_td - ideal_yaw + np.pi) % (2.0 * np.pi) - np.pi))
        landing_probe = {
            "t_rel_land_s": [round(float(x - t_la), 3) for x in t[la_sl]],
            "blade_vs_exit_axis_deg": [round(float(x), 1) for x in rel_yaw_la],
            "touchdown_blade_vs_exit_deg": round(td_yaw_deg, 1),
            "single_frame_quantization_deg": round(float(np.max(abs(np.diff(np.degrees(np.unwrap(np.radians(rel_yaw_la))))))), 1),
            "reference_frame": min(n - 1, i_la + 6),
            "note_zh": "以 10 mm 过阈为零点，比较刀向与约六帧后质心速度反向。列出序列最大相邻帧角差，不作 q/< 周数裁判判定。",
        }

        prior_element_ends_t.append(float(t_la))

        neutral_single = _neutral_single_jump_code(name) if cat == "scored_jump" else name
        if cat == "scored_jump":
            j_title_zh, j_title_en = _jump_element_titles([neutral_single])
        elif cat == "spin_entry_or_hop":
            j_title_zh, j_title_en = "旋转跳入或小跳", "Spin entry or hop"
        else:
            # Preserve the exact annotation in name, never use it as a UI label.
            j_title_zh, j_title_en = HOPS.get(named_hop(name), ("编排跳或小跳", "Choreographic leap or hop"))
        seek_frame = max(0, int(np.searchsorted(t, t_to - 0.55)))
        airborne_prof_mask = [1 if (t_to - 0.006 <= float(t[pi]) <= t_la + 0.006) else 0 for pi in p_idx]
        ballistic_air_prof = [
            round(float(bz), 3) if (am == 1 and ballistic_valid) else None
            for am, bz in zip(airborne_prof_mask, ballistic_z_prof)
        ]

        j_obj = {
            "id": f"jump_{idx_f + 1}_{re.sub(r'[^A-Za-z0-9]+', '', name).lower() or 'flight'}",
            "name": name,
            "neutral_code": neutral_single,
            "title_zh": j_title_zh,
            "title_en": j_title_en,
            "category": cat,
            "ballistic_valid": ballistic_valid,
            "combo_group": _neutral_jump_code(combo_groups[idx_f]) if (combo_groups[idx_f] and cat == "scored_jump") else combo_groups[idx_f],
            "combo_position": combo_pos[idx_f] if combo_groups[idx_f] else None,
            "seek_frame": seek_frame,
            "takeoff_frame": int(i_to),
            "landing_frame": int(i_la),
            "t_prog_takeoff_s": round(t_to - t0, 2),
            "t_prog_landing_s": round(t_la - t0, 2),
            "takeoff_xy_m": [round(float(com_to[0]), 2), round(float(com_to[1]), 2)],
            "landing_xy_m": [round(float(com_la[0]), 2), round(float(com_la[1]), 2)],
            "source_takeoff_bracket_s": [round(t0_a, 2), round(t0_b, 2)],
            "source_landing_bracket_s": [round(t1_a, 2), round(t1_b, 2)],
            "takeoff_foot": takeoff_foot_resolved,
            "landing_foot": land_foot_str,
            "ballistic_rms_mm": round(rms_mm, 1),
            "quality_flags": review_reasons,
            "contact_geometry": kin.contact_geometry,
            "threshold_sensitivity_s": boundary_scenarios,
            "source_takeoff_s": round(t_to, 6),
            "source_landing_s": round(t_la, 6),
            "metrics": {
                "flight_time": _metric(
                    round(T, 3), "s", "T3" if review_reasons else "T2",
                    uncertainty=f"5 / 10 / 15 / 20 mm 过阈情景（秒）{list(boundary_scenarios.values())}",
                    definition="以模型刀刃及刀齿最低点上穿和下穿 10 mm 的时差估计腾空时长。未找到过阈时使用登记窗估计，并标记复查。",
                    inputs_priors=f"{native_fps:g} Hz 起落核验区间 + 最低钢刃高度 1.0 cm 过阈亚帧插值。",
                    uncertainty_basis=f"由 {native_fps:g} Hz 采样间隔与核验区间宽度（{round((t0_b - t0_a) * 1000)}/{round((t1_b - t1_a) * 1000)} ms）决定。",
                    upgrade_path="用原片独立读点复核过阈区间及遮挡。",
                ),
                "com_height_rise": _metric(
                    round(h_com_rise_m * 100.0, 1) if ballistic_valid else None, "cm", "T2",
                    uncertainty="受起落窗、质量分布、重力先验和条件尺度影响" if ballistic_valid else "不适用弹道模型",
                    definition="24 质量段合成质心在抛物线最高点相对亚帧起落均值高度的垂直净抬升（不受空中蜷腿虚高干扰）。",
                    inputs_priors="全身 SMPL-X 24 段质量模型 + 空中重力抛物线拟合。",
                    uncertainty_basis=(
                        f"本跳质心抛物线 3D RMS = {round(rms_mm, 1)} mm，等高起落参照 1/8 gT² = {round(h_ballistic_m * 100, 1)} cm。"
                        if ballistic_valid
                        else f"短促低幅衔接小跳（冰刀离冰峰仅 {round(blade_peak_cm, 1)} cm，3D RMS = {round(rms_mm, 1)} mm），不输出弹道高度。"
                    ),
                    upgrade_path="比较多种质量分布和边界条件，另用已知尺度作验证。",
                    extra={"theoretical_gT2_cm": round(h_ballistic_m * 100.0, 1), "lowest_blade_peak_cm": round(blade_peak_cm, 1)},
                ),
                "horizontal_distance": _metric(
                    round(dist_m, 2), "m", dist_tier,
                    uncertainty=f"经验误差模型尺度 {dist_unc_m:.2f} m，未校准覆盖率",
                    definition="起跳时刻至落冰时刻质心冰面投影的直线跨越距离。",
                    inputs_priors="冻结冰场标定相机下的质心水平坐标 + 相机光心视线夹角投影误差模型。",
                    uncertainty_basis=dist_unc_basis,
                    upgrade_path="用独立标定和同步机位复核沿视线分量。",
                    extra=dist_los_extra,
                ),
                "takeoff_angle_deg": _metric(
                    round(takeoff_angle_deg, 1) if ballistic_valid else None, "deg", takeoff_angle_tier,
                    uncertainty=angle_unc_str,
                    definition="起跳瞬间质心初速度向量相对冰面水平面的仰角 arctan(vz0 / vxy0)。",
                    inputs_priors="空中重力抛物线初速度反演。",
                    uncertainty_basis=angle_unc_basis,
                    upgrade_path="高速帧率与横切/双机位视角可收窄水平初速度分量与仰角区间。",
                ),
                "entry_exit_speed": _metric(
                    round(exit_ratio, 1) if exit_ratio is not None else None, "%", "T3" if review_reasons or exit_ratio is None else "T2",
                    uncertainty=f"落冰后有效采样 {len(out_keep)} 帧" if exit_ratio is not None else "可用单足滑出样本不足或不适用",
                    definition="落冰后 0.05–0.32 s 滑出均速与起跳前 0.45–0.12 s 进速之比。浮刀低于 22 mm 或样本不可判读即中断。需连续至少 3 帧。样本不足时另列对应时间窗的质心均速，可能含换脚或蹬冰，仅供参考。",
                    inputs_priors="轻度平滑（σ=0.04 s）质心水平速度曲线 + 浮足触冰门控。",
                    uncertainty_basis=(
                        "同一尺度的比值削弱比例影响，取样窗、触冰识别及速度平滑仍会改变结果。"
                        if is_scored_jump
                        else f"非计分编排跳跃/衔接跳入（进速 {_round(v_in_kmh, 1)} → 出速 {_round(v_out_kmh, 1)} km/h），落冰常伴随跨步推进或入转制动，不适用多周跳落冰保持率。"
                    ),
                    upgrade_path="保留样本与阈值设置，复核假设敏感性。",
                    extra={
                        "entry_kmh": _round(v_in_kmh, 1),
                        "exit_kmh": _round(v_out_kmh, 1),
                        "air_xy_kmh": round(v_air_kmh, 1),
                        "approach_window_kmh": approach_window,
                        "landing_window_kmh": landing_window,
                        "exit_qualified_frames": len(out_keep),
                        "applicable": is_scored_jump,
                    },
                ),
                "prep_telegraphing_time": _metric(
                    round(prep_dur, 2) if prep_dur is not None else None, "s", "T2",
                    uncertainty="未校准绝对误差，参见模型与窗口假设" if prep_dur is not None else "不适用",
                    definition="起跳前自最近一次换足上刃、压步结束、单足转体或前序技术动作结束至离冰的连续单足稳态滑行时长（连跳非首跳及旋转内小跳不适用）。",
                    inputs_priors="消抖单足支撑切换 + 几何压步区间 + 单足急转事件轴 + 前序动作边界。",
                    uncertainty_basis=prep_unc_basis,
                    upgrade_path="结合完整步法/上肢衔接语义标注可精确定义创意进入。",
                    extra=prep_extra,
                ),
                "peak_rotational_speed": _metric(
                    round(peak_rps, 2), "rev/s", "T2",
                    uncertainty="未校准绝对误差，参见模型与窗口假设",
                    definition="腾空期内骨盆绕世界铅垂轴的峰值转体角速度（每秒圈数）。",
                    inputs_priors="C2 连续李群姿态样条 + 空中角动量守恒软约束。",
                    uncertainty_basis=f"空中平均转速 {round(mean_rps, 2)} rev/s，{native_fps:g} Hz 下每步跨度约 {round(peak_rps * 360 * dt_med, 0)}°。",
                    upgrade_path="100+ fps 高速视频可显著提升瞬时转速峰值分辨率。",
                    extra={"mean_rps": round(mean_rps, 2)},
                ),
                "inertia_compression_ratio": _metric(
                    round(I_comp, 2) if is_scored_jump else None, "×", "T3",
                    uncertainty="未校准绝对误差，参见模型与窗口假设" if is_scored_jump else "不适用",
                    definition="多周计分跳跃自起跳展臂蓄力窗口（离冰前 0.14 s）至腾空结束期间，绕铅垂轴最大与最小质量归一化比转动惯量 k_zz² = I_zz / M（单位 m²）之比；非计分编排跳不适用此收紧比。",
                    inputs_priors="24 质量段 SMPL-X 骨架与双冰鞋质量归一化比惯量模型（k_zz² = I_zz / M）。",
                    uncertainty_basis=(
                        "受手臂/腿部收紧姿态的单目深度误差及标准体段质量分数近似影响。"
                        if is_scored_jump
                        else f"非多周计分跳跃（空中惯量极值比 {round(I_comp, 2)}× 反映劈叉/展体造型张开而非转体收紧）。"
                    ),
                    upgrade_path="多视角深度约束可提升收紧肢体半径精度。",
                    extra={
                        "applicable": is_scored_jump,
                        "time_to_tight_air_ms": round(t_tight_ms, 0) if is_scored_jump else None,
                        "time_to_min_inertia_ms": round(t_imin_ms, 0) if is_scored_jump else None,
                        "min_Izz_m2": round(I_min, 4),
                        "raw_max_to_min_Izz_ratio": round(I_comp, 2),
                    },
                ),
                "air_axis_tilt": _metric(
                    round(float(np.mean(tilt_air)), 1), "deg", "T2",
                    uncertainty="未校准绝对误差，参见模型与窗口假设",
                    definition="腾空期内躯干中轴（骨盆至胸廓）相对世界铅垂线的平均倾角。",
                    inputs_priors="3D 骨架骨盆与胸廓关节位置。",
                    uncertainty_basis=f"本跳空中最大轴倾角 {round(float(np.max(tilt_air)), 1)}°。",
                    upgrade_path="多机位同步标定可消除单目纵向俯仰残余误差。",
                    extra={"max_deg": round(float(np.max(tilt_air)), 1)},
                ),
                "air_revolutions": _metric(
                    round(air_rev_hip, 2), "rev", "T3",
                    uncertainty=f"[{round(rev_lo, 2)}, {round(rev_hi, 2)}] rev (±1 采样步)",
                    definition="在登记起落窗口内按刀具过阈时刻计算骨盆净转圈数，边界无法定位时标记回退。",
                    inputs_priors="连续 3D 骨盆偏航角解卷绕 + 亚帧起落边界。",
                    uncertainty_basis=f"起落各变动 ±1 采样步（{dt_med * 1000:.1f} ms）时波动 {round((rev_hi - rev_lo) * 360, 0)}°，同段肩轴净转为 {round(air_rev_sh, 2)} 圈。",
                    upgrade_path="更高帧率有助于缩小时窗，仍需验证边界和刀向。",
                    extra={
                        "shoulder_rev": round(air_rev_sh, 2),
                        "pm1_frame_band": [round(rev_lo, 2), round(rev_hi, 2)],
                        "nominal_rev": nom_revs,
                        "implied_on_ice_rev": _round(implied_on_ice, 2),
                    },
                ),
                "takeoff_x_factor_deg": _metric(
                    round(xf_deg, 1), "deg", "T3",
                    uncertainty="未校准绝对误差，参见模型与窗口假设",
                    definition="起跳前 0.25 s 内胸廓与骨盆水平偏航角的最大反拧差（蓄力扭转幅度）。",
                    inputs_priors="3D 骨架肩线与髋线水平偏航角差。",
                    uncertainty_basis="受单目侧视/背视下躯干扭转遮挡与衣料轮廓影响。",
                    upgrade_path="双机位视角可显著降低躯干扭转深度歧义。",
                ),
                "landing_equiv_g_force": _metric(
                    _round(equiv_g, 1), "G", "T3",
                    uncertainty="未校准绝对误差，参见模型与窗口假设" if equiv_g is not None else "不适用",
                    definition="由落冰竖直速度与落冰后 0.35 s 内质心下沉缓冲全行程估算的做功平均等效过载 1 + vz²/(2gΔz)，表征屈膝吸收全过程的平均载荷（非 <15 ms 冰刀触冰瞬时测力台冲击尖峰 5–9 G）。",
                    inputs_priors="重力落地速度 + 质心下沉行程与支撑膝屈曲缓冲角。",
                    uncertainty_basis=(
                        f"模型估计落冰质心缓冲行程 {round(dz_cush * 100, 1)} cm，支撑膝屈曲增量 {_round(knee_cush_deg, 1)}°；为全行程做功均值而非瞬时冲击尖峰。"
                        if ballistic_valid
                        else "短促低幅衔接小跳不适用落冰等效冲击过载估算。"
                    ),
                    upgrade_path="需结合穿戴式 IMU 或冰面力学传感器方可测得真实瞬时峰值冲力。",
                    extra={"com_cushion_cm": round(dz_cush * 100.0, 1), "knee_cushion_deg": _round(knee_cush_deg, 1)},
                ),
            },
            "profile": {
                "t_rel_s": [round(float(x), 3) for x in t_prof_rel],
                "s_horiz_m": [round(float(x), 3) for x in s_horiz],
                "com_z_m": [round(float(x), 3) for x in com[p_idx, 2]],
                "ballistic_z_m": [round(float(x), 3) for x in ballistic_z_prof],
                "airborne_mask": airborne_prof_mask,
                "ballistic_air_z_m": ballistic_air_prof,
                "blade_min_z_m": [round(float(x), 3) for x in z_min[p_idx]],
                "omega_hip_rps": [round(float(x), 2) for x in np.abs(omega_hip_rps[p_idx])],
                "I_zz_m2": [round(float(x), 4) for x in I_zz[p_idx]],
                "takeoff_blade_roll_probe": takeoff_probe,
                "landing_yaw_probe": landing_probe,
            },
        }
        j_obj["_fit_meta"] = {
            "t_to": float(t_to),
            "t_la": float(t_la),
            "t_to_phys": float(t_to_phys),
            "t_la_phys": float(t_la_phys),
            "t_air_phys_mean": float(t_air_phys_mean),
            "coef_b_z": [float(coef_b[0, 2]), float(coef_b[1, 2])],
            "com_to_xy": [float(com_to[0]), float(com_to[1])],
            "com_la_xy": [float(com_la[0]), float(com_la[1])],
        }
        jumps_out.append(j_obj)

    cum_arc_m = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(com[:, :2], axis=0), axis=-1))]
    scored_jumps = [j for j in jumps_out if j["category"] == "scored_jump"]
    jump_elements: list[dict[str, Any]] = []
    je_cursor = 0
    while je_cursor < len(scored_jumps):
        head_j = scored_jumps[je_cursor]
        grp_tag = head_j.get("combo_group")
        parts_j = [head_j]
        if grp_tag:
            while je_cursor + len(parts_j) < len(scored_jumps) and scored_jumps[je_cursor + len(parts_j)].get("combo_group") == grp_tag:
                parts_j.append(scored_jumps[je_cursor + len(parts_j)])
        je_cursor += len(parts_j)

        part_codes = [str(p["neutral_code"]) for p in parts_j]
        je_code = "+".join(part_codes)
        je_title_zh, je_title_en = _jump_element_titles(part_codes)
        is_combo_el = len(parts_j) >= 2

        fm_first = parts_j[0]["_fit_meta"]
        fm_last = parts_j[-1]["_fit_meta"]
        t_el_to = float(fm_first["t_to"])
        t_el_la = float(fm_last["t_la"])
        t_el_to_phys = float(fm_first["t_to_phys"])

        el_p_idx = np.flatnonzero((t >= t_el_to - 0.30) & (t <= t_el_la + 0.40))
        s_arc_0 = float(np.interp(t_el_to, t, cum_arc_m))
        el_s_arc = cum_arc_m[el_p_idx] - s_arc_0
        el_t_rel = t_phys[el_p_idx] - t_el_to_phys
        el_ballistic_air: list[float | None] = [None] * len(el_p_idx)
        arches_meta: list[dict[str, Any]] = []
        for pj in parts_j:
            pfm = pj["_fit_meta"]
            p_to, p_la = float(pfm["t_to"]), float(pfm["t_la"])
            p_to_ph, p_la_ph = float(pfm["t_to_phys"]), float(pfm["t_la_phys"])
            p_mean_ph = float(pfm["t_air_phys_mean"])
            c0z, c1z = float(pfm["coef_b_z"][0]), float(pfm["coef_b_z"][1])
            for k_ep, pi in enumerate(el_p_idx):
                if p_to - 0.006 <= float(t[pi]) <= p_la + 0.006:
                    dt_ph = float(t_phys[pi]) - p_mean_ph
                    el_ballistic_air[k_ep] = round(c0z + c1z * dt_ph - 0.5 * GRAVITY_M_S2 * (dt_ph ** 2), 3)
            arches_meta.append({
                "code": pj["neutral_code"],
                "t_rel_start_s": round(p_to_ph - t_el_to_phys, 3),
                "t_rel_end_s": round(p_la_ph - t_el_to_phys, 3),
                "s_arc_start_m": round(float(np.interp(p_to, t, cum_arc_m)) - s_arc_0, 3),
                "s_arc_end_m": round(float(np.interp(p_la, t, cum_arc_m)) - s_arc_0, 3),
            })

        v_entry = parts_j[0]["metrics"]["entry_exit_speed"].get("entry_kmh")
        v_exit = parts_j[-1]["metrics"]["entry_exit_speed"].get("exit_kmh")
        v_trans: float | None = None
        trans_dur_s: float | None = None
        trans_glide_m: float | None = None
        if is_combo_el:
            p0_la = float(parts_j[0]["_fit_meta"]["t_la"])
            p1_to = float(parts_j[1]["_fit_meta"]["t_to"])
            trans_dur_s = round(max(0.0, p1_to - p0_la), 2)
            trans_glide_m = round(max(0.0, float(np.interp(p1_to, t, cum_arc_m) - np.interp(p0_la, t, cum_arc_m))), 2)
            m_tr = (t >= p0_la + 0.06) & (t <= p1_to - 0.06)
            if not m_tr.any():
                m_tr = (t >= p0_la) & (t <= p1_to)
            v_trans = round(float(spd_xy[m_tr].mean() * 3.6), 1) if m_tr.any() else None

        ret_el_pct = (
            round(float(v_exit) / float(v_entry) * 100.0, 1)
            if (v_entry is not None and v_exit is not None and float(v_entry) > 0.5)
            else None
        )
        end_to_end_m = round(
            float(np.hypot(fm_last["com_la_xy"][0] - fm_first["com_to_xy"][0], fm_last["com_la_xy"][1] - fm_first["com_to_xy"][1])),
            2,
        )
        tot_air_t = round(sum(float(p["metrics"]["flight_time"]["value"] or 0.0) for p in parts_j), 3)
        tot_air_d = round(sum(float(p["metrics"]["horizontal_distance"]["value"] or 0.0) for p in parts_j), 2)
        tot_arc_d = round(max(0.0, float(np.interp(t_el_la, t, cum_arc_m) - np.interp(t_el_to, t, cum_arc_m))), 2)

        jump_elements.append({
            "id": f"je_{len(jump_elements) + 1}_{re.sub(r'[^A-Za-z0-9]+', '', je_code).lower()}",
            "code": je_code,
            "title_zh": je_title_zh,
            "title_en": je_title_en,
            "is_combo": is_combo_el,
            "part_ids": [p["id"] for p in parts_j],
            "part_codes": part_codes,
            "seek_frame": int(parts_j[0]["seek_frame"]),
            "takeoff_frame": int(parts_j[0]["takeoff_frame"]),
            "landing_frame": int(parts_j[-1]["landing_frame"]),
            "t_prog_start_s": parts_j[0]["t_prog_takeoff_s"],
            "t_prog_end_s": parts_j[-1]["t_prog_landing_s"],
            "takeoff_xy_m": parts_j[0]["takeoff_xy_m"],
            "landing_xy_m": parts_j[-1]["landing_xy_m"],
            "total_air_time_s": tot_air_t,
            "total_air_distance_m": tot_air_d,
            "total_arc_distance_m": tot_arc_d,
            "end_to_end_span_m": end_to_end_m,
            "transition_duration_s": trans_dur_s,
            "transition_glide_distance_m": trans_glide_m,
            "speed_chain_kmh": {
                "entry_kmh": v_entry,
                "approach_window_kmh": parts_j[0]["metrics"]["entry_exit_speed"]["approach_window_kmh"],
                "landing_window_kmh": parts_j[-1]["metrics"]["entry_exit_speed"]["landing_window_kmh"],
                "transition_kmh": v_trans,
                "exit_kmh": v_exit,
                "retention_pct": ret_el_pct,
            },
            "combo_profile": {
                "t_rel_s": [round(float(x), 3) for x in el_t_rel],
                "s_arc_m": [round(float(x), 3) for x in el_s_arc],
                "com_z_m": [round(float(x), 3) for x in com[el_p_idx, 2]],
                "ballistic_air_z_m": el_ballistic_air,
                "blade_min_z_m": [round(float(x), 3) for x in z_min[el_p_idx]],
                "omega_hip_rps": [round(float(x), 2) for x in np.abs(omega_hip_rps[el_p_idx])],
                "I_zz_m2": [round(float(x), 4) for x in I_zz[el_p_idx]],
                "arches": arches_meta,
            },
        })

    for j_clean in jumps_out:
        j_clean.pop("_fit_meta", None)
    for jump in jumps_out:
        if jump["quality_flags"]:
            for metric in jump["metrics"].values():
                if metric.get("tier") in ("T1", "T2"):
                    metric["tier"] = "T3"
                    metric["quality_flags"] = jump["quality_flags"]

    return jumps_out, jump_elements
