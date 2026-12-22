"""Spin-level aggregation, hold centering summary, and 10 Hz bullseye profiles."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..programme_spin import _analyze_spin_hold, _auto_segment_spin_holds
from .common import _metric, _round
from .kinematics import ProgrammeKinematics


def analyze_spins(kin: ProgrammeKinematics) -> list[dict[str, Any]]:
    """Analyze registered spin intervals using steady-core rocker centering and posture holds."""
    t = kin.t
    t0 = kin.t0
    t_phys = kin.t_phys
    dt_phys_node = kin.dt_phys_node
    native_fps = kin.native_fps
    joints = kin.joints
    com = kin.com
    I_zz = kin.I_zz
    be = kin.be
    z_low = kin.z_low
    z_min = kin.z_min
    spd_xy = kin.spd_xy
    hip_yaw = kin.hip_yaw
    spin_hip = kin.spin_hip
    spin_shoulder = kin.spin_shoulder
    phase_ok = kin.phase_ok
    omega_spin_rps = kin.omega_spin_rps
    flight_mask = kin.flight_mask
    spin_mask = kin.spin_mask
    leg_unknown = kin.leg_unknown
    stream_drops = kin.stream_drops
    camera_centers_m = kin.camera_centers_m
    exposure_camera = kin.exposure_camera
    stature = kin.stature

    standing_glide_mask = (~flight_mask) & (~spin_mask) & (spd_xy >= 1.0)
    standing_com_z_m = (
        float(np.percentile(com[standing_glide_mask, 2] - z_min[standing_glide_mask], 85))
        if int(standing_glide_mask.sum()) >= 20
        else (0.55 * stature + 0.07)
    )
    reg_holds = list(kin.events.get("spin_holds", []))
    spins_out: list[dict[str, Any]] = []
    for sp_i, sp in enumerate(kin.spin_intervals):
        a, b = float(sp["source_range_s"][0]), float(sp["source_range_s"][1])
        m_sp = (t >= a) & (t <= b)
        if int(m_sp.sum()) < 20:
            continue
        revs_sp = abs(float(spin_hip[m_sp][-1] - spin_hip[m_sp][0])) / (2.0 * np.pi)
        projected = abs(float(hip_yaw[m_sp][-1] - hip_yaw[m_sp][0])) / (2.0 * np.pi)
        dur_sp = float(t[m_sp][-1] - t[m_sp][0])
        dur_sp_phys = float(t_phys[m_sp][-1] - t_phys[m_sp][0])
        shoulder_revs = abs(float(spin_shoulder[m_sp][-1] - spin_shoulder[m_sp][0])) / (2 * np.pi)
        core_phases = spin_hip[m_sp & (t >= a + 0.1) & (t <= b - 0.1)]
        inner_revs = abs(float(core_phases[-1] - core_phases[0])) / (2.0 * np.pi) if len(core_phases) else 0.0
        spin_risk = bool((leg_unknown[m_sp] | stream_drops[m_sp] | ~phase_ok[m_sp]).any())
        spin_risk |= abs(revs_sp - projected) > 0.35
        rps_sp = np.abs(omega_spin_rps[m_sp])
        sustained_1p2_revs = float(np.sum(rps_sp[rps_sp >= 1.2] * dt_phys_node[m_sp][rps_sp >= 1.2]))

        matched = [
            h for h in reg_holds
            if float(h["range"][0]) >= a - 0.35 and float(h["range"][1]) <= b + 0.35
        ]
        if not matched:
            matched = _auto_segment_spin_holds(t, m_sp, joints, be, spin_hip, stature_m=stature)
        holds_analyzed = [
            res for h in matched
            if (
                res := _analyze_spin_hold(
                    h,
                    t,
                    t0,
                    joints,
                    be,
                    spin_hip,
                    omega_spin_rps,
                    camera_centers_m,
                    t_phys=t_phys,
                    spin_code=sp.get("code"),
                    com=com,
                    standing_com_z_m=standing_com_z_m,
                )
            ) is not None
        ]
        if holds_analyzed:
            w_dur = np.array([h["duration_s"] for h in holds_analyzed], dtype=np.float64)
            steady_p50 = float(np.sum(w_dur * np.array([h["centering_p50_cm"] for h in holds_analyzed])) / np.sum(w_dur))
            hold_rps_vals = [h["mean_rps"] for h in holds_analyzed if h["duration_s"] >= 0.8]
            if len(hold_rps_vals) >= 2:
                fwd_ratios = [
                    hold_rps_vals[j_h] / max(hold_rps_vals[i_h], 0.1)
                    for i_h in range(len(hold_rps_vals))
                    for j_h in range(i_h + 1, len(hold_rps_vals))
                ]
                accel_ratio = max(fwd_ratios)
                last_to_first_rps = hold_rps_vals[-1] / max(hold_rps_vals[0], 0.1)
            else:
                accel_ratio = 1.0
                last_to_first_rps = 1.0
            for hold in holds_analyzed:
                lo, hi = hold["frame_range"]
                if leg_unknown[lo : hi + 1].any():
                    hold["centering_tier"] = "T3"
                    hold["pose_review"] = True
            any_t3 = any(h["centering_tier"] == "T3" for h in holds_analyzed)
            trans_vals = [h["los_decomposition_cm"]["transverse_std_cm"] for h in holds_analyzed if h["los_decomposition_cm"]]
            los_vals = [h["los_decomposition_cm"]["los_std_cm"] for h in holds_analyzed if h["los_decomposition_cm"]]
            med_trans = float(np.median(trans_vals)) if trans_vals else None
            med_los = float(np.median(los_vals)) if los_vals else None
        else:
            steady_p50, accel_ratio, last_to_first_rps, any_t3, med_trans, med_los = None, 1.0, 1.0, True, None, None

        sp_idx = np.flatnonzero(m_sp)
        step_p = max(1, int(round(native_fps / 10.0)))
        sp_sub = sp_idx[::step_p]
        rk_l = 0.65 * be[sp_sub, 0, 2, :2] + 0.35 * be[sp_sub, 0, 1, :2]
        rk_r = 0.65 * be[sp_sub, 1, 2, :2] + 0.35 * be[sp_sub, 1, 1, :2]
        sup_xy_sp = np.where((z_low[sp_sub, 0] < z_low[sp_sub, 1])[:, None], rk_l, rk_r)
        sp_origin = np.median(sup_xy_sp, axis=0)
        holds_sum_revs = round(float(sum(h["revolutions"] for h in holds_analyzed)), 2)
        sp_hold_idx: list[int] = []
        sp_core_flag: list[int] = []
        sp_sup_foot_idx: list[int] = []
        sp_rel_xy_cm: list[list[float]] = []
        for k_s, i_s in enumerate(sp_sub):
            hi_match = -1
            core_match = 0
            for h_k, h_an in enumerate(holds_analyzed):
                fr_h = h_an["frame_range"]
                if fr_h[0] <= int(i_s) <= fr_h[1]:
                    hi_match = h_k
                    cfr_h = h_an["steady_core_frame_range"]
                    if cfr_h[0] <= int(i_s) <= cfr_h[1]:
                        core_match = 1
                    break
            if hi_match >= 0:
                h_matched = holds_analyzed[hi_match]
                f_s = 0 if h_matched["support_foot"] == "left" else 1
                pt_xy = rk_l[k_s] if f_s == 0 else rk_r[k_s]
                ref_ctr = h_matched["steady_center_xy_m"]
            else:
                f_s = 0 if float(z_low[i_s, 0]) < float(z_low[i_s, 1]) else 1
                pt_xy = rk_l[k_s] if f_s == 0 else rk_r[k_s]
                if holds_analyzed:
                    same_ft_holds = [
                        h_c for h_c in holds_analyzed if (0 if h_c["support_foot"] == "left" else 1) == f_s
                    ] or holds_analyzed
                    nearest_h = min(
                        same_ft_holds,
                        key=lambda h_c: min(abs(int(i_s) - h_c["frame_range"][0]), abs(int(i_s) - h_c["frame_range"][1])),
                    )
                    ref_ctr = nearest_h["steady_center_xy_m"]
                else:
                    ref_ctr = sp_origin
            sp_hold_idx.append(hi_match)
            sp_core_flag.append(core_match)
            sp_sup_foot_idx.append(int(f_s))
            sp_rel_xy_cm.append([
                round(float((pt_xy[0] - ref_ctr[0]) * 100.0), 1),
                round(float((pt_xy[1] - ref_ctr[1]) * 100.0), 1),
            ])

        spins_out.append({
            "id": f"spin_{sp_i + 1}",
            "name": sp["name"],
            "code": sp.get("code"),
            "title_zh": sp.get("title_zh", sp["name"]),
            "title_en": sp.get("title_en", sp["name"]),
            "frame_range": [int(sp_idx[0]), int(sp_idx[-1])],
            "t_prog_range": sp["t_prog_range"],
            "duration_s": round(dur_sp, 2),
            "center_xy_m": [round(float(sp_origin[0]), 2), round(float(sp_origin[1]), 2)],
            "metrics": {
                "total_revolutions": _metric(
                    round(revs_sp, 2), "rev", "T2" if spin_risk or abs(revs_sp - shoulder_revs) > 0.15 else "T1",
                    uncertainty=f"固定窗口髋肩净转差 {abs(revs_sp - shoulder_revs):.2f} 圈。两端各收 0.1 秒得 {inner_revs:.2f} 圈",
                    definition="整组登记时间窗首尾骨盆航向净转角的绝对值除以 360°。合格姿态的认定另需技术审查。",
                    inputs_priors=(
                        "原片整数时间戳和登记窗口。两条骨盆轴共同估计航向，"
                        f"单独用双髋连线为 {projected:.2f} 圈，胸廓双轴为 {shoulder_revs:.2f} 圈。"
                        if exposure_camera is not None
                        else "原片整数时间戳、登记窗口和重建骨盆航向展开。"
                    ),
                    uncertainty_basis=f"各姿态累计 {holds_sum_revs} 圈，核心高速段累计 {sustained_1p2_revs:.2f} 圈。窗口变化为敏感性对照。",
                    upgrade_path="保留样本与阈值设置，复核假设敏感性。",
                    extra={
                        "holds_sum_revolutions": holds_sum_revs,
                        "phase_method": "smplx_two_axis" if exposure_camera is not None else "lateral",
                        "projected_hip_revolutions": round(projected, 3),
                        "upper_revolutions": round(shoulder_revs, 3),
                        "phase_inferred_samples": int((~phase_ok[m_sp]).sum()),
                        "sustained_gt1p2rps_revolutions": round(sustained_1p2_revs, 2),
                    },
                ),
                "mean_rps": _metric(
                    round(revs_sp / max(dur_sp_phys, 1e-6), 2), "rev/s", "T3" if spin_risk else "T2",
                    uncertainty="依赖计时窗口和髋肩相位。峰值用平滑后绝对转速 P98 与均速的较大值",
                    definition="旋转总圈数除以旋转持续时长（并附 98 分位峰值转速）。",
                    inputs_priors=(
                        "均速用骨盆净转和动作时间。峰值用骨盆和胸廓相位各半，平滑 σ=0.14 秒。"
                        if exposure_camera is not None
                        else "均速用骨盆净转和原片时间。峰值用髋肩各半的展开相位，平滑 σ=0.14 秒。"
                    ),
                    uncertainty_basis="圈数与角速度受姿态深度、相位解卷绕和时间步异常影响。",
                    upgrade_path="保留样本与阈值设置，复核假设敏感性。",
                    extra={
                        "window_inner_revs": round(inner_revs, 2),
                        "shoulder_revs": round(shoulder_revs, 2),
                        "peak_rps": round(max(revs_sp / max(dur_sp_phys, 1e-6), float(np.percentile(rps_sp, 98))), 2),
                        "acceleration_ratio": round(accel_ratio, 2),
                        "last_to_first_rps_ratio": round(last_to_first_rps, 2),
                    },
                ),
                "steady_centering_p50": _metric(
                    _round(steady_p50, 1), "cm", "T3" if any_t3 else "T2",
                    uncertainty=f"横向 σ≈{_round(med_trans, 1)} cm / 视线轴 σ≈{_round(med_los, 1)} cm" if med_trans is not None else "视镜头景深而定",
                    definition="在各单姿态稳态段内，经速度门控裁切（首尾至少裁去 0.20 s，且当平滑冰面移速 > 0.45 m/s 时单端最多裁切 25% 以剔除入转减速与换姿滑移）后，支撑冰刀前掌旋转弧（B_rocker = 0.65·B_front + 0.35·B_mid）到各自稳态中心的中位半径加权均值。",
                    inputs_priors="支撑冰刀前掌旋转弧冰面坐标（0.65·B_front + 0.35·B_mid）+ 相机光心视线分解（若有）。",
                    uncertainty_basis="横向及视线方向 σ 是段内位置散布，含实际移动及反演误差。前掌点是固定刀身代理点。",
                    upgrade_path="结合独立同步视角与接触标注，核查视线漂移及支点位置。",
                    extra={"transverse_std_cm": _round(med_trans, 1), "los_std_cm": _round(med_los, 1)},
                ),
            },
            "holds": holds_analyzed,
            "profile": {
                "frame_idx": [int(i) for i in sp_sub],
                "t_rel_s": [round(float(t[i] - a), 2) for i in sp_sub],
                "rps": [round(float(abs(omega_spin_rps[i])), 2) for i in sp_sub],
                "blade_xy_rel_cm": sp_rel_xy_cm,
                "I_zz_m2": [round(float(I_zz[i]), 4) for i in sp_sub],
                "hold_index": sp_hold_idx,
                "is_steady_core": sp_core_flag,
                "support_foot_idx": sp_sup_foot_idx,
            },
        })

    return spins_out
