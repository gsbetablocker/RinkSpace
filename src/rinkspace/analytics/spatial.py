"""Ice coverage, pacing/overview summaries, 3D spatial expression, and 10 Hz interactive timeline."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .common import _metric, _round
from .footwork import FootworkResult
from .kinematics import ProgrammeKinematics
from .skating_quality import SupportEdgeworkState


def _stadium_signed_distance(
    x: np.ndarray,
    y: np.ndarray,
    half_len: float,
    half_wid: float,
    corner_r: float,
) -> np.ndarray:
    """Signed distance to rounded-rectangle rink boundary (negative inside ice)."""
    r = min(corner_r, half_len, half_wid)
    qx = np.abs(x) - (half_len - r)
    qy = np.abs(y) - (half_wid - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _compute_ice_coverage(
    com_xy: np.ndarray,
    speed_m_s: np.ndarray,
    active_mask: np.ndarray,
    dt_node: np.ndarray,
    rink_len: float = 60.0,
    rink_wid: float = 30.0,
    corner_r: float = 8.5,
    grid_step_m: float = 0.25,
) -> dict[str, Any]:
    """Compute parameter-transparent geometric sweep, grid-cell, high-speed, and quadrant coverage."""
    hl, hw = 0.5 * rink_len, 0.5 * rink_wid
    xs = np.arange(-hl + 0.5 * grid_step_m, hl, grid_step_m)
    ys = np.arange(-hw + 0.5 * grid_step_m, hw, grid_step_m)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    sdf = _stadium_signed_distance(gx, gy, hl, hw, corner_r)
    in_ice = sdf <= 0.0
    cell_area = grid_step_m ** 2
    ice_area = float(in_ice.sum() * cell_area)

    pts_all = com_xy
    step_d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_all, axis=0), axis=-1))]
    keep = np.zeros(len(pts_all), dtype=bool)
    last_s = -1.0
    for i, s in enumerate(step_d):
        if s - last_s >= 0.15 or i == len(pts_all) - 1:
            keep[i] = True
            last_s = s
    route = pts_all[keep]
    route_fast = pts_all[keep & active_mask & (speed_m_s >= 18.0 / 3.6)]

    ice_pts = np.column_stack([gx[in_ice], gy[in_ice]])
    min_d2 = np.full(len(ice_pts), np.inf, dtype=np.float64)
    chunk = 400
    for k in range(0, len(route), chunk):
        sub = route[k : k + chunk]
        d2 = ((ice_pts[:, None, 0] - sub[None, :, 0]) ** 2 + (ice_pts[:, None, 1] - sub[None, :, 1]) ** 2).min(axis=1)
        min_d2 = np.minimum(min_d2, d2)
    cov_r15 = float((min_d2 <= 1.5 ** 2).mean() * 100.0)
    cov_r20 = float((min_d2 <= 2.0 ** 2).mean() * 100.0)

    if len(route_fast) > 0:
        min_d2_f = np.full(len(ice_pts), np.inf, dtype=np.float64)
        for k in range(0, len(route_fast), chunk):
            sub = route_fast[k : k + chunk]
            d2 = ((ice_pts[:, None, 0] - sub[None, :, 0]) ** 2 + (ice_pts[:, None, 1] - sub[None, :, 1]) ** 2).min(axis=1)
            min_d2_f = np.minimum(min_d2_f, d2)
        cov_fast_r15 = float((min_d2_f <= 1.5 ** 2).mean() * 100.0)
    else:
        cov_fast_r15 = 0.0

    cx = np.arange(-hl + 1.0, hl, 2.0)
    cy = np.arange(-hw + 1.0, hw, 2.0)
    cgx, cgy = np.meshgrid(cx, cy, indexing="xy")
    c_in = _stadium_signed_distance(cgx, cgy, hl, hw, corner_r) <= 0.0
    ix = np.clip(np.floor((com_xy[:, 0] + hl) / 2.0).astype(int), 0, len(cx) - 1)
    iy = np.clip(np.floor((com_xy[:, 1] + hw) / 2.0).astype(int), 0, len(cy) - 1)
    visited = np.zeros_like(c_in, dtype=bool)
    visited[iy, ix] = True
    grid_2m_pct = float((visited & c_in).sum() / max(int(c_in.sum()), 1) * 100.0)

    pt_sdf = _stadium_signed_distance(com_xy[:, 0], com_xy[:, 1], hl, hw, corner_r)
    dist_to_board = np.maximum(-pt_sdf, 0.0)
    act_ds = np.linalg.norm(np.diff(com_xy, axis=0), axis=-1)
    act_edge = active_mask[:-1] & active_mask[1:]
    near_edge = act_edge & (0.5 * (dist_to_board[:-1] + dist_to_board[1:]) <= 3.0)
    near_board_pct = float(act_ds[near_edge].sum() / max(act_ds[act_edge].sum(), 1e-6) * 100.0)

    act_xy = com_xy[active_mask]
    act_dt = dt_node[active_mask]
    tot_dt = float(act_dt.sum())
    quads = {
        "q1_pos_x_pos_y": float(act_dt[(act_xy[:, 0] >= 0) & (act_xy[:, 1] >= 0)].sum() / max(tot_dt, 1e-6) * 100.0),
        "q2_neg_x_pos_y": float(act_dt[(act_xy[:, 0] < 0) & (act_xy[:, 1] >= 0)].sum() / max(tot_dt, 1e-6) * 100.0),
        "q3_neg_x_neg_y": float(act_dt[(act_xy[:, 0] < 0) & (act_xy[:, 1] < 0)].sum() / max(tot_dt, 1e-6) * 100.0),
        "q4_pos_x_neg_y": float(act_dt[(act_xy[:, 0] >= 0) & (act_xy[:, 1] < 0)].sum() / max(tot_dt, 1e-6) * 100.0),
    }
    mid_xy_c = 0.5 * (com_xy[:-1] + com_xy[1:])
    tot_act_ds = float(act_ds[act_edge].sum())
    quads_dist = {
        "q1_pos_x_pos_y": float(act_ds[act_edge & (mid_xy_c[:, 0] >= 0) & (mid_xy_c[:, 1] >= 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
        "q2_neg_x_pos_y": float(act_ds[act_edge & (mid_xy_c[:, 0] < 0) & (mid_xy_c[:, 1] >= 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
        "q3_neg_x_neg_y": float(act_ds[act_edge & (mid_xy_c[:, 0] < 0) & (mid_xy_c[:, 1] < 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
        "q4_pos_x_neg_y": float(act_ds[act_edge & (mid_xy_c[:, 0] >= 0) & (mid_xy_c[:, 1] < 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
    }
    q_vals_t = list(quads.values())
    q_spread_pp = max(q_vals_t) - min(q_vals_t) if q_vals_t else 0.0
    probs = np.array([v / 100.0 for v in quads.values()], dtype=np.float64)
    probs = probs[probs > 1e-9]
    entropy = float(-np.sum(probs * np.log(probs)) / np.log(4.0)) if len(probs) else 0.0

    hx = np.clip(np.floor((com_xy[:, 0] + hl) / 5.0).astype(int), 0, 11)
    hy = np.clip(np.floor((com_xy[:, 1] + hw) / 5.0).astype(int), 0, 5)
    dwell = np.zeros((6, 12), dtype=np.float64)
    np.add.at(dwell, (hy[active_mask], hx[active_mask]), dt_node[active_mask])

    return {
        "ice_area_m2": round(ice_area, 1),
        "sweep_r15_pct": round(cov_r15, 1),
        "sweep_r20_pct": round(cov_r20, 1),
        "grid_2m_pct": round(grid_2m_pct, 1),
        "high_speed_sweep_r15_pct": round(cov_fast_r15, 1),
        "high_speed_sweep_threshold_kmh": 18.0,
        "near_board_3m_pct": round(near_board_pct, 1),
        "quadrants_pct": {k: round(v, 1) for k, v in quads.items()},
        "quadrants_distance_pct": {k: round(v, 1) for k, v in quads_dist.items()},
        "quadrant_max_minus_min_pp": round(q_spread_pp, 1),
        "quadrant_balance_entropy": round(entropy, 3),
        "dwell_grid_6x12_s": [[round(float(v), 2) for v in row] for row in dwell],
    }


def build_pacing_and_overview(
    kin: ProgrammeKinematics,
    fw: FootworkResult,
    cov: dict[str, Any],
    rg: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build overview metrics and full/open-ice pacing distributions."""
    t_prog = kin.t_prog
    dt_node = kin.dt_node
    dt_pts_node = kin.dt_pts_node
    dt_arr = kin.dt_arr
    ds_all = kin.ds_all
    spd_xy = kin.spd_xy
    active_mask = kin.active_mask
    active_edge = kin.active_edge
    speed_ok = kin.speed_ok
    total_dur_s = kin.total_dur_s
    active_dur_s = kin.active_dur_s

    high_spd_pct = float(dt_node[active_mask & (spd_xy >= 18.0 / 3.6)].sum() / max(active_dur_s, 1e-6) * 100.0)

    act_kmh_samples = spd_xy[active_mask] * 3.6
    bins = [0, 5, 10, 15, 18, 22, 26, 35]
    hist_counts, _ = np.histogram(act_kmh_samples, bins=bins, weights=dt_node[active_mask])
    speed_hist = [
        {"range_kmh": [bins[i], bins[i + 1]], "pct": round(float(hist_counts[i] / max(active_dur_s, 1e-6) * 100.0), 1)}
        for i in range(len(bins) - 1)
    ]

    def _window_pacing(t_a: float, t_b: float) -> dict[str, Any]:
        wm = active_mask & (t_prog >= t_a) & (t_prog < t_b)
        we = active_edge & (t_prog[:-1] >= t_a) & (t_prog[1:] <= t_b)
        wd = float(ds_all[we].sum())
        wt_pts = float(dt_pts_node[wm].sum())
        wt_phys = float(dt_arr[we].sum())
        return {
            "t_prog_range": [round(t_a, 1), round(t_b, 1)],
            "active_duration_s": round(wt_pts, 2),
            "active_distance_m": round(wd, 1),
            "active_mean_kmh": round(wd / max(wt_phys, 1e-6) * 3.6, 2) if wt_phys > 0 else 0.0,
            "peak_kmh": round(float(spd_xy[wm & speed_ok].max() * 3.6), 2) if (wm & speed_ok).any() else None,
            "high_speed_gt18_pct": round(float(dt_pts_node[wm & (spd_xy >= 18.0 / 3.6)].sum() / max(wt_pts, 1e-6) * 100.0), 1) if wt_pts > 0 else 0.0,
        }

    mid_t = 0.5 * total_dur_s
    first_half = _window_pacing(0.0, mid_t)
    second_half = _window_pacing(mid_t, total_dur_s + 0.01)
    thirds = [_window_pacing(i * total_dur_s / 3.0, (i + 1) * total_dur_s / 3.0 + (0.01 if i == 2 else 0.0)) for i in range(3)]

    def _masked_window_kmh(mask: np.ndarray, ta: float, tb_: float) -> tuple[float, float]:
        wm = mask & (t_prog >= ta) & (t_prog <= tb_)
        we = mask[:-1] & mask[1:] & (t_prog[:-1] >= ta) & (t_prog[1:] <= tb_)
        wt_phys = float(dt_arr[we].sum())
        wt_pts = float(dt_pts_node[wm].sum())
        wd = float(ds_all[we].sum())
        return (round(wd / max(wt_phys, 1e-6) * 3.6, 2) if wt_phys > 0.2 else 0.0, round(wt_pts, 2))

    excl_spin_io_mask = active_mask & (~kin.spin_io_mask)
    open_ice_mask = active_mask & (~kin.spin_io_mask) & (~fw.dense_fw_mask)
    sio_1, _ = _masked_window_kmh(excl_spin_io_mask, 0.0, mid_t)
    sio_2, _ = _masked_window_kmh(excl_spin_io_mask, mid_t, total_dur_s + 0.01)
    oi_1, oi_1_t = _masked_window_kmh(open_ice_mask, 0.0, mid_t)
    oi_2, oi_2_t = _masked_window_kmh(open_ice_mask, mid_t, total_dur_s + 0.01)
    fw_zone_kmh, fw_zone_t = (
        _masked_window_kmh(active_mask, fw.best_fw_ta, fw.best_fw_tb) if fw.best_fw_cnt >= 6 else (0.0, 0.0)
    )
    oi_h1 = open_ice_mask & (t_prog < mid_t)
    oi_h2 = open_ice_mask & (t_prog >= mid_t)
    p75_1 = round(float(np.percentile(spd_xy[oi_h1] * 3.6, 75)), 1) if oi_h1.any() else 0.0
    p75_2 = round(float(np.percentile(spd_xy[oi_h2] * 3.6, 75)), 1) if oi_h2.any() else 0.0

    overview = {
        "active_average_speed": _metric(
            round(kin.active_avg_kmh, 2), "km/h", "T1",
            uncertainty=f"静止阈值从 0.60 改至 0.90 m/s 的变化 {kin.active_avg_hi_kmh - kin.active_avg_kmh:+.2f} km/h",
            definition="排除旋转段及明确原地静止/站立舞蹈段后，有效滑行距离除以有效滑行时长。",
            inputs_priors=f"{kin.native_fps:g} Hz 质心水平平滑轨迹 + 旋转区间登记 + 原地速度规则（v < 0.60 m/s 持续 ≥ 0.50 s）。",
            uncertainty_basis=f"有效滑行 {round(active_dur_s, 1)} s / {round(kin.active_dist_m, 1)} m；剔除旋转 {round(kin.spin_dur_s, 1)} s 与原地 {round(kin.stat_dur_s, 1)} s；全片均速为 {round(kin.all_avg_kmh, 2)} km/h。",
            upgrade_path="结合独立场地尺度及同片分段复查。",
            extra={"all_programme_mean_kmh": round(kin.all_avg_kmh, 2), "threshold_09mps_kmh": round(kin.active_avg_hi_kmh, 2)},
        ),
        "peak_speed": _metric(
            _round(kin.peak_kmh, 1), "km/h", "T1",
            uncertainty="平滑峰值对滤波尺度、时间异常排除窗口和米制比例敏感",
            definition="非旋转、非静止且可判读段内平滑质心水平速度的最大值。排除图像异常步及前后各 0.32 秒。",
            inputs_priors="质心位置 σ=0.08 s 滤波、速度 σ=0.14 s 滤波后的动作时钟导数。",
            uncertainty_basis=f"出现在节目第 {kin.peak_t_prog:.2f} s。" if kin.i_peak is not None else "没有可用的速度峰值样本。",
            upgrade_path="保留样本与阈值设置，复核假设敏感性。",
            extra={"t_prog_s": _round(kin.peak_t_prog, 2), "frame": kin.i_peak},
        ),
        "active_distance": _metric(
            round(kin.active_dist_m, 1), "m", "T1",
            uncertainty="距离随假定冰场尺度变化，未独立核实绝对尺度",
            definition="排除旋转与原地段后，质心在冰面投影的累计有效滑行路径长度。",
            inputs_priors="冻结冰场标定坐标下的质心水平弧长积分。",
            uncertainty_basis=f"全片总路径（含旋转及原地微动）为 {round(kin.total_dist_m, 1)} m。",
            upgrade_path="使用独立的场地测量检查条件尺度。",
            extra={"total_distance_m": round(kin.total_dist_m, 1)},
        ),
        "ice_coverage_geometric": _metric(
            cov["sweep_r15_pct"], "%", "T1",
            uncertainty="口径透明（另附 r=2.0 m 与 2 m 网格）",
            definition="全片平滑质心轨迹按约 0.15 m 间距抽点，以 0.25 m 格心统计半径 1.5 m 的覆盖面积占圆角冰面比例。",
            inputs_priors=f"冰场几何 {rg['length']:.1f}×{rg['width']:.1f} m（圆角 {rg['corner_radius']:.1f} m，面积 {cov['ice_area_m2']} m²）。",
            uncertainty_basis=f"对照：r=2.0 m 扫掠 {cov['sweep_r20_pct']}%，2×2 m 网格触达 {cov['grid_2m_pct']}%，高速(≥18 km/h)扫掠 {cov['high_speed_sweep_r15_pct']}%；四象限时间极差 {cov['quadrant_max_minus_min_pp']} pp。",
            upgrade_path="保留样本与阈值设置，复核假设敏感性。",
            extra=cov,
        ),
        "high_speed_ratio": _metric(
            round(high_spd_pct, 1), "%", "T1",
            uncertainty="门槛附近的分类对尺度及速度滤波敏感",
            definition="有效滑行时间中，瞬时水平速度达到或超过 18 km/h（5.0 m/s）的时间占比。",
            inputs_priors="有效滑行段平滑质心水平速度序列。",
            uncertainty_basis="对单帧局部抖动不敏感，边界误差主要来自条件米制尺度。",
            upgrade_path="保留样本与阈值设置，复核假设敏感性。",
        ),
    }

    pacing_and_distribution = {
        "tier": "T1",
        "speed_histogram_kmh": speed_hist,
        "halves_profile": {
            "first_half": first_half,
            "second_half": second_half,
            "second_to_first_speed_ratio": round(
                second_half["active_mean_kmh"] / max(first_half["active_mean_kmh"], 1e-6), 3
            ),
        },
        "open_ice_pacing": {
            "excl_spin_io_halves_kmh": [sio_1, sio_2],
            "excl_spin_io_ratio": round(sio_2 / max(sio_1, 1e-6), 3) if sio_1 > 0 else 0.0,
            "dense_footwork_window": (
                {
                    "code": str(fw.reg_stsq[0].get("code", "StSq")) if fw.reg_stsq else "StSq",
                    "frame_range": [
                        int(np.searchsorted(t_prog, fw.best_fw_ta)),
                        min(kin.n - 1, int(np.searchsorted(t_prog, fw.best_fw_tb))),
                    ],
                    "t_prog_range": [round(fw.best_fw_ta, 1), round(fw.best_fw_tb, 1)],
                    "turn_count": fw.best_fw_cnt,
                    "active_mean_kmh": fw_zone_kmh,
                    "active_duration_s": fw_zone_t,
                }
                if fw.best_fw_cnt >= 6
                else None
            ),
            "open_ice_halves_kmh": [oi_1, oi_2],
            "open_ice_halves_duration_s": [oi_1_t, oi_2_t],
            "open_ice_second_to_first_ratio": round(oi_2 / max(oi_1, 1e-6), 3) if (oi_1 > 0 and oi_2 > 0) else None,
            "cruising_p75_halves_kmh": [p75_1, p75_2],
            "peak_halves_kmh": [first_half["peak_kmh"], second_half["peak_kmh"]],
        },
        "thirds_profile": thirds,
    }

    return overview, pacing_and_distribution


def analyze_spatial_and_expression(
    kin: ProgrammeKinematics,
    se: SupportEdgeworkState,
    judges_side_y_sign: int | None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute vertical levels, kinesphere, upper-body independent wrist path, and facing-judges share."""
    joints = kin.joints
    rot = kin.rot
    com = kin.com
    be = kin.be
    dt_med = kin.dt_med
    dt_node = kin.dt_node
    active_mask = kin.active_mask
    stat_mask = kin.stat_mask
    flight_mask = kin.flight_mask
    spin_mask = kin.spin_mask
    stature = kin.stature
    flat_on = se.flat_on

    distal_ids = [15, 20, 21, 7, 8]
    distal_r = np.linalg.norm(joints[:, distal_ids, :] - com[:, None, :], axis=-1).mean(axis=-1)
    kin_p10 = float(np.percentile(distal_r, 10))
    kin_p90 = float(np.percentile(distal_r, 90))

    w_chest_L = np.einsum("nji,nj->ni", rot[:, 9], joints[:, 20] - joints[:, 9])
    w_chest_R = np.einsum("nji,nj->ni", rot[:, 9], joints[:, 21] - joints[:, 9])
    wrist_sig_s = 0.08
    w_sig_fr = max(wrist_sig_s / max(dt_med, 1e-6), 0.5)
    w_chest_L_sm = gaussian_filter1d(w_chest_L, sigma=w_sig_fr, axis=0)
    w_chest_R_sm = gaussian_filter1d(w_chest_R, sigma=w_sig_fr, axis=0)
    ds_wrist_local = (
        np.linalg.norm(np.diff(w_chest_L_sm, axis=0), axis=-1)
        + np.linalg.norm(np.diff(w_chest_R_sm, axis=0), axis=-1)
    )
    upper_indep_m = float(ds_wrist_local.sum())
    upper_indep_glide_m = float(ds_wrist_local[active_mask[:-1] & active_mask[1:] & (~flight_mask[:-1])].sum())
    upper_indep_spin_m = float(ds_wrist_local[spin_mask[:-1] & spin_mask[1:]].sum())

    gnd_ank_dz = np.concatenate([
        joints[flat_on[:, 0] & (~flight_mask), 7, 2] - be[flat_on[:, 0] & (~flight_mask), 0, 1, 2],
        joints[flat_on[:, 1] & (~flight_mask), 8, 2] - be[flat_on[:, 1] & (~flight_mask), 1, 1, 2],
    ])
    if len(gnd_ank_dz) >= 15:
        h_skate_m = float(np.clip(float(np.median(gnd_ank_dz)) - 0.052 * stature, 0.0, 0.12))
    else:
        h_skate_m = 0.07 if "blade_endpoints_world_m" in kin.packet else 0.0
    z_norm = (com[:, 2] - h_skate_m) / max(stature, 1.0)
    min_knee_world_z = np.minimum(joints[:, 4, 2], joints[:, 5, 2])
    true_kneel_mask = (z_norm < 0.34) & ((min_knee_world_z < 0.14) | (joints[:, 0, 2] < 0.30))
    low_sit_lunge_mask = ((z_norm >= 0.34) & (z_norm < 0.46)) | ((z_norm < 0.34) & (~true_kneel_mask))
    tot_node_dt = float(dt_node.sum())
    vert_levels = {
        "airborne": round(float(dt_node[flight_mask].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "upright_high": round(float(dt_node[(~flight_mask) & (z_norm >= 0.56)].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "athletic_knee_bend": round(float(dt_node[(~flight_mask) & (z_norm >= 0.46) & (z_norm < 0.56)].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "low_sit_or_lunge": round(float(dt_node[(~flight_mask) & low_sit_lunge_mask].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "ice_level_kneel_or_slide": round(float(dt_node[(~flight_mask) & true_kneel_mask].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
    }
    ns_mask = ~spin_mask
    ns_dt = float(dt_node[ns_mask].sum())
    non_spin_vert_levels = {
        "airborne": round(float(dt_node[ns_mask & flight_mask].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "upright_high": round(float(dt_node[ns_mask & (~flight_mask) & (z_norm >= 0.56)].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "athletic_knee_bend": round(float(dt_node[ns_mask & (~flight_mask) & (z_norm >= 0.46) & (z_norm < 0.56)].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "low_sit_or_lunge": round(float(dt_node[ns_mask & (~flight_mask) & low_sit_lunge_mask].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "ice_level_kneel_or_slide": round(float(dt_node[ns_mask & (~flight_mask) & true_kneel_mask].sum() / max(ns_dt, 1e-6) * 100.0), 1),
    }

    facing_judges_pct: float | None = None
    facing_gliding_pct: float | None = None
    facing_poses_pct: float | None = None
    facing_away_pct: float | None = None
    if judges_side_y_sign in (-1, 1):
        sh_v = joints[:, 16, :2] - joints[:, 17, :2]
        chest_fwd = np.column_stack([sh_v[:, 1], -sh_v[:, 0]])
        cn = np.linalg.norm(chest_fwd, axis=-1)
        valid_all_ns = (active_mask | stat_mask) & (cn > 0.12)
        if valid_all_ns.any():
            cos_j = (chest_fwd[valid_all_ns, 1] * float(judges_side_y_sign)) / cn[valid_all_ns]
            dt_ns_cf = dt_node[valid_all_ns]
            facing_judges_pct = round(float(dt_ns_cf[cos_j > 0.35].sum() / max(dt_ns_cf.sum(), 1e-6) * 100.0), 1)
            facing_away_pct = round(float(dt_ns_cf[cos_j < -0.35].sum() / max(dt_ns_cf.sum(), 1e-6) * 100.0), 1)
        valid_gl = active_mask & (cn > 0.12)
        if valid_gl.any():
            cos_gl = (chest_fwd[valid_gl, 1] * float(judges_side_y_sign)) / cn[valid_gl]
            facing_gliding_pct = round(float(dt_node[valid_gl][cos_gl > 0.35].sum() / max(dt_node[valid_gl].sum(), 1e-6) * 100.0), 1)
        valid_st = stat_mask & (cn > 0.12)
        if valid_st.any():
            cos_st = (chest_fwd[valid_st, 1] * float(judges_side_y_sign)) / cn[valid_st]
            facing_poses_pct = round(float(dt_node[valid_st][cos_st > 0.35].sum() / max(dt_node[valid_st].sum(), 1e-6) * 100.0), 1)

    spatial = {
        "vertical_levels": _metric(
            round(float(com[:, 2].max() - com[:, 2].min()), 2), "m", "T2",
            uncertainty="未校准绝对误差，参见模型与窗口假设",
            definition="全片质心高度总跨度及扣除冰鞋跟刃抬高后按裸足身高归一化（0.56 / 0.46 / 0.34）的五档垂直空间层次分布。",
            inputs_priors=f"24 质量段合成质心世界高度 z_CoM(t)、裸足身高与冰鞋抬高估计（h_skate≈{round(h_skate_m * 100, 1)} cm）。",
            uncertainty_basis=f"质心高度范围 [{round(float(com[:, 2].min()), 2)}, {round(float(com[:, 2].max()), 2)}] m；低姿档涵盖深刃压低、弓步滑行与蹲转。",
            upgrade_path="保留样本与阈值设置，复核假设敏感性。",
            extra={
                "com_z_range_m": [round(float(com[:, 2].min()), 2), round(float(com[:, 2].max()), 2)],
                "skate_elevation_m": round(h_skate_m, 3),
                "levels_pct": vert_levels,
                "non_spin_levels_pct": non_spin_vert_levels,
            },
        ),
        "kinesphere": _metric(
            round(float(distal_r.mean()), 3), "m", "T2",
            uncertainty="未校准绝对误差，参见模型与窗口假设",
            definition="头顶、双腕、双踝五个肢体末端相对质心的平均空间伸展半径（个人空间展幅），及 P90/P10 张合对比度。",
            inputs_priors="3D SMPL-X 骨架关节坐标。",
            uncertainty_basis=f"P10={round(kin_p10, 3)} m, P90={round(kin_p90, 3)} m，张合对比 {round(kin_p90 / max(kin_p10, 1e-4), 2)}×。",
            upgrade_path="多机位约束手臂远端深度可进一步提升精度。",
            extra={
                "p10_m": round(kin_p10, 3),
                "p90_m": round(kin_p90, 3),
                "expansion_contrast_p90_p10": round(kin_p90 / max(kin_p10, 1e-4), 2),
                "upper_body_independent_wrist_path_m": round(upper_indep_m, 1),
            },
        ),
        "upper_body_wrist_path_t3": _metric(
            round(upper_indep_m, 1), "m", "T3",
            uncertainty="未校准绝对误差，参见模型与窗口假设",
            definition="将双腕坐标转入胸廓局部旋转坐标系 R_chestᵀ(wrist − chest) 并经 σ=0.08 s 平滑后的累计运动弧长，剥离全身平移与旋转/转体公转。",
            inputs_priors="3D SMPL-X 胸廓局部旋转矩阵与双腕关节坐标 + σ=0.08 s 高斯去噪。",
            uncertainty_basis=f"其中非旋转滑行段 {round(upper_indep_glide_m, 1)} m、旋转段 {round(upper_indep_spin_m, 1)} m；受单目远端手臂景深抖动影响较大，故定级 T3。",
            upgrade_path="双视角同步追踪上肢手腕可显著抑制景深抖动并升至 T2。",
            extra={
                "glide_m": round(upper_indep_glide_m, 1),
                "spin_m": round(upper_indep_spin_m, 1),
                "smoothing_sigma_s": wrist_sig_s,
            },
        ),
        "facing_judges_pct": (
            _metric(
                facing_judges_pct, "%", "T2",
                uncertainty="未校准绝对误差，参见模型与窗口假设",
                definition="全片非旋转段（有效滑行与原地造型）中，胸廓正面法向量朝向裁判席一侧（余弦 > 0.35）的时间占比。",
                inputs_priors="3D 双肩向量叉积正面法向 + 赛事登记裁判席长边符号。",
                uncertainty_basis=(
                    f"裁判席位于 {'+Y' if judges_side_y_sign == 1 else '-Y'} 侧；滑行段面向 {facing_gliding_pct}%"
                    + (f"，原地造型面向 {facing_poses_pct}%" if facing_poses_pct is not None else "")
                    + (f"，背向 {facing_away_pct}%。" if facing_away_pct is not None else "。")
                ),
                upgrade_path="结合头部视线朝向估计可细化眼神互动指标。",
                extra={
                    "judges_side_y_sign": int(judges_side_y_sign),
                    "gliding_facing_pct": facing_gliding_pct,
                    "stationary_poses_facing_pct": facing_poses_pct,
                    "facing_away_pct": facing_away_pct,
                },
            )
            if facing_judges_pct is not None
            else None
        ),
    }
    return spatial, distal_r


def build_timeline(
    kin: ProgrammeKinematics,
    se: SupportEdgeworkState,
    distal_r: np.ndarray,
    timeline_hz: float = 10.0,
) -> dict[str, Any]:
    """Build compact ~10 Hz timeline preserving quality transitions and last exposure."""
    n = kin.n
    speed_ok = kin.speed_ok
    spd_xy = kin.spd_xy
    step_tl = max(1, int(round(kin.native_fps / max(timeline_hz, 1.0))))
    boundaries = np.flatnonzero(speed_ok[1:] != speed_ok[:-1])
    tl_idx = np.unique(np.r_[np.arange(0, n, step_tl), boundaries, boundaries + 1, n - 1])
    if not np.isfinite(spd_xy).all():
        raise ValueError("Speed must be finite on every exposure")

    phase_arr = np.zeros(n, dtype=np.int32)
    phase_arr[kin.spin_mask] = 1
    phase_arr[kin.stat_mask] = 2
    phase_arr[kin.flight_mask] = 3

    sup_tri = np.full(n, 3, dtype=np.int32)
    sup_tri[kin.flight_mask | (kin.st_hmm == 0)] = 0
    sup_tri[se.clear_L] = 1
    sup_tri[se.clear_R] = 2
    sup_tri[se.sustained_both] = 4
    sup_tri[se.unverified_2f] = 5
    sup_tri[kin.leg_unknown] = 6

    sup_disp_raw = np.where(sup_tri <= 2, sup_tri, 3)
    sup_disp_raw[kin.leg_unknown | (~kin.active_mask)] = 6
    tl_sup_disp = sup_disp_raw[tl_idx].tolist()

    return {
        "hz": round(kin.native_fps / step_tl, 2),
        "count": int(len(tl_idx)),
        "frame_idx": [int(x) for x in tl_idx],
        "t_prog_s": [round(float(x), 2) for x in kin.t_prog[tl_idx]],
        "com_x_m": [round(float(x), 3) for x in kin.com_sm[tl_idx, 0]],
        "com_y_m": [round(float(x), 3) for x in kin.com_sm[tl_idx, 1]],
        "com_z_m": [round(float(x), 3) for x in kin.com[tl_idx, 2]],
        "speed_kmh": [round(float(x * 3.6), 2) for x in spd_xy[tl_idx]],
        "speed_valid": speed_ok[tl_idx].tolist(),
        "speed_review": (~speed_ok[tl_idx]).tolist(),
        "edge_valid": se.moving_1f[tl_idx].tolist(),
        "lower_body_inferred": kin.lower_inferred[tl_idx].tolist(),
        "geometry_review": kin.review_mask[tl_idx].tolist(),
        "phase": [int(x) for x in phase_arr[tl_idx]],
        "support_tri_state": [int(x) for x in sup_tri[tl_idx]],
        "support_display_state": tl_sup_disp,
        "signed_lean_deg": [round(float(np.clip(x, -55.0, 55.0)), 1) for x in kin.lean_theory_deg[tl_idx]],
        "skate_roll_deg": [round(float(np.clip(x, -55.0, 55.0)), 1) for x in se.boot_lean_deg[tl_idx]],
        "body_lean_deg": [round(float(np.clip(x, -55.0, 55.0)), 1) for x in se.body_lean_deg[tl_idx]],
        "edge_code": [int(x) for x in se.edge_code[tl_idx]],
        "kinesphere_m": [round(float(x), 3) for x in distal_r[tl_idx]],
    }
