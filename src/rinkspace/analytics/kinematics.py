"""Shared single-programme kinematics preprocessing and immutable context dataclass."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ..public_results import validate_inputs
from .common import (
    GRAVITY_M_S2,
    _exposure_events,
    _normalize_spin_code,
    _spin_titles,
    _tilt_resolved_phase,
)


def _evaluate_fk_mass(packet: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute world 22-joint positions/rotations, 24-segment CoM, and vertical I_zz."""
    P = np.asarray(packet["pelvis_world_m"], dtype=np.float64)
    lq = np.asarray(packet["local_quaternion"], dtype=np.float64)[:, :22]
    lq = lq / np.maximum(np.linalg.norm(lq, axis=-1, keepdims=True), 1e-12)
    rest = np.asarray(packet["rest"], dtype=np.float64)[:22]
    parents = np.asarray(packet["parents"], dtype=np.int32)[:22]
    mass_ids = np.asarray(packet["mass_ids"], dtype=np.int32)
    mass_offsets = np.asarray(packet["mass_offsets"], dtype=np.float64)
    mass_frac = np.asarray(packet["mass_fraction"], dtype=np.float64)
    mass_inertia = (
        np.asarray(packet["mass_inertia"], dtype=np.float64)
        if "mass_inertia" in packet
        else None
    )

    n = len(P)
    R_loc = Rotation.from_quat(lq.reshape(-1, 4)).as_matrix().reshape(n, 22, 3, 3)
    pos = np.empty((n, 22, 3), dtype=np.float64)
    rot = np.empty_like(R_loc)
    pos[:, 0] = P
    rot[:, 0] = R_loc[:, 0]
    for j in range(1, 22):
        p = int(parents[j])
        pos[:, j] = pos[:, p] + np.einsum("nij,j->ni", rot[:, p], rest[j] - rest[p])
        rot[:, j] = rot[:, p] @ R_loc[:, j]

    if len(mass_ids) == 24 and "skate_world_origin_m" in packet and "skate_world_rotation" in packet:
        body_seg = pos[:, mass_ids[:22]] + np.einsum("nsij,sj->nsi", rot[:, mass_ids[:22]], mass_offsets[:22])
        O_sk = np.asarray(packet["skate_world_origin_m"], dtype=np.float64)
        R_sk = np.asarray(packet["skate_world_rotation"], dtype=np.float64)
        skate_seg = O_sk + np.einsum("nfij,fj->nfi", R_sk, mass_offsets[22:24])
        seg_pos = np.concatenate([body_seg, skate_seg], axis=1)
        seg_rot = np.concatenate([rot[:, mass_ids[:22]], R_sk], axis=1)
    else:
        seg_pos = pos[:, mass_ids] + np.einsum("nsij,sj->nsi", rot[:, mass_ids], mass_offsets)
        seg_rot = rot[:, mass_ids]

    com = np.einsum("nsi,s->ni", seg_pos, mass_frac)

    r_rel = seg_pos - com[:, None, :]
    I_zz = np.sum(mass_frac[None, :] * (r_rel[:, :, 0] ** 2 + r_rel[:, :, 1] ** 2), axis=1)
    if mass_inertia is not None and mass_inertia.shape[0] == len(mass_frac):
        r_z = seg_rot[:, :, 2, :]
        intr_zz = np.einsum("nsi,sij,nsj->ns", r_z, mass_inertia, r_z)
        I_zz = I_zz + np.sum(mass_frac[None, :] * intr_zz, axis=1)

    return dict(joints=pos, rotations=rot, seg_pos=seg_pos, com=com, I_zz=I_zz)


def _detect_stationary_intervals(
    t: np.ndarray,
    com_xy: np.ndarray,
    speed_m_s: np.ndarray,
    spin_mask: np.ndarray,
    *,
    v_thr: float = 0.60,
    min_dur_s: float = 0.50,
    merge_gap_s: float = 0.50,
    merge_max_disp_m: float = 0.35,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Detect stationary / in-place dance intervals outside spins and merge brief gaps."""
    low = (~spin_mask) & (speed_m_s < v_thr)
    diff = np.diff(low.astype(int), prepend=0, append=0)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1

    raw: list[list[int]] = []
    for s, e in zip(starts, ends):
        if float(t[e] - t[s]) >= min_dur_s:
            raw.append([int(s), int(e)])

    merged: list[list[int]] = []
    for seg in raw:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        gap_s = float(t[seg[0]] - t[prev[1]])
        gap_disp = float(np.linalg.norm(com_xy[seg[0]] - com_xy[prev[1]]))
        if gap_s <= merge_gap_s and gap_disp <= merge_max_disp_m and not spin_mask[prev[1] : seg[0] + 1].any():
            prev[1] = seg[1]
        else:
            merged.append(seg)

    mask = np.zeros(len(t), dtype=bool)
    intervals: list[dict[str, Any]] = []
    t0 = float(t[0])
    for s, e in merged:
        mask[s : e + 1] = True
        pre_spin_w = (t >= t[s] - 0.22) & (t < t[s])
        if s <= 15:
            role = "opening_hold_or_dance"
        elif e >= len(t) - 16:
            role = "closing_hold"
        elif spin_mask[pre_spin_w].any():
            role = "post_spin_exit_hold"
        else:
            role = "mid_in_place_dance"
        net_d = float(np.linalg.norm(com_xy[e] - com_xy[s]))
        intervals.append({
            "role": role,
            "frame_range": [int(s), int(e)],
            "t_prog_range": [round(float(t[s] - t0), 2), round(float(t[e] - t0), 2)],
            "source_range_s": [round(float(t[s]), 2), round(float(t[e]), 2)],
            "duration_s": round(float(t[e] - t[s]), 2),
            "net_displacement_m": round(net_d, 2),
            "mean_speed_kmh": round(float(speed_m_s[s : e + 1].mean() * 3.6), 2),
        })
    return mask, intervals


@dataclass
class ProgrammeKinematics:
    """Validated per-exposure kinematics, clocks, quality masks, and phase segmentation."""

    packet: dict[str, np.ndarray]
    events: dict[str, Any]
    programme_id: str
    exposure_camera: Any
    camera_rows: np.ndarray | None
    camera_centers_m: np.ndarray | None

    # Clocks & timing
    n: int
    pts: np.ndarray
    tb: np.ndarray
    t: np.ndarray
    t0: float
    t_prog: np.ndarray
    t_phys: np.ndarray
    dt_pts: np.ndarray
    dt_arr: np.ndarray
    dt_med: float
    native_fps: float
    dt_pts_node: np.ndarray
    dt_phys_node: np.ndarray
    dt_node: np.ndarray

    # Quality & drop masks
    drop_mult: np.ndarray
    stream_drops: np.ndarray
    lower_inferred: np.ndarray
    suspect: np.ndarray
    review_mask: np.ndarray
    speed_ok: np.ndarray
    leg_unknown: np.ndarray

    # FK, mass & CoM dynamics
    joints: np.ndarray
    rot: np.ndarray
    com: np.ndarray
    I_zz: np.ndarray
    stature: float
    be: np.ndarray
    O_sk: np.ndarray
    cp: np.ndarray | None

    com_sm: np.ndarray
    vel_raw: np.ndarray
    spd_xy_raw: np.ndarray
    spd_xy: np.ndarray
    vel_sm: np.ndarray
    acc_sm: np.ndarray
    spd_sm_xy: np.ndarray
    kappa: np.ndarray
    a_centrip: np.ndarray
    lean_theory_deg: np.ndarray

    # Yaw & spin phase
    hip_yaw: np.ndarray
    omega_hip_rps: np.ndarray
    sh_yaw: np.ndarray
    spin_hip: np.ndarray
    spin_shoulder: np.ndarray
    phase_ok: np.ndarray
    omega_spin_rps: np.ndarray

    # Phase segmentation & active speed summaries
    spin_mask: np.ndarray
    spin_guard_mask: np.ndarray
    spin_io_mask: np.ndarray
    spin_intervals: list[dict[str, Any]]
    flight_mask: np.ndarray
    jump_guard_mask: np.ndarray
    short_air: np.ndarray
    slides: np.ndarray
    stat_mask: np.ndarray
    stat_intervals: list[dict[str, Any]]
    active_mask: np.ndarray
    active_edge: np.ndarray
    ds_all: np.ndarray

    total_dur_s: float
    total_phys_dur_s: float
    spin_dur_s: float
    stat_dur_s: float
    active_dur_s: float
    active_kin_dur_s: float
    total_dist_m: float
    active_dist_m: float
    active_avg_kmh: float
    all_avg_kmh: float
    active_avg_hi_kmh: float
    peak_pool: np.ndarray
    i_peak: int | None
    peak_kmh: float | None
    peak_t_prog: float | None

    # Blade heights & pitch
    z_low: np.ndarray
    z_mid: np.ndarray
    z_hi: np.ndarray
    z_max: np.ndarray
    z_min: np.ndarray
    contact_geometry: str
    blade_pitch_deg: np.ndarray
    st_hmm: np.ndarray
    glide_active: np.ndarray

    def smooth_phys(self, arr: np.ndarray, sigma_s: float) -> np.ndarray:
        """Gaussian-smooth an array on uniform physical time."""
        sig_fr = max(sigma_s / max(self.dt_med, 1e-6), 1.0)
        if np.allclose(self.dt_pts, self.dt_med):
            return gaussian_filter1d(arr, sigma=sig_fr, axis=0)
        n_uni = max(int(round((self.t_phys[-1] - self.t_phys[0]) / self.dt_med)) + 1, 2)
        t_uni = np.linspace(self.t_phys[0], self.t_phys[-1], n_uni)
        if arr.ndim == 1:
            u_arr = np.interp(t_uni, self.t_phys, arr)
            return np.interp(self.t_phys, t_uni, gaussian_filter1d(u_arr, sigma=sig_fr, axis=0))
        out_s = np.empty_like(arr, dtype=np.float64)
        for col in range(arr.shape[1]):
            u_c = np.interp(t_uni, self.t_phys, arr[:, col])
            out_s[:, col] = np.interp(self.t_phys, t_uni, gaussian_filter1d(u_c, sigma=sig_fr, axis=0))
        return out_s


def build_programme_kinematics(
    packet: dict[str, np.ndarray],
    events: dict[str, Any] | None = None,
    *,
    programme_id: str | None = None,
    camera_centers_m: np.ndarray | None = None,
    stream_drop_mask: np.ndarray | None = None,
    stream_drop_mult: np.ndarray | None = None,
    exposure_camera=None,
    trajectory_out: dict[str, np.ndarray] | None = None,
) -> ProgrammeKinematics:
    """Validate inputs, evaluate FK/CoM/yaw/segmentation, and build `ProgrammeKinematics`."""
    if events is None:
        events = {}
    rows: np.ndarray | None = None
    if exposure_camera is None:
        validate_inputs(packet, events, programme_id)
        pts = np.asarray(packet["pts"], dtype=np.int64)
        tb = np.asarray(packet["time_base"], dtype=np.float64)
        t = pts * (tb[0] / tb[1])
    else:
        camera = exposure_camera
        axis = camera.motion_axis()
        ns = np.asarray(packet.get("motion_state_ns"))
        if (
            ns.dtype != np.int64
            or not np.array_equal(ns, axis.time_ns)
            or len(ns) != len(packet["pelvis_world_m"])
            or "pts" in packet
        ):
            raise ValueError("Expected unique, ordered motion states bound to this camera")
        validate_inputs(dict(packet, pts=np.unique(camera.pts), time_base=camera.time_base), events, programme_id)
        events = _exposure_events(events, camera)
        t = axis.seconds
        tb = camera.time_base
        candidates = axis.sample_rows
        best = candidates[np.argsort(-camera.weight[candidates], kind="stable")]
        rows = best[np.unique(axis.row_to_state[best], return_index=True)[1]]
        pts = camera.pts[rows]
        if camera_centers_m is None:
            camera_centers_m = camera.c[rows, :3]

    programme_id = programme_id or str(
        events.get("programme_id") or events.get("programme") or packet.get("programme_id", "programme")
    )
    t0 = float(t[0])
    t_prog = t - t0
    n = len(t)
    dt_pts = np.diff(t)
    drop_mult = np.ones(n, dtype=np.int32)
    if stream_drop_mask is not None:
        sd = np.asarray(stream_drop_mask, dtype=bool).reshape(-1)
        if len(sd) != n:
            raise ValueError(f"stream_drop_mask length ({len(sd)}) != frames ({n})")
        drop_mult = np.maximum(drop_mult, np.where(sd, 2, 1).astype(np.int32))
    elif "stream_drop_mask" in packet and len(packet["stream_drop_mask"]) == n:
        sd = np.asarray(packet["stream_drop_mask"], dtype=bool).reshape(-1)
        drop_mult = np.maximum(drop_mult, np.where(sd, 2, 1).astype(np.int32))
    if stream_drop_mult is not None:
        sm = np.asarray(stream_drop_mult, dtype=np.int32).reshape(-1)
        if len(sm) != n:
            raise ValueError(f"stream_drop_mult length ({len(sm)}) != frames ({n})")
        drop_mult = np.maximum(drop_mult, np.clip(sm, 1, 6))
    elif "stream_drop_mult" in packet and len(packet["stream_drop_mult"]) == n:
        sm = np.asarray(packet["stream_drop_mult"], dtype=np.int32).reshape(-1)
        drop_mult = np.maximum(drop_mult, np.clip(sm, 1, 6))
    stream_drops = drop_mult > 1
    if not np.all(dt_pts > 0):
        raise ValueError("Exposure PTS must increase")
    dt_arr = dt_pts
    t_phys = t
    lower_inferred = np.asarray(packet.get("source_lower_body_inferred", np.zeros(n)), dtype=bool)
    suspect = np.asarray(packet.get("source_identity_suspect", np.zeros(n)), dtype=bool)
    review_mask = np.asarray(packet.get("geometry_review_mask", np.zeros(n)), dtype=bool)
    if any(mask.shape != (n,) for mask in (lower_inferred, suspect, review_mask)):
        raise ValueError("Invalid exposure quality mask")
    speed_ok = np.ones(n, dtype=bool)
    for i in np.flatnonzero(stream_drops):
        speed_ok[np.searchsorted(t, t[max(i - 1, 0)] - 0.32) : np.searchsorted(t, t[i] + 0.32, side="right")] = False
    speed_ok &= ~(lower_inferred | suspect | review_mask)
    dt_med = float(np.median(dt_pts))
    native_fps = 1.0 / max(dt_med, 1e-6)
    dt_pts_node = np.r_[dt_pts[0] * 0.5, 0.5 * (dt_pts[:-1] + dt_pts[1:]), dt_pts[-1] * 0.5]
    dt_phys_node = np.r_[dt_arr[0] * 0.5, 0.5 * (dt_arr[:-1] + dt_arr[1:]), dt_arr[-1] * 0.5]
    dt_node = dt_pts_node

    fk = _evaluate_fk_mass(packet)
    joints = fk["joints"]
    rot = fk["rotations"]
    com = fk["com"]
    I_zz = fk["I_zz"]
    stature = (
        float(packet["stature_barefoot_m"])
        if "stature_barefoot_m" in packet
        else float(np.percentile(joints[:, 15, 2], 95) + 0.10)
    )

    if "blade_endpoints_world_m" in packet:
        be = np.asarray(packet["blade_endpoints_world_m"], dtype=np.float64)
    else:
        ank = joints[:, [7, 8]]
        be = np.repeat(ank[:, :, None, :], 4, axis=2)
    O_sk = (
        np.asarray(packet["skate_world_origin_m"], dtype=np.float64)
        if "skate_world_origin_m" in packet
        else joints[:, [7, 8]]
    )
    cp = (
        np.asarray(packet["contact_state_probabilities"], dtype=np.float64)
        if "contact_state_probabilities" in packet
        else None
    )

    def _smooth_phys(arr: np.ndarray, sigma_s: float) -> np.ndarray:
        sig_fr = max(sigma_s / max(dt_med, 1e-6), 1.0)
        if np.allclose(dt_pts, dt_med):
            return gaussian_filter1d(arr, sigma=sig_fr, axis=0)
        n_uni = max(int(round((t_phys[-1] - t_phys[0]) / dt_med)) + 1, 2)
        t_uni = np.linspace(t_phys[0], t_phys[-1], n_uni)
        if arr.ndim == 1:
            u_arr = np.interp(t_uni, t_phys, arr)
            return np.interp(t_phys, t_uni, gaussian_filter1d(u_arr, sigma=sig_fr, axis=0))
        out_s = np.empty_like(arr, dtype=np.float64)
        for col in range(arr.shape[1]):
            u_c = np.interp(t_uni, t_phys, arr[:, col])
            out_s[:, col] = np.interp(t_phys, t_uni, gaussian_filter1d(u_c, sigma=sig_fr, axis=0))
        return out_s

    com_sm = _smooth_phys(com, 0.08)
    vel_raw = np.gradient(com_sm, t_phys, axis=0)
    spd_xy_raw = np.linalg.norm(vel_raw[:, :2], axis=-1)
    spd_xy = _smooth_phys(spd_xy_raw, 0.14)
    vel_sm = _smooth_phys(vel_raw, 0.14)
    acc_sm = np.gradient(vel_sm, t_phys, axis=0)

    cross_va = vel_sm[:, 0] * acc_sm[:, 1] - vel_sm[:, 1] * acc_sm[:, 0]
    spd_sm_xy = np.linalg.norm(vel_sm[:, :2], axis=-1)
    kappa = np.where(spd_sm_xy > 1.0, cross_va / np.maximum(spd_sm_xy ** 3, 1e-6), 0.0)
    a_centrip = np.where(spd_sm_xy > 1.0, cross_va / np.maximum(spd_sm_xy, 1e-6), 0.0)
    lean_theory_deg = np.degrees(np.arctan2(a_centrip, GRAVITY_M_S2))

    hip_lr = joints[:, 1] - joints[:, 2]
    hip_yaw = np.unwrap(np.arctan2(hip_lr[:, 1], hip_lr[:, 0]))
    hip_yaw_rate_sm = _smooth_phys(hip_yaw, 0.03)
    omega_hip_rps = np.gradient(hip_yaw_rate_sm, t_phys) / (2.0 * np.pi)
    sh_lr = joints[:, 16] - joints[:, 17]
    sh_yaw = np.unwrap(np.arctan2(sh_lr[:, 1], sh_lr[:, 0]))
    spin_hip = hip_yaw
    spin_shoulder = sh_yaw
    phase_ok = np.ones(n, dtype=bool)
    if exposure_camera is not None:
        spin_hip, hip_ok = _tilt_resolved_phase(rot[:, 0], hip_yaw)
        spin_shoulder, sh_ok = _tilt_resolved_phase(rot[:, 9], sh_yaw)
        phase_ok = hip_ok & sh_ok
    sh_hip_offset = float(np.median(spin_shoulder - spin_hip))
    spin_yaw_fused = 0.5 * spin_hip + 0.5 * (spin_shoulder - sh_hip_offset)
    spin_yaw_rate_sm = _smooth_phys(spin_yaw_fused, 0.14)
    omega_spin_rps = np.gradient(spin_yaw_rate_sm, t_phys) / (2.0 * np.pi)

    spin_mask = np.zeros(n, dtype=bool)
    spin_guard_mask = np.zeros(n, dtype=bool)
    spin_io_mask = np.zeros(n, dtype=bool)
    spin_intervals: list[dict[str, Any]] = []
    for r in events.get("rotations", []):
        if r.get("kind") == "spin":
            a, b = float(r["range"][0]), float(r["range"][1])
            m_r = (t >= a) & (t <= b)
            spin_mask |= m_r
            spin_guard_mask |= (t >= a - 0.85) & (t <= b + 0.85)
            spin_io_mask |= (t >= a - 2.5) & (t <= b + 2.0)
            r_idx = np.flatnonzero(m_r)
            raw_sp_name = str(r.get("name", "Spin"))
            sp_code = _normalize_spin_code(r.get("code"), raw_sp_name)
            sp_t_zh, sp_t_en = _spin_titles(sp_code, raw_sp_name)
            spin_intervals.append({
                "name": raw_sp_name,
                "code": sp_code,
                "title_zh": sp_t_zh,
                "title_en": sp_t_en,
                "frame_range": [int(r_idx[0]), int(r_idx[-1])] if len(r_idx) else [0, 0],
                "t_prog_range": [round(a - t0, 2), round(b - t0, 2)],
                "source_range_s": [round(a, 2), round(b, 2)],
                "duration_s": round(b - a, 2),
            })

    flight_mask = np.zeros(n, dtype=bool)
    jump_guard_mask = np.zeros(n, dtype=bool)
    for fl in events.get("flights", []):
        t_to = 0.5 * (float(fl["takeoff"][0]) + float(fl["takeoff"][1]))
        t_la = 0.5 * (float(fl["landing"][0]) + float(fl["landing"][1]))
        flight_mask |= (t >= t_to) & (t <= t_la)
        jump_guard_mask |= (t >= float(fl["takeoff"][0]) - 0.35) & (t <= float(fl["landing"][1]) + 0.35)

    short_air = np.zeros(n, dtype=bool)
    slides = np.zeros(n, dtype=bool)
    if exposure_camera is not None:
        short_air = np.asarray(packet.get("air", np.zeros(n)), float).reshape(-1) > 0.5
        slides = np.asarray(packet.get("event_kind", np.full(n, ""))) == "knee_slide"
        if short_air.shape != (n,) or slides.shape != (n,):
            raise ValueError("Contact annotation and motion axis differ")
        flight_mask |= short_air

    stat_mask, stat_intervals = _detect_stationary_intervals(
        t, com_sm[:, :2], spd_xy, spin_mask | flight_mask,
        v_thr=0.60, min_dur_s=0.50, merge_gap_s=0.50, merge_max_disp_m=0.35,
    )
    active_mask = (~spin_mask) & (~stat_mask)
    active_edge = active_mask[:-1] & active_mask[1:]
    ds_all = np.linalg.norm(np.diff(com_sm[:, :2], axis=0), axis=-1)

    total_dur_s = float(t[-1] - t[0])
    total_phys_dur_s = float(t_phys[-1] - t_phys[0])
    spin_dur_s = float(dt_pts_node[spin_mask].sum())
    stat_dur_s = float(dt_pts_node[stat_mask].sum())
    active_dur_s = float(dt_pts_node[active_mask].sum())
    active_kin_dur_s = float(dt_arr[active_edge].sum())
    total_dist_m = float(ds_all.sum())
    active_dist_m = float(ds_all[active_edge].sum())
    if trajectory_out is not None:
        trajectory_out.update(
            time_s=t.copy(), pts=pts.copy(), time_base=np.asarray(tb, dtype=np.int64),
            com_m=com.copy(), smooth_com_m=com_sm.copy(), speed_m_s=spd_xy.copy(),
            active=active_mask.copy(), spin=spin_mask.copy(), stationary=stat_mask.copy(),
            flight=flight_mask.copy(), lower_body_inferred=lower_inferred.copy(),
            cumulative_m=np.r_[0.0, np.cumsum(ds_all)],
            cumulative_active_m=np.r_[0.0, np.cumsum(ds_all * active_edge)],
            cumulative_active_s=np.r_[0.0, np.cumsum(dt_arr * active_edge)],
        )
    active_avg_kmh = active_dist_m / max(active_kin_dur_s, 1e-6) * 3.6
    all_avg_kmh = total_dist_m / max(total_phys_dur_s, 1e-6) * 3.6

    stat_mask_hi, _ = _detect_stationary_intervals(t, com_sm[:, :2], spd_xy, spin_mask | flight_mask, v_thr=0.90, min_dur_s=0.50)
    act_hi = (~spin_mask) & (~stat_mask_hi)
    act_hi_e = act_hi[:-1] & act_hi[1:]
    active_avg_hi_kmh = float(ds_all[act_hi_e].sum() / max(dt_arr[act_hi_e].sum(), 1e-6) * 3.6)

    peak_pool = active_mask & speed_ok
    i_peak = int(np.argmax(np.where(peak_pool, spd_xy, -np.inf))) if peak_pool.any() else None
    peak_kmh = float(spd_xy[i_peak] * 3.6) if i_peak is not None else None
    peak_t_prog = float(t_prog[i_peak]) if i_peak is not None else None

    z_low = be[:, :, :, 2].min(axis=2)
    z_mid = be[:, :, 1, 2]
    z_hi = be[:, :, :, 2].max(axis=2)
    contact_geometry = "four_stations"
    if all(k in packet for k in ("skate_mesh_parts", "skate_mesh_faces", "skate_mesh_local_m", "skate_world_rotation")):
        hard = np.isin(packet["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])
        vertices = np.unique(packet["skate_mesh_faces"][hard])
        if len(vertices):
            blade = packet["skate_mesh_local_m"][:, vertices]
            z_low = (packet["skate_world_rotation"][:, :, 2:3] @ blade.transpose(0, 2, 1)).min(-1)[:, :, 0] + O_sk[:, :, 2]
            contact_geometry = "steel_and_pick_vertices"
    z_max = np.maximum(z_low[:, 0], z_low[:, 1])
    z_min = np.minimum(z_low[:, 0], z_low[:, 1])
    b_chord_vec = be[:, :, 2, :] - be[:, :, 0, :]
    b_chord_len = np.maximum(np.linalg.norm(b_chord_vec, axis=-1), 1e-6)
    blade_pitch_deg = np.degrees(np.arcsin(np.clip(b_chord_vec[:, :, 2] / b_chord_len, -1.0, 1.0)))

    st_hmm = (
        cp.argmax(axis=1)
        if cp is not None
        else np.where(flight_mask, 0, np.where(z_max < 0.025, 3, np.where(z_mid[:, 0] < z_mid[:, 1], 1, 2)))
    )
    leg_unknown = lower_inferred | suspect | review_mask
    glide_active = active_mask & (~flight_mask) & (st_hmm != 0) & ~leg_unknown & ~slides

    return ProgrammeKinematics(
        packet=packet,
        events=events,
        programme_id=programme_id,
        exposure_camera=exposure_camera,
        camera_rows=rows,
        camera_centers_m=camera_centers_m,
        n=n,
        pts=pts,
        tb=tb,
        t=t,
        t0=t0,
        t_prog=t_prog,
        t_phys=t_phys,
        dt_pts=dt_pts,
        dt_arr=dt_arr,
        dt_med=dt_med,
        native_fps=native_fps,
        dt_pts_node=dt_pts_node,
        dt_phys_node=dt_phys_node,
        dt_node=dt_node,
        drop_mult=drop_mult,
        stream_drops=stream_drops,
        lower_inferred=lower_inferred,
        suspect=suspect,
        review_mask=review_mask,
        speed_ok=speed_ok,
        leg_unknown=leg_unknown,
        joints=joints,
        rot=rot,
        com=com,
        I_zz=I_zz,
        stature=stature,
        be=be,
        O_sk=O_sk,
        cp=cp,
        com_sm=com_sm,
        vel_raw=vel_raw,
        spd_xy_raw=spd_xy_raw,
        spd_xy=spd_xy,
        vel_sm=vel_sm,
        acc_sm=acc_sm,
        spd_sm_xy=spd_sm_xy,
        kappa=kappa,
        a_centrip=a_centrip,
        lean_theory_deg=lean_theory_deg,
        hip_yaw=hip_yaw,
        omega_hip_rps=omega_hip_rps,
        sh_yaw=sh_yaw,
        spin_hip=spin_hip,
        spin_shoulder=spin_shoulder,
        phase_ok=phase_ok,
        omega_spin_rps=omega_spin_rps,
        spin_mask=spin_mask,
        spin_guard_mask=spin_guard_mask,
        spin_io_mask=spin_io_mask,
        spin_intervals=spin_intervals,
        flight_mask=flight_mask,
        jump_guard_mask=jump_guard_mask,
        short_air=short_air,
        slides=slides,
        stat_mask=stat_mask,
        stat_intervals=stat_intervals,
        active_mask=active_mask,
        active_edge=active_edge,
        ds_all=ds_all,
        total_dur_s=total_dur_s,
        total_phys_dur_s=total_phys_dur_s,
        spin_dur_s=spin_dur_s,
        stat_dur_s=stat_dur_s,
        active_dur_s=active_dur_s,
        active_kin_dur_s=active_kin_dur_s,
        total_dist_m=total_dist_m,
        active_dist_m=active_dist_m,
        active_avg_kmh=active_avg_kmh,
        all_avg_kmh=all_avg_kmh,
        active_avg_hi_kmh=active_avg_hi_kmh,
        peak_pool=peak_pool,
        i_peak=i_peak,
        peak_kmh=peak_kmh,
        peak_t_prog=peak_t_prog,
        z_low=z_low,
        z_mid=z_mid,
        z_hi=z_hi,
        z_max=z_max,
        z_min=z_min,
        contact_geometry=contact_geometry,
        blade_pitch_deg=blade_pitch_deg,
        st_hmm=st_hmm,
        glide_active=glide_active,
    )
