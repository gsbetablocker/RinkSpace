"""Multi-view co-rotating spin tomography and Viterbi phase unwrapping.

Treats each single-foot figure-skating spin hold observed by a calibrated camera
as a 360-degree multi-view turntable capture of a slowly evolving co-rotating 3D
articulated pose around the ice-grounded supporting skate pivot:
  1. Global 2nd-order 50 Hz Viterbi Dynamic Programming over 72 azimuth bins
     eliminates 2*pi winding local minima and 25 Hz prior stalls.
  2. Smooth co-rotating multi-knot (~0.55 s/knot, ~1 knot/revolution) 3D pose
     tomography fuses multi-angle 2D body/foot keypoints, bidirectional 128x128
     foreground silhouette chamfer, support-blade ice contact, physiological
     flexibility envelopes, and hand-to-skate grasps without within-turn limb
     helicoptering or quaternion-averaging arm collapse.
  3. Forward-monotonic 2*pi branch stitching across back-to-back spin holds and
     change-of-foot transitions produces C2-ready unwrapped root & local priors.

Zero athlete or event names are hardcoded.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation, Slerp
import torch
import torch.nn.functional as F

from .programme_joint_limits import authored_bases


def _so3_exp_torch(rv: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(rv, dim=-1, keepdim=True).clamp(min=1e-8)
    k = rv / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)
    s = torch.sin(theta)[..., None]
    c = (1.0 - torch.cos(theta))[..., None]
    eye = torch.eye(3, dtype=rv.dtype, device=rv.device).expand_as(K)
    return eye + s * K + c * (K @ K)


def _upright_root_np(yaw_rad: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    z = np.zeros_like(c)
    o = np.ones_like(c)
    return np.stack([
        np.stack([c, z, s], axis=-1),
        np.stack([s, z, -c], axis=-1),
        np.stack([z, o, z], axis=-1),
    ], axis=-2)


def _canonicalize_root_yaw_tilt_np(
    R_world: np.ndarray,
    ref_yaw_mean: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact swing-twist decomposition R_world = _upright_root_np(yaw) @ exp(tilt_rv)
    with zero local-Y (= world-Z) twist inside tilt_rv, eliminating gauge jumps across holds.
    """
    r_up0 = _upright_root_np(np.zeros(1, dtype=np.float64))[0]
    r_rel = np.einsum("ji,njk->nik", r_up0, R_world)
    q = Rotation.from_matrix(r_rel).as_quat()  # [x, y, z, w]
    for i in range(1, len(q)):
        if float(np.dot(q[i - 1], q[i])) < 0.0:
            q[i] = -q[i]
    yaw_can = np.unwrap(2.0 * np.arctan2(q[:, 1], q[:, 3]))
    if ref_yaw_mean is not None:
        yaw_can = yaw_can + np.round((ref_yaw_mean - float(yaw_can.mean())) / (2.0 * np.pi)) * (2.0 * np.pi)
    r_swing = np.einsum("nji,njk->nik", _upright_root_np(yaw_can), R_world)
    tilt_can = Rotation.from_matrix(r_swing).as_rotvec()
    return yaw_can, tilt_can


def _upright_root_torch(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack([
        torch.stack([c, z, s], dim=-1),
        torch.stack([s, z, -c], dim=-1),
        torch.stack([z, o, z], dim=-1),
    ], dim=-2)


def _fk_22_torch(root_R: torch.Tensor, loc21_R: torch.Tensor, rest_t: torch.Tensor, parents: list[int]):
    bsz = root_R.shape[0]
    J = [torch.zeros((bsz, 3), dtype=root_R.dtype, device=root_R.device)]
    Rw = [root_R]
    for j in range(1, 22):
        p = parents[j]
        bone = rest_t[j] - rest_t[p]
        J.append(J[p] + torch.einsum("bij,j->bi", Rw[p], bone))
        Rw.append(Rw[p] @ loc21_R[:, j - 1])
    return torch.stack(J, dim=1), torch.stack(Rw, dim=1)


def _project_pinhole_torch(
    X_w: torch.Tensor,
    cam_R: torch.Tensor,
    cam_C: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
) -> torch.Tensor:
    shape_mid = X_w.shape[1:-1]
    n_mid = int(np.prod(shape_mid))
    X_flat = X_w.reshape(X_w.shape[0], n_mid, 3)
    dX = X_flat - cam_C[:, None, :]
    Xc = torch.einsum("tij,tmj->tmi", cam_R, dX)
    z = Xc[..., 2].clamp(min=0.5)
    u = fx[:, None] * (Xc[..., 0] / z) + cx[:, None]
    v = fy[:, None] * (Xc[..., 1] / z) + cy[:, None]
    return torch.stack([u, v], dim=-1).reshape(X_w.shape[0], *shape_mid, 2)


def _extract_silhouette_fg_samples(
    sil_roi: np.ndarray,
    sil_dist_px: np.ndarray,
    sil_qual: np.ndarray,
    n_pts: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    T = len(sil_qual)
    fg_uv = np.zeros((T, n_pts, 2), dtype=np.float32)
    fg_valid = np.zeros(T, dtype=bool)
    for t in range(T):
        if sil_qual[t] <= 0.25 or sil_roi[t, 2] <= 20.0:
            continue
        d = sil_dist_px[t]
        if float(d.max()) <= 1e-3:
            continue
        mask = (d <= 1e-4).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        pts_list = [c.reshape(-1, 2) for c in cnts if cv2.contourArea(c) >= 12.0 or len(c) >= 10]
        if not pts_list:
            pts_list = [max(cnts, key=len).reshape(-1, 2)]
        boundary = np.vstack(pts_list).astype(np.float32)
        idx_s = np.linspace(0, len(boundary) - 1, n_pts).round().astype(int)
        picked = boundary[idx_s]
        x0_r, y0_r, side_r = float(sil_roi[t, 0]), float(sil_roi[t, 1]), float(sil_roi[t, 2])
        fg_uv[t, :, 0] = x0_r + (picked[:, 0] / 127.0) * side_r
        fg_uv[t, :, 1] = y0_r + (picked[:, 1] / 127.0) * side_r
        fg_valid[t] = True
    return fg_uv, fg_valid


def _estimate_support_pivot_world(
    sup: int,
    body_uv: np.ndarray,
    body_conf: np.ndarray,
    foot_uv: np.ndarray,
    foot_conf: np.ndarray,
    pelvis_ref: np.ndarray,
    cam_R: np.ndarray,
    cam_C: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    h_ank: float = 0.095,
) -> np.ndarray:
    T = len(body_uv)
    # Filter bearings only on a single camera. A single spin can cross
    # a cut and the new image centre need not be near the old one.
    cuts = 1 + np.flatnonzero(np.linalg.norm(np.diff(cam_C, axis=0), axis=1) > 1.)
    if cuts.size:
        return np.vstack([
            _estimate_support_pivot_world(
                sup, body_uv[g], body_conf[g], foot_uv[g], foot_conf[g],
                pelvis_ref[g], cam_R[g], cam_C[g], fx[g], fy[g], cx[g], cy[g], h_ank)
            for g in np.split(np.arange(T), cuts)
        ])
    uv_sup = np.full((T, 2), np.nan, dtype=np.float64)
    ok_b = (body_conf[:, 11 + sup] > 0.25) & np.isfinite(body_uv[:, 11 + sup]).all(-1)
    uv_sup[ok_b] = body_uv[ok_b, 11 + sup]
    ok_f = (~ok_b) & (foot_conf[:, sup, 2] > 0.20) & (foot_conf[:, sup, 0] > 0.20)
    if ok_f.any():
        uv_sup[ok_f] = 0.35 * foot_uv[ok_f, sup, 0] + 0.65 * foot_uv[ok_f, sup, 2] - np.array([0.0, 6.0])

    val = np.flatnonzero(np.isfinite(uv_sup[:, 0]))
    if len(val) < 2:
        out = pelvis_ref.copy()
        out[:, 2] = h_ank
        return out
    t_idx = np.arange(T)
    u_i = np.interp(t_idx, val, uv_sup[val, 0])
    v_i = np.interp(t_idx, val, uv_sup[val, 1])
    if T >= 5:
        u_i = gaussian_filter1d(median_filter(u_i, size=5), sigma=1.2)
        v_i = gaussian_filter1d(median_filter(v_i, size=5), sigma=1.2)

    ray_c = np.stack([(u_i - cx) / fx, (v_i - cy) / fy, np.ones(T)], axis=-1)
    ray_w = np.einsum("tji,tj->ti", cam_R, ray_c)
    ray_w_unit = ray_w / np.maximum(np.linalg.norm(ray_w, axis=-1, keepdims=True), 1e-8)

    d_ref = np.sum((pelvis_ref - cam_C) * ray_w_unit, axis=-1).clip(2.0, 75.0)
    if T >= 7:
        d_ref = gaussian_filter1d(median_filter(d_ref, size=5), sigma=6.0, mode="nearest")

    valid_ice = ray_w_unit[:, 2] < -0.025
    d_ice = np.where(valid_ice, (h_ank - cam_C[:, 2]) / np.minimum(ray_w_unit[:, 2], -0.025), d_ref)
    valid_ice &= (d_ice > 2.0) & (d_ice < 70.0) & (np.abs(d_ice - d_ref) < 3.2)

    sigma_ice = 0.045 / np.maximum(-ray_w_unit[:, 2], 0.025)
    w_ice = np.where(valid_ice, 1.0 / (sigma_ice * sigma_ice), 0.0)
    w_ref = 1.0 / (0.32 * 0.32)
    d_fused = (w_ice * d_ice + w_ref * d_ref) / (w_ice + w_ref)
    if T >= 7:
        d_fused = gaussian_filter1d(d_fused, sigma=4.5, mode="nearest")

    P_ank = cam_C + d_fused[:, None] * ray_w_unit
    P_ank[:, 0] = np.clip(P_ank[:, 0], -29.8, 29.8)
    P_ank[:, 1] = np.clip(P_ank[:, 1], -14.8, 14.8)
    P_ank[:, 2] = h_ank
    return P_ank


def _build_canonical_seed_pose(
    sup: int,
    form: str,
    variation: str,
    grasp: str | None,
    hold_name: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    free = 1 - sup
    tilt_rv = np.zeros(3, dtype=np.float64)
    loc_rv = np.zeros((21, 3), dtype=np.float64)

    sup_hip, free_hip = sup, free
    sup_kn, free_kn = 3 + sup, 3 + free
    sgn_free = 1.0 if free == 0 else -1.0

    f_low = (form or "upright").lower()
    v_low = f"{variation or ''} {hold_name or ''}".lower()

    if ("camel" in f_low) or ("camel" in v_low) or ("donut" in v_low):
        if ("donut" in v_low) or ("catch" in f_low) or ("camel_catch" in v_low) or (grasp is not None):
            tilt_rv = np.deg2rad([56.0, 0.0, -18.0 * sgn_free])
            loc_rv[sup_hip] = np.deg2rad([-54.0, 0.0, 16.0 * sgn_free])
            loc_rv[sup_kn, 0] = np.deg2rad(10.0)
            for sp in (2, 5, 8):
                loc_rv[sp] = np.deg2rad([-18.0, 14.0 * sgn_free, -12.0 * sgn_free])
            loc_rv[free_hip] = np.deg2rad([28.0, -35.0 * sgn_free, 58.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(105.0)
            loc_rv[15] = np.deg2rad([15.0, -25.0, -15.0])
            loc_rv[16] = np.deg2rad([15.0, 25.0, 15.0])
        elif "_up" in v_low or "up_" in v_low or "upward" in v_low:
            tilt_rv[0] = np.deg2rad(54.0)
            loc_rv[sup_hip, 0] = np.deg2rad(-52.0)
            loc_rv[free_hip, 0] = np.deg2rad(16.0)
        else:
            tilt_rv[0] = np.deg2rad(72.0)
            loc_rv[sup_hip, 0] = np.deg2rad(-70.0)
            loc_rv[sup_kn, 0] = np.deg2rad(8.0)
            loc_rv[free_hip, 0] = np.deg2rad(14.0)
            loc_rv[free_kn, 0] = np.deg2rad(5.0)
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(-8.0)
            loc_rv[11, 0] = np.deg2rad(-18.0)
            loc_rv[14, 0] = np.deg2rad(-12.0)

    elif "sit" in f_low:
        tilt_rv[0] = np.deg2rad(25.0)
        loc_rv[sup_hip, 0] = np.deg2rad(-96.0)
        loc_rv[sup_kn, 0] = np.deg2rad(104.0)
        loc_rv[6 + sup, 0] = np.deg2rad(-22.0)
        if "pancake" in v_low or "tuck" in v_low or "cannon" in v_low:
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(22.0)
            loc_rv[free_hip] = np.deg2rad([-78.0, 28.0 * sgn_free, 22.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(98.0)
            loc_rv[15, 1] = np.deg2rad(35.0)
            loc_rv[16, 1] = np.deg2rad(-35.0)
            loc_rv[17, 1] = np.deg2rad(45.0)
            loc_rv[18, 1] = np.deg2rad(-45.0)
        elif "behind" in v_low or "broken" in v_low:
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(14.0)
            loc_rv[free_hip] = np.deg2rad([-45.0, -25.0 * sgn_free, -18.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(88.0)
            loc_rv[15, 1] = np.deg2rad(30.0)
            loc_rv[16, 1] = np.deg2rad(-30.0)
        else:
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(15.0)
                if "twist" in v_low:
                    loc_rv[sp, 1] = np.deg2rad(14.0 * sgn_free)
            loc_rv[free_hip, 0] = np.deg2rad(-106.0)
            loc_rv[free_kn, 0] = np.deg2rad(8.0)
            loc_rv[15, 1] = np.deg2rad(40.0)
            loc_rv[16, 1] = np.deg2rad(-40.0)

    elif ("layback" in f_low) or ("biellmann" in v_low) or ("biellmann" in f_low):
        if "biellmann" in v_low or "biellmann" in f_low or (
            grasp == "both" and "side" not in v_low and "i_spin" not in v_low
        ):
            tilt_rv[0] = np.deg2rad(20.0)
            loc_rv[sup_hip, 0] = np.deg2rad(-20.0)
            loc_rv[sup_kn, 0] = np.deg2rad(8.0)
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(-24.0)
            loc_rv[free_hip, 0] = np.deg2rad(88.0)
            loc_rv[free_kn, 0] = np.deg2rad(78.0)
            loc_rv[12, 2] = np.deg2rad(22.0)
            loc_rv[13, 2] = np.deg2rad(-22.0)
            loc_rv[15] = np.deg2rad([-38.0, 0.0, 72.0])
            loc_rv[16] = np.deg2rad([-38.0, 0.0, -72.0])
            loc_rv[17, 0] = np.deg2rad(-45.0)
            loc_rv[18, 0] = np.deg2rad(-45.0)
        elif "side" in v_low or grasp == "nearest":
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(-18.0)
                loc_rv[sp, 2] = np.deg2rad(-10.0 * sgn_free)
            loc_rv[free_hip] = np.deg2rad([48.0, 0.0, 44.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(78.0)
            if free == 0:
                loc_rv[15] = np.deg2rad([20.0, -25.0, -20.0])
            else:
                loc_rv[16] = np.deg2rad([20.0, 25.0, 20.0])
        else:
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(-22.0)
            loc_rv[11, 0] = np.deg2rad(-22.0)
            loc_rv[14, 0] = np.deg2rad(-18.0)
            loc_rv[free_hip] = np.deg2rad([44.0, -15.0 * sgn_free, 24.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(68.0)
            loc_rv[15, 2] = np.deg2rad(-20.0)
            loc_rv[16, 2] = np.deg2rad(20.0)

    else:
        if "y_spin" in v_low or "side" in v_low:
            loc_rv[free_hip] = np.deg2rad([-35.0, 0.0, 124.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(10.0)
            if free == 0:
                loc_rv[15, 2] = np.deg2rad(48.0)
            else:
                loc_rv[16, 2] = np.deg2rad(-48.0)
        elif "i_spin" in v_low or "front" in v_low or "overhead" in v_low or grasp is not None:
            loc_rv[free_hip] = np.deg2rad([-145.0, 0.0, 12.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(12.0)
            loc_rv[15] = np.deg2rad([-55.0, 28.0, 32.0])
            loc_rv[16] = np.deg2rad([-55.0, -28.0, -32.0])
        elif "fwd" in v_low or "a_frame" in v_low:
            tilt_rv[0] = np.deg2rad(35.0)
            for sp in (2, 5, 8):
                loc_rv[sp, 0] = np.deg2rad(16.0)
            loc_rv[free_hip] = np.deg2rad([-35.0, 0.0, 15.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(20.0)
        else:
            loc_rv[free_hip] = np.deg2rad([-28.0, 15.0 * sgn_free, -8.0 * sgn_free])
            loc_rv[free_kn, 0] = np.deg2rad(35.0)
            loc_rv[15] = np.deg2rad([-20.0, 48.0, -35.0])
            loc_rv[16] = np.deg2rad([-20.0, -48.0, 35.0])
            loc_rv[17, 1] = np.deg2rad(55.0)
            loc_rv[18, 1] = np.deg2rad(-55.0)

    return tilt_rv, loc_rv


def _viterbi_spin_azimuth(
    J_corot: np.ndarray,
    P_sup: np.ndarray,
    times_s: np.ndarray,
    spin_sign: float,
    sup: int,
    native_joint_ids: np.ndarray,
    body_uv: np.ndarray,
    body_conf: np.ndarray,
    foot_uv: np.ndarray,
    foot_conf: np.ndarray,
    sil_roi: np.ndarray,
    sil_dist_px: np.ndarray,
    sil_qual: np.ndarray,
    fg_uv: np.ndarray,
    fg_valid: np.ndarray,
    cam_R: np.ndarray,
    cam_C: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    n_bins: int = 72,
    observed_rate: np.ndarray | None = None,
    reads: np.ndarray | None = None,
) -> np.ndarray:
    T = len(times_s)
    free = 1 - sup
    sup_ank_j = 7 + sup
    J_rel = J_corot - J_corot[:, sup_ank_j : sup_ank_j + 1, :]

    limb_pairs = [(1, 4), (4, 7), (2, 5), (5, 8), (3, 9), (9, 15), (16, 18), (18, 20), (17, 19), (19, 21)]
    mids = 0.5 * (J_rel[:, [a for a, _ in limb_pairs]] + J_rel[:, [b for _, b in limb_pairs]])
    pts_all = np.concatenate([J_rel, mids], axis=1)

    phis = np.linspace(0.0, 2.0 * np.pi, n_bins, endpoint=False)
    c_p, s_p = np.cos(phis), np.sin(phis)
    x0 = pts_all[:, None, :, 0]
    y0 = pts_all[:, None, :, 1]
    z0 = np.broadcast_to(pts_all[:, None, :, 2], (T, n_bins, pts_all.shape[1]))
    xr = c_p[None, :, None] * x0 - s_p[None, :, None] * y0 + P_sup[:, None, None, 0]
    yr = s_p[None, :, None] * x0 + c_p[None, :, None] * y0 + P_sup[:, None, None, 1]
    zr = z0 + P_sup[:, None, None, 2]
    Xw = np.stack([xr, yr, zr], axis=-1)

    dX = Xw - cam_C[:, None, None, :]
    Xc = np.einsum("tij,tkpj->tkpi", cam_R, dX)
    zc = np.maximum(Xc[..., 2], 0.5)
    uv = np.stack([
        fx[:, None, None] * (Xc[..., 0] / zc) + cx[:, None, None],
        fy[:, None, None] * (Xc[..., 1] / zc) + cy[:, None, None],
    ], axis=-1)

    uv_slots = uv[:, :, native_joint_ids, :]
    unary = np.zeros((T, n_bins), dtype=np.float64)
    if reads is not None and len(reads):
        i, j = reads[:, :2].astype(int).T
        delta = uv[i, :, j, :] - reads[:, None, 2:4]
        rel = np.linalg.norm(delta, axis=-1)/reads[:, 4, None]
        np.add.at(unary, i, 48.*np.minimum(rel, 16.))

    for sl, w_sl in ((11 + free, 2.5), (9 + free, 1.6), (0, 1.3)):
        ok = (body_conf[:, sl] > 0.25) & np.isfinite(body_uv[:, sl]).all(-1)
        if ok.any():
            diff = uv_slots[ok, :, sl, :] - body_uv[ok, None, sl, :]
            err = np.sqrt(np.sum(diff ** 2, axis=-1) + 16.0)
            unary[ok] += w_sl * body_conf[ok, None, sl] * np.minimum(err, 90.0)

    ok_ft_free = (foot_conf[:, free, 0] > 0.25) & (foot_conf[:, free, 2] > 0.25)
    if ok_ft_free.any():
        ft_mid_obs = 0.5 * (foot_uv[ok_ft_free, free, 0] + foot_uv[ok_ft_free, free, 2])
        pred_ffoot = uv[ok_ft_free, :, 10 + free, :]
        diff_f = pred_ffoot - ft_mid_obs[:, None, :]
        unary[ok_ft_free] += 1.8 * np.minimum(np.sqrt(np.sum(diff_f ** 2, axis=-1) + 16.0), 90.0)

    for sl_L, sl_R, w_p in ((1, 2, 0.9), (3, 4, 1.0), (5, 6, 1.3)):
        ok = (body_conf[:, sl_L] > 0.25) & (body_conf[:, sl_R] > 0.25) & np.isfinite(body_uv[:, [sl_L, sl_R]]).all((1, 2))
        if ok.any():
            pL, pR = uv_slots[ok, :, sl_L, :], uv_slots[ok, :, sl_R, :]
            oL, oR = body_uv[ok, None, sl_L, :], body_uv[ok, None, sl_R, :]
            d_same = np.sqrt(np.sum((pL - oL) ** 2, axis=-1) + 16.0) + np.sqrt(np.sum((pR - oR) ** 2, axis=-1) + 16.0)
            d_swap = np.sqrt(np.sum((pL - oR) ** 2, axis=-1) + 16.0) + np.sqrt(np.sum((pR - oL) ** 2, axis=-1) + 16.0)
            cf = 0.5 * (body_conf[ok, None, sl_L] + body_conf[ok, None, sl_R])
            unary[ok] += w_p * cf * np.minimum(0.55 * d_same + 0.45 * np.minimum(d_same, d_swap), 120.0)

    for t in range(T):
        if sil_qual[t] > 0.25 and sil_roi[t, 2] > 20:
            x0_r, y0_r, side_r = float(sil_roi[t, 0]), float(sil_roi[t, 1]), float(sil_roi[t, 2])
            gx = np.clip(((uv[t, :, :, 0] - x0_r) / side_r * 127.0).round().astype(int), 0, 127)
            gy = np.clip(((uv[t, :, :, 1] - y0_r) / side_r * 127.0).round().astype(int), 0, 127)
            d_out = sil_dist_px[t][gy, gx].mean(axis=-1)
            unary[t] += 1.40 * float(sil_qual[t]) * d_out
            if fg_valid[t]:
                diff_fg = uv[t, :, :, None, :] - fg_uv[t, None, None, :, :]
                d_rev = np.sqrt(np.min(np.sum(diff_fg ** 2, axis=-1), axis=1) + 9.0).mean(axis=-1)
                unary[t] += 1.25 * float(sil_qual[t]) * d_rev

    u_std = max(float(np.median(np.std(unary, axis=1))), 3.0)
    unary_n = unary / u_std

    dphi_bin = 2.0 * np.pi / n_bins
    sgn = 1 if spin_sign >= 0 else -1
    max_S = max(16, 1 + int(np.ceil(5.4*n_bins*np.max(np.diff(times_s), initial=0.))))
    score = np.full((n_bins, max_S), 1e9, dtype=np.float64)
    back_prev_s = np.zeros((T, n_bins, max_S), dtype=np.int8)
    n_s_per_t = np.zeros(T, dtype=int)
    steps_list_per_t: list[np.ndarray] = []

    dt0 = max(float(times_s[1] - times_s[0]), 0.01) if T > 1 else 0.02
    s_lo0 = max(1, int(np.floor(0.65 * 2.0 * np.pi * dt0 / dphi_bin)))
    s_hi0 = min(max_S - 1, max(s_lo0 + 2, int(np.ceil(5.4 * 2.0 * np.pi * dt0 / dphi_bin))))
    steps0 = np.arange(s_lo0, s_hi0 + 1, dtype=int)
    steps_list_per_t.append(steps0)

    n_s_per_t[1] = len(steps0)
    for si, st in enumerate(steps0):
        k_prev = (np.arange(n_bins) - sgn * st) % n_bins
        om_rps = (st * dphi_bin) / (2.0 * np.pi * dt0)
        score[:, si] = unary_n[0, k_prev] + unary_n[1] + 0.04 * (om_rps - 2.3) ** 2
        if observed_rate is not None:
            score[:, si] += 1.6 * (om_rps - observed_rate[0]) ** 2

    for t in range(2, T):
        dt = max(float(times_s[t] - times_s[t - 1]), 0.01)
        dt_p = max(float(times_s[t - 1] - times_s[t - 2]), 0.01)
        s_lo = max(1, int(np.floor(0.65 * 2.0 * np.pi * dt / dphi_bin)))
        s_hi = min(max_S - 1, max(s_lo + 2, int(np.ceil(5.4 * 2.0 * np.pi * dt / dphi_bin))))
        steps_t = np.arange(s_lo, s_hi + 1, dtype=int)
        steps_list_per_t.append(steps_t)
        n_s_per_t[t] = len(steps_t)
        steps_prev = steps_list_per_t[-2]

        new_score = np.full((n_bins, max_S), 1e9, dtype=np.float64)
        for si, st in enumerate(steps_t):
            k_prev = (np.arange(n_bins) - sgn * st) % n_bins
            om_cur = (st * dphi_bin) / dt
            om_prv = (steps_prev * dphi_bin) / dt_p
            acc_pen = 1.8 * ((om_cur - om_prv) / (2.0 * np.pi)) ** 2
            cand = score[k_prev, : len(steps_prev)] + acc_pen[None, :]
            best_sp = np.argmin(cand, axis=1)
            new_score[:, si] = cand[np.arange(n_bins), best_sp] + unary_n[t]
            if observed_rate is not None:
                new_score[:, si] += 1.6 * (om_cur/(2*np.pi) - observed_rate[t-1]) ** 2
            back_prev_s[t, :, si] = best_sp
        score = new_score

    last_ns = n_s_per_t[T - 1]
    flat_best = int(np.argmin(score[:, :last_ns]))
    k_cur, si_cur = divmod(flat_best, last_ns)

    bins_out = np.zeros(T, dtype=int)
    steps_chosen = np.zeros(T, dtype=int)
    bins_out[T - 1] = k_cur
    for t in range(T - 1, 1, -1):
        st = int(steps_list_per_t[t - 1][si_cur])
        steps_chosen[t] = st
        k_prev = (k_cur - sgn * st) % n_bins
        bins_out[t - 1] = k_prev
        si_cur = int(back_prev_s[t, k_cur, si_cur])
        k_cur = k_prev
    st1 = int(steps_list_per_t[0][si_cur])
    steps_chosen[1] = st1
    bins_out[0] = (bins_out[1] - sgn * st1) % n_bins

    yaw_unwrapped = np.zeros(T, dtype=np.float64)
    yaw_unwrapped[0] = bins_out[0] * dphi_bin
    for t in range(1, T):
        yaw_unwrapped[t] = yaw_unwrapped[t - 1] + sgn * steps_chosen[t] * dphi_bin
    return gaussian_filter1d(yaw_unwrapped, sigma=0.85, mode="nearest")


def _interp_knots_1d(u_t: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    K = knots.shape[0]
    if K == 1:
        return knots.expand(u_t.shape[0], *knots.shape[1:])
    pos = (u_t * (K - 1)).clamp(0.0, K - 1 - 1e-6)
    i0 = pos.long()
    i1 = (i0 + 1).clamp(max=K - 1)
    alpha = (pos - i0.float()).view(-1, *([1] * (knots.ndim - 1)))
    return (1.0 - alpha) * knots[i0] + alpha * knots[i1]


def _runner_frame(blade: np.ndarray) -> tuple[np.ndarray, float]:
    """Recover running and upright directions in the ankle frame from the fitted steel.

    Do not infer these axes from a neutral body pose. The mounted boot can
    have a nonzero pitch and a small setback with respect to the ankle.
    """
    a = np.asarray(blade, float)
    if a.shape != (4, 3) or not np.isfinite(a).all():
        raise ValueError("Expected four finite points from tail to pick")
    forward = a[2] - a[0]
    if np.linalg.norm(forward) < .01:
        raise ValueError("Degenerate runner")
    forward /= np.linalg.norm(forward)
    up = -a[1] + np.dot(a[1], forward)*forward
    height = float(np.linalg.norm(up))
    if height < .02:
        raise ValueError("Runner at ankle origin")
    up /= height
    return np.column_stack((forward, np.cross(up, forward), up)), height


def _read_joints(hold, times_s):
    labels = dict(P=0, H=15, LS=16, RS=17, LE=18, RE=19, LW=20, RW=21,
                  LK=4, RK=5, LA=7, RA=8)
    result = []
    for point in hold.get("anatomical_reads", []):
        i = int(np.argmin(abs(times_s-point["motion_s"])))
        if (abs(times_s[i]-point["motion_s"]) > 1.e-5 or point["sigma_px"] <= 0.
                or not np.isfinite([point["u"], point["v"], point["sigma_px"]]).all()):
            raise ValueError("Expected a measured joint on the motion clock")
        result.append([i, labels[point["landmark"]], point["u"], point["v"], point["sigma_px"]])
    return np.asarray(result, float).reshape(-1, 5)


def solve_single_hold_tomography(
    hold: dict,
    times_s: np.ndarray,
    spin_sign: float,
    rest: np.ndarray,
    parents: np.ndarray,
    blade_pts_local_m: np.ndarray,
    anat_foot_local_m: np.ndarray,
    joint_offsets: np.ndarray,
    native_joint_ids: np.ndarray,
    body_uv: np.ndarray,
    body_conf: np.ndarray,
    foot_uv: np.ndarray,
    foot_conf: np.ndarray,
    sil_roi: np.ndarray,
    sil_dist_px: np.ndarray,
    sil_qual: np.ndarray,
    pelvis_ref: np.ndarray,
    cam_R: np.ndarray,
    cam_C: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Solve co-rotating 3D spin tomography and phase on a single spin hold."""
    T = len(times_s)
    dur = max(float(times_s[-1] - times_s[0]), 0.04)
    sup = 0 if str(hold.get("support", "")).lower().startswith("l") else 1
    free = 1 - sup
    form = str(hold.get("form", "upright"))
    variation = str(hold.get("variation", ""))
    hold_name = str(hold.get("name", ""))
    grasp = hold.get("grasp")

    fg_uv, fg_valid = _extract_silhouette_fg_samples(sil_roi, sil_dist_px, sil_qual, n_pts=48)
    runner, height = _runner_frame(blade_pts_local_m[sup])
    runner_t = torch.tensor(runner, device=device, dtype=torch.float32)
    boot_up = torch.tensor(np.stack([_runner_frame(foot)[0][:, 2] for foot in blade_pts_local_m]),
                           device=device, dtype=torch.float32)
    P_sup = _estimate_support_pivot_world(
        sup, body_uv, body_conf, foot_uv, foot_conf, pelvis_ref, cam_R, cam_C, fx, fy, cx, cy,
        h_ank=height
    )

    tilt0_np, loc0_np = _build_canonical_seed_pose(sup, form, variation, grasp, hold_name=hold_name)
    parents_list = [int(x) for x in parents.tolist()]
    rest_t = torch.tensor(rest, dtype=torch.float32, device=device)
    elb_axes_t = torch.tensor(authored_bases(rest)[2:4, :, 0], dtype=torch.float32, device=device)

    with torch.no_grad():
        r_up0 = _upright_root_torch(torch.zeros(1, dtype=torch.float32, device=device))
        r_t0 = _so3_exp_torch(torch.tensor(tilt0_np[None, :], dtype=torch.float32, device=device))
        loc_R0 = _so3_exp_torch(torch.tensor(loc0_np[None, :, :], dtype=torch.float32, device=device))
        J0, _ = _fk_22_torch(r_up0 @ r_t0, loc_R0, rest_t, parents_list)
        J0_corot = np.broadcast_to(J0[0].cpu().numpy(), (T, 22, 3)).copy()

    # A repeated silhouette or measured turn interval separates genuine
    # full turns from half turns of a nearly bilateral pose. Keep image
    # evidence active for phase, acceleration and all non-rigid changes.
    rate = None
    if hold.get("period_samples_s"):
        knots = np.asarray(hold["period_samples_s"], float)
        if (knots.ndim != 2 or knots.shape[1] != 2 or not np.isfinite(knots).all()
                or np.any(np.diff(knots[:, 0]) <= 0) or np.any(knots[:, 1] <= 0)):
            raise ValueError("Expected sorted pairs of motion time and positive turn period in seconds")
        rate = 1./np.interp((times_s[:-1]+times_s[1:])*.5, knots[:, 0], knots[:, 1])
        rate_t = torch.as_tensor(rate, device=device, dtype=torch.float32)
    reads = _read_joints(hold, times_s)
    if len(reads):
        obs_i, obs_j = torch.as_tensor(reads[:, :2].T, device=device, dtype=torch.long)
        obs_uv = torch.as_tensor(reads[:, 2:4], device=device, dtype=torch.float32)
        obs_dev = torch.as_tensor(reads[:, 4], device=device, dtype=torch.float32)
    yaw_v0 = _viterbi_spin_azimuth(
        J0_corot, P_sup, times_s, spin_sign, sup, native_joint_ids,
        body_uv, body_conf, foot_uv, foot_conf, sil_roi, sil_dist_px, sil_qual,
        fg_uv, fg_valid, cam_R, cam_C, fx, fy, cx, cy, observed_rate=rate, reads=reads,
    )

    K_knots = max(2, min(12, int(round(dur / float(hold.get("shape_spacing_s", .55)))) + 1))
    u_t = torch.as_tensor((times_s-times_s[0])/dur, dtype=torch.float32, device=device)

    P_sup_t = torch.tensor(P_sup, dtype=torch.float32, device=device)
    cam_R_t = torch.tensor(cam_R, dtype=torch.float32, device=device)
    cam_C_t = torch.tensor(cam_C, dtype=torch.float32, device=device)
    fx_t = torch.tensor(fx, dtype=torch.float32, device=device)
    fy_t = torch.tensor(fy, dtype=torch.float32, device=device)
    cx_t = torch.tensor(cx, dtype=torch.float32, device=device)
    cy_t = torch.tensor(cy, dtype=torch.float32, device=device)

    bo_uv_t = torch.tensor(np.nan_to_num(body_uv, nan=0.0), dtype=torch.float32, device=device)
    bo_cf_t = torch.tensor(
        np.where(np.isfinite(body_uv).all(-1), body_conf, 0.0), dtype=torch.float32, device=device
    )
    ft_uv_t = torch.tensor(np.nan_to_num(foot_uv, nan=0.0), dtype=torch.float32, device=device)
    ft_cf_t = torch.tensor(
        np.where(np.isfinite(foot_uv).all(-1), foot_conf, 0.0), dtype=torch.float32, device=device
    )
    j_off_t = torch.tensor(joint_offsets, dtype=torch.float32, device=device)
    anat_ft_t = torch.tensor(anat_foot_local_m, dtype=torch.float32, device=device)
    blade_t = torch.tensor(blade_pts_local_m, dtype=torch.float32, device=device)
    sil_dist_t = torch.tensor(sil_dist_px, dtype=torch.float32, device=device)
    sil_roi_t = torch.tensor(sil_roi, dtype=torch.float32, device=device)
    sil_qual_t = torch.tensor(sil_qual, dtype=torch.float32, device=device)
    fg_uv_t = torch.tensor(fg_uv, dtype=torch.float32, device=device)
    fg_val_t = torch.tensor(fg_valid, dtype=torch.bool, device=device)
    nat_ids_t = torch.tensor(native_joint_ids, dtype=torch.long, device=device)

    limb_pairs = [(1, 4), (4, 7), (2, 5), (5, 8), (3, 9), (9, 15), (16, 18), (18, 20), (17, 19), (19, 21)]
    lp_a = torch.tensor([a for a, _ in limb_pairs], dtype=torch.long, device=device)
    lp_b = torch.tensor([b for _, b in limb_pairs], dtype=torch.long, device=device)

    tilt_init = torch.tensor(np.repeat(tilt0_np[None, :], K_knots, axis=0), dtype=torch.float32, device=device)
    loc_init = torch.tensor(np.repeat(loc0_np[None, :, :], K_knots, axis=0), dtype=torch.float32, device=device)

    tilt_knots = tilt_init.clone().requires_grad_(True)
    loc_knots = loc_init.clone().requires_grad_(True)
    dp_sup = torch.zeros((T, 3), dtype=torch.float32, device=device, requires_grad=True)

    f_low = form.lower()
    v_low = f"{variation} {hold_name}".lower()
    sgn_sp = 1.0 if spin_sign >= 0 else -1.0
    # Interior window weight for form floor (relaxes on entry/exit transition margins of a hold)
    interior_form_w = ((u_t / 0.15).clamp(0.0, 1.0) * ((1.0 - u_t) / 0.25).clamp(0.0, 1.0))
    # Optional landmarks identified from continuous movement. Each pair is
    # an anatomical proximity interval, never a new detector measurement.
    pairs = []
    for cue in hold.get("proximity", []):
        i, j = map(int, cue["joints"])
        first, last = cue.get("range", [times_s[0], times_s[-1]])
        lo, hi = cue["distance_m"]
        if not (0 <= i < 22 and 0 <= j < 22 and 0 <= lo <= hi and first <= last):
            raise ValueError("Invalid spin proximity")
        fade = np.clip(np.minimum(times_s-first, last-times_s)/.12+.25, 0., 1.)
        wt = torch.as_tensor(fade*float(cue.get("weight", 140.)), device=device, dtype=torch.float32)
        pairs.append((i, j, lo, hi, wt))

    # The same image phase on complete turns anchors relative yaw. Keep an
    # unknown common angle; the camera and the anatomy readings determine it.
    turns = hold.get("repeated_views_s")
    turn_delta = None
    if turns is not None:
        ts = np.asarray(turns, float)
        if ts.ndim != 1 or len(ts) < 2 or np.any(np.diff(ts) <= 0):
            raise ValueError("Repeated views must be successive full turns")
        ref = np.interp(times_s, ts, np.arange(len(ts), dtype=float))
        ref += np.minimum(times_s-ts[0], 0.)/(ts[1]-ts[0])
        ref += np.maximum(times_s-ts[-1], 0.)/(ts[-1]-ts[-2])
        turn_delta = ref*sgn_sp*(2.*np.pi)
    reach = hold.get("wrist_from_runner_m")
    if reach is not None:
        if grasp not in ("left", "right", "L", "R"):
            raise ValueError("Runner approach needs a single anatomical hand")
        basis = _runner_frame(blade_pts_local_m[free])[0]
        offset = blade_pts_local_m[free, 1] + basis @ np.asarray(reach, float)
        wrist_ref = torch.as_tensor(offset, device=device, dtype=torch.float32)
        approach = torch.as_tensor(basis[:, 2], device=device, dtype=torch.float32)
        hand_ix = 20 if grasp in ("left", "L") else 21

    def run_opt(yaw_base_np: np.ndarray, n_iters: int, lr: float):
        if turn_delta is not None:
            yaw_base_np = turn_delta + np.angle(np.exp(1j*(yaw_base_np-turn_delta)).mean())
        yaw_base = torch.tensor(yaw_base_np, dtype=torch.float32, device=device)
        dyaw = torch.zeros(T, dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([
            {"params": [tilt_knots, loc_knots], "lr": lr},
            {"params": [dyaw], "lr": lr * 1.3},
            {"params": [dp_sup], "lr": lr * 0.35},
        ])
        sup_ank_j = 7 + sup
        free_ank_j = 7 + free
        for _it in range(n_iters):
            opt.zero_grad()
            yaw = yaw_base + dyaw
            tilt_t = _interp_knots_1d(u_t, tilt_knots)
            loc_rv_t = _interp_knots_1d(u_t, loc_knots)

            sp_mean = (loc_rv_t[:, 2] + loc_rv_t[:, 5] + loc_rv_t[:, 8]) / 3.0
            loss_sp_even = 10.0 * (
                (loc_rv_t[:, 2] - sp_mean).pow(2).mean()
                + (loc_rv_t[:, 5] - sp_mean).pow(2).mean()
                + (loc_rv_t[:, 8] - sp_mean).pow(2).mean()
            )
            elb_rv = loc_rv_t[:, [17, 18]]
            elb_flex = (elb_rv * elb_axes_t[None, :, :]).sum(dim=-1)
            elb_non_hinge = elb_rv - elb_flex[..., None] * elb_axes_t[None, :, :]
            loss_anat = (
                40.0 * F.relu(-loc_rv_t[:, [3, 4], 0] + 0.03).pow(2).mean()
                + 30.0 * loc_rv_t[:, [3, 4], 1:].pow(2).mean()
                + 12.0 * loc_rv_t[:, [6, 7], 1:].pow(2).mean()
                + 6.0 * F.relu(loc_rv_t[:, [12, 13]].abs() - 0.55).pow(2).mean()
                + 28.0 * elb_non_hinge.pow(2).mean()
                + 30.0 * F.relu(-elb_flex - 0.04).pow(2).mean()
                + 25.0 * F.relu(elb_flex - 2.60).pow(2).mean()
                + 25.0 * tilt_knots[:, 1].pow(2).mean()
                + 20.0 * (
                    F.relu(sp_mean[:, 0] - np.deg2rad(32.0)).pow(2).mean()
                    + F.relu(-sp_mean[:, 0] - np.deg2rad(36.0)).pow(2).mean()
                    + F.relu(sp_mean[:, 1].abs() - np.deg2rad(24.0)).pow(2).mean()
                    + F.relu(sp_mean[:, 2].abs() - np.deg2rad(26.0)).pow(2).mean()
                )
            )

            R_root = _upright_root_torch(yaw) @ _so3_exp_torch(tilt_t)
            R_loc = _so3_exp_torch(loc_rv_t)
            J_rel, Rw = _fk_22_torch(R_root, R_loc, rest_t, parents_list)

            P_piv = P_sup_t + dp_sup
            pelvis_w = P_piv - J_rel[:, sup_ank_j, :]
            J_w = J_rel + pelvis_w[:, None, :]

            sup_blade_w = J_w[:, sup_ank_j : sup_ank_j + 1, :] + torch.einsum(
                "tij,kj->tki", Rw[:, sup_ank_j], blade_t[sup]
            )
            min_bl_z = sup_blade_w[..., 2].min(dim=1).values
            # A runner touching the ice does not rule out an inverted boot.
            # Constrain the mounted frame and the stance, allowing toe/edge
            # angles and changes of pose before the complete mesh solve.
            basis = Rw[:, sup_ank_j] @ runner_t
            pitch, roll, upright = basis[:, 2].unbind(-1)
            # The floating skate can be upside down in the world. Its opening
            # must still face the knee, even in an overhead view of a catch.
            shank = F.normalize(J_w[:, 4:6] - J_w[:, 7:9], dim=-1)
            up = (Rw[:, 7:9] @ boot_up[..., None]).squeeze(-1)
            exit_cos = (up * shank).sum(-1)
            loss_ice = (1800.0 * min_bl_z.square().mean()
                        + 48.0 * F.relu(.77-exit_cos).square().mean()
                        + 80.0 * F.relu(-J_w[:, :, 2] - 0.01).square().mean()
                        + 110.0 * F.relu(.86-upright).square().mean()
                        + 32.0 * (pitch+.049).square().mean()
                        + 6.0 * roll.square().mean()
                        + 12.0 * F.relu(loc_rv_t[:, 6+sup, 0].abs()-.60).square().mean())
            if hold.get("extended_support", "camel" in f_low or "layback" in f_low or "biellmann" in f_low):
                loss_ice = loss_ice + 20.*(interior_form_w * F.relu(
                    loc_rv_t[:, 3+sup, 0]-.20).square()).mean()
            for i, j, lo, hi, wt in pairs:
                d = torch.linalg.norm(J_w[:, i]-J_w[:, j], dim=-1)
                loss_ice = loss_ice + (wt*(F.relu(lo-d).square()+F.relu(d-hi).square())).mean()

            loss_grasp = torch.tensor(0.0, dtype=torch.float32, device=device)
            if grasp in ("nearest", "both", "left", "right", "L", "R"):
                free_blade_w = J_w[:, free_ank_j : free_ank_j + 1, :] + torch.einsum(
                    "tij,kj->tki", Rw[:, free_ank_j], blade_t[free]
                )
                seg_a = free_blade_w[:, 0]
                seg_b = free_blade_w[:, 3] + torch.tensor([0.0, 0.0, 0.03], device=device)
                ab = seg_b - seg_a
                ab_l2 = (ab ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-5)
                tL = (((J_w[:, 20] - seg_a) * ab).sum(dim=-1, keepdim=True) / ab_l2).clamp(0.0, 1.0)
                tR = (((J_w[:, 21] - seg_a) * ab).sum(dim=-1, keepdim=True) / ab_l2).clamp(0.0, 1.0)
                dL = torch.linalg.norm(J_w[:, 20] - (seg_a + tL * ab), dim=-1)
                dR = torch.linalg.norm(J_w[:, 21] - (seg_a + tR * ab), dim=-1)
                if grasp == "both":
                    loss_grasp = 210.0 * (F.relu(dL - 0.09).pow(2).mean() + F.relu(dR - 0.09).pow(2).mean())
                else:
                    distance = dL if grasp in ("left", "L") else dR if grasp in ("right", "R") else torch.minimum(dL, dR)
                    loss_grasp = 265.0 * F.relu(distance - 0.09).pow(2).mean()
            if reach is not None:
                r = Rw[:, free_ank_j]
                goal = J_w[:, free_ank_j] + r @ wrist_ref
                delta = J_w[:, hand_ix] - goal
                wt = .25+.75*interior_form_w
                loss_grasp += 800.*(wt*delta.square().sum(-1)).mean()
                side = ((J_w[:, hand_ix-2]-goal)*(r @ approach)).sum(-1)
                loss_grasp += 250.*(wt*F.relu(side-.026).square()).mean()

            loss_form = 0.08 * (loc_knots - loc_init).pow(2).mean() + 0.08 * (tilt_knots - tilt_init).pow(2).mean()
            loss_knot_drift = 0.85 * (loc_knots[1:] - loc_knots[:-1]).pow(2).mean() + 0.85 * (tilt_knots[1:] - tilt_knots[:-1]).pow(2).mean()
            if K_knots >= 3:
                loss_knot_drift = loss_knot_drift + 1.2 * (loc_knots[2:] - 2 * loc_knots[1:-1] + loc_knots[:-2]).pow(2).mean()

            if "sit" in f_low:
                loss_form = loss_form + 30.0 * (interior_form_w * F.relu((J_w[:, 1 + sup, 2] - J_w[:, 4 + sup, 2]) - 0.15).pow(2)).mean()
            elif ("camel" in f_low) or ("camel" in v_low):
                loss_form = loss_form + 30.0 * (interior_form_w * F.relu((J_w[:, 1 + sup, 2] - 0.08) - J_w[:, free_ank_j, 2]).pow(2)).mean()

            mk_slots = J_w[:, nat_ids_t] + torch.einsum("tkij,tkj->tki", Rw[:, nat_ids_t], j_off_t)
            ft_3d = J_w[:, [7, 8], None, :] + torch.einsum("tfij,fkj->tfki", Rw[:, [7, 8]], anat_ft_t)
            mids_w = 0.5 * (J_w[:, lp_a] + J_w[:, lp_b])
            sil_pts_w = torch.cat([J_w, mids_w, ft_3d.reshape(T, 6, 3)], dim=1)

            uv_slots = _project_pinhole_torch(mk_slots, cam_R_t, cam_C_t, fx_t, fy_t, cx_t, cy_t)
            uv_ft = _project_pinhole_torch(ft_3d, cam_R_t, cam_C_t, fx_t, fy_t, cx_t, cy_t)
            uv_sil = _project_pinhole_torch(sil_pts_w, cam_R_t, cam_C_t, fx_t, fy_t, cx_t, cy_t)

            diff_bo = torch.sqrt(((uv_slots - bo_uv_t) ** 2).sum(dim=-1) + 16.0) - 4.0
            non_arm_ids = [0, 7, 8, 9, 10, 11, 12]
            w_non_arm = torch.tensor([1.4, 1.1, 1.1, 1.8, 1.8, 2.8, 2.8], device=device)
            loss_2d_core = (w_non_arm[None, :] * bo_cf_t[:, non_arm_ids] * (diff_bo[:, non_arm_ids] / 15.0)).mean() * 5.0

            loss_2d_arms = torch.tensor(0.0, dtype=torch.float32, device=device)
            for sL, sR, w_a in ((1, 2, 1.2), (3, 4, 1.4), (5, 6, 1.8)):
                d_LL = torch.sqrt(((uv_slots[:, sL] - bo_uv_t[:, sL]) ** 2).sum(dim=-1) + 16.0) - 4.0
                d_RR = torch.sqrt(((uv_slots[:, sR] - bo_uv_t[:, sR]) ** 2).sum(dim=-1) + 16.0) - 4.0
                d_LR = torch.sqrt(((uv_slots[:, sL] - bo_uv_t[:, sR]) ** 2).sum(dim=-1) + 16.0) - 4.0
                d_RL = torch.sqrt(((uv_slots[:, sR] - bo_uv_t[:, sL]) ** 2).sum(dim=-1) + 16.0) - 4.0
                both_ok = (bo_cf_t[:, sL] > 0.25) & (bo_cf_t[:, sR] > 0.25)
                pair_same = bo_cf_t[:, sL] * d_LL + bo_cf_t[:, sR] * d_RR
                pair_swap = bo_cf_t[:, sR] * d_LR + bo_cf_t[:, sL] * d_RL + 4.0
                pair_err = torch.where(both_ok, torch.minimum(pair_same, pair_swap), pair_same)
                loss_2d_arms = loss_2d_arms + (w_a * pair_err / 30.0).mean() * 4.5

            diff_ft = torch.sqrt(((uv_ft - ft_uv_t) ** 2).sum(dim=-1) + 16.0) - 4.0
            loss_2d_ft = (ft_cf_t * (diff_ft / 14.0)).mean() * 5.0
            loss_2d = loss_2d_core + loss_2d_arms + loss_2d_ft
            if len(reads):
                delta = (uv_sil[obs_i, obs_j] - obs_uv)/obs_dev[:, None]
                loss_2d = loss_2d + 8.*(torch.sqrt(4.+delta.square().sum(-1))-2.).mean()

            valid_sil = (sil_qual_t > 0.25) & (sil_roi_t[:, 2] > 20.0)
            loss_sil = torch.tensor(0.0, dtype=torch.float32, device=device)
            if valid_sil.any():
                uv_v = uv_sil[valid_sil]
                roi_v = sil_roi_t[valid_sil]
                nx = ((uv_v[..., 0] - roi_v[:, None, 0]) / roi_v[:, None, 2]) * 2.0 - 1.0
                ny = ((uv_v[..., 1] - roi_v[:, None, 1]) / roi_v[:, None, 2]) * 2.0 - 1.0
                grid = torch.stack([nx, ny], dim=-1).unsqueeze(2).clamp(-1.15, 1.15)
                sampled = F.grid_sample(
                    sil_dist_t[valid_sil].unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=True
                ).squeeze(1).squeeze(-1)
                loss_sil = (sil_qual_t[valid_sil, None] * sampled / 15.0).mean() * 3.2
            if fg_val_t.any():
                uv_p_fg = uv_sil[fg_val_t]
                obs_fg = fg_uv_t[fg_val_t]
                d2_fg = ((uv_p_fg[:, :, None, :] - obs_fg[:, None, :, :]) ** 2).sum(dim=-1)
                min_d_fg = torch.sqrt(d2_fg.min(dim=1).values + 16.0) - 4.0
                loss_sil = loss_sil + (sil_qual_t[fg_val_t, None] * (min_d_fg / 18.0)).mean() * 2.8

            dt_t = torch.tensor(np.maximum(np.diff(times_s), 0.01), dtype=torch.float32, device=device)
            om = (yaw[1:] - yaw[:-1]) / dt_t
            loss_yaw = (
                40.0 * F.relu(0.75 * 2.0 * np.pi - sgn_sp * om).pow(2).mean()
                + 20.0 * F.relu(sgn_sp * om - 5.5 * 2.0 * np.pi).pow(2).mean()
                + 0.30 * ((om[1:] - om[:-1]) ** 2).mean()
                + 0.12 * (dyaw ** 2).mean()
            )
            if rate is not None:
                loss_yaw = loss_yaw + 1.9 * ((sgn_sp*om/(2*np.pi) - rate_t)**2).mean()
            if turn_delta is not None:
                loss_yaw += 15.*((dyaw-dyaw.mean())**2).mean()
            loss_piv = (
                1.5 * dp_sup[:, :2].pow(2).mean()
                + 15.0 * dp_sup[:, 2].pow(2).mean()
                + 85.0 * (dp_sup[1:] - dp_sup[:-1]).pow(2).mean()
            )

            loss = (
                loss_2d + loss_sil + loss_ice + loss_grasp + loss_sp_even
                + loss_anat + loss_form + loss_knot_drift + loss_yaw + loss_piv
            )
            loss.backward()
            opt.step()
            if _it == int(.78*n_iters):
                for group in opt.param_groups:
                    group["lr"] *= .35

        with torch.no_grad():
            yaw_f = (yaw_base + dyaw).cpu().numpy().astype(np.float64)
            tilt_f = _interp_knots_1d(u_t, tilt_knots).cpu().numpy().astype(np.float64)
            loc_rv_t = _interp_knots_1d(u_t, loc_knots)
            R_corot = _upright_root_torch(torch.zeros_like(u_t)) @ _so3_exp_torch(_interp_knots_1d(u_t, tilt_knots))
            R_loc = _so3_exp_torch(loc_rv_t)
            Jc, _ = _fk_22_torch(R_corot, R_loc, rest_t, parents_list)
            R_root_f = _upright_root_torch(yaw_base + dyaw) @ _so3_exp_torch(_interp_knots_1d(u_t, tilt_knots))
            Jw, Rw_f = _fk_22_torch(R_root_f, R_loc, rest_t, parents_list)
            P_piv = P_sup_t + dp_sup
            pelvis_w = P_piv - Jw[:, sup_ank_j, :]
            Jw = Jw + pelvis_w[:, None, :]
            mk_f = Jw[:, nat_ids_t] + torch.einsum("tkij,tkj->tki", Rw_f[:, nat_ids_t], j_off_t)
            uv_f = _project_pinhole_torch(mk_f, cam_R_t, cam_C_t, fx_t, fy_t, cx_t, cy_t)
            R_root_np = R_root_f.cpu().numpy().astype(np.float64)
            yaw_can_f, tilt_can_f = _canonicalize_root_yaw_tilt_np(R_root_np, ref_yaw_mean=float(yaw_f.mean()))
        return dict(
            yaw=yaw_can_f,
            tilt_rv=tilt_can_f,
            J_corot=Jc.cpu().numpy().astype(np.float64),
            R_root=R_root_np,
            R_loc=R_loc.cpu().numpy().astype(np.float64),
            pelvis_w=pelvis_w.cpu().numpy().astype(np.float64),
            P_piv=P_piv.cpu().numpy().astype(np.float64),
            uv_slots=uv_f.cpu().numpy().astype(np.float64),
        )

    res1 = run_opt(yaw_v0, n_iters=80, lr=0.045)
    yaw_v1 = _viterbi_spin_azimuth(
        res1["J_corot"], res1["P_piv"], times_s, spin_sign, sup, native_joint_ids,
        body_uv, body_conf, foot_uv, foot_conf, sil_roi, sil_dist_px, sil_qual,
        fg_uv, fg_valid, cam_R, cam_C, fx, fy, cx, cy, observed_rate=rate, reads=reads,
    )
    return run_opt(yaw_v1, n_iters=220 if reach is not None or turns is not None else 115, lr=0.025)


def signed_spin_groups(valid_holds, times_s, default_spin_sign):
    """Group nearby phases, splitting at any reviewed reversal of rotation.

    A skater can leave a CCW spin and enter a CW spin on the other foot
    within the same combination. Neither support side nor jump direction
    determines the sign. Do not bridge opposite signs with a forced turn.
    """
    groups = []
    for sh, sel in valid_holds:
        sign = float(sh.get("spin_sign", default_spin_sign))
        if sign not in (-1., 1.):
            raise ValueError("Spin sign must be +1 (CCW) or -1 (CW) viewed from above")
        if groups:
            prev_sign, previous = groups[-1]
            last = previous[-1][1][-1]
            if prev_sign == sign and times_s[sel[0]] - times_s[last] <= .75:
                previous.append((sh, sel))
                continue
            if sel[0] <= last:
                raise ValueError("Conflicting spin directions at the same motion state")
        groups.append((sign, [(sh, sel)]))
    return groups


def apply_spin_tomography_to_priors(
    spin_holds: list[dict],
    times_s: np.ndarray,
    prior_root: np.ndarray,
    prior_local: np.ndarray,
    pelvis_init: np.ndarray,
    body_uv: np.ndarray,
    body_conf: np.ndarray,
    foot_uv: np.ndarray,
    foot_conf: np.ndarray,
    sil_roi: np.ndarray,
    sil_dist_px: np.ndarray,
    sil_qual: np.ndarray,
    px_per_m: np.ndarray,
    rest: np.ndarray,
    parents: np.ndarray,
    blade_pts_local_m: np.ndarray,
    anat_foot_local_m: np.ndarray,
    joint_offsets: np.ndarray,
    native_joint_ids: np.ndarray,
    cam_R: np.ndarray,
    cam_C: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    default_spin_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve multi-view spin tomography on all spin_holds, stitch consecutive holds onto
    a monotonic yaw branch per direction, un-swap back-facing 2D bilateral upper-body
    detections, and blend smoothly into (prior_root, prior_local, pelvis_init).
    """
    n = len(times_s)
    tomo_mask = np.zeros(n, dtype=bool)
    if not spin_holds:
        return prior_root, prior_local, pelvis_init, tomo_mask

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaw_all, tilt_all = _canonicalize_root_yaw_tilt_np(prior_root)
    loc_all = prior_local.copy()
    pelv_all = pelvis_init.copy()

    # Group consecutive spin_holds belonging to the same spin element (gap <= 0.75 s, including change-of-foot)
    sorted_holds = sorted(spin_holds, key=lambda h: float(h["range"][0]))
    valid_holds = []
    for sh in sorted_holds:
        t0, t1 = float(sh["range"][0]), float(sh["range"][1])
        if t1 < times_s[0] or t0 > times_s[-1]:
            continue
        sel = np.flatnonzero((times_s >= t0 - 1e-4) & (times_s <= t1 + 1e-4))
        if len(sel) >= 5:
            valid_holds.append((sh, sel))
    if not valid_holds:
        return prior_root, prior_local, pelvis_init, tomo_mask

    clusters = signed_spin_groups(valid_holds, times_s, default_spin_sign)
    arm_unswapped_total = 0
    for group_id, (sgn, cluster) in enumerate(clusters):
        solved_list = []
        for sh, sel in cluster:
            res = solve_single_hold_tomography(
                sh, times_s[sel], sgn, rest, parents, blade_pts_local_m, anat_foot_local_m,
                joint_offsets[sel], native_joint_ids, body_uv[sel], body_conf[sel],
                foot_uv[sel], foot_conf[sel], sil_roi[sel], sil_dist_px[sel], sil_qual[sel],
                pelv_all[sel], cam_R[sel], cam_C[sel], fx[sel], fy[sel], cx[sel], cy[sel],
                device=device,
            )
            solved_list.append((sh, sel, res))
            tomo_mask[sel] = True

            # Un-swap back-facing 2D bilateral upper-body detections where detector inverted L/R shoulders/arms
            uv_p = res["uv_slots"]
            for k_loc, gi in enumerate(sel):
                thr_arm = max(24.0, 0.12 * float(px_per_m[gi]))
                # Check whole arm/shoulder pair coherently + wrist pair
                for pairs_chk in ([(1, 2), (3, 4), (5, 6)], [(3, 4), (5, 6)], [(5, 6)]):
                    ok_p = all(
                        body_conf[gi, sL] > 0.25 and body_conf[gi, sR] > 0.25
                        and np.isfinite(body_uv[gi, [sL, sR]]).all()
                        and np.linalg.norm(body_uv[gi, sL] - body_uv[gi, sR]) > 22.0
                        for sL, sR in pairs_chk
                    )
                    if not ok_p:
                        continue
                    d_id = sum(
                        float(np.linalg.norm(uv_p[k_loc, sL] - body_uv[gi, sL]) + np.linalg.norm(uv_p[k_loc, sR] - body_uv[gi, sR]))
                        for sL, sR in pairs_chk
                    )
                    d_sw = sum(
                        float(np.linalg.norm(uv_p[k_loc, sL] - body_uv[gi, sR]) + np.linalg.norm(uv_p[k_loc, sR] - body_uv[gi, sL]))
                        for sL, sR in pairs_chk
                    )
                    if (d_sw + thr_arm * len(pairs_chk) < d_id) and (d_sw < (0.38 * float(px_per_m[gi]) + 42.0) * len(pairs_chk)):
                        for sL, sR in pairs_chk:
                            body_uv[gi, [sL, sR]] = body_uv[gi, [sR, sL]]
                            body_conf[gi, [sL, sR]] = body_conf[gi, [sR, sL]]
                        arm_unswapped_total += 1
                        break

        # Build continuous cluster trajectory [ic0 .. ic1] with forward-monotonic 2*pi hold-to-hold stitching!
        ic0 = int(cluster[0][1][0])
        ic1 = int(cluster[-1][1][-1])
        ia = max(0, int(np.searchsorted(times_s, times_s[ic0] - 0.28)))
        ib = min(n - 1, int(np.searchsorted(times_s, times_s[ic1] + 0.28)))
        # Reserve an unconstrained junction between the two entry/exit
        # ramps. Never overwrite samples from the opposite-direction hold.
        if group_id:
            prev = clusters[group_id-1][1][-1][1][-1]
            ia = max(ia, (prev + ic0 + 1)//2)
        if group_id + 1 < len(clusters):
            nxt = clusters[group_id+1][1][0][1][0]
            ib = min(ib, (ic1 + nxt)//2)

        cl_len = ic1 - ic0 + 1
        cl_yaw = np.zeros(cl_len, dtype=np.float64)
        cl_tilt = np.zeros((cl_len, 3), dtype=np.float64)
        cl_loc = np.zeros((cl_len, 21, 3, 3), dtype=np.float64)
        cl_pelv = pelv_all[ic0 : ic1 + 1].copy()

        # Align first hold onto yaw_all[ia]'s 2*pi branch (strictly forward over [ia .. ic0])
        sh0, sel0, res0 = solved_list[0]
        om0_start = float((res0["yaw"][min(5, len(sel0) - 1)] - res0["yaw"][0]) / max(times_s[sel0[min(5, len(sel0) - 1)]] - times_s[sel0[0]], 0.02))
        expected_at_ic0 = yaw_all[ia] + 0.55 * om0_start * float(times_s[ic0] - times_s[ia])
        off0 = np.round((expected_at_ic0 - res0["yaw"][0]) / (2.0 * np.pi)) * (2.0 * np.pi)
        yaw_prev_aligned = res0["yaw"].copy() + off0
        if ic0 > ia:
            while sgn * (yaw_prev_aligned[0] - yaw_all[ia]) < np.deg2rad(8.0):
                yaw_prev_aligned += sgn * 2.0 * np.pi

        s0_rel = sel0 - ic0
        cl_yaw[s0_rel] = yaw_prev_aligned
        cl_tilt[s0_rel] = res0["tilt_rv"]
        cl_loc[s0_rel] = res0["R_loc"]
        cl_pelv[s0_rel] = res0["pelvis_w"]
        revs0 = (yaw_prev_aligned[-1] - yaw_prev_aligned[0]) / (2.0 * np.pi)
        print(f"  Spin tomography '{sh0['name']}' [{times_s[sel0[0]]:.2f}..{times_s[sel0[-1]]:.2f}s]: {revs0:+.2f} rev")

        prev_sel = sel0
        prev_res = res0
        adj_boundaries: list[int] = []
        for sh_k, sel_k, res_k in solved_list[1:]:
            dt_gap = float(times_s[sel_k[0]] - times_s[prev_sel[-1]])
            prev_end_rel = int(prev_sel[-1]) - ic0
            cur_prev_end_yaw = float(cl_yaw[prev_end_rel])
            om_prev_end = float(
                (cl_yaw[prev_end_rel] - cl_yaw[max(0, prev_end_rel - 5)])
                / max(times_s[prev_sel[-1]] - times_s[ic0 + max(0, prev_end_rel - 5)], 0.02)
            )
            om_cur_start = float(
                (res_k["yaw"][min(5, len(sel_k) - 1)] - res_k["yaw"][0])
                / max(times_s[sel_k[min(5, len(sel_k) - 1)]] - times_s[sel_k[0]], 0.02)
            )
            om_bridge = 0.5 * (om_prev_end + om_cur_start)
            target_start_k = cur_prev_end_yaw + om_bridge * dt_gap
            off_k = np.round((target_start_k - res_k["yaw"][0]) / (2.0 * np.pi)) * (2.0 * np.pi)
            yaw_k_aligned = res_k["yaw"].copy() + off_k

            sk_rel = sel_k - ic0
            if dt_gap <= 0.12:
                # Back-to-back hold boundary (e.g. dt=0.02s): NEVER inject a +2*pi (+360° in 0.02s -> 180° SO(3) flip!) jump!
                # Instead absorb the small residual phase delta smoothly across +-0.18s around the boundary.
                gap_err = float(target_start_k - yaw_k_aligned[0])
                t_bnd_prev = float(times_s[prev_sel[-1]])
                t_bnd_cur = float(times_s[sel_k[0]])
                decay_prev = np.exp((times_s[ic0 : prev_sel[-1] + 1] - t_bnd_prev) / 0.18)
                decay_cur = np.exp(-(times_s[sel_k] - t_bnd_cur) / 0.18)
                cl_yaw[: prev_end_rel + 1] -= 0.5 * gap_err * decay_prev
                yaw_k_aligned = yaw_k_aligned + 0.5 * gap_err * decay_cur
                adj_boundaries.append(int(sk_rel[0]))
            else:
                # Change-of-foot gap (>0.12s): guarantee strictly forward rotation across the multi-frame bridge!
                min_bridge_rad = max(np.deg2rad(15.0), 0.25 * abs(om_bridge) * dt_gap)
                while sgn * (yaw_k_aligned[0] - cur_prev_end_yaw) < min_bridge_rad:
                    yaw_k_aligned += sgn * 2.0 * np.pi

            cl_yaw[sk_rel] = yaw_k_aligned
            cl_tilt[sk_rel] = res_k["tilt_rv"]
            cl_loc[sk_rel] = res_k["R_loc"]
            cl_pelv[sk_rel] = res_k["pelvis_w"]

            # Bridge any inter-hold change-of-foot gap (prev_sel[-1] < g < sel_k[0]) smoothly!
            g_a, g_b = int(prev_sel[-1]) - ic0, int(sel_k[0]) - ic0
            if g_b > g_a + 1:
                t_ga, t_gb = float(times_s[prev_sel[-1]]), float(times_s[sel_k[0]])
                t_mid = times_s[ic0 + g_a + 1 : ic0 + g_b]
                u_g = (t_mid - t_ga) / max(t_gb - t_ga, 1e-4)
                yaw_ga, yaw_gb = float(cl_yaw[g_a]), float(cl_yaw[g_b])
                h00 = 2 * u_g ** 3 - 3 * u_g ** 2 + 1
                h10 = u_g ** 3 - 2 * u_g ** 2 + u_g
                h01 = -2 * u_g ** 3 + 3 * u_g ** 2
                h11 = u_g ** 3 - u_g ** 2
                cl_yaw[g_a + 1 : g_b] = (
                    h00 * yaw_ga
                    + h10 * (t_gb - t_ga) * om_prev_end
                    + h01 * yaw_gb
                    + h11 * (t_gb - t_ga) * om_cur_start
                )
                if sgn > 0:
                    cl_yaw[g_a : g_b + 1] = np.maximum.accumulate(cl_yaw[g_a : g_b + 1])
                else:
                    cl_yaw[g_a : g_b + 1] = np.minimum.accumulate(cl_yaw[g_a : g_b + 1])
                cl_tilt[g_a + 1 : g_b] = (1.0 - u_g[:, None]) * prev_res["tilt_rv"][-1] + u_g[:, None] * res_k["tilt_rv"][0]
                for j in range(21):
                    slerp_j = Slerp([t_ga, t_gb], Rotation.from_matrix([prev_res["R_loc"][-1, j], res_k["R_loc"][0, j]]))
                    cl_loc[g_a + 1 : g_b, j] = slerp_j(t_mid).as_matrix()
                cl_pelv[g_a + 1 : g_b] = (1.0 - u_g[:, None]) * prev_res["pelvis_w"][-1] + u_g[:, None] * res_k["pelvis_w"][0]
                tomo_mask[ic0 + g_a + 1 : ic0 + g_b] = True

            revs_k = (yaw_k_aligned[-1] - yaw_k_aligned[0]) / (2.0 * np.pi)
            print(f"  Spin tomography '{sh_k['name']}' [{times_s[sel_k[0]]:.2f}..{times_s[sel_k[-1]]:.2f}s]: {revs_k:+.2f} rev")
            yaw_prev_aligned = yaw_k_aligned
            prev_sel = sel_k
            prev_res = res_k

        # Smooth junctions across back-to-back hold boundaries so angular velocity, pelvis & local joints are C2-clean
        if cl_len >= 7:
            cl_yaw = gaussian_filter1d(cl_yaw, sigma=0.85, mode="nearest")
            # Enforce strict forward rate (>= 0.45 rps) and bounded single-frame step (<= 55 deg) across the entire cluster
            dt_cl = np.maximum(np.diff(times_s[ic0 : ic1 + 1]), 0.01)
            min_step_cl = 0.45 * 2.0 * np.pi * dt_cl
            max_step_cl = np.deg2rad(55.0) * (dt_cl / 0.02)
            for k_c in range(len(dt_cl)):
                step_s = sgn * (cl_yaw[k_c + 1] - cl_yaw[k_c])
                if step_s < min_step_cl[k_c]:
                    cl_yaw[k_c + 1 :] += sgn * (min_step_cl[k_c] - step_s)
                elif step_s > max_step_cl[k_c]:
                    cl_yaw[k_c + 1 :] -= sgn * (step_s - max_step_cl[k_c])
            for c in range(3):
                cl_tilt[:, c] = gaussian_filter1d(cl_tilt[:, c], sigma=1.2, mode="nearest")
                cl_pelv[:, c] = gaussian_filter1d(cl_pelv[:, c], sigma=0.85, mode="nearest")
            for b_rel in adj_boundaries:
                w_lo = max(0, b_rel - 4)
                w_hi = min(cl_len, b_rel + 4)
                if w_hi - w_lo >= 4:
                    for j in range(21):
                        qj = Rotation.from_matrix(cl_loc[w_lo:w_hi, j]).as_quat()
                        for qi in range(1, len(qj)):
                            if float(np.dot(qj[qi - 1], qj[qi])) < 0.0:
                                qj[qi] = -qj[qi]
                        for qc in range(4):
                            qj[:, qc] = gaussian_filter1d(qj[:, qc], sigma=1.1, mode="nearest")
                        qj /= np.linalg.norm(qj, axis=-1, keepdims=True).clip(1e-8)
                        cl_loc[w_lo:w_hi, j] = Rotation.from_quat(qj).as_matrix()

        # Re-verify entry monotonicity if boundary absorption slightly shifted cl_yaw[0]
        if ic0 > ia:
            while sgn * (cl_yaw[0] - yaw_all[ia]) < np.deg2rad(5.0):
                cl_yaw += sgn * 2.0 * np.pi

        # Blend [ia .. ic0] entry and [ic1 .. ib] exit into surrounding non-spin prior trajectory
        om_exit = float(
            (cl_yaw[-1] - cl_yaw[max(0, cl_len - 6)])
            / max(times_s[ic1] - times_s[ic0 + max(0, cl_len - 6)], 0.02)
        )
        expected_at_ib = cl_yaw[-1] + 0.55 * om_exit * float(times_s[ib] - times_s[ic1])
        end_k2pi = np.round((expected_at_ib - yaw_all[ib]) / (2.0 * np.pi)) * (2.0 * np.pi)
        if ib > ic1:
            while sgn * ((yaw_all[ib] + end_k2pi) - cl_yaw[-1]) < np.deg2rad(5.0):
                end_k2pi += sgn * 2.0 * np.pi

        yaw_post_shifted = yaw_all[ic1 : ib + 1] + end_k2pi
        yaw_all[ib + 1 :] += end_k2pi

        # Entry ramp [ia .. ic0]
        if ic0 > ia:
            u_en = np.linspace(0.0, 1.0, ic0 - ia + 1)
            w_en = 0.5 * (1.0 - np.cos(np.pi * u_en))
            yaw_en_tgt = np.linspace(yaw_all[ia], cl_yaw[0], ic0 - ia + 1)
            yaw_all[ia : ic0 + 1] = (1.0 - w_en) * yaw_all[ia : ic0 + 1] + w_en * yaw_en_tgt
            tilt_all[ia : ic0 + 1] = (1.0 - w_en[:, None]) * tilt_all[ia : ic0 + 1] + w_en[:, None] * cl_tilt[0][None, :]
            q_a = Rotation.from_matrix(loc_all[ia : ic0 + 1].reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
            q_b = np.broadcast_to(Rotation.from_matrix(cl_loc[0]).as_quat()[None, :, :], q_a.shape).copy()
            q_b = np.where((q_a * q_b).sum(-1, keepdims=True) < 0.0, -q_b, q_b)
            q_m = (1.0 - w_en[:, None, None]) * q_a + w_en[:, None, None] * q_b
            q_m /= np.linalg.norm(q_m, axis=-1, keepdims=True).clip(1e-8)
            loc_all[ia : ic0 + 1] = Rotation.from_quat(q_m.reshape(-1, 4)).as_matrix().reshape(-1, 21, 3, 3)

        # Core [ic0 .. ic1]
        yaw_all[ic0 : ic1 + 1] = cl_yaw
        tilt_all[ic0 : ic1 + 1] = cl_tilt
        loc_all[ic0 : ic1 + 1] = cl_loc
        pelv_all[ic0 : ic1 + 1] = cl_pelv

        # Exit ramp [ic1 .. ib]
        if ib > ic1:
            u_ex = np.linspace(0.0, 1.0, ib - ic1 + 1)
            w_ex = 0.5 * (1.0 + np.cos(np.pi * u_ex))  # 1 at ic1 -> 0 at ib
            yaw_ex_src = np.linspace(cl_yaw[-1], yaw_post_shifted[-1], ib - ic1 + 1)
            yaw_all[ic1 : ib + 1] = w_ex * yaw_ex_src + (1.0 - w_ex) * yaw_post_shifted
            tilt_all[ic1 : ib + 1] = w_ex[:, None] * cl_tilt[-1][None, :] + (1.0 - w_ex[:, None]) * tilt_all[ic1 : ib + 1]
            q_a = Rotation.from_matrix(loc_all[ic1 : ib + 1].reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
            q_b = np.broadcast_to(Rotation.from_matrix(cl_loc[-1]).as_quat()[None, :, :], q_a.shape).copy()
            q_b = np.where((q_a * q_b).sum(-1, keepdims=True) < 0.0, -q_b, q_b)
            q_m = w_ex[:, None, None] * q_b + (1.0 - w_ex[:, None, None]) * q_a
            q_m /= np.linalg.norm(q_m, axis=-1, keepdims=True).clip(1e-8)
            loc_all[ic1 : ib + 1] = Rotation.from_quat(q_m.reshape(-1, 4)).as_matrix().reshape(-1, 21, 3, 3)

    if arm_unswapped_total:
        print(f"  Un-swapped {arm_unswapped_total} back-facing 2D bilateral arm/shoulder detections during spin holds.")

    root_out = np.einsum("nij,njk->nik", _upright_root_np(yaw_all), Rotation.from_rotvec(tilt_all).as_matrix())
    return root_out, loc_all, pelv_all, tomo_mask
