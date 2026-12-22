"""Supplement native-pixel observations for near-side board rails and oblique ice stripes."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import ptz_quality as quality, ptz_replay as replay
from .ptz_conflicts import inward
from .ptz_ice import PROFILE_RANGE, SUPPLEMENT_BASE, rings
from .ptz_inputs import digest, frames, read, require
from .ptz_observations import occluders
from .ptz_profiles import footprint
from ..session.ptz_experiment import save_arrays

SUPPLEMENT_VERSION = 7


def _planes_features(planes: tuple[np.ndarray, np.ndarray, np.ndarray]):
    """Return full-res float32 Luma Y, (Cb - Cr), BT-weighted (B - R), and chroma saturation."""
    y = planes[0].astype(np.float32)
    u = cv2.resize(planes[1], (1920, 1080), interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128.0
    v = cv2.resize(planes[2], (1920, 1080), interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128.0
    cb_minus_cr = u - v
    b_minus_r = 1.772 * u - 1.402 * v
    sat = np.hypot(u, v)
    return y, cb_minus_cr, b_minus_r, sat


def _sample_strips(img: np.ndarray, base_uv: np.ndarray, normal: np.ndarray, half_len: int, step: float = 0.5, along_half: int = 2):
    ds = np.arange(-half_len, half_len + 1.0e-6, step, dtype=np.float32)
    tangent = np.c_[-normal[:, 1], normal[:, 0]].astype(np.float32)
    acc = np.zeros((len(base_uv), len(ds)), dtype=np.float32)
    offsets = range(-along_half, along_half + 1)
    for off in offsets:
        c_uv = base_uv[:, None, :] + off * 1.5 * tangent[:, None, :] + ds[None, :, None] * normal[:, None, :]
        acc += cv2.remap(
            img,
            c_uv[:, :, 0].astype(np.float32),
            c_uv[:, :, 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return ds, acc / len(offsets)


def _ransac_smooth_offsets(
    param_t: np.ndarray,
    offsets: np.ndarray,
    *,
    max_inlier_px: float = 3.0,
    min_inliers: int = 6,
    min_span: float = 110.0,
    deg: int = 1,
    max_slope: float = 0.16,
) -> np.ndarray:
    n = len(offsets)
    if n < min_inliers or np.ptp(param_t) < min_span:
        return np.zeros(n, dtype=bool)
    t_lo, t_hi = float(param_t.min()), float(param_t.max())
    best_inliers = np.zeros(n, dtype=bool)
    rng = np.random.default_rng(42)
    k_s = deg + 1
    idx_all = np.arange(n)
    n_trials = min(90, max(25, n * (n - 1) // 2))
    for _ in range(n_trials):
        sub = rng.choice(idx_all, size=k_s, replace=False)
        if np.ptp(param_t[sub]) < max(30.0, 0.25 * min_span):
            continue
        coef = np.polyfit(param_t[sub], offsets[sub], deg)
        if deg == 1 and abs(coef[0]) > max_slope:
            continue
        if deg == 2 and (
            abs(coef[0]) > 1.5e-4
            or max(abs(2.0 * coef[0] * t_lo + coef[1]), abs(2.0 * coef[0] * t_hi + coef[1])) > max_slope
        ):
            continue
        inl = np.abs(offsets - np.polyval(coef, param_t)) <= max_inlier_px
        if inl.sum() > best_inliers.sum():
            best_inliers = inl
    if best_inliers.sum() < min_inliers or np.ptp(param_t[best_inliers]) < min_span:
        return np.zeros(n, dtype=bool)
    coef = np.polyfit(param_t[best_inliers], offsets[best_inliers], deg)
    if deg == 1 and abs(coef[0]) > max_slope:
        return np.zeros(n, dtype=bool)
    if deg == 2 and max(abs(2.0 * coef[0] * t_lo + coef[1]), abs(2.0 * coef[0] * t_hi + coef[1])) > max_slope:
        return np.zeros(n, dtype=bool)
    refined = np.abs(offsets - np.polyval(coef, param_t)) <= max_inlier_px
    if refined.sum() < min_inliers or np.ptp(param_t[refined]) < min_span:
        return np.zeros(n, dtype=bool)
    return refined


def _thin_stations(uv: np.ndarray, spacing_px: float = 13.0) -> np.ndarray:
    if not len(uv):
        return np.empty(0, dtype=int)
    keep = [0]
    for m in range(1, len(uv)):
        if (uv[m, 0] - uv[keep[-1], 0]) ** 2 + (uv[m, 1] - uv[keep[-1], 1]) ** 2 >= spacing_px * spacing_px:
            keep.append(m)
    return np.asarray(keep, dtype=int)


def detect_near_board_top_frame(
    f,
    cam,
    frame_idx: int,
    pose_i: tuple,
    feats: tuple,
    boxes: list,
    hud: list,
    wall_s: np.ndarray,
    wall_xyz: np.ndarray,
    wall_tan: np.ndarray,
    wall_face: np.ndarray,
):
    """Detect exterior/near-side board.top (blue cap rail -> white ice inner top edge)."""
    cam_c, rot, fx, fy = pose_i
    if cam_c[2] <= wall_xyz[0, 2] + 0.002:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    offset = wall_xyz - cam_c
    loc = offset @ rot.T
    near_vis = (
        (loc[:, 2] > 0.01)
        & (np.abs(loc[:, 0]) * fx < 1350.0 * loc[:, 2])
        & (np.abs(loc[:, 1]) * fy < 920.0 * loc[:, 2])
        & (np.sum(-offset[:, :2] * wall_face, axis=1) <= 0.002)
    )
    ids = np.flatnonzero(near_vis)
    if len(ids) < 8:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    q = cam.project(f.core, np.full(len(ids), frame_idx), wall_xyz[ids], jac=True)
    ok_p = (
        (q["status"] == 0)
        & (q["uv"][:, 0] >= 16)
        & (q["uv"][:, 0] < 1904)
        & (q["uv"][:, 1] >= 16)
        & (q["uv"][:, 1] < 1064)
    )
    if ok_p.sum() < 8:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    ids, uv, j = ids[ok_p], q["uv"][ok_p], q["jacobian_xyz"][ok_p]
    v_tan = np.einsum("nij,nj->ni", j, wall_tan[ids])
    norm_v = np.linalg.norm(v_tan, axis=1)
    face3 = np.c_[wall_face[ids], np.zeros(len(ids))]
    v_ice = np.einsum("nij,nj->ni", j, face3)
    normal = v_tan[:, ::-1] * np.array([-1.0, 1.0]) / np.maximum(1.0e-9, norm_v[:, None])
    normal[np.sum(normal * v_ice, axis=1) < 0] *= -1.0

    keep_idx = _thin_stations(uv, 14.0)
    ids, uv, normal = ids[keep_idx], uv[keep_idx], normal[keep_idx]
    all_excl = boxes + hud
    # Fast broad-phase occlusion cull before strip sampling (stations > 105 px inside an occluder cannot reach ice)
    unblocked = ~footprint(uv, np.full((len(uv), 2), -80.0), boxes) if boxes else np.ones(len(uv), dtype=bool)
    ids, uv, normal = ids[unblocked], uv[unblocked], normal[unblocked]
    if len(uv) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    y_img, _, b_r, sat = feats
    ds, y_strip = _sample_strips(y_img, uv, normal, half_len=96, step=1.0, along_half=1)
    _, br_strip = _sample_strips(b_r, uv, normal, half_len=96, step=1.0, along_half=1)
    _, sat_strip = _sample_strips(sat, uv, normal, half_len=96, step=1.0, along_half=1)

    grad_y = np.gradient(y_strip, axis=1)
    raw_ds, raw_uv, raw_norm, raw_s, raw_param = [], [], [], [], []
    for r_i in range(len(uv)):
        gy = grad_y[r_i]
        pks = np.flatnonzero((gy[12:-14] >= gy[11:-15]) & (gy[12:-14] >= gy[13:-13]) & (gy[12:-14] >= 2.2)) + 12
        best = None
        for pk in pks:
            cap_slice = slice(max(0, pk - 12), max(1, pk - 2))
            ice_slice = slice(min(len(ds) - 1, pk + 3), min(len(ds), pk + 17))
            y_cap = float(np.median(y_strip[r_i, cap_slice]))
            y_ice = float(np.median(y_strip[r_i, ice_slice]))
            br_cap = float(np.max(br_strip[r_i, max(0, pk - 11) : pk + 2]))
            br_ice = float(np.median(br_strip[r_i, ice_slice]))
            sat_ice = float(np.median(sat_strip[r_i, ice_slice]))
            contrast = y_ice - y_cap
            blue_ok = (br_cap >= 10.0 and br_cap - br_ice >= 8.0) or (
                contrast >= 22.0 and br_cap >= 3.8 and br_cap - br_ice >= 2.8 and y_cap <= 142.0
            )
            if not (contrast >= 18.0 and y_ice >= 145.0 and y_cap <= 162.0 and blue_ok and sat_ice <= 22.0):
                continue
            level = 0.5 * (y_cap + y_ice)
            win = np.arange(max(1, pk - 5), min(len(ds) - 1, pk + 5))
            cr = win[(y_strip[r_i, win] <= level) & (y_strip[r_i, win + 1] > level)]
            if not len(cr):
                continue
            k0 = cr[np.argmin(np.abs(cr - pk))]
            frac = (level - y_strip[r_i, k0]) / max(1.0e-3, y_strip[r_i, k0 + 1] - y_strip[r_i, k0])
            d_val = float(ds[k0] + frac * 1.0)
            pt_uv = uv[r_i] + d_val * normal[r_i]
            if not (8 <= pt_uv[0] < 1912 and 8 <= pt_uv[1] < 1072):
                continue
            score = abs(d_val) / 28.0 - 0.04 * contrast - 0.03 * br_cap
            if best is None or score < best[0]:
                best = (score, d_val, pt_uv)
        if best is not None:
            raw_ds.append(best[1])
            raw_uv.append(best[2])
            raw_norm.append(normal[r_i])
            raw_s.append(wall_s[ids[r_i]])
            raw_param.append(float(uv[r_i, 1] if abs(normal[r_i, 0]) > abs(normal[r_i, 1]) else uv[r_i, 0]))
    if len(raw_ds) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    cand_ds, cand_uv, cand_norm, cand_s, cand_param = map(
        np.asarray, (raw_ds, raw_uv, raw_norm, raw_s, raw_param)
    )
    free = ~footprint(cand_uv, np.full((len(cand_uv), 2), 14.0), all_excl)
    cand_ds, cand_uv, cand_norm, cand_s, cand_param = (
        cand_ds[free],
        cand_uv[free],
        cand_norm[free],
        cand_s[free],
        cand_param[free],
    )
    if len(cand_ds) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    span_p = float(np.ptp(cand_param))
    deg_r = 2 if span_p >= 175.0 else 1
    inl = _ransac_smooth_offsets(cand_param, cand_ds, max_inlier_px=3.2, min_inliers=6, min_span=75.0, deg=deg_r)
    return cand_uv[inl], cand_norm[inl], cand_s[inl]


def _far_board_bottom_ceiling(f, cam, frame_idx: int, pose_i: tuple, bbot_xyz: np.ndarray) -> np.ndarray:
    cam_c, rot, fx, fy = pose_i
    loc = (bbot_xyz - cam_c) @ rot.T
    vis = (loc[:, 2] > 0.02) & (np.abs(loc[:, 0]) * fx < 1400.0 * loc[:, 2]) & (np.abs(loc[:, 1]) * fy < 950.0 * loc[:, 2])
    ceil_v = np.zeros(1920, dtype=np.float32)
    if not vis.any():
        return ceil_v
    q = cam.project(f.core, np.full(int(vis.sum()), frame_idx), bbot_xyz[vis])
    uv = q["uv"][q["status"] == 0]
    uv = uv[(uv[:, 0] >= -50) & (uv[:, 0] <= 1970) & (uv[:, 1] >= 0) & (uv[:, 1] < 950)]
    if len(uv) < 4:
        return ceil_v
    order = np.argsort(uv[:, 0])
    u_s, v_s = uv[order, 0], uv[order, 1]
    bins = np.linspace(max(0.0, float(u_s.min())), min(1919.0, float(u_s.max())), 32)
    bu, bv = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (u_s >= b0) & (u_s <= b1)
        if m.any():
            bu.append(0.5 * (b0 + b1))
            bv.append(float(np.min(v_s[m])))
    if len(bu) >= 2:
        ceil_v = np.interp(np.arange(1920), bu, bv, left=bv[0], right=bv[-1]).astype(np.float32) + 8.0
    return ceil_v


def detect_ice_stripe_frame(
    f,
    cam,
    frame_idx: int,
    pose_i: tuple,
    feats: tuple,
    ceil_v: np.ndarray,
    boxes: list,
    hud: list,
    line_spec: dict,
    metres: float,
    *,
    dpan_px: float = 0.0,
    dtilt_px: float = 0.0,
):
    """Detect width centerline of red goal line, wide blue/red line, or near-field lane edge."""
    cam_c, rot, fx, fy = pose_i
    s_grid, xyz, tangent = line_spec["s"], line_spec["xyz"], line_spec["tan"]
    width_m, color_mode, search_px = line_spec["width_m"], line_spec["color_mode"], line_spec["search_px"]
    max_depth = line_spec["max_depth"]

    loc = (xyz - cam_c) @ rot.T
    vis = (
        (loc[:, 2] > 0.01)
        & (loc[:, 2] * metres <= max_depth)
        & (np.abs(loc[:, 0]) * fx < 1300.0 * loc[:, 2])
        & (np.abs(loc[:, 1]) * fy < 880.0 * loc[:, 2])
    )
    ids = np.flatnonzero(vis)
    if len(ids) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    q = cam.project(f.core, np.full(len(ids), frame_idx), xyz[ids], jac=True)
    ok_p = (
        (q["status"] == 0)
        & (q["uv"][:, 0] >= 18)
        & (q["uv"][:, 0] < 1902)
        & (q["uv"][:, 1] >= 18)
        & (q["uv"][:, 1] < 1062)
    )
    if ok_p.sum() < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    ids, uv, j = ids[ok_p], q["uv"][ok_p], q["jacobian_xyz"][ok_p]
    v_tan = np.einsum("nij,nj->ni", j, tangent[ids])
    norm_v = np.linalg.norm(v_tan, axis=1)
    normal = v_tan[:, ::-1] * np.array([-1.0, 1.0]) / np.maximum(1.0e-9, norm_v[:, None])
    normal[normal[:, 1] < 0] *= -1.0

    t3 = tangent[ids] / np.maximum(1.0e-12, np.linalg.norm(tangent[ids], axis=1, keepdims=True))
    perp3 = np.c_[-t3[:, 1], t3[:, 0], np.zeros(len(ids))] * (width_m / metres)
    w_pred = np.abs(np.sum(np.einsum("nij,nj->ni", j, perp3) * normal, axis=1))
    min_w_px = 3.4 if width_m >= 0.20 else 1.85
    ok_w = w_pred >= min_w_px
    if ok_w.sum() < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    ids, uv, normal, w_pred = ids[ok_w], uv[ok_w], normal[ok_w], w_pred[ok_w]

    keep_idx = _thin_stations(uv, 15.0)
    ids, uv, normal, w_pred = ids[keep_idx], uv[keep_idx], normal[keep_idx], w_pred[keep_idx]
    if len(uv) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    blur_n = 0.55 * np.abs(dpan_px * normal[:, 0] + dtilt_px * normal[:, 1])
    w_eff = np.hypot(w_pred, blur_n)
    chord_vec = uv[-1] - uv[0]
    chord_len = float(np.linalg.norm(chord_vec))
    chord_dir = chord_vec / chord_len if chord_len > 1.0e-6 else np.array([1.0, 0.0])

    y_img, cb_cr, _, _ = feats
    ds, y_strip = _sample_strips(y_img, uv, normal, half_len=search_px, step=1.0, along_half=2)
    _, cc_strip = _sample_strips(cb_cr, uv, normal, half_len=search_px, step=1.0, along_half=2)
    lum_all = cv2.GaussianBlur(y_strip, (5, 1), 0.85)

    all_excl = boxes + hud
    cand_ds, cand_uv, cand_norm, cand_s, cand_param, cand_pad = [], [], [], [], [], []
    for r_i in range(len(uv)):
        wp = float(np.clip(w_pred[r_i], 2.0, 65.0))
        we = float(np.clip(w_eff[r_i], 2.0, 65.0))
        half_sh = int(round(np.clip(0.92 * we, 6.0, 28.0)))
        lum = lum_all[r_i]
        cc = cc_strip[r_i]
        lo_k = half_sh + 2
        hi_k = len(ds) - half_sh - 2
        if hi_k <= lo_k + 3:
            continue
        idx_k = np.arange(lo_k, hi_k)
        sh_l = 0.5 * (lum[idx_k - half_sh] + lum[idx_k - max(2, half_sh - 2)])
        sh_r = 0.5 * (lum[idx_k + half_sh] + lum[idx_k + max(2, half_sh - 2)])

        if color_mode == "red":
            red_sig = -lum - 3.0 * cc
            sh_rl = 0.5 * (red_sig[idx_k - half_sh] + red_sig[idx_k - max(2, half_sh - 2)])
            sh_rr = 0.5 * (red_sig[idx_k + half_sh] + red_sig[idx_k + max(2, half_sh - 2)])
            dip_arr = red_sig[idx_k] - np.maximum(sh_rl, sh_rr)
            min_dip = 2.1
        else:
            dip_arr = np.minimum(sh_l, sh_r) - lum[idx_k]
            min_dip = 3.2 if color_mode == "blue" else (1.45 if we > 9.0 else 1.8)

        pks = np.flatnonzero(
            (dip_arr[1:-1] >= dip_arr[:-2]) & (dip_arr[1:-1] >= dip_arr[2:]) & (dip_arr[1:-1] >= min_dip)
        ) + 1
        best = None
        max_disp = min(float(search_px), max(36.0, 15.0 * we) if width_m < 0.20 else float(search_px))
        for pk_rel in pks:
            k_c = idx_k[pk_rel]
            if abs(float(ds[k_c])) > max_disp:
                continue
            pt_try = uv[r_i] + ds[k_c] * normal[r_i]
            if not (10 <= pt_try[0] < 1910 and 10 <= pt_try[1] < 1070):
                continue
            if pt_try[1] < ceil_v[int(round(pt_try[0]))]:
                continue
            yl, yr, yc = float(sh_l[pk_rel]), float(sh_r[pk_rel]), float(lum[k_c])
            ccl, ccr = float(cc[k_c - half_sh]), float(cc[k_c + half_sh])
            ccc = float(np.mean(cc[max(0, k_c - 1) : min(len(cc), k_c + 2)]))

            if color_mode == "blue":
                if min(yl, yr) < 138.0 or (yl - yc) < 2.5 or (yr - yc) < 2.5:
                    continue
                if ccc - max(ccl, ccr) < 0.45:
                    continue
                prof_neg = lum
                lev_l, lev_r = 0.5 * (yc + yl), 0.5 * (yc + yr)
            elif color_mode == "red":
                if max(yl, yr) < 140.0 or min(yl, yr) < 108.0 or max(yl, yr) - yc < 1.5:
                    continue
                if not (-5.5 <= ccc <= 1.6) or ccc > 0.5 * (ccl + ccr) - 0.18:
                    continue
                prof_neg = -red_sig
                lev_l = -0.5 * (float(red_sig[k_c]) + float(sh_rl[pk_rel]))
                lev_r = -0.5 * (float(red_sig[k_c]) + float(sh_rr[pk_rel]))
            else:
                sh_thr = 1.40 if we > 9.0 else 1.8
                if min(yl, yr) < 138.0 or (yl - yc) < sh_thr or (yr - yc) < sh_thr or abs(ccc) > 2.35:
                    continue
                out_sh = int(round(np.clip(1.75 * we, 8.0, 38.0)))
                if k_c - out_sh < 0 or k_c + out_sh >= len(lum):
                    continue
                if min(float(lum[k_c - out_sh]), float(lum[k_c + out_sh])) - yc < (1.60 if we > 9.0 else 2.0):
                    continue
                prof_neg = lum
                lev_l, lev_r = 0.5 * (yc + yl), 0.5 * (yc + yr)

            e_l = e_r = None
            for step_i in range(1, half_sh + 4):
                if k_c - step_i >= 0 and prof_neg[k_c - step_i] >= lev_l > prof_neg[k_c - step_i + 1]:
                    f_l = (lev_l - prof_neg[k_c - step_i + 1]) / max(
                        1.0e-3, prof_neg[k_c - step_i] - prof_neg[k_c - step_i + 1]
                    )
                    e_l = ds[k_c - step_i + 1] - f_l * 1.0
                    break
            for step_i in range(1, half_sh + 4):
                if k_c + step_i < len(ds) and prof_neg[k_c + step_i] >= lev_r > prof_neg[k_c + step_i - 1]:
                    f_r = (lev_r - prof_neg[k_c + step_i - 1]) / max(
                        1.0e-3, prof_neg[k_c + step_i] - prof_neg[k_c + step_i - 1]
                    )
                    e_r = ds[k_c + step_i - 1] + f_r * 1.0
                    break
            if e_l is None or e_r is None:
                continue
            meas_w = float(e_r - e_l)
            max_w = max(9.5, min(28.0, 1.75 * we + 3.0)) if color_mode == "lane" else max(8.5, 1.70 * we + 3.5)
            if not (max(1.5, 0.40 * wp) <= meas_w <= max_w):
                continue
            d_center = 0.5 * (e_l + e_r)
            pt_uv = uv[r_i] + d_center * normal[r_i]
            if not (10 <= pt_uv[0] < 1910 and 10 <= pt_uv[1] < 1070):
                continue
            if pt_uv[1] < ceil_v[int(round(pt_uv[0]))]:
                continue
            pad = max(11.0, 0.5 * meas_w + 5.0)
            dip_amp = float(dip_arr[pk_rel])
            score = abs(d_center) / 55.0 - 0.22 * dip_amp + 0.15 * abs(meas_w - we) / max(2.0, we)
            if best is None or score < best[0]:
                best = (score, d_center, pt_uv, pad)
        if best is not None:
            cand_ds.append(best[1])
            cand_uv.append(best[2])
            cand_norm.append(normal[r_i])
            cand_s.append(s_grid[ids[r_i]])
            cand_param.append(float(np.dot(uv[r_i] - uv[0], chord_dir)))
            cand_pad.append(best[3])
    if len(cand_ds) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    cand_ds, cand_uv, cand_norm, cand_s, cand_param, cand_pad = map(
        np.asarray, (cand_ds, cand_uv, cand_norm, cand_s, cand_param, cand_pad)
    )
    free = ~footprint(cand_uv, np.c_[cand_pad, cand_pad], all_excl)
    cand_ds, cand_uv, cand_norm, cand_s, cand_param = (
        cand_ds[free],
        cand_uv[free],
        cand_norm[free],
        cand_s[free],
        cand_param[free],
    )
    if len(cand_ds) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    min_sp = 95.0 if color_mode == "lane" else 130.0
    inl = _ransac_smooth_offsets(cand_param, cand_ds, max_inlier_px=2.6, min_inliers=6, min_span=min_sp, deg=1)
    return cand_uv[inl], cand_norm[inl], cand_s[inl]


def _build_ad_horizontal_specs(f, materials: dict, wall_xyz: np.ndarray, wall_face: np.ndarray):
    """Build vertical panel-border specs and non-panel 2D polygon NCC templates for advertisements."""
    def _face_at(xy_pt: np.ndarray) -> np.ndarray:
        j = int(np.argmin(np.sum((wall_xyz[:, :2] - xy_pt[:2]) ** 2, axis=1)))
        return wall_face[j]

    panel_labels: set[str] = set()
    panel_specs = []
    s_panel = np.linspace(0.10, 0.90, 14)
    for pid, (pkey, p) in enumerate(f.paths.items()):
        if p["layer"] != "advertisement":
            continue
        if pkey.endswith("left_vertical") or pkey.endswith("right_vertical"):
            top_key = pkey.replace("left_vertical", "top_edge").replace("right_vertical", "top_edge")
            if top_key not in f.paths:
                continue
            lb = p["label"]
            panel_labels.add(lb)
            xyz, tan = f.at(pkey, s_panel)
            center_xyz = f.at(top_key, np.array([0.5]))[0][0]
            panel_specs.append(
                dict(
                    pid=pid,
                    label=lb,
                    family=quality.family(materials, lb, "advertisement"),
                    s=s_panel,
                    xyz=xyz,
                    tan=tan,
                    center_xyz=center_xyz,
                    face=_face_at(center_xyz),
                )
            )

    by_label: dict[str, dict] = {}
    for pid, (pkey, p) in enumerate(f.paths.items()):
        if p["layer"] != "advertisement" or p["kind"] != 8 or p["label"] in panel_labels:
            continue
        lb = p["label"]
        xy = np.asarray(p["vertices"], dtype=float)
        if len(xy) < 4 or np.linalg.norm(xy[0] - xy[-1]) >= 1.0e-4:
            continue
        poly = cv2.approxPolyDP(xy.astype(np.float32), 0.00004, True)[:, 0].astype(float)
        if len(poly) < 3:
            continue
        xyz = np.asarray(f.core.board_points(f.board, poly[:, 0], poly[:, 1]))
        rec = by_label.setdefault(lb, dict(polys_xyz=[], anchors_h=[], anchors_v=[]))
        rec["polys_xyz"].append(xyz)
        knots = np.asarray(p["knots"], dtype=float)
        dxy = np.diff(xy, axis=0)
        seg_len = np.hypot(dxy[:, 0], dxy[:, 1])
        dk = np.diff(knots)
        vert_segs = np.flatnonzero((seg_len > 1.0e-5) & (np.abs(dxy[:, 1]) > 1.8 * np.abs(dxy[:, 0])) & (dk > 1.0e-8))
        horiz_segs = np.flatnonzero((seg_len > 1.0e-5) & (np.abs(dxy[:, 0]) > 1.8 * np.abs(dxy[:, 1])) & (dk > 1.0e-8))
        step_v = max(1, len(vert_segs) // 4) if len(vert_segs) else 1
        step_h = max(1, len(horiz_segs) // 4) if len(horiz_segs) else 1
        for j in vert_segs[::step_v][:4]:
            st = float(0.5 * (knots[j] + knots[j + 1]))
            if st == 0.5:
                st = 0.5 + 1.0e-7
            pt3, tan3 = f.at(pkey, np.array([st]))
            rec["anchors_h"].append((pid, st, pt3[0], tan3[0]))
        for j in horiz_segs[::step_h][:4]:
            st = float(0.5 * (knots[j] + knots[j + 1]))
            if st == 0.5:
                st = 0.5 + 1.0e-7
            pt3, tan3 = f.at(pkey, np.array([st]))
            rec["anchors_v"].append((pid, st, pt3[0], tan3[0]))

    ncc_specs = []
    for lb, rec in by_label.items():
        if not rec["polys_xyz"] or len(rec["anchors_h"]) < 2:
            continue
        offsets = np.r_[0, np.cumsum([len(x) for x in rec["polys_xyz"]])]
        all_xyz = np.vstack(rec["polys_xyz"])
        anc_h = rec["anchors_h"]
        anc_v = rec["anchors_v"]
        anc_sel_1d = anc_h[:: max(1, len(anc_h) // 8)][:8]
        anc_sel_h = anc_h[:: max(1, len(anc_h) // 48)][:48]
        anc_sel_v = anc_v[:: max(1, len(anc_v) // 48)][:48] if anc_v else []
        anc_2d = [(a[0], a[1], a[2], a[3], 0) for a in anc_sel_h] + [(a[0], a[1], a[2], a[3], 1) for a in anc_sel_v]
        c_xyz = all_xyz.mean(axis=0)
        z_span = float(all_xyz[:, 2].max() - all_xyz[:, 2].min())
        ncc_specs.append(
            dict(
                label=lb,
                family=quality.family(materials, lb, "advertisement"),
                xyz=all_xyz,
                polys_xyz=rec["polys_xyz"],
                offsets=offsets,
                center_xyz=c_xyz,
                z_span=z_span,
                face=_face_at(c_xyz),
                anc_pids=np.array([a[0] for a in anc_sel_1d], dtype=int),
                anc_s=np.array([a[1] for a in anc_sel_1d], dtype=float),
                anc_xyz=np.vstack([a[2] for a in anc_sel_1d]),
                anc_tan=np.vstack([a[3] for a in anc_sel_1d]),
                anc2d_pids=np.array([a[0] for a in anc_2d], dtype=int),
                anc2d_s=np.array([a[1] for a in anc_2d], dtype=float),
                anc2d_xyz=np.vstack([a[2] for a in anc_2d]),
                anc2d_tan=np.vstack([a[3] for a in anc_2d]),
                anc2d_axis=np.array([a[4] for a in anc_2d], dtype=int),
            )
        )
    return panel_specs, ncc_specs


def detect_blurred_panel_vertical_frame(f, cam, frame_idx: int, feats: tuple, boxes: list, hud: list, pspec: dict):
    """Detect 50%-plateau step midpoint of a rectangular colored ad panel border under horizontal pan blur."""
    q = cam.project(f.core, np.full(len(pspec["s"]), frame_idx), pspec["xyz"], jac=True)
    q_c = cam.project(f.core, np.array([frame_idx]), pspec["center_xyz"][None, :])
    ok = (
        (q["status"] == 0)
        & (q["uv"][:, 0] >= 24)
        & (q["uv"][:, 0] < 1896)
        & (q["uv"][:, 1] >= 24)
        & (q["uv"][:, 1] < 1056)
    )
    if ok.sum() < 6 or q_c["status"][0] != 0:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    uv, j, tan_ok, s_ok = q["uv"][ok], q["jacobian_xyz"][ok], pspec["tan"][ok], pspec["s"][ok]
    if np.ptp(uv[:, 1]) < 36.0:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    free = ~footprint(uv, np.full((len(uv), 2), 14.0), boxes + hud)
    if free.sum() < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    uv, j, tan_ok, s_ok = uv[free], j[free], tan_ok[free], s_ok[free]
    vt = np.einsum("nij,nj->ni", j, tan_ok)
    nrm = vt[:, ::-1] * np.array([-1.0, 1.0]) / np.maximum(1.0e-9, np.linalg.norm(vt, axis=1, keepdims=True))
    if abs(float(nrm[:, 0].mean())) < 0.75:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    if np.dot(nrm.mean(axis=0), q_c["uv"][0] - uv.mean(axis=0)) < 0:
        nrm = -nrm

    y_img, _, _, sat_img = feats
    ds = np.arange(-56, 57, 1.0, dtype=np.float32)
    c_uv = uv[:, None, :] + ds[None, :, None] * nrm[:, None, :]
    ys_raw = cv2.remap(
        y_img, c_uv[:, :, 0].astype(np.float32), c_uv[:, :, 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    ss_raw = cv2.remap(
        sat_img, c_uv[:, :, 0].astype(np.float32), c_uv[:, :, 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    ys = cv2.GaussianBlur(ys_raw.mean(axis=0)[None, :], (15, 1), 3.5)[0]
    ss = cv2.GaussianBlur(ss_raw.mean(axis=0)[None, :], (15, 1), 3.5)[0]
    ink = -ys + 1.8 * ss
    grad = np.gradient(ink)
    pk = int(np.argmax(grad[10:-10])) + 10
    if grad[pk] < 0.85:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    left_sl = slice(0, max(6, pk - 8))
    right_sl = slice(min(len(ds) - 6, pk + 8), len(ds))
    w_y, p_y = float(np.percentile(ys[left_sl], 85)), float(np.percentile(ys[right_sl], 20))
    w_s, p_s = float(np.percentile(ss[left_sl], 20)), float(np.percentile(ss[right_sl], 80))
    if not (w_y >= 142.0 and w_s <= 18.0 and ((w_y - p_y >= 22.0) or (p_s - w_s >= 12.0))):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    w_ink = float(np.percentile(ink[left_sl], 20))
    p_ink = float(np.percentile(ink[right_sl], 80))
    lev = 0.5 * (w_ink + p_ink)
    cr = np.flatnonzero((ink[:-1] <= lev) & (ink[1:] > lev))
    if not len(cr):
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    k0 = int(cr[np.argmin(np.abs(cr - pk))])
    d_val = float(ds[k0] + (lev - ink[k0]) / max(1.0e-3, ink[k0 + 1] - ink[k0]))
    if abs(d_val) > 46.0:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    out_uv = uv + d_val * nrm
    in_b = (out_uv[:, 0] >= 12) & (out_uv[:, 0] < 1908) & (out_uv[:, 1] >= 12) & (out_uv[:, 1] < 1068)
    return out_uv[in_b], nrm[in_b], s_ok[in_b]


def _masked_ncc_2d_map(syn_sub: np.ndarray, obs_tile: np.ndarray, vm: np.ndarray) -> np.ndarray | None:
    """Exact masked zero-mean 2D NCC grid over all template shifts via OpenCV SIMD correlation."""
    w_f = vm.astype(np.float32)
    n_valid = float(w_f.sum())
    if n_valid < 200.0:
        return None
    o_mean = float((obs_tile * w_f).sum() / n_valid)
    o_zero = (obs_tile - o_mean) * w_f
    o_norm = float(np.linalg.norm(o_zero))
    if o_norm < 1.0e-3:
        return None
    num = cv2.matchTemplate(syn_sub, o_zero, cv2.TM_CCORR)
    sum_t = cv2.matchTemplate(syn_sub, w_f, cv2.TM_CCORR)
    sum_t2 = cv2.matchTemplate(syn_sub * syn_sub, w_f, cv2.TM_CCORR)
    var_t = np.maximum(0.0, sum_t2 - (sum_t * sum_t) / n_valid)
    den = o_norm * np.sqrt(var_t)
    ncc_map = np.where(den > 1.0e-2 * np.sqrt(n_valid), num / np.maximum(den, 1.0e-9), -1.0)
    return ncc_map[::-1, ::-1]


def _detect_closeup_ad_subtiles_2d(
    f,
    cam,
    frame_idx: int,
    dpan_px: float,
    feats: tuple,
    excl_mask: np.ndarray,
    boxes: list,
    hud: list,
    tspec: dict,
    vis_polys: list[np.ndarray],
    u0_vis: float,
    u1_vis: float,
    v0_vis: float,
    v1_vis: float,
):
    """2D (dx, dy) sub-tile correlation for large/telephoto board prints partially occluded by skaters."""
    w_vis, h_vis = u1_vis - u0_vis, v1_vis - v0_vis
    y_img, cb_cr, b_r, sat_img = feats

    if h_vis >= 110.0 and boxes:
        u_cb = (b_r - 1.402 * cb_cr) / 0.370
        hud_mask = np.zeros((1080, 1920), dtype=bool)
        for x0, y0, x1, y1 in hud:
            hud_mask[max(0, int(y0) - 8) : min(1080, int(y1) + 8), max(0, int(x0) - 8) : min(1920, int(x1) + 8)] = True
        box_mask = np.zeros((1080, 1920), dtype=bool)
        for x0, y0, x1, y1 in boxes:
            box_mask[max(0, int(y0) - 8) : min(1080, int(y1) + 8), max(0, int(x0) - 8) : min(1920, int(x1) + 8)] = True
        fg_sil = (y_img < 144.0) | (np.abs(u_cb) > 10.5)
        fg_dil = cv2.dilate(fg_sil.astype(np.uint8), np.ones((23, 23), np.uint8)) > 0
        eff_excl = hud_mask | (box_mask & fg_dil)
    else:
        eff_excl = excl_mask

    max_dx, max_dy = 28, 22
    rx0 = max(2, int(np.floor(u0_vis)) - max_dx - 6)
    rx1 = min(1918, int(np.ceil(u1_vis)) + max_dx + 6)
    ry0 = max(2, int(np.floor(v0_vis)) - max_dy - 6)
    ry1 = min(1078, int(np.ceil(v1_vis)) + max_dy + 6)
    roi_h, roi_w = ry1 - ry0, rx1 - rx0
    if roi_w < 2 * max_dx + 44 or roi_h < 2 * max_dy + 32:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    valid_roi = ~eff_excl[ry0:ry1, rx0:rx1]
    if valid_roi.sum() < 400:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    y_roi = y_img[ry0:ry1, rx0:rx1]
    s_roi = sat_img[ry0:ry1, rx0:rx1]
    y_board = float(np.percentile(y_roi[valid_roi], 88))
    s_board = float(np.percentile(s_roi[valid_roi], 18))
    if y_board < 140.0:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    if y_board < 165.0 and eff_excl is not excl_mask:
        valid_roi = ~excl_mask[ry0:ry1, rx0:rx1]
        if valid_roi.sum() < 400:
            return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
        eff_excl = excl_mask

    syn = np.zeros((roi_h, roi_w), dtype=np.uint8)
    tmp = np.zeros_like(syn)
    for uvp in vis_polys:
        tmp.fill(0)
        cv2.fillPoly(tmp, [np.rint(uvp - [rx0, ry0]).astype(np.int32)], 1)
        syn ^= tmp
    blur_kx = int(np.clip(round(max(5.0, 0.55 * dpan_px)), 5, 19)) | 1
    syn_f = cv2.GaussianBlur(syn.astype(np.float32), (blur_kx, 7), 1.5)
    obs_ink = (np.maximum(0.0, y_board - y_roi) + 1.6 * np.maximum(0.0, s_roi - s_board)).astype(np.float32)

    qa = cam.project(f.core, np.full(len(tspec["anc2d_s"]), frame_idx), tspec["anc2d_xyz"], jac=True)
    ok_a = qa["status"] == 0
    if not ok_a.any():
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    uv_a, j_a = qa["uv"], qa["jacobian_xyz"]
    vt_a = np.einsum("nij,nj->ni", j_a, tspec["anc2d_tan"])
    nrm_a = vt_a[:, ::-1] * np.array([-1.0, 1.0]) / np.maximum(1.0e-9, np.linalg.norm(vt_a, axis=1, keepdims=True))
    ax_a = tspec["anc2d_axis"]

    n_tiles = max(1, int(round(w_vis / 250.0)))
    edges_u = np.linspace(u0_vis, u1_vis, n_tiles + 1)
    dys = np.arange(-max_dy, max_dy + 1)
    dxs = np.arange(-max_dx, max_dx + 1)
    yg, xg = np.meshgrid(dys, dxs, indexing="ij")

    out_pids, out_uvs, out_nrms, out_sts = [], [], [], []
    for t_i in range(n_tiles):
        tu0, tu1 = float(edges_u[t_i]), float(edges_u[t_i + 1])
        cx0 = max(max_dx, int(np.floor(tu0)) - rx0)
        cx1 = min(roi_w - max_dx, int(np.ceil(tu1)) - rx0)
        cy0, cy1 = max_dy, roi_h - max_dy
        if cx1 - cx0 < 40 or cy1 - cy0 < 30:
            continue
        vm = valid_roi[cy0:cy1, cx0:cx1]
        if float(vm.mean()) < 0.42 or vm.sum() < 500:
            continue
        if float((syn_f[cy0:cy1, cx0:cx1][vm] > 0.25).sum()) < 100:
            continue
        if float(np.percentile(obs_ink[cy0:cy1, cx0:cx1][vm], 92)) < 14.0:
            continue
        syn_sub = syn_f[cy0 - max_dy : cy1 + max_dy, cx0 - max_dx : cx1 + max_dx]
        ncc_map = _masked_ncc_2d_map(syn_sub, obs_ink[cy0:cy1, cx0:cx1], vm)
        if ncc_map is None:
            continue
        iy, ix = np.unravel_index(int(np.argmax(ncc_map)), ncc_map.shape)
        pk = float(ncc_map[iy, ix])
        if pk < 0.58 or iy == 0 or iy == ncc_map.shape[0] - 1 or ix == 0 or ix == ncc_map.shape[1] - 1:
            continue
        far = np.hypot(xg - dxs[ix], yg - dys[iy]) >= 16.0
        sec = float(ncc_map[far].max()) if far.any() else -1.0
        if pk - sec < 0.08:
            continue

        sub_dx, sub_dy = float(dxs[ix]), float(dys[iy])
        nl_x, nc_x, nr_x = ncc_map[iy, ix - 1], ncc_map[iy, ix], ncc_map[iy, ix + 1]
        den_x = 2.0 * (nl_x - 2.0 * nc_x + nr_x)
        if abs(den_x) > 1.0e-6:
            sub_dx += float(np.clip((nl_x - nr_x) / den_x, -0.5, 0.5))
        nl_y, nc_y, nr_y = ncc_map[iy - 1, ix], ncc_map[iy, ix], ncc_map[iy + 1, ix]
        den_y = 2.0 * (nl_y - 2.0 * nc_y + nr_y)
        if abs(den_y) > 1.0e-6:
            sub_dy += float(np.clip((nl_y - nr_y) / den_y, -0.5, 0.5))

        in_tile = (
            ok_a
            & (uv_a[:, 0] >= tu0 - 4.0)
            & (uv_a[:, 0] <= tu1 + 4.0)
            & (((ax_a == 0) & (np.abs(nrm_a[:, 0]) >= 0.68)) | ((ax_a == 1) & (np.abs(nrm_a[:, 1]) >= 0.68)))
        )
        for ai in np.flatnonzero(in_tile):
            uv_sh = uv_a[ai] + np.array([sub_dx, sub_dy])
            ui, vi = int(round(uv_sh[0])), int(round(uv_sh[1]))
            if 12 <= ui < 1908 and 12 <= vi < 1068 and not eff_excl[vi, ui]:
                out_pids.append(int(tspec["anc2d_pids"][ai]))
                out_uvs.append(uv_sh)
                out_nrms.append(nrm_a[ai])
                out_sts.append(float(tspec["anc2d_s"][ai]))

    if not out_pids:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    return (
        np.asarray(out_pids, dtype=int),
        np.asarray(out_uvs, dtype=float),
        np.asarray(out_nrms, dtype=float),
        np.asarray(out_sts, dtype=float),
    )


def detect_blurred_ad_ncc_frame(
    f,
    cam,
    frame_idx: int,
    dpan_px: float,
    feats: tuple,
    excl_mask: np.ndarray,
    boxes: list,
    hud: list,
    tspec: dict,
    *,
    cam_c: np.ndarray | None = None,
):
    """Detect shift of a non-panel crest/word advertisement via 2D sub-tile NCC (close-up) or 1D blur NCC."""
    if "polys_xyz" in tspec and dpan_px <= 18.0:
        vis_polys = []
        for xyz_p in tspec["polys_xyz"]:
            qp = cam.project(f.core, np.full(len(xyz_p), frame_idx), xyz_p)
            if (qp["status"] == 0).all():
                uvp = qp["uv"]
                if uvp[:, 0].max() >= 24 and uvp[:, 0].min() <= 1896 and uvp[:, 1].max() >= 24 and uvp[:, 1].min() <= 1056:
                    vis_polys.append(uvp)
        if vis_polys:
            uv_vis = np.vstack(vis_polys)
            u0_v = max(12.0, float(uv_vis[:, 0].min()))
            u1_v = min(1908.0, float(uv_vis[:, 0].max()))
            v0_v = max(12.0, float(uv_vis[:, 1].min()))
            v1_v = min(1068.0, float(uv_vis[:, 1].max()))
            if (v1_v - v0_v) >= 85.0 and (u1_v - u0_v) >= 160.0:
                return _detect_closeup_ad_subtiles_2d(
                    f, cam, frame_idx, dpan_px, feats, excl_mask, boxes, hud, tspec, vis_polys, u0_v, u1_v, v0_v, v1_v
                )

    q = cam.project(f.core, np.full(len(tspec["xyz"]), frame_idx), tspec["xyz"])
    if (q["status"] != 0).any():
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    uv = q["uv"]
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0)
    w_box, h_box = float(u1 - u0), float(v1 - v0)
    if w_box < 26.0 or h_box < 20.0 or v0 < 12.0 or v1 > 1068.0 or u1 < 40.0 or u0 > 1880.0:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    blur_w = int(np.clip(round(0.65 * dpan_px), 3, 41))
    if blur_w % 2 == 0:
        blur_w += 1
    max_shift = int(np.clip(round(max(22.0, 0.32 * w_box + 0.8 * dpan_px)), 20, 48))
    x_lo = max(2, int(np.floor(u0)) - max_shift - blur_w // 2 - 8)
    x_hi = min(1918, int(np.ceil(u1)) + max_shift + blur_w // 2 + 8)
    y_lo = max(2, int(np.floor(v0)) - 3)
    y_hi = min(1078, int(np.ceil(v1)) + 4)
    roi_h, roi_w = y_hi - y_lo, x_hi - x_lo
    if roi_w < 2 * max_shift + 24 or roi_h < 18:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    valid_roi = ~excl_mask[y_lo:y_hi, x_lo:x_hi]
    bx0, bx1 = max(0, int(u0) - x_lo), min(roi_w, int(u1) - x_lo)
    if bx1 - bx0 < 18 or float(valid_roi[:, bx0:bx1].mean()) < 0.48:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    syn = np.zeros((roi_h, roi_w), dtype=np.uint8)
    tmp_poly = np.zeros_like(syn)
    for a_i, b_i in zip(tspec["offsets"][:-1], tspec["offsets"][1:]):
        tmp_poly.fill(0)
        cv2.fillPoly(tmp_poly, [np.rint(uv[a_i:b_i] - [x_lo, y_lo]).astype(np.int32)], 1)
        syn ^= tmp_poly
    syn_f = cv2.blur(syn.astype(np.float32), (blur_w, 1))

    y_img, _, _, sat_img = feats
    y_roi = y_img[y_lo:y_hi, x_lo:x_hi]
    s_roi = sat_img[y_lo:y_hi, x_lo:x_hi]
    v_y = y_roi[valid_roi]
    v_s = s_roi[valid_roi]
    if len(v_y) < 140:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    y_board = float(np.percentile(v_y, 90))
    s_board = float(np.percentile(v_s, 18))
    if y_board < 135.0:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    obs_ink = np.maximum(0.0, y_board - y_roi) + 1.6 * np.maximum(0.0, s_roi - s_board)
    if float(np.percentile(obs_ink[valid_roi], 92)) < 20.0:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    inner_lo, inner_hi = max_shift, roi_w - max_shift
    val_c = valid_roi[:, inner_lo:inner_hi]
    if val_c.sum() < 140:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    o_vec = obs_ink[:, inner_lo:inner_hi][val_c]
    o_zero = o_vec - o_vec.mean()
    o_norm = float(np.linalg.norm(o_zero))
    if o_norm < 1.0e-3:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    shifts = np.arange(-max_shift, max_shift + 1)
    nccs = np.full(len(shifts), -1.0, dtype=float)
    for s_i, dx in enumerate(shifts):
        t_c = syn_f[:, inner_lo - dx : inner_hi - dx][val_c]
        if float(t_c.max()) < 0.15:
            continue
        t_zero = t_c - t_c.mean()
        t_norm = float(np.linalg.norm(t_zero))
        if t_norm > 1.0e-3:
            nccs[s_i] = float(np.dot(o_zero, t_zero) / (o_norm * t_norm))

    best_i = int(np.argmax(nccs))
    peak_ncc = float(nccs[best_i])
    cos_view = 1.0
    if cam_c is not None and "center_xyz" in tspec and "face" in tspec:
        v_xy = cam_c[:2] - tspec["center_xyz"][:2]
        cos_view = float(np.dot(v_xy, tspec["face"])) / max(1.0e-6, float(np.linalg.norm(v_xy)))
    compact_or_grazing = (w_box < 130.0) or (cos_view < 0.55)
    min_ncc_1d = 0.66 if compact_or_grazing else 0.56
    min_gap_1d = 0.14 if compact_or_grazing else 0.10
    if peak_ncc < min_ncc_1d or best_i == 0 or best_i == len(shifts) - 1:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    far_mask = np.abs(shifts - shifts[best_i]) >= min(max_shift - 2, max(14, int(0.30 * w_box)))
    second_ncc = float(nccs[far_mask].max()) if far_mask.any() else -1.0
    if peak_ncc - second_ncc < min_gap_1d:
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    n_l, n_c, n_r = nccs[best_i - 1], nccs[best_i], nccs[best_i + 1]
    denom = 2.0 * (n_l - 2.0 * n_c + n_r)
    sub_dx = float(shifts[best_i]) + (float((n_l - n_r) / denom) if abs(denom) > 1.0e-6 else 0.0)

    qa = cam.project(f.core, np.full(len(tspec["anc_s"]), frame_idx), tspec["anc_xyz"], jac=True)
    ok_a = (qa["status"] == 0)
    if not ok_a.any():
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    uv_a, j_a = qa["uv"][ok_a], qa["jacobian_xyz"][ok_a]
    pids_a, s_a, tan_a = tspec["anc_pids"][ok_a], tspec["anc_s"][ok_a], tspec["anc_tan"][ok_a]
    vt_a = np.einsum("nij,nj->ni", j_a, tan_a)
    nrm_a = vt_a[:, ::-1] * np.array([-1.0, 1.0]) / np.maximum(1.0e-9, np.linalg.norm(vt_a, axis=1, keepdims=True))
    keep_a = np.abs(nrm_a[:, 0]) >= 0.72
    if not keep_a.any():
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    uv_out = uv_a[keep_a] + np.c_[np.full(int(keep_a.sum()), sub_dx), np.zeros(int(keep_a.sum()))]
    nrm_out, pids_out, s_out = nrm_a[keep_a], pids_a[keep_a], s_a[keep_a]
    free_a = (
        (uv_out[:, 0] >= 12)
        & (uv_out[:, 0] < 1908)
        & (uv_out[:, 1] >= 12)
        & (uv_out[:, 1] < 1068)
        & (~footprint(uv_out, np.full((len(uv_out), 2), 10.0), boxes + hud))
    )
    return pids_out[free_a], uv_out[free_a], nrm_out[free_a], s_out[free_a]


def supplement_shot_packet(w: dict, k: str, f, cam, out_packet_path: Path) -> dict:
    """Build or reuse an augmented final_data packet in out_packet_path without modifying w['out']."""
    cv2.setNumThreads(1)
    orig_path = w["out"] / f"{k}_final_data.npz"
    orig_sha = digest(orig_path)
    if out_packet_path.exists():
        z_cached = replay.arrays(out_packet_path)
        if (
            str(z_cached.get("base_packet_sha256", "")) == orig_sha
            and str(z_cached.get("source_sha256", "")) == w["source_sha256"]
            and str(z_cached.get("field_sha256", "")) == w["field"]
            and int(z_cached.get("supplement_version", 0)) == SUPPLEMENT_VERSION
        ):
            return dict(shot=k, added=int(z_cached.get("supplement_added", 0)), reused=True)

    a = replay.arrays(orig_path)
    n_orig = len(a["frame"])
    n_frames = len(cam.pts)
    metres = float(w["metres"])
    pkeys = list(f.paths.keys())
    pvals = list(f.paths.values())
    labels = [p["label"] for p in pvals]
    groups_map = np.unique(labels, return_inverse=True)[1]

    wall_pid = labels.index("board.top")
    wall_key = pkeys[wall_pid]
    wall_fam = quality.family(w["materials"], "board.top", pvals[wall_pid]["layer"])
    wall_s = np.linspace(0.0, f.period, 3600, endpoint=False)
    wall_xyz, wall_tan = f.at(wall_key, wall_s)
    wall_face = inward(wall_xyz[:, :2], wall_tan[:, :2])

    bbot_key = pkeys[labels.index("board.bottom")]
    bbot_xyz, _ = f.at(bbot_key, np.linspace(0.0, f.period, 720, endpoint=False))

    wide_cfg = w["spec"].get("wide_lines", {})
    houses = list(rings(f))
    patch_boxes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    patch_file = w["job"].parent / "ptz_ice_patches.json"
    if patch_file.is_file():
        pspec = read(patch_file)
        if pspec.get("field_sha256") == w["field"]:
            for pt in pspec.get("patches", ()):
                patch_boxes.setdefault(pt["line"], []).append(
                    (np.asarray(pt["xy_min_m"], float) / metres, np.asarray(pt["xy_max_m"], float) / metres)
                )

    # Group coincident 3D ice segments (e.g. shared divider edges between adjacent curling sheets)
    ice_segs = []
    for pid, (pkey, p) in enumerate(f.paths.items()):
        if p["layer"] == "ice" and p["kind"] == 0:
            end_pts = f.at(pkey, np.array([0.0, 1.0]))[0]
            ice_segs.append((pid, pkey, p, end_pts))

    twin_map: dict[int, list[int]] = {}
    seen_canonical: set[int] = set()
    for idx_a, (pid_a, _, _, ep_a) in enumerate(ice_segs):
        if any(pid_a in twin_map[c] for c in seen_canonical):
            continue
        twins = [pid_a]
        for pid_b, _, _, ep_b in ice_segs[idx_a + 1 :]:
            same_dir = np.allclose(ep_a, ep_b, atol=1.0e-3 / metres)
            opp_dir = np.allclose(ep_a, ep_b[::-1], atol=1.0e-3 / metres)
            if same_dir or opp_dir:
                twins.append(pid_b)
        seen_canonical.add(pid_a)
        for t_id in twins:
            twin_map[t_id] = twins

    line_specs = []
    s_line = np.linspace(0.005, 0.995, 640)
    for pid, pkey, p, _ in ice_segs:
        if pid not in seen_canonical:
            continue
        lb = p["label"]
        fam = quality.family(w["materials"], lb, "ice")
        xyz, tan = f.at(pkey, s_line)
        s_use = s_line
        if "goal_line" in lb:
            valid_st = np.ones(len(s_line), dtype=bool)
            pad_r = 0.05 / metres
            for _, h_centre, h_radii in houses:
                d_h = np.linalg.norm(xyz[:, :2] - h_centre, axis=1)
                in_band = ((d_h >= h_radii[0] - pad_r) & (d_h <= h_radii[1] + pad_r)) | (
                    (d_h >= h_radii[2] - pad_r) & (d_h <= h_radii[3] + pad_r)
                )
                valid_st &= ~in_band
            line_specs.append(
                dict(
                    pid=pid,
                    twins=twin_map[pid],
                    family=fam,
                    s=s_use[valid_st],
                    xyz=xyz[valid_st],
                    tan=tan[valid_st],
                    width_m=0.05,
                    color_mode="red",
                    search_px=120,
                    max_depth=40.0,
                    min_existing=8,
                )
            )
        elif lb in wide_cfg:
            line_specs.append(
                dict(
                    pid=pid,
                    twins=twin_map[pid],
                    family=fam,
                    s=s_use,
                    xyz=xyz,
                    tan=tan,
                    width_m=0.30,
                    color_mode=wide_cfg[lb],
                    search_px=135,
                    max_depth=55.0,
                    min_existing=8,
                )
            )
        elif lb.startswith("ice.lane") and ":edge" in lb:
            valid_st = np.ones(len(s_line), dtype=bool)
            pad_r = 0.045 / metres
            for _, h_centre, h_radii in houses:
                d_h = np.linalg.norm(xyz[:, :2] - h_centre, axis=1)
                in_band = ((d_h >= h_radii[0] - pad_r) & (d_h <= h_radii[1] + pad_r)) | (
                    (d_h >= h_radii[2] - pad_r) & (d_h <= h_radii[3] + pad_r)
                )
                valid_st &= ~in_band
            for t_id in twin_map[pid]:
                for lo_xy, hi_xy in patch_boxes.get(labels[t_id], ()):
                    valid_st &= ~((xyz[:, 0] >= lo_xy[0]) & (xyz[:, 0] <= hi_xy[0]) & (xyz[:, 1] >= lo_xy[1]) & (xyz[:, 1] <= hi_xy[1]))
            if valid_st.sum() >= 16:
                line_specs.append(
                    dict(
                        pid=pid,
                        twins=twin_map[pid],
                        family=fam,
                        s=s_line[valid_st],
                        xyz=xyz[valid_st],
                        tan=tan[valid_st],
                        width_m=0.04,
                        color_mode="lane",
                        search_px=78,
                        max_depth=24.0,
                        min_existing=6,
                    )
                )

    panel_specs, ncc_specs = _build_ad_horizontal_specs(f, w["materials"], wall_xyz[::6], wall_face[::6])
    label_to_pids: dict[str, np.ndarray] = {}
    for lb_u in {ps["label"] for ps in panel_specs} | {ns["label"] for ns in ncc_specs}:
        label_to_pids[lb_u] = np.array([ix for ix, pv_i in enumerate(pvals) if pv_i["label"].split(":")[0] == lb_u], dtype=int)

    pose = cam.pose(f.core, cam.time)
    # Count existing observations per (frame, pid) and build fast frame lookup
    frame_order = np.argsort(a["frame"], kind="mergesort")
    f_counts = np.bincount(a["frame"], minlength=n_frames)
    f_cuts = np.r_[0, np.cumsum(f_counts)]

    # Broad-phase 3D visibility pre-check to skip frames needing zero supplemental checks
    need_near = np.zeros(n_frames, dtype=bool)
    need_lines: list[list[dict]] = [[] for _ in range(n_frames)]
    need_panels: list[list[dict]] = [[] for _ in range(n_frames)]
    need_nccs: list[list[dict]] = [[] for _ in range(n_frames)]
    for i in range(n_frames):
        if pose["status"][i] != 0:
            continue
        cam_c, rot, fx, fy = pose["centre"][i], pose["rotation"][i], float(pose["fx"][i]), float(pose["fy"][i])
        rows_i = frame_order[f_cuts[i] : f_cuts[i + 1]]
        pids_i = a["path"][rows_i]
        horiz_rows_i = rows_i[(np.abs(a["normal"][rows_i, 0]) >= 0.55) | a["fixed"][rows_i]] if len(rows_i) else np.empty(0, int)
        horiz_pids_i = a["path"][horiz_rows_i] if len(horiz_rows_i) else np.empty(0, int)
        if cam_c[2] > wall_xyz[0, 2] + 0.002:
            off = wall_xyz[::18] - cam_c
            loc = off @ rot.T
            nv = (
                (loc[:, 2] > 0.01)
                & (np.abs(loc[:, 0]) * fx < 1350.0 * loc[:, 2])
                & (np.abs(loc[:, 1]) * fy < 920.0 * loc[:, 2])
                & (np.sum(-off[:, :2] * wall_face[::18], axis=1) <= 0.002)
            )
            if nv.sum() >= 3:
                need_near[i] = True
        for ls in line_specs:
            if int(np.isin(pids_i, ls["twins"]).sum()) >= ls["min_existing"]:
                continue
            loc = (ls["xyz"][::16] - cam_c) @ rot.T
            lv = (
                (loc[:, 2] > 0.01)
                & (loc[:, 2] * metres <= ls["max_depth"])
                & (np.abs(loc[:, 0]) * fx < 1300.0 * loc[:, 2])
                & (np.abs(loc[:, 1]) * fy < 880.0 * loc[:, 2])
            )
            if lv.sum() >= 2:
                need_lines[i].append(ls)
        for ps in panel_specs:
            if int((horiz_pids_i == ps["pid"]).sum()) >= 4:
                continue
            if float(np.dot(cam_c[:2] - ps["center_xyz"][:2], ps["face"])) <= 0.05:
                continue
            loc = (ps["xyz"][[0, -1]] - cam_c) @ rot.T
            if (loc[:, 2] > 0.02).all() and (np.abs(loc[:, 0]) * fx < 1100.0 * loc[:, 2]).all():
                if abs(loc[0, 1] - loc[1, 1]) * fy >= 36.0 * loc[:, 2].mean():
                    need_panels[i].append(ps)
        for ns in ncc_specs:
            if float(np.dot(cam_c[:2] - ns["center_xyz"][:2], ns["face"])) <= 0.05:
                continue
            loc_a = (ns["anc2d_xyz"] - cam_c) @ rot.T
            vis_a = (loc_a[:, 2] > 0.02) & (np.abs(loc_a[:, 0]) * fx < 1200.0 * loc_a[:, 2]) & (np.abs(loc_a[:, 1]) * fy < 780.0 * loc_a[:, 2])
            if int(vis_a.sum()) < 2:
                continue
            z_min_a = float(np.min(loc_a[vis_a, 2]))
            is_closeup = (ns["z_span"] * fy / max(z_min_a, 1.0e-3)) >= 85.0
            n_h_ex = int(np.isin(horiz_pids_i, label_to_pids[ns["label"]]).sum())
            if is_closeup:
                vert_rows_i = rows_i[(np.abs(a["normal"][rows_i, 1]) >= 0.55) | a["fixed"][rows_i]] if len(rows_i) else np.empty(0, int)
                vert_pids_i = a["path"][vert_rows_i] if len(vert_rows_i) else np.empty(0, int)
                n_v_ex = int(np.isin(vert_pids_i, label_to_pids[ns["label"]]).sum())
                if n_h_ex >= 8 and n_v_ex >= 6:
                    continue
            elif n_h_ex >= 4:
                continue
            need_nccs[i].append(ns)

    has_any = (
        need_near
        | np.array([bool(x) for x in need_lines], dtype=bool)
        | np.array([bool(x) for x in need_panels], dtype=bool)
        | np.array([bool(x) for x in need_nccs], dtype=bool)
    )
    active_frames = np.flatnonzero(has_any)
    new_frames, new_pids, new_uvs, new_norms, new_sts, new_fams = [], [], [], [], [], []

    if len(active_frames):
        boxes_all, _ = occluders(w, cam.pts)
        active_set = set(map(int, active_frames))
        for i, planes, _ in frames(w, cam.pts):
            if i not in active_set:
                continue
            pose_i = (pose["centre"][i], pose["rotation"][i], float(pose["fx"][i]), float(pose["fy"][i]))
            feats = _planes_features(planes)
            rows_i = frame_order[f_cuts[i] : f_cuts[i + 1]]
            frame_guard_uv = [a["uv"][rows_i]] if len(rows_i) else []

            def _append_dedup(pid_val, fam_val, uv_d, n_d, s_d):
                if not len(uv_d):
                    return
                if frame_guard_uv:
                    ex_uv = np.vstack(frame_guard_uv)
                    d2 = np.sum((uv_d[:, None, :] - ex_uv[None, :, :]) ** 2, axis=2).min(axis=1)
                    keep_new = d2 >= 64.0
                    uv_d, n_d, s_d = uv_d[keep_new], n_d[keep_new], s_d[keep_new]
                if not len(uv_d):
                    return
                frame_guard_uv.append(uv_d)
                new_frames.append(np.full(len(uv_d), i, dtype=a["frame"].dtype))
                new_pids.append(np.full(len(uv_d), pid_val, dtype=a["path"].dtype))
                new_uvs.append(uv_d)
                new_norms.append(n_d)
                new_sts.append(s_d)
                new_fams.append(np.full(len(uv_d), fam_val, dtype=a["family"].dtype))

            i_prev, i_next = max(0, i - 1), min(n_frames - 1, i + 1)
            step_scale = 1.0 / max(1, i_next - i_prev)
            dpan_signed = float(pose["pan"][i_next] - pose["pan"][i_prev]) * step_scale * float(pose["fx"][i])
            dtilt_signed = float(pose["tilt"][i_next] - pose["tilt"][i_prev]) * step_scale * float(pose["fy"][i])
            dpan_px = abs(dpan_signed)

            if need_near[i]:
                uv_d, n_d, s_d = detect_near_board_top_frame(
                    f, cam, i, pose_i, feats, boxes_all[i], w["hud"], wall_s, wall_xyz, wall_tan, wall_face
                )
                _append_dedup(wall_pid, wall_fam, uv_d, n_d, s_d)

            if need_lines[i]:
                ceil_v = _far_board_bottom_ceiling(f, cam, i, pose_i, bbot_xyz)
                for ls in need_lines[i]:
                    uv_d, n_d, s_d = detect_ice_stripe_frame(
                        f,
                        cam,
                        i,
                        pose_i,
                        feats,
                        ceil_v,
                        boxes_all[i],
                        w["hud"],
                        ls,
                        metres,
                        dpan_px=dpan_signed,
                        dtilt_px=dtilt_signed,
                    )
                    _append_dedup(ls["pid"], ls["family"], uv_d, n_d, s_d)

            if need_panels[i]:
                for ps in need_panels[i]:
                    uv_d, n_d, s_d = detect_blurred_panel_vertical_frame(
                        f, cam, i, feats, boxes_all[i], w["hud"], ps
                    )
                    _append_dedup(ps["pid"], ps["family"], uv_d, n_d, s_d)

            if need_nccs[i]:
                excl_mask = np.zeros((1080, 1920), dtype=bool)
                for x0, y0, x1, y1 in (boxes_all[i] + w["hud"]):
                    excl_mask[max(0, int(y0) - 8) : min(1080, int(y1) + 8), max(0, int(x0) - 8) : min(1920, int(x1) + 8)] = True
                for ns in need_nccs[i]:
                    pids_d, uv_d, n_d, s_d = detect_blurred_ad_ncc_frame(
                        f, cam, i, dpan_px, feats, excl_mask, boxes_all[i], w["hud"], ns, cam_c=pose_i[0]
                    )
                    for pid_u in np.unique(pids_d):
                        m_u = pids_d == pid_u
                        _append_dedup(int(pid_u), ns["family"], uv_d[m_u], n_d[m_u], s_d[m_u])

    if new_frames:
        add_f = np.concatenate(new_frames)
        add_p = np.concatenate(new_pids)
        add_uv = np.vstack(new_uvs)
        add_n = np.vstack(new_norms)
        add_s = np.concatenate(new_sts)
        add_s = np.where(add_s == 0.5, 0.5 + 1.0e-7, add_s)
        add_fam = np.concatenate(new_fams)
        m_add = len(add_f)
        require(m_add < PROFILE_RANGE, "supplement profile index overflow")
        is_kind8 = np.array([pvals[int(p)]["kind"] == 8 for p in add_p], dtype=bool)
        add_rad = np.where(is_kind8, 0.08, np.inf)

        # Per-(frame, path) bounded weight matching support_weights (~sqrt(min(1, 12/count)))
        fp_key = add_f.astype(np.int64) * (len(labels) + 2) + add_p
        _, inv_fp, cnt_fp = np.unique(fp_key, return_inverse=True, return_counts=True)
        add_w = np.sqrt(np.minimum(1.0, 12.0 / cnt_fp[inv_fp]))

        out = dict(a)
        out["frame"] = np.r_[a["frame"], add_f]
        out["path"] = np.r_[a["path"], add_p]
        out["uv"] = np.vstack([a["uv"], add_uv])
        out["normal"] = np.vstack([a["normal"], add_n])
        out["station"] = np.r_[a["station"], add_s]
        out["family"] = np.r_[a["family"], add_fam]
        out["group"] = np.r_[a["group"], groups_map[add_p]]
        out["weight"] = np.r_[a["weight"], add_w]
        out["keep"] = np.r_[a["keep"], np.ones(m_add, dtype=bool)]
        out["fixed"] = np.r_[a["fixed"], np.zeros(m_add, dtype=bool)]
        out["pts"] = np.r_[a["pts"], cam.pts[add_f]]
        out["crossing"] = np.r_[a["crossing"], np.full(m_add, -1, dtype=a["crossing"].dtype)]
        out["radius"] = np.r_[a["radius"], add_rad]
        out["profile_index"] = np.r_[
            a["profile_index"], -SUPPLEMENT_BASE - np.arange(m_add, dtype=a["profile_index"].dtype)
        ]
        if "parent" in a and len(a["parent"]) == n_orig:
            out["parent"] = np.r_[a["parent"], np.full(m_add, -1, dtype=a["parent"].dtype)]
        for opt_bool in ("ring_ambiguous", "patch_ambiguous", "broad_panel", "trim_inferred"):
            if opt_bool in a and len(a[opt_bool]) == n_orig:
                out[opt_bool] = np.r_[a[opt_bool], np.zeros(m_add, dtype=bool)]
        if "depth_bin" in a and len(a["depth_bin"]) == n_orig:
            from .ptz_short_side import depth_bins
            from .ptz_reconstruction import seed_camera

            bins_add = depth_bins(w, f, seed_camera(w, k), add_f, add_p, add_s)
            out["depth_bin"] = np.r_[a["depth_bin"], bins_add]
        out["row"] = np.arange(n_orig + m_add)
    else:
        m_add = 0
        out = dict(a)

    out["base_packet_sha256"] = orig_sha
    out["supplement_added"] = m_add
    out["supplement_version"] = SUPPLEMENT_VERSION
    out_packet_path.parent.mkdir(parents=True, exist_ok=True)
    save_arrays(out_packet_path, **out)
    return dict(shot=k, added=m_add, reused=False)
