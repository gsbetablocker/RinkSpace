"""Iterative quarter-knot PTZ trajectory refinement and shared-mount physical calibration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.sparse.linalg import spsolve

from . import (
    ptz_bundle as bundle,
    ptz_motion_fit as mfit,
    ptz_motion_recovery as mr,
)
from .ptz_local_zoom import station_replay
from .ptz_resection import lens_domain
from ..review import ptz_pixels as pixels, ptz_print_validation as pv, ptz_replay as replay
from ..review.ptz_comparison import replace_camera
from ..review.ptz_conflicts import inward
from ..review.ptz_geometry import house_centers, residuals
from ..review.ptz_inputs import require


def detect_cadence_shocks(n_frames: int, idx: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Detect source-video frame-drop cadence steps from unseeded 1-step background flow."""
    shocks = np.zeros(max(0, n_frames - 1), dtype=bool)
    if n_frames <= 1 or not len(idx):
        return shocks
    dx = pairs[:, 2] - pairs[:, 0]
    dy = pairs[:, 3] - pairs[:, 1]
    med_x, cnt = replay.medians(idx, dx, n_frames - 1)
    med_y, _ = replay.medians(idx, dy, n_frames - 1)
    spd = np.hypot(med_x, med_y)
    valid = (cnt >= 8) & np.isfinite(spd)
    for i in range(n_frames - 1):
        if not valid[i] or spd[i] < 14.0:
            continue
        nb = [spd[j] for j in range(max(0, i - 3), min(n_frames - 1, i + 4)) if j != i and valid[j]]
        if not nb:
            continue
        ref = float(np.median(nb))
        if ref >= 4.0 and spd[i] >= max(1.52 * ref, ref + 9.0):
            shocks[i] = True
    return shocks


def _material_group_label(label: str) -> str:
    """Keep distinct parallel curling lane edges separate while grouping concentric house rings and ad strokes."""
    return label if label.startswith("ice.lane") else label.split(":")[0]


def balanced_material_weights(
    sub_a: dict,
    sub_disp: np.ndarray,
    f,
    n_frames: int,
    *,
    cam=None,
    metres: float = 60.0,
) -> np.ndarray:
    """Equalize material vote per (frame, path-group, normal-axis), preserving near-wall ground parallax leverage."""
    n_obs = len(sub_a["frame"])
    if not n_obs:
        return np.empty(0, dtype=float)
    labels = [_material_group_label(p["label"]) for p in f.paths.values()]
    group_id = np.unique(labels, return_inverse=True)[1][sub_a["path"]]
    has_norm = "normal" in sub_a and len(sub_a["normal"]) == n_obs
    if has_norm:
        axis_id = ((np.abs(sub_a["normal"][:, 0]) >= 0.45) | sub_a["fixed"]).astype(np.int64)
        n_axes = 2
    else:
        axis_id = np.zeros(n_obs, dtype=np.int64)
        n_axes = 1

    near_mult = np.ones(n_obs, dtype=float)
    if cam is not None and "station" in sub_a and hasattr(f, "keys") and hasattr(f, "exact"):
        wall_idx = next((i for i, p in enumerate(f.paths.values()) if p["label"] == "board.top"), None)
        if wall_idx is not None:
            w_xyz, w_tan = f.at(f.keys[wall_idx], np.linspace(0.0, f.period, 360, endpoint=False))
            w_face = inward(w_xyz[:, :2], w_tan[:, :2])
            piv_xy = cam.rig[15:17] * metres
            j_m = int(np.argmin(np.sum((w_xyz[:, :2] * metres - piv_xy) ** 2, axis=1)))
            n_m = w_face[j_m]
            xyz = np.empty((n_obs, 3), dtype=float)
            for pu in np.unique(sub_a["path"]):
                mp = sub_a["path"] == pu
                xyz[mp] = f.exact(f.keys[int(pu)], sub_a["station"][mp]) * metres
            d_vec = xyz[:, :2] - piv_xy[None, :]
            d_in = d_vec @ n_m
            d_xy = np.hypot(d_vec[:, 0], d_vec[:, 1])
            is_near_ice = (xyz[:, 2] < 0.05) & (d_in > 0.5) & (d_in < 4.2) & (d_xy < 24.0)
            near_mult[is_near_ice] = 3.5

    n_groups = int(group_id.max()) + 2
    key = (sub_a["frame"].astype(np.int64) * n_groups + group_id) * n_axes + axis_id
    _, inv_g = np.unique(key, return_inverse=True)
    base_w = np.where(sub_disp, 0.05, 1.0) * (sub_a["weight"] ** 2)
    g_sum = np.bincount(inv_g, base_w)[inv_g]
    g_boost = np.bincount(inv_g, base_w * near_mult)[inv_g] / np.maximum(1.0e-9, g_sum)
    w_row = (base_w / np.maximum(1.0, g_sum)) * g_boost

    fa_key = sub_a["frame"].astype(np.int64) * n_axes + axis_id
    f_sum = np.bincount(fa_key, w_row, minlength=n_frames * n_axes)[fa_key]
    f_near = np.bincount(fa_key, (near_mult > 1.5).astype(float), minlength=n_frames * n_axes)[fa_key] > 0
    f_cap = np.where(f_near, 5.0, 2.5)
    w_row = w_row * np.minimum(1.0, f_cap / np.maximum(1.0, f_sum))
    return np.r_[w_row, w_row[sub_a["fixed"]]]


def knot_support_mask(b_base, live: np.ndarray, *, full_shot: bool = False) -> np.ndarray:
    """Return quarter-knot mask whose entire rolling-shutter cubic support lies inside live."""
    nk = len(b_base.ctrl)
    if full_shot or live.all():
        return np.ones(nk, dtype=bool)
    if not live.any():
        return np.zeros(nk, dtype=bool)
    times = b_base.first + np.arange(nk) * b_base.dt
    gap = 2.0 * b_base.dt + abs(b_base.rig[37]) * 0.5 + 1.0e-9
    inactive_times = b_base.time[~live]
    near_inactive = (
        np.searchsorted(inactive_times, times + gap) > np.searchsorted(inactive_times, times - gap, side="right")
    )
    return ~near_inactive


def _directional_flow_drift(f, cam, n_frames: int, idx: np.ndarray, pairs: np.ndarray, shocks: np.ndarray) -> np.ndarray:
    """Detect multi-exposure coherent signed background flow drift that stays sub-threshold per step."""
    drift_seed = np.zeros(n_frames, dtype=bool)
    if cam is None or f is None or n_frames <= 4 or not len(idx):
        return drift_seed
    err, _, ok, kind = mr.nav.flow_error(f, cam, idx, pairs, classify=True)
    use = ok & (kind != 2)
    if not use.any():
        return drift_seed
    mx, cnt = replay.medians(idx[use], err[use, 0], n_frames - 1)
    my, _ = replay.medians(idx[use], err[use, 1], n_frames - 1)
    valid = (cnt >= 8) & (~shocks) & np.isfinite(mx) & np.isfinite(my)
    vx = np.where(valid, mx, 0.0)
    vy = np.where(valid, my, 0.0)
    v_cnt = valid.astype(float)
    for win_len, thresh in ((4, 2.05), (8, 3.15)):
        if n_frames - 1 < win_len:
            continue
        sx = uniform_filter1d(vx, win_len, mode="constant", origin=-(win_len // 2))[: n_frames - win_len] * win_len
        sy = uniform_filter1d(vy, win_len, mode="constant", origin=-(win_len // 2))[: n_frames - win_len] * win_len
        sc = uniform_filter1d(v_cnt, win_len, mode="constant", origin=-(win_len // 2))[: n_frames - win_len] * win_len
        hit = np.flatnonzero((sc >= win_len - 1) & (np.hypot(sx, sy) >= thresh))
        for st in hit:
            drift_seed[st : st + win_len + 1] = True
    return drift_seed


def _material_discrepancy_stats(n_frames: int, a: dict, z: dict, f, clean: np.ndarray):
    """Compute per-frame P90, worst path-group median |err|, and directional horizontal/vertical support counts."""
    frame_p90 = np.zeros(n_frames, dtype=float)
    group_peak = np.zeros(n_frames, dtype=float)
    horiz_counts = np.full(n_frames, 99, dtype=int)
    vert_bi_counts = np.full(n_frames, 99, dtype=int)
    if not clean.any():
        return frame_p90, group_peak, horiz_counts, vert_bi_counts

    f_cl = a["frame"][clean]
    err_abs = np.abs(z["err"][clean])
    order = np.argsort(f_cl, kind="mergesort")
    f_sorted = f_cl[order]
    e_sorted = err_abs[order]
    cuts = np.flatnonzero(np.r_[True, f_sorted[1:] != f_sorted[:-1], True])
    for lo_i, hi_i in zip(cuts[:-1], cuts[1:]):
        if hi_i - lo_i >= 8:
            frame_p90[int(f_sorted[lo_i])] = float(np.percentile(e_sorted[lo_i:hi_i], 90))

    if f is not None and hasattr(f, "paths") and "normal" in a and "fixed" in a:
        pvals = list(f.paths.values())
        labels = [_material_group_label(p["label"]) for p in pvals]
        is_bi = np.array([p["layer"] in ("ice", "board") for p in pvals], dtype=bool)
        gid_all = np.unique(labels, return_inverse=True)[1][a["path"][clean]]
        n_cl = a["normal"][clean]
        fix_cl = a["fixed"][clean]
        is_h = (np.abs(n_cl[:, 0]) >= 0.45) | fix_cl
        is_v_bi = ((np.abs(n_cl[:, 1]) >= 0.45) | fix_cl) & is_bi[a["path"][clean]]
        horiz_counts = np.bincount(f_cl[is_h], minlength=n_frames)
        vert_bi_counts = np.bincount(f_cl[is_v_bi], minlength=n_frames)

        n_g = int(gid_all.max()) + 2
        b_key = (f_cl.astype(np.int64) * n_g + gid_all) * 2 + is_h.astype(np.int64)
        b_ord = np.argsort(b_key, kind="mergesort")
        bk_s = b_key[b_ord]
        be_s = err_abs[b_ord]
        bf_s = f_cl[b_ord]
        b_cuts = np.flatnonzero(np.r_[True, bk_s[1:] != bk_s[:-1], True])
        for lo_b, hi_b in zip(b_cuts[:-1], b_cuts[1:]):
            if hi_b - lo_b >= 4:
                med_g = float(np.median(be_s[lo_b:hi_b]))
                fi = int(bf_s[lo_b])
                if med_g > group_peak[fi]:
                    group_peak[fi] = med_g
    return frame_p90, group_peak, horiz_counts, vert_bi_counts


def candidate_windows(
    n_frames: int,
    base_metrics: dict,
    cam,
    a: dict,
    z: dict,
    f,
    idx: np.ndarray,
    pairs: np.ndarray,
    shocks: np.ndarray,
) -> list[np.ndarray]:
    """Identify disjoint kinematic, directional-drift, material-offset and blind-pan excursion windows."""
    if n_frames <= 2:
        return []
    fl_raw, cnt = mr.flow_summary(f, cam, idx, pairs)
    ang = base_metrics["angular_px"][:-1]
    no_range = base_metrics["no_range"][:-1] > 0

    is_spot = house_centers(f)
    disputed = np.zeros(len(a["frame"]), dtype=bool)
    for kk in ("ring_ambiguous", "patch_ambiguous"):
        if kk in a:
            disputed |= a[kk]
    clean = a["keep"] & (~is_spot[a["path"]]) & (~disputed)

    seed = np.zeros(n_frames, dtype=bool)
    # 1. Single-step angular / ranged background flow failure (cnt >= 6 covers tight close-ups)
    eff_1 = np.where(np.isfinite(ang), ang, np.where(~no_range, fl_raw, np.nan))
    bad_1 = (cnt >= 6) & np.isfinite(eff_1) & (eff_1 >= 1.42)
    seed[:-1] |= bad_1
    seed[1:] |= bad_1

    # 2. Two-step angular flow lag or cadence-step pre/post-ringing
    two_ang = base_metrics["two_angular_px"][:-2]
    non_shock_2 = ~(shocks[:-1] | shocks[1:])
    bad_2 = np.isfinite(two_ang) & ((non_shock_2 & (two_ang >= 2.05)) | (two_ang >= 2.60))
    for off in (0, 1, 2):
        seed[off : n_frames - 2 + off] |= bad_2

    # 3. Ground contact-site local drift
    loc_mm = base_metrics["local_mm"]
    if "local_x" in base_metrics and "local_y" in base_metrics:
        loc_px = np.hypot(base_metrics["local_x"], base_metrics["local_y"])
        bad_loc = np.isfinite(loc_mm) & (loc_mm >= 28.0) & np.isfinite(loc_px) & (loc_px >= 1.15)
    else:
        loc_px = None
        bad_loc = np.isfinite(loc_mm) & (loc_mm >= 28.0)
    seed |= bad_loc

    # 4. Multi-step coherent directional background flow drift
    drift_seed = _directional_flow_drift(f, cam, n_frames, idx, pairs, shocks)
    seed |= drift_seed

    # 5. Direct material alignment discrepancy (e.g. newly observed B2/goal_line/lane1/board.top or drifted ads)
    frame_p90, group_peak, horiz_counts, vert_bi_counts = _material_discrepancy_stats(n_frames, a, z, f, clean)
    mat_seed = (frame_p90 >= 4.25) | (group_peak >= 3.60)
    seed |= mat_seed

    if not seed.any():
        return []

    # Expand across connected lag-and-catchup, fast-pan directional blind zones, or elevated material drift
    clean_counts = np.bincount(a["frame"][clean], minlength=n_frames)
    if len(idx):
        med_dx, cnt_sp = replay.medians(idx, pairs[:, 2] - pairs[:, 0], n_frames - 1)
        med_dy, _ = replay.medians(idx, pairs[:, 3] - pairs[:, 1], n_frames - 1)
        spd_iv = np.where((cnt_sp >= 6) & np.isfinite(med_dx), np.hypot(med_dx, med_dy), 0.0)
        fast_pan = np.zeros(n_frames, dtype=bool)
        fast_pan[:-1] |= spd_iv >= 6.0
        fast_pan[1:] |= spd_iv >= 6.0
    else:
        fast_pan = np.ones(n_frames, dtype=bool)

    excursion = np.zeros(n_frames, dtype=bool)
    ex_1 = (cnt >= 6) & np.isfinite(eff_1) & (eff_1 >= 0.78)
    excursion[:-1] |= ex_1
    excursion[1:] |= ex_1
    ex_2 = np.isfinite(two_ang) & non_shock_2 & (two_ang >= 1.28)
    for off in (0, 1, 2):
        excursion[off : n_frames - 2 + off] |= ex_2
    if loc_px is not None:
        excursion |= np.isfinite(loc_px) & (loc_px >= 0.75)
    excursion |= (
        (clean_counts < 6)
        | (fast_pan & ((horiz_counts < 8) | (vert_bi_counts < 6)))
        | (frame_p90 >= 3.65)
        | (group_peak >= 3.15)
        | drift_seed
    )

    active_core = seed.copy()
    ex_pad = maximum_filter1d(excursion, 9)
    while True:
        nxt = active_core | (maximum_filter1d(active_core, 3) & ex_pad)
        if np.array_equal(nxt, active_core):
            break
        active_core = nxt
    active = maximum_filter1d(active_core, 29)

    windows = []
    for lo, hi in pv.ranges(active, 16):
        if lo <= 12:
            lo = 0
        if hi >= n_frames - 13:
            hi = n_frames - 1
        win = np.zeros(n_frames, dtype=bool)
        win[lo : hi + 1] = True
        windows.append(win)
    return windows


def solve_window_gn(
    w: dict,
    k: str,
    f,
    b_base,
    mag: np.ndarray,
    a: dict,
    z_in: dict,
    tr: dict,
    live: np.ndarray,
    shocks: np.ndarray,
    *,
    full_shot: bool = False,
    flow_gain: float = 26.0,
    mat_gain: float = 0.50,
    iterations: int = 8,
    refresh_stations: bool = True,
) -> np.ndarray:
    """Multi-iteration Gauss-Newton quarter-knot PTZ solver with sliding contour station refresh."""
    n = len(b_base.pts)
    nk = len(b_base.ctrl)
    movable_knots = knot_support_mask(b_base, live, full_shot=full_shot)
    cols = np.flatnonzero(np.repeat(movable_knots, 3))
    if not len(cols):
        return b_base.ctrl.copy()
    keep = np.ones(n, dtype=bool) if full_shot else live.copy()

    idx, pairs = mr.consensus(tr)
    dbl = tr["double"]

    D = mr.nav.difference(nk)
    S_inv = sparse.diags(1.0 / mag.ravel())
    DD = mr.nav.difference(nk - 1) @ D @ S_inv
    pen_dd = np.tile([0.68, 0.68, 1.65], (nk - 2, 1))
    knot_offset = int(round((b_base.time[0] - b_base.first) / b_base.dt))
    for i in np.flatnonzero(shocks):
        lo_m = max(0, knot_offset + 4 * i - 1)
        hi_m = min(nk - 2, knot_offset + 4 * i + 4)
        pen_dd[lo_m:hi_m] *= 0.0005
    W_dd = DD.T @ sparse.diags((pen_dd * (mag[1:-1] ** 2)).ravel()) @ DD

    is_spot = house_centers(f)
    disputed = np.zeros(len(a["frame"]), dtype=bool)
    for kk in ("ring_ambiguous", "patch_ambiguous"):
        if kk in a:
            disputed |= a[kk]
    obs_mask = keep[a["frame"]] & (~is_spot[a["path"]])
    obs_ids = np.flatnonzero(obs_mask)
    sub_a = {
        key: a[key][obs_ids].copy()
        for key in a
        if isinstance(a[key], np.ndarray) and a[key].ndim > 0 and len(a[key]) == len(a["frame"])
    }
    sub_disp = disputed[obs_ids]
    cur_stations = z_in["station"][obs_ids].copy()
    metres_w = float(w.get("metres", 60.0))
    if len(obs_ids):
        sub_a["station"] = cur_stations
        bal_w = balanced_material_weights(sub_a, sub_disp, f, n, cam=b_base, metres=metres_w)
    else:
        bal_w = np.empty(0)

    old_fl, old_raw, _ = mr.nav.shot_flow(w, k, b_base)
    clean_raw = ~pixels.blocked(old_raw[:, :2], [[x - 64, y - 64, r + 64, s + 64] for x, y, r, s in w["hud"]])
    take_raw = (keep[old_fl] | keep[old_fl + 1]) & clean_raw
    old_fl, old_raw = old_fl[take_raw], old_raw[take_raw]

    take_1 = keep[idx] | keep[idx + 1]
    idx_1, pairs_1 = idx[take_1], pairs[take_1]
    cnt_1 = np.bincount(idx_1, minlength=n - 1)

    cam = b_base
    for it in range(iterations):
        if refresh_stations and len(obs_ids) and it in (0, 2, 4, 6):
            r_slide = residuals(f, sub_a, cam, init=cur_stations, guard_print=True)
            if np.isfinite(r_slide["s"]).all():
                cur_stations = r_slide["s"]
                sub_a["station"] = cur_stations
                sub_a["normal"] = r_slide["normal"]
                bal_w = balanced_material_weights(sub_a, sub_disp, f, n, cam=cam, metres=metres_w)

        _, _, ok1, kind1 = mr.nav.flow_error(f, cam, idx_1, pairs_1, classify=True)
        u1 = ok1 & (kind1 != 2)
        H, g = mr.motion_equations(f, cam, cam, mag, idx_1[u1], pairs_1[u1], np.full(n - 1, flow_gain))

        if len(old_fl):
            _, _, okr, kindr = mr.nav.flow_error(f, cam, old_fl, old_raw, classify=True)
            ur = okr & (kindr != 2)
            if ur.any():
                Hr, gr = mr.motion_equations(
                    f,
                    cam,
                    cam,
                    mag,
                    old_fl[ur],
                    old_raw[ur],
                    np.where(cnt_1 >= 12, 0.12 * flow_gain, 0.70 * flow_gain),
                )
                H += Hr
                g += gr

        if len(dbl):
            for parity in (0, 1):
                c2 = replace(cam, time=cam.time[parity::2], pts=cam.pts[parity::2])
                if len(c2.pts) < 2:
                    continue
                grp = dbl[(dbl[:, 0].astype(int) % 2) == parity]
                j2 = grp[:, 0].astype(int) // 2
                valid_j = (j2 >= 0) & (j2 < len(c2.pts) - 1)
                if not valid_j.any():
                    continue
                grp, j2 = grp[valid_j], j2[valid_j]
                orig_f = grp[:, 0].astype(int)
                tk2 = keep[orig_f] | keep[np.minimum(orig_f + 2, n - 1)]
                if not tk2.any():
                    continue
                j2 = j2[tk2]
                p2 = np.c_[grp[tk2, 1:5], np.zeros((int(tk2.sum()), 2)), np.ones(int(tk2.sum()))]
                _, _, ok2, kind2 = mr.nav.flow_error(f, c2, j2, p2, classify=True)
                u2 = ok2 & (kind2 != 2)
                if u2.any():
                    h2, y2 = mr.motion_equations(
                        f, c2, c2, mag, j2[u2], p2[u2], np.full(len(c2.pts) - 1, 0.35 * flow_gain)
                    )
                    H += h2
                    g += y2

        if len(obs_ids):
            st_rep = station_replay(f, sub_a, cam, cur_stations)
            rows_mat = mfit.auto.anchors(f, sub_a, st_rep)
            A_m, r_m, _ = mfit.fit.matrix(cam, cam, f, mag, rows_mat)
            h_scale = 9.0 if it < 2 else (6.0 if it < 5 else 4.5)
            is_disp_eq = np.r_[sub_disp, sub_disp[sub_a["fixed"]]]
            w_huber = 1.0 / np.maximum(1.0, np.abs(r_m) / h_scale)
            w_cauchy = 1.0 / (1.0 + (r_m / 2.4) ** 2)
            w_irls = mat_gain * bal_w * np.where(is_disp_eq, w_cauchy, w_huber)
            H += A_m.T.multiply(w_irls) @ A_m
            g += A_m.T @ (w_irls * r_m)

        H_sys = H + W_dd + sparse.eye(mag.size) * 0.0002
        g_sys = g + W_dd @ (cam.ctrl * mag).ravel() + ((cam.ctrl - b_base.ctrl) * mag).ravel() * 0.00004

        step_sub = spsolve(H_sys[cols][:, cols].tocsc(), -g_sys[cols])
        require(np.isfinite(step_sub).all(), "non-finite Gauss-Newton trajectory step")
        max_s = float(np.max(np.abs(step_sub)))
        alpha_step = min(1.0, 42.0 / max(max_s, 1.0e-9))
        full_step = np.zeros(mag.size)
        full_step[cols] = alpha_step * step_sub
        cam = replace(cam, ctrl=cam.ctrl + full_step.reshape(-1, 3) / mag)
        if max_s * alpha_step < 0.012:
            break
    return cam.ctrl


def _build_bundle_shot_compat(w: dict, k: str, cam):
    """Instantiate BundleShot while safely excluding any archived smallest house-center contours."""
    orig_hc = bundle.house_centers
    bundle.house_centers = lambda ff: np.zeros(len(ff.paths), dtype=bool)
    try:
        b = bundle.BundleShot(w, k, restart=cam)
    finally:
        bundle.house_centers = orig_hc
    exc = orig_hc(b.f)[b.a["path"]]
    if exc.any():
        b.a["excluded_centers"] = exc
        b.a["weight"] = b.a["weight"].copy()
        b.a["weight"][exc] = 0.0
    return b


def calibrate_mount_sweeps(w: dict, f, allowed_shots: set[str], reference_cameras: dict) -> dict:
    """Recalibrate shared mounts with vertical rolling-shutter error or unphysical telephoto-extrapolated lens distortion."""
    by_mount: dict[str, list[str]] = {}
    for k, s in w["shots"].items():
        by_mount.setdefault(s["mount"], []).append(k)

    pkt_root = w.get("packet_dir", w["out"])
    pvals = list(f.paths.values())
    wall_idx = next((i for i, p in enumerate(pvals) if p["label"] == "board.top"), None)
    if wall_idx is not None:
        wall_xyz, wall_tan = f.at(f.keys[wall_idx], np.linspace(0.0, f.period, 720, endpoint=False))
        wall_face = inward(wall_xyz[:, :2], wall_tan[:, :2])
    else:
        wall_xyz = wall_face = None
    recalibrated = {}
    for mount_id, keys in sorted(by_mount.items()):
        if len(keys) < 2 or not set(keys).issubset(allowed_shots):
            continue
        probe_estimates = []
        focal_lo, focal_hi = np.inf, 0.0
        min_k1, max_abs_k2, max_quartic_px = np.inf, 0.0, 0.0
        rig_len = 0
        bvls_clipped = False
        for k in keys:
            cam_ref, _ = reference_cameras[k]
            rig_len = len(cam_ref.rig)
            if rig_len == 43 and abs(abs(float(cam_ref.rig[31])) - 0.11) < 1.0e-3 and abs(abs(float(cam_ref.rig[32])) - 0.09) < 1.0e-3:
                bvls_clipped = True
            a_raw = replay.arrays(pkt_root / f"{k}_final_data.npz")
            st = bundle.sweep_timing(SimpleNamespace(a=a_raw, c=cam_ref, f=f))
            if st is not None:
                probe_estimates.append(st)
            pose = cam_ref.pose(f.core, cam_ref.time)
            fx, fy = pose["fx"], pose["fy"]
            rc2 = (960.0 / fx) ** 2 + (540.0 / fy) ** 2
            focal_lo = min(focal_lo, float(fx.min()))
            focal_hi = max(focal_hi, float(fx.max()))
            min_k1 = min(min_k1, float(np.min(pose["k1"])))
            max_abs_k2 = max(max_abs_k2, float(np.max(np.abs(pose["k2"]))))
            max_quartic_px = max(max_quartic_px, float(np.max(np.abs(pose["k2"]) * (rc2 ** 2) * 1102.0)))

        bad_sweep = bundle.consistent_timing(probe_estimates)
        bad_lens = (rig_len == 43) and (
            bvls_clipped or max_quartic_px > 5.0 or max_abs_k2 > 0.35 or min_k1 > 0.05
        )
        if not bad_sweep and not bad_lens:
            continue

        w_bundle = dict(w, closed=True, verified=True, solution="solution", verify_lens=True)
        g_list = []
        for k in keys:
            cam_ref_k, _ = reference_cameras[k]
            b = _build_bundle_shot_compat(w_bundle, k, cam_ref_k)
            g_list.append(b)

        seed_orig = g_list[0].c.rig.copy()
        seed = seed_orig.copy()
        metres = float(w["metres"])

        focal_grid = np.geomspace(0.92 * focal_lo, 1.08 * focal_hi, 128)
        if bad_lens:
            # Sanitize unphysical quartic mustache polynomial slots while scaling 2nd-order zoom radial basis by (f_ref/2400)^2
            f_ref = float(seed[24])
            k1_scale = max(1.0, (f_ref / 2400.0) ** 2)
            seed[26:28] = [956.0, 532.0]
            seed[28] = -0.0025
            seed[29:37] = 0.0
            seed[39:43] = 0.0
            if seed[37] < 0.008:
                seed[37] = 0.0135
            units = bundle.head_scales(metres).copy()
            units[1:4] = np.array([0.45, 0.45, 0.30]) / metres
            units[6:8] = [10.0, 10.0]
            units[8] = 0.008
            units[9:11] = [0.095 * k1_scale, 0.105 * k1_scale]
            units[13] = min(0.006, max(0.001, (0.018 - abs(seed[37])) * 0.5))
            units[14:17] = [0.03, 0.03, 0.04]
            units[17:21] *= 0.45
            units[21:23] = [3.0, 3.0]
            units[23:25] = [1.0e-4, 1.0e-4]
            units[25] = 0.065 * k1_scale
            units[26] = 1.0e-4
            units[27:29] = [0.002, 0.002]
            param_names = bundle.PARAMS + bundle.HEAD_PARAMS
            prior = np.array([
                12.0, 2.5, 2.5, 2.5, 160.0, 160.0, 120.0, 120.0, 35.0, 8.0, 10.0, 400.0, 400.0, 25.0,
                3.0, 3.0, 3.0, 350.0, 350.0, 350.0, 350.0, 1200.0, 1200.0, 1.0e6, 1.0e6, 10.0, 1.0e6, 1600.0, 1600.0,
            ])
            piv_xy = seed_orig[15:17] * metres
            n_mount = None
            if wall_xyz is not None:
                j_mount = int(np.argmin(np.sum((wall_xyz[:, :2] * metres - piv_xy) ** 2, axis=1)))
                n_mount = wall_face[j_mount]
            for b in g_list:
                nk3 = 3 * len(b.c.ctrl)
                scale_diag = sparse.diags(np.r_[np.full(nk3, 16.0 / 280.0), np.ones(b.L.shape[0] - nk3)])
                b.L = (scale_diag @ b.L).tocsr()
                b.prior = b.L.T @ b.L
                b.prior_gradient = b.L.T @ b.offset
                b.c = replace(b.c, rig=seed.copy())
                b.units = units.copy()
                r_init = residuals(b.f, b.a, b.c)
                b.station, b.normal = r_init["s"], r_init["normal"]
                if n_mount is not None:
                    xyz_b = np.empty((len(b.station), 3), dtype=float)
                    for p_u in np.unique(b.a["path"]):
                        m_p = b.a["path"] == p_u
                        xyz_b[m_p] = b.f.exact(b.f.keys[int(p_u)], b.station[m_p]) * metres
                    d_vec = xyz_b[:, :2] - piv_xy[None, :]
                    d_in = d_vec @ n_mount
                    d_xy = np.hypot(d_vec[:, 0], d_vec[:, 1])
                    near_ice = (xyz_b[:, 2] < 0.05) & (d_in > 0.5) & (d_in < 4.2) & (d_xy < 24.0)
                    if near_ice.any():
                        b.a["weight"] = b.a["weight"].copy()
                        b.a["weight"][near_ice] *= 3.2
            max_iters = 10
        else:
            units = bundle.scales(metres).copy()
            units[13] = min(0.008, (0.018 - abs(seed[37])) * 0.5)
            require(units[13] > 0.0, f"invalid reference readout on {mount_id}")
            param_names = bundle.PARAMS
            prior = np.full(len(units), 600.0)
            prior[13] = 20.0
            for b in g_list:
                b.units = units.copy()
                r_init = residuals(b.f, b.a, b.c)
                b.station, b.normal = r_init["s"], r_init["normal"]
            max_iters = 10

        state = np.zeros(len(units))
        x = [np.zeros(b.motion.shape[1]) for b in g_list]
        rig = seed.copy()
        history = []
        with ThreadPoolExecutor(max_workers=min(len(g_list), 4)) as pool:
            def _eval_all(x_vec, r_vec):
                futs = [pool.submit(b.evaluate, dx, r_vec) for b, dx in zip(g_list, x_vec)]
                return [fu.result() for fu in futs]

            results = _eval_all(x, rig)
            for _ in range(max_iters):
                start = sum(v[0] for v in results) + 0.5 * float(state @ (prior * state))
                parts = [b.linearize(dx, rig, state)[0] for b, dx in zip(g_list, x)]
                dz = bundle.shared_step(parts, state, prior)
                moves = [q["conditional"] @ np.r_[1.0, dz] for q in parts]
                largest = max(float(abs(dv).max()) for dv in moves)
                scale = min(1.0, 20.0 / max(largest, 1.0e-10))
                accepted = False
                cost = start
                while scale >= 1.0 / 64.0 and largest * scale > 0.004:
                    trial = state + scale * dz
                    test_rig = bundle.mount(seed, units * trial)
                    if bad_lens and float(lens_domain(test_rig, focal_grid)[0].min()) < 0.38:
                        scale *= 0.5
                        continue
                    new_x = [v + scale * dv for v, dv in zip(x, moves)]
                    try:
                        vals = _eval_all(new_x, test_rig)
                    except bundle.InvalidProjection:
                        scale *= 0.5
                        continue
                    cost = sum(v[0] for v in vals) + 0.5 * float(trial @ (prior * trial))
                    if cost < start:
                        accepted = True
                        break
                    scale *= 0.5
                history.append(dict(before=float(start), after=float(cost), scale=float(scale if accepted else 0.0)))
                if not accepted:
                    break
                x, state, rig, results = new_x, trial, test_rig, vals
                for b, (_, r) in zip(g_list, vals):
                    b.normal, b.station = r["normal"], r["s"]
                if (start - cost) / max(start, 1.0) < 1.0e-4 or largest * scale < 0.012:
                    break

        min_margin = float(lens_domain(rig, focal_grid)[0].min())
        require(min_margin >= 0.35, f"unsafe lens domain {min_margin:.3f} after mount calibration on {mount_id}")

        after_estimates = []
        shots_out = {}
        for b, dx, (_, r) in zip(g_list, x, results):
            c_new = b.camera(dx, rig)
            st_after = bundle.sweep_timing(SimpleNamespace(a=b.a, c=c_new, f=f))
            if st_after is not None and st_after[1] >= 0.008 ** 2:
                after_estimates.append(float(st_after[0]))
            _, z_orig = reference_cameras[b.k]
            a_pkt = replay.arrays(pkt_root / f"{b.k}_final_data.npz")
            st_new = r["s"][: b.n_current].copy()
            if "excluded_centers" in b.a:
                n_orig_b = min(len(z_orig["station"]), b.n_current)
                exc_orig = b.a["excluded_centers"][:n_orig_b]
                st_new[:n_orig_b][exc_orig] = z_orig["station"][:n_orig_b][exc_orig]
            rep = station_replay(f, a_pkt, c_new, st_new)
            z_new = dict(
                z_orig,
                data_sha256=replay.digest(pkt_root / f"{b.k}_final_data.npz"),
                rig=rig,
                ctrl=c_new.ctrl,
                first=c_new.first,
                dt=c_new.dt,
                **rep,
            )
            shots_out[b.k] = (c_new, z_new)

        before_good = [float(dt) for dt, info_val in probe_estimates if info_val >= 0.008 ** 2]
        if bad_sweep and not bad_lens:
            require(
                after_estimates and abs(np.median(after_estimates)) < 0.35 * abs(np.median(before_good)),
                f"sweep readout calibration did not reduce vertical timing shear on {mount_id}",
            )
        recalibrated[mount_id] = dict(
            mount=mount_id,
            mode="head_and_lens_29p" if bad_lens else "sweep_readout_14p",
            shots=keys,
            readout_before_ms=round(float(seed_orig[37]) * 1000.0, 4),
            readout_after_ms=round(float(rig[37]) * 1000.0, 4),
            sweep_before_ms=[round(v, 3) for v in before_good],
            sweep_after_ms=[round(v, 3) for v in after_estimates],
            lens_margin_min=round(min_margin, 4),
            pivot_after_m=[round(float(v * metres), 4) for v in rig[15:18]],
            physical_change=dict(zip(param_names, (state * units).tolist())),
            history=history,
            rig=rig,
            cameras=shots_out,
        )
        print(
            f"recalibrated {mount_id} ({recalibrated[mount_id]['mode']}): "
            f"readout {seed_orig[37]*1000:.2f} -> {rig[37]*1000:.2f} ms, "
            f"pivot_m={recalibrated[mount_id]['pivot_after_m']}, margin={min_margin:.3f}",
            flush=True,
        )
    return recalibrated
