"""Iterative quarter-knot PTZ trajectory refinement and shared-mount sweep readout calibration."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d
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
from ..review.ptz_geometry import house_centers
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


def balanced_material_weights(sub_a: dict, sub_disp: np.ndarray, f, n_frames: int) -> np.ndarray:
    """Equalize material vote per (frame, path-group) and cap total material budget per exposure."""
    if not len(sub_a["frame"]):
        return np.empty(0, dtype=float)
    labels = [p["label"].split(":")[0] for p in f.paths.values()]
    group_id = np.unique(labels, return_inverse=True)[1][sub_a["path"]]
    key = sub_a["frame"].astype(np.int64) * (int(group_id.max()) + 2) + group_id
    _, inv_g = np.unique(key, return_inverse=True)
    base_w = np.where(sub_disp, 0.05, 1.0) * (sub_a["weight"] ** 2)
    g_sum = np.bincount(inv_g, base_w)[inv_g]
    w_row = base_w / np.maximum(1.0, g_sum)
    f_sum = np.bincount(sub_a["frame"], w_row, minlength=n_frames)[sub_a["frame"]]
    w_row = w_row * np.minimum(1.0, 2.5 / np.maximum(1.0, f_sum))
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
    """Identify disjoint kinematic, cadence-ringing and tracking-lag excursion windows."""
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

    # 3. Ground contact-site local drift (require both metric mm and >=1.15 px image shift to avoid far-grazing noise)
    loc_mm = base_metrics["local_mm"]
    if "local_x" in base_metrics and "local_y" in base_metrics:
        loc_px = np.hypot(base_metrics["local_x"], base_metrics["local_y"])
        bad_loc = np.isfinite(loc_mm) & (loc_mm >= 28.0) & np.isfinite(loc_px) & (loc_px >= 1.15)
    else:
        loc_px = None
        bad_loc = np.isfinite(loc_mm) & (loc_mm >= 28.0)
    seed |= bad_loc

    if not seed.any():
        return []

    severe_seed = np.zeros(n_frames, dtype=bool)
    bad_1_sev = (cnt >= 6) & np.isfinite(eff_1) & (eff_1 >= 1.50)
    severe_seed[:-1] |= bad_1_sev
    severe_seed[1:] |= bad_1_sev
    bad_2_sev = np.isfinite(two_ang) & (two_ang >= 2.45)
    for off in (0, 1, 2):
        severe_seed[off : n_frames - 2 + off] |= bad_2_sev
    if loc_px is not None:
        severe_seed |= np.isfinite(loc_mm) & (loc_mm >= 40.0) & np.isfinite(loc_px) & (loc_px >= 1.50)

    # Expand across the entire connected lag-and-catchup or zero-obs excursion
    clean_counts = np.bincount(a["frame"][clean], minlength=n_frames)
    excursion = np.zeros(n_frames, dtype=bool)
    ex_1 = (cnt >= 6) & np.isfinite(eff_1) & (eff_1 >= 0.75)
    excursion[:-1] |= ex_1
    excursion[1:] |= ex_1
    ex_2 = np.isfinite(two_ang) & non_shock_2 & (two_ang >= 1.25)
    for off in (0, 1, 2):
        excursion[off : n_frames - 2 + off] |= ex_2
    if loc_px is not None:
        excursion |= np.isfinite(loc_px) & (loc_px >= 0.70)
    excursion |= clean_counts < 6

    active_mild = seed.copy()
    ex_pad = maximum_filter1d(excursion, 7)
    while True:
        nxt = active_mild | (maximum_filter1d(active_mild, 3) & ex_pad)
        if np.array_equal(nxt, active_mild):
            break
        active_mild = nxt
    active = maximum_filter1d(active_mild, 27)

    if severe_seed.any():
        frame_p90 = np.zeros(n_frames, dtype=float)
        if clean.any():
            err_abs = np.abs(z["err"][clean])
            f_cl = a["frame"][clean]
            order = np.argsort(f_cl, kind="mergesort")
            f_sorted = f_cl[order]
            e_sorted = err_abs[order]
            cuts = np.flatnonzero(np.r_[True, f_sorted[1:] != f_sorted[:-1], True])
            for lo_i, hi_i in zip(cuts[:-1], cuts[1:]):
                if hi_i - lo_i >= 6:
                    frame_p90[int(f_sorted[lo_i])] = float(np.percentile(e_sorted[lo_i:hi_i], 90))
        active_sev = severe_seed.copy()
        ex_sev_pad = maximum_filter1d(excursion | (frame_p90 >= 4.5), 7)
        while True:
            nxt = active_sev | (maximum_filter1d(active_sev, 3) & ex_sev_pad)
            if np.array_equal(nxt, active_sev):
                break
            active_sev = nxt
        active |= maximum_filter1d(active_sev, 31)

    windows = []
    for lo, hi in pv.ranges(active, 14):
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
    flow_gain: float = 28.0,
    mat_gain: float = 0.12,
    iterations: int = 8,
) -> np.ndarray:
    """Multi-iteration Gauss-Newton quarter-knot PTZ solver on fixed verified material stations."""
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
    pen_dd = np.tile([0.75, 0.75, 2.20], (nk - 2, 1))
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
        key: a[key][obs_ids]
        for key in a
        if isinstance(a[key], np.ndarray) and a[key].ndim > 0 and len(a[key]) == len(a["frame"])
    }
    sub_disp = disputed[obs_ids]
    fixed_stations = z_in["station"][obs_ids]
    bal_w = balanced_material_weights(sub_a, sub_disp, f, n) if len(obs_ids) else np.empty(0)

    old_fl, old_raw, _ = mr.nav.shot_flow(w, k, b_base)
    clean_raw = ~pixels.blocked(old_raw[:, :2], [[x - 64, y - 64, r + 64, s + 64] for x, y, r, s in w["hud"]])
    take_raw = (keep[old_fl] | keep[old_fl + 1]) & clean_raw
    old_fl, old_raw = old_fl[take_raw], old_raw[take_raw]

    take_1 = keep[idx] | keep[idx + 1]
    idx_1, pairs_1 = idx[take_1], pairs[take_1]
    cnt_1 = np.bincount(idx_1, minlength=n - 1)

    cam = b_base
    for _ in range(iterations):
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
            st_rep = station_replay(f, sub_a, cam, fixed_stations)
            rows_mat = mfit.auto.anchors(f, sub_a, st_rep)
            A_m, r_m, _ = mfit.fit.matrix(cam, cam, f, mag, rows_mat)
            w_irls = mat_gain * bal_w / (1.0 + (r_m / 2.2) ** 2)
            H += A_m.T.multiply(w_irls) @ A_m
            g += A_m.T @ (w_irls * r_m)

        H_sys = H + W_dd + sparse.eye(mag.size) * 0.0004
        g_sys = g + W_dd @ (cam.ctrl * mag).ravel() + ((cam.ctrl - b_base.ctrl) * mag).ravel() * 0.0001

        step_sub = spsolve(H_sys[cols][:, cols].tocsc(), -g_sys[cols])
        require(np.isfinite(step_sub).all(), "non-finite Gauss-Newton trajectory step")
        max_s = float(np.max(np.abs(step_sub)))
        alpha_step = min(1.0, 35.0 / max(max_s, 1.0e-9))
        full_step = np.zeros(mag.size)
        full_step[cols] = alpha_step * step_sub
        cam = replace(cam, ctrl=cam.ctrl + full_step.reshape(-1, 3) / mag)
        if max_s * alpha_step < 0.015:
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
    """Detect and recalibrate any shared mount with consistent vertical-panel rolling-shutter error."""
    by_mount: dict[str, list[str]] = {}
    for k, s in w["shots"].items():
        by_mount.setdefault(s["mount"], []).append(k)

    recalibrated = {}
    for mount_id, keys in sorted(by_mount.items()):
        if len(keys) < 2 or not set(keys).issubset(allowed_shots):
            continue
        probe_estimates = []
        focal_lo, focal_hi = np.inf, 0.0
        for k in keys:
            cam_ref, _ = reference_cameras[k]
            a_raw = replay.arrays(w["out"] / f"{k}_final_data.npz")
            st = bundle.sweep_timing(SimpleNamespace(a=a_raw, c=cam_ref, f=f))
            if st is not None:
                probe_estimates.append(st)
            fx = cam_ref.pose(f.core, cam_ref.time)["fx"]
            focal_lo = min(focal_lo, float(fx.min()))
            focal_hi = max(focal_hi, float(fx.max()))
        if not bundle.consistent_timing(probe_estimates):
            continue

        # Run 14-parameter physical mount + native-spline GPU bundle with unlocked readout
        w_bundle = dict(w, closed=True, verified=True, solution="solution", verify_lens=True)
        g_list = []
        for k in keys:
            sol_native = w["out"] / "solution" / f"{k}.npz"
            cam_nat = replace_camera(sol_native)
            z_nat = replay.arrays(sol_native)
            b = _build_bundle_shot_compat(w_bundle, k, cam_nat)
            b.station, b.normal = z_nat["station"].copy(), z_nat["normal"].copy()
            b.units = bundle.scales(w["metres"]).copy()
            b.units[13] = min(0.008, (0.018 - abs(cam_nat.rig[37])) * 0.5)
            require(b.units[13] > 0.0, f"invalid reference readout on {mount_id}")
            g_list.append(b)

        seed = g_list[0].c.rig.copy()
        units = g_list[0].units
        state = np.zeros(len(units))
        prior = np.full(len(units), 600.0)
        prior[13] = 20.0
        x = [np.zeros(b.motion.shape[1]) for b in g_list]
        rig = seed.copy()
        results = [b.evaluate(dx, rig) for b, dx in zip(g_list, x)]
        history = []
        for _ in range(10):
            start = sum(v[0] for v in results) + 0.5 * float(state @ (prior * state))
            parts = [b.linearize(dx, rig, state)[0] for b, dx in zip(g_list, x)]
            dz = bundle.shared_step(parts, state, prior)
            moves = [q["conditional"] @ np.r_[1.0, dz] for q in parts]
            largest = max(float(abs(dv).max()) for dv in moves)
            scale = min(1.0, 15.0 / max(largest, 1.0e-10))
            accepted = False
            cost = start
            while scale >= 1.0 / 64.0 and largest * scale > 0.005:
                trial = state + scale * dz
                test_rig = bundle.mount(seed, units * trial)
                new_x = [v + scale * dv for v, dv in zip(x, moves)]
                try:
                    vals = [b.evaluate(dx, test_rig) for b, dx in zip(g_list, new_x)]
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
            if (start - cost) / max(start, 1.0) < 1.0e-4 or largest * scale < 0.015:
                break

        focal_grid = np.geomspace(0.94 * focal_lo, 1.06 * focal_hi, 128)
        min_margin = float(lens_domain(rig, focal_grid)[0].min())
        require(min_margin >= 0.35, f"unsafe lens domain {min_margin:.3f} after sweep calibration on {mount_id}")

        after_estimates = []
        shots_out = {}
        for b, dx, (_, r) in zip(g_list, x, results):
            c_new = b.camera(dx, rig)
            st_after = bundle.sweep_timing(SimpleNamespace(a=b.a, c=c_new, f=f))
            if st_after is not None and st_after[1] >= 0.008 ** 2:
                after_estimates.append(float(st_after[0]))
            _, z_orig = reference_cameras[b.k]
            a_raw = replay.arrays(w["out"] / f"{b.k}_final_data.npz")
            st_new = r["s"][: b.n_current].copy()
            if "excluded_centers" in b.a:
                st_new[b.a["excluded_centers"]] = z_orig["station"][b.a["excluded_centers"]]
            rep = station_replay(f, a_raw, c_new, st_new)
            z_new = dict(
                z_orig,
                rig=rig,
                ctrl=c_new.ctrl,
                first=c_new.first,
                dt=c_new.dt,
                **rep,
            )
            shots_out[b.k] = (c_new, z_new)

        before_good = [float(dt) for dt, info_val in probe_estimates if info_val >= 0.008 ** 2]
        require(
            after_estimates and abs(np.median(after_estimates)) < 0.35 * abs(np.median(before_good)),
            f"sweep readout calibration did not reduce vertical timing shear on {mount_id}",
        )
        recalibrated[mount_id] = dict(
            mount=mount_id,
            shots=keys,
            readout_before_ms=round(float(seed[37]) * 1000.0, 4),
            readout_after_ms=round(float(rig[37]) * 1000.0, 4),
            sweep_before_ms=[round(v, 3) for v in before_good],
            sweep_after_ms=[round(v, 3) for v in after_estimates],
            lens_margin_min=round(min_margin, 4),
            physical_change=dict(zip(bundle.PARAMS, (state * units).tolist())),
            history=history,
            rig=rig,
            cameras=shots_out,
        )
        print(
            f"recalibrated {mount_id} readout: {seed[37]*1000:.2f} ms -> {rig[37]*1000:.2f} ms "
            f"(sweep median {np.median(before_good):+.2f} -> {np.median(after_estimates):+.2f} ms)",
            flush=True,
        )
    return recalibrated
