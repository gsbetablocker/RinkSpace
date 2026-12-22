"""Upstream diagnosis and local joint corrections, always on the source clock."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from .. import ptz_storage
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_audit import save_json
from ..review import ptz_replay as replay
from . import ptz_resection as nav, ptz_curve_repair as curve
from .ptz_experiment import save_arrays


def runs(mask):
    ix = np.flatnonzero(mask)
    return [s for s in np.split(ix, 1 + np.flatnonzero(np.diff(ix) != 1)) if len(s)]


def breakdown(errors, count, pts, *, threshold=3.0):
    """Independent of a camera fit's aggregate cost. Keep even single jumps."""
    valid = np.isfinite(errors) & (count >= 8)
    return [
        dict(
            first_pts=int(pts[g[0]]),
            last_pts=int(pts[g[-1] + 1]),
            intervals=len(g),
            peak_pts=int(pts[g[np.argmax(errors[g])]]),
            peak=float(np.max(errors[g])),
            min_pairs=int(np.min(count[g])),
        )
        for g in runs(valid & (errors > threshold))
    ]


def anchored_gaps(pts, ids, live):
    """Distances on the same camera, including context used by a cut."""
    left, right = np.flatnonzero(live)[[0, -1]]
    return dict(
        leading=max(0, int(ids[0] - left)),
        trailing=max(0, int(right - ids[-1])),
        first_anchor=int(pts[ids[0]]),
        last_anchor=int(pts[ids[-1]]),
    )


def aggregate(idx, e, valid, n):
    return replay.medians(idx[valid], np.linalg.norm(e[valid], axis=1), n - 1)


def recovery_decision(old, new, supported, invalid, anchor_change):
    """A navigation restart must remove the whole jump without damaging a different span."""
    if invalid or not np.isfinite(new[supported]).all() or not supported.any():
        return "insufficient_pairs"
    a, b = old[supported], new[supported]
    if np.any((b > 1.5) & (b > a + 0.25)) or np.any((a > 3.0) & (b > 3.0)):
        return "local_tail"
    if anchor_change > 2.0:
        return "anchor_displaced"
    if np.percentile(b, 95) > np.percentile(a, 95) or np.sum(b * b) >= np.sum(a * a) or max(b) >= max(a):
        return "insufficient_gain"
    return "accept"


def retry_seed(w, k, f, z, tr):
    pts, ids, rig = z["pts"], z["anchors"], z["rig"]
    live = z["live"]
    idx = z["flow_idx"]
    old, count = aggregate(idx, z["flow_uv"], z["flow_valid"], len(pts))
    take = live[1:] & live[:-1]
    valid = take & (count >= 8) & np.isfinite(old)
    gaps = anchored_gaps(pts, ids, live)
    trace = z.get("step_fraction", np.zeros((1, len(pts))))
    severe = breakdown(old, count * take, pts)
    info = dict(
        **gaps,
        severe=severe,
        steps=len(trace) if "step_fraction" in z else None,
        clipped_steps=int(np.any(trace > 1.0, axis=1).sum()),
        last_clipped_pts=pts[(trace[-1] > 1.0) & live].tolist(),
        peak=float(old[valid].max()) if valid.any() else None,
        decision="retain",
        attempts=[],
    )
    gap = max(gaps["leading"], gaps["trailing"])
    info["endpoint_gap"] = bool(gap >= 9)
    info["clipped_at_exit"] = bool(info["last_clipped_pts"])
    info["max_request_ratio"] = float(np.max(trace[-1])) if "step_fraction" in z else None
    if not severe or not (
        any(s["intervals"] >= 3 for s in severe)
        or (info["last_clipped_pts"] or gap >= 9)
        and max(old[valid]) >= 6.0
    ):
        return info, None
    # No dead reckoning through an unmeasured cut or a support gap.
    span = np.zeros(len(count), bool)
    for run in runs(valid & (old > 3.0)):
        lo, hi = run[0], run[-1]
        span[min(lo, int(ids[-1])) : max(hi + 1, int(ids[0]))] = True
    if len(ids) < 2 or np.any(count[span] < 16):
        info["decision"] = "unsupported_navigation"
        return info, None
    idx, pairs = nav.flow_sample(tr, 42)
    require(np.array_equal(idx, z["flow_idx"]) and np.array_equal(pts, tr["pts"]), "restart pairs or clock")
    x = z["context_ptz"]
    anchor_scale = np.c_[np.exp(x[ids, 2]), np.exp(x[ids, 2]), np.full(len(ids), 800.0)]
    witness = nav.intake(w, k)
    prior = info["peak"]
    # Repeat only while clipping the allowed increment AND reducing the measured peak.
    # Bound the number of reruns by the missing measured travel in the original chart.
    repeats = 1 + int(np.ceil(np.sum(old[span] / np.exp(x[:-1, 2][span])) / 0.8))
    for _ in range(repeats):
        trace = []
        x = nav.stabilize(f, rig, pts, w["tb"], x, ids, z["anchor_ptz"], tr, witness, trace=trace)
        c = nav.spline(pts, w["tb"], rig, x)
        err, _, ok = nav.flow_error(f, c, idx, pairs)
        new, n = aggregate(idx, err, ok, len(pts))
        moved = np.max(np.linalg.norm((x[ids] - z["context_ptz"][ids]) * anchor_scale, axis=1))
        status = recovery_decision(old, new, valid, np.any(z["flow_valid"] & ~ok), moved)
        peak = float(np.nanmax(new[valid]))
        info["attempts"].append(
            dict(
                decision=status,
                peak=peak,
                anchor_change_px=moved,
                clipped_steps=int(np.any(np.array(trace) > 1.0, axis=1).sum()),
            )
        )
        info["decision"] = status
        if status == "accept":
            # Confirm on ALL consensus matches, not just the navigation subset.
            ix, full = nav.flow_sample(tr, None)

            def measure(cam):
                d, _, visible = nav.flow_error(f, cam, ix, full)
                m, n = aggregate(ix, d, visible, len(pts))
                return m, n, visible

            a, na, va = measure(nav.spline(pts, w["tb"], rig, z["context_ptz"]))
            b, nb, vb = measure(c)
            used = take & (na >= 8) & np.isfinite(a)
            info.update(
                before_all=float(np.max(a[used])),
                after_all=float(np.nanmax(b[used])),
                decision=recovery_decision(a, b, used, np.any(va & ~vb), moved),
            )
            if info["decision"] == "accept":
                return info, dict(
                    z,
                    context_ptz=x,
                    flow_uv=err,
                    flow_valid=ok,
                    restart_step_fraction=trace,
                    restart_pts=pts[:-1][span],
                )
            break
        if not np.any(trace[-1] > 1.0) or peak >= prior:
            break
        prior = peak
    return info, None


def recover_navigation(w, workers, *, rerun=False):
    """Run before reading materials. Preserve the camera which generated the failed motion."""
    folder = w["out"] / "upstream"
    if rerun:
        folder = folder / "repeated"
    folder.mkdir(exist_ok=True)
    f = nav.field(w)
    f.core.motion_projection_threads = workers
    journal = {}
    for k, shot in w["shots"].items():
        if rerun and w["selected_mount"] != shot["mount"]:
            continue
        path = w["out"] / (k + "_seed.npz")
        z = replay.arrays(path)
        with np.load(w["out"] / (k + "_track.npz")) as tr:
            info, trial = retry_seed(w, k, f, z, tr)
        info["original_sha256"] = digest(path)
        if trial is not None:
            old = folder / path.name
            if not old.exists():
                ptz_storage.link_or_copy(path, old, replace=False, verify=True)
            require(digest(old) == info["original_sha256"], "different navigation retry")
            save_arrays(path, **trial, restart_from=digest(old))
            print(k, "navigation restart", info["before_all"], "->", info["after_all"], flush=True)
        info["selected_sha256"] = digest(path)
        journal[k] = info
    save_json(folder / "navigation.json", journal)
    return journal


def diagnose(w, k, before, seed):
    """Compare camera stages on the same native matches, separate bad navigation from a bad refit."""
    from .ptz_resection import flow_sample

    z = replay.arrays(w["out"] / (k + "_seed.npz"))
    pts = before["r"]["pts"]
    use = z["live"][1:] & z["live"][:-1]
    ix = z["flow_idx"]
    base, n = aggregate(ix, z["flow_uv"], z["flow_valid"], len(z["pts"]))
    base, n = base[use], n[use]
    r = before["r"]
    flow = r["flow_median"]
    known = (n >= 16) & np.isfinite(base) & (r["flow_n"] >= 16)
    worse = known & (flow > 1.5) & (flow > np.maximum(2.0 * base, base + 0.75))
    # Avoid mistaking a difference in navigation subsampling for a regression.
    stages = {}
    if worse.any() or np.any((flow > 3.0) & known):
        with np.load(w["out"] / (k + "_track.npz")) as t:
            idx, pairs = flow_sample(t, None)
        take = use[idx]
        idx = idx[take] - np.flatnonzero(z["live"])[0]
        pairs = pairs[take]
        f = nav.field(w)
        for name in ["seed", "bundle", "refined"]:
            if name == "seed":
                cam = seed
            else:
                path = w["out"] / name / (k + ".npz")
                if not path.is_file():
                    continue
                with np.load(path) as previous:
                    cam = replace(seed, rig=previous["rig"], ctrl=previous["ctrl"])
            e, _, valid = nav.flow_error(f, cam, idx, pairs)
            measure, cnt = aggregate(idx, e, valid, len(pts))
            if name == "seed":
                base = measure
                known = (cnt >= 16) & np.isfinite(base) & (r["flow_n"] >= 16)
            stages[name] = dict(peak=float(np.nanmax(measure)), severe=breakdown(measure, cnt, pts))
        worse = known & (flow > 1.5) & (flow > np.maximum(2.0 * base, base + 0.75))
    mount = w["shots"][k]["mount"]
    cap = []
    for stage in ("bundle", "refined", "solution"):
        path = w["out"] / stage / (mount + ".json")
        if not path.exists():
            continue
        it = read(path)["history"]
        if it and it[-1]["max_move_px"] >= 15.0:
            cap.append(stage)
    navlog = w["out"] / "upstream" / "navigation.json"
    upstream = read(navlog)[k] if navlog.exists() else anchored_gaps(z["pts"], z["anchors"], z["live"])
    return dict(
        navigation=upstream,
        stages=stages,
        step_limit=cap,
        residual_at_limit=bool(cap and (np.any(r["p95"] > 8.0) or np.any(flow > 1.5))),
        fitted_severe=breakdown(flow, r["flow_n"], pts),
        motion_worsened_pts=pts[:-1][worse].tolist(),
    )


def same_direction(frame, groups, errors, n):
    """An independent physical group must support the same image component.
    Sides, adjacent columns and letters of a single print count once.
    """
    unique, keys = np.unique(groups, return_inverse=True)
    v = np.asarray(errors, float)
    votes = np.zeros((n, len(unique), 2), bool)
    for axis, sign in enumerate((-1.0, 1.0)):
        active = v * sign >= 0.75
        votes[frame[active], keys[active], axis] = True
    # Opposing votes within the same group are unresolved.
    agree = votes & ~votes[:, :, ::-1]
    ok = agree.sum(axis=1) >= 2
    side = (v > 0).astype(int)
    return ok[frame, side] & agree[frame, keys, side]


def material_evidence(f, a, before):
    """Independent pixel factors by direction with fixed image addresses, no contour-only factors."""
    from . import ptz_autofit as auto
    from ..review.ptz_rail_profiles import SIGNS
    from ..review.ptz_grazing import grouped

    pts = before["r"]["pts"]
    n = len(pts)
    by_name = {v["label"]: i for i, v in enumerate(f.paths.values())}
    q = before["q"]
    radar = before["rail"]
    rows = []

    # A row consists of physical station, signed pixel reference and an independent material key.
    def add(name, group, axis, frame, path, station, xy, normal, value, confidence):
        if not len(frame):
            return
        count, med = grouped(frame, value, n, minimum=1)
        row = auto.physical_rows(
            f,
            frame,
            np.broadcast_to(path, len(frame)),
            station,
            xy,
            normal,
            np.asarray(confidence, dtype=float) / np.maximum(1, count[frame]),
            value,
        )
        row.update(
            group=np.repeat(group, len(frame)),
            name=np.repeat(name, len(frame)),
            axis=np.full(len(frame), axis),
            signal=med[frame],
            pid=np.broadcast_to(path, len(frame)),
        )
        rows.append(row)

    for side in range(2):
        ii = np.flatnonzero(radar["valid"] & (radar["use"] % 2 == side))
        if not len(ii):
            continue
        idx = radar["use"][ii] // 2
        frame = radar["frame"][idx]
        val = SIGNS[side] * radar["values"][ii, 0]
        count, med = grouped(frame, val, n)
        good = (count[frame] >= 3) & (abs(val - med[frame]) < 2.0)
        idx, frame, val = idx[good], frame[good], val[good]
        s = radar["slope"][idx, side]
        y = radar["uv"][idx, side].copy()
        y[:, 1] += val
        name = ("top", "bottom")[side]
        add(
            name,
            "board",
            1,
            frame,
            int(radar["path"][side]),
            radar["station"][idx],
            y,
            np.c_[-s, np.ones(len(s))] / np.hypot(s, 1.0)[:, None],
            val,
            np.ones(len(idx)),
        )
    v, why = auto.ice.select_columns(q, a)
    if v is not None:
        for pid, branch in np.unique(np.c_[v["pid"], v["branch"]], axis=0):
            # Use represented columns for corroboration but never double their weight.
            ids = np.flatnonzero((v["pid"] == pid) & (v["branch"] == branch) & np.isin(why, [0, 2]))
            if not len(ids):
                continue
            frame = v["frame"][ids]
            name = q["labels"][pid]
            val = v["y"][ids] - q["y"][v["index"][ids], int(branch == 2)]
            count, med = grouped(frame, val, n)
            good = (count[frame] >= 3) & (abs(val - med[frame]) <= 2.0)
            ids, frame, val = ids[good], frame[good], val[good]
            s = v["slope"][ids]
            add(
                name + "/" + str(branch),
                name.split(":")[0],
                1,
                frame,
                by_name[name],
                v["station"][ids],
                np.c_[v["x"][ids], v["y"][ids]],
                np.c_[-s, np.ones(len(s))] / np.hypot(s, 1.0)[:, None],
                val,
                (why[ids] == 0).astype(float),
            )
    words = before["extra"].get("words")
    if words is not None:
        good = words[
            (words["status"] == "ok") & words["selected"] & (words["ncc"] >= 0.72) & (words["gap"] >= 0.10)
        ]
        for label in np.unique(good["label"]):
            u = good[good["label"] == label]
            for axis in (0, 1):
                normal = np.broadcast_to(np.eye(2)[axis], (len(u), 2))
                add(
                    label,
                    label,
                    axis,
                    u["frame"],
                    u["path"],
                    u["station"],
                    np.c_[u["x"] + u["dx"], u["y"] + u["dy"]],
                    normal,
                    u[["dx", "dy"][axis]],
                    np.ones(len(u)),
                )
    _, evidence, reject = auto.supplement(f, a, before)
    t = q.get("tips", np.empty((0, 16)))[evidence["tip_index"]]
    for pid in np.unique(t[:, 9].astype(int)):
        u = t[t[:, 9] == pid]
        name = q["band_labels"][pid]
        add(
            name,
            name.split(":")[0],
            0,
            u[:, 0].astype(int),
            pid,
            u[:, 2],
            u[:, 3:5] + u[:, 10:12],
            np.broadcast_to([1.0, 0.0], (len(u), 2)),
            u[:, 10],
            np.ones(len(u)),
        )
    if not rows:
        return None, evidence, reject
    z = {h: np.concatenate([row[h] for row in rows]) for h in rows[0]}
    z["paired"] = np.zeros(len(z["frame"]), bool)
    for axis in (0, 1):
        active = z["axis"] == axis
        z["paired"][active] = same_direction(z["frame"][active], z["group"][active], z["signal"][active], n)
    # Require temporal repetition. A horizontal ring vote already needed both ends.
    # Never transfer an
    # absolute error from one side of a cut or a silent frame to the next.
    high = (abs(z["signal"]) >= 3.5) & z["paired"]
    supported = np.zeros(len(high), bool)
    for name in np.unique(z["name"][high]):
        for axis in (0, 1):
            for sign in (-1, 1):
                use = high & (z["name"] == name) & (z["axis"] == axis) & (sign * z["signal"] > 0)
                if not use.any():
                    continue
                present = np.bincount(z["frame"][use], minlength=n) > 0
                repeated = present & (np.r_[False, present[:-1]] | np.r_[present[1:], False])
                supported[use] = repeated[z["frame"][use]]
    z["target"] = supported & (z["mass"] > 0)
    evidence.update(
        physical_pid=z["pid"],
        frame=z["frame"],
        signal=z["signal"],
        axis=z["axis"],
        paired=z["paired"],
        target=z["target"],
        observed=z["uv"],
        normal=z["n"],
        mass=z["mass"],
    )
    return z, evidence, reject


def taper(active, half):
    """Compact C1 shoulder in native ticks, no control transfer across shots."""
    if not active.any():
        return np.zeros(len(active))
    from scipy.ndimage import distance_transform_edt

    d = distance_transform_edt(~active)
    return 0.5 + 0.5 * np.cos(np.pi * np.minimum(1.0, d / half))


def target_windows(pts, observations, step):
    result = []
    if observations is None:
        return result
    z = observations
    for name in np.unique(z["name"][z["target"]]):
        sel = z["target"] & (z["name"] == name)
        for axis in np.unique(z["axis"][sel]):
            for sign in (-1, 1):
                use = sel & (z["axis"] == axis) & (sign * z["signal"] > 0)
                take = np.bincount(z["frame"][use], minlength=len(pts)) > 0
                for group in runs(take):
                    result.append(
                        dict(
                            material=str(name),
                            axis=int(axis),
                            direction=sign,
                            first_pts=int(pts[group[0]]),
                            last_pts=int(pts[group[-1]]),
                            first_control=int(max(0, group[0] - step)),
                            last_control=int(min(len(pts) + 3, group[-1] + 4 + step)),
                        )
                    )
    return result


def local_system(start, k, f, a, c, before, diagnostic, *, response=False):
    """Refit local PTZ with all original material rows and verified incremental readings.
    Unsupported corrections have exactly zero support on the original control lattice.
    """
    from . import ptz_autofit as auto
    from ..review.ptz_visual_check import motion_flags

    pts = c.pts
    n = len(pts)
    require(len(c.ctrl) == n + 4 and np.allclose(c.first + c.dt * np.arange(2, n + 2), c.time), "local lattice")
    r = before["r"]
    _, drift, alarm = motion_flags(r)
    width = max(3, int(r["slow_steps"]))
    temporal = np.zeros(n, bool)
    # Refit the complete measured interval that a later joint stage spoiled.
    # Include both neighbouring observations so correct travel constrains its ends.
    regressed = np.isin(pts[:-1], diagnostic["motion_worsened_pts"])
    if regressed.any():
        alarm = alarm | maximum_filter1d(regressed, 3)
    temporal[:-1] |= alarm
    temporal[1:] |= alarm
    for h in range(2, width + 1):
        temporal[h:] |= drift[: n - h] > 1.0
    temporal |= r["reversal_alarm"].any(1)
    physical, evidence, rejections = material_evidence(f, a, before)
    active = np.zeros(n, bool)
    if physical is not None:
        if response:
            z = replay.arrays(auto.camera_path(start, k))
            selected, checks = spatial_response(f, a, c, z, before, physical)
            before["directions"] = checks
            physical["target"] = selected
            evidence.update(target=selected)
            from ..review.ptz_report import csv_file

            file = auto.camera_path(auto.variant(start, "response"), k).with_suffix(".directions.csv")
            csv_file(file, checks, fields=None if checks else ["pts", "material"])
        active[physical["frame"][physical["target"]]] = True
    if response and not active.any():
        return dict(windows=[], absolute_frames=0), evidence, None
    spatial = target_windows(pts, physical, width)
    info = dict(
        windows=spatial,
        identities_rejected=rejections,
        motion_frames=int(temporal.sum()),
        cause=(
            "joint_motion"
            if regressed.any()
            else (
                "step_limit"
                if diagnostic["residual_at_limit"]
                else ("material_agreement" if spatial else "source_motion")
            )
        ),
        absolute_frames=int(active.sum()),
        solver="local_joint" if spatial else "motion",
    )
    if not (active | temporal).any():
        return info, evidence, None
    idx, pairs, _ = auto.shot_flow(start, k, c)
    rec = curve.reconstruction_tracks(idx, pairs, c)
    if not rec["visible"].any():
        return info, evidence, None
    hold = curve.plateaus(rec)
    if hold.any():
        info["held_pts"] = pts[:-1][hold].tolist()
    # Re-enter the normal equations at the first reliable camera. Recompute all
    # native relative-pose factors, including support at ignored cadence changes.
    H, g, mag = curve.drift_system(c, c, f, rec, weight=0.45)
    z = replay.arrays(auto.camera_path(start, k))
    original = auto.anchors(f, a, z)
    # A disputed row stays in the objective. Decrease leverage only on a measured
    # conflict with a corroborated, independently located physical boundary.
    trust = np.ones(len(a["frame"]))
    aux = []
    if physical is not None and active.any():
        good = physical["target"]
        parent = physical["pid"][good] * n + physical["frame"][good]
        ident = a["path"].astype(np.int64) * n + a["frame"]
        for axis in (0, 1):
            match = physical["axis"][good] == axis
            if not match.any():
                continue
            key, inv = np.unique(parent[match], return_inverse=True)
            val = np.bincount(inv, weights=physical["signal"][good][match]) / np.bincount(inv)
            ii = np.flatnonzero(np.isin(ident, key) & (abs(z["normal"][:, axis]) > 0.76) & ~a["fixed"])
            old = z["err"][ii] / z["normal"][ii, axis]
            gap = abs(old - val[np.searchsorted(key, ident[ii])])
            trust[ii] = np.minimum(trust[ii], 1.0 / (1.0 + (gap / 3.0) ** 2))
        original["mass"][: len(trust)] *= trust
        # Keep one information budget per frame, independent of the number of columns.
        take = physical["target"]
        target = {p: arr[take] for p, arr in physical.items()}
        fr = target["frame"]
        target["mass"] /= np.maximum(1.0, np.bincount(fr, target["mass"])[fr])
        aux = [("source", target)]
    info["reweighted"] = int(np.sum(trust < 0.5))
    evidence.update(trust_index=np.flatnonzero(trust < 1.0), trust=trust[trust < 1.0])
    require((original["mass"] > 0).all(), "lost original row mass")
    d = nav.difference(len(c.ctrl))
    dd = nav.difference(len(c.ctrl) - 1) @ d
    # The high-frequency correction follows the image, not noisy absolute reacquisitions.
    # A local absolute shift has a lower acceleration bandwidth than an observed jump.
    temporal_gain = taper(temporal, width)
    smooth = np.repeat(np.pad(1.0 - temporal_gain, (1, 2), mode="edge"), 3)
    H = H + d.T @ sparse.diags(0.005 + 0.85 * smooth) @ d + dd.T @ dd * 0.005
    limits = []
    from .ptz_candidate import active_limits

    limits.extend(active_limits(before, c, f, mag))
    current = curve.absolute_rows(c, c, f, mag, [("original", original), *aux])
    for name, A, err, mass, reference in current:
        if name == "original":
            # At the optimum of the joint fit retain a positive prior about its
            # predictions. Outside the disputed spans only movement is adjustable.
            weight = mass * 0.011 / (1.0 + (err / 3.0) ** 2)
            H = H + A.T.multiply(weight) @ A
            g = g + A.T @ (weight * np.clip(err, -3.0, 3.0) * 0.15)
            limits.append((A, err, abs(err) + 0.67, mass * 2.0))
            if response:
                good = abs(err) < 2.0
                limits.append((A[good], err[good], np.full(good.sum(), 3.5), np.maximum(0.1, mass[good] * 6.0)))
        else:
            weight = mass * (0.24 if response else 0.085)
            H = H + A.T.multiply(weight) @ A
            g = g + A.T @ (weight * np.clip(err, -2.5, 2.5))
    reach = np.maximum(temporal_gain, taper(active, width * 2))
    if response:
        reach = taper(active, width * 2)
    reach = np.pad(reach, (2, 2), mode="edge")
    penalty = np.repeat(0.006 + 1.5 * (1.0 - reach) ** 2, 3)
    H = H + sparse.diags(penalty)
    x = curve.bounded_drift(H, g, limits, steps=6).reshape(-1, 3)
    require(np.isfinite(x).all(), "nonfinite retry")
    limit = np.pad(np.where(temporal, 1.35, 1.05), (2, 2), mode="edge")
    if response:
        limit = np.maximum(limit, 1.8)
    norm = np.linalg.norm(x, axis=1)
    x *= np.minimum(1.0, limit / np.maximum(norm, 1.0e-9))[:, None] * reach[:, None]
    evidence.update(motion_ticks=pts[temporal], raw_step=x, absolute_ticks=pts[active])
    return (
        info,
        evidence,
        dict(
            delta=x / mag, x=x, mag=mag, hold=hold, base=z, temporal=temporal, active=active, response=response
        ),
    )


def restrict(c, state, scale):
    """Reconstitute a bounded trial without changing unrelated coefficients or padding."""
    held = state["hold"]
    delta = state["delta"] * np.pad(scale, (2, 2), mode="edge")[:, None]
    if not held.any():
        return replace(c, ctrl=c.ctrl + delta)
    fine = curve.bisect(curve.bisect(c))
    d = curve.bisect(curve.bisect(replace(c, ctrl=delta))).ctrl
    return replace(fine, ctrl=fine.ctrl + curve.hold_basis(fine, d, held))


def local_camera(start, trial, k, f, a, c, before, state, scale):
    """Re-evaluate stations of affected sources only. All other fit rows are byte-preserved."""
    from . import ptz_autofit as auto

    z = state["base"].copy()
    proposed = restrict(c, state, scale)
    require(np.isfinite(proposed.ctrl).all(), "nonfinite spatial step")
    changed = np.any(state["delta"] * np.pad(scale, (2, 2), mode="edge")[:, None] != 0, axis=1)
    active = maximum_filter1d(changed.astype(int), 7)[2:-2].astype(bool)
    if not active.any() or np.max(abs(state["x"]) * np.pad(scale, (2, 2), mode="edge")[:, None]) < 0.008:
        return None
    # All original rows remain in replay, including under-supported and disputed rows.
    selected = active[a["frame"]]
    if state.get("response") or bool(z.get("protected_zoom", False)):
        from .ptz_local_zoom import station_replay

        z.update(station_replay(f, a, proposed, z["station"]))
    else:
        cur = auto.residuals(
            f, dict(a, keep=selected), proposed, init=z["station"], guard_print=True, guard_ring=True
        )
        for src, dst in [("err", "err"), ("s", "station"), ("duv", "duv"), ("normal", "normal")]:
            z[dst] = z[dst].copy()
            z[dst][selected] = cur[src][selected]
    z.update(
        ctrl=proposed.ctrl,
        dt=proposed.dt,
        first=proposed.first,
        refit_pts=c.pts[active],
        adjusted_indices=np.flatnonzero(changed),
        joint_initial=digest(auto.camera_path(start, k)),
        local_gain=scale,
    )
    return proposed, z


def remove_failed(pts, before, material, mv):
    """Return exact addresses blocking this local trial, never just an aggregate score."""
    risk = np.zeros(len(pts), bool)
    for q in material:
        if "first_pts" in q:
            risk |= (pts >= q["first_pts"]) & (pts <= q["last_pts"])
    if mv is not None:
        old, new = before["r"]["flow_median"], mv["flow_median"]
        bad = (
            ((new > 2.0) & (new > old))
            | ((new > 1.5) & (new > old + 0.22))
            | (np.isfinite(old) & ~np.isfinite(new))
        )
        risk[1:] |= bad
        risk[:-1] |= bad
    return risk


def local_trial(start, trial, k, f, a, c, before, state, scale, record):
    """Remove a failing branch locally before the expensive second native read."""
    from . import ptz_autofit as auto

    old = before["r"]
    pre = []
    for iteration in range(3):
        pair = local_camera(start, trial, k, f, a, c, before, state, scale)
        if pair is None:
            return dict(decision="no_supported_change", precheck=pre), None, scale
        new, z = pair
        if auto.model_samples(new, f)["invalid"].any():
            return dict(decision="invalid_projection", precheck=pre), None, scale
        guards = auto.material_guard(a, old["final"], z["err"], c.pts)
        mv = replay.motion(start, k, new, f)
        risk = remove_failed(c.pts, before, guards, mv)
        from .ptz_candidate import guard_frames

        blocked = guard_frames(before, new, f)
        risk[blocked] = True
        if state.get("response"):
            crossed = (abs(old["final"]) < 2.0) & (abs(z["err"]) >= 4.0)
            risk[a["frame"][crossed]] = True
        flow = mv["flow_median"]
        ok = np.isfinite(old["flow_median"])
        previous = old["flow_median"]
        flag = np.nanpercentile(flow[ok], 95) > np.nanpercentile(previous[ok], 95) or np.nanmean(
            flow[ok] ** 2
        ) >= np.nanmean(previous[ok] ** 2)
        pre.append(dict(guards=guards, tail_pts=c.pts[risk].tolist(), motion_tail=bool(flag)))
        if not guards and not risk.any() and not flag:
            break
        if iteration == 2:
            break
        if guards and not risk.any():
            scale = scale * 0.55
        if flag:
            # A long shoulder on a moving shot can be more expensive than a local pulse.
            delta = ok & (flow > previous + 0.002)
            risk[1:] |= delta
            risk[:-1] |= delta
        if risk.any():
            scale = scale * (1.0 - taper(maximum_filter1d(risk, 7), max(3, int(old["slow_steps"]))))
    path = auto.camera_path(trial, k)
    save_arrays(path, **z, profile_sha256=record)
    data = dict(
        precheck=pre,
        correction_norm=float(np.max(abs(state["x"]) * np.pad(scale, (2, 2), mode="edge")[:, None])),
    )
    if guards:
        return dict(data, decision="material_regression", regressions=guards), None, scale
    if flag or risk.any():
        return dict(data, decision="motion_tail"), None, scale
    if (old["flow_valid"] & ~mv["flow_valid"]).any():
        return dict(data, decision="flow_support"), None, scale
    after = auto.inspect(trial, k, f, a, seed=state["seed"], c=new)
    decision = auto.selection(before, after)
    return dict(data, **decision, verification=after["info"]), after, scale


def isolate(pts, before, after):
    """Rollback controls that lost a reading, crossed a limit, or created a new alarm."""
    from . import ptz_autofit as auto

    change = auto.compare_values(auto.signals(before), auto.signals(after))
    times = change["missing"] + change["new"] + [r["address"] for r in change["regressions"]]
    from .ptz_candidate import lineage_guard

    times.extend((h, m, t) for _, h, m, t, _ in lineage_guard(before, auto.signals(after)))
    risk = np.zeros(len(pts), bool)
    for reason, label, t in times:
        i = np.searchsorted(pts, t)
        width = int(before["r"]["slow_steps"]) if reason == "drift" else 1
        risk[max(0, i - 1) : i + width + 1] = True
    for row in after["tables"][2]:
        if (
            row["level"] == "check"
            and row["exposures"] >= 3
            and not any(
                p["reason"] == row["reason"]
                and p["material"] == row["material"]
                and p["first_pts"] <= row["last_pts"]
                and p["last_pts"] >= row["first_pts"]
                for p in before["tables"][2]
            )
        ):
            risk |= (pts >= row["first_pts"]) & (pts <= row["last_pts"])
    return risk


def corrective(w, k, f, a, seed, c, before, result):
    """One independent joint solve, then one attempt to salvage disjoint good windows."""
    from . import ptz_autofit as auto

    start = auto.variant(w, "initial")
    diagnostic = diagnose(w, k, before, seed)
    result["upstream"] = diagnostic
    info, evidence, state = local_system(start, k, f, a, c, before, diagnostic)
    path = auto.camera_path(auto.variant(w, "spatial"), k).with_suffix(".sources.npz")
    save_arrays(path, **evidence, ledger_sha256=before["info"]["ledger"])
    result["support"] = dict(info, sha256=digest(path))
    response_trial(start, k, f, a, seed, c, before, diagnostic, result)
    if state is None:
        result["trials"]["spatial"] = dict(decision="no_supported_supplement")
        return
    state["seed"] = seed
    scale = np.ones(len(c.pts))
    for name in ("spatial", "isolated"):
        trial = auto.variant(w, name)
        item, after, scale = local_trial(
            start, trial, k, f, a, c, before, state, scale, result["support"]["sha256"]
        )
        item["motion_gate"] = info["solver"]
        result["trials"][name] = item
        print(k, name, item["decision"], "resolved points", item.get("recovered", 0), flush=True)
        if after is None or item["decision"] == "accept" or name == "isolated":
            break
        risk = isolate(c.pts, before, after)
        if not risk.any():
            break
        scale *= 1.0 - taper(maximum_filter1d(risk, 7), max(3, int(before["r"]["slow_steps"])))
        del after


def scan_navigation(w, keys):
    from ..review.ptz_reconstruction import seed_camera

    f = nav.field(w)
    f.core.motion_projection_threads = 1
    report = {}
    motions = []
    for k in keys:
        cam = seed_camera(w, k)
        focal, margin = nav.trajectory_domain(cam, f)
        motions.append(focal)
        report[k] = dict(
            minimum=float(margin.min()),
            focal_min=float(focal.min()),
            focal_max=float(focal.max()),
            unsafe_pts=cam.pts[(margin < 0.35).any(axis=1)].tolist(),
        )
    return report, nav.measured_envelope(np.concatenate(motions))


def guard_mounts(w, args):
    """After unrestricted navigation, identify any new zoom range and repeat the WHOLE installation.

    Recompute the anchors, motion and confidence on the same original matches. Never change
    the detector's admissible area to hide a projection failure. One conditional rerun per mount.
    """
    from .ptz_reconstruct import check_navigation

    folder = w["out"] / "upstream"
    first = read(folder / "navigation.json")
    current = first.copy()
    reports = {}
    for mount in sorted({v["mount"] for v in w["shots"].values()}):
        keys = [k for k, s in w["shots"].items() if s["mount"] == mount]
        report, envelope = scan_navigation(w, keys)
        entry = reports[mount] = dict(before=report, decision="original")
        if not any(x["unsafe_pts"] for x in report.values()):
            continue
        dest = folder / "before_lens"
        dest.mkdir(exist_ok=True)
        save_json(dest / "navigation.json", first)
        for k in keys:
            p = w["out"] / (k + "_seed.npz")
            require(not (dest / p.name).exists(), "unreconciled lens retry, choose fresh output")
            ptz_storage.link_or_copy(p, dest / p.name, replace=False, verify=True)
            require(digest(dest / p.name) == first[k]["selected_sha256"], "changed upstream seeds")
        entry.update(decision="retry", focal_limits=envelope[[0, -1]].tolist())
        save_json(folder / "lens.json", reports)
        print(
            mount, "resecting whole installation over measured focal range", entry["focal_limits"], flush=True
        )
        view = dict(w, selected_mount=mount, native_envelope=envelope)
        from .ptz_local_zoom import test_navigation

        entry["local"] = test_navigation(view, args, keys, report, envelope)
        save_json(folder / "lens.json", reports)
        nav.resect(view, args)
        check_navigation(view, args)
        second = recover_navigation(view, args.workers, rerun=True)
        after, _ = scan_navigation(view, keys)
        entry.update(after=after, decision="rejected")
        save_json(folder / "lens.json", reports)
        require(
            not any(x["unsafe_pts"] for x in after.values()),
            "sensor domain still invalid after measured zoom resection",
        )
        for k in keys:
            current[k] = dict(second[k], before_lens=first[k], lens_retry=True)
        entry["decision"] = "recomputed"
        save_json(folder / "navigation.json", current)
    save_json(folder / "lens.json", reports)
    w["verify_lens"] = True


def bounded_response(jac, residual, direction, *, limit=4.0):
    """Upper bound on a centre correction by a single small PTZ perturbation.

    Only the native normals that already read within two pixels constrain
    the LP. An unobservable direction is not proof of camera feasibility.
    """
    from scipy.optimize import linprog

    require(jac.shape == (len(residual), 3) and np.isfinite(direction).all(), "bad PTZ response")
    if len(jac) < 3 or np.linalg.matrix_rank(jac) < 3:
        return None
    answer = linprog(
        -direction,
        A_ub=np.vstack((jac, -jac)),
        b_ub=np.r_[limit + residual, limit - residual],
        bounds=(None, None),
        method="highs",
    )
    return max(0.0, float(-answer.fun)) if answer.success else None


def row_votes(a, z, layer, ids, axis, value):
    """One vote per other physical layer at a single native exposure."""
    strong = ids[abs(z["normal"][ids, axis]) > .80]
    support, opposed = [], []
    for other in np.unique(layer[strong]):
        ix = strong[layer[strong] == other]
        if len(ix) < 5 or np.ptp(a["uv"][ix], axis=0).max() < 48:
            continue
        shift = z["err"][ix] / z["normal"][ix, axis]
        center = np.median(shift)
        if np.mean(abs(shift - center) <= 1.5) >= .75 and abs(center) >= 1.:
            (support if center * value > 0 else opposed).append(str(other))
    return support, opposed


def spatial_response(f, a, c, z, before, physical):
    """Separate independent support, true geometric conflicts and unreadable rings.

    Endpoints, chord and whole band must agree at this exact exposure.
    Additional fitted materials may corroborate but never generate a target.
    """
    from . import ptz_autofit as auto

    n = len(c.pts)
    frame = a["frame"]
    labels = np.asarray([v["label"] for v in f.paths.values()])
    names = np.asarray([name.split(":")[0] for name in labels])
    layer = np.where(np.isin(a["family"], [3, 4]), "board", names[a["path"]])
    interesting = (abs(physical["signal"]) >= 3.5) & (physical["mass"] > 0)
    hot = np.flatnonzero(interesting)
    answer = np.zeros(len(interesting), bool)
    table = []
    if not len(hot):
        return answer, table
    offsets = np.argsort(frame, kind="stable")
    pos = np.r_[0, np.bincount(frame, minlength=n).cumsum()]
    # Independent native rows in one place, one time and one direction.
    index = defaultdict(list)
    for j in hot:
        index[int(physical["frame"][j]), str(physical["name"][j]), int(physical["axis"][j])].append(j)
    solids = auto.anchors(f, a, z)
    for (i, name, axis), ii in sorted(index.items()):
        idx = ii[0]
        group = physical["group"][idx]
        ring = f.paths[f.keys[int(physical["pid"][idx])]]["kind"] == 1 and axis == 0
        value = float(np.mean(physical["base"][ii])) if ring else float(physical["signal"][idx])
        if ring and len(ii) != 2:
            continue
        ids = offsets[pos[i] : pos[i + 1]]
        ids = ids[(layer[ids] != group) & ~a["fixed"][ids] & np.isfinite(z["err"][ids])]
        support, opposed = row_votes(a, z, layer, ids, axis, value)
        candidate = bool((physical["paired"][idx] or support) and not opposed)
        needed = max(0.0, abs(value) - (8.0 if ring else 4.0))
        bound = None
        anchors = ids[abs(z["err"][ids]) < 2.0]
        if needed and len(anchors) and (ring or candidate or name == "bottom"):
            v = np.vstack([solids["xyz"][anchors], physical["xyz"][ii]])
            _, J = curve.measured_frame(c, f, np.full(len(v), i), v)
            # Normalise the coordinates of the PTZ chart for rank and feasibility tests.
            J /= [np.exp(c.ctrl[i + 2, 2]), np.exp(c.ctrl[i + 2, 2]), 960.0]
            rows = np.einsum("ij,ijk->ik", z["normal"][anchors], J[: len(anchors)])
            direction = np.sign(value) * np.mean(J[len(anchors) :, axis], axis=0)
            bound = bounded_response(rows, z["err"][anchors], direction)
        blocked = bound is not None and bound < needed
        answer[ii] = candidate and not blocked
        if ring or name == "bottom" or candidate:
            table.append(
                dict(
                    pts=int(c.pts[i]),
                    material=name,
                    axis=axis,
                    signal=value,
                    needed=needed,
                    max_step=bound,
                    anchors=len(anchors),
                    support="|".join(support),
                    opposed="|".join(opposed),
                    paired=bool(physical["paired"][idx]),
                    outcome=(
                        "projection_conflict"
                        if blocked
                        else "opposed" if opposed else "candidate" if candidate else "single_source"
                    ),
                )
            )
    # Adjacent native exposures must agree in material, axis and sign.
    keep = np.zeros(len(answer), bool)
    for key, ii in index.items():
        i, name, axis = key
        if not answer[ii[0]]:
            continue
        for h in (-1, 1):
            jj = index.get((i + h, name, axis))
            if jj and answer[jj[0]] and physical["signal"][ii[0]] * physical["signal"][jj[0]] > 0:
                keep[ii] = True
    return keep, table


def response_trial(start, k, f, a, seed, c, before, diagnostic, result):
    """Separate the corroborated absolute candidate from the whole-shot motion repair."""
    from . import ptz_autofit as auto

    info, evidence, state = local_system(start, k, f, a, c, before, diagnostic, response=True)
    if state is None:
        return
    state["seed"] = seed
    trial = auto.variant(start, "response")
    path = auto.camera_path(trial, k).with_suffix(".sources.npz")
    save_arrays(path, **evidence, ledger_sha256=before["info"]["ledger"])
    result["response"] = dict(info, sha256=digest(path))
    scale = np.ones(len(c.pts))
    for name in ("response", "protected"):
        item, after, scale = local_trial(
            start, auto.variant(start, name), k, f, a, c, before, state, scale, digest(path)
        )
        if after is not None and item["decision"] == "accept" and item["newly_above"]:
            item["decision"] = "new_absolute_alarm"
        result["trials"][name] = item
        if item["decision"] == "accept" or after is None or name == "protected":
            break
        risk = isolate(c.pts, before, after)
        if not risk.any():
            break
        scale *= 1.0 - taper(maximum_filter1d(risk, 7), max(3, int(before["r"]["slow_steps"])))


def supported_windows(before, physical):
    """Bind a measured alarm to its own path, branch, direction and connected source times."""
    eligible = {"ice_offset", "rail_offset", "ring_contour", "ring_tips", "print"}
    frame = physical["frame"]
    pts = before["r"]["pts"]
    mask = np.zeros(len(frame), bool)
    rows = []
    blocked = defaultdict(set)
    for test in before.get("directions", ()):
        if test["outcome"] == "projection_conflict":
            blocked[test["material"], test["axis"]].add(int(test["pts"]))
    for r in before["tables"][2]:
        reason, name = r["reason"], r["material"]
        if r["level"] != "check" or reason not in eligible:
            continue
        axis = 0 if reason.startswith("ring") else 1
        if reason == "print":
            axis_name = name.rsplit("/", 1)[-1]
            if axis_name not in ("dx", "dy"):
                continue
            name, axis = name.split("/")[0], int(axis_name == "dy")
        if reason == "ice_offset":
            label, branch = name.rsplit("/", 1)
            name = label + "/" + str(("centre", "far", "near").index(branch))
        begin, end = np.searchsorted(pts, [r["first_pts"], r["last_pts"]])
        sign = np.sign(r["peak_px"])
        limit = 8. if reason.startswith("ring") else 4.
        if reason == "print":
            limit = before["alarm_px"]
        key = ((physical["name"] == name) & (physical["axis"] == axis)
               & (frame >= begin) & (frame <= end))
        take = key & (physical["mass"] > 0.) & (physical["signal"] * sign >= limit - .7)
        # Two independently remeasured groups must agree on the signed component.
        # A dense second rail grid is corroboration, never another physical group.
        take &= physical["paired"]
        conflicts = blocked.get((name, axis), set())
        excludes = np.isin(pts[frame], list(conflicts)) if conflicts else np.zeros(len(frame), bool)
        rejected = len(np.unique(frame[take & excludes]))
        take &= ~excludes
        if reason == "print":
            confirmed = before.get("confirmed_print", {}).get(r["material"], set())
            take &= np.isin(pts[frame], list(confirmed))
        if reason == "rail_offset":
            for i in np.unique(frame[take]):
                witness = before["secondary"].get((reason, name, int(pts[i])))
                if witness is None or sign * witness[0] < 3.0:
                    take[frame == i] = False
        repeated = np.bincount(frame[take], minlength=len(pts)) > 0
        if reason in ("ring_contour", "ring_tips"):
            # Direct tip pairs and the chord have already passed the independent band check.
            near = ((physical["name"] == name) & (physical["axis"] == axis) & ~excludes
                    & (physical["signal"] * sign >= 4.) & physical["paired"])
            repeated |= np.bincount(frame[near], minlength=len(pts)) >= 2
        adjacent = np.r_[False, repeated[:-1]] | np.r_[repeated[1:], False]
        take &= adjacent[frame]
        coverage = len(np.unique(frame[take]))
        # Keep the failed units visible even if they yield no executable camera step.
        outcome = "conflict" if rejected else "no_consensus"
        if coverage:
            outcome = "candidate"
            mask |= take
        # Record the support of each connected run. No synthetic readings span holes.
        for run in runs(np.bincount(frame[take], minlength=len(pts)) > 0) if coverage else [None]:
            start, stop = (begin, end) if run is None else (run[0], run[-1])
            width = max(5, int(before["r"].get("slow_steps", 5)))
            domain = np.zeros(len(pts), bool)
            if run is not None:
                domain[run] = True
            support = np.flatnonzero(np.pad(taper(maximum_filter1d(domain, 5), width), (2,2), mode="edge"))
            rows.append(dict(material=r["material"], reason=reason, first_pts=int(pts[start]),
                             alarm_first=int(r["first_pts"]), alarm_last=int(r["last_pts"]),
                             blocked_exposures=rejected, axis=axis, last_pts=int(pts[stop]),
                             first_control=int(support[0]) if len(support) else None,
                             last_control=int(support[-1]) if len(support) else None,
                             exposures=len(run) if run is not None else 0, outcome=outcome))
    return mask, rows


def disputed_stations(f, a, before):
    """Opposed, well-supported layers get an additional bound at the original station."""
    frame = a["frame"]
    pts = before["r"]["pts"]
    limits = defaultdict(set)
    for r in before.get("directions", ()):
        if r["opposed"]:
            for layer in r["opposed"].split("|"):
                limits[layer].add(int(r["pts"]))
    mask = np.zeros(len(frame), bool)
    if limits:
        labels = np.array([v["label"].split(":")[0] for v in f.paths.values()])
        layer = np.where(np.isin(a["family"], [3, 4]), "board", labels[a["path"]])
        for key, times in limits.items():
            mask |= (layer == key) & np.isin(pts[frame], list(times))
    return mask


def window_system(start, k, f, a, c, before, physical, take, z):
    """Joint spatial correction over the original cubic knots with fixed image guards."""
    from . import ptz_autofit as auto
    from .ptz_candidate import active_limits

    m = {key: value[take] for key, value in physical.items()}
    idx, pairs, _ = auto.shot_flow(start, k, c)
    tracks = curve.reconstruction_tracks(idx, pairs, c)
    if not tracks["visible"].any():
        return None
    H, g, mag = curve.drift_system(c, c, f, tracks, weight=.45)
    n = len(c.pts)
    active = np.bincount(m["frame"], minlength=n) > 0
    shoulder = taper(maximum_filter1d(active, 5), max(5, int(before["r"]["slow_steps"])))
    reach = np.pad(shoulder, (2, 2), mode="edge")
    first = nav.difference(len(c.ctrl))
    second = nav.difference(len(c.ctrl)-1) @ first
    H += 2.5 * (first.T @ first) + .08 * (second.T @ second)
    H += sparse.diags(np.repeat(.01 + 2.5 * (1. - reach)**2, 3))
    original = auto.anchors(f, a, z)
    require((original["mass"] > 0).all(), "window observation weight")
    limits = list(active_limits(before, c, f, mag))
    opposed = disputed_stations(f, a, before)
    restricted = np.r_[opposed, opposed[a["fixed"]]]
    for label, A, e, mass, _ in curve.absolute_rows(c, c, f, mag, [("source", original), ("target", m)]):
        if label == "source":
            # This packet already contributed to the full fit. Retain its station and
            # leverage without restarting a global drift of otherwise settled materials.
            w = .025 * mass / (1. + (e / 3.)**2)
            H += A.T.multiply(w) @ A
            g += A.T @ (w * np.clip(e, -3, 3) * .1)
            cap = abs(e) + .68
            limits.append((A, e, cap, 3. * mass))
            if restricted.any():
                limits.append((A[restricted], e[restricted], abs(e[restricted]) + .15,
                               np.maximum(.1, mass[restricted] * 12.)))
        else:
            frame = m["frame"]
            w = mass / np.maximum(1., np.bincount(frame, mass)[frame])
            # Correct coherent displacement, not eccentricity of the two tips.
            error = -np.clip(m["signal"], -1., 1.)
            H += A.T.multiply(w) @ A
            g += A.T @ (w * error)
    x = curve.bounded_drift(H, g, limits, steps=6).reshape(-1, 3)
    require(np.isfinite(x).all(), "nonfinite window correction")
    x *= (reach * np.minimum(1., .92 / np.maximum(1.e-9, np.linalg.norm(x, axis=1))))[:, None]
    return dict(delta=x/mag, x=x, hold=curve.plateaus(tracks), active=active, opposed=opposed)


def combine_local(coarse, incumbent, state, scale):
    """Add a compact correction to a verified continuous curve, preserving its time origin."""
    from dataclasses import replace

    adjustment = replace(coarse, ctrl=state["delta"] * np.pad(scale, (2, 2), mode="edge")[:, None])
    old = incumbent
    require(np.array_equal(old.pts, coarse.pts) and np.array_equal(old.rig, coarse.rig)
            and old.first == coarse.first, "incompatible local selection")
    if state["hold"].any():
        adjustment = curve.bisect(curve.bisect(adjustment))
        adjustment = replace(adjustment, ctrl=curve.hold_basis(adjustment, adjustment.ctrl, state["hold"]))
    while adjustment.dt > old.dt * (1.+1.e-7):
        adjustment = curve.bisect(adjustment)
    while old.dt > adjustment.dt * (1.+1.e-7):
        old = curve.bisect(old)
    require(adjustment.ctrl.shape == old.ctrl.shape and old.dt == adjustment.dt, "non-nested splines")
    return replace(old, ctrl=old.ctrl + adjustment.ctrl)


def window_guard(cold, parent, proposed, opposed):
    """Charge a compact update only for risk added on the same physical station.

    A pre-existing overrun remains in the audit. Never let it grow, even if a
    different material improves. Exact threshold crossings remain inclusive.
    """
    old, base, new = map(np.abs, (cold, parent, proposed))
    require(old.shape == base.shape == new.shape == opposed.shape and
            all(np.isfinite(x).all() for x in (old, base, new)), "invalid local station comparison")
    crossed = (old < 2.) & (new >= 4.) & ((base < 4.) | (new > base + 1.e-8))
    cap = np.minimum(old, base) + .25
    worsened = opposed & (new > cap) & ((base <= cap) | (new > base + 1.e-8))
    return crossed | worsened


def window_candidate(w, k, f, a, seed, c, before, result, incumbent, consider):
    """Retain the current winner. Generate another joint step and isolate only failing spans."""
    from . import ptz_autofit as auto
    from .ptz_candidate import guard_frames
    from .ptz_local_zoom import station_replay
    from ..review.ptz_comparison import replace_camera
    from ..review.ptz_batch import raw_values
    from ..review.ptz_report import csv_file

    state0, _, _ = material_evidence(f, a, before)
    if state0 is None:
        return
    from .ptz_candidate import verify_print_units
    verify_print_units(w, k, f, c, before, state0, result)
    take, windows = supported_windows(before, state0)
    if not windows:
        return
    start = auto.variant(w, "initial")
    root = start["solution"].parent
    record = auto.camera_path(auto.variant(w, "windows"), k).with_suffix(".units.csv")
    csv_file(record, windows)
    result["units"] = dict(total=len(windows), candidates=sum(x["outcome"] == "candidate" for x in windows),
                           sha256=digest(record), incumbent=incumbent)
    if not take.any():
        return
    z = replay.arrays(auto.camera_path(start, k))
    state = window_system(start, k, f, a, c, before, state0, take, z)
    if state is None:
        return
    current = replace_camera(root / incumbent / (k+".npz"))
    disputed = state["opposed"]
    result["units"]["protected_rows"] = int(disputed.sum())
    parent_err = station_replay(f, a, current, z["station"])["err"]
    info = result["initial"] if incumbent == "initial" else result["trials"][incumbent]["verification"]
    old = raw_values(root, k, incumbent, info, before["alarm_px"])
    raised = np.ones(len(c.pts))
    active = state["active"]
    logged = []
    save_arrays(record.with_suffix(".npz"), pts=c.pts, active=active, delta=state["delta"],
                candidate=take, parent=info["camera"], initial=result["initial"]["camera"])
    for label in ("windows", "windows_isolated"):
        dest = auto.variant(w, label)
        risk = np.zeros(len(c.pts), bool)
        for gain in (1., .5, .25):
            if not (active & (raised > 0.)).any():
                return
            scale = gain * raised
            cam = combine_local(c, current, state, scale)
            if auto.model_samples(cam, f)["invalid"].any():
                continue
            new = station_replay(f, a, cam, z["station"])
            risk = np.zeros(len(c.pts), bool)
            added = window_guard(z["err"], parent_err, new["err"], disputed)
            risk[a["frame"][added]] = True
            risk[guard_frames(before, cam, f)] = True
            guards = auto.material_guard(a, z["err"], new["err"], c.pts)
            mv = replay.motion(start, k, cam, f)
            risk |= remove_failed(c.pts, before, guards, mv)
            old_flow = before["r"]["flow_median"]
            flow = mv["flow_median"]
            blocked = (np.nanmean(flow**2) >= np.nanmean(old_flow**2)
                       or np.nanpercentile(flow, 95) > np.nanpercentile(old_flow, 95))
            logged.append(dict(gain=gain, blocked=bool(blocked), risk_pts=c.pts[risk].tolist(), guards=guards))
            if not blocked and not guards and not risk.any():
                break
        else:
            result["trials"][label] = dict(decision="window_precheck", attempts=list(logged))
            continue_step = (label == "windows" and risk.any())
            if not continue_step:
                return
            raised *= 1. - taper(maximum_filter1d(risk, 7), 5)
            continue
        path = auto.camera_path(dest, k)
        obj = dict(z, **new)
        obj.update(ctrl=cam.ctrl, first=cam.first, dt=cam.dt, local_gain=scale,
                   adjusted_indices=np.flatnonzero(np.any(state["delta"] != 0, axis=1)
                                                   & (np.pad(scale, (2,2), mode="edge") > 0)),
                   parent_camera=info["camera"], window_units=digest(record))
        save_arrays(path, **obj)
        item, after = auto.check_trial(w, k, f, a, seed, c, before, dest,
                                       dict(parent=incumbent, attempts=list(logged)))
        result["trials"][label] = item
        if after is None:
            break
        values = auto.signals(after)
        diff = auto.compare_values(old, values)
        if item["decision"] == "accept":
            if diff["missing"] or diff["new"] or diff["regressions"] or diff["excess_gain"] < 0:
                item["decision"] = "incumbent_regression"
            elif not diff["recovered"]:
                item["decision"] = "no_local_recovery"
            else:
                consider(label, item, values)
        if item["decision"] == "accept" or label == "windows_isolated":
            break
        risk = isolate(c.pts, before, after)
        for addr in diff["missing"] + diff["new"] + [r["address"] for r in diff["regressions"]]:
            risk[np.searchsorted(c.pts, addr[2])] = True
        for row in item.get("secondary", {}).get("severe", ()):
            risk |= (c.pts >= row["first_pts"]) & (c.pts <= row["last_pts"])
        if not risk.any():
            break
        raised *= 1. - taper(maximum_filter1d(risk, 7), 5)
