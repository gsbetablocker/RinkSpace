"""Cold reconstruction selection. Keep the fitted packet immutable throughout."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil

import cv2
import numpy as np

from .. import ptz_storage
from . import ptz_candidate as candidate_policy, ptz_curve_repair as repair
from .ptz_experiment import save_arrays
from .ptz_resection import shot_flow
from ..review import ptz_ice as ice, ptz_print_groups as ink, ptz_replay as replay, ptz_visual_check as visual
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import batches, field, house_centers, residuals
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_pixels import model_samples
from ..review.ptz_report import csv_file


def camera_path(w, k):
    return w["out"] / w["solution"] / (k + ".npz")


def variant(w, name):
    sub = w.get("automatic_path", w["out"] / "automatic") / name
    sub.mkdir(parents=True, exist_ok=True)
    return dict(w, solution=sub)


def readings(w, k, f, a, c, r, cur, records):
    """Same alarms as the publication path, including the independent word reader."""
    from ..review.ptz_short_side import validate

    history = [("windows.csv", v) for v in records if v["flag"] != "recovery"]
    if "side_sha256" in a:
        _, alerts = validate(w, k, c, a, cur, r["flow_median"])
        history.extend(("short_side_alerts.csv", v) for v in alerts)
    if "flanks_sha256" in a:
        ice.extra_rows(w, k, a, "flanks")
        pairs = ice.paired_flanks(ice.flank_records(w, k, f, c, a))
        history.extend(("flank_pairs.csv", v) for v in pairs)
    values = {}
    if w.get("print_groups"):
        spec = w["print_groups"]
        by_region = defaultdict(list)
        words = ink.scan(w, k, c)
        regions = ink.regions(f, a, cur)
        for v in words:
            if v["status"] == "ok":
                by_region["template", v["label"], v["word"], v["part"]].append(v)
        for v in regions:
            by_region["strokes", v["label"], "", str(v["zone"])].append(v)
        lookback = max(1, round(0.2 * w["tb"][1] / (w["step"] * w["tb"][0])))
        alerts = ink.alarms(k, c.pts, w["step"], spec, by_region, lookback)
        history.extend(("print_alerts.csv", v) for v in alerts)
        r["x_weak"] = ink.coverage(a, len(c.pts), spec["min_spread_px"])["weak"]
        values.update(words=words, regions=regions)
    return history, values


def inspect(w, k, f, a, seed, c):
    """Recompute the observation, exposure, intermediate and raw pixel checks."""
    from .ptz_resection import lens_domain

    r, cur, records = replay.check(w, k, probe=(a, seed, c, f))
    if len(c.rig) in (43, 57):
        r["protected_zoom"] = len(c.rig) == 57
        zoom = np.exp(r["ptz"][:, :, 2])
        r["lens_margin"] = lens_domain(c.rig, zoom.ravel())[0].reshape(zoom.shape)
    previous, extra = readings(w, k, f, a, c, r, cur, records)
    cfg = visual.policy(w)
    q, rail = visual.source_scan(w, k, f, c, cfg)
    counts, tables = visual.assess(w, k, f, a, q, rail, r, previous)
    path = camera_path(w, k)
    ledger = path.with_suffix(".pixels.npz")
    visual.save_scan(
        ledger,
        q,
        rail,
        camera_sha256=r["camera_sha256"],
        source_sha256=w["source_sha256"],
        field_sha256=w["field"],
        mask_sha256=digest(w["mask"]),
        tb_clock=w["tb"],
        policy_sha256=cfg["sha256"] if cfg else "",
        reversal_delta=r["reversal_delta"],
        reversal_alarm=r["reversal_alarm"],
        **extra,
    )
    for name, rows in zip(("exposures", "intervals", "windows", "materials", "contours"), tables):
        csv_file(path.with_suffix("." + name + ".csv"), rows, fields=None if rows else ["shot", "pts"])
    info = dict(
        camera=r["camera_sha256"],
        ledger=digest(ledger),
        counts=counts,
        p95_px=float(np.percentile(abs(r["final"]), 95)),
        observations=len(r["final"]),
        flow=replay.summary(r["flow_median"][np.isfinite(r["flow_median"])]),
        midpoint=replay.summary(r["mid"][:-1]),
    )
    print(
        k,
        w["solution"],
        "raw checks",
        counts["check"],
        "weak",
        counts["weak"],
        "p95",
        round(info["p95_px"], 3),
        flush=True,
    )
    return dict(
        info=info,
        q=q,
        rail=rail,
        tables=tables,
        r=r,
        extra=extra,
        alarm_px=(w.get("print_groups") or {}).get("alarm_px", 4.0),
    )


def physical_rows(f, frame, pid, station, uv, normal, mass, base):
    xyz = np.empty((len(frame), 3))
    for ix in batches(dict(path=pid, keep=np.ones(len(frame), bool))):
        xyz[ix] = f.at(f.keys[pid[ix[0]]], station[ix])[0]
    require((pid >= 0).all() and np.isfinite(xyz).all(), "invalid material address")
    return dict(frame=frame, xyz=xyz, uv=uv, n=normal, mass=mass, base=base)


def ring_disagreement(left, right, chord1, chord2, band):
    """Independent tip pair, chord and contour must all identify the same signed offset."""
    centre, chord = .5 * (left + right), .5 * (chord1 + chord2)
    if band is None or not np.isfinite([left, right, chord1, chord2, band]).all():
        return "no_contour"
    if max(abs(centre - band), abs(chord - band)) > 5. or min(abs(centre), abs(chord), abs(band)) < 4.:
        return "disagreement_or_small"
    if left * right <= 0 or centre * band <= 0 or centre * chord <= 0:
        return "direction"
    return None


def supplement(f, a, before):
    """A whole band can raise a case. Only verifiable pixel addresses can move a PTZ."""
    q = before["q"]
    paths = {v["label"]: j for j, v in enumerate(f.paths.values())}
    reads, rejected = [], Counter()
    columns, decision = ice.select_columns(q, a)
    evidence = dict(column_decision=decision)
    if columns is not None and (decision == 0).any():
        v = {h: b[decision == 0] for h, b in columns.items()}
        frame = v["frame"]
        pid = np.array([paths[q["labels"][i]] for i in v["pid"]])
        slope = v["slope"]
        normal = np.c_[-slope, np.ones(len(frame))] / np.hypot(slope, 1)[:, None]
        uv = np.c_[v["x"], v["y"]]
        mass = 1.0 / np.bincount(frame)[frame]
        reads.append(
            (
                "columns",
                physical_rows(
                    f,
                    frame,
                    pid,
                    v["station"],
                    uv,
                    normal,
                    mass,
                    v["y"] - q["y"][v["index"], (v["branch"] == 2).astype(int)],
                ),
            )
        )
    centres = {
        (r["pts"], r["material"]): r["dx_px"] for r in before["tables"][4] if r["decision"] == "measured"
    }
    use = set()
    for i, pid, left, right, chord1, chord2 in q.get("tip_pairs", ()):
        j, p = int(i), int(pid)
        band = centres.get((q["pts"][j], q["band_labels"][p]))
        issue = ring_disagreement(left, right, chord1, chord2, band)
        if issue:
            rejected[issue] += 1
        else:
            use.add((j, p))
    ids = [
        i
        for i, r in enumerate(q.get("tips", ()))
        if (int(r[0]), int(r[9])) in use and q["tip_reason"][i] == "direct"
    ]
    require(len(ids) == len(use) * 2, "incomplete tip confirmation")
    evidence.update(tip_index=np.array(ids, int))
    if ids:
        rows = q["tips"][ids]
        frame, pid = rows[:, [0, 9]].astype(int).T
        uv = rows[:, 3:5] + rows[:, 10:12]
        normal = np.tile([1.0, 0.0], (len(ids), 1))
        mass = 1.0 / np.bincount(frame)[frame]
        reads.append(("tips", physical_rows(f, frame, pid, rows[:, 2], uv, normal, mass, rows[:, 10])))
    return reads, evidence, dict(rejected)


def anchors(f, a, z):
    """All original rows retain positive mass. Balance layers for the corrective step."""
    frame = a["frame"]
    layers = np.select([a["family"] == 5, np.isin(a["family"], [3, 4]), a["family"] == 7], [1, 2, 3])
    group = frame * 4 + layers
    influence = a["weight"] ** 2
    mass = influence / np.bincount(group, influence)[group]
    rows = physical_rows(f, frame, a["path"], z["station"], a["uv"], z["normal"].copy(), mass, z["err"])
    fixed = np.flatnonzero(a["fixed"])
    if len(fixed):
        # A two-coordinate landmark contributes both axes, including zero-error observations.
        rows["n"][fixed] = [1.0, 0.0]
        for key, col in rows.items():
            rows[key] = np.concatenate((col, col[fixed]))
        rows["n"][len(frame) :] = [0.0, 1.0]
    return rows


def solve_pixels(w, trial, k, f, a, c, before):
    reads, evidence, rejected = supplement(f, a, before)
    path = camera_path(trial, k)
    save_arrays(path.with_suffix(".observations.npz"), **evidence, ledger_sha256=before["info"]["ledger"])
    info = dict(supplements={name: len(r["frame"]) for name, r in reads}, rejected=rejected)
    if not reads:
        return dict(info, decision="no_supported_supplement")
    z = replay.arrays(camera_path(w, k))
    i, pairs, _ = shot_flow(w, k, c)
    rec = repair.reconstruction_tracks(i, pairs, c)
    if not rec["visible"].any():
        return dict(info, decision="no_motion_support")
    materials = [("original", anchors(f, a, z)), *reads]
    weights = dict(original=0.4, tips=0.25, columns=0.25)
    bounds = dict(original=(2.0, 0.45, 8.0))
    for proposal in before.get("witnesses", ()):
        key = "guard_" + proposal["name"]
        materials.append((key, proposal["rows"]))
        weights[key] = 0.0
        bounds[key] = (2.0, 0.45, 8.0)
    held = repair.plateaus(rec)
    # A held pair needs disjoint cubic supports around adjacent centres.
    # Subdivision preserves the camera and every source sample. Keep the
    # correction unknowns on the original lattice, as in row_model().
    base = repair.bisect(repair.bisect(c)) if held.any() else c
    if held.any():
        info["held_pts"] = c.pts[:-1][held].tolist()
    new, step = repair.drift(
        base,
        c,
        f,
        rec,
        held,
        anchor=0.045,
        bend=0.008,
        weight=0.45,
        materials=materials,
        landmarks=dict(weights=weights, width=3.0),
        bounds=bounds,
    )
    if model_samples(new, f)["invalid"].any():
        return dict(info, decision="invalid_projection")
    r = corrective_residuals(f, a, new, z)
    z.update(
        ctrl=new.ctrl,
        first=new.first,
        dt=new.dt,
        station=r["s"],
        normal=r["normal"],
        duv=r["duv"],
        err=r["err"],
        supplement_sha256=digest(path.with_suffix(".observations.npz")),
        correction=step,
    )
    save_arrays(path, **z)
    return dict(info, decision="candidate")


def material_guard(a, old, new, pts):
    """Match every fit row. Compare layer tails and short local runs of one path."""
    u, v = abs(old), abs(new)
    require(len(u) == len(v) == len(a["frame"]) and np.isfinite(u).all(), "different fit support")
    if not np.isfinite(v).all():
        return [dict(reason="nonfinite")]
    regressions = []
    for name, ids in (
        ("all", range(8)),
        ("ice", [0, 1, 2, 6]),
        ("board", [3, 4]),
        ("print", [5]),
        ("cross", [7]),
    ):
        m = np.isin(a["family"], list(ids))
        if m.any():
            p = np.percentile(v[m], 95) - np.percentile(u[m], 95)
            rms = np.sqrt(np.mean(v[m] ** 2)) - np.sqrt(np.mean(u[m] ** 2))
            if p > 0.25 or rms > 0.12:
                regressions.append(dict(reason="layer", layer=name, p95_delta=p, rms_delta=rms))
    # The weight of a small word or a short arc can vanish in an event percentile.
    n = len(pts)
    address = a["path"].astype(np.int64) * n + a["frame"]
    key, cell = np.unique(address, return_inverse=True)
    cnt = np.bincount(cell)
    first, last = [np.bincount(cell, z) / cnt for z in (u, v)]
    changed = (last > first + 1.0) | ((first <= 2.0) & (last >= 4.0))
    ids = np.flatnonzero(changed)
    cuts = (np.diff(key[ids]) != 1) | (np.diff(key[ids] // n) != 0)
    for run in np.split(ids, np.flatnonzero(cuts) + 1):
        if not len(run):
            continue
        i = run[np.argmax(last[run] - first[run])]
        if len(run) >= 3 or last[i] - first[i] >= 3.0:
            regressions.append(
                dict(
                    reason="local",
                    path=int(key[i] // n),
                    first_pts=pts[key[run[0]] % n],
                    last_pts=pts[key[run[-1]] % n],
                    peak_pts=pts[key[i] % n],
                    before=first[i],
                    after=last[i],
                )
            )
    return regressions


def signals(state):
    """Independent evidence keyed by material, branch and exact native address."""
    q, r, extra = state["q"], state["r"], state["extra"]
    frames, intervals, _, columns, contours = state["tables"]
    values = {}

    def add(kind, label, t, x, threshold):
        if x is not None and np.isfinite(x):
            key = kind, str(label), int(t)
            require(key not in values, "duplicate native measurement " + str(key))
            values[key] = (float(x), threshold)

    for row in frames:
        for kind, name in (("blue_px", "top"), ("yellow_px", "bottom")):
            add("rail_offset", name, row["pts"], row[kind], 4.0)
        add("row_p95", "", row["pts"], row["p95_px"], 8.0)
    for row in intervals:
        if not row["weak"]:
            add("flow", "", row["pts"], row["flow_px"], 1.5)
        add("drift", "", row["pts"], row["drift_px"], 1.0)
    for i, sector in np.argwhere(np.isfinite(r["reversal_delta"])):
        label = ("left", "middle", "right")[sector // 2] + "." + "xy"[sector % 2]
        value = r["reversal_delta"][i, sector] if r["reversal_alarm"][i, sector] else 0.0
        add("reversal", label, r["pts"][i], value, 0.9)
    for row in columns:
        name = row["label"] + "/" + row["branch"]
        add("ice_offset", name, row["pts"], row["ice_px"], 4.0)
        add("ice_vs_blue", name, row["pts"], row["relative_px"], 4.0)
    for row in contours:
        if row["decision"] == "measured":
            add("ring_contour", row["material"], row["pts"], row["dx_px"], 8.0)
    for i, p, left, right, *_ in q.get("tip_pairs", ()):
        add("ring_tips", q["band_labels"][int(p)], q["pts"][int(i)], (left + right) / 2.0, 8.0)
    for v in extra.get("words", ()):
        if v["status"] == "ok":
            for axis in ("dx", "dy"):
                label = "/".join([v["label"], v["word"], v["part"], axis])
                add("print", label, r["pts"][v["frame"]], v[axis], state["alarm_px"])
    return values


def compare_values(before, after):
    """A lost alarm without a matched measurement is never a repair."""
    missing, regression, fixed, new = [], [], [], []
    score = 0.0
    for addr, (x, limit) in before.items():
        if addr not in after:
            if abs(x) >= limit:
                missing.append(addr)
            continue
        y = after[addr][0]
        gain = abs(x) - abs(y)
        if abs(x) >= limit and abs(y) < limit:
            fixed.append(addr)
        if abs(x) < limit <= abs(y):
            new.append(addr)
        # One-pixel material tails, quarter-pixel relative motion tails.
        tol = 0.25 if addr[0] in ("flow", "drift", "reversal") else 1.0
        if abs(y) >= limit and gain < -tol:
            regression.append(dict(address=list(addr), before=x, after=y))
        score += max(0.0, abs(x) / limit - 1.0) - max(0.0, abs(y) / limit - 1.0)
    return dict(missing=missing, regressions=regression, recovered=fixed, new=new, excess_gain=score)


def selection(before, after):
    """Conservative choice across independent source readings, movement and weak support."""
    a, b = before["r"], after["r"]
    require(np.array_equal(a["pts"], b["pts"]), "different trial clock")
    old = signals(before)
    new = signals(after)
    change = compare_values(old, new)
    outcomes = dict(
        recovered=len(change["recovered"]),
        lost=len(change["missing"]),
        newly_above=len(change["new"]),
        excess_gain=change["excess_gain"],
        regressions=change["regressions"],
    )

    def deny(reason):
        return dict(outcomes, decision=reason)

    risk = candidate_policy.lineage_guard(before, new)
    if risk:
        outcomes["witness_risk"] = risk
        return deny("witness_regression")
    if a.get("protected_zoom"):
        if np.any((abs(a["final"]) < 2.0) & (abs(b["final"]) >= 4.0)):
            return deny("protected_pixel")
        if np.nanmax(a["flow_median"]) <= 1.5 and np.nanmax(b["flow_median"]) > 1.5:
            return deny("protected_motion")
    if change["regressions"]:
        return deny("source_regression")
    if np.any(a["flow_valid"] & ~b["flow_valid"]):
        return deny("flow_support")
    if "lens_margin" in a and np.any((a["lens_margin"] >= 0.35) & (b["lens_margin"] < 0.35)):
        return deny("lens_domain")
    for reason in (
        "flow",
        "drift",
        "reversal",
        "ice_vs_blue",
        "ice_offset",
        "rail_offset",
        "ring_contour",
        "ring_tips",
        "print",
        "row_p95",
    ):

        def unresolved(values):
            return {k for k, (v, lim) in values.items() if k[0] == reason and abs(v) >= lim}

        prev, now = unresolved(old), unresolved(new)
        if len(now | (prev - new.keys())) > len(prev):
            return deny("more_" + reason)
    if change["missing"]:
        return deny("lost_source_alarm")
    # A smaller count is insufficient when a previously correct region has
    # become a new sustained failure of a different material.
    for window in after["tables"][2]:
        if window["level"] != "check" or (window["exposures"] < 3 and window["reason"] != "reversal"):
            continue
        if not any(
            row["reason"] == window["reason"]
            and row["material"] == window["material"]
            and row["first_pts"] <= window["last_pts"]
            and row["last_pts"] >= window["first_pts"]
            for row in before["tables"][2]
        ):
            return deny("new_local_alarm")
    old_flow, new_flow = (s["info"]["flow"] for s in (before, after))
    if (
        not old_flow["n"]
        or new_flow["n"] < old_flow["n"]
        or new_flow["p95"] > old_flow["p95"]
        or new_flow["rms"] >= old_flow["rms"]
    ):
        return deny("motion_tail")
    if outcomes["excess_gain"] < 0.0:
        return deny("source_tail")
    if not outcomes["recovered"] and old_flow["rms"] - new_flow["rms"] < 0.01:
        return deny("no_gain")
    if after["info"]["counts"]["check"] > before["info"]["counts"]["check"]:
        return deny("more_flagged_exposures")
    return dict(outcomes, decision="accept")


def check_trial(w, k, f, a, seed, c, before, trial, result, *, shared_rig=None):
    """Never pay for a second native scan to approve a known bad fit."""
    from ..review.ptz_admission import load_camera

    path = camera_path(trial, k)
    candidate = load_camera(trial, k, seed, trial["solution"])
    require(
        np.array_equal(candidate.rig, c.rig if shared_rig is None else shared_rig)
        and np.array_equal(candidate.pts, c.pts) and np.array_equal(candidate.time,c.time),
        "repair changed rig or clock",
    )
    with np.load(path) as z:
        require(str(z["data_sha256"]) == digest(w["out"] / (k + "_final_data.npz")), "trial observations")
        regressions = material_guard(a, before["r"]["final"], z["err"], c.pts)
    if regressions:
        return dict(result, decision="material_regression", regressions=regressions), None
    # A rejected candidate can never be selected by losing an independent
    # pixel read. Test the cheaper, necessary pair condition first.
    mv = replay.motion(trial, k, candidate, f)
    previous = before["r"]
    old, flow = previous["flow_median"], mv["flow_median"]
    ok = np.isfinite(old)
    if not ok.any() or np.any(previous["flow_valid"] & ~mv["flow_valid"]) or not np.isfinite(flow[ok]).all():
        return dict(result, decision="flow_support"), None
    if (
        np.any((flow[ok] > 2.0) & (flow[ok] > old[ok]))
        or np.percentile(flow[ok], 95) > np.percentile(old[ok], 95)
        or np.mean(flow[ok] ** 2) >= np.mean(old[ok] ** 2)
    ):
        return dict(result, decision="motion_tail"), None
    blocked_frames = candidate_policy.guard_frames(before, candidate, f)
    if len(blocked_frames):
        return dict(result, decision="witness_projection", risk_pts=c.pts[blocked_frames].tolist()), None
    after = inspect(trial, k, f, a, seed, candidate)
    decision = selection(before, after)
    return dict(result, **decision, verification=after["info"]), after


def corrective_residuals(f, a, c, z):
    # A sliding-station restart at the raw profile can jump to a different
    # glyph. Keep the post-bundle physical station for a lens-protected shot.
    if bool(z.get("protected_zoom", False)):
        from .ptz_local_zoom import station_replay

        rows = station_replay(f, a, c, z["station"])
        return dict(rows, s=rows["station"])
    return residuals(f, a, c, init=z["station"], guard_print=True, guard_ring=True)


def local_motion(initial, motion, target, k, f, a, c, before):
    """Retry a blocked global step only where real background pairs show a jump.

    The blend is on knots of the same cubic curve after exact subdivision.
    Its shoulders span one drift window. No edits across camera cuts.
    """
    from dataclasses import replace

    z = replay.arrays(camera_path(initial, k))
    trial = replay.arrays(camera_path(motion, k))
    old, new = trial["original_flow"], trial["trial_flow"]
    _, drift, alarm = visual.motion_flags(before["r"])
    supported = (alarm | trial["motion_jumps"]) & np.isfinite(new) & (old > new)
    take = np.flatnonzero(supported)
    if not len(take):
        return {"decision": "no_supported_jump"}
    coarse = c
    while coarse.dt > float(trial["trial_dt"]) * (1.0 + 1.0e-7):
        coarse = repair.bisect(coarse)
    require(
        coarse.dt == float(trial["trial_dt"])
        and coarse.first == float(trial["trial_first"])
        and coarse.ctrl.shape == trial["trial_ctrl"].shape,
        "incompatible jump correction basis",
    )
    times = coarse.first + np.arange(len(coarse.ctrl)) * coarse.dt
    length = np.where(drift[take] > 1.0, int(before["r"]["slow_steps"]), 1)
    extent = int(before["r"]["slow_steps"]) * (c.time[1] - c.time[0])
    mix = np.zeros(len(times))
    for j, span in zip(take, length):
        d = np.maximum(c.time[j] - times, times - c.time[j + span])
        mix = np.maximum(mix, 0.5 + 0.5 * np.cos(np.pi * np.clip((d - 2 * coarse.dt) / extent, 0.0, 1.0)))
    cc = replace(coarse, ctrl=coarse.ctrl + mix[:, None] * (trial["trial_ctrl"] - coarse.ctrl))
    if model_samples(cc, f)["invalid"].any():
        return {"decision": "invalid_projection"}
    rows = corrective_residuals(f, a, cc, z)
    flows = replay.motion(initial, k, cc, f)
    decision = repair.motion_decision(old, flows["flow_median"], z["err"], rows["err"], a["family"])
    if decision != "apply":
        return dict(decision=decision, intervals=len(take))
    z.update(
        ctrl=cc.ctrl,
        first=cc.first,
        dt=cc.dt,
        station=rows["s"],
        normal=rows["normal"],
        duv=rows["duv"],
        err=rows["err"],
        local_intervals=take,
        local_knot_weight=mix,
        motion_source_sha256=digest(camera_path(motion, k)),
    )
    save_arrays(camera_path(target, k), **z)
    return dict(decision="candidate", intervals=len(take))


def limit_motion(initial, motion, target, k, f, a, c, before):
    """If the global trajectory drifted, retain only rapid corrections at measured anomalies."""
    from dataclasses import replace
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from .ptz_curve_repair import spline_basis

    r = before["r"]
    _, _, alarm = visual.motion_flags(r)
    hot = r["reversal_alarm"].any(1)
    hot[:-1] |= alarm
    hot[1:] |= alarm
    if not hot.any():
        return dict(decision="no_supported_jump")
    trial = replay.arrays(camera_path(motion, k))
    moved = replace(c, ctrl=trial["trial_ctrl"], first=float(trial["trial_first"]), dt=float(trial["trial_dt"]))
    # Centres are evaluated at original exposure times. Filter the proposed edit,
    # never the camera pan or the native exposure clock.
    prior = spline_basis(c, c.time) @ c.ctrl
    displacement = spline_basis(moved, c.time) @ moved.ctrl - prior
    width = max(1, int(r["slow_steps"]))
    high = displacement - gaussian_filter1d(displacement, width / 2.0, axis=0, mode="nearest")
    scale = np.c_[np.exp(prior[:, 2]), np.exp(prior[:, 2]), np.full(len(prior), 1100.0)]
    # Bound the change in the angular and zoom components jointly. Apply on the
    # existing control lattice so the support remains local, including row times.
    norm = np.linalg.norm(high * scale, axis=1)
    fade = np.zeros(len(hot))
    for j in range(width):
        fade = np.maximum(fade, maximum_filter1d(hot, 2 * j + 1) * (0.5 + 0.5 * np.cos(np.pi * j / width)))
    delta = high * (fade / np.maximum(1.0, norm / 0.65))[:, None]
    if np.max(norm * fade) < 0.1:
        return dict(decision="no_resolved_change")
    require(
        len(c.ctrl) == len(c.pts) + 4 and np.allclose(c.first + np.arange(2, len(c.ctrl) - 2) * c.dt, c.time),
        "unexpected cold knot lattice",
    )
    ctrl = c.ctrl.copy()
    ctrl[2:-2] += delta
    cc = repair.tidy_padding(replace(c, ctrl=ctrl))
    if model_samples(cc, f)["invalid"].any():
        return dict(decision="invalid_projection")
    z = replay.arrays(camera_path(initial, k))
    rows = corrective_residuals(f, a, cc, z)
    z.update(
        ctrl=cc.ctrl,
        station=rows["s"],
        normal=rows["normal"],
        duv=rows["duv"],
        err=rows["err"],
        hot_pts=c.pts[hot],
        motion_source_sha256=digest(camera_path(motion, k)),
    )
    save_arrays(camera_path(target, k), **z)
    return dict(decision="candidate", intervals=int(hot.sum()))


def solve_shot(w, k):
    """Finite candidate set. Every trial starts from the same full joint solution."""
    cv2.setNumThreads(1)
    start = variant(w, "initial")
    root = start["solution"].parent
    dest = root / (k + ".json")
    initial = camera_path(start, k)
    require(initial.is_file(), "missing cold camera")
    a, seed, c = replay.packet(start, k)
    f = field(w)
    require(not house_centers(f)[a["path"]].any(),
            "automatic refit requires fresh packets without house centre observations")
    f.core.motion_projection_threads = 1
    require(
        digest(w["out"] / (k + "_source.npz")) == str(a["profiles_sha256"]), k + " changed source observations"
    )
    result = dict(
        shot=k,
        mount=w["shots"][k]["mount"],
        data=digest(w["out"] / (k + "_final_data.npz")),
        trials={},
        selected="initial",
    )
    before = inspect(start, k, f, a, seed, c)
    result["initial"] = before["info"]
    invalid = ~before["r"]["flow_valid"]
    if invalid.any() or before["info"]["flow"].get("maximum", 0.0) > 180.0:
        # The absolute fit may have locked onto another copy of the artwork.
        # Never integrate a trajectory through a failed background projection.
        result["blocked"] = dict(
            reason="navigation_support",
            invalid_pairs=int(invalid.sum()),
            invalid_pts=c.pts[np.unique(before["r"]["flow_frame"][invalid])].tolist(),
        )
        result["final"] = result["initial"]
        save_json(dest, result)
        return result
    candidate_policy.attach(w, k, f, c, before, result)
    candidate_policy.independent_scan(w, k, f, c, before, result)
    motion = variant(w, "motion")
    ptz_storage.link_or_copy(initial, camera_path(motion, k), replace=True)
    repair.stabilize_shot(motion, k)
    with np.load(camera_path(motion, k)) as z:
        verdict = str(z["motion_decision"])
        diagnosed = dict(
            jumps=int(z["motion_jumps"].sum()),
            held=int(z["motion_held"].sum()),
            rechecked=len(z.get("recheck_indices", ())),
            motion_gate=verdict,
        )
    from .ptz_recovery import corrective
    from ..review.ptz_batch import resolved_windows, repair_counts

    corrective(w, k, f, a, seed, c, before, result)
    original_values = signals(before)
    choices = []

    def consider(name, item, values):
        if not candidate_policy.audit_secondary(w, k, f, before, item, root, name):
            return
        verified = resolved_windows(before["tables"][2], original_values, values, w["step"])
        item["repair_counts"] = repair_counts(verified)
        choices.append(
            (
                item["repair_counts"]["resolved"],
                item["excess_gain"],
                item["recovered"],
                -item["verification"]["flow"]["rms"],
                name,
            )
        )

    for option, item in result["trials"].items():
        if item["decision"] == "accept":
            from ..review.ptz_batch import raw_values

            consider(option, item, raw_values(root, k, option, item["verification"], before["alarm_px"]))
    for name in ("motion", "local", "pixels", "bounded"):
        trial = variant(w, name)
        if name == "motion":
            item = dict(diagnosed, decision="candidate" if verdict == "apply" else verdict)
        elif name == "local":
            if result["trials"]["motion"]["decision"] == "accept":
                continue
            item = local_motion(start, motion, trial, k, f, a, c, before)
        elif name == "bounded":
            if choices:
                continue
            item = limit_motion(start, motion, trial, k, f, a, c, before)
        else:
            item = solve_pixels(start, trial, k, f, a, c, before)
        if item["decision"] == "candidate":
            item, after = check_trial(w, k, f, a, seed, c, before, trial, item)
            if item["decision"] == "accept":
                consider(name, item, signals(after))
            del after
        result["trials"][name] = item
        print(k, name, item["decision"], flush=True)
    from .ptz_recovery import window_candidate

    window_candidate(w, k, f, a, seed, c, before, result, max(choices)[-1] if choices else "initial", consider)
    if choices:
        result["selected"] = max(choices)[-1]
    from . import ptz_local_fit

    for cross in (False, True):
        ptz_local_fit.solve_windows(w, k, f, a, seed, c, before, result, consider, cross=cross)
        if choices:
            result["selected"] = max(choices)[-1]
    name = result["selected"]
    result["final"] = result["initial"] if name == "initial" else result["trials"][name]["verification"]
    candidate_policy.publish_guards(before, name, result, root, k, before["alarm_px"])
    candidate_policy.final_secondary(w, k, f, before, root, result)
    save_json(dest, result)
    return result


def review_queue(rows, step):
    """One viewing interval for simultaneous alarms. Never bridge a silent exposure."""
    intervals = []
    for row in sorted(rows, key=lambda r: (r["programme"], r["shot"], int(r["first_pts"]))):
        key = (row["programme"], row["shot"])
        start, end = int(row["first_pts"]), int(row["last_pts"])
        if not intervals or key != previous or start > intervals[-1]["last_pts"] + step:
            intervals.append(
                dict(
                    programme=key[0],
                    shot=key[1],
                    first_pts=start,
                    last_pts=end,
                    peak_pts=int(row["peak_pts"]),
                    severity=0.0,
                    windows=0,
                    material="",
                    reason="",
                )
            )
        previous = key
        entry = intervals[-1]
        entry["last_pts"] = max(entry["last_pts"], end)
        entry["windows"] += 1
        if row["severity"] >= entry["severity"]:
            entry.update(
                severity=row["severity"],
                peak_pts=int(row["peak_pts"]),
                reason=row["reason"],
                material=row["material"],
            )
    return sorted(intervals, key=lambda r: -r["severity"])


def issues(w, results, *, initial=False):
    from ..review.ptz_acceptance import table

    root = w["out"] / "automatic"
    name = w["scope"]["programme_id"]
    rows = []
    for k, item in results.items():
        version = "initial" if initial else item["selected"]
        for r in table(root / version / (k + ".windows.csv")):
            peak = abs(float(r["peak_px"] or 0))
            threshold = {
                "ring_contour": 8.0,
                "ring_shift": 8.0,
                "ring_tips": 8.0,
                "ring_width": 12.0,
                "row_p95": 8.0,
                "flow": 1.5,
                "drift": 1.0,
            }.get(r["reason"], 4.0)
            severe = peak / threshold
            # Retain weak coverage and fit-only warnings for automated follow-up.
            evidence = "gap" if r["level"] == "weak" else "measured"
            if r["reason"] in ("fit", "row_p95"):
                evidence = "fit"
            elif r["reason"] == "print" and len(r["material"].split("/")) != 4:
                evidence = "stroke"
            priority = severe * np.log1p(min(int(r["exposures"]), 100))
            rows.append(
                dict(
                    programme=name,
                    variant=version,
                    evidence=evidence,
                    severity=round(severe, 5),
                    priority=round(priority, 5),
                    **r,
                )
            )
    return rows


def workload(rows, step):
    checks = [r for r in rows if r["level"] == "check"]
    queue = review_queue(checks, step)
    exposures = sum((r["last_pts"] - r["first_pts"]) // step + 1 for r in queue)
    return (
        dict(
            windows=len(checks),
            review_intervals=len(queue),
            review_exposures=exposures,
            coverage_windows=len(rows) - len(checks),
        ),
        queue,
    )


def signatures(w):
    from ..review import ptz_ring_controls, ptz_ring_check, ptz_grazing, ptz_signals, ptz_protection
    from ..review import ptz_rail_profiles, ptz_verification, ptz_dual_grid
    from . import ptz_joint_repair, ptz_rebundle
    from . import ptz_resection, ptz_navigation, ptz_recovery, ptz_reconstruct, ptz_bundle, ptz_local_zoom, ptz_local_fit
    from ..core import native
    from . import ptz_ring_controls as controls

    files = [
        Path(__file__),
        Path(ptz_recovery.__file__),
        Path(ptz_local_zoom.__file__),
        Path(ptz_local_fit.__file__),
        Path(ptz_joint_repair.__file__),
        Path(ptz_rebundle.__file__),
        Path(ptz_dual_grid.__file__),
        Path(candidate_policy.__file__),
        Path(native.__file__),
        Path(native.__file__).with_name("local_lens.json"),
        Path(ptz_reconstruct.__file__),
        Path(ptz_bundle.__file__),
        Path(ptz_signals.__file__),
        Path(ptz_protection.__file__),
        Path(ptz_resection.__file__),
        Path(ptz_navigation.__file__),
        *(
            Path(m.__file__)
            for m in (
                repair,
                replay,
                visual,
                ice,
                ink,
                ptz_ring_check,
                ptz_ring_controls,
                controls,
                ptz_grazing,
                ptz_rail_profiles,
                ptz_verification,
            )
        ),
    ]
    return dict(
        source=w["source_sha256"],
        field=w["field"],
        mask=digest(w["mask"]),
        config=w["config_sha256"],
        scope=w["scope_sha256"],
        tb=w["tb"],
        step=w["step"],
        job=digest(w["job"]),
        identity=visual.house_policy(w)[1],
        grazing=visual.policy(w),
        code={p.parent.name + "/" + p.name: digest(p) for p in files},
    )


def summarize(w, results, binding):
    from .. import ptz_storage

    root = w["out"] / "automatic"
    before, _ = workload(issues(w, results, initial=True), w["step"])
    rows = issues(w, results)
    after, queue = workload(rows, w["step"])
    csv_file(
        root / "issues.csv", sorted(rows, key=lambda r: -r["priority"]), fields=None if rows else ["programme"]
    )
    csv_file(root / "queue.csv", queue, fields=None if queue else ["programme"])
    counts = Counter()
    actual = Counter()
    for k, item in results.items():
        name = item["selected"]
        for v in item["trials"].values():
            actual[v["decision"]] += 1
            counts["regression_events_rejected"] += len(v.get("regressions", ()))
        counts["selected_changes"] += int(name != "initial")
        counts["shots_with_trials"] += int(
            any(
                v["decision"] not in ("no_supported_supplement", "no_supported_jump")
                for v in item["trials"].values()
            )
        )
        if name != "initial":
            trial = item["trials"][name]
            counts["matched_below_threshold"] += trial["recovered"]
            counts["new_above_threshold"] += trial["newly_above"]
            counts["selected_regressions"] += len(trial["regressions"])
        for h in ("initial", "final"):
            for field_name in (
                "exposures",
                "intervals",
                "check",
                "weak",
                "clear",
                "motion",
                "reversals",
                "any_gap",
                "contour_trials",
                "contour_reads",
                "tip_pairs",
                "missed",
            ):
                counts[h + "_" + field_name] += item[h]["counts"].get(field_name, 0)
    require(
        counts["final_intervals"] + len(results)
        == counts["final_exposures"]
        == sum(int(s["live"].sum()) for s in w["shots"].values()),
        "incomplete programme",
    )
    # Publish only after every shot has a verified selection. Initial cameras remain recoverable.
    params = dict(
        geometry_sha256=w["field"],
        source_sha256=w["source_sha256"],
        native_time_base=w["tb"],
        time_base_num=w["tb"][0],
        time_base_den=w["tb"][1],
        shot_ids=list(w["shots"]),
        layout_revision=w["geometry"]["layout_revision"],
        metres_per_unit=w["metres"],
        marking_depth_mm=w.get("marking_depth_mm", 0.0),
    )
    with np.load(w["geometry"]["snapshot"]["path"]) as z:
        params.update(scene_values=z["scene_values"], scene_values_sha256=w["field"])
    rigs = {}
    for k, item in results.items():
        shot = w["shots"][k]
        mount = shot["mount"]
        path = root / item["selected"] / (k + ".npz")
        require(
            digest(path) == item["final"]["camera"]
            and digest(path.with_suffix(".pixels.npz")) == item["final"]["ledger"],
            "changed selected camera",
        )
        with np.load(path) as z:
            require(
                np.array_equal(shot["pts"][shot["live"]], z["pts"])
                and str(z["data_sha256"]) == item["data"]
                and np.array_equal(rigs.setdefault(mount, z["rig"]), z["rig"]),
                "split rig or clock",
            )
            params.update(
                {
                    k + "_" + key: z[src]
                    for key, src in (
                        ("pts", "pts"),
                        ("times", "time"),
                        ("rig", "rig"),
                        ("controls", "ctrl"),
                        ("first", "first"),
                        ("dt", "dt"),
                    )
                }
            )
            params[k + "_rig_id"] = mount
            params[k + "_context_pts"] = shot["pts"]
            params[k + "_live"] = shot["live"]
    archive = w["out"] / "export"
    archive.mkdir(exist_ok=True)
    camera = archive / "camera.npz"
    save_arrays(camera, **params)
    for k, item in results.items():
        src = root / item["selected"] / (k + ".npz")
        path = camera_path(w, k)
        if digest(path) != item["final"]["camera"]:
            with ptz_storage.staging(path) as tmp:
                ptz_storage.link_or_copy(src, tmp, replace=True, verify=True)
                require(digest(tmp) == item["final"]["camera"], "changed trial during selection")
                ptz_storage.publish(tmp, path)
    stats = dict(counts)
    for key in ("selected_changes", "matched_below_threshold", "new_above_threshold", "selected_regressions"):
        stats.setdefault(key, 0)
    stats["selection_rate"] = counts["selected_changes"] / max(counts["shots_with_trials"], 1)
    info = dict(
        schema="rinkspace.ptz-auto/1",
        programme=w["scope"]["programme_id"],
        binding=binding,
        camera=replay.record(camera),
        shots=results,
        held_out=0,
        totals=stats,
        before=before,
        after=after,
        decisions=dict(actual),
        live=sum(int(s["live"].sum()) for s in w["shots"].values()),
        assignment=(
            "verified_registry" if any(r.get("registry_verified") for r in w["scope"]["shots"]) else "confirmed"
        ),
    )
    save_json(root / "summary.json", info)
    print(info["programme"], "selection", stats, "queue", before, after, flush=True)
    return info


def loop(w, workers):
    """Restart a partial selection from immutable cold inputs with the same signature."""
    root = w["out"] / "automatic"
    start = variant(w, "initial")
    binding = signatures(w)
    stamp = root / "binding.json"
    if stamp.exists():
        require(read(stamp) == binding, "automatic input or code changed, use a fresh output")
    else:
        save_json(stamp, binding)
    views = read(w["out"] / "references" / "index.json")
    require(
        views["views"]
        and all(
            v["programme"] != w["scope"]["programme_id"] and v["source_sha256"] != w["source_sha256"]
            for v in views["views"]
        ),
        "target in reference bank",
    )
    pending, results = [], {}
    for k in w["shots"]:
        path = camera_path(w, k)
        first = camera_path(start, k)
        if not first.exists():
            with np.load(path) as z:
                require(
                    "registered_station" not in z and "motion_decision" not in z, "requires a cold joint fit"
                )
            ptz_storage.link_or_copy(path, first, replace=False)
        record = root / (k + ".json")
        if record.exists():
            info = read(record)
            require(
                digest(first) == info["initial"]["camera"]
                and digest(w["out"] / (k + "_final_data.npz")) == info["data"]
                and digest(path) in (info["initial"]["camera"], info["final"]["camera"]),
                k + " changed fit",
            )
            results[k] = info
        else:
            require(digest(first) == digest(path), k + " changed cold start")
            pending.append(k)
    if pending:
        pending.sort(key=lambda k: -len(w["shots"][k]["pts"]))
        with ProcessPoolExecutor(min(workers, len(pending))) as pool:
            for item in pool.map(solve_shot, [w] * len(pending), pending):
                results[item["shot"]] = item
    blocked = {k: r["blocked"] for k, r in results.items() if "blocked" in r}
    if blocked:
        save_json(root / "blocked.json", blocked)
        raise ValueError("navigation support failed, see " + str(root / "blocked.json"))
    return summarize(w, {k: results[k] for k in w["shots"]}, binding)
