"""Synchronous comparison of observed board, print and ice motion around rapid focal changes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d

from . import ptz_house_fit as house, ptz_house_local as local, ptz_house_support as support
from ..review import ptz_material_audit as material, ptz_house_depth as depth, ptz_house_edges as edges
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, frames, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def motion(c, core):
    p = c.pose(core, c.time)
    require(not p["status"].any() and np.all(np.diff(c.pts) > 0), "bad source clock")
    speeds = np.zeros((len(c.pts), 3))
    if len(c.pts) > 1:
        for k, name in enumerate(("pan", "tilt", "log_f")):
            speeds[:, k] = np.gradient(p[name], c.time)
    return speeds, p["fx"]


def window(c, rates, watch):
    interval = np.median(np.diff(c.time)) if len(c.time) > 1 else 1.
    radius = max(1, round(1./interval))
    fast = abs(rates[:, 2]) >= .6
    marked = np.isin(c.pts, watch)
    return fast, maximum_filter1d(fast | marked, 2*radius+1, mode="constant").astype(bool)


def current(v, g, c, source):
    """Material corrections affect the clean diagnostic. Additional archived rows stay in the full PTZ fit."""
    _, _, a, st = next(material.packets(v, g, c))
    d = material.load_decisions(v, source).get("current")
    if d is not None:
        ii, update, s, r = material.revised(a, st, c, d)
        take = d["index"][r]
        a = dict(a, **{k:a[k].copy() for k in ("path", "keep", "weight")})
        st = st.copy()
        a["keep"][ii] = False
        a["keep"][take] = True
        a["path"][take] = update["path"]
        a["weight"][take] = update["weight"]
        st[take] = s
    return a, st


def source_checks(v, g, c, a, st, use, bands):
    eligible = [i for i, path in enumerate(g.paths.values()) if path["layer"] == "ice" and
                (path["kind"] == 0 or path["label"].endswith((":middle", ":outer", ":centreline")))]
    ii = np.flatnonzero(depth.eligible(a, eligible) & use[a["frame"]])
    ii = ii[np.argsort(a["frame"][ii], kind="stable")]
    j, pid = a["frame"][ii], a["path"][ii]
    signal = np.zeros((len(ii), 4))
    if len(ii):
        q, n, _, _, state = material.geometry(g, c, pid, st[ii], j)
        require(not state.any(), "bad ice observations")
        signs = np.zeros(len(ii))
        for k in np.unique(pid):
            p = g.paths[g.keys[k]]
            if not p["label"].endswith((":middle", ":outer")):
                continue
            m = pid == k
            center = g.exact(g.keys[k], np.array([0., .5])).mean(0)
            pr = c.project(g.core, j[m], np.tile(center, (m.sum(), 1)))
            require(not pr["status"].any(), "invalid ring centre")
            inward = np.sign(np.sum((pr["uv"]-q[m])*n[m], axis=1))
            signs[m] = inward*(1. if p["label"].endswith(":middle") else -1.)
    labels = [p["label"] for p in g.paths.values()]
    ids = [labels.index(k) for k in bands]
    seen = []
    idx = np.flatnonzero(use)
    for t, image, boxes in local.native(v, c, idx):
        lo, hi = np.searchsorted(j, [t, t+1])
        for pos in range(lo, hi, 4000):
            sl = slice(pos, min(pos+4000, hi))
            signal[sl] = support.verify(image, boxes, a["uv"][ii[sl]], n[sl], signs[sl])
        seen.append(t)
    require(np.array_equal(idx, seen), "native zoom coverage")
    x = material.broad(v, g, c, {j:ids for j in idx})
    return dict(take=ii.astype(np.int32), row=a["row"][ii], state=signal[:, :2].sum(1).astype(np.uint8),
                offset=np.rint(signal[:, 2]*100.).astype(np.int16), stripe=x)


def raw(v, g, c, a, st, source, out, use, bands):
    path = out/"native"/(v.name+".npz")
    key = dict(camera=v.camera_sha, identity=digest(source/"summary.json"), labels=bands,
               idx=np.flatnonzero(use), pts=c.pts[use],
               code=local.source_key(source_checks, current, support.verify, support.peaks, local.native,
                                     frames, edges.occlusions, edges.footprint, motion, window))
    if not path.exists():
        house.save(path, **key, **source_checks(v, g, c, a, st, use, bands))
    z = arrays(path)
    require(all(np.array_equal(z[k], val) for k, val in key.items()) and
            np.array_equal(a["row"][z["take"]], z["row"]), "changed zoom probes")
    return z


def measurements(g, c, a, st, use, raw, risk):
    ids = [i for i, p in enumerate(g.paths.values()) if p["layer"] != "ice"]
    wall = np.flatnonzero(depth.eligible(a, ids) & use[a["frame"]])
    accept = (raw["state"] == 2) & ~np.isin(raw["take"], risk)
    ice = raw["take"][accept]
    wide = raw["stripe"][raw["stripe"][:, -1] == 1.]
    ii = np.r_[wall, ice]
    j = np.r_[a["frame"][ii], wide[:, 0].astype(int)]
    pid = np.r_[a["path"][ii], wide[:, 1].astype(int)]
    s = np.r_[st[ii], wide[:, 2]]
    obs = np.vstack((a["uv"][ii], wide[:, [3, 5]]))
    correction = np.r_[np.zeros(len(wall)), raw["offset"][accept]*.01, np.zeros(len(wide))]
    return j, pid, s, obs, correction, a["weight"][wall], len(ii)


def physical(v, g, c, j, pid, s, obs, correction, w, rates, controls):
    """Use the same off-ice observations to re-estimate the three PTZ offsets for each perturbation."""
    from .ptz_grazing_fit import derivatives
    wall = slice(0, len(w))
    ice = np.arange(len(j)) >= len(w)
    uv, n, _, xyz, status = material.geometry(g, c, pid, s, j)
    require(not status.any(), "invalid native point")
    _, t, full = derivatives(g, c, j, xyz, n, ice, v.w["metres"])
    J = full[:, :3]/[10000., 10000., 1000.]
    error = np.sum(n*(obs-uv), axis=1)+correction

    def project(cam, times=None):
        pr = cam.project(g.core, j, xyz, times=times) if times is not None else cam.project(g.core, j, xyz)
        require(not pr["status"].any(), "invalid camera trial")
        return np.sum(n*(pr["uv"]-uv), axis=1)

    def align(e):
        delta = depth.walls(j[wall], J[wall], e[wall], w, n[wall, 0], len(c.pts))
        return e-np.sum(J*delta[j], axis=1)

    pose = c.pose(g.core, t)
    distance = np.sum((xyz-pose["centre"])*pose["rotation"][:, 2], axis=1)*v.w["metres"]
    require((distance > 0.).all(), "nonpositive optical depth")
    rig = c.rig.copy()
    rig[37] += .005
    readout = project(replace(c, rig=rig))
    # Central difference in source seconds, without sampling a different shot or changing PTS.
    t0 = np.maximum(c.time[j]-.0005, c.time[0])
    t1 = np.minimum(c.time[j]+.0005, c.time[-1])
    travel = (project(c, t1)-project(c, t0))*(.005/np.maximum(1.e-6, t1-t0))
    zoom = full[:, 2]*rates[j, 2]*.005
    aligned = align(error)
    # Re-centre the common 5 ms trial before fitting the wall. Free PTZ can absorb common motion.
    common = travel-.005*np.sum(full[:, :3]*rates[j], axis=1)
    modes = dict(working=error, control=error-project(controls[0]), revised=error-project(controls[1]),
                 base=aligned, delay=aligned-travel*ice, focus=aligned-zoom*ice, angular=aligned-(travel-zoom)*ice,
                 global_time=align(error-common), row=align(error-readout),
                 focal_row=align(error-zoom*(uv[:, 1]/1079.-.5)),
                 pupil=align(error-full[:, 6]*5.*rates[j, 2]))
    return uv, n, distance, modes


def groups(key):
    if not len(key):
        return
    order = key.argsort()
    for idx in np.split(order, np.flatnonzero(np.diff(key[order]))+1):
        yield idx


def measure(v, g, c, a, st, source, out, use, rates, fx, z, annular):
    d = material.load_decisions(v, source).get("current")
    risk = [] if d is None else d["index"][(d["reason"] == "unresolved") |
                   ((d["reason"] == "protected") & (d["board"] | (d["gap"] <= 4.)))]
    risk = np.asarray([*risk, *annular], int)
    j, pid, s, obs, correction, w, n0 = measurements(g, c, a, st, use, z, risk)
    if not len(w) or not len(j):
        return []
    K, b, _ = material.control_system(v)
    ctrl = material.adjusted(c, house.basis(c, v.settings["step_seconds"]), K, b)
    path = out/"controls"/(v.name+".npz")
    clean = ctrl
    if path.exists():
        pack = arrays(path)
        require(np.allclose(ctrl.ctrl, pack["control"], atol=1.e-11, rtol=0.)
                and np.array_equal(c.pts, pack["pts"]), "wrong PTZ comparison")
        clean = replace(c, ctrl=pack["revised"])
    uv, n, distance, modes = physical(v, g, c, j, pid, s, obs, correction, w, rates, (ctrl, clean))
    wall = np.arange(len(j)) < len(w)
    wide = np.arange(len(j)) >= n0
    rival = np.zeros(len(j), bool)
    for k in np.unique(pid[wide]):
        m = wide & (pid == k)
        gap, _ = depth.alternatives(g, c, k, j[m], obs[m])
        rival[m] = (gap < 4.) & (gap < abs(modes["working"][m]))
    # Vertical residual in native sensor pixels. Never divide by an almost-horizontal normal.
    vertical = abs(n[:, 1]) >= .8
    labels = [p["label"] for p in g.paths.values()]
    board = np.array([p["layer"] == "board" for p in g.paths.values()])[pid]
    values = np.stack(list(modes.values()), axis=1)
    supports = {}
    for ix in groups(j[wall]):
        if not np.isfinite(modes["base"][ix]).all():
            continue
        info = dict(off=len(ix), wall_z=np.median(distance[ix]), wall_px=np.median(abs(modes["base"][ix])))
        for key, mask in (("board", board), ("print", ~board)):
            m = ix[vertical[ix] & mask[ix]]
            info[key+"_n"] = len(m)
            info[key+"_dy"] = np.median(modes["base"][m]/n[m, 1]) if len(m) else np.nan
        supports[j[ix[0]]] = info
    take = np.flatnonzero(~wall & vertical)
    key = j[take]*2*len(labels)+pid[take]*2+wide[take]
    records = []
    for group in groups(key):
        ii = take[group]
        t = j[ii[0]]
        if t not in supports or len(ii) < 4:
            continue
        is_wide = wide[ii[0]]
        val = values[ii]/n[ii, 1, None]
        median = np.median(val[:, 0])
        close = abs(val[:, 0]-median) <= 3.
        if close.sum() < (6 if is_wide else 4) or close.mean() < .65:
            continue
        m = ii[close]
        span = np.ptp(obs[m, 0])
        if span < (384. if is_wide else 72.):
            continue
        medians = np.median(val[close], axis=0)
        records.append(dict(name=v.name, pg=v.pg, mount=v.mount, pts=int(c.pts[t]), frame=t,
                            label=labels[pid[m[0]]], probe="wide" if is_wide else "direct", n=len(m), span=span,
                            fx=fx[t], zoom=rates[t, 2], pan=rates[t, 0], tilt=rates[t, 1],
                            u=np.median(uv[m, 0]), y=np.median(uv[m, 1]), z=np.median(distance[m]),
                            rival=rival[m].mean(), **supports[t], **dict(zip(modes, medians))))
    return records


def assess(v, source, out, cfg, watch, annular):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    rates, fx = motion(c, g.core)
    fast, use = window(c, rates, watch)
    base = dict(name=v.name, pg=v.pg, mount=v.mount, frames=len(c.pts), fast=int(fast.sum()),
                zoom_in=int((rates[:, 2] >= .6).sum()), zoom_out=int((rates[:, 2] <= -.6).sum()),
                window=int(use.sum()), readout=c.rig[37])
    if not use.any():
        return dict(base, readings=0, verified=0, columns=0, bands=0, paired=0), []
    a, st = current(v, g, c, source)
    z = raw(v, g, c, a, st, source, out, use, cfg["lines"][8:10])
    rows = measure(v, g, c, a, st, source, out, use, rates, fx, z, annular)
    return dict(base, readings=len(z["state"]), verified=int((z["state"] == 2).sum()),
                columns=len(z["stripe"]), bands=int(z["stripe"][:, -1].sum()),
                paired=len({r["pts"] for r in rows if abs(r["zoom"]) >= .6})), rows


def band_sites(g, c, d):
    """Find nominal dark annuli in world coordinates, including where a different path is closest."""
    from ..review.ptz_geometry import on_ice
    names = d["names"][d["mat"]]
    review = np.char.find(np.char.lower(names), "review") >= 0
    use = (d["original_line"] & ~d["locked"] & ~d["board"] & (abs(d["signed_control"]) >= 7.)
           & (names != "native") & (~review | np.isin(names, ["review_verified_stripe", "review_stripe_pair"])))
    ii = np.flatnonzero(use)
    if not len(ii):
        return
    world, _ = on_ice(g.core, c, d["frame"][ii], d["xy"][ii], plane=g.marking_plane)
    lookup = {p["label"]:i for i, p in enumerate(g.paths.values())}
    tags = edges.BOUNDARIES[:4]
    for label in lookup:
        if not label.endswith(":outer"):
            continue
        house_id = label.rsplit(":", 1)[0]
        paths = [lookup.get(house_id+":"+s) for s in tags]
        if None in paths:
            continue
        p = np.array([g.paths[g.keys[k]]["parameters"][:4] for k in paths])
        if not np.allclose(p[:, :2], p[0, :2]) or not (np.diff(p[:, 3]) < 0.).all():
            continue
        radius = np.linalg.norm(world-p[0, :2], axis=1)
        for k in (0, 2):
            fraction = (p[k, 3]-radius)/(p[k, 3]-p[k+1, 3])
            m = np.flatnonzero((fraction > .05) & (fraction < .95))
            if len(m):
                yield paths, k, ii[m], world[m]


def band_checks(v, g, c, d):
    from ..review.ptz_geometry import marking_surface
    sites = list(band_sites(g, c, d))
    if not sites:
        return np.empty((0, 11))
    table = []
    for paths, k, ii, world in sites:
        pt = marking_surface(np.c_[world, np.zeros(len(ii))], g.marking_plane)
        for offset in (-1, 0, 1):
            j = d["frame"][ii]+offset
            ok = (j >= 0) & (j < len(c.pts))
            proj = c.project(g.core, j[ok], pt[ok])
            for t, i, uv, status in zip(j[ok], ii[ok], proj["uv"], proj["status"]):
                if not status:
                    table.append((t, tuple(paths), k, i, offset, *uv))
    if not table:
        return np.empty((0, 11))
    by_frame = {}
    for t, paths, *row in table:
        by_frame.setdefault(t, {}).setdefault(paths, []).append(row)
    out = []
    seen = []
    for t, im, boxes in local.native(v, c, sorted(by_frame)):
        seen.append(t)
        for paths, items in by_frame[t].items():
            for start in range(0, len(items), 400):
                k, index, offset, x, y = np.asarray(items[start:start+400]).T
                if boxes is None:
                    out.extend(np.c_[index, offset, np.full(len(index), paths[0]), k, x, y,
                                     np.full((len(index), 4), np.nan), np.zeros(len(index))])
                    continue
                m = edges.measure(g, c, t, paths, x, im, boxes)
                # The two visible branches of one band have opposite radial orientation.
                for col in (0, 2, 4, 6):
                    match = k == min(col, 6-col)
                    l, r = m["peak"][:, col:col+2].T
                    width = r-l
                    inside = np.minimum(y-l, r-y) >= np.maximum(1., .18*width)
                    good = match & m["pair"][:, col] & inside
                    out.extend(np.c_[index, offset, np.full(len(index), paths[0]), np.full(len(index), col),
                                     x, y, l, r, m["contrast"][:, col:col+2], good][match])
    require(seen == sorted(by_frame), "missing annular exposure")
    return np.array(out, float).reshape(-1, 11)


def paired(t):
    """Require the measured centre to lie inside the same signed band on adjacent native exposures."""
    yes = t[t[:, 10] == 1.]
    current = yes[yes[:, 1] == 0]
    neighbours = {tuple(r[[0, 2, 3]]) for r in yes if r[1] != 0}
    return np.unique([int(r[0]) for r in current if tuple(r[[0, 2, 3]]) in neighbours]).astype(int)


def annuli(v, source, out):
    from ..review.ptz_geometry import marking_surface, on_ice
    path = out/"annuli"/(v.name+".npz")
    key = dict(parent=digest(source/"summary.json"), camera=v.camera_sha,
               code=local.source_key(band_sites, band_checks, on_ice, marking_surface, edges.measure,
                                     edges.signed_peaks, edges.edge_grid, edges.intersections, local.native))
    if not path.exists():
        c = v.camera()
        data = material.unpack(arrays(source/"pool"/path.name))
        values = {}
        for b, d in data.items():
            g = field(v.w if b == "current" else v.prior)
            g.core.motion_projection_threads = 1
            values[b] = band_checks(v, g, c, d)
        house.save(path, **key, **values)
    z = arrays(path)
    require(all(np.array_equal(z[k], val) for k, val in key.items()), "changed annular probes")
    return {k:paired(z[k]) for k in ("current", "archive") if k in z}


def corrected(v, source, out, cfg):
    confirmed = annuli(v, source, out)
    src = material.unpack(arrays(source/"pool"/(v.name+".npz")))
    decision = material.load_decisions(v, source)
    risks = []
    for batch, active in confirmed.items():
        if not len(active):
            continue
        d = src[batch]
        prev = decision.get(batch)
        selected = material.selected(d)
        labels = np.full(len(d["index"]), "keep", dtype="U20")
        columns = {k:np.zeros(len(labels), int) for k in
                   ("original", "alternative", "old_side", "side", "broad", "spread", "adjacent")}
        if prev is not None:
            labels[selected] = prev["reason"]
            for name in columns:
                columns[name][selected] = prev[name]
        # A paired ring supersedes a provisional straight-line interpretation, never a confirmed human choice.
        take = active[~np.isin(labels[active], ["protected", "real_displacement", "off_ice"])]
        for i in take:
            risks.append(dict(name=v.name, batch=batch, pts=d["pts"][i], row=d["row"][i],
                              index=d["index"][i], prior=labels[i], revised="mixed"))
        labels[take] = "mixed"
        decision[batch] = dict(d, **columns, reason=labels)
    record, ledger, pairs = material.replay(v, out, decision, cfg)
    record["annulus"] = len(risks)
    return record, ledger, pairs, risks


def high_quality(r):
    return r["board_n"] >= 3 and r["print_n"] >= 6 and r["rival"] <= .2


def comparisons(rows):
    """One median per shot, source PTS and probe. Pair each perturbation with its own finite baseline."""
    from collections import defaultdict
    groups0 = defaultdict(list)
    for r in rows:
        if high_quality(r):
            speed = r["zoom"]
            speed_class = "in" if speed >= .6 else "out" if speed <= -.6 else "steady" if abs(speed) < .08 else "mid"
            for band in ("all", "near" if r["wall_z"]-r["z"] >= 10. else "far"):
                groups0[r["name"], r["pts"], r["probe"], band, speed_class].append(r)
    metrics = ("base", "working", "control", "revised", "global_time", "delay", "focus", "angular",
               "row", "focal_row", "pupil")
    points = defaultdict(list)
    for (name, _, probe, band, kind), group in groups0.items():
        if kind == "mid":
            continue
        values = np.array([[r[k] for k in metrics] for r in group])
        first = group[0]
        buckets = [("all", band, kind)]
        if kind in ("in", "out"):
            buckets.append(("all", band, "fast"))
            if band == "all":
                buckets.extend((pg, band, "fast") for pg in (first["pg"], first["mount"]))
        for cohort, distance, speed in buckets:
            points[cohort, probe, distance, speed].append((name, np.median(abs(values), axis=0)))
    result = []
    for (cohort, probe, band, speed), samples in sorted(points.items()):
        data = np.vstack([r for _, r in samples])
        names = np.array([nm for nm, _ in samples])
        for k, label in enumerate(metrics):
            valid = np.isfinite(data[:, k])
            if not valid.any():
                continue
            before, after = data[valid, 0], data[valid, k]
            shots, group = np.unique(names[valid], return_inverse=True)
            change = np.array([np.median(after[group == i])-np.median(before[group == i]) for i in range(len(shots))])
            result.append(dict(cohort=cohort, probe=probe, depth=band, speed=speed, mode=label,
                               pairs=len(before), missed=int((~valid).sum()), shots=len(shots),
                               before=np.median(before), after=np.median(after),
                               p95_before=np.percentile(before, 95), p95_after=np.percentile(after, 95),
                               better=int((change < 0.).sum()), worse=int((change > 0.).sum()),
                               median_shot_change=np.median(change)))
    return result


def restore(views, source, out, cfg, workers):
    """Rebuild controls once after identifying band interiors, before evaluating transient motion."""
    from ..review.ptz_geometry import on_ice, marking_surface
    from . import ptz_corner_fit
    receipt = out/"materials.json"
    key = dict(identity=digest(source/"summary.json"), code=local.source_key(corrected, annuli, band_sites,
               band_checks, paired, edges.measure, edges.signed_peaks, edges.edge_grid, edges.intersections,
               on_ice, marking_surface, restore))
    if receipt.exists():
        meta = read(receipt)
        require(meta["key"] == key and all(digest(out/k) == val for k, val in meta["hashes"].items()),
                "band controls changed")
        return material.corners.read_rows(out/"annular.csv")
    (out/"annuli").mkdir(exist_ok=True)
    (out/"controls").mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        trials = list(pool.map(lambda v: corrected(v, source, out, cfg), views))
    shots = [r for r, _, _, _ in trials]
    decisions = [r for _, items, _, _ in trials for r in items]
    risk = [r for _, _, _, items in trials for r in items]
    files = ["shots.csv", "decisions.csv", "annular.csv", "replay.csv"]
    for file, records in zip(files, (shots, decisions, risk)):
        csv_file(out/file, records)
    totals = {k:sum(r[k] for r in shots) for k in ("rows", "frames", "midpoints", "annulus", *material.CHANGES)}
    require(all(sum(r["reason"] == k for r in decisions) == totals[k] for k in material.CHANGES)
            and len(risk) == totals["annulus"], "incomplete material ledger")
    report = []
    for pg in ["all", *sorted({v.pg for v in views})]:
        for label in ("R3", "F2", "B1", "bar"):
            values = [q[label] for r, _, q, _ in trials if label in q and (pg == "all" or r["programme"] == pg)]
            if not values:
                continue
            for mode, y in zip(("working", "control", "revised"), np.vstack(values).T):
                report.append(dict(programme=pg, material=label, mode=mode,
                                   **ptz_corner_fit.statistics(y), above10=int((abs(y) > 10.).sum())))
    csv_file(out/files[3], report)
    for r in shots:
        files.append("annuli/"+r["name"]+".npz")
        if any(r[k] for k in material.CHANGES):
            files.append("controls/"+r["name"]+".npz")
    save_json(receipt, dict(key=key, hashes={k:digest(out/k) for k in files}, totals=totals, held_out=0))
    print("corrected", totals, flush=True)
    return risk


def synchronous(rows):
    """Two distinct depths on the ice, as well as the wall, within one source exposure."""
    by_time = {}
    for r in rows:
        if high_quality(r):
            group = by_time.setdefault((r["name"], r["pts"]), {})
            if r["probe"] == "wide" or r["label"] not in group:
                group[r["label"]] = r
    result = []
    for (name, pts), group in by_time.items():
        # When both tests identify a line, prefer the broad search over the old point's local test.
        ordered = sorted(group.values(), key=lambda r:r["z"])
        near, far = ordered[0], ordered[-1]
        if far["z"]-near["z"] < 6.:
            continue
        result.append(dict(name=name, pg=near["pg"], mount=near["mount"], pts=pts, zoom=near["zoom"],
                           near=near["label"], far=far["label"], z_near=near["z"], z_far=far["z"],
                           wall_z=near["wall_z"], board=near["board_dy"], print_dy=near["print_dy"],
                           near_dy=near["base"], far_dy=far["base"],
                           **{k:near[k]-far[k] for k in ("working", "revised", "base", "delay", "focus",
                                                          "angular", "global_time", "row", "focal_row", "pupil")}))
    return result


def column_pairs(views, out, rows, labels):
    """Use the same absolute sensor columns under opposite zoom or slow motion in this shot."""
    matches = []
    by_shot = {}
    for r in rows:
        if r["probe"] == "wide" and r["rival"] <= .2:
            by_shot.setdefault((r["name"], r["label"]), []).append(r)
    for v in views:
        if not any((v.name, name) in by_shot for name in labels):
            continue
        raw0 = arrays(out/"native"/(v.name+".npz"))["stripe"]
        names = [p["label"] for p in field(v.w).paths.values()]
        for name in labels:
            raw = raw0[(raw0[:, 1] == names.index(name)) & (raw0[:, 9] > 0.)]
            subset = by_shot.get((v.name, name), [])
            for kind in ("reverse", "slow"):
                options = []
                for a in subset:
                    if a["zoom"] > -.6 and (kind == "reverse" or a["zoom"] < .6):
                        continue
                    for b in subset:
                        if not (b["zoom"] >= .6 if kind == "reverse" else abs(b["zoom"]) < .08):
                            continue
                        focal = abs(np.log(a["fx"]/b["fx"]))
                        if focal > .12 or abs(a["y"]-b["y"]) > 100. or abs(a["z"]-b["z"]) > 2.:
                            continue
                        options.append((focal, a, b))
                used = set()
                for _, a, b in sorted(options, key=lambda v0:v0[0]):
                    if a["pts"] in used or b["pts"] in used:
                        continue
                    u, v0 = [raw[raw[:, 0] == r["frame"]] for r in (a, b)]
                    x, i, k = np.intersect1d(u[:, 3], v0[:, 3], return_indices=True)
                    if len(x) < 5 or np.ptp(x) < 96.:
                        continue
                    dy, ref = u[i, 5]-u[i, 4], v0[k, 5]-v0[k, 4]
                    if max(np.median(abs(y-np.median(y))) for y in (dy, ref)) > 2.5:
                        continue
                    used.update([a["pts"], b["pts"]])
                    matches.append(dict(name=v.name, pg=v.pg, mount=v.mount, kind=kind, label=name,
                                        pts=a["pts"], ref=b["pts"], count=len(i), span=np.ptp(x), fx=a["fx"],
                                        ref_fx=b["fx"], zoom=a["zoom"], ref_zoom=b["zoom"],
                                        pan=a["pan"], ref_pan=b["pan"], z=a["z"], ref_z=b["z"],
                                        dy=np.median(dy), ref_dy=np.median(ref), difference=np.median(dy-ref),
                                        strong=int(high_quality(a) and high_quality(b))))
    return matches


def response_fits(rows):
    """Within the same shot and material pair remove the constant part before testing timing effects."""
    from collections import defaultdict
    modes = ["focus", "angular", "row", "pupil"]
    by_label = defaultdict(list)
    for r in rows:
        if np.isfinite([r[k] for k in modes]).all():
            by_label[r["name"], r["near"], r["far"]].append(r)
    samples = []
    for key, records in by_label.items():
        speeds = np.array([r["zoom"] for r in records])
        if len(speeds) < 5 or np.max(abs(speeds)) < .6 or np.ptp(speeds) < .3:
            continue
        data = np.array([[r["base"], *[r["base"]-r[k] for k in modes]] for r in records])
        data -= np.median(data, axis=0)
        samples.extend((key[0], r["mount"], x) for r, x in zip(records, data))
    report = []
    for cohort in ["all", *sorted({m for _, m, _ in samples})]:
        group = [(n, x) for n, m, x in samples if cohort == "all" or m == cohort]
        if not group:
            continue
        shots, inv, count = np.unique([n for n, _ in group], return_inverse=True, return_counts=True)
        y, *delta = np.vstack([x for _, x in group]).T
        for trial in [*[[k] for k in modes], ["focus", "angular"], modes]:
            A = np.column_stack([delta[modes.index(k)] for k in trial])
            if np.linalg.matrix_rank(A) < len(trial):
                continue
            estimate = np.zeros(len(trial))
            for _ in range(10):
                root = np.sqrt(1./(count[inv]*np.hypot(1., (y-A@estimate)/2.)))
                estimate = np.linalg.lstsq(A*root[:, None], y*root, rcond=None)[0]
            residual = y-A@estimate
            gains = [np.median(abs(y[inv == i]))-np.median(abs(residual[inv == i])) for i in range(len(shots))]
            report.append(dict(cohort=cohort, model="+".join(trial), observations=len(y), shots=len(shots),
                               condition=np.linalg.cond(A*root[:, None]), before=np.median(abs(y)),
                               after=np.median(abs(residual)), p95_before=np.percentile(abs(y), 95),
                               p95_after=np.percentile(abs(residual), 95), better=int((np.array(gains) > 0.).sum()),
                               **{k+("_cm_s" if k == "pupil" else "_ms"):5.*v for k, v in zip(trial, estimate)}))
    return report


def run(args):
    views, source, cfg, inputs, old = material.context(args)
    material.confirmed(source, inputs)
    out = (source.parent/"zoom").resolve()
    require(out.parent == source.parent and out.name == "zoom", "invalid zoom folder")
    (out/"native").mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    risk = restore(views, source, out, cfg, args.workers)
    from . import ptz_grazing_fit
    key = dict(code=digest(Path(__file__)), controls=digest(out/"materials.json"),
               physical=digest(Path(ptz_grazing_fit.__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        meta = read(receipt)
        require(meta["key"] == key and all(digest(out/k) == val for k, val in meta["hashes"].items()),
                "changed timing results")
        print("verified zoom replay", meta["totals"], flush=True)
        return 0

    def job(v):
        watch = [int(r["pts"]) for r in old if r["name"] == v.name]
        reject = [int(r["index"]) for r in risk if r["name"] == v.name and r["batch"] == "current"]
        return assess(v, source, out, cfg, watch, reject)

    with ThreadPoolExecutor(args.workers) as executor:
        result = list(executor.map(job, views))
    inventory = [r for r, _ in result]
    rows = [r for _, group in result for r in group]
    sync = synchronous(rows)
    pairs = column_pairs(views, out, rows, cfg["lines"][8:10])
    fast = [r for r in rows if abs(r["zoom"]) >= .6 and high_quality(r)]
    double = [r for r in sync if abs(r["zoom"]) >= .6]
    files = []
    for filename, data in (("inventory", inventory), ("signals", rows), ("compare", comparisons(rows)),
                           ("depths", sync), ("matched", pairs), ("fits", response_fits(sync))):
        files.append(filename+".csv")
        csv_file(out/files[-1], data)
    files.extend("native/"+r["name"]+".npz" for r in inventory if r["window"])
    totals = {k:sum(r[k] for r in inventory) for k in ("frames", "fast", "window", "zoom_in", "zoom_out",
                                                       "readings", "verified", "columns", "bands", "paired")}
    totals.update(fast_shots=sum(r["fast"] > 0 for r in inventory), observed=len({(r["name"],r["pts"]) for r in fast}),
                  observed_shots=len({r["name"] for r in fast}), simultaneous=len(double), matched=len(pairs))
    pg = []
    for group in sorted({v.pg for v in views}):
        shots = [r for r in inventory if r["pg"] == group]
        support0 = {(r["name"], r["pts"]) for r in fast if r["pg"] == group}
        here = [r for r in double if r["pg"] == group]
        rec = dict(programme=group, fast=sum(r["fast"] for r in shots), observed=len(support0), paired=len(here))
        if here:
            for k in ("near_dy", "far_dy", "base"):
                rec[k] = np.median(abs(np.array([r[k] for r in here])))
        pg.append(rec)
    save_json(receipt, dict(key=key, totals=totals, programmes=pg, hashes={k:digest(out/k) for k in files}))
    print("synchronous", totals, flush=True)
    return 0
