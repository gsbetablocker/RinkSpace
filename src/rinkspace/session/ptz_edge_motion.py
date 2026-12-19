"""Compare signed residuals at fixed world stations in native camera windows and untouched broadcast shots."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from . import ptz_house_fit as house, ptz_house_local as local, ptz_zoom_fit as zoom, ptz_grazing_fit as grazing
from ..review import ptz_edge_motion as edge, ptz_house_corners as corners, ptz_material_audit as material
from ..review import ptz_house_depth as depth
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from ..storage import AssetStore


# Change in apparent y at fixed sensor column. K1 terms are +.001, time terms +5 ms.
TERMS = ("k1", "k1_zoom", "pan_time", "tilt_time", "zoom_time", "readout", "zoom_row")
SITE = ("frame", "pid", "side", "station", "lo", "hi", "mix", "dy", "x", "y", "z", *TERMS)
WALL = ("frame", "board_n", "board_span", "board_dy", "board_mad", "print_n", "print_span", "print_dy",
        "print_mad", "supported", "dy", *TERMS)


def effects(g, c, j, xyz, n, rates, metres):
    uv, times, J = grazing.derivatives(g, c, j, xyz, n, np.ones(len(j), bool), metres)
    pose = c.pose(g.core, times)
    z = np.sum((xyz-pose["centre"])*pose["rotation"][:, 2], axis=1)*metres
    require((z > 0.).all() and (abs(n[:, 1]) >= .8).all(), "unresolved vertical projection")

    def trial(index, amount):
        rig = c.rig.copy()
        rig[index] += amount
        p = replace(c, rig=rig).project(g.core, j, xyz)
        require(not p["status"].any(), "projection lost under perturbation")
        return np.sum(n*(p["uv"]-uv), axis=1)

    delay = J[:, :3]*rates[j]*.005
    response = np.c_[trial(31, .001), trial(32, .001), delay, trial(37, .005),
                     delay[:, 2]*(uv[:, 1]/1079.-.5)]
    return z, response/n[:, 1, None]


def support(j, board, uv, residual, response, *, replay=False):
    """Retain vertical observations even when the full three-parameter wall fit is singular."""
    rows = []
    for ix in zoom.groups(j):
        groups, stats = [], []
        for sel in (board[ix], ~board[ix]):
            take = ix[sel]
            if not len(take):
                stats.extend([0, 0., np.nan, np.nan])
                continue
            y = residual[take]
            med = np.median(y)
            mad = np.median(abs(y-med))
            inlier = take[abs(y-med) <= 4.]
            span = np.ptp(uv[inlier, 0]) if len(inlier) else 0.
            stats.extend([len(inlier), span, med, mad])
            if len(inlier) and mad <= 3. and span >= 96.:
                groups.append(np.r_[med, np.median(response[inlier], axis=0)])
        ok = (len(groups) == 1 and stats[5] >= 384. if replay else len(groups) == 2 and stats[0] >= 3)
        ok = ok and stats[4] >= 6 and (replay or abs(stats[2]-stats[6]) <= 5.)
        ref = np.mean(groups, axis=0) if ok else np.full(len(TERMS)+1, np.nan)
        rows.append([j[ix[0]], *stats, int(ok), *ref])
    return np.asarray(rows).reshape(-1, len(WALL))


def wall_rows(v, g, c, source, idx, rates):
    a, st = zoom.current(v, g, c, source)
    paths = list(g.paths.values())
    eligible = depth.eligible(a, [k for k, p in enumerate(paths) if p["layer"] != "ice"])
    ii = np.flatnonzero(eligible & np.isin(a["frame"], idx))
    j, pid = a["frame"][ii], a["path"][ii]
    uv, n, _, xyz, status = material.geometry(g, c, pid, st[ii], j)
    require(not status.any(), "invalid wall exposure")
    ok = abs(n[:, 1]) >= .8
    if not ok.any():
        return np.empty((0, len(WALL)))
    dy = np.sum((a["uv"][ii][ok]-uv[ok])*n[ok], axis=1)/n[ok, 1]
    _, response = effects(g, c, j[ok], xyz[ok], n[ok], rates, v.w["metres"])
    board = np.array([p["layer"] == "board" for p in paths])[pid[ok]]
    return support(j[ok], board, uv[ok], dy, response)


def measure(g, c, stripe, ring, rates, metres):
    raw, audit = edge.ice_pixels(g, c, stripe, ring)
    selected = edge.readings(g, c, raw)
    sites = edge.resample(selected, len(g.keys))
    if not len(selected):
        return np.empty((0, 8)), np.empty((0, len(SITE))), audit
    j, pid = selected[:, :2].astype(int).T
    uv, n, _, xyz, status = material.geometry(g, c, pid, selected[:, 3], j)
    require(not status.any(), "invalid material point")
    pose = c.pose(g.core, c.time[j]+c.rig[37]*(uv[:, 1]/1079.-.5))
    z = np.sum((xyz-pose["centre"])*pose["rotation"][:, 2], axis=1)*metres
    valid = (abs(n[:, 1]) >= .8) & (z > 0.)
    points = np.c_[selected, z][valid]
    if not len(sites):
        return points, np.empty((0, len(SITE))), audit
    j, pid, side = sites[:, :3].astype(int).T
    s = sites[:, 3]/np.where(side < 0, 250., 100.)
    uv, n, _, xyz, status = material.geometry(g, c, pid, s, j)
    require(not status.any(), "invalid fixed station")
    ok = abs(n[:, 1]) >= .8
    z, response = effects(g, c, j[ok], xyz[ok], n[ok], rates, metres)
    return points, np.c_[sites[ok], uv[ok], z, response], audit


def evaluate(v, parent, out):
    raw = out/"native"/(v.name+".npz")
    dest = out/"sites"/raw.name
    key = dict(raw=digest(raw), terms=TERMS, code=local.source_key(
        effects, grazing.derivatives, support, wall_rows, measure, edge.ice_pixels, edge.readings, edge.stations,
        edge.resample, depth.alternatives, material.geometry, zoom.current, zoom.motion))
    if not dest.exists():
        g, c = field(v.w), v.camera()
        g.core.motion_projection_threads = 1
        data = arrays(parent/"native"/raw.name)
        rates, fx = zoom.motion(c, g.core)
        idx = data["idx"]
        wall = wall_rows(v, g, c, parent.parent/"identity", idx, rates)
        points, sites, audit = measure(g, c, data["stripe"], arrays(raw)["ring"], rates, v.w["metres"])
        house.save(dest, **key, idx=idx, pts=c.pts[idx], rates=rates[idx], fx=fx[idx],
                   wall=wall.astype("f"), points=points.astype("f"), sites=sites.astype("f"),
                   audit=audit.astype("f"), labels=[p["label"] for p in g.paths.values()])
    a = arrays(dest)
    require(all(np.array_equal(a[k], val) for k, val in key.items()), "changed station evidence")
    return len(a["sites"])


def replay_rates(c, core, valid):
    """Use a local slope on the actual source clock. Do not bridge unsupported frames or cuts."""
    rates, fx = zoom.motion(c, core)
    pose = c.pose(core, c.time)
    state = np.column_stack([pose[k] for k in ("pan", "tilt", "log_f")])
    rates[:] = np.nan
    for i in range(3, len(rates)-3):
        s = slice(i-3, i+4)
        if valid[s].all():
            dt = c.time[s]-c.time[i]
            rates[i] = dt@state[s]/(dt@dt)
    return rates, fx


def broadcast(g, rig, metres, source, pts, settings, window, paths, labels, dest, code):
    key = dict(source=settings["sha256"], pts=pts, rig=rig, code=code, tb=settings["tb"], labels0=labels)
    if not dest.exists():
        c, data, checks, stripe, arc = edge.replay(g, rig, source, pts, settings, window, paths, labels)
        j, group, xyz, n, uv, dy, quality = data
        valid = checks[:, -1] > 0
        rates, fx = replay_rates(c, g.core, valid)
        clean = np.nan_to_num(rates)
        good = (abs(n[:, 1]) >= .8) & valid[j]
        wall = np.empty((0, len(WALL)))
        if good.any():
            _, response = effects(g, c, j[good], xyz[good], n[good], clean, metres)
            wall = support(j[good], np.zeros(good.sum(), bool), uv[good], dy[good]/n[good, 1], response, replay=True)
        points, sites, audit = measure(g, c, stripe, arc["ring"], clean, metres)
        house.save(dest, **key, idx=np.arange(len(pts)), rates=rates, fx=fx, checks=checks, stripe=stripe, **arc,
                   ctrl=c.ctrl, print_rows=np.c_[j, group, xyz, n, uv, dy, quality],
                   wall=wall.astype("f"), points=points.astype("f"), sites=sites.astype("f"),
                   audit=audit.astype("f"), labels=[p["label"] for p in g.paths.values()])
    a = arrays(dest)
    require(all(np.array_equal(a[k], val) for k, val in key.items()), "changed broadcast input")
    return len(a["sites"])


def broadcast_key(cfg_file, replay_file):
    return local.source_key(edge.replay, edge.resect, edge.houses, edge.scan, edge.visible, edge.profiles,
                            edge.edges.measure, edge.edges.edge_grid, edge.edges.signed_peaks, edge.edges.intersections,
                            corners.follow, corners.wall_fit, corners.print_rows, corners.initialise, corners.decode,
                            material.stripe_columns, effects, grazing.derivatives, support, measure, edge.ice_pixels,
                            edge.readings, edge.stations, edge.resample, depth.alternatives, material.geometry,
                            replay_rates, broadcast)+digest(cfg_file)+digest(replay_file)+digest(Path(corners.resection.__file__))


def expose(info, data, previous):
    """Separate ice-only comparisons, vertical wall support and the earlier full wall PTZ diagnostic."""
    idx, pts, rates, fx = (data[k] for k in ("idx", "pts", "rates", "fx"))
    names = data["labels"]
    broadcast0 = "checks" in data
    wall = {int(a[0]):a for a in data["wall"]}
    points = data["points"]
    records, depth_pairs, exposures, blocks = [], [], [], []
    sites = data["sites"]
    by_time = {int(sites[ii[0], 0]):ii for ii in zoom.groups(sites[:, 0])}
    j0, pid, side = points[:, :3].astype(int).T
    groups = {}
    for ii in zoom.groups((j0*len(names)+pid)*3+side+1):
        j = int(j0[ii[0]])
        band = side[ii[0]] < 0
        if len(ii) < (6 if band else 4) or np.ptp(points[ii, 4]) < (384. if band else 96.):
            continue
        k = pid[ii[0]]
        groups.setdefault(j, []).append(dict(label=names[k], side=int(side[ii[0]]), n=len(ii),
                                             span=np.ptp(points[ii, 4]), z=np.median(points[ii, 7]),
                                             dy=np.median(points[ii, 5])))
    for i, j in enumerate(idx):
        w = wall.get(j)
        supported = w is not None and bool(w[9])
        pan, tilt, speed = rates[i]
        valid = np.isfinite(speed)
        base = dict(**info, frame=int(j), pts=int(pts[i]), fx=fx[i], pan=pan, tilt=tilt, zoom=speed,
                    fast=int(abs(speed) >= .6), supported=int(supported),
                    full_pair=int((info["name"], int(pts[i])) in previous))
        if broadcast0:
            base.update(zip(("print_rows", "print_span_raw", "print_error", "families", "registered"),
                            data["checks"][i]))
        current = groups.get(j, [])
        if w is not None:
            base.update(zip(WALL[1:9], w[1:9]))
        candidates = [(b["z"]-a["z"], a, b) for a in current for b in current
                      if a["label"] != b["label"] and b["z"]-a["z"] >= 6.]
        exposures.append(dict(base, direct=len(current), double=int(bool(candidates))))
        records.extend(dict(base, **a) for a in current)
        if candidates:
            _, a, b = max(candidates, key=lambda item:item[0])
            depth_pairs.append(dict(base, near=a["label"], near_side=a["side"], far=b["label"], far_side=b["side"],
                                    z_near=a["z"], z_far=b["z"], near_dy=a["dy"], far_dy=b["dy"],
                                    difference=a["dy"]-b["dy"]))
        if not (supported and valid and j in by_time and current):
            continue
        group = sites[by_time[j]]
        accepted = [list(names).index(t["label"])*3+t["side"] for t in current]
        group = group[np.isin(group[:, 1]*3+group[:, 2], accepted)]
        if not len(group):
            continue
        key = group[:, 1]*1000+(group[:, 2]+1)*300+group[:, 3]
        require(len(np.unique(key)) == len(key), "duplicate material site")
        diff = np.c_[group[:, 7], group[:, 11:]].astype(float)-w[10:]
        blocks.append((base, group, key.astype(int), diff))
    return exposures, records, depth_pairs, blocks


def overlap(a, b, mode):
    """Compare the same path, arc side and physical parameter bracketed independently in both frames."""
    _, ia, ib = np.intersect1d(a[2], b[2], assume_unique=True, return_indices=True)
    if len(ia) < 4:
        return None
    u, v = a[1][ia, 8], b[1][ib, 8]
    close_y = abs(a[1][ia, 9]-b[1][ib, 9]) <= 108.
    if mode == "edge":
        ok = (abs(u-959.5) >= 720.) & (abs(v-959.5) <= 480.) & close_y
    elif mode in ("pan", "reverse_close", "speed_close"):
        ok = (abs(u-v) <= 192.) & close_y
    else:
        ok = np.ones(len(ia), bool)
    best = None
    for k in np.unique(a[1][ia[ok], 1]*3+a[1][ia[ok], 2]+1):
        m = ok & (a[1][ia, 1]*3+a[1][ia, 2]+1 == k)
        if m.sum() < 4:
            continue
        x, y = a[1][ia[m]], b[1][ib[m]]
        # Distinct profile columns, not the number of interpolated values, determine support.
        n = min(len(np.unique(p[:, 4:6])) for p in (x, y))
        span = min(np.ptp(x[:, 8]), np.ptp(y[:, 8]))
        if n < 4 or span < 96. or (best and best[0] >= n):
            continue
        best = n, span, x, y, np.median(a[3][ia[m]]-b[3][ib[m]], axis=0)
    return best


def matching(blocks, labels, scope):
    """Greedy one-to-one matching by focal length, then motion, without using the residual as a score."""
    if not blocks:
        return []
    fx, pan, tilt, speed = (np.array([a[0][k] for a in blocks]) for k in ("fx", "pan", "tilt", "zoom"))
    name = np.array([a[0]["name"] for a in blocks])
    output = []
    fast = abs(speed) >= .6
    for mode in ("reverse", "reverse_close", "speed_close", "edge", "pan"):
        candidates = []
        for i in range(len(blocks)):
            if mode.startswith("reverse") and speed[i] > -.6:
                continue
            if mode == "speed_close" and not fast[i]:
                continue
            if mode == "edge" and not np.any(abs(blocks[i][1][:, 8]-959.5) >= 720.):
                continue
            df = abs(np.log(fx/fx[i]))
            dp, dt, dz = abs(pan-pan[i]), abs(tilt-tilt[i]), abs(speed-speed[i])
            ok = (df <= np.log(1.05)) & ((name != name[i]) if scope != "shot" else (name == name[i]))
            if mode.startswith("reverse"):
                ok &= speed >= .6
            elif mode == "speed_close":
                ok &= abs(speed) <= .1
            elif mode == "pan":
                ok &= (pan[i]-pan >= .15) & (dz <= .15) & (dt <= .08)
            else:
                ok &= (dp <= .1) & (dz <= .15) & (dt <= .08)
            cost = df+.05*dp+.1*dt
            candidates.extend((cost[k], i, k) for k in np.flatnonzero(ok))
        used = set()
        for _, i, k in sorted(candidates):
            if i in used or k in used:
                continue
            a, b = blocks[i], blocks[k]
            pick = overlap(a, b, mode)
            if pick is None:
                continue
            n, span, x, y, delta = pick
            row = dict(scope=scope, kind=mode, mount=a[0]["mount"], label=labels[int(x[0, 1])],
                       side=int(x[0, 2]), count=len(x), columns=n, span=span, station_lo=int(x[:, 3].min()),
                       station_hi=int(x[:, 3].max()), x=np.median(x[:, 8]), ref_x=np.median(y[:, 8]),
                       dx=np.median(abs(x[:, 8]-y[:, 8])), row_gap=np.median(abs(x[:, 9]-y[:, 9])),
                       raw=np.median(x[:, 7]-y[:, 7]),
                       adjusted=delta[0], **dict(zip(TERMS, delta[1:])))
            for prefix, block in (("", a), ("ref_", b)):
                row.update({prefix+key:block[0][key] for key in ("name", "pg", "pts", "fx", "zoom", "pan", "tilt")})
            output.append(row)
            used.update([i, k])
    return output


def contrasts(blocks):
    """Remove each location's static offset separately in each continuous shot."""
    if not blocks:
        return None
    key = np.concatenate([b[2] for b in blocks])
    index = np.repeat(np.arange(len(blocks)), [len(b[2]) for b in blocks])
    x = np.concatenate([b[1][:, 8] for b in blocks])
    vals = np.vstack([b[3] for b in blocks])
    dz = np.array([b[0]["zoom"] for b in blocks])[index]
    take = np.zeros(len(key), bool)
    for ii in zoom.groups(key):
        if len(ii) < 5 or max(abs(dz[ii])) < .6:
            continue
        if np.ptp(x[ii]) < 240. and np.ptp(dz[ii]) < .3:
            continue
        vals[ii] -= np.median(vals[ii], axis=0)
        take[ii] = True
    if not take.any():
        return None
    # Each shot carries equal total weight, split equally across its supported exposures.
    _, idx, count = np.unique(index[take], return_inverse=True, return_counts=True)
    return blocks[0][0], vals[take], 1./(len(count)*count[idx]), dz[take], x[take], key[take], len(count)


def fit(a, w):
    y, x = a[:, 0], a[:, 1:]
    beta = np.zeros(x.shape[1])
    for _ in range(10):
        root = np.sqrt(w/np.hypot(1., (y-x@beta)/1.5))
        beta = np.linalg.lstsq(x*root[:, None], y*root, rcond=None)[0]
    return beta, np.linalg.cond(x*root[:, None])


def score(records, coefs):
    """Station-level errors, with separate shot and programme counts to avoid counting neighbours as trials."""
    if not records:
        return {}
    a = np.vstack([r[1] for r in records])
    y = a[:, 0]
    error = y-a[:, 1:]@coefs
    lengths = np.cumsum([len(r[1]) for r in records])
    gain = [np.median(abs(ya))-np.median(abs(yb))
            for ya, yb in zip(np.split(y, lengths[:-1]), np.split(error, lengths[:-1]))]
    return dict(shots=len(records), better=int(np.sum(np.array(gain) > 0.)), exposures=sum(r[6] for r in records),
                stations=sum(len(np.unique(r[5])) for r in records), observations=len(y),
                before=np.median(abs(y)), after=np.median(abs(error)),
                p95_before=np.percentile(abs(y), 95), p95_after=np.percentile(abs(error), 95))


def models(native, extra):
    """Fit timing and lens sensitivities on the seven full programmes, then test their transfer unchanged."""
    modes = dict(lens=(0, 1), angles=(2, 3), zoom=(4,), readout=(5,), zoom_row=(6,),
                 motion=(2, 3, 4, 5), joint=(0, 1, 2, 3, 4, 5, 6))
    rows, details = [], []
    for mount in ("all", *sorted({r[0]["mount"] for r in native})):
        samples = [r for r in native if mount == "all" or r[0]["mount"] == mount]
        check = [r for r in extra if mount == "all" or r[0]["mount"] == mount]
        a = np.vstack([r[1] for r in samples])
        w = np.concatenate([r[2] for r in samples])
        for mode, terms in modes.items():
            beta = np.zeros(len(TERMS))
            cols = [0]+[i+1 for i in terms]
            beta[list(terms)], condition = fit(a[:, cols], w)
            info = dict(mount=mount, model=mode, condition=condition, **dict(zip(TERMS, beta)))
            rows.append(dict(info, **score(samples, beta),
                             **{"replay_"+k:v for k, v in score(check, beta).items()}))
            for pg in sorted({r[0]["pg"] for r in samples}):
                group = [r for r in samples if r[0]["pg"] == pg]
                others = [r for r in samples if r[0]["pg"] != pg]
                item = dict(programme=pg, mount=mount, model=mode, **score(group, beta))
                if others:
                    # Diagnostic portability only. Never hold out observations in camera reconstruction.
                    test = np.zeros(len(TERMS))
                    test[list(terms)], _ = fit(np.vstack([r[1] for r in others])[:, cols],
                                               np.concatenate([r[2] for r in others]))
                    item.update({"transfer_"+k:v for k, v in score(group, test).items()})
                details.append(item)
    return rows, details


def recheck(previous, loads):
    """Record the actual overlap of earlier same-column comparisons, also when wall support is missing."""
    output = []
    for r in previous:
        a = loads[r["name"]]
        k = list(a["labels"]).index(r["label"])
        p = a["points"]
        q = a["sites"]
        extents, sites = [], []
        for t in ("pts", "ref"):
            ix = np.flatnonzero(a["pts"] == int(r[t]))
            require(len(ix) == 1, "missing original comparison")
            j = a["idx"][ix[0]]
            s = p[(p[:, 0] == j) & (p[:, 1] == k), 3]
            extents.extend([min(s), max(s)] if len(s) else [np.nan, np.nan])
            sites.append(q[(q[:, 0] == j) & (q[:, 1] == k)])
        common, u, v = np.intersect1d(sites[0][:, 3], sites[1][:, 3], return_indices=True)
        x, y = sites[0][u], sites[1][v]
        span = min(np.ptp(x[:, 8]), np.ptp(y[:, 8])) if len(x) else 0.
        n = min(len(np.unique(m[:, 4:6])) for m in (x, y))
        ok = len(x) >= 4 and span >= 96. and n >= 4
        output.append(dict(r, a0=extents[0], a1=extents[1], b0=extents[2], b1=extents[3],
                           common=len(common), columns=n, overlap_span=span, resolved=int(ok),
                           same_site_raw=np.median(x[:, 7]-y[:, 7]) if ok else np.nan))
    return output


def common_columns(data, comparisons):
    """Compare direct readings at the same sensor x without spatial interpolation or a PTZ update."""
    p = data["points"]
    groups = {}
    labels = list(data["labels"])
    key = (p[:, 0].astype(int)*len(labels)+p[:, 1].astype(int))*3+p[:, 2].astype(int)+1
    for ii in zoom.groups(key):
        j, pid, side = p[ii[0], :3].astype(int)
        groups[j, labels[pid], side] = p[ii]
    checks = []
    for r in comparisons:
        near, far = [groups[r["frame"], r[k], r[k+"_side"]] for k in ("near", "far")]
        # Native grids start at x=24 and x=25. Require the depth separation on every individual ray.
        i, j = np.where((abs(near[:, None, 4]-far[None, :, 4]) <= 1.) &
                        (far[None, :, 7]-near[:, None, 7] >= 6.))
        require(len(np.unique(i)) == len(i) == len(np.unique(j)), "ambiguous sensor columns")
        span = np.ptp(near[i, 4]) if len(i) else 0.
        valid = len(i) >= 4 and span >= 96.
        error = near[i, 5]-far[j, 5]
        row = {k:r[k] for k in ("name", "pg", "mount", "frame", "pts", "zoom", "fast", "supported",
                               "near", "near_side", "far", "far_side", "difference")}
        checks.append(dict(row, common=len(i), span=span, resolved=int(valid),
                           delta=np.median(error) if valid else np.nan,
                           mad=np.median(abs(error-np.median(error))) if valid else np.nan))
    return checks


def tables(views, parent, out, config, workers):
    previous = corners.read_rows(parent/"matched.csv")
    prior = {(r["name"], int(r["pts"])) for r in corners.read_rows(parent/"depths.csv")}
    datasets, profiles, paths, columns = {}, {}, [], []
    labels = None
    for folder, info in (("sites", [dict(name=v.name, mount=v.mount, pg=v.pg) for v in views
                                    if (parent/"native"/(v.name+".npz")).exists()]),
                         ("broadcast", [dict(name=str(w["anchor"]), mount=w["mount"], pg="broadcast")
                                        for w in config["windows"]])):
        for r in info:
            name = r["name"]
            path = out/folder/(name+".npz")
            paths.append(path)
            a = arrays(path)
            if folder == "sites":
                paths.append(out/"native"/path.name)
                profiles[name] = {k:a[k] for k in ("idx", "pts", "points", "sites", "labels")}
            require(labels is None or np.array_equal(labels, a["labels"]), "different path ordering")
            labels = a["labels"]
            datasets[name] = expose(r, a, prior)
            columns.extend(common_columns(a, datasets[name][2]))
    old = recheck(previous, profiles)
    exp, direct, pairs, blocks = ([r for v in datasets.values() for r in v[i]] for i in range(4))
    native, replay, matched = [], [], []
    for name, items in datasets.items():
        sample = contrasts(items[3])
        if sample is not None:
            (native if name in profiles else replay).append(sample)
        if name in profiles:
            matched.extend(matching(items[3], labels, "shot"))
    for mode in ("cross", "broadcast"):
        for mount in sorted({v.mount for v in views}):
            use = [b for b in blocks if b[0]["mount"] == mount and (b[0]["pg"] == "broadcast") == (mode == "broadcast")]
            matched.extend(matching(use, labels, mode))

    requests = {v.name:{} for v in views}
    for r in previous:
        if r["kind"] == "reverse":
            for k in ("pts", "ref"):
                requests[r["name"]].setdefault(int(r[k]), set()).add(r["label"])
    for r in matched:
        if r["scope"] == "shot" and r["kind"] in ("speed_close", "reverse") and r["side"] == -1:
            for k in ("pts", "ref_pts"):
                requests[r["name"]].setdefault(r[k], set()).add(r["label"])
    with ThreadPoolExecutor(workers) as executor:
        results = executor.map(lambda v:edge.check_profiles(v, parent, out, requests[v.name]), views)
        spot = [r for rows in results for r in rows]
        readings = executor.map(lambda v:edge.paired_columns(v, out), views)
        arc_pairs = [r for group in readings for r in group]

    fits, transfer = models(native, replay)
    for key, data in (("exposures", exp), ("ice", direct), ("depths", pairs), ("recheck", old),
                      ("matches", matched), ("models", fits), ("programmes", transfer), ("profiles", spot),
                      ("columns", columns), ("bands_arcs", arc_pairs)):
        paths.append(out/(key+".csv"))
        csv_file(paths[-1], data)

    def summary(tag, rows, data):
        fast = [r for r in rows if r["fast"]]
        double = [r for r in data if r["fast"] and r["supported"]]
        added = [r for r in double if not r["full_pair"]]
        target = [b for b in blocks if b[0]["fast"] and (b[0]["pg"] == tag or
                  (tag == "all" and b[0]["pg"] != "broadcast"))]
        prior_n = sum(r["full_pair"] for r in fast)
        paired = sum(r["resolved"] for r in columns if r["fast"] and r["supported"] and
                     (r["pg"] == tag or (tag == "all" and r["pg"] != "broadcast")))
        result = dict(pg=tag, exposures=len(rows), fast=len(fast), fixed=len(target),
                      ice_pairs=sum(r["double"] for r in fast), vertical_pairs=len(double), common_columns=paired,
                      previous=prior_n, additional=len(added), union=prior_n+len(added))
        if tag == "broadcast":
            result["registered"] = int(sum(r["registered"] for r in rows))
        return result

    pg = [summary(tag, [r for r in exp if r["pg"] == tag], [r for r in pairs if r["pg"] == tag])
          for tag in sorted({v.pg for v in views})]
    pg.append(summary("broadcast", [r for r in exp if r["pg"] == "broadcast"],
                      [r for r in pairs if r["pg"] == "broadcast"]))
    totals = summary("all", [r for r in exp if r["pg"] != "broadcast"], [r for r in pairs if r["pg"] != "broadcast"])
    pairs_summary = []
    for mode, kind in sorted({(r["scope"], r["kind"]) for r in matched}):
        group = [r for r in matched if r["scope"] == mode and r["kind"] == kind]
        err = abs(np.array([r["adjusted"] for r in group]))
        pairs_summary.append(dict(scope=mode, kind=kind, pairs=len(group),
                                  shots=len({tuple(sorted((r["name"], r["ref_name"]))) for r in group}),
                                  median=np.median(err), p95=np.percentile(err, 95)))
    return dict(totals=totals, programmes=pg, comparisons=pairs_summary,
                hashes={p.relative_to(out).as_posix():digest(p) for p in paths})


def run(args):
    views, identity, cfg, inputs, _ = material.context(args)
    material.confirmed(identity, inputs)
    root = args.spec.resolve().parent
    parent = identity.parent/"zoom"
    previous = read(parent/"summary.json")
    require(previous["key"] == dict(code=digest(Path(zoom.__file__)), controls=digest(parent/"materials.json"),
                                     physical=digest(Path(grazing.__file__)))
            and read(parent/"materials.json")["key"]["identity"] == digest(identity/"summary.json")
            and all(digest(parent/k) == val for k, val in previous["hashes"].items()), "changed zoom evidence")
    out = (identity.parent/"edge_motion").resolve()
    require(out.parent == identity.parent and out.name == "edge_motion", "edge-motion folder")
    for folder in ("native", "sites", "broadcast"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cfg_file, replay_file = root/"ptz_ice_corners.json", root/"ptz_edge_motion.json"
    settings, spec = read(cfg_file), read(replay_file)
    require(spec["schema"] == "rinkspace.ptz-edge-motion/1" and len(spec["opposite"]) == 7,
            "invalid edge-motion configuration")
    media = (AssetStore(Path.cwd()).data/"events"/root.name/"media"/"originals").resolve()
    source = (media/settings["source"]).resolve()
    require(source.parent == media and digest(source) == settings["sha256"], "wrong broadcast")
    excluded = corners.ranges(root, {v.pg for v in views}, settings)
    excluded.extend([w["first"], w["last"]+settings["step"]] for w in settings["windows"])
    code = broadcast_key(cfg_file, replay_file)
    key = dict(zoom=digest(parent/"summary.json"), review=digest(Path(edge.__file__)),
               fit=digest(Path(__file__)), broadcast=code, excluded=list(excluded))
    receipt = out/"summary.json"
    if receipt.exists():
        result = read(receipt)
        require(result["key"] == key and all(digest(out/k) == val for k, val in result["hashes"].items()),
                "changed edge-motion results")
        print("verified fixed stations", result["totals"], flush=True)
        return 0

    lookup = {v.name:v for v in views}
    def process(v):
        if (parent/"native"/(v.name+".npz")).exists():
            edge.native(v, parent, out)
            evaluate(v, parent, out)

    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(process, views))
    for window in spec["windows"]:
        pts = corners.unused(window, settings, excluded)
        excluded.append([window["first"], window["last"]+settings["step"]])
        require(window["print"] in ("reference", "opposite"), "unrecognised print group")
        v = lookup[settings["mounts"][window["mount"]][0]]
        require(v.mount == window["mount"], "mismatched camera witness")
        g = field(v.w)
        g.core.motion_projection_threads = 1
        paths = spec["opposite"] if window["print"] == "opposite" else settings["print_paths"]
        dest = out/"broadcast"/(str(window["anchor"])+".npz")
        broadcast(g, v.camera().rig, v.w["metres"], source, pts, settings, window, paths,
                  cfg["lines"][8:10], dest, code)
    result = tables(views, parent, out, spec, args.workers)
    require(result["totals"]["exposures"] == previous["totals"]["window"] and
            result["totals"]["fast"] == previous["totals"]["fast"] and
            result["totals"]["previous"] == previous["totals"]["simultaneous"], "incomplete motion coverage")
    save_json(receipt, dict(key=key, **result))
    print("fixed stations", result["totals"], flush=True)
    return 0
