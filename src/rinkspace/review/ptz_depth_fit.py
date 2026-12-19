"""Depth contrasts and persistent ice-material diagnostics from the same native exposures."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

from . import ptz_balance as pb, ptz_parallax as pp, ptz_shift as sr, ptz_quality as pq
from .ptz_inputs import digest, require, read, frames
from .ptz_audit import save_json
from .ptz_geometry import on_ice, residuals
from .ptz_report import csv_file
from .ptz_replay import arrays
from ..session import ptz_joint as pj, ptz_parallax as pa
from ..session.ptz_experiment import save_arrays


def gather(ctx, workers, *, earlier_runs=()):
    from shutil import copyfile

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    evidence = read(parent / "evidence.json")
    for h, expected in evidence.items():
        copyfile(parent / h, out / h)
        require(digest(out / h) == expected, "changed reread")
    save_json(out / "evidence.json", evidence)
    tie = {groups[key][1] for key in side}
    return sr.collect(tasks, groups, tie, spec, ref, src, parent, out, workers,
                      border_source=borders, earlier_runs=earlier_runs)


def coordinates(f, c, frame, uv, metres):
    xy, _ = on_ice(f.core, c, frame, uv)
    return xy * metres


def projected_paths(f, c, frame):
    # Dense polyline only for initialisation. Score the final tangent trace by native rolling projection.
    xyz = []
    paths = []
    t = []
    kinds = []
    for pid, key in enumerate(f.keys):
        p = f.paths[key]
        if p["layer"] != "ice":
            continue
        n = 32 if p["kind"] == 0 else 128
        s = np.linspace(0, 1, n + 1)
        xyz.append(f.exact(key, s))
        paths.extend([pid] * len(s))
        t.extend(s)
        label = p["label"].rsplit(":", 1)[-1]
        kinds.extend(
            [
                (
                    pq.CONTOUR
                    if p["kind"] == 6
                    else (
                        pq.RISE
                        if label in ("inner", "outer")
                        else pq.FALL if label in ("center", "middle") else pq.LINE
                    )
                )
            ]
            * len(s)
        )
    path = np.asarray(paths)
    good = np.flatnonzero(path[1:] == path[:-1])
    xyz = np.vstack(xyz)
    ts = np.asarray(t)
    for first in range(0, len(frame), 32):
        batch = frame[first : first + 32]
        p = c.project(f.core, np.repeat(batch, len(xyz)), np.tile(xyz, (len(batch), 1)))
        xy = p["uv"].reshape(len(batch), -1, 2)
        xy[p["status"].reshape(len(batch), -1) != 0] = np.nan
        for i, v in zip(batch, xy):
            a, b = v[good], v[good + 1]
            take = (
                np.isfinite(a + b).all(1)
                & (np.minimum(a, b) < [1980.0, 1140.0]).all(1)
                & (np.maximum(a, b) > [-60.0, -60.0]).all(1)
            )
            j = good[take]
            yield i, v[j], v[j + 1] - v[j], path[j], ts[j], ts[j + 1] - ts[j], np.asarray(kinds)[j]


def candidates(f, c, a):
    """Only same-type competitors. A nearby fragment alone cannot switch a material."""
    n = len(a["uv"])
    alt = np.full(n, -1, int)
    seed = np.zeros(n)
    distance = np.full(n, np.inf)
    for i, start, step, pid, t, dt, family in projected_paths(f, c, np.unique(a["frame"])):
        ii = np.flatnonzero(a["frame"] == i)
        if not len(pid):
            continue
        v = a["uv"][ii, None] - start[None]
        norm = np.maximum(1e-12, np.sum(step**2, axis=1))
        u = np.einsum("ijk,jk->ij", v, step) / norm
        err = np.linalg.norm(v - u.clip(0.0, 1.0)[:, :, None] * step, axis=2)
        # Preserve the family's signed edge. Straight and curved dark stripes share two-flank semantics.
        ok = (a["family"][ii, None] == family) & (a["path"][ii, None] != pid)
        ok &= abs(a["normal"][ii] @ step.T) < 0.60 * np.sqrt(norm)
        ok &= (err < 7.0) & (err + 2.0 < abs(a["error"][ii, None]))
        err[~ok] = np.inf
        j = np.argmin(err, axis=1)
        h = np.flatnonzero(np.isfinite(err[np.arange(len(j)), j]))
        use = ii[h]
        best = j[h]
        alt[use] = pid[best]
        seed[use] = t[best] + dt[best] * u[h, best].clip(0.0, 1.0)
        distance[use] = err[h, best]
    return alt, seed, distance


def native_trace(f, c, a, path, seed):
    """Solve intersections of one local branch with the transverse scan lines in the actual image."""
    offsets = np.array([-108.0, -82.0, -58.0, -38.0, -22.0, 0.0, 22.0, 38.0, 58.0, 82.0, 108.0])
    values = np.full((len(path), len(offsets)), np.nan)
    stations = np.full(len(path), np.nan)
    for pid in np.unique(path):
        ix = np.flatnonzero(path == pid)
        key = f.keys[pid]
        cyclic = f.paths[key]["kind"] == 1
        t = seed[ix].copy()
        T = a["normal"][ix, ::-1] * [1.0, -1.0]

        def point(s):
            x, d = f.at(key, s % 1.0 if cyclic else np.clip(s, 0.0, 1.0))
            q = c.project(f.core, np.repeat(a["frame"][ix], len(s) // len(ix)), x, jac=True)
            shape = (len(ix), -1, 2)
            z = q["uv"].reshape(shape) - a["uv"][ix, None]
            direction = np.einsum("ijk,ik->ij", q["jacobian_xyz"], d).reshape(shape)
            dx = np.einsum("ijk,ik->ij", direction, T)
            xx = np.einsum("ijk,ik->ij", z, T)
            yy = np.einsum("ijk,ik->ij", z, a["normal"][ix])
            ok = (
                (q["status"].reshape(dx.shape) == 0)
                & (abs(dx) > 1.0)
                & (abs(dx) > 0.55 * np.linalg.norm(direction, axis=2))
            )
            return xx, yy, dx, ok

        st = np.broadcast_to(t[:, None], (len(ix), len(offsets))).copy()
        valid = np.ones(st.shape, bool)
        for it in range(6):
            x, y, d, ok = point(st.ravel())
            valid &= ok
            if it == 0:
                sign = np.sign(d)
            valid &= np.sign(d) == sign
            if it < 5:
                st += np.clip(np.divide(offsets - x, d, out=np.zeros_like(x), where=valid), -0.18, 0.18)
        valid &= (abs(offsets - x) < 0.05) & np.isfinite(y)
        if cyclic:
            valid &= abs(st - t[:, None]) < 0.245
        values[ix] = np.where(valid, y, np.nan)
        stations[ix] = st[:, len(offsets) // 2] % 1.0 if cyclic else st[:, len(offsets) // 2].clip(0, 1)
    return offsets, values, stations


def trace_scores(raw, lines):
    """Score an aligned dark stripe or a signed transition, at the measured native width."""
    a = raw.astype('f')
    left, centre, right = (x.mean(-1) for x in (a[:, :, :2], a[:, :, 2:5], a[:, :, 5:]))
    inside = (a > 96).all(-1) & (a < 235).all(-1)
    dip = np.minimum(left, right) - centre
    delta = right - left
    strength = np.where(lines[:, None], dip, delta)
    return np.where(inside, strength, np.nan)


def trace_competition(input_scores, lines, amplitude):
    # Demand several independent, spatially separated contrasts on both sides.
    mid = input_scores.shape[-1] // 2
    a, b = input_scores
    valid = np.isfinite(a + b)
    valid[:, mid] = False
    scale = np.maximum(np.where(lines, 2.2, 4.5), amplitude * 0.30)
    if not len(a):
        return np.empty(0, bool), np.empty(0, int), np.empty(0)
    diff = np.where(valid, (b - a) / scale[:, None], 0.0).clip(-3.0, 3.0)
    wins = valid & (b >= scale[:, None]) & (diff > 0.32)
    support = wins.sum(1)
    margin = diff.sum(1) / np.maximum(1, valid.sum(1))
    select = (wins[:, :mid].sum(1) >= 1) & (wins[:, mid + 1 :].sum(1) >= 1) & (support >= 4) & (margin > 0.42)
    return select, support, margin


def inspect_paths(w, k, f, c, out):
    pg = w["scope"]["programme_id"]
    path = out / pg / (k + "_icecheck.npz")
    if not path.exists():
        return
    raw = arrays(path)
    require(
        str(raw["source"]) == w["source_sha256"] and np.array_equal(raw["pts"], c.pts[raw["frame"]]),
        "ice source clock",
    )
    a = {h: raw[h].copy() for h in ("path", "normal", "frame", "family", "index", "pts", "used")}
    a["uv"] = raw["uv"] + raw["normal"] * raw["measurements"][:, :, 0].mean(0)[:, None]
    a["error"] = 0.5 * (raw["short_joint"] + raw["long_joint"])
    a["width"] = raw["measurements"][:, :, 2].mean(0)
    a["amp"] = raw["measurements"][:, :, 1].mean(0)
    a["world"] = coordinates(f, c, a["frame"], a["uv"], w["metres"])
    high = np.flatnonzero(a["used"] & (abs(a["error"]) >= 4.0) & np.isfinite(a["world"]).all(1))
    alt = np.full(len(a["path"]), -1, int)
    altseed = np.zeros(len(alt))
    mindist = np.full(len(alt), np.inf)
    alt[high], altseed[high], mindist[high] = candidates(f, c, {h: v[high] for h, v in a.items()})
    j = np.flatnonzero(alt >= 0)
    with np.load(out / "fit" / pg / (k + ".npz")) as q:
        orig = q["station"][a["index"][j]]
    sub = {h: v[j] for h, v in a.items()}
    dx, ys, _ = native_trace(f, c, sub, sub["path"], orig)
    _, yr, station = native_trace(f, c, sub, alt[j], altseed[j])
    middle = len(dx) // 2
    # Re-anchor both predicted traces on the same pixel before looking at the neighbouring stripes.
    traces = np.stack([ys, yr])
    centred = traces - traces[:, :, middle, None]
    profile = np.array([-0.96, -0.75, -0.15, 0.0, 0.15, 0.75, 0.96])
    rawscan = np.zeros((2, len(j), len(dx), len(profile)), np.uint8)
    boxes, _ = pb.occluders(w, c.pts)
    if len(j):
        first = int(sub["frame"].min())
        for m, planes, _ in frames(w, c.pts[first : int(sub["frame"].max()) + 1]):
            i = m + first
            take = np.flatnonzero(sub["frame"] == i)
            if not len(take):
                continue
            v = sub["normal"][take, None, None]
            base = sub["uv"][take, None, None] + v[..., ::-1] * [1, -1] * dx[None, :, None, None]
            span = sub["width"][take].clip(3.0, 25.0)[:, None, None]
            for h in range(2):
                offset = centred[h, take, :, None] + span * profile
                xy = base + v * offset[:, :, :, None]
                rawscan[h, take] = sr.sample(planes[0], np.nan_to_num(xy, nan=-2.0), boxes[i] + w["hud"])
    line = sub["family"] == pq.LINE
    scores = np.stack([trace_scores(y, line) for y in rawscan])
    # Signed edges must have the same observed polarity as the measured anchor.
    if len(j):
        scores[:, ~line] *= np.sign(scores[0, ~line, middle])[None, :, None]
    pick, support, margin = trace_competition(scores, line, sub["amp"])
    valid = np.isfinite(traces[:, :, middle]).all(0)
    pick &= valid & (abs(yr[:, middle]) <= 4.0) & (abs(yr[:, middle]) + 2.5 < abs(ys[:, middle]))
    save_arrays(
        out / pg / (k + "_trace.npz"),
        **a,
        near=alt,
        distance=mindist,
        candidates=j,
        station=station,
        score=scores,
        offset=dx,
        trace=traces,
        raw=rawscan,
        select=pick,
        support=support,
        margin=margin,
        parent=digest(path),
    )
    print("along-track check", pg, k, len(high), len(j), int(pick.sum()), flush=True)


def recurring(frame, ok, radius=4):
    """A burst of points from one image cannot confirm its own identity."""
    times = np.unique(frame[ok])
    return ok & (
        (np.searchsorted(times, frame + radius, side="right") - np.searchsorted(times, frame - radius)) >= 3
    )


def repeats(pool, radius=0.18, minimum=6):
    """Count independent native exposures in each programme, for the same source line."""
    from scipy.spatial import cKDTree

    hits = {h: np.zeros(len(xy), bool) for h, (xy, t) in pool.items()}
    for h, (xy, t) in pool.items():
        if not len(xy):
            continue
        votes = np.zeros(len(xy), int)
        for other, (points, clock) in pool.items():
            if len(np.unique(clock)) < minimum:
                continue
            tree = cKDTree(points)
            for off in range(0, len(xy), 128):
                groups = tree.query_ball_point(xy[off : off + 128], radius, return_sorted=False)
                for j, ids in enumerate(groups):
                    if len(ids) >= minimum and len(np.unique(clock[ids])) >= minimum:
                        votes[off + j] += 1
                        if other == h:
                            hits[h][off + j] = True
        hits[h] &= votes >= 2
    return hits


def foreign_pool(ctx, traces):
    """Find recurrent foreign marks outside all modelled ice curves, corroborated in another programme."""
    from scipy.spatial import cKDTree

    tasks, _, _, spec, _, _, _, _, out = ctx
    pools = defaultdict(lambda: defaultdict(list))
    labels = {}
    for pg, w in tasks.items():
        first = next((k for name, k in traces if pg == name), None)
        if first is None:
            continue
        obj, scene = pa.context(w, spec["targets"])
        with np.load(out / "fit" / pg / (first + ".npz")) as z:
            f = scene.shifted(obj, z["delta"][pj.NC :])
        labels[pg] = [f.paths[key]["label"] for key in f.keys]
        mesh = {
            i: cKDTree(f.exact(key, np.linspace(0, 1, 1501))[:, :2] * w["metres"])
            for i, key in enumerate(f.keys)
            if f.paths[key]["layer"] == "ice"
        }
        tree = cKDTree(np.vstack([m.data for m in mesh.values()]))
        for (name, k), a in traces.items():
            if name != pg:
                continue
            ii = np.flatnonzero(
                a["used"] & (abs(a["error"]) >= 5) & (a["family"] == pq.LINE) & np.isfinite(a["world"]).all(1)
            )
            ii = ii[tree.query(a["world"][ii])[0] > 0.35]
            for h in np.unique(a["path"][ii]):
                u = ii[a["path"][ii] == h]
                u = u[mesh[h].query(a["world"][u])[0] > 0.45]
                if len(u):
                    pools[labels[pg][h]][pg].append((k, u))
    masks = {key: np.zeros(len(a["index"]), bool) for key, a in traces.items()}
    for by_pg in pools.values():
        if len(by_pg) < 2:
            continue

        def combined(pg, h):
            return np.concatenate([traces[pg, k][h][idx] for k, idx in by_pg[pg]])

        hits = repeats({pg: (combined(pg, "world"), combined(pg, "pts")) for pg in by_pg})
        for pg, items in by_pg.items():
            start = 0
            for k, u in items:
                masks[pg, k][u] = hits[pg][start : start + len(u)]
                start += len(u)
    return masks, labels


def identify(ctx, traces):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    masks, labels = foreign_pool(ctx, traces)
    decisions = []
    for (pg, k), a in traces.items():
        w = tasks[pg]
        j = a["candidates"]
        approve = a["select"] & (a["family"][j] == pq.LINE)
        u = j[approve]
        seed = a["station"][approve]
        alt = a["near"][u]
        raw = arrays(out / pg / (k + "_icecheck.npz"))
        ids = a["index"]
        with np.load(src / pg / (k + "_packet.npz")) as z:
            require(
                len(np.unique(ids)) == len(ids)
                and (ids < int(z["primary"])).all()
                and not np.isin(ids, z["ids"]).any()
                and not z["fixed"][ids].any()
                and np.array_equal(z["path"][ids], a["path"])
                and np.array_equal(z["uv"][ids], raw["uv"]),
                "untrusted material index",
            )
        with np.load(out / "fit" / pg / (k + ".npz")) as z:
            old = abs(z["err"][ids])
        good = np.zeros(len(ids), bool)
        station = np.zeros(len(ids))
        proof = np.zeros(len(ids), int)
        proof[j] = a["support"]
        margin = np.zeros(len(ids))
        margin[j] = a["margin"]
        if len(u):
            # Require a win at the untouched measured pixel in both calibrations, and in each independent scan.
            obj, scene = pa.context(w, spec["targets"])
            base = pb.load_camera(w, k, pb.seed_camera(w, k), "solution")
            trial = dict(
                path=alt,
                row=np.arange(len(u)),
                frame=a["frame"][u],
                station=seed,
                radius=np.full(len(u), 0.025),
                keep=np.ones(len(u), bool),
                fixed=np.zeros(len(u), bool),
            )
            take = np.ones(len(u), bool)
            for directory, version in ((parent, "prior"), (out, "joint")):
                with np.load(directory / "fit" / pg / (k + ".npz")) as z:
                    f = scene.shifted(obj, z["delta"][pj.NC :])
                    c = replace(base, rig=z["rig"], ctrl=z["ctrl"])
                # A preceding material pass may already have replaced this path in its solver checkpoint.
                # The public replay keeps every measured row at its original identity.
                with np.load(directory / pg / (k + "_replay_joint.npz")) as replay:
                    err = abs(replay["err"][ids[u]])
                for m, which in enumerate(("short", "long", "original")):
                    uv = raw["uv"][u]
                    if m < 2:
                        uv = uv + raw["measurements"][m, u, 0, None] * a["normal"][u]
                    v = residuals(f, dict(trial, uv=uv), c, init=seed)
                    e = np.linalg.norm(v["duv"], axis=1)
                    before = err if m == 2 else abs(raw[which + "_" + version][u])
                    take &= (e <= 3.5) & (e + 2.5 < before)
            station[u] = v["s"]
            for h, n in set(zip(a["path"][u], alt)):
                selected = (a["path"][u] == h) & (alt == n)
                good[u] |= recurring(a["frame"][u], take & selected)
        unknown = masks[pg, k] & ~good & (old >= 4.0)
        ix = np.flatnonzero(good | unknown)
        for i in ix:
            h = a["path"][i]
            near = a["near"][i] if good[i] else -1
            decisions.append(
                dict(
                    programme=pg,
                    shot=k,
                    pts=a["pts"][i],
                    row=ids[i],
                    original=h,
                    axis="xy"[np.argmax(abs(a["normal"][i]))],
                    label=labels[pg][h],
                    action="rebind" if good[i] else "foreign",
                    destination=near,
                    material=labels[pg][near] if good[i] else "unknown",
                    source_error=old[i],
                    x=raw["uv"][i, 0],
                    y=raw["uv"][i, 1],
                    world_x=a["world"][i, 0],
                    world_y=a["world"][i, 1],
                    support=proof[i],
                    margin=margin[i],
                    station=station[i],
                    factor=0.5 if good[i] else 0.05,
                )
            )
    return decisions


def audit_materials(ctx, events, dest, *, original_runs=None):
    """Carry every original run through PTZ, reassignment and foreign-mark classification separately."""
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    rows = defaultdict(list)
    for r in events:
        rows[r["programme"], r["shot"]].append(r)
    # A camera guard may also move a shot with no material changes.
    for pg, k in groups:
        if (out / pg / (k + "_icecheck.npz")).is_file():
            rows.setdefault((pg, k), [])
    seen = {}
    for (pg, k), items in rows.items():
        w = tasks[pg]
        z = arrays(dest / pg / (k + "_replay_joint.npz"))
        ridges = {r["row"]: r["independent_repeat"] for r in items if r.get("mark")}
        for r in items:
            if r.get("additional"):
                v = abs(z["err"][r["row"]])
                r.update(same_label=v, resolved=v)
        items = [r for r in items if not r.get("additional")]
        if not items and not (out / pg / (k + "_icecheck.npz")).is_file():
            continue
        a = arrays(out / pg / (k + "_icecheck.npz"))
        obj, scene = pa.context(w, spec["targets"])
        f = scene.shifted(obj, z["delta"][pj.NC :])
        c = replace(pb.load_camera(w, k, pb.seed_camera(w, k), "solution"), rig=z["rig"], ctrl=z["ctrl"])
        count = len(a["index"])
        ids = np.array([r["row"] for r in items], dtype=int)
        order = np.argsort(a["index"])
        ix = order[np.searchsorted(a["index"][order], ids)]
        require(np.array_equal(a["index"][ix], ids) and a["used"][ix].all(), "lost material trace")
        moved = np.array([r["action"] == "rebind" for r in items], dtype=bool)
        require(np.array_equal(ids[moved], z.get("material_ids", [])), "changed material rows")
        rebound, foreign = np.zeros((2, count), bool)
        rebound[ix[moved]] = True
        foreign[ix[~moved]] = True
        new = abs(z["err"][ids])
        new[moved] = abs(z.get("material_error", np.empty(0)))
        for r, u, v in zip(items, ids, new):
            r.update(same_label=abs(z["err"][u]), resolved=v)
        with np.load(src / pg / (k + "_packet.npz")) as srcfile:
            base = {h: srcfile[h][a["index"]] for h in pj.MATERIAL}
        target = dict(base, path=base["path"].copy(), station=base["station"].copy(), radius=base["radius"].copy())
        target["station"][rebound] = [r["station"] for r in items if r["action"] == "rebind"]
        target["radius"][rebound] = 0.025
        target["path"][rebound] = [r["destination"] for r in items if r["action"] == "rebind"]

        def repeat(geometry):
            errors = []
            for m in a["measurements"]:
                uv = a["uv"] + a["normal"] * m[:, 0, None]
                e = residuals(f, dict(geometry, uv=uv), c)["err"]
                require(np.isfinite(e[a["used"]]).all(), "invalid repeat")
                errors.append(e)
            return abs(np.mean(errors, axis=0))

        old = repeat(base)
        new = repeat(target)
        marked = new.copy()
        # The full scan can identify a texture that was missed in the initial trace.
        for i, row in enumerate(a["index"]):
            if row in ridges:
                marked[i] = ridges[row]
                foreign[i] = True
        axis = np.argmax(abs(a["normal"]), axis=1)
        buckets = defaultdict(list)
        for i in np.flatnonzero(a["used"]):
            buckets[int(a["pts"][i]), int(a["path"][i]), "xy"[axis[i]]].append(i)
        for key, idx in buckets.items():
            hi = abs(0.5 * (a["short_joint"][idx] + a["long_joint"][idx])) >= 6.0
            m = np.asarray(idx)[hi]
            votes = lambda mask: len(m) > 0 and int(mask[m].sum()) * 2 > len(m)
            seen[pg, k, *key] = (np.median(old[idx]), np.median(new[idx]), votes(rebound), votes(foreign),
                                 np.median(marked[idx]))
    report = fixed_runs(out, seen)
    csv_file(dest / "materials.csv", events)
    csv_file(dest / "material_runs.csv", report)
    if original_runs is not None:
        before = pp.rows(original_runs / "resolved" / "material_runs.csv")
        previous = fixed_runs(original_runs, seen)
        require(len(before) == len(previous), "changed number of original runs")
        for a, b in zip(before, previous):
            require(all(a[h] == b[h] for h in ("programme", "shot", "path", "axis", "first", "last", "high")),
                    "changed original run addresses")
            b.update(prior_same_label=a["same_label_high"], prior_reassigned=a["reassigned_high"])
            if "with_ridge_high" in a:
                b["prior_with_ridge"] = a["with_ridge_high"]
        csv_file(dest / "previous_runs.csv", previous)
    return report


def fixed_runs(out, seen):
    """Reapply identical exposure groups to the final cameras, including groups no longer triggering."""
    by_run = defaultdict(list)

    def group(r):
        return (r["programme"], r["shot"], int(r["path"]), r["axis"])

    ice = {(*group(r), int(r["pts"])): r for r in pp.rows(out / "icecheck.csv")}
    for r in pp.rows(out / "persistent.csv"):
        if r["variant"] != "joint":
            continue
        pg, k, h, axis = group(r)
        t = int(r["pts"])
        event = ice[pg, k, h, axis, t]
        if event["status"] != "consistent":
            continue
        v = float(event["joint"])
        key = (pg, k, t, h, axis)
        require(key in seen, "missing fixed exposure")
        same, after, other, foreign, marked = seen[key]
        by_run[group(r), r["first"], r["last"]].append(
            (v >= 6.0, same >= 6.0, after >= 6.0, other and v >= 6.0, foreign and v >= 6.0, marked >= 6.0)
        )
    report = []
    for r in pp.rows(out / "runs.csv"):
        raw, same, new, other, unknown, marked = (
            np.sum(by_run[group(r), r["first"], r["last"]], axis=0, dtype=int) if int(r["usable"]) else (0,) * 6
        )
        require(raw == int(r["high"]), "persistent support")
        label = (
            "insufficient"
            if raw < 6
            else "rebind" if other * 2 > raw else "foreign" if unknown * 2 > raw else "unresolved"
        )
        report.append(
            dict(
                r,
                same_label_high=same,
                reassigned_high=new,
                other_dominant=other,
                foreign_dominant=unknown,
                with_ridge_high=marked,
                classification=label,
            )
        )
    return report


def material_summary(tasks, events, runs):
    from .ptz_report import summary

    result = {}
    for pg in tasks:
        records = {}
        for action in ("rebind", "foreign"):
            a = [r for r in events if r["programme"] == pg and r["action"] == action]
            records[action] = {h: summary([r[h] for r in a]) for h in ("source_error", "same_label", "resolved")}
            records[action].update(exposures=len(set(r["pts"] for r in a)))
        selected = [r for r in runs if r["programme"] == pg and int(r["high"]) >= 6]
        records["runs"] = dict(Counter(r["classification"] for r in selected))
        records["same_label_high"] = sum(int(r["same_label_high"]) >= 6 for r in selected)
        records["reassigned_high"] = sum(int(r["reassigned_high"]) >= 6 for r in selected)
        records["with_ridge_high"] = sum(int(r["with_ridge_high"]) >= 6 for r in selected)
        result[pg] = records
    return result


def compare_depth(tasks, out, dest):
    from .ptz_report import summary

    points = []
    for filename, variant, label in (
        (out, "prior", "before"),
        (out, "joint", "depth"),
        (dest, "joint", "resolved"),
    ):
        for r in pp.rows(filename / "synchronous.csv"):
            if r["variant"] != variant or not r["edge"]:
                continue
            points.append(dict(r, variant=label))
    result = {pg: {} for pg in tasks}
    for pg in tasks:
        support = None
        for label in ("before", "depth", "resolved"):
            items = [r for r in points if r["programme"] == pg and r["variant"] == label]
            keys = {(r["shot"], r["pts"], r["edge_n"], r["edge_labels"]) for r in items}
            require(len(keys) == len(items) and (support is None or keys == support), "changed joint frames")
            support = keys
            result[pg][label] = {
                h: summary([abs(float(r[h])) for r in items]) for h in ("common", "gap", "edge", "minus_edge")
            }
    csv_file(dest / "contrast.csv", points)
    return result


def depth_panel(result):
    from html import escape

    def fmt(z):
        return "—" if z is None else f"{z:.2f}"

    rows = []
    details = []
    for pg, items in result["contrast"].items():
        name = escape(pg)
        a, b = items["before"], items["resolved"]

        def change(h):
            return fmt(a[h]["p50"]) + " → " + fmt(b[h]["p50"])

        rows.append(
            f'<tr><td>{name}</td><td>{a["gap"]["n"]}</td>'
            + "".join(f"<td>{change(h)}</td>" for h in ("minus_edge", "common", "edge", "gap"))
            + "</tr>"
        )
        m = result["material"][pg]
        swap = m["rebind"]
        unknown = m["foreign"]
        details.append(
            f'<p>{name}　改绑 {swap["resolved"]["n"]} 点，原绑定 {fmt(swap["source_error"]["p50"])}，'
            f'只改 PTZ {fmt(swap["same_label"]["p50"])}，新绑定 {fmt(swap["resolved"]["p50"])} 像素。'
            f'未建模疑点 {unknown["resolved"]["n"]} 点，仍按原线计 {fmt(unknown["resolved"]["p50"])} 像素。'
            f'沿用景深阶段的原片段，至少 6 次复读仍达 6 像素的有 {m["same_label_high"]} 段，'
            f'按新绑定计有 {m["reassigned_high"]} 段。</p>'
        )
    return (
        "<h2>双圈与广告的相对横偏</h2><p>每帧先算两圈平均横偏减广告竖边横偏，再取绝对值的中位数。"
        "同一曝光的整体横移会相消。表内从上轮副机到本轮最终候选，单位为原画像素。</p>"
        '<div class="scroll"><table><thead><tr><th>节目</th><th>同帧数</th><th>相对偏差</th><th>双圈</th>'
        '<th>竖边</th><th>圈距</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
        "<h2>材料改绑与原读数</h2><p>以下按相同读点分别列出景深解、重算相机后原标签、新标签的绝对误差中位数。"
        "改绑按原权重的一半参与，未建模疑点保留 5% 权重。所有疑点仍计入下方原标签统计。</p>" + "".join(details)
    )


def trace_all(ctx, parts, workers):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    qs, proposals, cameras = parts[:3]

    def one(pg, k):
        w = tasks[pg]
        obj, scene = pa.context(w, spec["targets"])
        f = scene.shifted(obj, proposals["joint"][pg, k][pj.NC :])
        f.core.motion_projection_threads = 2
        inspect_paths(w, k, f, cameras[pg, k, "joint"], out)
        return arrays(out / pg / (k + "_trace.npz"))

    with ThreadPoolExecutor(workers) as pool:
        jobs = {
            key: pool.submit(one, *key) for key in groups if (out / key[0] / (key[1] + "_icecheck.npz")).exists()
        }
        return {key: v.result() for key, v in jobs.items()}


def draw_path(overlay, f, c, t, xyz, origin, colour):
    p = c.project(f.core, np.full(len(xyz), np.searchsorted(c.pts, t)), xyz)
    uv = p["uv"] - origin
    visible = np.flatnonzero((p["status"] == 0) & (np.max(abs(uv), axis=1) < 4000.0))
    for arc in np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1):
        if len(arc) > 1:
            cv2.polylines(overlay, [np.rint(uv[arc]).astype(np.int32)], False, colour, 1, cv2.LINE_AA)


def proof_panel(ctx, events, dest, cameras, proposals, photos):
    """Show the actual raw pixels alongside the two projected ice paths at exactly the same crop."""
    from html import escape

    tasks, _, _, spec = ctx[:4]
    lookup = {(r["programme"], int(r["pts"])): r for r in photos}
    examples = []
    for pg, w in tasks.items():
        obj, scene = pa.context(w, spec["targets"])
        for action in ("rebind", "foreign"):
            bucket = defaultdict(list)
            for r in events:
                if r["programme"] == pg and r["action"] == action and (pg, r["pts"]) in lookup:
                    bucket[r["shot"], r["pts"], r["label"], r["material"]].append(r)
            shots = set()
            for (k, t, label, target), items in sorted(bucket.items(), key=lambda pair: -len(pair[1])):
                if k in shots or len(shots) >= 2:
                    continue
                shots.add(k)
                row = lookup[pg, t]
                c = cameras[pg, k, "joint"]
                f = scene.shifted(obj, proposals["joint"][pg, k][pj.NC :])
                raw = cv2.imread(str(dest / (row["key"] + "_raw.png")))
                pts = np.array([[r["x"], r["y"]] for r in items])
                x, y = np.rint(np.median(pts, axis=0) - [320, 88]).clip(0, [1280, 904]).astype(int)
                crop = raw[y : y + 176, x : x + 640].copy()
                overlay = np.clip(
                    142.0 + (crop.astype("f") - np.median(crop, axis=(0, 1))) * 4.0, 0.0, 255.0
                ).astype("uint8")
                for h, colour in (("original", (0, 163, 245)), ("destination", (80, 240, 20))):
                    pid = items[0][h]
                    if pid < 0:
                        continue
                    xyz = f.exact(f.keys[pid], np.linspace(0, 1, 1200))
                    draw_path(overlay, f, c, t, xyz, [x, y], colour)
                for pt in np.rint(pts - [x, y]).astype(int):
                    cv2.circle(overlay, tuple(pt), 2, (10, 10, 240), -1, cv2.LINE_AA)
                filename = f'proof_{len(examples):02d}.png'
                require(cv2.imwrite(str(dest / filename), np.hstack((crop, overlay))), "material crop")
                name = "未建模疑点" if action == "foreign" else target
                title = escape(f'{pg}　{k}　{row["time"]}　PTS {t}　{label} → {name}')
                examples.append(
                    (
                        filename,
                        f'<button data-revisit="{row["key"]}">{title}</button>'
                        f'<img loading="lazy" style="width:100%" src="{filename}" alt="{title}">',
                    )
                )
    if not examples:
        return "", []
    return (
        '<details><summary>查看混读位置与原画</summary><p>左侧为原片裁切。右侧提高对比度，'
        '红点是原始实测，橙线为原绑定，绿线为新绑定。未建模疑点保留原标签。</p>'
        + "".join(s for _, s in examples)
        + "</details>"
    ), [dest / name for name, _ in examples]


def finish(ctx, args, events, dest, *, marks=None, paint=None):
    from shutil import copyfile

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    if marks is not None:
        mark_scores = marks.verify(ctx, events, dest)
        arc_scores, points = marks.arc_review(ctx, dest)
    runs = audit_materials(ctx, events, dest, original_runs=parent.parent if marks is not None else None)
    summary = material_summary(tasks, events, runs)
    print("material audit", summary, flush=True)
    parts = gather((*ctx[:-1], dest), args.workers)
    qs, proposals, cameras, focus, result, scores, replay, metrics, side, alerts, motion = parts
    result["material"] = summary
    result["contrast"] = compare_depth(tasks, out, dest)
    if marks is not None:
        result.update(mark_scores=mark_scores, main_arcs=arc_scores)
        focus.extend(marks.cases(tasks, events, points))
    copyfile(out / "models.csv", dest / "models.csv")
    for pg in tasks:
        for action, title in (("rebind", "另一条冰线"), ("foreign", "未建模图案")):
            counts = Counter(
                (r["shot"], r["pts"], r["label"]) for r in events if r["programme"] == pg and r["action"] == action
            )
            for (k, t, h), n in counts.most_common(1):
                focus.append(dict(programme=pg, shot=k, pts=t, label=h, reason=title))
    photos = pp.gallery(tasks, spec["targets"], qs, proposals, dest, args.view or [], cameras=cameras, focus=focus)
    proof, clips = proof_panel(ctx, events, dest, cameras, proposals, photos)
    section = depth_panel(result) + proof + sr.panel(tasks, photos, focus, result, metrics, side, alerts, motion)
    if marks is not None:
        extra, files = marks.panel(ctx, dest, result, photos, events)
        section = extra + section.replace("从上轮副机", "从上轮景深").replace("未建模疑点", "图案区域疑点")
        clips += files + [dest / "ridges.json"]
    if paint is not None:
        extra, files = paint.panel(ctx, dest, result, photos, events)
        section = extra + section.replace("从上轮景深", "从上轮解").replace("本轮圈边解", "本轮机头解")
        clips += files
    pp.html(
        dest,
        spec,
        tasks,
        result["counts"],
        scores,
        replay,
        photos,
        multi=section,
        balance=True,
        shift=True,
        depth=True,
        marks=marks is not None,
        oblique=paint is not None,
    )
    result["views"] = len(photos)
    outputs = [
        dest / name
        for name in (
            "inputs.json",
            "fit.json",
            "replay.json",
            "candidate.json",
            "candidate.npz",
            "index.html",
            "evidence.json",
        )
    ]
    outputs += list(dest.glob("*.csv")) + clips
    for pg in tasks:
        for suffix in ("_icecheck.npz", "_edgecheck.npz", "_line_x.npz"):
            outputs += list((dest / pg).glob("*" + suffix))
    result["hashes"] = {p.relative_to(dest).as_posix(): digest(p) for p in sorted(outputs)}
    save_json(dest / "result.json", result)
    return result


def report(ctx, args, *, marks=None, paint=None):
    from ..session import ptz_depth_fit as fit, ptz_shift as ps

    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    earlier = []
    if marks is not None:
        earlier = [r for r in pp.rows(parent.parent / "persistent.csv") if r["variant"] == "joint"]
    parts = gather(ctx, args.workers, earlier_runs=earlier)
    traces = trace_all(ctx, parts, args.workers)
    events = identify(ctx, traces)
    if marks is not None:
        model, files = marks.capture(ctx, args.workers, reuse=paint is not None)
        marks.decisions(ctx, model, files, events)
    if paint is not None:
        paint_files = paint.decisions(ctx, args.workers, events)
    csv_file(out / "decisions.csv", events)
    del traces
    dest = out / "resolved"
    if args.resume and (dest / "replay.json").exists():
        known = read(dest / "fit.json")
        require(
            read(dest / "inputs.json")
            == dict(
                source=digest(out / "fit.json"),
                parent=digest(parent / "result.json"),
                programme=digest(out / "inputs.json"),
                decisions=digest(out / "decisions.csv"),
            )
            and known["inputs"] == digest(dest / "inputs.json")
            and known["files"] == ps.files(groups, dest / "fit"),
            "material replay mismatch",
        )
    else:
        refine = marks.im.polish if marks is not None else None
        dest = fit.material_fit(ctx, events, args.workers, refine=paint.polish if paint is not None else refine)
    result = finish(ctx, args, events, dest, marks=marks, paint=paint)
    records = [
        out / name
        for name in (
            "inputs.json",
            "normals.json" if marks is None else "arc_index.json",
            "fit.json",
            "replay.json",
            "candidate.json",
            "candidate.npz",
            "evidence.json",
            "resolved/result.json",
        )
    ] + list(out.glob("*.csv"))
    if marks is not None:
        records.extend(out/name for name in ("ancestor.json","ridges.json","mark_index.json"))
        records.extend(out/name for name in files)
        records.extend(out/name for name in read(out/"arc_index.json"))
    if paint is not None:
        records.extend(out/name for name in paint_files)
    for pg in tasks:
        for suffix in ("_icecheck.npz", "_trace.npz", "_edgecheck.npz", "_line_x.npz"):
            records += list((out / pg).glob("*" + suffix))
    info = parts[4]
    info.update(
        parameters="candidate.json",
        resolved="resolved/candidate.json",
        review="resolved/index.html",
        material=result["material"],
        contrast=result["contrast"],
        hashes={p.relative_to(out).as_posix(): digest(p) for p in sorted(records)},
    )
    save_json(out / "result.json", info)
