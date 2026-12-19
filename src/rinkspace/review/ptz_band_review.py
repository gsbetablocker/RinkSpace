"""Cross-view stripe centres and signed tilt on original, unscaled image columns."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import ptz_grazing as gr, ptz_line_audit as la
from .ptz_inputs import require, read, digest
from .ptz_replay import arrays
from .ptz_audit import save_json
from ..session.ptz_experiment import save_arrays


def local_support(frame, col, offset, width, eligible, times):
    """Check neighbouring strips and native times, without assuming a flat residual across the image."""
    lookup = np.full((len(times), len(gr.X)), -1, int)
    lookup[frame[eligible], col[eligible]] = np.flatnonzero(eligible)
    support = np.zeros(len(frame), int)
    repeat = np.zeros(len(frame), bool)
    for df, dc in [(0, k) for k in (-3, -2, -1, 1, 2, 3)] + [(k, 0) for k in (-2, -1, 1, 2)]:
        i, j = frame + df, col + dc
        inside = eligible & (i >= 0) & (i < len(times)) & (j >= 0) & (j < len(gr.X))
        t = lookup[np.where(inside, i, 0), np.where(inside, j, 0)]
        good = (
            inside
            & (t >= 0)
            & (abs(offset[t] - offset) < (3.5 if df else 2.0 + 0.45 * abs(dc)))
            & (abs(width[t] - width) < 5.0)
        )
        if df:
            repeat |= good & (times[frame] != times[frame[t]])
        else:
            support += good
    return repeat & (support >= 3)


def recover(q, raw, f, c, key, hud, metres):
    """Re-read sloping illumination with two real shoulders. Preserve failed and legacy addresses."""
    q["first_flags"] = q["flags"].copy()
    q["first_edges"] = q["edges"].copy()
    q["recovered"] = np.zeros(len(q["frame"]), bool)
    ids = np.flatnonzero((q["flags"] != 0) & (q["flags"] != 6))
    if not len(ids):
        return
    retried = []
    for start in range(0, len(ids), 2048):
        i = ids[start : start + 2048]
        retried.append(
            gr.wide_band(raw["raw"], q["frame"][i], q["col"][i], q["y"][i], q["slope"][i], detrend=True)
        )
    values = {k: np.concatenate([v[k] for v in retried]) for k in retried[0]}
    fresh = {k: q[k].copy() for k in ("frame", "col", "edges", "flags")}
    for k in ("edges", "flags"):
        fresh[k][ids] = values[k]
    fresh["flags"][gr.occluded(raw, fresh, hud)] = 6
    q["retry_flags"] = fresh["flags"].copy()
    q["retry_edges"] = fresh["edges"].copy()
    width = np.diff(fresh["edges"], axis=1).ravel()
    offset = (fresh["edges"] - q["y"]).mean(1)
    take = local_support(q["frame"], q["col"], offset, width, fresh["flags"] == 0, c.time)
    i = np.flatnonzero(take & (q["flags"] != 0))
    if not len(i):
        return
    xyz = f.at(key, q["station"][i, 0])[0]
    z = c.project(f.core, q["frame"][i], xyz, jac=True)
    J = z["jacobian_xyz"]
    px = abs(J[:, 1, 0] - q["slope"][i, 0] * J[:, 0, 0]) * 0.01 / metres
    keep = (z["status"] == 0) & (width[i] > px * 19.0) & (width[i] < px * 42.0 + 2.0)
    k = i[keep]
    q["recovered"][k] = True
    for h in values:
        q[h][k] = values[h][np.searchsorted(ids, k)]


def measure(raw, f, c, settings, hud, metres):
    """Measure with the original narrow slope gate first. Expand without double-counting."""
    key = next(h for h, p in f.paths.items() if p["label"] == settings["label"])
    require(f.paths[key]["kind"] == 0 and f.paths[key]["layer"] == "ice", "expected straight stripe")
    require(np.array_equal(raw["pts"], c.pts) and np.array_equal(raw["x"], gr.X), "wrong stripe clock")
    values = dict(labels=np.array([settings["label"]]), stripes=1, pts=c.pts, source=raw["source"], tb=raw["tb"])
    q = gr.addresses(f, c, key, settings["min_focal"], max_slope=settings["slope"])
    if q is None:
        return dict(values, flags=np.empty(0, np.uint8), frame=np.empty(0, int))
    cuts = []
    for start in range(0, len(q["frame"]), 2048):
        s = slice(start, start + 2048)
        cuts.append(gr.wide_band(raw["raw"], q["frame"][s], q["col"][s], q["y"][s], q["slope"][s]))
    q.update({k: np.concatenate([u[k] for u in cuts]) for k in cuts[0]})
    q["pid"] = np.zeros(len(q["frame"]), int)
    q["flags"][gr.occluded(raw, q, hud)] = 6
    initial = q["flags"].copy()
    narrow = abs(q["slope"][:, 0]) < 0.225
    q["flags"][~narrow] = 11
    gr.consensus(q, False, c.time)
    q["legacy"] = q["flags"] == 0
    q["flags"] = initial
    gr.consensus(q, False, c.time)
    q["flags"][q["legacy"]] = 0
    recover(q, raw, f, c, key, hud, metres)
    return dict(values, **q)


def prepare(ctx, job, out, cfg, workers):
    from ..session import ptz_grazing_fit as gf

    cross = cfg["profile"]["cross"]
    root = out / "grazing"
    stage = root / "cross_view"
    old = read(root / "strips/files.json")
    more = gr.collect(ctx, job, out, dict(cfg, mounts=cross["mounts"]), workers, folder=stage / "strips")
    roster = read(root / "response/files.json")
    require(not set(old).intersection(more) and set(old) | set(more) == set(roster), "missing or duplicate mount")
    definition = dict(
        schema="rinkspace.cross-stripe/2",
        label=cross["label"],
        min_focal=cross["min_focal"],
        slope=cross["slope"],
        hud=cfg["hud"],
        original=digest(root / "strips/files.json"),
        additional=digest(stage / "strips/files.json"),
        response=digest(root / "response/files.json"),
    )
    key = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()[:12]
    folder = stage / key
    folder.mkdir(parents=True, exist_ok=True)
    book = folder / "files.json"
    if book.exists():
        require(read(folder / "inputs.json") == definition, "different cross-view inputs")
    else:
        save_json(folder / "inputs.json", definition)
    known = read(book) if book.exists() else {}
    pf = gr.trial_path(out, cfg) / "diags/parameters"
    model = la.candidate_field(next(iter(ctx[0].values())), arrays(pf / "scene.npz"))
    ids = {v["label"]: model.ids[k] for k, v in model.paths.items()}

    def one(name):
        path = folder / name
        if name in known:
            require(digest(path) == known[name]["sha"], "changed cross-view measurement")
            return known[name]
        source = (root if name in old else stage) / "strips" / name
        require(digest(source) == (old if name in old else more)[name], "changed strip input")
        c, tb, scene = la.open_camera(pf, name, full_scene=True)
        z = arrays(source)
        with np.load(root / "response" / name) as a:
            require(
                np.array_equal(c.pts, a["pts"])
                and np.array_equal(tb, z["tb"])
                and str(z["source"]) == str(a["source"]),
                "different stripe source",
            )
        q = measure(z, model, c, definition, cfg["hud"], float(scene["metres"]))
        r = gr.readings(q)
        count = 0
        if r is not None:
            count = len(r["x"])
            err, s, d = gr.replay(model, c, q, r)
            require(np.isfinite(err).all(), "lost centre projection")
            pid = np.full(count, ids[cross["label"]], int)
            xyz = gf.paths(model, pid, s)
            uv, t, J = gf.derivatives(
                model, c, r["frame"], xyz, np.c_[-d, np.ones(len(d))], np.ones(len(d)), float(scene["metres"])
            )
            q.update(
                read_y=r["y"],
                read_x=r["x"],
                read_frame=r["frame"],
                err=err,
                time=t,
                J=J,
                xy=xyz[:, :2] * float(scene["metres"]),
                read_pid=pid,
            )
        path.parent.mkdir(exist_ok=True)
        save_arrays(path, **q)
        return dict(sha=digest(path), n=count)

    with ThreadPoolExecutor(workers) as pool:
        for name, res in zip(roster, pool.map(one, roster), strict=True):
            if name not in known:
                known[name] = res
                save_json(book, known)
    require(set(known) == set(roster), "different cross-view roster")
    return folder


def frame_values(x, v):
    """Median plus end-to-end tilt per 1000 native pixels. Missing leverage stays missing."""
    if len(x) < 3:
        return np.full(4, np.nan)
    mid = np.median(v)
    if len(x) < 6 or np.ptp(x) < 600:
        return np.array([mid, np.nan, np.nan, np.nan])
    a, b = np.percentile(x, [30, 70])
    left = x <= a
    right = x >= b
    y0, y1 = np.median(v[left]), np.median(v[right])
    lever = np.median(x[right]) - np.median(x[left])
    return np.array([mid, y0, y1, (y1 - y0) * 1000.0 / lever])


def report(ctx, out, dest, reference, workers):
    from .ptz_report import csv_file
    from ..session import ptz_grazing_fit as gf

    inputs = read(dest / "inputs.json")
    folder = out / "grazing/cross_view" / inputs["cross"]
    require(digest(folder / "files.json") == inputs["cross_digest"], "different cross-view ledger")
    roster = read(out / "grazing/response/files.json")
    records = read(folder / "files.json")
    require(set(records) == set(roster), "cross-view audit roster")
    root = dest / "cross"
    root.mkdir(exist_ok=True)
    base = gr.trial_path(out, inputs["config"])
    f = la.candidate_field(next(iter(ctx[0].values())), arrays(base / "diags/parameters/scene.npz"))

    def one(name):
        pg, shot = name[:-4].split("/")
        sha = records[name]["sha"]
        require(digest(folder / name) == sha, "changed cross-view evidence")
        q = arrays(folder / name)
        r = gr.readings(q)
        if r is None:
            require(records[name]["n"] == 0, "lost stripe")
            return [], {}
        values = {}
        for tag, path in (("reference", reference), ("candidate", dest)):
            c, tb, scene = la.open_camera(path / "parameters", name, full_scene=True)
            require(np.array_equal(c.pts, q["pts"]) and np.array_equal(tb, q["tb"]), "wrong stripe clock")
            model = gf.install(f, scene)
            values[tag] = gr.replay(model, c, q, r)[0]
            require(np.isfinite(values[tag]).all(), "missing stripe projection")
        require(
            np.array_equal(q["read_y"], r["y"])
            and np.array_equal(q["read_x"], r["x"])
            and np.array_equal(q["read_frame"], r["frame"])
            and len(r["x"]) == records[name]["n"],
            "stripe order",
        )
        old = q["legacy"][r["index"]]
        recovered = q["recovered"][r["index"]]
        cols = np.c_[values["reference"], values["candidate"]]
        path = root / name
        path.parent.mkdir(exist_ok=True)
        save_arrays(
            path,
            frame=r["frame"],
            pts=c.pts,
            tb=tb,
            source=q["source"],
            x=r["x"],
            y=r["y"],
            edges=q["edges"][r["index"]],
            legacy=old,
            recovered=recovered,
            **values,
        )
        ledgers = {}
        rows = []
        for group, use in (("all", np.ones(len(old), bool)), ("narrow", old), ("recovered", recovered)):
            if not use.any():
                continue
            angular = []
            for i in np.unique(r["frame"][use]):
                j = (r["frame"] == i) & use
                x = r["x"][j]
                v = dict(
                    programme=pg,
                    shot=shot,
                    mount=roster[name]["mount"],
                    group=group,
                    frame=i,
                    pts=c.pts[i],
                    tb_num=tb[0],
                    tb_den=tb[1],
                    n=len(x),
                    x_min=x.min(),
                    x_max=x.max(),
                )
                for tag, err in values.items():
                    for measure, stat in zip(
                        ("centre", "left", "right", "tilt"), frame_values(x, err[j]), strict=True
                    ):
                        v[tag + "_" + measure] = stat
                angular.append([v[k + "_tilt"] for k in values])
                rows.append(v)
            ledgers[group] = (cols[use], np.array(angular))
        return rows, ledgers

    from collections import defaultdict

    groups = defaultdict(list)
    frames = []
    hashes = {}
    with ThreadPoolExecutor(workers) as pool:
        for n, (data, ledgers) in zip(records, pool.map(one, records), strict=True):
            frames.extend(data)
            if data:
                hashes[n] = digest(root / n)
            for group, d in ledgers.items():
                for key in (n, "all", roster[n]["mount"]):
                    groups[key, group].append(d)
    scores = []
    for (key, group), pair in groups.items():
        cols, angles = map(np.vstack, zip(*pair))
        v = dict(
            name=key,
            group=group,
            n=len(cols),
            frames=len(angles),
            tilt_frames=int(np.isfinite(angles[:, 0]).sum()),
        )
        for j, tag in enumerate(("reference", "candidate")):
            v[tag + "_p95"] = np.percentile(abs(cols[:, j]), 95)
            v[tag + "_over4"] = np.sum(abs(cols[:, j]) > 4.0)
            v[tag + "_tilt_p95"] = np.nanpercentile(abs(angles[:, j]), 95) if v["tilt_frames"] else np.nan
        scores.append(v)
    require(
        sum(r["n"] for r in frames if r["group"] == "all") == sum(t["n"] for t in records.values()),
        "cross-view accounting",
    )
    csv_file(dest / "cross_frames.csv", frames)
    csv_file(dest / "cross_scores.csv", scores)
    save_json(root / "files.json", hashes)
