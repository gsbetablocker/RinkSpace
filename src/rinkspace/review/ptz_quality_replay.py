"""Replay registered and trial cameras at identical image-supported boundary readings."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from rinkspace.storage import AssetStore
from ..session.ptz_experiment import save_arrays
from .ptz_audit import save_json
from .ptz_geometry import field, residuals
from .ptz_inputs import cameras, digest, read, require
from .ptz_profiles import valid
from .ptz_quality import MATCH, OFFSET
from .ptz_signals import finite, intervals, source_time


def bindings(w, candidates):
    base = AssetStore(Path.cwd()).data.resolve()
    files = {}
    for c in candidates:
        directory = (base/c["root"]/w["programme"]/w["shot"]).resolve()
        path = (directory/c["file"]).resolve()
        manifest = (directory/c["manifest"]).resolve()
        require(directory.is_relative_to(base) and path.parent == manifest.parent == directory,
                "comparison path")
        info = read(manifest)
        sha = digest(path)
        require(sha == info["hashes"][path.name], path)
        if "camera" in info["key"]:
            require(info["key"]["camera"] == w["camera_sha256"], "base camera mismatch")
        files[c["name"]] = dict(path=str(path), sha256=sha)
    return files


def trial(camera, path):
    with np.load(path) as a:
        require(np.array_equal(a["pts"], camera.pts) and np.array_equal(a["time"], camera.time)
                and a["dt"].item() == camera.dt and a["first"].item() == camera.first, "candidate clock")
        require(a["ctrl"].shape == camera.ctrl.shape and a["rig"].shape == camera.rig.shape and
                np.isfinite(a["ctrl"]).all() and np.isfinite(a["rig"]).all(), "invalid camera")
        return replace(camera, rig=a["rig"], ctrl=a["ctrl"])


def replay(args):
    (w, src, dest, _), candidates = args
    files = bindings(w, candidates)
    key = dict(code=digest(Path(__file__)), scores=digest(dest/"scores.json"), cameras=files,
               order=list(files), registration=w["registration_sha256"])
    if valid(dest, "comparison", key):
        return
    with np.load(dest/"scores.npz") as z, np.load(dest/"profiles.npz") as p:
        take = np.flatnonzero((z["origin"] >= 0) & ~z["secondary"] & ~z["fixed"] &
                              np.isin(z["state"], [MATCH, OFFSET]))
        origin = z["origin"][take]
        delta = p["normal"][take]*z["measurements"][take, :1]
        pts, near, family = z["pts"], z["near"][take], z["family"][take]
    with np.load(src/"rows.npz") as data:
        a = {k:data[k][origin] for k in ("uv", "keep", "path", "row", "station", "radius", "fixed", "frame", "s")}
    # Only this in-memory copy is moved. Solve the closest curve parameter
    # again for every camera, even when the reference normal barely rotates.
    a["uv"] += delta
    f, camera = field(w), cameras(w)[0]
    require(np.array_equal(pts, camera.pts), "registration clock")
    cams = [camera]+[trial(camera, v["path"]) for v in files.values()]
    errors = [residuals(f, a, c, init=a["s"])["err"] for c in cams]
    save_arrays(dest/"comparison.npz", names=["registered", *files], pts=pts, uv=a["uv"],
                frame=a["frame"], path=a["path"], row=a["row"], errors=np.column_stack(errors),
                family=family, near=near)
    save_json(dest/"comparison.json", dict(key=key, sha256=digest(dest/"comparison.npz")))


def changes(frame, path, uv, errors, paths, pts, w, name):
    """Local repeated regressions. A loss elsewhere never cancels a gain."""
    key = frame.astype(np.int64)*len(paths)+path
    worsening = errors[:, 1]-errors[:, 0]
    bad = np.isfinite(worsening) & (worsening >= 4)
    groups, size = np.unique(key[bad], return_counts=True)
    take = np.flatnonzero(np.isin(key, groups[size >= 3]))
    order = take[np.argsort(key[take], kind="stable")]
    series = {}
    for sel in np.split(order, np.flatnonzero(np.diff(key[order]))+1):
        if not len(sel):
            continue
        use = sel[bad[sel]]
        if len(use) < .65*len(sel) or np.ptp(uv[use], axis=0).max() < 30:
            continue
        pid, k = path[sel[0]], frame[sel[0]]
        if pid not in series:
            series[pid] = np.full(len(pts), np.nan)
        series[pid][k] = np.nanmedian(worsening[sel])
    for pid, signal in series.items():
        for seq in intervals(signal, (4, 3, 1)):
            peak = seq[np.argmax(signal[seq])]
            yield dict(programme=w["programme"], shot=w["shot"], candidate=name, pid=int(pid),
                       label=paths[pid][1], start=int(pts[seq[0]]), end=int(pts[seq[-1]]), pts=int(pts[peak]),
                       time=source_time(pts[peak], w["tb"]), exposures=len(seq),
                       median_increase_px=finite(np.median(signal[seq])), peak_px=finite(signal[peak]))


def compare_cameras(items, spec_path, workers, tests, tables, summary):
    spec = read(spec_path)
    candidates = spec["candidates"]
    names = [c["name"] for c in candidates]
    require(spec["schema"] == "rinkspace.ptz-quality-compare/1" and names and
            len(set(["registered", *names])) == len(names)+1, "comparison candidates")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(replay, [(item, candidates) for item in items]))
    tables.update(comparison=[], regressions=[], controls=[])
    summary["comparison"] = {v:dict(rows=0, lost=0, regressions=0, worse_4=0, better_4=0) for v in names}
    for w, src, dest, _ in items:
        with np.load(dest/"comparison.npz") as z:
            frame, path, uv, errors, pts, near, rows = (z[k] for k in
                ("frame", "path", "uv", "errors", "pts", "near", "row"))
            require(z["names"].tolist() == ["registered", *names], "candidate order")
        labels = read(src/"paths.json")
        key = dict(programme=w["programme"], shot=w["shot"])
        for j, name in enumerate(names, 1):
            pair = abs(errors[:, [0, j]])
            ok = np.isfinite(pair).all(axis=1)
            changeset = list(changes(frame, path, uv, pair, labels, pts, w, name))
            tables["regressions"].extend(changeset)
            total = summary["comparison"][name]
            total["regressions"] += len(changeset)
            for flag in (False, True):
                selected = near == flag
                old, new = pair[ok & selected].T
                data = dict(rows=int(selected.sum()), lost=int((selected & ~ok).sum()),
                            worse_4=int((new-old >= 4).sum()), better_4=int((old-new >= 4).sum()))
                for k, v in data.items():
                    total[k] += v
                tables["comparison"].append(dict(**key, candidate=name, near=int(flag), **data,
                    base_median=finite(np.median(old)) if len(old) else None,
                    trial_median=finite(np.median(new)) if len(new) else None,
                    base_p95=finite(np.percentile(old, 95)) if len(old) else None,
                    trial_p95=finite(np.percentile(new, 95)) if len(new) else None))
            for test in tests[w["programme"], w["shot"]]:
                if not test.get("compare"):
                    continue
                use = np.isin(rows, list(map(int, test["rows"]))) & (pts[frame] == test["pts"])
                require(use.sum() == len(test["rows"]) and ok[use].all(), "incomplete comparison control")
                a, b = np.median(pair[use], axis=0)
                tables["controls"].append(dict(**key, name=test["name"], pts=test["pts"], candidate=name,
                    count=int(use.sum()), registered=finite(a), trial=finite(b), difference=finite(b-a)))
    tables["regressions"].sort(key=lambda x: -x["exposures"])
