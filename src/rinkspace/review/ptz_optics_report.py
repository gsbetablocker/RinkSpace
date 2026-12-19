"""Replay conditional optics on the identical source pixels and multi-view rays."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rinkspace.session.ptz_experiment import save_arrays
from rinkspace.session.ptz_optics import OpticalShot, VARIANTS, verified
from rinkspace.session.ptz_optics_fit import fit_key
from .ptz_audit import save_json
from .ptz_compare import evaluate, masks, median
from .ptz_evidence_report import METRICS, robust_circles
from .ptz_geometry import on_ice
from .ptz_inputs import digest, read, require
from .ptz_mounts import identity, score_camera


MODELS = ("baseline", *VARIANTS)
AXES = ("left_px", "right_px", "upper_px", "lower_px")
KEYS = (*METRICS, "upper_px", "lower_px", "centre_px", "rim_px")


def paired(shot, cam, points, centre, radii):
    idx, direction = points["point_row"], points["direction"]
    if not len(idx):
        return np.empty((0, 3))
    pts = points["pts"]
    frame = np.searchsorted(cam.pts, pts)
    require(np.array_equal(cam.pts[frame], pts), "unknown view PTS")
    back = on_ice(shot.native, cam, frame[idx], points["uv"])[0]
    xy = np.full((len(frame), 48, 2), np.nan)
    xy[idx, direction] = (back-centre[idx, :2])*shot.cm
    result = robust_circles(xy)
    result[np.isfinite(xy[:, :, 0]).sum(axis=1) != np.bincount(idx, minlength=len(frame))] = np.nan
    result[:, 2] -= radii*shot.cm
    return result


def replay_key(dest):
    return dict(fit=digest(dest/"fit.json"), code=digest(Path(__file__)),
                compare=digest(Path(__file__).with_name("ptz_compare.py")),
                evidence=digest(Path(__file__).with_name("ptz_evidence_report.py")))


def check_fit(dest):
    info = read(dest/"fit.json")
    require(info["key"] == fit_key(dest) and verified(dest, info["hashes"]), "stale fit")
    return info


def replay(item, spec):
    w, src, trial, evidence, dest = item
    fit = check_fit(dest)
    done = dest/"replay.json"
    key = replay_key(dest)
    if done.is_file():
        old = read(done)
        if old["key"] == key and verified(dest, old["hashes"]):
            return "cached"
    shot = OpticalShot(w, src, spec)
    c = shot.c
    by_path, groups = [], masks(shot)
    pid, frame = shot.a["path"], shot.a["frame"]
    idx = np.argsort(pid, kind="stable")
    for a in np.split(idx, np.where(np.diff(pid[idx]))[0]+1):
        by_path.append((shot.f.keys[pid[a[0]]], a))
    radius = np.linalg.norm(shot.a["uv"]-[959.5, 539.5], axis=1)
    with np.load(src/"ice.npz") as z:
        ice = np.searchsorted(shot.idx, z["index"])
        require(np.array_equal(shot.idx[ice], z["index"]), "ice rows changed")
        base_xy, crossing = z["xy"], z["crossing"]
    with np.load(trial/"scores.npz") as z:
        require(np.array_equal(c.pts, z["pts"]) and np.array_equal(z["rows"], shot.idx)
                and z["names"][0] == "baseline", "changed original scores")
        proxy = z["activity"]
        original = {k:z[k][0] for k in METRICS if k in z.files}
    with np.load(evidence/"points.npz") as z:
        pts = tuple(z[k] for k in ("idx", "measured", "uv", "xyz"))
    blank = (SimpleNamespace(n=0, a=dict(frame=np.empty(0, int))), [], np.empty(0, bool))
    with np.load(evidence/"multi_view.npz") as z, np.load(evidence/"material.npz") as m, np.load(evidence/"edges.npz") as e:
        view = dict(z)
        layout = m["layout"][e["pairs"][view["pair_rows"], 1]]
        radii = layout[np.arange(len(layout)), 3+view["band"]]
    with np.load(evidence/"recovered.npz") as z:
        seed = replace(c, rig=z["rig"], ctrl=z["ctrl"])
    params = read(dest.parents[1]/"profiles.json")["rows"]
    deltas = {r["variant"]:np.array(r["delta"]) for r in params if identity(r) == identity(w)}
    scores, hashes = defaultdict(list), {}
    for name in MODELS:
        if name in ("baseline", "recovered"):
            cam = c if name == "baseline" else seed
            base = trial if name == "baseline" else evidence
            with np.load(base/(name+"_replay.npz")) as z:
                data = dict(z)
            values = original.copy() if name == "baseline" else data.copy()
        else:
            with np.load(dest/(name+".npz")) as z:
                cam = shot.moved(seed, deltas[name])
                require(np.array_equal(c.pts, z["pts"]) and np.array_equal(c.time, z["time"])
                        and np.array_equal(cam.rig, z["rig"]) and not z["shift"].any()
                        and str(z["key"]) == fit["key"]["profiles"], "clock, rig or geometry mismatch")
                cam = replace(cam, ctrl=z["ctrl"])
            data, values = evaluate(shot, cam, np.zeros(shot.ng), groups, by_path, ice, base_xy, crossing, proxy)
            keyname = name+"_replay.npz"
            save_arrays(dest/keyname, pts=cam.pts, **data)
            hashes[keyname] = digest(dest/keyname)
        require(len(data["signed"]) == shot.n and np.isfinite(data["signed"]).all(), "material coverage")
        check, px, cm, _ = score_camera(shot.f, cam, blank, pts, shot.cm)
        values.update(direct_px=check["fixed"], inferred=check["inferred"], inferred_cm=check["inferred_cm"])
        for j, axis in enumerate(AXES):
            values[axis] = abs(data["span_du"][:, j])
        for region, use in (("centre_px", radius < 700), ("rim_px", radius >= 700)):
            values[region] = median(frame[use], abs(data["signed"][use]), len(c.pts))
        for k in KEYS:
            scores[k].append(values[k])
        for k in ("invalid", "lost_ice"):
            scores[k].append(int(data[k]))
        scores["point_px"].append(px)
        scores["point_cm"].append(cm)
        scores["logf"].append(data["pose_ptz"][:, 0, 2])
        shift = paired(shot, cam, view, layout, radii)
        if name in ("baseline", "recovered"):
            ref = view["shifts"][view["names"].tolist().index(name)]
            require(np.allclose(shift, ref, atol=1e-6, rtol=0, equal_nan=True), "original view mismatch")
        scores["views"].append(shift)
    save_arrays(dest/"scores.npz", pts=c.pts, names=MODELS, **{k:np.array(v) for k,v in scores.items()})
    hashes["scores.npz"] = digest(dest/"scores.npz")
    save_json(done, dict(key=key, hashes=hashes, rows=shot.n, frames=len(c.pts),
                         tips=len(shot.tips), anchors=len(shot.flow), samples=4*len(c.pts)-1))
    return shot.n


def report(items, spec, out):
    from .ptz_optics_summary import summarize
    summarize(items, spec, out)
