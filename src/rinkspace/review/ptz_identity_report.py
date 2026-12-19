"""Paired old-label and revised-label replay of each complete PTZ shot."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..session.ptz_direction import read_shot
from ..session.ptz_identity import overlay, save
from . import ptz_guard_report as guard
from .ptz_compare import motion
from .ptz_conflicts import incidence, inward
from .ptz_direction_report import flow_x, track_errors
from .ptz_geometry import residuals
from .ptz_inputs import digest, require
from .ptz_pixels import model_samples
from .ptz_profiles import valid
from .ptz_quality_replay import trial
from .ptz_revision_page import load_file

ARMS = ("registered", "expanded", "guarded", "free", "limited", "sensitivity")


def cameras(job, dest, shot, names):
    parent = guard.cameras(job, shot)
    out = [parent[j] for j in (0, 3, 4)]
    for name, default in (("free", 1), ("limited", 2), ("sensitivity", 4)):
        cam = trial(shot.c, dest/(name+".npz")) if name in names else out[default]
        require(np.array_equal(cam.rig, shot.c.rig) and np.array_equal(cam.pts, shot.c.pts)
                and np.array_equal(cam.time, shot.c.time), "camera clock or rig")
        out.append(cam)
    return out


def facing(shot, e, a, b, cams):
    """Check inward print faces again at each camera's observed-row time."""
    f = shot.f
    top = next(k for k, p in f.paths.items() if p["kind"] == 7 and p["label"].endswith(".top"))
    tables = []
    for z in (dict(e, station=shot.a["s"]), a, b):
        ids = np.flatnonzero(shot.kind[z["path"]] == 8)
        if not len(ids):
            tables.append(np.empty((0, len(cams)+1), dtype=np.int64))
            continue
        ix = ids[np.argsort(z["path"][ids], kind="stable")]
        pid = z["path"][ix]
        s = np.empty(len(ix))
        for group in np.split(np.arange(len(ix)), np.flatnonzero(np.diff(pid))+1):
            p = f.paths[f.keys[pid[group[0]]]]
            s[group] = np.interp(z["station"][ix[group]], p["knots"], np.asarray(p["vertices"])[:, 0])
        point = f.exact(top, s % f.period)[:, :2]
        tan = (f.exact(top, (s+1.e-6) % f.period)-f.exact(top, (s-1.e-6) % f.period))[:, :2]
        normal = inward(point, tan)
        side = np.stack([incidence(f, c, z["frame"][ix], z["uv"][ix], point, normal)
                         for c in cams], axis=1)
        require(np.isfinite(side).all(), "print surface check failed")
        hidden = side < -1.e-6
        tables.append(np.c_[ix, hidden.astype(np.int64)][hidden.any(1)])
    require(not len(tables[1]) and not len(tables[2]), "new obscured print track")
    return tables[0]


def replay_key(dest, names):
    return dict(code=digest(Path(__file__)), products={name:digest(dest/(name+".json"))
                 for name in ["change", *names]})


def evaluate(item, change, names):
    job, dest, *_ = item
    key = replay_key(dest, names)
    if valid(dest, "replay", key):
        return "cached"
    parent, folder, _ = job
    shot, e = read_shot(parent)
    cams = cameras(job, dest, shot, names)
    z = load_file(folder/"replay.npz")
    require(z["names"].tolist() == list(guard.NAMES) and np.array_equal(z["pts"], e["pts"])
            and np.array_equal(e["row"], z["row"]), "replay shape")
    old = load_file(parent[1]/"tracks.npz")
    raw = load_file(folder/"border.npz")
    a, b = guard.tracks(old), guard.tracks(raw)
    for sample, source in ((a, old), (b, raw)):
        sample["station"] = source["station"][sample["row"]]
    values = dict(shot.a, row=shot.idx, uv=e["uv"], keep=np.ones(shot.n, bool))
    metrics = {k:[z[k][..., j] for j in (0, 3, 4)] for k in
               ("errors", "anchor_err", "track", "border", "relative", "flow", "speed", "acc", "invalid", "midpoint")}
    for j, cam in enumerate(cams[3:], 3):
        same = next((i for i in range(j) if np.array_equal(cams[i].ctrl, cam.ctrl)), None)
        if same is not None:
            for v in metrics.values():
                v.append(v[same])
            continue
        sample = model_samples(cam, shot.f)
        speed, acc = motion(shot, cam)
        track, relative = track_errors(shot, cam, old)
        r = residuals(shot.f, values, cam, init=values["s"])
        extra = dict(errors=r["err"], anchor_err=guard.project(shot, cam, values), track=track,
                     border=-guard.project(shot, cam, b), relative=relative, flow=flow_x(shot, cam),
                     speed=speed, acc=acc, invalid=sample["invalid"], midpoint=sample["midpoint_px"])
        for k, v in extra.items():
            metrics[k].append(v)
    arrays = {k:np.stack(v, axis=-1) for k, v in metrics.items()}
    overlay(shot, e, change)
    replace = change["index"][change["action"] == "replace"]
    for k in ("errors", "anchor_err"):
        arrays["new_"+k] = np.empty((len(replace), len(ARMS)))
    if len(replace):
        sub = {k:v[replace] for k, v in shot.a.items()}
        sub.update(keep=np.ones(len(replace), bool), row=shot.idx[replace], uv=e["uv"][replace])
        for i, cam in enumerate(cams):
            arrays["new_errors"][:, i] = residuals(shot.f, sub, cam, init=sub["s"])["err"]
            arrays["new_anchor_err"][:, i] = guard.project(shot, cam, sub)
    for name in ("errors", "anchor_err", "new_errors", "new_anchor_err", "track", "border", "relative", "flow"):
        require(np.isfinite(arrays[name]).all(), "lost evidence "+name)
    require(np.isfinite(arrays["midpoint"][:-1]).all(), "missing intermediate pose")
    # Rig and print stations are fixed. Fail closed if new negative faces appear.
    faces = facing(shot, e, a, b, cams)
    require(set(faces[:, 0]) == {int(np.searchsorted(shot.idx, int(row["row"]))) for row in item[4]},
            "changed visibility set")
    anchor = arrays["anchor_err"].copy()
    anchor[replace] = arrays["new_anchor_err"]
    rise = np.zeros(2)
    for err in (anchor[e["kind"] > 0], arrays["track"], arrays["border"]):
        rise = np.maximum(rise, np.max(abs(err[:, 4:])-abs(err[:, :1]), axis=0, initial=0.))
    require((rise <= 3.0001).all(), "guard exceeded")
    save(dest, "replay", key, dict(pts=e["pts"], row=e["row"], names=ARMS, replace=replace,
         normal=e["normal"][replace], faces=faces, rise=rise, **arrays), arms=names)
    return len(replace), len(faces)


def publish(items, out):
    from .ptz_identity_page import report
    report(items, out)
