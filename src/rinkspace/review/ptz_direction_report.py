"""Replay direction trials using the same native clock, readings, stations and image motion."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..session.ptz_direction import ARMS, fit_key, read_shot
from ..session.ptz_experiment import save_arrays
from .ptz_audit import save_json
from .ptz_compare import endpoints, motion
from .ptz_geometry import residuals
from .ptz_inputs import digest, require
from .ptz_pixels import model_samples
from .ptz_profiles import valid
from .ptz_quality_replay import trial
from .ptz_revision_page import load_file

NAMES = ("registered", "baseline", *ARMS)


def flow_x(shot, cam):
    # Only image texture or strong horizontal normals can check x motion.
    f = shot.flow
    texture = f[:, 11] > .5
    mask = texture | (abs(f[:, 12]) >= .85)
    g = f[mask]
    i = g[:, 0].astype(int)
    if not len(i):
        return np.empty(0)
    q = cam.project(shot.native, np.r_[i, i+1], np.tile(g[:, 14:17], (2, 1)))
    require(not q["status"].any(), "lost flow evidence")
    diff = (q["uv"][len(i):]-q["uv"][:len(i)])-g[:, 4:6]
    # Keep normal-only measurements scalar. Never interpret aperture flow as a 2-D vector.
    return np.where(texture[mask], diff[:, 0], np.sum(diff*g[:, 12:14], axis=1))


def track_errors(shot, cam, a):
    ids = np.flatnonzero(a["accepted"] | (a["reason"] == list(a["reasons"]).index("duplicate")))
    error = np.full(len(a["frame"]), np.nan)
    if len(ids):
        q = cam.project(shot.native, a["frame"][ids], a["xyz"][ids])
        require(not q["status"].any(), "lost vertical evidence")
        error[ids] = np.sum((q["uv"]-a["uv"][ids])*a["normal"][ids], axis=1)
    edges = np.flatnonzero(a["next_id"] >= 0)
    nxt = a["next_id"][edges]
    require(((a["frame"][nxt] == a["frame"][edges]+1) & (a["track"][nxt] == a["track"][edges])).all()
            and np.isfinite(error[ids]).all(), "invalid temporal pair")
    return error[a["accepted"]], error[nxt]-error[edges]


def evaluate(item):
    task, dest, _, cases = item
    key = fit_key(item)
    names = [*ARMS]+(["trace"] if cases else [])
    for name in names:
        require(valid(dest, name, key), "stale fit "+name)
    clock = Path(__file__)
    signature = dict(arms={k:digest(dest/(k+".json")) for k in names},
                     code={p.name:digest(p) for p in (clock, clock.with_name("ptz_compare.py"),
                            clock.with_name("ptz_pixels.py"), clock.with_name("ptz_geometry.py"))})
    if valid(dest, "comparison", signature):
        return "cached"
    shot, e = read_shot(item)
    tracks = load_file(dest/"tracks.npz")
    require(np.array_equal(e["row"], shot.idx) and np.array_equal(e["path"], shot.a["path"]) and
            np.array_equal(e["pts"], shot.c.pts) and np.array_equal(tracks["pts"], e["pts"]),
            "mismatched observation replay")
    cams = [shot.c, trial(shot.c, task[3]/"revised.npz")]+[trial(shot.c, dest/(k+".npz")) for k in ARMS]
    # Reuse the exact UV positions from the previous three-camera comparison.
    a = dict(shot.a, uv=e["uv"], row=shot.idx, keep=np.ones(shot.n, bool))
    results = []
    for j, cam in enumerate(cams):
        require(np.array_equal(cam.rig, shot.c.rig), "mount changed")
        if j < 2:
            record = {k:e[k][..., 2*j] for k in ("errors", "anchor_err", "anchor_uv",
                                                  "speed", "acc", "tip", "invalid", "midpoint")}
        else:
            r = residuals(shot.f, a, cam, init=a["s"])
            q = cam.project(shot.native, a["frame"], a["xyz"])
            require(not q["status"].any(), "lost common station")
            diff = a["uv"]-q["uv"]
            anchored = np.where(a["fixed"], np.linalg.norm(diff, axis=1), np.sum(a["normal"]*diff, axis=1))
            model = model_samples(cam, shot.f)
            speed, acc = motion(shot, cam)
            _, tip, _ = endpoints(shot, cam, shot.f)
            record = dict(errors=r["err"], anchor_err=anchored, anchor_uv=q["uv"].astype(np.float32),
                          speed=speed, acc=acc, tip=tip, invalid=model["invalid"], midpoint=model["midpoint_px"])
        new, velocity = track_errors(shot, cam, tracks)
        results.append(dict(**record, track=new, relative=velocity, flow=flow_x(shot, cam)))
    save_arrays(dest/"comparison.npz", names=NAMES, pts=e["pts"], row=e["row"],
                **{k:np.stack([r[k] for r in results], axis=-1) for k in results[0]})
    save_json(dest/"comparison.json", dict(key=signature, sha256=digest(dest/"comparison.npz")))
    return shot.n


def publish(tasks, out):
    from .ptz_direction_page import publish as page
    return page(tasks, out)
