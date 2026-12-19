"""Compare matched PTZ fits on the exact same readings, including unedited material."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..session.ptz_experiment import save_arrays
from ..session.ptz_factors import Shot
from ..session.ptz_revision import fit_key, patch_shot
from .ptz_audit import save_json
from .ptz_bands import SPAN
from .ptz_compare import motion, endpoints
from .ptz_geometry import residuals
from .ptz_inputs import digest, read, require
from .ptz_pixels import model_samples, people
from .ptz_profiles import footprint, sample_key, valid
from .ptz_quality import MATCH, OFFSET
from .ptz_quality_replay import trial
from .ptz_reread import check_repair

NAMES = ("registered", "reference", "revised")
KINDS = ("other", "supported", "fixed", "rim", "rebound")


def side_edges(raw, outer, anchor):
    """Use only the two unused tangent tracks. Search around the OLD reading."""
    y = gaussian_filter1d(raw[:, 1, [0, -1]].astype(np.float32), 1.2, axis=-1)
    k = SPAN+np.arange(-18, 19)-np.rint(anchor).astype(int)[:, None]
    k = k.clip(4, y.shape[-1]-5)
    i, t = np.arange(len(y))[:, None, None], np.arange(2)[None, :, None]
    grad = (y[i, t, k[:, None]+3]-y[i, t, k[:, None]-3])*np.where(outer, 1., -1.)[:, None, None]
    peak = grad.argmax(2)
    points = k[np.arange(len(k))[:, None], peak]-SPAN+anchor[:, None]
    good = ((grad.max(2).min(1) >= 5.) & (np.ptp(points, axis=1) <= 4.)
            & (abs(points).max(1) < 17.5))
    return np.where(good, points.mean(1), np.nan)


def side_pair(raw):
    """For old stripe centres, require opposite transitions straddling zero."""
    if not len(raw):
        return np.empty(0)
    y = gaussian_filter1d(raw[:, 1, [0, -1]].astype(np.float32), 1.2, axis=-1)
    distance = np.arange(1, 19)
    k = SPAN+np.array([[-1], [1]])*distance
    grad = (y[:, :, k+3]-y[:, :, k-3])*np.array([[-1], [1]])
    radii = distance[grad.argmax(axis=-1)]
    valid = ((grad.max(3) >= 5.).all((1, 2)) & (np.ptp(radii, axis=1) <= 4.).all(1)
             & (radii.max((1, 2)) < 18) & (radii.sum(2).min(1) >= 7))
    return np.where(valid, radii[:, :, 1].mean(1), np.nan)


def check_packet(w, dest, meta, f):
    if not meta["rim"]+meta["rebound"]:
        require(meta["packet"] == w["packet_sha256"], "unedited packet changed")
        return
    with np.load(w["packet"]) as old, np.load(dest/"packet.npz") as z, np.load(dest/"changes.npz") as c:
        rows = c["row"][c["accepted"]]
        selected = c["accepted"] & c["conflict"]
        bind = c["row"][selected]
        require(set(z.files) == set(old.files) and len(np.unique(rows)) == len(rows)
                and len(rows) == meta["rim"]+meta["rebound"], "revision cardinality")
        require(z["path"][bind].tolist() == [f.keys[k] for k in c["target"][selected]] and
                np.array_equal(z["uv"][rows], c["uv"][c["accepted"]]) and
                np.array_equal(z["station"][rows], c["station"][c["accepted"]], equal_nan=True),
                "revision content")
        for k in old.files:
            a, b = old[k], z[k]
            if k in ("uv", "material", "station", "path", "family"):
                i = bind if k in ("path", "family") else rows
                b[i] = a[i]
            require(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f"unexpected edit {k}")


def crosscheck(task):
    w, _, qual, dest, _, spec, _ = task
    with np.load(dest/"strips.npz") as b:
        if not len(b["row"]):
            return np.empty(0), np.empty(0)
        raw, pts, line = b["raw"], b["pts"], b["conflict"]
        value = side_edges(raw, b["outer"], b["anchor"])
        pair = np.full(len(value), np.nan)
        pair[line] = side_pair(raw[line])
        boxes, _ = people(w, pts)
        frame, uv, normal, gate = (b[k] for k in ("frame", "uv", "normal", "gate"))
    with np.load(qual/"profiles.npz") as p:
        timer = p["timer_on"]
    span = 15*abs(normal[:, ::-1])+22*abs(normal)+2
    exclude = ((uv-span < 0) | (uv+span >= [1920, 1080])).any(1) | gate
    gates = {g["pts"]:g["xy_bounds"] for g in w["gates"]}
    for k in np.unique(frame):
        ids = np.flatnonzero(frame == k)
        masks = boxes[k]+w["hud"]+([spec["timer_xyxy"]] if timer[k] else [])
        if pts[k] in gates:
            masks.append(gates[pts[k]])
        exclude[ids] |= footprint(uv[ids], span[ids], masks)
    value[exclude] = np.nan
    pair[exclude] = np.nan
    return value, pair


def common_readings(shot, dest, qual):
    patch_shot(shot, dest)
    a = shot.a
    a.update(row=shot.idx, keep=np.ones(shot.n, bool))
    kind = np.where(a["fixed"], 2, 0).astype(np.int8)
    near = np.zeros(shot.n, bool)
    with np.load(qual/"scores.npz") as z, np.load(qual/"profiles.npz") as p:
        require(np.array_equal(z["pts"], shot.c.pts), "score clock")
        primary = (z["origin"] >= 0) & ~z["secondary"]
        take = np.flatnonzero(primary & ~z["fixed"] & np.isin(z["state"], [MATCH, OFFSET]))
        i = np.searchsorted(shot.idx, z["origin"][take])
        require(np.array_equal(shot.idx[i], z["row"][take]) and
                np.array_equal(a["path"][i], z["path"][take]) and
                len(np.unique(i)) == len(i), "mismatched image controls")
        a["uv"][i] += p["normal"][take]*z["measurements"][take, :1]
        near[i] = z["near"][take]
        kind[i] = 1
    with np.load(dest/"changes.npz") as b:
        ok = b["accepted"]
        i = np.searchsorted(shot.idx, b["row"][ok])
        require(not kind[i].any() and np.array_equal(a["uv"][i], b["uv"][ok]) and
                np.array_equal(a["path"][i], b["target"][ok]), "edited row mismatch")
        kind[i] = np.where(b["conflict"][ok], 4, 3)
    return a, kind, near


def evaluate(task):
    w, src, qual, dest, spec, *_ = task
    meta = check_repair(task)
    require(valid(qual, "profiles", sample_key(src, task[5])), "stale profiles")
    fits = {}
    for name in NAMES[1:]:
        require(valid(dest, name, fit_key(task, name)), "fit cache mismatch")
        fits[name] = read(dest/(name+".json"))
    here = Path(__file__)
    modules = [here, *(here.with_name("ptz_"+k+".py") for k in
                        ("compare", "geometry", "quality_replay", "pixels", "profiles"))]
    key = dict(fits=fits, code={p.name:digest(p) for p in modules}, registration=w["camera_sha256"])
    if valid(dest, "evaluation", key):
        return "cached"
    shot = Shot(w, src, spec)
    check_packet(w, dest, meta, shot.f)
    for fit in fits.values():
        require((shot.n, len(shot.tips), len(shot.flow)) == (fit["rows"], fit["tips"], fit["flow"]),
                "different fitting population")
    cams = [shot.c]+[trial(shot.c, dest/(name+".npz")) for name in NAMES[1:]]
    a, kind, near = common_readings(shot, dest, qual)
    results = []
    for cam in cams:
        require(np.array_equal(cam.rig, shot.c.rig), "different camera rig")
        r = residuals(shot.f, a, cam, init=a["s"])
        # Sliding on a tight bend or an advert corner may switch minima.
        # Also compare the exact same 3-D station under all three cameras.
        q = cam.project(shot.native, a["frame"], a["xyz"])
        require(not q["status"].any() and np.isfinite(q["uv"]).all(), "lost common station")
        delta = a["uv"]-q["uv"]
        signed = np.sum(a["normal"]*delta, axis=1)
        anchored = np.where(a["fixed"], np.linalg.norm(delta, axis=1), signed)
        samples = model_samples(cam, shot.f)
        speed, acc = motion(shot, cam)
        _, tip, span = endpoints(shot, cam, shot.f)
        results.append(dict(errors=r["err"], anchor_err=anchored, anchor_uv=q["uv"].astype(np.float32),
                            invalid=samples["invalid"], midpoint=samples["midpoint_px"],
                            speed=speed, acc=acc, tip=tip, span=span))
    side, pair = crosscheck(task)
    save_arrays(dest/"evaluation.npz", names=NAMES, kinds=KINDS, kind=kind, near=near, pts=shot.c.pts,
                side=side, side_pair=pair, tip_frame=shot.tips[:, 0].astype(int),
                normal=a["normal"].astype(np.float32), **{k:a[k] for k in ("row", "path", "frame", "uv")},
                **{k:np.stack([r[k] for r in results], axis=-1) for k in results[0]})
    save_json(dest/"evaluation.json", dict(key=key, sha256=digest(dest/"evaluation.npz")))
    return np.bincount(kind, minlength=len(KINDS)).tolist()


def publish(tasks, out):
    from .ptz_revision_page import publish as write
    write(tasks, out)
