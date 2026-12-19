"""Independent tests of a measured stripe, the whole competing curve and its other branches."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import ptz_segment_links as links
from .ptz_geometry import residuals
from .ptz_ice_segments import HALO
from .ptz_identity_policy import occupied
from .ptz_inputs import require
from .ptz_mounts import line_fit
from .ptz_quality_replay import trial
from .ptz_revision_page import load_file


def nearest_path(shot, cam, frame, pixel, path):
    """Seed using the full path. A nearby opposite limb must beat a poor historical station."""
    seed = np.empty(len(pixel))
    for pid in np.unique(path):
        samples = np.linspace(0., 1., 4097)
        xyz = shot.f.exact(shot.f.keys[pid], samples)
        for i in np.unique(frame[path == pid]):
            take = (frame == i) & (path == pid)
            q = cam.project(shot.native, np.full(len(samples), i), xyz)
            ok = q["status"] == 0
            require(ok.any(), "invisible search path")
            seed[take] = samples[ok][cKDTree(q["uv"][ok]).query(pixel[take])[1]]
    a = dict(row=np.arange(len(frame)), frame=frame, path=path, station=seed, fixed=np.zeros(len(frame), bool),
             radius=np.full(len(frame), np.inf), keep=np.ones(len(frame), bool), uv=pixel)
    fit = residuals(shot.f, a, cam, init=seed)
    require(np.isfinite(fit["duv"]).all(), "missing global path estimate")
    return fit


def measured_arc(a, group, others):
    """Separate candidate arc pixels from straight carriers. Require visible bending in the data."""
    if not len(group):
        return np.empty(0, int), np.zeros(5)
    valid = a["live"][group] & (abs(a["score"][group, 0]) <= 7.)
    ids = group[valid]
    if len(others) and len(ids):
        gap = cKDTree(a["base"][others]).query(a["uv"][ids])[0]
        ids = ids[gap >= 15.]
    # Local support must follow the circle in station order. Reject isolated flanks.
    if len(ids):
        off = a["score"][ids, 0]
        dist = np.linalg.norm(a["uv"][ids, None]-a["uv"][ids][None, :], axis=2)
        st = a["station"][ids]
        arc = abs(st[:, None]-st[None, :])
        close = ((dist <= 64.) & (np.minimum(arc, 1.-arc) <= .075)
                 & (abs(off[:, None]-off[None, :]) <= 2.2))
        ids = ids[close.sum(1) >= 3]
    count = len(ids)
    if count < 8:
        return ids, np.array([count, 0., 0., 0., 0.])
    base = a["base"][ids]
    uv = a["uv"][ids]
    # Subtract the best straight line from both shapes. Check that the real
    # centres have the signed curvature of the projected arc, including two limbs.
    centre = base.mean(0)
    normal, axis = np.linalg.eigh(np.cov(base.T))[1].T
    along = (base-centre)@axis
    design = np.c_[np.ones(count), along]
    across = np.c_[(base-centre)@normal, (uv-centre)@normal]
    shape = across-design@np.linalg.lstsq(design, across, rcond=None)[0]
    bend = np.sqrt(np.mean(shape[:, 0]**2))
    gain = (shape[:, 0]@shape[:, 1])/max(shape[:, 0]@shape[:, 0], 1.e-9)
    rms = np.sqrt(np.mean((shape[:, 0]-shape[:, 1])**2))
    return ids, np.array([count, np.ptp(along), bend, gain, rms])


def arc_supported(stats):
    count, span, bend, gain, rms = stats.T
    return ((count >= 10) & (span >= 140.) & (bend >= 3.) & (gain >= .72) & (gain <= 1.28) & (rms <= 2.5))


def arc_evidence(a, stripes, sources, frame, uv, projected):
    circle = int(a["circle"])
    arc = np.zeros((len(a["pts"]), 5))
    measured = np.zeros(len(a["path"]), bool)
    dist = np.full((len(uv), 2), np.inf)
    for i in np.flatnonzero(a["sampled"]):
        ids = sources.get((i, circle), [])
        if not len(ids):
            continue
        other = np.concatenate([sources.get((i, p), np.empty(0, int)) for p in sorted(stripes)])
        live, arc[i] = measured_arc(a, ids, other)
        measured[live] = True
        if len(live) and (frame == i).any():
            tree = cKDTree(a["uv"][live])
            sel = frame == i
            dist[sel] = np.c_[tree.query(uv[sel])[0], tree.query(projected[sel])[0]]
    return arc, measured, dist


def extended_line(uv, pixel):
    """Look beyond the local readout, measure independent support along both arms."""
    separation = np.linalg.norm(uv-pixel, axis=1)
    far = uv[(separation >= 36.) & (separation <= 320.)]
    fit = line_fit(far)
    if fit is None:
        return np.full(5, np.nan)
    centre, normal, axis, good = fit
    t = (far[good]-pixel)@axis
    return np.array([abs((centre-pixel)@normal), len(good), np.ptp(t),
                     min((t < -36.).sum(), (t > 36.).sum()), min(t.max(), -t.min())])


def examine(shot, d, u, a, spec, prev_camera):
    ids = a["ids"]
    frame, path, rival, uv = (d[k][ids] for k in ("frame", "path", "rival", "original"))
    require(np.array_equal(shot.c.pts, a["pts"]) and np.array_equal(a["pts"][frame], d["pts"][ids]),
            "native times")
    stripes = {p for p, v in enumerate(shot.names) if v in spec["stripes"]}
    require(set(rival).issubset(stripes) and set(path).issubset(stripes | {int(a["circle"])}), "carrier type")
    previous = trial(shot.c, prev_camera)
    prior, other, circles = [], [], []
    for cam in (shot.c, previous):
        old = nearest_path(shot, cam, frame, uv, path)
        line = nearest_path(shot, cam, frame, uv, rival)
        prior.append(old)
        other.append(line)
        mask = path != a["circle"]
        dist = np.linalg.norm(old["duv"], axis=1)
        if mask.any():
            arc = nearest_path(shot, cam, frame[mask], uv[mask], np.full(mask.sum(), int(a["circle"])))
            dist[mask] = np.linalg.norm(arc["duv"], axis=1)
        circles.append(dist)
    sources, runs, codes, segments = links.segments(a)
    cross, spacing, veto, order = links.junctions(shot, a, stripes, runs)
    trace = links.locate(shot, a, d, ids, runs, veto, order)
    support = links.decisions(d, u, ids, trace, cross)
    arc, measured, sep = arc_evidence(a, stripes, sources, frame, uv, uv-prior[0]["duv"])
    # Never use an arc sample inferred from a straight band as support for the arc.
    remote = np.full((len(ids), 5), np.nan)
    lookup = {code:points for seq in runs.values() for code, points, *_ in seq}
    for j, code in enumerate(trace[:, HALO, 0].astype(int)):
        if code >= 0:
            remote[j] = extended_line(a["uv"][lookup[code]], uv[j])
    old_seg = np.stack([np.linalg.norm(v["duv"], axis=1) for v in prior], 1)
    new_seg = np.stack([np.linalg.norm(v["duv"], axis=1) for v in other], 1)
    return dict(ids=ids, frame=frame, row=d["row"][ids], pid=path, rival=rival, pts=d["pts"][ids],
                trace=trace, codes=codes, segments=segments, intersections=cross, spacing=spacing,
                arc=arc, measured=measured, arc_clear=arc_supported(arc), nearest_measured=sep,
                circle_gap=np.stack(circles, 1), original_gap=old_seg, alternative_gap=new_seg,
                old_station=prior[0]["s"], station=other[0]["s"], remote=remote, **support)


def qualify(z, d, u, a):
    """A frozen label never supplies positive evidence. Neither does a missing arc."""
    ids, frame = z["ids"], z["frame"]
    distance = z["alternative_gap"].max(1)
    original = z["original_gap"].min(1)
    circle = z["circle_gap"].min(1)
    margin = np.minimum(original, circle)-distance
    station = z["station"]
    red = d["family"][ids] == "red"
    stats = z["stats"]
    offset, count, span, side, arm = z["remote"].T
    shift = np.linalg.norm(z["proposal"]-d["original"][ids], axis=1)
    both = (side >= 3) & (arm >= 76.)
    tint = stats[:, 2]
    hue = np.where(red, tint >= .8, tint <= -.35)
    contrary = np.where(red, tint < -.25, tint > .25)
    near_arc = (circle < 9.) | (z["nearest_measured"][:, 0] < 8.)
    ix = frame[:, None]+np.arange(-HALO, HALO+1)
    in_shot = (ix >= 0) & (ix < len(z["arc_clear"]))
    count_arc = (in_shot & z["arc_clear"][np.clip(ix, 0, len(z["arc_clear"])-1)]).sum(1)
    arc = z["arc_clear"][frame] & (count_arc >= 3)
    local_arc = arc & (z["nearest_measured"][:, 1] <= 20.) & (z["pid"] == a["circle"])
    # Elsewhere in the same exposure a clearly measured arc can confirm the shape,
    # but cannot identify a distant crossing or a parallel line on its own.
    witness = both & (hue | z["ordered"] | local_arc)
    one_side = z["line"] & (stats[:, 3] >= 6.) & (span >= 175.) & (hue | z["ordered"])
    checks = [
        ("unverified_source", a["lineage"]),
        ("human_record", ~a["manual"]),
        ("bounded", ~a["bounded"]),
        ("near_endpoint", (station > .05) & (station < .95)),
        ("circle_overlap", ~near_arc),
        ("other_carrier", (original >= 9.) & (margin >= 6.) & (distance <= 5.)
                           & (d["other"][ids] > distance+2.5)),
        ("missing_trace", z["stable"] & u["temporal"][ids]),
        ("near_junction", z["junction_distance"] > 26.),
        ("off_centre", (shift <= 1.75) & (offset <= 2.25) & (count >= 7.) & (span >= 90.)
                       & (stats[:, 1] <= 1.35)),
        ("opposite_colour", ~contrary),
        ("incomplete_arms", witness | one_side),
    ]
    reason = np.full(len(ids), "stripe", "U28")
    for label, passes in reversed(checks):
        reason[~passes] = label
    return dict(verdict=reason, both=both, hue=hue, arc_confirmed=arc, local_arc=local_arc,
                margin=margin, raw_shift=shift, arc_count=count_arc)


def rebind(shot, e, d, u, a, z):
    """Retain native source UV. Correlated points share influence and are scored separately."""
    z.update(qualify(z, d, u, a))
    ids, frame, rival = z["ids"], z["frame"], z["rival"]
    xy = d["original"][ids]
    idx = d["index"][ids]
    take = z["verdict"] == "stripe"
    near = occupied(dict(frame=frame, index=idx), e, shot, xy, rival, take)
    repeated = take & (near < 6.)
    revised = ids[take]
    change = {k:v.copy() for k, v in u.items()}
    change["historical_lock"] = u["locked"].copy()
    change["automatic_revision"] = np.zeros(len(u["row"]), bool)
    change["automatic_revision"][revised] = True
    change["locked"][revised] = False
    change["target"][revised] = rival[take]
    change["station"][revised] = z["station"][take]
    change["uv"][revised] = xy[take]
    change["action"][revised] = "replace"
    change["reason"][revised] = "stripe"
    change["reason"][ids[repeated]] = "stripe_duplicate"
    change["duplicate_distance"][revised] = near[take]
    change["proposed"][revised] = xy[take]
    if take.any():
        # Keep the established residual multiplier for co-located reads. Even if all
        # original readings have large weights, do not add a second full-weight sample.
        groups = rival[take]*len(shot.c.pts)+frame[take]
        used = e["path"]*len(shot.c.pts)+e["frame"]
        existing = np.bincount(used, weights=shot.weight[:shot.n]**2, minlength=int(groups.max())+1)[groups]
        _, inv = np.unique(groups, return_inverse=True)
        scale = np.where(repeated[take], .05, 1.)
        demand = np.bincount(inv, weights=(scale*shot.weight[idx[take]])**2)[inv]
        scale *= np.sqrt(np.minimum(1., np.maximum(1., 12.-existing)/demand))
        change["scale"][revised] = scale
    require(a["auto"][take].all() and (change["scale"] > 0).all()
            and np.array_equal(change["uv"][revised], u["original"][revised]), "non-automatic or moved source")
    z.update(action=np.where(take, "replace", "keep"), repeated=repeated, duplicate_distance=near,
             sampled=a["sampled"], live=a["live"].sum(), auto=a["auto"], lineage=a["lineage"],
             manual=a["manual"], bounded=a["bounded"])
    return change


def decide(task):
    from ..session.ptz_arc_review import control
    from ..session.ptz_direction import read_shot
    from ..session.ptz_identity import overlay
    prior, dest, key, *_ = task
    job, src, _, policy, _ = prior[0]
    d, u = load_file(src/"materials.npz"), load_file(control(task)/"change.npz")
    shot, e = read_shot(job[0])
    overlay(shot, e, u)
    with np.load(dest/"profiles.npz") as f:
        a = {k:f[k] for k in f if k != "raw"}
    z = examine(shot, d, u, a, policy, key["previous"]["limited"])
    change = rebind(shot, e, d, u, a, z)
    return change, z
