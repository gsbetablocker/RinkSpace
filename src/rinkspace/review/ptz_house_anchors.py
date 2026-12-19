"""Test grazing-view alignment using only surrounding features to infer local PTZ bias."""
from __future__ import annotations

import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_blue as blue, ptz_house_edges as edges, ptz_vertical as vertical
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_house_fit as house, ptz_house_local as local
from ..session.ptz_resection import lens_domain


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalize(tangent):
    length = np.linalg.norm(tangent, axis=1)
    return tangent[:, ::-1]*[1., -1.]/np.maximum(length[:, None], 1.e-10)


def panel_positions(g):
    """Explicit panel boundaries only. Never substitute a neighboring text stroke."""
    keys = [i for i, k in enumerate(g.keys) if g.paths[k]["kind"] == 8 and k.endswith("_vertical")]
    return np.asarray(keys, int), np.array([g.exact(g.keys[i], np.linspace(.15, .85, 9))
                                              for i in keys]).reshape(-1, 9, 3)


def panel_samples(g, c, j, image, boxes, ids, points):
    """Photometric readings for a separate alternative to all stored print rows."""
    if not len(ids):
        return []
    uv = c.project(g.core, np.full(points.size//3, j), points.reshape(-1, 3))
    base = uv["uv"].reshape(points.shape[:2]+(2,))
    ok = ~uv["status"].reshape(points.shape[:2]).any(1)
    normals = normalize(base[:, -1]-base[:, 0])
    normals *= np.sign(normals[:, :1])
    ok &= (normals[:, 0] > .95) & (base.min(1) > [40., 10.]).all(1) & (base.max(1) < [1880., 1070.]).all(1)
    ii = np.flatnonzero(ok)
    if not len(ii):
        return []
    a = base[ii].reshape(-1, 2)
    n = np.repeat(normals[ii], 9, axis=0)
    t = n[:, ::-1]*[-1., 1.]
    coords = (a[:, None, None]+vertical.TANGENT[None, :, None, None]*t[:, None, None]
              +vertical.DISTANCE[None, None, :, None]*n[:, None, None])
    raw = cv2.remap(image, coords.reshape(-1, len(vertical.DISTANCE), 2).astype(np.float32),
                    None, cv2.INTER_LINEAR).reshape(coords.shape[:-1])
    offset, contrast, width, good = vertical.transitions(raw)
    clear = ~edges.footprint(a, 39.*abs(n)+6.*abs(t), boxes) if boxes is not None else np.zeros(len(n), bool)
    records = []
    for i, k in enumerate(ii):
        sl = slice(i*9, (i+1)*9)
        use = good[sl] & clear[sl]
        if use.any():
            use &= ((abs(offset[sl]-np.median(offset[sl][use])) <= 2.5)
                    & (contrast[sl]*np.median(contrast[sl][use]) > 0.))
        span = np.ptp(a[sl, 1][use]) if use.any() else 0.
        accepted = use.sum() >= 3 and span >= 20.
        records.append(dict(frame=j, pid=ids[k], xyz=points[k, 4], uv=base[k, 4], normal=normals[k],
                            offset=np.median(offset[sl][use]) if use.any() else np.nan, span=span,
                            valid=int(accepted), columns=offset[sl], votes=use, clear=clear[sl],
                            width=width[sl], contrast=contrast[sl], native=raw[sl]))
    return records


def column_check(image, boxes, uv, normal):
    """Check contrast at the measured pixel and on parallel strips without moving the reading."""
    if boxes is None or not len(uv):
        return np.zeros((len(uv), 4))
    t = normal[:, ::-1]*[-1., 1.]
    h = 10.*abs(normal)+4.*abs(t)
    clear = ~edges.footprint(uv, h, boxes) & (uv-h >= 0.).all(1) & (uv+h < [1919., 1079.]).all(1)
    xy = uv[:, None, None]+np.array([-3., 0., 3.])[None, :, None, None]*t[:, None, None]
    xy = xy+np.arange(-9, 10)[None, None, :, None]*normal[:, None, None]
    source = cv2.remap(image, xy.reshape(-1, 19, 2).astype(np.float32), None, cv2.INTER_LINEAR)
    grad = gaussian_filter1d(source.reshape(len(uv), 3, 19).astype(float), 1.1, axis=2, order=1)
    # Neighboring gradients must agree in sign. Narrow edges and dark stripe
    # centers are recorded separately rather than replacing the old material.
    peak = np.abs(grad[:, 1, 6:13]).argmax(1)+6
    sign = np.sign(grad[np.arange(len(peak)), 1, peak])
    aligned = grad*sign[:, None, None]
    loc = aligned[:, :, 5:14].argmax(2)+5
    strength = np.median(aligned[:, :, 5:14].max(2), axis=1)
    trough = np.median(np.minimum(-grad[:, :, 2:9].min(2), grad[:, :, 10:17].max(2)), axis=1)
    return np.c_[clear, strength, np.max(abs(loc-9), axis=1), trough]


def surrounding(v, g, c, idx, outer):
    """Keep the row ledger. Exclude the target, inferred points and its entire image footprint from probes."""
    packets = []
    for layer, geom, a, station in house.packets(v, g, c):
        take = np.flatnonzero(np.isin(a["frame"], idx))
        if not len(take):
            continue
        labels = [p["label"].partition(":")[0] for p in geom.paths.values()]
        layers = [p["layer"] for p in geom.paths.values()]
        sub = {k:a[k][take] for k in ("frame", "path", "uv", "fixed", "row", "weight", "keep")}
        xyz, t, target = house.support(geom, sub, station[take], v.settings["house"])
        fr, pid = sub["frame"], sub["path"]
        p = c.project(g.core, fr, xyz, jac=True)
        require(not p["status"].any(), "invalid support projection")
        n = normalize(np.einsum("nij,nj->ni", p["jacobian_xyz"], t))
        name, family = np.asarray(labels)[pid], np.asarray(layers)[pid]
        cx, cy, rx, ry, k = outer[np.searchsorted(idx, fr)].T
        x, y = sub["uv"].T
        u = (x-cx)/rx
        near = (abs(x-cx) < 1.25*rx+10.) & (abs(y-cy-k*u) < 1.6*ry+10.)
        inferred = sub["fixed"].copy()
        for key in ("trim_inferred", "ring_ambiguous", "patch_ambiguous"):
            if key in a:
                inferred |= a[key][take]
        if "crossing" in a:
            inferred |= a["crossing"][take] >= 0
        if "pts" in a:
            require(np.array_equal(a["pts"][take], c.pts[fr]), "support clock disagrees")
        sub.update(xyz=xyz, normal=n, base=p["uv"], name=name, family=family, region=near, inferred=inferred,
                   target=target, archive=np.full(len(take), layer != "current"), station=station[take])
        packets.append(sub)
    require(packets, "missing surrounding material")
    return {k:np.concatenate([p[k] for p in packets]) for k in packets[0]}


def extract(v, root, idx):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    gf, cf = local.trial(v, root/"joint")
    gf.core.motion_projection_threads = 1
    rim = local.paths(v, g)[-1]
    s = np.arange(48)/48.
    ref = g.exact(g.keys[rim], s)
    alt = gf.exact(gf.keys[rim], s)
    actual = np.array([blue.ap.conic(t[0]) for _, t in blue.ap.projected(g, c, idx, [rim])])
    require(len(actual) == len(idx) and np.array_equal(c.pts, cf.pts), "missing target clock")
    a = surrounding(v, g, c, idx, actual)
    a["path_id"] = a.pop("path")
    a["signal"] = np.zeros((len(a["row"]), 4))
    a["trial_uv"] = cf.project(g.core, a["frame"], a["xyz"])["uv"]
    ids, points = panel_positions(g)
    panels, seen = [], []
    for j, image, boxes in local.native(v, c, idx):
        seen.append(j)
        kk = a["frame"] == j
        a["signal"][kk] = column_check(image, boxes, a["uv"][kk], a["normal"][kk])
        panels.extend(panel_samples(g, c, j, image, boxes, ids, points))
    require(np.array_equal(seen, idx), "incomplete native replay")
    for key in (panels[0] if panels else []):
        a["panel_"+key] = np.asarray([r[key] for r in panels])
    a.update(idx=idx, pts=c.pts[idx], tb=v.w["tb"], rig=c.rig, ctrl=c.ctrl, time=c.time, clock=c.pts,
             first=c.first, dt=c.dt, trial_ctrl=cf.ctrl, trial_rig=cf.rig, outer=actual, ref=ref, alt=alt)
    return a


def cache(v, root, out, idx, parent):
    path = out/(v.name+".npz")
    inputs = dict(camera=v.camera_sha, source=v.w["source_sha256"], mask=v.w["mask_sha256"],
                  parent=parent, policy=v.settings["policy"], geometry=v.w["field"],
                  method=local.source_key(extract, surrounding, normalize, panel_samples, panel_positions,
                                          column_check, house.support, house.packets, vertical.transitions,
                                          local.native, edges.occlusions))
    if not path.exists():
        house.save(path, **inputs, **extract(v, root, idx))
    a = arrays(path)
    require(all(str(a[k]) == str(val) for k, val in inputs.items()) and np.array_equal(a["idx"], idx)
            and np.array_equal(a["pts"], v.camera().pts[idx]), "changed anchor sources")
    return a


def select(a, j):
    """Separate eligibility for the diagnostic from all original optimization weights."""
    ii = np.flatnonzero((a["frame"] == j) & ~(a["target"] | a["region"] | a["inferred"])
                        & (np.linalg.norm(a["normal"], axis=1) > .99))
    data = {key:a[key][ii] for key in ("normal", "xyz", "uv", "base", "weight", "name", "family",
                                       "archive", "trial_uv")}
    clear, strength, off, trough = a["signal"][ii].T
    data["checked"] = ((clear > 0) & (((strength >= 1.4) & (off <= 2.))
                       | ((trough >= 1.4) & (data["family"] == "ice"))))
    data["source"] = np.zeros(len(ii), bool)
    if "panel_frame" in a:
        k = np.flatnonzero((a["panel_frame"] == j) & (a["panel_valid"] == 1))
        if len(k):
            n = a["panel_normal"][k]
            base = a["panel_uv"][k]
            ok = np.ones(len(k), bool)
            extra = dict(normal=n, xyz=a["panel_xyz"][k], uv=base+n*a["panel_offset"][k, None], base=base,
                         weight=np.ones(len(k)), name=np.char.add("panel_", a["panel_pid"][k].astype(str)),
                         family=np.full(len(k), "panel"), archive=~ok, trial_uv=base, checked=ok, source=ok)
            data = {key:np.concatenate([data[key], extra[key]]) for key in data}
    return data


def choices(d):
    orig = ~d["source"]
    working = orig & ~d["archive"]
    ice = d["family"] == "ice"
    return dict(all=orig, current=working, checked=working & d["checked"], ice=working & ice,
                boards=working & ~ice, panels=d["source"] | (working & (d["family"] != "advertisement")))


def controls(c, rig, delta):
    # Offset all spline coefficients equally during this diagnostic projection.
    # No exposure-wise parameter sequence is returned as a new camera.
    return replace(c, rig=rig, ctrl=c.ctrl+delta)


def local_projection(c, core, j, xyz, n, scales):
    pts = np.full(len(xyz), j, int)
    base = c.project(core, pts, xyz)
    if base["status"].any():
        return None
    columns = []
    for step in np.eye(3)*.001/scales:
        q = replace(c, ctrl=c.ctrl+step).project(core, pts, xyz)
        if q["status"].any():
            return None
        columns.append(np.sum((q["uv"]-base["uv"])*n, axis=1)*1000.)
    return base["uv"], np.stack(columns, axis=1)


def conics(c, core, j, ref, alt):
    xyz = np.vstack([ref, alt])
    z = c.project(core, np.full(len(xyz), j), xyz)
    if z["status"].any():
        return None
    ell = [blue.ap.conic(v) for v in np.split(z["uv"], 2)]
    return np.stack(ell) if all(v is not None for v in ell) else None


def norm_errors(data, projection):
    return np.sum((data["uv"]-projection)*data["normal"], axis=1)


def fit_bias(c, core, j, rig, d, use, ref, alt, baseline, *, balance=False):
    """Infer an instantaneous PTZ correction from other materials, with native row timing."""
    keys = np.flatnonzero(use)
    n = d["normal"][use]
    labels, group, counts = np.unique(d["name"][use], return_inverse=True, return_counts=True)
    stats = dict(n=len(keys), materials=len(counts), transverse=int((abs(n[:, 0]) >= .6).sum()),
                 ice=int((d["family"][use] == "ice").sum()), panels=int(d["source"][use].sum()))
    if len(keys) < 6 or len(labels) < 2:
        return dict(**stats, status="sparse")
    xyz = d["xyz"][use]
    uv = d["uv"][use]
    initial = np.exp(c.pose(core, c.time[j])["log_f"][0])
    scales = np.array([initial, initial, 1000.])
    delta = np.zeros(3)
    weight = d["weight"][use]**2
    if balance:
        weight = 1./np.maximum(counts[group], 4)
    for step in range(24):
        fitted = controls(c, rig, delta)
        projection = local_projection(fitted, core, j, xyz, n, scales)
        if projection is None:
            return dict(**stats, status="projection")
        xy, J = projection
        err = np.sum(n*(uv-xy), axis=1)
        # The first step uses ordinary least squares to align dissimilar rig charts.
        factor = weight/np.sqrt(1.+(err/2.)**2) if step else weight
        G = J.T@(J*factor[:, None])
        if np.linalg.cond(G) > 1.e7:
            return dict(**stats, status="rank")
        update = np.linalg.solve(G, J.T@(err*factor))
        if step and np.linalg.norm(update) < .02:
            break
        delta += update/scales
        if np.linalg.norm(delta[:2]) > .20 or abs(delta[2]) > .18:
            return dict(**stats, status="range")
    else:
        return dict(**stats, status="iterations")
    q = conics(fitted, core, j, ref, alt)
    if q is None:
        return dict(**stats, status="conic")
    focal = initial*np.exp(delta[2])
    if lens_domain(rig, np.array([focal]))[0][0] <= 0.:
        return dict(**stats, status="domain")
    # Maximum first-order response to bounded errors in the measured normals.
    # Each point is permitted either sign so this bound also covers mixed path directions.
    deriv = []
    for shift in np.eye(3)*.02/scales:
        pp = conics(controls(c, rig, delta+shift), core, j, ref, alt)
        if pp is None:
            return dict(**stats, status="derivative")
        deriv.append((pp[0, 0]-q[0, 0])/.02)
    weights = (J@np.linalg.solve(G, deriv))*factor
    influence = np.bincount(group, weights=abs(weights))
    movement = q[0]-baseline
    stats.update(dx=movement[0], dy=movement[1], rx=movement[2], shifted=q[1, 0]-baseline[0],
                 gain=influence.sum(), dominant=labels[influence.argmax()], largest=influence.max(),
                 focal=focal, pan=delta[0], tilt=delta[1], log_f=delta[2],
                 p50=np.median(abs(err)), p95=np.percentile(abs(err), 95),
                 cost=np.average(np.hypot(err, 2.)-2., weights=weight))
    for family in ("ice", "board", "advertisement", "panel"):
        m = d["family"][use] == family
        if m.any():
            stats[family+"_p95"] = np.percentile(abs(err[m]), 95)
            stats[family+"_cost"] = np.mean(np.hypot(err[m], 2.)-2.)
    return dict(**stats, status="ok")


def near_panels(g, c, j, ref, unit):
    """Choose physical boards closest to the target's sight line, without using any measured offsets."""
    spans = defaultdict(list)
    for path in g.paths.values():
        if path["kind"] == 8:
            spans[path["label"]].append(np.asarray(path["vertices"])[:, 0])
    top, bottom = [next(k for k, p in g.paths.items() if p["label"] == edge)
                   for edge in ("board.top", "board.bottom")]
    target = blue.ap.conic(c.project(g.core, np.full(len(ref), j), ref)["uv"])
    centre = c.pose(g.core, c.time[j])["centre"][0]
    distance = np.linalg.norm(ref.mean(0)-centre)
    options = []
    for label, cuts in spans.items():
        s = np.concatenate(cuts)
        if not .8 < np.ptp(s)*unit < 8.:
            continue
        stations = np.linspace(s.max()+.20*np.ptp(s), s.min()-.20*np.ptp(s), 241)
        hi, lo = g.exact(top, stations), g.exact(bottom, stations)
        mid = (hi+lo)*.5
        if np.linalg.norm(mid[120]-centre) < distance*.85:
            continue
        trial = c.project(g.core, np.full(len(mid), j), mid)
        if trial["status"].any():
            continue
        x = trial["uv"][:, 0]
        if not (np.diff(x) > 0).all() or np.ptp(x) < 40.:
            continue
        offset = abs(x[120]-target[0])/target[2]
        if offset > 5.:
            continue
        level = np.linspace(.90, .10, 49)
        grid = lo[None]+(hi-lo)[None]*level[:, None, None]
        options.append((offset, label, grid))
    return [(label, grid) for _, label, grid in sorted(options)[:4]]


def sample_wall(v, a, panels):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    results = []
    for j, image, boxes in local.native(v, c, a["idx"]):
        for label, grid in panels:
            sampled = grid[::4, ::4]
            p = c.project(g.core, np.full(sampled.size//3, j), sampled.reshape(-1, 3))
            item = dict(name=v.name, frame=j, pts=c.pts[j], print_id=label, status="outside")
            if p["status"].any() or boxes is None:
                results.append((item, None))
                continue
            xy = p["uv"].reshape(sampled.shape[:2]+(2,))
            lo, hi = xy.min((0, 1)), xy.max((0, 1))
            centre = xy[6, 30]
            m = (xy[6, 31, 0]-xy[6, 29, 0])/8.
            item.update(x=centre[0], y=centre[1], scale=m)
            if (lo < 2.).any() or (hi > [1917., 1077.]).any() or m < .25:
                results.append((item, None))
                continue
            if edges.footprint(((lo+hi)*.5)[None], (hi-lo)*.5+2., boxes)[0]:
                item["status"] = "masked"
                results.append((item, None))
                continue
            u, w = np.meshgrid(np.arange(241, dtype=np.float32)/4., np.arange(49, dtype=np.float32)/4.)
            coords = cv2.remap(xy.astype(np.float32), u, w, cv2.INTER_LINEAR)
            block = cv2.remap(image, coords, None, cv2.INTER_LINEAR)
            item["status"] = "visible"
            results.append((item, block))
    return results


def align_print(ref, sample, *, smooth=0.):
    """Residual image-to-image shift in a physical board chart. Positive means camera right."""
    if smooth:
        ref, sample = [cv2.GaussianBlur(x, (0, 0), smooth, sigmaY=.9) for x in (ref, sample)]
    template = ref[6:-6, 26:-26]
    scores = cv2.matchTemplate(sample, template, cv2.TM_CCOEFF_NORMED)
    iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
    peak = scores[iy, ix]
    if min(ix, 52-ix, iy, 12-iy) == 0 or not np.isfinite(peak):
        return None
    # Solve for the stationary point of the local 2D correlation surface.
    z = scores[iy-1:iy+2, ix-1:ix+2].astype(float)
    b = np.array([z[1, 2]-z[1, 0], z[2, 1]-z[0, 1]])*.5
    cross = (z[0, 0]+z[2, 2]-z[0, 2]-z[2, 0])*.25
    H = np.array([[2*peak-z[1, 0]-z[1, 2], -cross], [-cross, 2*peak-z[0, 1]-z[2, 1]]])
    if np.linalg.eigvalsh(H)[0] <= 1.e-6:
        return None
    delta = np.linalg.solve(H, b)
    if np.max(abs(delta)) > 1.:
        return None
    return np.r_[np.array([ix-26, iy-6])+delta, peak]


def wall_comparison(samples):
    """Use a common reference exposure per physical panel. The chosen reference sets only the zero."""
    grouped = defaultdict(list)
    for row, block in samples:
        if block is not None:
            grouped[row["print_id"]].append((row, block))
    for group in grouped.values():
        ordered = sorted(group, key=lambda t:(t[0]["scale"], t[0]["name"], t[0]["frame"]))
        anchor, template = ordered[len(ordered)//2]
        for item, block in group:
            item.update(ref_name=anchor["name"], ref_pts=anchor["pts"])
            raw = align_print(template, block)
            soft = align_print(template, block, smooth=5.)
            if raw is None or soft is None:
                item["status"] = "boundary"
                continue
            item.update(dx=raw[0]*item["scale"], phase=raw[0], vertical=raw[1], score=raw[2],
                        soft=soft[0]*item["scale"], soft_score=soft[2])
            item["status"] = "ok" if min(raw[2], soft[2]) >= .82 else "correlation"
    return [row for row, block in samples]


def rigs(a, references):
    """Compare each actual physical model first. The mixed models are only sensitivity probes."""
    yield "all", a["rig"]
    for mode in ("current", "ice", "boards", "checked", "balanced", "panels"):
        if mode == "current" and not a["archive"].any():
            continue
        yield mode, a["rig"]
    for i, (name, other) in enumerate(references):
        if np.array_equal(other, a["rig"]):
            continue
        yield "rig"+str(i), other
        if not any(np.array_equal(a["rig"], r) for _, r in references):
            continue
        for tag, slices in [("mount", [slice(0, 24)]), ("lens", [slice(24, 37), slice(38, None)]),
                            ("readout", [37])]:
            rig = a["rig"].copy()
            for sl in slices:
                rig[sl] = other[sl]
            yield tag+str(i), rig


def camera(a):
    from .ptz_inputs import Camera
    return Camera(a["clock"], a["rig"], a["ctrl"], a["time"], float(a["first"]), float(a["dt"]))


def evaluate(core, name, a, records, references, ranges):
    """Identify the geometry-only and PTZ-only parts of the previous trial at the same PTS."""
    c = camera(a)
    trial = replace(c, ctrl=a["trial_ctrl"], rig=a["trial_rig"])
    rows, observations = [], []
    for i, j in enumerate(a["idx"]):
        item = records[name, j]
        require(int(item["pts"]) == c.pts[j], "different outer measurement time")
        base = a["outer"][i]
        ref, alt = a["ref"], a["alt"]
        original = conics(c, core, j, ref, alt)
        new = conics(trial, core, j, ref, alt)
        require(np.allclose(base, original[0]) and abs(new[1, 0]-base[0]-float(item["trial"])) < .001,
                "inconsistent outer projection")
        address = dict(name=name, frame=j, pts=c.pts[j], full=int(item["full"]), use=int(item["use"]))
        origin = c.pose(core, c.time[j])
        info = dict(**address, cx=base[0], cy=base[1], radius=base[2], height=base[3],
                    focal=np.exp(origin["log_f"][0]), mount_x=origin["centre"][0, 0],
                    mount_y=origin["centre"][0, 1], mount_z=origin["centre"][0, 2],
                    geometry=original[1, 0]-base[0], camera=new[0, 0]-base[0], joint=new[1, 0]-base[0])
        ks = ("cap", "ends", "free", "wide", "stagger", "split")
        vals = [float(item[t]) for t in ks if item[t] != ""]
        info.update(n_read=len(vals), mid=np.median(vals), cap=float(item["cap"]), spread=np.ptp(vals))
        d = select(a, j)
        groups = choices(d)
        original_rows = a["frame"] == j
        info.update(source_rows=original_rows.sum(), target_rows=(original_rows & a["target"]).sum(),
                    independent=groups["all"].sum(), checked=groups["checked"].sum(), new_panels=d["source"].sum())
        for label, uv in (("base", d["base"]), ("trial", d["trial_uv"])):
            error = norm_errors(d, uv)
            for key in ("all", "ice", "boards"):
                if groups[key].any():
                    info[label+"_"+key] = np.percentile(abs(error[groups[key]]), 95)
        observations.append(info)
        for mode, rig in rigs(a, references):
            group = groups.get(mode, groups["all"])
            if mode == "panels" and not d["source"].any():
                fit = dict(status="no_panel")
            else:
                fit = fit_bias(c, core, j, rig, d, group, ref, alt, base, balance=mode == "balanced")
            if fit["status"] == "ok":
                if mode.startswith("rig"):
                    lo, hi = ranges[references[int(mode[3:])][0]]
                    fit["overlap"] = int(lo <= fit["focal"] <= hi)
                fit.update(current_error=info["mid"]-fit["dx"], moved_error=info["mid"]-fit["shifted"],
                           current_cap=info["cap"]-fit["dx"], moved_cap=info["cap"]-fit["shifted"])
                info[mode+"_dx"] = fit["dx"]
            rows.append(dict(**address, mode=mode, **fit))
    return observations, rows


def reference_models(core, raw, records):
    """Pick the two distinct rigs with most clear exposures before examining any fit."""
    counts = defaultdict(int)
    for rec in records.values():
        counts[rec["name"]] += int(rec["full"])
    references, ranges = [], {}
    for name in sorted(raw, key=lambda k:(-counts[k], k)):
        a = raw[name]
        if not counts[name] or any(np.array_equal(a["rig"], rig) for _, rig in references):
            continue
        references.append((name, a["rig"]))
        c = camera(a)
        focal = np.exp(c.pose(core, c.time)["log_f"])
        ranges[name] = (float(focal.min()), float(focal.max()))
        if len(references) == 2:
            break
    return references, ranges


def compare(core, raw, out, records):
    references, ranges = reference_models(core, raw, records)
    exposures, solutions = [], []
    for name, a in raw.items():
        inputs, batch = evaluate(core, name, a, records, references, ranges)
        exposures.extend(inputs)
        solutions.extend(batch)
    require(len(exposures) == len(records), "missing independent exposure")
    csv_file(out/"exposures.csv", exposures)
    csv_file(out/"sensitivity.csv", solutions)
    return exposures, solutions, ranges


def material_effects(core, raw, exposures, solutions):
    """Diagnostic sensitivity only. No change to accepted rows in the programme solver."""
    independent = {(t["name"], t["frame"]):t for t in solutions if t["mode"] == "ice" and t["status"] == "ok"}
    output = []
    for row in exposures:
        name, j = row["name"], row["frame"]
        if (name, j) not in independent:
            continue
        a = raw[name]
        i = np.searchsorted(a["idx"], j)
        c, data = camera(a), select(a, j)
        ice = choices(data)["ice"]
        base = independent[name, j]
        adjusted = controls(c, c.rig, [base[k] for k in ("pan", "tilt", "log_f")])
        p = adjusted.project(core, np.full(len(data["xyz"]), j), data["xyz"])
        if p["status"].any():
            continue
        err = norm_errors(data, data["base"])
        after = norm_errors(data, p["uv"])
        checks = (data["family"] == "advertisement") & ~data["archive"]
        for label in np.unique(data["name"][ice]):
            group = ice & (data["name"] == label)
            other = ice & ~group
            diag = fit_bias(c, core, j, c.rig, data, other, a["ref"], a["alt"], a["outer"][i])
            values = dict(name=name, frame=j, pts=row["pts"], material=label, count=int(group.sum()),
                          normal_x=np.median(abs(data["normal"][group, 0])), dx=base["dx"],
                          before=np.median(abs(err[group])), after=np.median(abs(after[group])),
                          status=diag["status"])
            if checks.any():
                values.update(print_p95=np.percentile(abs(err[checks]), 95),
                              ice_print_p95=np.percentile(abs(after[checks]), 95))
            if diag["status"] == "ok":
                values.update(without=diag["dx"], difference=diag["dx"]-base["dx"], gain=diag["gain"])
            output.append(values)
    return output


def sight_line(c, core, j, mark, board, unit):
    """Center of the target ellipse and projection of a point on the board behind it."""
    xyz = np.vstack([mark, board])
    p = c.project(core, np.full(len(xyz), j), xyz)
    require(not p["status"].any(), "invalid target-to-board comparison")
    q = blue.ap.conic(p["uv"][:-1])
    require(q is not None, "invalid rim projection")
    return np.array([q[0], p["uv"][-1, 0], q[2]*unit])


def relative_camera(c, core, j, mark, board, metres):
    radius = np.linalg.norm(mark[0]-mark.mean(0))*metres
    base = sight_line(c, core, j, mark, board, 1./radius)
    pan = sight_line(replace(c, ctrl=c.ctrl+[1.e-5, 0., 0.]), core, j, mark, board, 1./radius)-base
    require(abs(pan[1]) > 1.e-4, "unobservable pan")
    ratio = pan[0]/pan[1]
    view = c.pose(core, c.time[j])
    right = view["rotation"][0, 0].copy()
    right[2] = 0.
    right /= np.linalg.norm(right)
    rig = c.rig.copy()
    rig[15:18] += .01*right/metres
    moved = sight_line(replace(c, rig=rig), core, j, mark, board, 1./radius)-base
    return base, ratio, moved[0]-ratio*moved[1]


def differential(core, raw, wall, centres, exposures, solutions, references, metres):
    """Image-to-image residual relative to an unedited common print. Absolute zero is arbitrary."""
    records = {(row["name"], int(row["frame"])):row for row in exposures}
    tested = defaultdict(list)
    for r in solutions:
        if r["status"] == "ok" and (r["mode"] in ("all", "boards") or r["mode"].startswith("rig")):
            tested[r["name"], int(r["frame"])].append(r)
    result = []
    for w in wall:
        if w["status"] != "ok":
            continue
        key = w["name"], int(w["frame"])
        name, j = key
        a, obs = raw[name], records[key]
        c = camera(a)
        board = centres[w["print_id"]]
        base, ratio, px = relative_camera(c, core, j, a["ref"], board, metres)
        require(abs(base[1]-w["x"]) < .01 and abs(base[0]-obs["cx"]) < .01, "unaligned panel address")
        variants = dict(base=c, no_readout=replace(c, rig=c.rig.copy()))
        variants["no_readout"].rig[37] = 0.
        for r in tested[key]:
            mode = r["mode"]
            rig = references[int(mode[3:])][1] if mode.startswith("rig") else c.rig
            variants[mode] = controls(c, rig, np.array([r["pan"], r["tilt"], r["log_f"]]))
        for mode, cam in variants.items():
            q, factor, gain = relative_camera(cam, core, j, a["ref"], board, metres)
            dx, dw = (q-base)[:2]
            common = dx+factor*(w["dx"]-dw)
            diff, cap = obs["mid"]-common, obs["cap"]-common
            result.append(dict(name=name, frame=j, pts=obs["pts"], full=obs["full"], print_id=w["print_id"],
                               ref_name=w["ref_name"], ref_pts=w["ref_pts"], mode=mode, score=w["score"],
                               pixels_per_m=q[2], structure=dx-factor*dw, pan_ratio=factor,
                               lateral_px_per_cm=gain, separation=abs(w["x"]-base[0])/obs["radius"],
                               offset=common, delta=diff, cap=cap, smooth=diff+factor*(w["dx"]-w["soft"]),
                               relative_cm=100.*diff/q[2], cap_cm=100.*cap/q[2]))
    return result


def tip_patches(v, a, offsets):
    """Source images in a board-aligned chart. No fitted target displacements are used."""
    if not offsets:
        return {}
    c = v.camera()
    out = {}
    u, h = np.meshgrid(np.arange(-249, 250)/192., np.arange(-19, 20)/10.)
    for j, image, boxes in local.native(v, c, np.array(sorted(offsets))):
        cx, cy, rx, ry, k = a["outer"][np.searchsorted(a["idx"], j)]
        x = cx+offsets[j]+rx*u
        y = cy+k*u+ry*h
        grid = np.stack([x, y], axis=2).astype(np.float32)
        lo, hi = grid.min((0, 1)), grid.max((0, 1))
        if (boxes is None or (lo < 1.).any() or (hi > [1918., 1078.]).any()
                or edges.footprint(((lo+hi)*.5)[None], (hi-lo)*.5+1., boxes)[0]):
            continue
        out[j] = cv2.remap(image.astype(np.float32), grid, None, cv2.INTER_LINEAR)
    return out


def match_tip(left, right, *, span=30, smooth=0.):
    """Match actual ink from one normalized crop to the other, minimizing vertical-phase differences."""
    if smooth:
        left, right = [cv2.GaussianBlur(x, (0, 0), smooth, sigmaY=.6) for x in (left, right)]
    result = []
    for center in (57, 441):
        x, y = center-span, center+span+1
        t = left[8:-8, x:y]
        if t.std() < 1.:
            return None
        scores = cv2.matchTemplate(right[:, x-16:y+16], t, cv2.TM_CCOEFF_NORMED)
        r, col = np.unravel_index(np.argmax(scores), scores.shape)
        if r in (0, 16) or col in (0, 32):
            return None
        b, peak, e = scores[r, col-1:col+2]
        delta = .5*(e-b)/max(2*peak-b-e, 1.e-6)
        result.append((col-16+delta, r-8, peak))
    return np.array(result, float)


def tip_pair(ref, other, radius_cm):
    """Forward and reverse matching, reporting failures rather than inferring a missing tip."""
    row = {}
    for k, options in (("raw", {}), ("narrow", {"span":22}), ("blur", {"smooth":4.})):
        first = match_tip(ref, other, **options)
        second = match_tip(other, ref, **options)
        if first is None or second is None:
            row[k+"_status"] = "boundary"
            continue
        shift = .5*(first[:, 0]-second[:, 0])*(radius_cm/192.)
        score = min(first[:, 2].min(), second[:, 2].min())
        cycle = np.max(abs(first[:, 0]+second[:, 0]))*(radius_cm/192.)
        row.update({k+"_cm":shift.mean(), k+"_left":shift[0], k+"_right":shift[1],
                    k+"_score":score, k+"_cycle":cycle,
                    k+"_status":"weak" if score < .80 else "cycle" if cycle > 3. else "ok"})
    return row


def image_pairs(views, raw, relative, radius_cm):
    """One physical panel nearest the ring, chosen by projected distance, for each entire comparison."""
    from itertools import combinations
    by_label = defaultdict(list)
    for row in relative:
        if row["mode"] == "base" and row["full"]:
            by_label[row["print_id"]].append(row)
    if not by_label:
        return [], []
    label = min(by_label, key=lambda k:np.median([r["separation"] for r in by_label[k]]))
    cohort = by_label[label]
    offsets = defaultdict(dict)
    for r in cohort:
        offsets[r["name"]][r["frame"]] = r["offset"]
    patches = {v.name:tip_patches(v, raw[v.name], offsets[v.name]) for v in views}
    rows = []
    for a, b in combinations(sorted(cohort, key=lambda t:(t["name"], t["frame"])), 2):
        row = dict(print_id=label, first=a["name"], frame_a=a["frame"], pts_a=a["pts"],
                   second=b["name"], frame_b=b["frame"], pts_b=b["pts"],
                   cap_prediction=b["cap_cm"]-a["cap_cm"], methods_prediction=b["relative_cm"]-a["relative_cm"])
        u = patches[a["name"]].get(a["frame"])
        w = patches[b["name"]].get(b["frame"])
        if u is None or w is None:
            row["raw_status"] = "masked"
        else:
            row.update(tip_pair(u, w, radius_cm))
        rows.append(row)
    return rows, cohort


def evidence(records, exposures, solutions):
    """Classify consistency without writing new solver weights or silently removing any rows."""
    by_address = defaultdict(dict)
    for r in solutions:
        by_address[r["name"], r["frame"]][r["mode"]] = r
    rows = []
    for row in exposures:
        key = row["name"], row["frame"]
        prior = records[key]
        values = [float(prior[k]) for k in ("cap", "ends", "free", "stagger", "wide", "split") if prior[k]]
        models = by_address[key]
        tests = [t for k, t in models.items() if k in ("all", "boards", "checked", "balanced")
                 or (k.startswith("rig") and t.get("overlap"))]
        results = []
        for t in tests:
            if t["status"] == "ok":
                # Positive is a preference for the existing geometry for every fixed PTZ model.
                results.extend(abs(np.asarray(values)-t["shifted"])-abs(np.asarray(values)-t["dx"]))
        response = models["all"]
        reason = "compare"
        if not row["full"]:
            reason = "partial"
        elif not row["use"]:
            reason = "not_supported"
        elif len(values) != 6:
            reason = "incomplete"
        elif any(t["status"] != "ok" for t in tests):
            reason = "unresolved"
        elif response["transverse"] < 2 or response["gain"] >= abs(response["shifted"]-response["dx"]):
            reason = "weak_camera"
        else:
            reason = "current" if min(results) > 0. else "candidate" if max(results) < 0. else "mixed"
        rows.append(dict(name=key[0], frame=key[1], pts=row["pts"], full=row["full"], use=row["use"],
                         methods=len(values), comparisons=len(results), reason=reason,
                         low=min(results) if results else None, high=max(results) if results else None,
                         gain=response.get("gain"), transverse=response.get("transverse")))
    return rows


def consistent_tips(pair, tolerance_cm):
    """All windows must close and both tips must give compatible translations."""
    for mode in ("raw", "narrow", "blur"):
        if pair.get(mode+"_status") != "ok":
            return False
        if abs(pair[mode+"_left"]-pair[mode+"_right"]) > tolerance_cm:
            return False
    return True


def audit_inputs(views, ref):
    root = ref
    for part in ("opening_joint", "separation", "local"):
        path = (root/part).resolve()
        require(path.parent == root and path.name == part, "unexpected alignment output directory")
        root = path
    src = root/"blue"
    out = (root/"anchors").resolve()
    require(out.parent == root and out.name == "anchors", "unexpected diagnostic output")
    info = read(src/"summary.json")
    parent = read(root/"summary.json")
    require(info["inputs"]["code"] == digest(Path(blue.__file__))
            and info["inputs"]["experiment"] == digest(ref/"inputs.json")
            and info["inputs"]["cameras"] == {v.name:v.camera_sha for v in views}
            and info["inputs"]["parent"] == digest(root/"profiles.json")
            and read(root/"profiles.json")["inputs"]["parent"] == digest(root/"summary.json")
            and parent["held_out"] == 0 and all(digest(src/k) == sha for k, sha in info["hashes"].items()),
            "need matching house-blue evidence")
    records = table(src/"outer_check.csv")
    index = {(r["name"], int(r["frame"])):r for r in records}
    require(len(index) == len(records) == info["counts"]["end"]["predictions"] and records,
            "empty or nonunique comparison")
    pool = [v for v in views if v.name in {r["name"] for r in records}]
    require(all(v.mount == "end" for v in pool) and len({v.w["field"] for v in pool}) == 1,
            "need one common venue and camera assignment")
    out.mkdir(exist_ok=True)
    return root, out, pool, index, info


def run(args):
    views, ref = local.view_pool(args)
    root, out, pool, index, info = audit_inputs(views, ref)
    key = dict(code=digest(Path(__file__)), parent=digest(root/"blue"/"summary.json"),
               local=digest(Path(local.__file__)), observations=digest(Path(house.__file__)),
               vertical=digest(Path(vertical.__file__)), masks=digest(Path(edges.__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        meta = read(receipt)
        require(meta["inputs"] == key and all(digest(out/k) == sha for k, sha in meta["hashes"].items()),
                "anchor inputs or results changed")
        print("verified anchor replay", meta["exposures"], "exposures", flush=True)
        return 0

    def restore(v):
        idx = np.array(sorted(j for name, j in index if name == v.name), int)
        return v.name, cache(v, root, out, idx, key["parent"])

    with ThreadPoolExecutor(args.workers) as workers:
        raw = dict(workers.map(restore, pool))
        v = max(pool, key=lambda w:len(raw[w.name]["idx"]))
        a = raw[v.name]
        j = a["idx"][np.argsort(a["outer"][:, 2])[len(a["idx"])//2]]
        g = field(v.w)
        g.core.motion_projection_threads = 1
        panels = near_panels(g, v.camera(), j, a["ref"], v.w["metres"])
        batches = workers.map(lambda w:sample_wall(w, raw[w.name], panels), pool)
        wall = wall_comparison([row for batch in batches for row in batch])
    exposures, solutions, ranges = compare(g.core, raw, out, index)
    references, _ = reference_models(g.core, raw, index)
    centres = {name:grid[24, 120] for name, grid in panels}
    relative = differential(g.core, raw, wall, centres, exposures, solutions, references, v.w["metres"])
    impacts = material_effects(g.core, raw, exposures, solutions)
    pairs, cohort = image_pairs(pool, raw, relative, info["radii_cm"][1])
    for row in pairs:
        row.update(rigid3=int(consistent_tips(row, 3.)), rigid5=int(consistent_tips(row, 5.)))
    decisions = evidence(index, exposures, solutions)
    outputs = [w.name+".npz" for w in pool]+["exposures.csv", "sensitivity.csv"]
    for filename, rows in (("wall", wall), ("relative", relative), ("material", impacts),
                           ("pairs", pairs), ("evidence", decisions)):
        if rows:
            csv_file(out/(filename+".csv"), rows)
            outputs.append(filename+".csv")
    counts = {t:sum(r["reason"] == t for r in decisions) for t in sorted({r["reason"] for r in decisions})}
    save_json(receipt, dict(inputs=key, programmes=len({w.pg for w in pool}), shots=len(pool),
                            references=[name for name, _ in references], ranges=ranges,
                            distinct_models=len({a["rig"].tobytes() for a in raw.values()}),
                            exposures=len(exposures), source_rows=sum(len(a["row"]) for a in raw.values()),
                            panels={k:v.tolist() for k, v in centres.items()}, tests=len(solutions),
                            closest_panel=cohort[0]["print_id"] if cohort else None,
                            pairs=len(pairs), classifications=counts, hashes={k:digest(out/k) for k in outputs}))
    print("same-exposure checks", len(exposures), counts, flush=True)
    return 0
