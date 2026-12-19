"""Profile fixed installation changes through continuous PTZ, and compare same-column image gaps."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse.linalg import splu

from . import ptz_arc_scale as scale, ptz_house_local as local, ptz_house_fit as house, ptz_zoom_fit as zoom
from . import ptz_corner_fit as corner, ptz_factors as factors
from ..review import ptz_arc_scale as arc, ptz_convergence as image, ptz_material_audit as material
from ..review import ptz_house_depth as depth, ptz_house_corners as corners
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_audit import save_json
from ..review.ptz_report import csv_file


PARAMS = ("height_cm", "forward_cm", "aspect_milli", "x_cm")


def move(c, metres, delta):
    """Translate the pivot, move the pupil along the optical axis or perturb log aspect."""
    rig = c.rig.copy()
    rig[[17, 20, 28, 15]] += np.array([.01/metres, .01/metres, .001, .01/metres])*delta
    return replace(c, rig=rig)


def cross_terms(g, c, a, s, v, B, out):
    """Restore camera cross terms at the same rows, weights, normals and row times as the saved PTZ equations."""
    if not len(s):
        return
    metres = v.w["metres"]
    xyz, tangent, mark = house.support(g, a, s, v.settings["house"])
    for start in range(0, len(s), house.ROW_BATCH):
        sl = slice(start, start+house.ROW_BATCH)
        frame = a["frame"][sl]
        uv, t, jac, _, spatial = house.response(c, g, frame, xyz[sl], mark[sl], metres)
        n = -depth.anchors.normalize(np.einsum("nij,nj->ni", spatial, tangent[sl]))
        fixed = a["fixed"][sl]
        n[fixed] = [1., 0.]
        i = np.r_[np.arange(len(t)), np.flatnonzero(fixed)]
        n = np.vstack((n, np.tile([0., 1.], (fixed.sum(), 1))))
        y = np.sum(n*(a["uv"][sl]-uv)[i], axis=1)
        w = a["weight"][sl][i]
        w = w*w/np.hypot(1., y*w/2.)*np.where(mark[sl][i], 1., 2.)
        ptz = house.local_design(c, t[i], np.einsum("ni,nij->nj", n, jac[i]), B)
        translate = -np.einsum("ni,nij->nj", n, spatial[i])*(.01/metres)
        pose = c.pose(g.core, t)
        axis = pose["rotation"][i, 2]
        perturbed = move(c, metres, np.array([0., 0., .1, 0.])).project(g.core, frame, xyz[sl])
        require(not (pose["status"].any() or perturbed["status"].any()), "lost installation probe")
        aspect = np.sum(n*(perturbed["uv"]-uv)[i], axis=1)*10.
        X = np.c_[translate[:, 2], np.sum(translate*axis, axis=1), aspect, translate[:, 0]]
        out += ptz.T@(X*w[:, None])


def camera_block(v, spec, identity, parent, out, risks, active):
    name = v.name+".npz"
    target = out/"conditioned"/name
    code = local.source_key(camera_block, move, cross_terms, material.alter, material.revised,
                            scale.decisions, scale.fresh_packet, scale.accepted, house.support,
                            house.response, house.local_design)
    key = dict(parent=digest(parent/"summary.json"), code=code, camera=v.camera_sha,
               normal=digest(house.normal_file(v)), active=active, layout=PARAMS)
    if not target.exists():
        c, g = v.camera(), field(v.w)
        g.core.motion_projection_threads = 1
        K, b, _ = material.control_system(v)
        B = house.basis(c, v.settings["step_seconds"])
        cross = np.zeros((B.shape[1], len(PARAMS)))
        history = scale.decisions(v, identity, risks)
        total, added = 0, 0

        def adjust(sign, edition, packet, station):
            nonlocal K, b
            if len(station):
                rows = house.normal_rows(c, edition, packet, station, B, v.settings, v.w["metres"])
                K, b = material.alter(K, b, sign, rows)

        for batch, edition, a, st in material.packets(v, g, c):
            total += len(st)
            if batch == "current":
                j, xyz, time, _ = corner.clock_probe(g, c, a, st)
            mask = np.ones(len(st), bool)
            if batch in history:
                ii, update, station, _ = material.revised(a, st, c, history[batch])
                mask[ii] = False
                adjust(-1., edition, depth.subset(a, ii), st[ii])
                adjust(1., edition, update, station)
                if active:
                    cross_terms(edition, c, update, station, v, B, cross)
            if active:
                cross_terms(edition, c, depth.subset(a, mask), st[mask], v, B, cross)
        previous = identity.parent/"zoom"/"controls"/name
        if previous.exists():
            sealed = arrays(previous)
            require(np.array_equal(sealed["pts"], c.pts) and
                    np.allclose(material.adjusted(c, B, K, b).ctrl, sealed["revised"], atol=1.e-9, rtol=0.),
                    "failed material restoration")
        if (parent/"native"/name).exists():
            packet, station = scale.fresh_packet(g, spec, arrays(parent/"rays"/name), arrays(parent/"native"/name))
            added = len(station)
            adjust(1., g, packet, station)
            if active:
                cross_terms(g, c, packet, station, v, B, cross)
        solution = B@splu(K.tocsc()).solve(-np.c_[b, cross])
        require(np.isfinite(solution).all(), "nonfinite continuous controls")
        ctrl = c.ctrl+solution[:, 0].reshape(c.ctrl.shape)
        derivative = solution[:, 1:].reshape(*c.ctrl.shape, len(PARAMS))
        # Only the base rows generate the installation response. Existing contour and trust terms stay in K.
        house.save(target, **key, ctrl=ctrl, response=derivative, rows=total, added=added, pts=c.pts,
                   xyz=xyz[::2], frames=len(c.pts), middle=len(c.pts)-1)
    data = arrays(target)
    require(all(np.array_equal(data[k], value) for k, value in key.items()), "different continuous control")
    return data


def adjusted(c, metres, block, delta):
    require(np.array_equal(c.pts, block["pts"]), "different camera clock")
    return replace(move(c, metres, delta), ctrl=block["ctrl"]+block["response"]@delta)


def risks_by_shot(identity):
    result = defaultdict(lambda:defaultdict(list))
    for row in corners.read_rows(identity.parent/"zoom"/"annular.csv"):
        result[row["name"]][row["batch"]].append(int(row["index"]))
    return result


def ice_sites(g, c, spec, a, raw):
    """Banded line and two physical boundaries of each house. Keep the original image columns."""
    p, st = scale.fresh_packet(g, spec, a, raw)
    o = a["obs"][scale.accepted(a)]
    index, side = np.where((o[:, 1] != 2)[:, None] | (np.arange(2) == 0))
    j, path = p["frame"], p["path"]
    uv, n, _, xyz, status = material.geometry(g, c, path, st, j)
    require(not status.any() and (abs(n[:, 1]) > .78).all(), "invalid ice column")
    sites = dict(j=j, uv=uv, xyz=xyz, normal=n/n[:, 1:], obs=p["uv"], path=path, station=st,
                 group=o[index, 1].astype(int), paired=o[index, 5] == 1, branch=o[index, 2], side=side)
    return sites


def wall_sites(g, c, a, short, kind):
    """Build top/bottom station pairs. The short and long edge scans never become two observations."""
    if kind == "rail":
        row = a[kind]
        mask = row[:, 8] == 1
        j, s, side, x, y, slope, dy = row[mask, :7].T
        pid = np.asarray(image.rails.rails(g))[side.astype(int)]
        key = [(t, u) for t, u in zip(j, s)]
    else:
        step = image.ad_steps(short["ads"], a[kind][:, 2])
        mask = step[:, 4] == 1
        j, pid, side, col, s, x, y, nx, ny = a[kind][mask, :9].T
        slope, dy = -nx/ny, step[mask, 0]/ny
        pairs = {v:t for t, v in a["pairs"]}
        key = [(t, pairs[k] if i else k, u) for t, k, i, u in zip(j, pid, side, col)]
    start = {k:i for i, k in enumerate(key) if side[i] == 0}
    ii = np.array([(start[k], i) for i, k in enumerate(key) if side[i] == 1 and k in start], int).ravel()
    j, pid, s = j[ii].astype(int), pid[ii].astype(int), s[ii]
    xyz = np.empty((len(ii), 3))
    for k in np.unique(pid):
        m = pid == k
        if kind == "rail":
            xyz[m] = g.at(g.keys[k], s[m])[0]
        else:
            xyz[m] = g.exact(g.keys[k], s[m])
    uv = np.c_[x[ii], y[ii]]
    if len(j):
        p = c.project(g.core, j, xyz)
        require(not p["status"].any() and np.allclose(p["uv"], uv, atol=.001, rtol=0.), "changed wall station")
    return dict(j=j, uv=uv, normal=np.c_[-slope[ii], np.ones(len(ii))], xyz=xyz,
                obs=np.c_[x[ii], y[ii]+dy[ii]], path=pid, station=s)


def residual(g, c, site, refine=False):
    """Vertical displacement at the measured x. Update the station along the path for a finite change."""
    if not len(site["j"]):
        return np.empty(0)
    n, frame, xyz, obs = (site[k] for k in ("normal", "j", "xyz", "obs"))
    if refine:
        y = np.empty(len(frame))
        for k in np.unique(site["path"]):
            ii = np.flatnonzero(site["path"] == k)
            key = g.keys[k]
            if site["group"][ii[0]] == 2:
                s = site["station"][ii].astype(float)
                for _ in range(4):
                    x, tangent = g.at(key, s)
                    q = c.project(g.core, frame[ii], x, jac=True)
                    dx = obs[ii, 0]-q["uv"][:, 0]
                    derivative = np.sum(tangent*q["jacobian_xyz"][:, 0], axis=1)
                    require(not q["status"].any() and (abs(derivative) > 1.).all(), "invalid stripe")
                    s += dx/derivative
                require(np.max(abs(dx)) < .001, "lost stripe column")
                y[ii] = np.where((s >= 0.) & (s <= 1.), q["uv"][:, 1], np.nan)
                continue
            js, inv = np.unique(frame[ii], return_inverse=True)
            xyz = g.exact(key, np.arange(512)/512.)
            q = c.project(g.core, np.repeat(js, len(xyz)), np.tile(xyz, (len(js), 1)))
            require(not q["status"].any(), "invalid ring trace")
            traces = q["uv"].reshape(len(js), len(xyz), 2)
            for h in zoom.groups(inv):
                u = ii[h]
                xy = arc.edges.intersections(traces[inv[h[0]]], obs[u, 0])
                y[u] = xy[site["branch"][u].astype(int), np.arange(len(u)), 0]
        return obs[:, 1]-y
    q = c.project(g.core, frame, xyz)
    require(not q["status"].any(), "lost comparison point")
    return np.sum((obs-q["uv"])*n, axis=1)


def arm_indices(site, ring):
    """One row per complete arc column, independent of band coverage on this side of the screen."""
    m = (site["group"] == ring) & site["paired"] & (site["side"] == 0)
    key = site["j"]*2048+site["obs"][:, 0]
    u, v = [np.flatnonzero(m & (site["branch"] == b)) for b in (0, 1)]
    x, i, j = np.intersect1d(key[u], key[v], return_indices=True)
    a, b = u[i], v[j]
    indices = np.c_[a, a+1, b, b+1]
    require(np.array_equal(site["side"][indices], np.tile([0, 1, 0, 1], (len(a), 1)))
            and (key[indices] == x[:, None]).all(), "mixed boundary columns")
    return x, indices


def intersections(site, ring):
    """Each row has the far and near branches (outer and middle), then the band, at one x."""
    x, data = arm_indices(site, ring)
    line = np.flatnonzero(site["group"] == 2)
    key = site["j"][line]*2048+site["obs"][line, 0]
    _, p, q = np.intersect1d(x, key, return_indices=True)
    return np.c_[data[p], line[q]]


def gap(z, indices):
    return z[indices[:, -1]]-z[indices[:, :4]].mean(axis=1)


def collect(g, c, spec, parent, out, name, broadcast=False):
    path = name+".npz"
    source = "broadcast" if broadcast else "native"
    sites = dict(ice=ice_sites(g, c, spec, arrays(parent/"rays"/path), arrays(parent/source/path)))
    if not broadcast and (out/"walls"/path).exists():
        a, short = arrays(out/"walls"/path), arrays(out/"tight"/path)
        for kind in ("panel", "rail"):
            sites[kind] = wall_sites(g, c, a, short, kind)
    return sites


def chord_rows(g, c, metres, site, records):
    """Key each crossing by all five ground positions. Compare different shots using original optics only."""
    rows = []
    pose = c.pose(g.core, c.time)
    for ring in (0, 1):
        ii = intersections(site, ring)
        for t in zoom.groups(site["j"][ii[:, 0]]):
            ix = ii[t]
            j = site["j"][ix[0, 0]]
            x = site["obs"][ix[:, 0], 0]
            if len(x) < 4 or np.ptp(x) < 64:
                continue
            require(c.pts[j] == int(records[j]["pts"]), "altered crossing clock")
            pred = gap(site["uv"][:, 1], ix)
            if np.min(abs(pred)) < 20 or np.any(np.sign(pred) != np.sign(pred[0])):
                continue
            y = gap(site["obs"][:, 1], ix)
            for k, col in enumerate(ix):
                rows.append(dict(frame=j, pts=int(c.pts[j]), ring=ring, x=x[k], y=site["uv"][col[:4], 1].mean(),
                                 fx=pose["fx"][j], projected=pred[k], measured=y[k], difference=y[k]-pred[k],
                                 station=site["xyz"][col, :2]*metres, index=col))
    return rows


def compatible(left, right, limits):
    """Unique column pairs, then unique exposure pairs within each pair of shots. No residual-based selection."""
    from scipy.spatial import cKDTree
    if not left or not right:
        return []
    def features(seq):
        return np.array([[np.log(t["fx"])/np.log1p(limits["focus"]), t["x"]/limits["x_px"],
                          t["y"]/limits["y_px"], *(t["station"].ravel()/limits["ground_m"])] for t in seq])
    a, b = features(left), features(right)
    coo = cKDTree(a).sparse_distance_matrix(cKDTree(b), 1., p=np.inf, output_type="coo_matrix")
    candidates = defaultdict(list)
    for i, j in zip(coo.row, coo.col):
        v = left[i]["station"]-right[j]["station"]
        separation = np.linalg.norm(v, axis=1).max()
        if separation <= limits["ground_m"] and left[i]["ring"] == right[j]["ring"]:
            key = (left[i]["frame"], right[j]["frame"])
            score = np.linalg.norm(a[i]-b[j])
            candidates[key].append((score, i, j, separation))
    options = []
    for key, values in candidates.items():
        used0, used1, pairs = set(), set(), []
        for score, i, j, separation in sorted(values):
            if i not in used0 and j not in used1:
                used0.add(i)
                used1.add(j)
                pairs.append((score, i, j, separation))
        if len(pairs) >= limits["columns"]:
            options.append((-len(pairs), np.mean([p[0] for p in pairs]), key, pairs))
    used0, used1, result = set(), set(), []
    for _, _, (u, v), pairs in sorted(options):
        if u not in used0 and v not in used1:
            used0.add(u)
            used1.add(v)
            result.append(pairs)
    return result


def aggregate(sites, residuals, columns):
    """Reduce pixels to one reading per exposure and material. Last axis may include camera derivatives."""
    result = defaultdict(dict)
    ice, data = sites["ice"], residuals["ice"]
    for h in zoom.groups(ice["j"]*3+ice["group"]):
        j, group = ice["j"][h[0]], ice["group"][h[0]]
        if group == 2:
            result[j]["line"] = np.median(data[h], axis=0)
        elif ice["paired"][h].all():
            upper, lower = [h[ice["branch"][h] == b] for b in (0, 1)]
            i, k = [t[np.argsort(ice["obs"][t, 0]*2+ice["side"][t])] for t in (upper, lower)]
            require(np.array_equal(ice["obs"][i, 0], ice["obs"][k, 0]), "changed arc order")
            tag = ("first", "second")[group]
            result[j][tag] = np.median(.5*(data[k]+data[i]), axis=0)
            result[j][tag+"_size"] = np.median(data[k]-data[i], axis=0)
    if columns:
        ix = np.array([r["index"] for r in columns])
        y = gap(data, ix)
        for h in zoom.groups(np.array([r["frame"]*2+r["ring"] for r in columns])):
            row = columns[h[0]]
            tag = ("gap", "gap2")[row["ring"]]
            result[row["frame"]][tag] = np.median(y[h], axis=0)
    for kind in ("panel", "rail"):
        if kind not in sites:
            continue
        a, d = sites[kind], residuals[kind]
        for h in zoom.groups(a["j"][::2]):
            if len(h) < 3:
                continue
            col = h*2
            lower, upper = d[col+1], d[col]
            j = a["j"][col[0]]
            result[j][kind] = np.median(lower-upper, axis=0)
            result[j][kind+"_mid"] = np.median(.5*(lower+upper), axis=0)
    return result


def linear(g, c, metres, block, sites, columns):
    def model(step):
        candidate = adjusted(c, metres, block, step)
        return {kind:residual(g, candidate, d) for kind, d in sites.items()}
    base = model(np.zeros(4))
    tests = [model(t) for t in .1*np.eye(4)]
    # Differentiate each pixel before taking a per-material median.
    data = {k:np.column_stack([a]+[10.*(a-x[k]) for x in tests]) for k, a in base.items()}
    return aggregate(sites, data, columns)


def worst(y, fraction=.05):
    n = max(1, int(np.ceil(len(y)*fraction)))
    return np.argpartition(abs(y), -n)[-n:]


def safe_step(objective, bounds, checks):
    """Bound the average of each material's worst 5%, including pixels entering the tail after a step."""
    from scipy.optimize import minimize
    groups = []
    for values in checks.values():
        if not len(values):
            continue
        base = values[:, 0].astype(float)
        derivative = 10.*(values[:, 1:].astype(float)-base[:, None])
        groups.append((base, derivative, np.mean(abs(base[worst(base)]))))
    require(len(groups), "missing off-target controls")

    def constraints(d, jac=False):
        out = []
        for y, D, threshold in groups:
            trial = y+D@d
            ix = worst(trial)
            if jac:
                out.append(-np.mean(np.sign(trial[ix, None])*D[ix], axis=0))
            else:
                out.append(threshold-np.mean(abs(trial[ix])))
        return np.array(out)

    fit = minimize(lambda d:np.sum(objective(d)**2), np.zeros(4), method="SLSQP",
                   bounds=list(zip(-bounds, bounds)), options=dict(ftol=1.e-8, maxiter=100),
                   constraints=dict(type="ineq", fun=constraints, jac=lambda d:constraints(d, True)))
    require(fit.success and np.min(constraints(fit.x)) >= -1.e-6, "infeasible guarded camera")
    return fit.x


def propose(groups, plan, *, height_only=False, checks=None):
    """Joint local alternative for each shot and one shared response across shots. Never pool image columns as votes."""
    from scipy.optimize import least_squares
    blocks, weights = [], []
    for frames in groups:
        data = []
        for row in frames.values():
            if "gap" not in row:
                continue
            if height_only:
                data.append(row["gap"])
            else:
                # Fit independent material locations/heights. The differences are derived checks.
                data.extend(v for k, v in row.items() if k not in ("gap", "gap2"))
        if not data:
            continue
        blocks.extend(data)
        weights.extend([1./len(data)]*len(data))
    require(len(blocks), "no matched camera observations")
    z = np.asarray(blocks)
    scale0 = np.asarray(plan["scale"], float)
    limit = np.asarray(plan["limit"], float)
    if height_only:
        m = abs(z[:, 1]) > .2
        require(m.any(), "unobservable elevation")
        h = np.median(z[m, 0]/z[m, 1])
        return np.array([np.clip(h, -limit[0], limit[0]), 0., 0., 0.])

    def objective(d):
        r = z[:, 0]-z[:, 1:]@d
        # Pseudo-Huber loss in image units, with a quadratic prior on calibration changes.
        return np.r_[r*np.sqrt(2.*np.asarray(weights)/(np.hypot(1., r/2.)+1.)), .5*d/scale0]
    if checks is not None:
        return safe_step(objective, limit, checks)
    return least_squares(objective, np.zeros(4), x_scale=scale0, bounds=(-limit, limit)).x


MODES = ("control", "height", "pooled", "joint", "guarded")


def fit_cameras(tables, plan):
    valid = {name:t for name, t in tables.items() if sum("gap" in x for x in t.values()) >= plan["min_frames"]}
    shared = propose(list(valid.values()), plan)
    updates = {}
    for name in tables:
        row = {k:np.zeros(4) for k in MODES}
        row["pooled"] = shared
        if name in valid:
            row["height"] = propose([tables[name]], plan, height_only=True)
            row["joint"] = propose([tables[name]], plan)
        updates[name] = row
    return updates


def recheck(g, cameras, sites, columns):
    """Reproject each physical curve on the original columns. Keep both edges of each matched wall station."""
    values = {}
    for k, s in sites.items():
        values[k] = np.column_stack([residual(g, c, s, refine=(k == "ice")) for c in cameras])
    # A grazing column may miss a curve under a finite change. Compare common support, reporting losses.
    ice = sites["ice"]
    valid = np.isfinite(values["ice"]).all(1)
    paired = ice["paired"] & (ice["group"] < 2)
    key = (ice["j"]*3+ice["group"])*2048+ice["obs"][:, 0]
    valid &= ~np.isin(key, key[~valid & paired])
    values["ice"][~valid] = np.nan
    reduced = {**sites, "ice":{k:a[valid] for k, a in ice.items()}}
    index = np.cumsum(valid)-1
    kept = [dict(r, index=index[r["index"]]) for r in columns if valid[r["index"]].all()]
    return aggregate(reduced, {**values, "ice":values["ice"][valid]}, kept), values


def check_ends(g, c, metres, info, spec, ends, short, cameras, radius):
    all_rows = ends["cuts"]
    j = all_rows[:, 0].astype(int)
    require(np.array_equal(c.pts[j], ends["pts"]), "changed tip clock")
    cuts = all_rows[all_rows[:, 8] == 3]
    counts = dict(info, exposures=len(np.unique(j)), total=len(j), off=int(sum(all_rows[:, 8] == 1)),
                  blocked=int(sum(all_rows[:, 8] == 2)), sampled=len(cuts))
    if not len(cuts):
        return counts, [], []
    req = (cuts, ends["profiles"])
    data = image.closure(*req, ends["fits"], short["raw"], short["grid"])
    flank = image.apparent(*req, short["raw"], short["grid"])
    rings = arc.paths(g, spec)[0][0, :2]
    trial = scale.resized(g, rings, metres, radius)
    unit = scale.resized(g, rings, metres, (1., 1.))
    j, h, sign, cx, cy, a, b, shear = cuts[:, :8].T
    tests = np.c_[j, rings[h.astype(int)], np.zeros(len(j)), sign]
    compare = dict(source=(g, c), resized=(trial, cameras[0]), unit=(unit, cameras[0]))
    compare.update({k:(g, m) for k, m in zip(MODES, cameras)})
    x = {k:factors.tips_xy(model, cam, tests)[1] for k, (model, cam) in compare.items()}
    seen = {}
    records, pairs = [], []
    for i, (frame, edge, side) in enumerate(cuts[:, :3].astype(int)):
        row = dict(info, frame=frame, pts=int(c.pts[frame]), edge=edge, side=side, apparent=int(flank[i]))
        row.update({k:v[i] for k, v in data.items()})
        measured = cx[i]+side*(a[i]+data["horizontal"][i])
        row["x"] = measured if flank[i] else None
        row["x_cap"] = cx[i]+side*(a[i]+data["outward"][i]) if not row["status"] else None
        row["unit_px"] = side*(x["unit"][i]-x["control"][i])
        for k, u in x.items():
            if k == "unit":
                continue
            if flank[i]:
                row[k] = side*(measured-u[i])
            if not row["status"]:
                row["cap_"+k] = side*(row["x_cap"]-u[i])
        records.append(row)
        seen[(frame, edge, side)] = row
    for (frame, h, side), r in seen.items():
        other = seen.get((frame, h, -side))
        if side < 0 or not other:
            continue
        for mode, prefix in (("apparent", ""), ("cap", "cap_")):
            if r["x"+("_cap" if prefix else "")] is None or other["x"+("_cap" if prefix else "")] is None:
                continue
            p = dict(info, frame=frame, pts=r["pts"], edge=h, reader=mode)
            for key in ("source", "resized", *MODES):
                p[key] = r[prefix+key]+other[prefix+key]
            p["centre"] = .5*(r[prefix+"control"]-other[prefix+"control"])
            p["equivalent_cm"] = p["control"]/(r["unit_px"]+other["unit_px"])
            pairs.append(p)
    for key in ("cap", "apparent"):
        counts[key] = int(sum(data["status"] == 0) if key == "cap" else flank.sum())
        counts[key+"_pairs"] = sum(p["reader"] == key for p in pairs)
    return counts, records, pairs


def clock(v, g, block, cameras):
    c = cameras[0]
    ids = np.repeat(np.arange(len(c.pts)), 2)[:-1]
    times = np.sort(np.r_[c.time, (c.time[1:]+c.time[:-1])*.5])
    row = dict(name=v.name, pg=v.pg, mount=v.mount)
    row.update({key:int(block[key]) for key in ("rows", "added", "frames", "middle")})
    for key, camera in zip(MODES, cameras):
        q = camera.project(g.core, ids, block["xyz"][ids], times=times)
        require(not q["status"].any() and np.isfinite(q["uv"]).all(), "unobserved clock probe")
        if key == "control":
            ref = q["uv"]
        d = np.linalg.norm(q["uv"]-ref, axis=1)
        row[key+"_exposure_max"] = d[::2].max()
        row[key+"_mid_max"] = d[1::2].max(initial=0.)
    return row


def broad_check(v, g, c, cameras, identity, settings):
    """Check other parts of the shot on the earlier direct image rereads and original non-ice rows."""
    _, _, a, s = next(house.packets(v, g, c))
    native = identity.parent/"depth"/"native"/(v.name+".npz")
    data = corner.replay_points(v, g, c, a, s, arrays(native), settings)
    result = {}
    if data is not None:
        j, xyz, _, normal, y, uv, groups = data
        values = []
        for candidate in cameras:
            q = candidate.project(g.core, j, xyz)
            require(not q["status"].any(), "lost depth controls")
            values.append(y-np.sum(normal*(q["uv"]-uv), axis=1))
        for name, idx in groups.items():
            result["native_"+name] = np.column_stack(values)[idx].astype("f")
    layer = np.array([g.paths[k]["layer"] != "ice" for k in g.keys])
    ix = np.flatnonzero(layer[a["path"]])
    code = np.array([g.paths[k]["kind"] for k in g.keys])[a["path"][ix]]
    checks = []
    for start in range(0, len(ix), house.ROW_BATCH):
        t = ix[start:start+house.ROW_BATCH]
        frame = a["frame"][t]
        _, n, _, xyz, status = material.geometry(g, c, a["path"][t], s[t], frame)
        require(not status.any(), "lost source wall")
        vals = []
        for candidate in cameras:
            q = candidate.project(g.core, frame, xyz)
            require(not q["status"].any(), "lost wall reading")
            delta = a["uv"][t]-q["uv"]
            vals.append(np.where(a["fixed"][t], np.linalg.norm(delta, axis=1), np.sum(delta*n, axis=1)))
        checks.append(np.column_stack(vals).astype("f"))
    if checks:
        z = np.vstack(checks)
        for name, kind in (("source_rail", 7), ("source_print", 8)):
            result[name] = z[code == kind]
    return result


def station_lookup(sites, values):
    result = defaultdict(dict)
    for key in ("rail", "panel"):
        if key not in sites:
            continue
        s = sites[key]
        for i in range(0, len(s["j"]), 2):
            t = s["j"][i]
            address = (int(s["path"][i]), float(s["station"][i]))
            result[(t, key)][address] = (s["uv"][i, 0], values[key][i+1]-values[key][i])
    return result


def opposite_columns(site, metres, values):
    """Physical four-station keys on the other house. A co-visible frame may lack a common stripe column."""
    out = defaultdict(list)
    for ix in arm_indices(site, 1)[1]:
        if not np.isfinite(values[ix]).all():
            continue
        j = site["j"][ix[0]]
        out[j].append(dict(ring=1, frame=j, station=site["xyz"][ix, :2]*metres, x=site["obs"][ix[0], 0],
                           y=site["uv"][ix, 1].mean(), residual=values[ix].mean(0)))
    return out


def rail_tilt(sites, values):
    """Estimate independent upper and lower inclinations on well-separated vertical station pairs."""
    result = {}
    if "rail" not in sites:
        return result
    s = sites["rail"]
    for ix in zoom.groups(s["j"][::2]):
        if len(ix) < 5:
            continue
        j = s["j"][2*ix[0]]
        pair = 2*ix[:, None]+[0, 1]
        x = s["uv"][pair, 0]
        d = values["rail"][pair, 0]
        dx = x[:, None]-x
        keep = (dx >= 500.).all(2)
        if keep.sum() < 3:
            continue
        slopes = np.median((d[:, None]-d)[keep]/dx[keep], axis=0)
        result[j] = dict(stations=len(ix), baselines=keep.sum(), top=slopes[0], bottom=slopes[1])
    return result


def inclination_table(info, c, sites, values, table, tilt):
    ice = sites["ice"]
    for j, s in tilt.items():
        if "relative" not in table[j]:
            continue
        valid = (ice["j"] == j) & ice["paired"] & np.isfinite(values["ice"][:, 0])
        x = [np.median(ice["obs"][valid & (ice["group"] == k), 0]) for k in (0, 1)]
        pred = (x[0]-x[1])*.5*(s["top"]+s["bottom"])
        observed = table[j]["relative"][0]
        yield dict(info, frame=j, pts=int(c.pts[j]), **s, first_x=x[0], second_x=x[1],
                   observed=observed, predicted=pred, remaining=observed-pred)


def compare_other(row, a, b, u, v, dx, limits):
    """Lock the first pair of exposures, independently match the opposite house inside that pair."""
    one = [dict(q, fx=u["fx"]) for q in a["opposite"].get(u["frame"], [])]
    two = [dict(q, fx=v["fx"]) for q in b["opposite"].get(v["frame"], [])]
    matches = compatible(one, two, limits)
    row["other_columns"] = 0
    if not matches:
        return
    require(len(matches) == 1, "mixed opposite-house frames")
    row["other_columns"] = len(matches[0])
    other = np.median([one[i]["residual"]-two[j]["residual"] for _,i,j,_ in matches[0]], axis=0)
    # Compute frame medians on each material's own matched columns.
    for key, d in (("matched_first", dx[0]), ("matched_second", other), ("matched_line", dx[1]),
                   ("between_houses", dx[0]-other), ("line_to_second", dx[1]-other)):
        row.update({key+"_"+m:t for m,t in zip(MODES, d)})
    for ix, (side, series) in enumerate((("left", one), ("right", two))):
        row[side+"_opposite"] = " ".join(str(int(series[t[ix+1]]["x"])) for t in matches[0])
    # Deduct only the x-dependent component measured on both rails. No ice point enters either slope.
    s, t = a.get("tilt", {}).get(u["frame"]), b.get("tilt", {}).get(v["frame"])
    if s and t:
        x1 = np.median([one[i]["x"] for _,i,_,_ in matches[0]])
        x2 = np.median([two[j]["x"] for _,_,j,_ in matches[0]])
        for edge in ("top", "bottom"):
            row[edge+"_slope_delta"] = s[edge]-t[edge]
            row[edge+"_effect"] = (row["left_x"]-x1)*s[edge]-(row["right_x"]-x2)*t[edge]
        row["remaining"] = row["between_houses_control"]-.5*(row["top_effect"]+row["bottom_effect"])


def matched_tables(data, plan):
    from itertools import combinations
    rows, support = [], []
    for left, right in combinations(sorted(data), 2):
        a, b = data[left], data[right]
        for ring in (0, 1):
            one, two = [[r for r in d["cols"] if r["ring"] == ring] for d in (a, b)]
            for mode, limits in plan["matches"].items():
                matches = compatible(one, two, limits)
                names = dict(left=left, right=right, target=ring, policy=mode)
                support.append(dict(names, left_columns=len(one), right_columns=len(two), pairs=len(matches)))
                for pairs in matches:
                    _, i, j, _ = zip(*pairs)
                    u, v = one[i[0]], two[j[0]]
                    h, k = u["frame"], v["frame"]
                    row = dict(names, left_pts=u["pts"], right_pts=v["pts"], n=len(pairs),
                               distance=max(t[3] for t in pairs), x_px=max(abs(one[t]["x"]-two[w]["x"]) for t,w in zip(i,j)),
                               fx_ratio=u["fx"]/v["fx"], left_raw=np.median([one[t]["difference"] for t in i]),
                               right_raw=np.median([two[t]["difference"] for t in j]))
                    row["raw_delta"] = np.median([one[t]["difference"]-two[w]["difference"] for t,w in zip(i,j)])
                    for side, cols, indices in (("left", one, i), ("right", two, j)):
                        row[side+"_columns"] = " ".join(str(int(cols[t]["x"])) for t in indices)
                    def values(d, points, index):
                        return gap(d["values"]["ice"], np.array([points[t]["index"] for t in index]))
                    dy = values(a, one, i)-values(b, two, j)
                    mask = np.isfinite(dy).all(1)
                    row["common"] = mask.sum()
                    if mask.any():
                        row.update(zip(MODES, np.median(dy[mask], axis=0)))
                        if ring == 0:
                            ia = np.array([one[t]["index"] for t in i])[mask]
                            ib = np.array([two[t]["index"] for t in j])[mask]
                            row["left_x"] = np.median([one[t]["x"] for t in np.asarray(i)[mask]])
                            row["right_x"] = np.median([two[t]["x"] for t in np.asarray(j)[mask]])
                            d = a["values"]["ice"][ia]-b["values"]["ice"][ib]
                            dx = (np.median(d[:, :4].mean(1), axis=0), np.median(d[:, 4], axis=0))
                            compare_other(row, a, b, u, v, dx, limits)
                    for label in ("first", "second", "line", "first_size", "second_size"):
                        p, q = a["table"].get(h, {}), b["table"].get(k, {})
                        if label in p and label in q:
                            row[label] = p[label][0]-q[label][0]
                    for key in ("panel", "rail"):
                        p, q = a["wall"].get((h, key), {}), b["wall"].get((k, key), {})
                        common = sorted(t for t in p.keys() & q.keys() if abs(p[t][0]-q[t][0]) <= limits["x_px"])
                        row[key+"_stations"] = len(common)
                        if common:
                            difference = np.median([p[t][1]-q[t][1] for t in common], axis=0)
                            row.update({key+"_"+m:x for m, x in zip(MODES, difference)})
                    rows.append(row)
    return rows, support


def evidence(v, spec, records, parent, out):
    name = v.name+".npz"
    ends = image.capture_ends(v, spec, parent, out/"ends"/name)
    idx = np.array([j for j, r in records.items() if int(r["first"]) or (int(r["second"]) and int(r["stripe"]))], int)
    if len(idx):
        image.capture_wall(v, idx, out/"walls"/name)
    else:
        require(not (out/"walls"/name).exists(), "unexpected wall extraction")
    short = image.tight_profiles(v, out/"ends"/name, out/"walls"/name, out/"tight"/name)
    return ends, short


def inputs(v, plan, spec, parent, out, records, risks):
    name = v.name
    active = v.mount == plan["mount"]
    b = camera_block(v, spec, parent.parent/"identity", parent, out, risks[name], active)
    if not records:
        return dict(block=b, design={})
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    ends, short = evidence(v, spec, records, parent, out)
    sites = collect(g, c, spec, parent, out, name)
    columns = chord_rows(g, c, v.w["metres"], sites["ice"], records)
    require(len({r["frame"] for r in columns if not r["ring"]}) == sum(bool(r["same_columns"]) for r in records.values()),
            "inconsistent ice pairs")
    design = linear(g, c, v.w["metres"], b, sites, columns) if active else {}
    return dict(block=b, design=design, cols=columns, sites=sites, ends=ends, short=short)


def score_view(v, bundle, parent, settings, plan, spec, radius, steps):
    info = dict(name=v.name, pg=v.pg, mount=v.mount)
    g, c, metres = field(v.w), v.camera(), v.w["metres"]
    g.core.motion_projection_threads = 1
    active = v.mount == plan["mount"]
    b = bundle["block"]
    identity = parent.parent/"identity"
    if active and np.any(steps["joint"]):
        probes = [adjusted(c, metres, b, d) for d in np.vstack((np.zeros(4), .1*np.eye(4)))]
        tests = broad_check(v, g, c, probes, identity, settings)
        steps["guarded"] = propose([bundle["design"]], plan, checks=tests)
    cameras = [adjusted(c, metres, b, steps[k]) for k in MODES]
    summary = clock(v, g, b, cameras)
    summary["profile_frames"] = sum("gap" in row for row in bundle["design"].values())
    for key in MODES[1:]:
        summary.update({key+"_"+p:d for p, d in zip(PARAMS, steps[key])})
    checks = broad_check(v, g, c, cameras, identity, settings) if active else {}
    results = dict(clock=summary, metrics=checks, info=info)
    if "sites" not in bundle:
        return results
    sites, cols = bundle["sites"], bundle["cols"]
    counts, tips, diameters = check_ends(g, c, metres, info, spec, bundle["ends"], bundle["short"], cameras, radius)
    table, values = recheck(g, cameras, sites, cols)
    summary["lost"] = np.isnan(values["ice"][:, 0]).sum()
    exposures = []
    for j, labels in sorted(table.items()):
        row = dict(info, frame=j, pts=int(c.pts[j]))
        if "first" in labels and "second" in labels:
            labels["relative"] = labels["first"]-labels["second"]
        for label, y in labels.items():
            row.update({label+"_"+mode:val for mode, val in zip(MODES, y)})
        exposures.append(row)
    ice = sites["ice"]
    for u, label in enumerate(("first_edge", "second_edge", "stripe")):
        valid = (ice["group"] == u) & np.isfinite(values["ice"]).all(1)
        checks[label] = values["ice"][valid]
    for tag in ("panel", "rail"):
        if tag in sites:
            checks[tag+"_edges"] = values[tag]
    for label in ("gap", "gap2", "relative", "first", "second", "first_size", "second_size", "panel", "rail", "line"):
        checks[label] = np.array([z[label] for z in table.values() if label in z]).reshape(-1, len(MODES))
    for edge in (0, 1):
        checks["cap_"+str(edge)] = np.array([[a["cap_"+k] for k in MODES] for a in tips
                                              if not a["status"] and a["edge"] == edge]).reshape(-1, len(MODES))
    tilt = rail_tilt(sites, values)
    results.update(counts=counts, tips=tips, diameters=diameters, exposures=exposures,
                   inclination=list(inclination_table(info, c, sites, values, table, tilt)))
    if active:
        results.update(data=dict(table=table, cols=cols, values=values, tilt=tilt, wall=station_lookup(sites, values),
                                 opposite=opposite_columns(ice, metres, values["ice"])))
    return results


def reference(views, settings, spec, parent, out, records, plan):
    """Use only archived broadcast resection and direct measurements, without refitting the clip."""
    from ..review.ptz_inputs import Camera
    mount = plan["mount"]
    reference_name = settings["mounts"][mount][0]
    v = next(t for t in views if t.name == reference_name)
    g = field(v.w)
    for name, group in records.items():
        first = next(iter(group.values()))
        if first["pg"] != "broadcast" or first["mount"] != mount or not any(r["same_columns"] for r in group.values()):
            continue
        src = parent.parent/"corners"/"result"/(name+".npz")
        if not src.exists():
            src = parent.parent/"edge_motion"/"broadcast"/src.name
        raw = arrays(parent/"broadcast"/src.name)
        a = arrays(src)
        require(np.array_equal(a["rig"], v.camera().rig) and digest(src) == str(raw["camera"]),
                "different broadcast resection")
        t = (a["pts"]-a["pts"][0])*(settings["tb"][0]/settings["tb"][1])
        dt = t[1]-t[0]
        c = Camera(a["pts"], a["rig"], a["ctrl"], t, -2*dt, dt)
        sites = collect(g, c, spec, parent, out, name, True)
        cols = chord_rows(g, c, v.w["metres"], sites["ice"], group)
        table, values = recheck(g, [c]*len(MODES), sites, cols)
        yield name, dict(table=table, values=values, wall={}, cols=cols,
                         opposite=opposite_columns(sites["ice"], v.w["metres"], values["ice"]))


def summarise(results, plan):
    groups = {"all":results}
    for field_name in ("pg", "mount"):
        for value in sorted({r["info"][field_name] for r in results}):
            groups[value] = [r for r in results if r["info"][field_name] == value]
    groups["profiled"] = [r for r in results if r["clock"]["profile_frames"] >= plan["min_frames"]]
    groups.update({r["info"]["name"]:[r] for r in results if r["info"]["mount"] == plan["mount"]})
    for label, selected in groups.items():
        keys = sorted(set().union(*(r["metrics"] for r in selected)))
        for key in keys:
            data = np.vstack([r["metrics"][key] for r in selected if key in r["metrics"]])
            if not len(data):
                continue
            require(np.isfinite(data).all(), "unaccounted missing observation")
            row = dict(group=label, target=key, n=len(data))
            for mode, vals in zip(MODES, data.T):
                row[mode+"_signed"] = np.median(vals)
                row[mode+"_p95"] = np.percentile(abs(vals), 95)
                row[mode+"_tail"] = np.mean(abs(vals[worst(vals)]))
            yield row


def execute(views, root, settings, plan, parent, out, workers):
    spec = read(root/"ptz_arc_scale.json")
    depth_settings = read(root/"ptz_ice_depth.json")
    upstream = read(parent/"summary.json")
    records = defaultdict(dict)
    for r in corners.read_rows(parent/"exposures.csv"):
        records[r["name"]][int(r["frame"])] = r
    risks = risks_by_shot(parent.parent/"identity")

    def prepare(v):
        return inputs(v, plan, spec, parent, out, records.get(v.name), risks)

    with ThreadPoolExecutor(workers) as pool:
        bundles = dict(zip([v.name for v in views], pool.map(prepare, views)))
    design = {v.name:bundles[v.name]["design"] for v in views if v.mount == plan["mount"]}
    updates = fit_cameras(design, plan)
    print("conditioned", len(views), len(design), flush=True)

    def audit(v):
        step = updates.get(v.name, {k:np.zeros(4) for k in MODES})
        return score_view(v, bundles[v.name], parent, depth_settings, plan, spec, upstream["radius_cm"], step)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(audit, views))
    tables = {key:[row for result in results for row in result.get(key, [])]
              for key in ("exposures", "tips", "diameters", "inclination")}
    tables["coverage"] = [r["counts"] for r in results if "counts" in r]
    tables["clock"] = [r["clock"] for r in results]
    targets = {r["info"]["name"]:r["data"] for r in results if "data" in r and r["data"]["cols"]}
    targets.update(reference(views, settings, spec, parent, out, records, plan))
    tables["matches"], tables["support"] = matched_tables(targets, plan)
    tables["metrics"] = list(summarise(results, plan))
    totals = {key:sum(r[key] for r in tables["clock"]) for key in ("rows", "added", "frames", "middle")}
    for key, label in zip(totals, ("original", "measured", "frames", "middle")):
        require(totals[key] == upstream["totals"][label], "incomplete calibration input")
    totals.update({key:sum(r.get(key, 0) for r in tables["coverage"])
                   for key in ("exposures", "sampled", "cap", "apparent", "cap_pairs", "apparent_pairs")})
    totals.update(shots=len(views), programmes=len({v.pg for v in views}), lost=sum(r.get("lost", 0) for r in tables["clock"]))
    paths = []
    for name, rows in tables.items():
        path = out/(name+".csv")
        csv_file(path, rows)
        paths.append(path)
    for name in bundles:
        paths.extend(p for k in ("conditioned", "ends", "walls", "tight") if (p:=out/k/(name+".npz")).exists())
    return dict(totals=totals, hashes={p.relative_to(out).as_posix():digest(p) for p in paths})


def run(args):
    views, identity, _, inputs_key, _ = material.context(args)
    material.confirmed(identity, inputs_key)
    cv2.setNumThreads(1)
    root = args.spec.resolve().parent
    source = root/"ptz_convergence.json"
    plan = read(source)
    require(plan["schema"] == "rinkspace.ptz-convergence/1" and plan["mount"] in {v.mount for v in views}
            and plan["min_frames"] > 0 and len(plan["scale"]) == len(plan["limit"]) == len(PARAMS)
            and min(plan["scale"]+plan["limit"]) > 0, "invalid calibration experiment")
    parent = identity.parent/"arc_scale"
    expected, settings, _ = scale.inputs_for(views, identity, root, root/"ptz_arc_scale.json")
    prior = read(parent/"summary.json")
    require(prior["key"] == expected and all(digest(parent/k) == h for k,h in prior["hashes"].items()),
            "changed paired-arc observations")
    out = (identity.parent/"convergence").resolve()
    require(out.parent == identity.parent and out.name == "convergence", "bad output folder")
    for folder in ("conditioned", "ends", "walls", "tight"):
        (out/folder).mkdir(exist_ok=True, parents=True)
    key = dict(previous=digest(parent/"summary.json"), config=digest(source), fit=digest(Path(__file__)),
               review=digest(Path(image.__file__)), geometry=digest(Path(factors.__file__)),
               profiles=digest(Path(image.rails.__file__)), normals={v.name:digest(house.normal_file(v)) for v in views},
               depth=digest(root/"ptz_ice_depth.json"), reread=digest(Path(corner.__file__)),
               controls=digest(Path(house.__file__)), local=digest(Path(local.__file__)),
               native={v.name:digest(identity.parent/"depth"/"native"/(v.name+".npz"))
                       for v in views if v.mount == plan["mount"]})
    receipt = out/"summary.json"
    if receipt.exists():
        meta = read(receipt)
        require(meta["key"] == key and all(digest(out/k) == h for k,h in meta["hashes"].items()),
                "changed calibration experiment")
        print("verified convergence", meta["totals"], flush=True)
        return 0
    result = execute(views, root, settings, plan, parent, out, args.workers)
    save_json(receipt, dict(key=key, **result))
    print("convergence", result["totals"], flush=True)
    return 0
