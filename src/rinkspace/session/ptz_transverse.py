"""Separate within-row tilt, depth separation and installation evidence in the common PTZ comparison."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from . import ptz_arc_scale as arc, ptz_convergence as base, ptz_house_fit as house
from . import ptz_house_local as local, ptz_zoom_fit as zoom
from ..review import ptz_material_audit as material, ptz_transverse as image
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


EXTRA = ("roll_mrad", "readout_ms", "p1_milli", "p2_milli")
PARAMS = base.PARAMS+EXTRA


def rotate(c, d):
    """Rotate the camera basis and both camera-local vectors, preserving the entire entrance-pupil trajectory."""
    a, tau, p1, p2 = np.asarray(d)*.001
    co, si = np.cos(a), np.sin(a)
    R = np.array([[co, -si, 0.], [si, co, 0.], [0., 0., 1.]])
    rig = c.rig.copy()
    rig[:9] = (R@rig[:9].reshape(3, 3)).ravel()
    rig[12:15] = R@rig[12:15]
    rig[18:21] = R@rig[18:21]
    rig[35:38] += [p1, p2, tau]
    return replace(c, rig=rig)


def camera(c, metres, b, response, d):
    candidate = base.adjusted(c, metres, b, d[:4])
    if response is None:
        require(not np.any(d[4:]), "missing optical response")
        return candidate
    return replace(rotate(candidate, d[4:]), ctrl=candidate.ctrl+response@d[4:])


def accumulate(g, c, a, st, v, B, result):
    """Restore additional installation derivatives on the same rows used for the sealed control."""
    if not len(st):
        return
    xyz, tangent, mark = house.support(g, a, st, v.settings["house"])
    steps = np.eye(len(EXTRA))*.01
    probes = [rotate(c, d) for d in steps]
    for start in range(0, len(st), house.ROW_BATCH):
        sl = slice(start, start+house.ROW_BATCH)
        frame = a["frame"][sl]
        uv, t, jac, _, spatial = house.response(c, g, frame, xyz[sl], mark[sl], v.w["metres"])
        n = -base.depth.anchors.normalize(np.einsum("nij,nj->ni", spatial, tangent[sl]))
        fixed = a["fixed"][sl]
        n[fixed] = [1., 0.]
        ix = np.r_[np.arange(len(t)), np.flatnonzero(fixed)]
        n = np.vstack([n, np.tile([0., 1.], (fixed.sum(), 1))])
        y = np.sum(n*(a["uv"][sl]-uv)[ix], axis=1)
        w = a["weight"][sl][ix]
        w = w*w/np.hypot(1., y*w/2.)*np.where(mark[sl][ix], 1., 2.)
        ptz = house.local_design(c, t[ix], np.einsum("ni,nij->nj", n, jac[ix]), B)
        cols = []
        for probe in probes:
            q = probe.project(g.core, frame, xyz[sl])
            require(not q["status"].any(), "lost row in camera perturbation")
            cols.append(np.sum(n*(q["uv"]-uv)[ix], axis=1)*100.)
        result += ptz.T@(np.column_stack(cols)*w[:, None])


def response_for(v, spec, parent, out, risks, block):
    name = v.name+".npz"
    dest = out/"response"/name
    key = dict(parent=digest(parent/"summary.json"), camera=v.camera_sha,
               code=local.source_key(response_for, accumulate, rotate, material.alter, material.revised,
                                     arc.decisions, arc.fresh_packet, house.response, house.local_design),
               parameters=EXTRA)
    if not dest.exists():
        identity, previous = parent.parent/"identity", parent.parent/"arc_scale"
        c, g = v.camera(), field(v.w)
        g.core.motion_projection_threads = 1
        K, b, _ = material.control_system(v)
        B = house.basis(c, v.settings["step_seconds"])
        cross = np.zeros((B.shape[1], len(EXTRA)))
        choices = arc.decisions(v, identity, risks)
        total, added = 0, 0

        def revise(sign, gf, a, st):
            nonlocal K, b
            if len(st):
                rows = house.normal_rows(c, gf, a, st, B, v.settings, v.w["metres"])
                K, b = material.alter(K, b, sign, rows)

        for batch, gf, a, st in material.packets(v, g, c):
            total += len(st)
            if batch in choices:
                ii, update, station, _ = material.revised(a, st, c, choices[batch])
                revise(-1., gf, base.depth.subset(a, ii), st[ii])
                revise(1., gf, update, station)
                accumulate(gf, c, update, station, v, B, cross)
                keep = np.ones(len(st), bool)
                keep[ii] = False
                a, st = base.depth.subset(a, keep), st[keep]
            accumulate(gf, c, a, st, v, B, cross)
        if (previous/"native"/name).exists():
            a, st = arc.fresh_packet(g, spec, arrays(previous/"rays"/name), arrays(previous/"native"/name))
            added = len(st)
            revise(1., g, a, st)
            accumulate(g, c, a, st, v, B, cross)
        sol = B@splu(K.tocsc()).solve(-np.c_[b, cross])
        require(np.isfinite(sol).all() and total == int(block["rows"]) and added == int(block["added"])
                and np.allclose(c.ctrl+sol[:, 0].reshape(c.ctrl.shape), block["ctrl"], atol=1.e-9, rtol=0.),
                "different baseline PTZ or observation set")
        house.save(dest, **key, response=sol[:, 1:].reshape(*c.ctrl.shape, len(EXTRA)), pts=c.pts)
    data = arrays(dest)
    require(all(np.array_equal(data[k], val) for k, val in key.items())
            and np.array_equal(block["pts"], data["pts"]), "invalid optical response")
    return data["response"]


MODES = ("control", "band_roll", "wall_roll", "pose", "timed", "no_upright", "joint", "guarded")


def line_features(sites, values, capture, table, columns, fit=False):
    """Slopes on exactly the part of the screen reached by both the line and paired rails."""
    ice = sites["ice"]
    b = np.flatnonzero(ice["group"] == 2)
    require(np.array_equal(ice["obs"][b], capture["obs"]), "changed ice observations")
    band = image.band_flanks(capture["raw"], capture["safe"])
    x, y = capture["obs"].T
    offset = band["shift"]+np.rint(y)-y
    delta = np.zeros(len(ice["j"]))
    delta[b] = np.where(band["valid"], offset, np.nan)
    d = values["ice"][b]
    # The offset is an alternative observation of the same pixels, constant in the Jacobian.
    unit = np.ones(d.shape[1])
    if fit:
        unit[1:] = 0.
    measured = d+offset[:, None]*unit
    ends = .5*band["width"][:, None]*unit
    rail = sites.get("rail")
    pairs = {}
    if rail is not None:
        pairs = {rail["j"][2*t[0]]:2*t for t in zoom.groups(rail["j"][::2])}
    notes = defaultdict(dict)
    for z in zoom.groups(capture["stripe_j"]):
        j = capture["stripe_j"][z[0]]
        m = z[band["valid"][z] & np.isfinite(d[z]).all(1)]
        note = notes[j]
        note.update(readings=len(z), verified=len(m))
        if len(m) < 8:
            continue
        note.update(check_dy=np.median(offset[m]), width=np.median(band["width"][m]))
        local = image.slope(x[m], measured[m], 500.)
        if local is None:
            continue
        table[j]["line_slope"] = 1000.*local
        if j not in pairs:
            continue
        t = pairs[j]
        u = rail["uv"][t, 0]
        distances = abs(u[:, None]-x[m])
        common = distances.min(1) <= 24.
        if common.sum() < 5:
            continue
        line = m[distances[common].argmin(1)]
        t = t[common]
        require(len(np.unique(line)) == len(line), "reused line sample")
        targets = dict(band=measured[line], original=d[line], upper=measured[line]-ends[line],
                       lower=measured[line]+ends[line], wall=.5*(values["rail"][t]+values["rail"][t+1]))
        slopes = {k:image.slope(x[line] if k != "wall" else u[common], a, 500.) for k,a in targets.items()}
        if any(v is None for v in slopes.values()):
            continue
        note.update(paired=len(t), span=np.ptp(x[line]), max_dx=distances[common].min(1).max())
        for key, val in slopes.items():
            table[j][key+"_slope"] = 1000.*val
        table[j]["slope_difference"] = 1000.*(slopes["band"]-slopes["wall"])
    if columns:
        ii = np.array([t["index"] for t in columns if t["ring"] == 0], int).reshape(-1, 5)
        d = base.gap(values["ice"], ii)
        for ids in zoom.groups(ice["j"][ii[:, 0]]):
            stripe = ii[ids, -1]
            ok = np.isfinite(d[ids]).all(1) & np.isfinite(delta[stripe])
            ids, stripe = ids[ok], stripe[ok]
            if len(ids) < 4 or np.ptp(ice["obs"][stripe, 0]) < 64.:
                continue
            j = ice["j"][stripe[0]]
            notes[j]["checked_columns"] = len(ids)
            table[j]["gap_repeat"] = np.median(d[ids]+delta[stripe, None]*unit, axis=0)
            table[j]["gap_reference"] = np.median(d[ids], axis=0)
    return notes, offset[band["valid"]]


def vertical_features(sites, values, capture, table, fit=False):
    """Check edge inclination as an x displacement over its own measured height."""
    v, d = sites["upright"], values["upright"]
    result = []
    if not len(d):
        return result
    alternate = np.column_stack([image.vertical_midpoint(capture, v, w) for w in (8, 11)])
    groups = defaultdict(list)
    for t in zoom.groups(v["index"]//17):
        y = v["uv"][t, 1]
        slope = image.slope(y, d[t], 40.)
        if slope is None:
            continue
        j, pid = v["j"][t[0]], v["path"][t[0]]
        span = np.ptp(y)
        groups[j].append(slope*span)
        if fit:
            continue
        row = dict(frame=j, path=pid, n=len(t), x=np.median(v["uv"][t, 0]), span=span,
                   dx=np.median(d[t, 0]), side=int(capture["sides"][v["index"][t[0]], 2]))
        row.update(zip(MODES, 1000.*slope))
        u = t[np.isfinite(alternate[t]).all(1)]
        row["verified"] = len(u)
        if len(u) >= 9 and np.ptp(v["uv"][u, 1]) >= 70:
            compare = image.slope(v["uv"][u, 1], d[u, :1]+np.c_[np.zeros(len(u)), alternate[u]], 40.)
            if compare is not None:
                row.update(zip(("common", "narrow", "wide"), 1000.*compare))
        result.append(row)
    for j, angles in groups.items():
        table[j]["upright_span"] = np.median(angles, axis=0)
    return result


def design(g, probes, sites, capture, columns):
    values = {}
    for k, s in sites.items():
        y = np.column_stack([base.residual(g, c, s) for c in probes])
        y[:, 1:] = (y[:, 1:]-y[:, :1])*10.
        values[k] = y
    tab = base.aggregate(sites, values, columns)
    line_features(sites, values, capture, tab, columns, True)
    vertical_features(sites, values, capture, tab, True)
    return tab


def objective_rows(table):
    """Equal exposure weight, with one residual per independent span or location. Do not double count rereads."""
    blocks = []
    for row in table.values():
        keys = ["first", "second", "first_size", "second_size", "panel", "panel_mid", "rail", "rail_mid",
                "band_slope", "wall_slope", "upright_span"]
        # At the same x express the line through its displacement relative to the first ring.
        keys.append("gap_repeat" if "gap_repeat" in row else "gap" if "gap" in row else "line")
        values = [row[k] for k in keys if k in row]
        if values:
            blocks.append(np.array(values))
    z = np.vstack(blocks)
    weight = np.concatenate([np.full(len(b), 1./(len(blocks)*len(b))) for b in blocks])
    return z[:, 0], z[:, 1:], weight


def bound_tail(loss, grad, checks, bounds):
    """Use the local profile of the worst 5% of each material, recalculating tail membership on every step."""
    groups = []
    for a in checks.values():
        if len(a):
            y = a[:, 0].astype(float)
            D = 10.*(a[:, 1:].astype(float)-y[:, None])
            groups.append((y, D, np.mean(abs(y[base.worst(y)]))))
    require(len(groups), "no full-shot controls")

    def constraint(d, jac=False):
        parts = []
        for y, D, ref in groups:
            p = y+D@d
            t = base.worst(p)
            parts.append(-np.mean(np.sign(p[t, None])*D[t], axis=0) if jac else ref-np.mean(abs(p[t])))
        return np.array(parts)

    result = minimize(loss, np.zeros(len(PARAMS)), jac=grad, method="SLSQP", bounds=bounds,
                      constraints=dict(type="ineq", fun=constraint, jac=lambda d:constraint(d, True)),
                      options=dict(maxiter=150, ftol=1.e-8))
    require(result.success and np.min(constraint(result.x)) >= -1.e-6, "failed constrained PTZ profile")
    return result.x


def propose(c, table, plan, checks=None):
    params = {k:np.zeros(len(PARAMS)) for k in MODES}
    scale, limit = np.asarray(plan["scale"]), np.asarray(plan["limit"])
    # Keep the magnitude of readout within the source cadence, preserving a longer inherited setting if present.
    cadence = max(np.median(np.diff(c.time))*1000., abs(c.rig[37]*1000.))
    bounds = np.c_[-limit, limit]
    bounds[5] = [max(-limit[5], -cadence-1000.*c.rig[37]), min(limit[5], cadence-1000.*c.rig[37])]
    for tag in ("band", "wall"):
        rows = [a[tag+"_slope"] for a in table.values() if tag+"_slope" in a]
        if len(rows) >= plan["min_overlap"]:
            z = np.asarray(rows)
            require((abs(z[:, 5]) > .5).all(), "unsupported roll derivative")
            params[tag+"_roll"][4] = np.clip(np.median(-z[:, 0]/z[:, 5]), *bounds[4])
    def profile(subset):
        y, D, w = objective_rows(subset)
        def loss(d):
            return 8.*np.sum(w*(np.hypot(1., (y+D@d)/2.)-1.))+.16*np.sum((d/scale)**2)
        def grad(d):
            r = y+D@d
            return 2.*D.T@(w*r/np.hypot(1., r/2.))+.32*d/(scale**2)
        return loss, grad

    loss, grad = profile(table)
    for name, size in (("pose", 5), ("timed", 6), ("no_upright", 8), ("joint", 8)):
        f, jac = loss, grad
        if name == "no_upright":
            # Only disable the additional vertical-span diagnostic. Keep the original PTZ rows.
            f, jac = profile({j:{k:v for k,v in row.items() if k != "upright_span"} for j,row in table.items()
                              if row.keys()-{"upright_span"}})
        limits = bounds.copy()
        limits[size:] = 0.
        fit = minimize(f, params[name], method="L-BFGS-B", jac=jac, bounds=limits,
                       options=dict(ftol=1.e-11, maxiter=300))
        require(fit.success, "failed camera trial "+name)
        params[name] = fit.x
    if checks is not None:
        params["guarded"] = bound_tail(loss, grad, checks, bounds)
    return params


def revisits(c, g, sites, capture, values):
    """Revisit the same band interval under a different pan. Interpolate only between adjacent verified cuts."""
    ice = sites["ice"]
    t = np.flatnonzero(ice["group"] == 2)
    data = image.band_flanks(capture["raw"], capture["safe"])
    y = capture["obs"][:, 1]
    e = values["ice"][t]+(np.rint(y)+data["shift"]-y)[:, None]
    live = data["valid"] & np.isfinite(e).all(1)
    x = capture["obs"][:, 0]
    station = ice["station"][t]
    fx = c.pose(g.core, c.time)["fx"]
    portions = {}
    for ii in zoom.groups(capture["stripe_j"]):
        ix = ii[live[ii]]
        if len(ix) < 8 or np.ptp(x[ix]) < 500.:
            continue
        j = capture["stripe_j"][ix[0]]
        portions[j] = ix[np.argsort(station[ix])]
    options = []
    for j, i in portions.items():
        for k, h in portions.items():
            if k <= j or max(fx[j], fx[k]) > 1.05*min(fx[j], fx[k]):
                continue
            pos = np.searchsorted(station[h], station[i])
            valid = (pos > 0) & (pos < len(h))
            if valid.sum() < 8:
                continue
            a = i[valid]
            u, v = h[pos[valid]-1], h[pos[valid]]
            adjacent = (abs(x[v]-x[u]) <= 32.) & (station[v] > station[u])
            a, u, v = a[adjacent], u[adjacent], v[adjacent]
            if len(a) < 8 or np.ptp(x[a]) < 500.:
                continue
            alpha = (station[a]-station[u])/(station[v]-station[u])
            x1 = x[u]+alpha*(x[v]-x[u])
            shift = np.median(x1-x[a])
            if abs(shift) < 250. or np.ptp(x1) < 500.:
                continue
            options.append((-len(a), -abs(shift), j, k, a, u, v, alpha, x1))
    seen = set()
    for _, _, j, k, a, u, v, alpha, x1 in sorted(options, key=lambda r:r[:4]):
        if j in seen or k in seen:
            continue
        y1 = e[u]+alpha[:, None]*(e[v]-e[u])
        first = image.slope(x[a], e[a], 450.)
        second = image.slope(x1, y1, 450.)
        if first is None or second is None:
            continue
        seen.update((j, k))
        row = dict(start=int(c.pts[j]), end=int(c.pts[k]), n=len(a), shift=np.median(x1-x[a]),
                   fx_ratio=fx[k]/fx[j], span=np.ptp(x[a]), first_slope=1000.*first[0],
                   second_slope=1000.*second[0])
        row.update(zip(MODES, np.median(y1-e[a], axis=0)))
        row.update({"slope_"+m:t*1000. for m,t in zip(MODES, second-first)})
        yield row


def same_station(g, cameras, sites, capture, short, values, table):
    """Compare panel and board heights on the same uprights. Keep fractions on common support."""
    loc = capture["loc"]
    if not len(loc):
        return [], []
    a = capture["readings"]
    readings = {p:np.stack([image.colour_edges(short, h, p) for h in range(2)], axis=1)
                for p in (.4, .49, .6)}
    r = readings[.49]
    valid = (r[:, :, 3] == 1).all(1)
    # A colour strip wider than the edge itself must not include a second printed region.
    valid &= (r[:, :, 1] < np.maximum(12., .112*(loc[:, 6]-loc[:, 3]))[:, None]).all(1)
    overlap = valid & (a[:, :, 0] == 0).all(1)
    common = valid & (readings[.4][:, :, 3] == 1).all(1) & (readings[.6][:, :, 3] == 1).all(1)
    j = loc[:, 0].astype(int)
    require(np.array_equal(j, sites["panel"]["j"][::2]), "unmatched panel location")
    rails = []
    for h, pid in enumerate(image.rails.rails(g)):
        uv, slope = loc[:, 2+3*h:4+3*h], loc[:, 4+3*h]
        obs = uv.copy()
        obs[:, 1] += r[:, h, 0]
        s = dict(j=j, xyz=g.at(g.keys[pid], loc[:, 1])[0], normal=np.c_[-slope, np.ones(len(loc))], obs=obs)
        rails.append(np.column_stack([base.residual(g, c, s) for c in cameras]))
    panel = values["panel"][1::2]-values["panel"][::2]
    rail = rails[1]-rails[0]
    change = r[:, :, 0]-a[:, :, 1]*image.rails.SIGNS
    tests = np.column_stack([rail[:, 0]+np.diff(q[:, :, 0]-r[:, :, 0], axis=1).ravel()
                             for q in readings.values()])
    result = []
    path = sites["panel"]["path"][::2]
    for ix in zoom.groups(j*len(g.keys)+path):
        frame = j[ix[0]]
        use = ix[valid[ix]]
        both = ix[common[ix]]
        row = dict(frame=frame, path=path[ix[0]], samples=len(ix), accepted=len(use), common=len(both),
                   masked=(~short["usable"][ix].all(1)).sum(), previous=overlap[ix].sum())
        if len(use) >= 3:
            row.update(s=np.median(loc[use, 1]), x=np.median(loc[use, 2]), blue=np.median(r[use, 0, 1]),
                       yellow=np.median(r[use, 1, 1]), top=np.median(rails[0][use, 0]),
                       bottom=np.median(rails[1][use, 0]))
            for key, z in (("panel", panel[use]), ("local", rail[use]), ("difference", rail[use]-panel[use])):
                row.update({key+"_"+m:y for m,y in zip(MODES, np.median(z, axis=0))})
            ph = np.diff(sites["panel"]["uv"][:, 1].reshape(-1, 2), axis=1).ravel()[use]
            rh = loc[use, 6]-loc[use, 3]
            require((ph > 0.).all() and (rh > 0.).all(), "nonpositive projected height")
            row["relative_scale_px"] = np.median(rail[use, 0]-rh/ph*panel[use, 0])
            if "rail" in table[frame]:
                row["whole"] = table[frame]["rail"][0]
                row["global_conflict"] = int(row["whole"]*row["panel_control"] < 0.)
                row["local_conflict"] = int(row["local_control"]*row["panel_control"] < 0.)
            if len(both) >= 3:
                row.update(zip(("p40", "p49", "p60"), np.median(tests[both], axis=0)))
                row["common_panel"] = np.median(panel[both, 0])
                signs = np.sign(row["common_panel"]*np.array([row[p] for p in ("p40", "p49", "p60")]))
                row["direction"] = ("opposed" if (signs < 0).all() else
                                    "aligned" if (signs > 0).all() else "threshold_sensitive")
            else:
                row["direction"] = "insufficient"
            # Take a second height from the original wide scan on exactly the shared locations.
            alt = ix[overlap[ix]]
            if len(alt) >= 3:
                row["wide"] = np.median(rail[alt, 0]-np.diff(change[alt], axis=1).ravel())
                row["short"] = np.median(rail[alt, 0])
        result.append(row)
    return result, abs(change[overlap]).ravel()


def paired_points(c, sites, values, capture, pairs):
    """Preserve the previously matched columns and the clocks of the two programmes."""
    ice = sites["ice"]
    index = {}
    for ring in (0, 1):
        _, ix = base.arm_indices(ice, ring)
        for u in ix:
            index[ring, int(c.pts[ice["j"][u[0]]]), int(ice["obs"][u[0], 0])] = u
    mask = np.flatnonzero(ice["group"] == 2)
    line = {(int(c.pts[ice["j"][u]]), int(ice["obs"][u, 0])):(u, i) for i,u in enumerate(mask)}
    f = image.band_flanks(capture["raw"], capture["safe"])
    y = capture["obs"][:, 1]
    shift = np.rint(y)+f["shift"]-y
    out = {}
    for key, side, r in pairs:
        pts = int(r[side+"_pts"])
        x1, x2 = [[int(t) for t in r[side+"_"+label].split()] for label in ("columns", "opposite")]
        a = np.array([index[0, pts, x] for x in x1])
        b = np.array([index[1, pts, x] for x in x2])
        u, i = np.array([line[pts, x] for x in x1]).T
        d = values["ice"]
        out[key] = dict(first=d[a].mean(1), second=d[b].mean(1), stripe=d[u],
                        offset=shift[i], live=f["valid"][i])
    return out


def compare_pairs(pairs, records):
    for key, r in enumerate(pairs):
        a, b = [records[r[side]][key] for side in ("left", "right")]
        first, second = a["first"]-b["first"], a["second"]-b["second"]
        line = a["stripe"]-b["stripe"]
        m = np.isfinite(line).all(1) & np.isfinite(first).all(1)
        h = np.isfinite(second).all(1)
        active = m & a["live"] & b["live"]
        row = {k:r[k] for k in ("policy", "left", "right", "left_pts", "right_pts")}
        row.update(first_n=m.sum(), second_n=h.sum(), checked=active.sum())
        if m.sum() >= 2 and h.sum() >= 2:
            diff = np.median(first[m], axis=0)-np.median(second[h], axis=0)
            for label, score in (("relative", diff), ("gap", np.median((line-first)[m], axis=0))):
                row.update({label+"_"+k:v for k,v in zip(MODES, score)})
            if m.all() and h.all():
                require(abs(diff[0]-float(r["between_houses_control"])) < .001, "changed matched control")
        if active.sum() >= 2:
            y = (line-first)[active]
            row["old_same"] = np.median(y[:, 0])
            row["repeat_same"] = np.median(y[:, 0]+(a["offset"]-b["offset"])[active])
        yield row


def trajectory(info, g, b, cameras, params):
    # All clock probes use the same physical point as the previous stage, including the in-shot midpoints.
    c = cameras[0]
    times = np.sort(np.r_[c.time, (c.time[:-1]+c.time[1:])*.5])
    j = np.repeat(np.arange(len(c.pts)), 2)[:-1]
    row = dict(info)
    row.update({k:int(b[k]) for k in ("rows", "added", "frames", "middle")})
    for mode, camera0 in zip(MODES, cameras):
        require(np.array_equal(camera0.pts, b["pts"]), "changed native timestamps")
        p = camera0.project(g.core, j, b["xyz"][j], times=times)
        require(not p["status"].any() and np.isfinite(p["uv"]).all(), "lost clock probe")
        if mode == "control":
            control = p["uv"]
            continue
        d = np.linalg.norm(p["uv"]-control, axis=1)
        row[mode+"_max"] = d[::2].max()
        row[mode+"_mid"] = d[1::2].max(initial=0.)
        row.update({mode+"_"+k:t for k,t in zip(PARAMS, params[mode])})
    return row


def audit(v, records, pairs, baseline, root, plan, mount, risks, parent, out):
    info = dict(name=v.name, pg=v.pg, mount=v.mount)
    c, g = v.camera(), field(v.w)
    g.core.motion_projection_threads = 1
    previous, identity = parent.parent/"arc_scale", parent.parent/"identity"
    spec = read(root/"ptz_arc_scale.json")
    settings = read(root/"ptz_ice_depth.json")
    active = v.mount == mount
    n = v.name+".npz"
    b = arrays(parent/"conditioned"/n)
    response = response_for(v, spec, parent, out, risks, b) if active else None
    def model(d):
        return camera(c, v.w["metres"], b, response, d)
    eligible = active and int(baseline["profile_frames"]) >= plan["min_overlap"]
    params = {k:np.zeros(len(PARAMS)) for k in MODES}
    if records:
        sites = base.collect(g, c, spec, previous, parent, v.name)
        columns = base.chord_rows(g, c, v.w["metres"], sites["ice"], records)
        capture = image.acquire(v, g, c, sites, parent, out)
        short = image.near_scan(v, c, capture, parent, out)
        sites["upright"] = image.vertical_sites(g, c, capture)
    if eligible:
        require(records, "missing comparison rays")
        probes = [model(t) for t in np.vstack((np.zeros(len(PARAMS)), .1*np.eye(len(PARAMS))))]
        features = design(g, probes, sites, capture, columns)
        checks = base.broad_check(v, g, c, probes, identity, settings)
        params = propose(c, features, plan, checks)
    cams = [model(params[k]) for k in MODES]
    clock = trajectory(info, g, b, cams, params)
    clock["eligible"] = int(eligible)
    metrics = base.broad_check(v, g, c, cams, identity, settings) if active else {}
    result = dict(clock=clock, metrics=metrics, info=info)
    if not records:
        return result
    tab, values = base.recheck(g, cams, sites, columns)
    notes, offsets = line_features(sites, values, capture, tab, columns)
    upright = vertical_features(sites, values, capture, tab)
    heights, common = same_station(g, cams, sites, capture, short, values, tab)
    if pairs:
        result["pairs"] = paired_points(c, sites, values, capture, pairs)
    result["revisits"] = [dict(info, **row) for row in revisits(c, g, sites, capture, values)]
    result["uprights"] = [dict(info, pts=int(c.pts[r["frame"]]), material=g.keys[r["path"]], **r) for r in upright]
    result["heights"] = [dict(info, pts=int(c.pts[r["frame"]]), material=g.keys[r["path"]],
                              gap=int("gap" in tab[r["frame"]]), **r) for r in heights]
    result["offsets"] = offsets
    result["common"] = common
    result["exposures"] = []
    for j in sorted(tab.keys() | notes.keys()):
        item = tab.get(j, {})
        if "first" in item and "second" in item:
            item["relative"] = item["first"]-item["second"]
        row = dict(info, frame=j, pts=int(c.pts[j]), **notes[j])
        for label, values0 in item.items():
            row.update({label+"_"+mode:val for mode,val in zip(MODES, values0)})
        result["exposures"].append(row)
    for label in sorted(set().union(*(set(v0) for v0 in tab.values()))):
        metrics[label] = np.array([v0[label] for v0 in tab.values() if label in v0])
    metrics["vertical_dx"] = values["upright"]
    clock.update(decodes=len(capture["idx"]), cuts=len(capture["safe"]), checked=len(offsets),
                 verticals=len(upright), revisits=len(result["revisits"]), stations=len(capture["loc"]),
                 reread=len(common)//2, lost=int(np.isnan(values["ice"][:, 0]).sum()))
    return result


def summaries(results, mount):
    groups = {"all":results, "profiled":[s for s in results if s["clock"]["eligible"]]}
    for field_name in ("pg", "mount"):
        for value in sorted({r["info"][field_name] for r in results}):
            groups[value] = [r for r in results if r["info"][field_name] == value]
    groups.update({r["info"]["name"]:[r] for r in results if r["info"]["mount"] == mount})
    for label, chosen in groups.items():
        for key in sorted(set().union(*(r["metrics"] for r in chosen))):
            d = np.vstack([r["metrics"][key] for r in chosen if key in r["metrics"]])
            if not len(d):
                continue
            require(np.isfinite(d).all(), "missing comparison row")
            row = dict(group=label, target=key, n=len(d))
            for mode, val in zip(MODES, d.T):
                row[mode+"_median"] = np.median(val)
                row[mode+"_p95"] = np.percentile(abs(val), 95)
                row[mode+"_tail"] = np.mean(abs(val[base.worst(val)]))
            yield row


def execute(views, root, plan, mount, parent, out, workers):
    rows = base.corners.read_rows
    source = defaultdict(dict)
    for r in rows(parent.parent/"arc_scale"/"exposures.csv"):
        source[r["name"]][int(r["frame"])] = r
    clocks = {r["name"]:r for r in rows(parent/"clock.csv")}
    pairs = [r for r in rows(parent/"matches.csv") if r.get("between_houses_control")
             and r["left"] in clocks and r["right"] in clocks]
    requests = defaultdict(list)
    for i, row in enumerate(pairs):
        for side in ("left", "right"):
            requests[row[side]].append((i, side, row))
    risks = base.risks_by_shot(parent.parent/"identity")
    def evaluate(v):
        return audit(v, source.get(v.name), requests[v.name], clocks[v.name], root, plan, mount,
                     risks[v.name], parent, out)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate, views))
    tables = {k:[row for r in results for row in r.get(k, [])]
              for k in ("exposures", "uprights", "heights", "revisits")}
    tables["clock"] = [r["clock"] for r in results]
    tables["metrics"] = list(summaries(results, mount))
    tables["pairs"] = list(compare_pairs(pairs, {r["info"]["name"]:r["pairs"] for r in results if "pairs" in r}))
    totals = {k:sum(row.get(k, 0) for row in tables["clock"]) for k in
              ("rows", "added", "frames", "middle", "eligible", "decodes", "cuts", "checked", "verticals",
               "revisits", "stations", "reread", "lost")}
    totals.update(programmes=len({v.pg for v in views}), shots=len(views))
    previous = read(parent/"summary.json")["totals"]
    require(all(totals[k] == previous[k] for k in ("rows", "added", "frames", "middle", "shots", "programmes")),
            "partial transverse coverage")
    for k in ("offsets", "common"):
        z = np.concatenate([np.asarray(r[k]) for r in results if k in r])
        if len(z):
            totals[k+"_p95"] = np.percentile(abs(z), 95)
    paths = []
    for key, table in tables.items():
        path = out/(key+".csv")
        csv_file(path, table)
        paths.append(path)
    for v in views:
        for part in ("native", "short", "response"):
            path = out/part/(v.name+".npz")
            if path.exists():
                paths.append(path)
    return dict(totals=totals, hashes={p.relative_to(out).as_posix():digest(p) for p in paths})


def run(args):
    views, identity, _, source, _ = material.context(args)
    material.confirmed(identity, source)
    cv2.setNumThreads(1)
    root = args.spec.resolve().parent
    path = root/"ptz_transverse.json"
    plan = read(path)
    require(plan["schema"] == "rinkspace.ptz-transverse/1" and plan["min_overlap"] > 0
            and len(plan["scale"]) == len(plan["limit"]) == len(PARAMS) and min(plan["scale"]+plan["limit"]) > 0,
            "bad transverse camera configuration")
    base.run(args)
    parent = identity.parent/"convergence"
    mount = read(root/"ptz_convergence.json")["mount"]
    out = (identity.parent/"transverse").resolve()
    require(out.parent == identity.parent and out.name == "transverse", "bad transverse folder")
    for folder in ("native", "short", "response"):
        (out/folder).mkdir(exist_ok=True, parents=True)
    key = dict(previous=digest(parent/"summary.json"), config=digest(path), fit=digest(Path(__file__)),
               review=digest(Path(image.__file__)), chart=list(PARAMS))
    receipt = out/"summary.json"
    if receipt.exists():
        result = read(receipt)
        require(result["key"] == key and all(digest(out/k) == val for k,val in result["hashes"].items()),
                "changed transverse evidence")
        print("verified transverse", result["totals"], flush=True)
        return 0
    result = execute(views, root, plan, mount, parent, out, args.workers)
    save_json(receipt, dict(key=key, **result))
    print("transverse", result["totals"], flush=True)
    return 0
