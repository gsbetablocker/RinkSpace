"""Paired native measurements of a blue rail and the print below it, at identical sensor columns."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from . import ptz_house_edges as edges
from .ptz_audit import save_json
from .ptz_inputs import digest, frames, read, require
from .ptz_report import csv_file
from ..session import ptz_rig_balance as rig

MODES = ("working", "adaptive", "scaled", "cluster")


def paired_edges(plane, boxes, x, top, print_y):
    """Find two rising blue edges separated by a falling edge, using three columns and no fitted offsets."""
    d = print_y-top
    if boxes is None or d < 14. or x < 6 or x > plane.shape[1]-7:
        return "visibility", None
    lo, hi = int(np.floor(top-.65*d))-4, int(np.ceil(print_y+.65*d))+5
    if lo < 0 or hi > len(plane):
        return "clip", None
    if edges.footprint(np.array([[x, (lo+hi)/2]]), np.array([6., (hi-lo)/2]), boxes)[0]:
        return "mask", None
    profiles = plane[lo:hi, x+np.array([-4, 0, 4])].T.astype(float)
    grad = gaussian_filter1d(profiles, 1.35, order=1, axis=1)
    y = lo+np.arange(1, hi-lo-1)

    def peak(signed, start, stop):
        center = signed[:, 1:-1]
        valid = ((y >= start) & (y <= stop) & (center >= signed[:, :-2]) &
                 (center > signed[:, 2:]) & (center >= 1.4))
        index = np.argmax(np.where(valid, center, -1.), axis=1)+1
        a, b, c = signed[np.arange(3)[:,None], index[:,None]+np.array([-1, 0, 1])].T
        z = lo+index+.5*(c-a)/np.maximum(2*b-a-c, 1.e-6)
        good = valid.any(axis=1)
        if not good[1]:
            return None
        aligned = good & (abs(z-z[1]) <= 1.5)
        if aligned.sum() < 2:
            return None
        return float(np.median(z[aligned]))

    upper = peak(grad, top-.6*d, top+.45*d)
    lower = peak(grad, print_y-.45*d, print_y+.6*d)
    if upper is None or lower is None or lower-upper < 8.:
        return "rising", None
    joint = peak(-grad, upper+3., lower-3.)
    if joint is None:
        return "falling", None
    return "ok", (upper, joint, lower)


def at_column(g, c, key, initial, j, x, metres, offset=None):
    """Re-eliminate the station on each 3D edge independently at the fixed native x."""
    t = initial.copy()
    for _ in range(5):
        xyz, tangent = g.at(key, t)
        if offset is not None:
            origin, span, endpoints = offset
            scale = 1./(metres*1000.)
            slope_mm = (endpoints[1]-endpoints[0])/span
            xyz = xyz.copy()
            tangent = tangent.copy()
            xyz[:,2] += scale*(endpoints[0]+(t-origin)*slope_mm)
            tangent[:,2] += scale*slope_mm
        p = c.project(g.core, j, xyz, jac=True)
        response = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
        safe = (p["status"] == 0) & (abs(response[:,0]) > 1.e-5)
        dx = x-p["uv"][:,0]
        valid = safe & (abs(dx) < .001)
        if g.paths[key]["kind"] == 8:
            valid &= (t >= 0.) & (t <= 1.)
        if valid.all():
            break
        t += np.divide(dx, response[:,0], out=np.zeros(len(t)), where=safe & ~valid)
    slope = np.divide(response[:,1], response[:,0], out=np.zeros(len(t)), where=safe)
    dz = (p["jacobian_xyz"][:,1,2]-slope*p["jacobian_xyz"][:,0,2])/(metres*1000.)
    return p["uv"][:,1], dz, valid


def measure(v, out, instance, stations, mount):
    g, c, _, _ = rig.base.panel.setup(v, out)
    g.core.motion_projection_threads = 1
    top = [k for k,p in g.paths.items() if p["label"] == instance and k.endswith(".top_edge")]
    if not top:
        return []
    require(len(top) == 1, "ambiguous panel top")
    panel = top[0]
    rail, = [k for k,p in g.paths.items() if p["label"] == "board.top"]
    p = g.paths[panel]
    u = np.asarray(stations, float)
    j = np.repeat(np.arange(len(c.pts)), u.size)
    s = np.tile(u.ravel(), len(c.pts))
    a = np.interp(s, p["knots"], np.asarray(p["vertices"])[:,0])
    raw = c.project(g.core, j, g.exact(panel, s))
    x, y = raw["uv"].T
    take = ((raw["status"] == 0) & (x >= 6.) & (x < 1913.) & (y > 14.) & (y < 1076.))
    if not take.any():
        return []
    slot = np.flatnonzero(take) % u.size
    j, s, a, x = j[take], s[take], a[take], np.rint(x[take]).astype(int)
    cams = [c]
    for m in MODES[1:]:
        root = out.parent/"focal_transfer" if m == "adaptive" else out
        cams.append(rig.source.restore(root/"solution"/m/(v.name+".npz"), SimpleNamespace(v=v, c=c))
                    if v.mount == mount else c)
    data = []
    for cam in cams:
        upper, _, ok = at_column(g, cam, rail, a, j, x, v.w["metres"])
        lower, dz, valid = at_column(g, cam, panel, s, j, x, v.w["metres"])
        data.append((upper, lower, dz, ok & valid & (dz < -.01)))
    masks = edges.mask_data(v)
    result = []
    used = np.unique(j)
    for first,last in edges.intervals(np.isin(np.arange(len(c.pts)), used)):
        for i,planes,gate in frames(v.w, c.pts[first:last]):
            k = first+i
            if k not in used:
                continue
            boxes = edges.occlusions(v, c, masks, k, gate)
            blue = cv2.resize(planes[1], (1920, 1080))
            for n in np.flatnonzero(j == k):
                tag = dict(name=v.name, pg=v.pg, mount=v.mount, frame=k, pts=int(c.pts[k]),
                           side=int(slot[n]//u.shape[1]), station=s[n], x=x[n])
                if not all(r[3][n] for r in data):
                    result.append(dict(tag, reason="projection"))
                    continue
                reason, point = paired_edges(blue, boxes, x[n], data[0][0][n], data[0][1][n])
                row = dict(tag, reason=reason)
                if point:
                    high, mid, low = point
                    row.update(upper=high, joint=mid, lower=low)
                    for mode,(upper, lower, dz, _) in zip(MODES, data):
                        gap = (low-high)-(lower[n]-upper[n])
                        row.update({mode+"_upper":high-upper[n], mode+"_lower":low-lower[n],
                                    mode+"_gap":gap, mode+"_mm":-gap/dz[n]})
                result.append(row)
    require(len(result) == len(j), "incomplete gap replay")
    return result


def relative_profile(valid, mode):
    """Robust height-equivalent gap in millimetres, giving each visible shot the same total weight."""
    count = Counter(r["name"] for r in valid)
    w = np.sqrt([1./count[r["name"]] for r in valid])
    u = np.array([r["station"] for r in valid])
    y = np.array([r[mode+"_mm"] for r in valid])
    a = np.c_[1.-u, u]
    require(np.linalg.matrix_rank(a) == 2 and np.isfinite(y).all(), "insufficient gap support")

    def residual(p):
        error = y-a@p
        return w*error/np.sqrt(np.hypot(1., error/4.)+1.)
    fit = least_squares(residual, [0., 0.])
    require(fit.success, "gap solve failed")
    return fit.x


def replay_height(v, out, cfg, rows, values):
    """Try two assignments of the relative change, using full 3D and the original row clock."""
    if not rows:
        return
    g, c, _, _ = rig.base.panel.setup(v, out)
    g.core.motion_projection_threads = 1
    if v.mount == cfg.mount:
        c = rig.source.restore(out.parent/"focal_transfer"/"solution"/"adaptive"/(v.name+".npz"),
                               SimpleNamespace(v=v, c=c))
    panel, = [k for k,p in g.paths.items() if p["label"] == cfg.instance and k.endswith(".top_edge")]
    rail, = [k for k,p in g.paths.items() if p["label"] == "board.top"]
    p = g.paths[panel]
    # Test an affine height profile only on the inspected straight line in the unrolled coordinates.
    vertices = np.asarray(p["vertices"])[:,0]
    require(len(vertices) == 2 and abs(vertices[1]-vertices[0]) > 1.e-5, "missing linear board station")
    s = np.array([r["station"] for r in rows])
    a = np.interp(s, p["knots"], vertices)
    j = np.array([r["frame"] for r in rows])
    x = np.array([r["x"] for r in rows])
    metres = v.w["metres"]
    hi, _, ok = at_column(g, c, rail, a, j, x, metres, (vertices[0], vertices[1]-vertices[0], values))
    low, _, valid = at_column(g, c, panel, s, j, x, metres, (0., 1., -values))
    require((ok & valid).all(), "lost paired columns")
    for r, new_top, new_bottom in zip(rows, hi, low):
        r["rail_trial"] = r["upper"]-new_top
        r["panel_trial"] = r["lower"]-new_bottom
        r["rail_gap"] = r["adaptive_lower"]-r["rail_trial"]
        r["panel_gap"] = r["panel_trial"]-r["adaptive_upper"]


def paired(rows, last):
    """Each side requires two direct source columns at this exact PTS."""
    groups = defaultdict(lambda: [[], []])
    for r in rows:
        if r["side"] in (0, last):
            groups[r["name"], r["pts"]][int(r["side"] == last)].append(r)
    for (name, pts), (left,right) in sorted(groups.items()):
        if min(len(left), len(right)) < 2:
            continue
        sample = left[0]
        require(len({r["frame"] for r in left+right}) == 1, "reused clock")
        keys = [m+"_"+kind for m in MODES for kind in ("gap", "mm")]
        line = dict(name=name, pts=pts, frame=sample["frame"], mount=sample["mount"],
                    left=len(left), right=len(right))
        for key in [*keys, "rail_gap", "panel_gap"]:
            line[key] = np.median([r[key] for r in left])-np.median([r[key] for r in right])
        yield line


def section_scores(rows):
    for name in ["all", *sorted({r["name"] for r in rows})]:
        group = rows if name == "all" else [r for r in rows if r["name"] == name]
        for side in [-1, *sorted({r["side"] for r in group})]:
            part = group if side == -1 else [r for r in group if r["side"] == side]
            info = dict(name=name, side=side, n=len(part), frames=len({(r["name"],r["pts"]) for r in part}))
            for key in ["adaptive_upper", "adaptive_lower", "adaptive_gap", "adaptive_mm",
                        "rail_trial", "panel_trial", "rail_gap", "panel_gap"]:
                data = np.array([r[key] for r in part])
                info[key+"_signed"] = np.median(data)
                info[key+"_p95"] = np.percentile(abs(data), 95)
            yield info


def execute(views, root, out, cfg, workers):
    instance = read(root/"ptz_panel_shape.json")["instance"]
    mount = read(root/"ptz_panel_depth.json")["mount"]
    stations = np.asarray(cfg["sections"], float)
    require(stations.ndim == 2 and min(stations.shape) >= 2 and np.all(np.diff(stations.ravel()) > 0.)
            and stations.min() > 0. and stations.max() < 1., "invalid sections")
    settings = SimpleNamespace(instance=instance, mount=mount)
    with ThreadPoolExecutor(workers) as pool:
        result = list(pool.map(lambda v:measure(v, out, instance, stations, mount), views))
        all_rows = [r for part in result for r in part]
        groups = [[r for r in part if r["reason"] == "ok"] for part in result]
        direct = [r for part in groups for r in part]
        fits = {k:relative_profile(direct, k) for k in MODES}
        list(pool.map(lambda v,rs:replay_height(v, out, settings, rs, fits["adaptive"]), views, groups))
    both = list(paired(direct, len(stations)-1))
    scores = list(section_scores(direct))
    samples = out/"sections.npz"
    # Include rejections with their original PTS and sample location. Never count these as direct evidence.
    columns = {k:np.array([r.get(k, np.nan) for r in all_rows]) for k in direct[0]}
    rig.base.house.save(samples, **columns)
    paths = [samples, out/"paired.csv", out/"sections_summary.csv"]
    csv_file(paths[1], both)
    csv_file(paths[2], scores)
    report = dict(instance=instance, registered=False, reference_mount=mount, shots=len(views),
                  visible=sorted({r["name"] for r in direct}), observed=len({r["pg"] for r in direct}),
                  counts=dict(Counter(r["reason"] for r in all_rows)), pairs=len(both),
                  positive=sum(int(r["adaptive_gap"] > 0.) for r in both),
                  endpoints_mm={m:q.tolist() for m,q in fits.items()})
    return report, paths


def run(args):
    rig.run(args)
    root = args.spec.resolve().parent
    views, ref = rig.base.motion.local.view_pool(args)
    out = (ref/"opening_joint"/"separation").resolve()/"rig_balance"
    spec = root/"ptz_rig_balance.json"
    cfg = read(spec)
    require(cfg["schema"] == "rinkspace.ptz-rig-balance/1", "wrong gap version")
    receipt = out/"gap.json"
    stamp = dict(parent=digest(out/"summary.json"), spec=digest(spec), review=digest(Path(__file__)))
    if receipt.exists():
        report = read(receipt)
        require(report["key"] == stamp and all(digest(out/k) == h for k,h in report["hashes"].items()),
                "changed paired gap evidence")
    else:
        report, files = execute(views, root, out, cfg, args.workers)
        save_json(receipt, dict(key=stamp, hashes={p.name:digest(p) for p in files}, **report))
    print("paired gap", report["counts"], report["pairs"], report["endpoints_mm"], flush=True)
    return 0
