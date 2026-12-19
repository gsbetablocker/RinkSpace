"""Independent native support for a painted house, with position and radius separated."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_aperture as aperture, ptz_house_edges as edges
from .ptz_audit import save_json
from .ptz_geometry import field, residuals
from .ptz_inputs import digest, frames, read, require
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_house_fit as house, ptz_opening_fit as opening


# These offsets never intersect the central opening. Match both polarities
# along a sheared row, and retain signed errors for the visible sides only.
HEIGHTS = np.array([-.44, -.34, -.24, -.14, .14, .24, .34, .44])
SPAN = np.array([.39, .23, .20])
LEVELS = np.linspace(-1., 1., 145)


def rim_measure(image, boxes, curves):
    """Independent left and right transitions of the red rim and both blue edges."""
    cx, cy, a, b, k = np.asarray(curves).T[:, :, None, None, None]
    side = np.array([-1., 1.])[None, :, None, None]
    h = HEIGHTS[None, None, :, None]
    span = SPAN[:, None, None, None]*a
    start = np.sqrt(1.-h*h)*a
    x = cx+side*(start+span*LEVELS)
    y = cy+h*b+(x-cx)*k/a
    xy = np.stack((x, y), axis=-1)
    values = cv2.remap(image, xy.reshape(-1, len(LEVELS), 2).astype("f"), None,
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(x.shape).astype(float)
    valid = ((values > 100) & (values < 244)).all(-1)
    valid &= ~edges.footprint(xy.reshape(-1, 2), np.ones(2), boxes).reshape(x.shape).any(-1)
    z = gaussian_filter1d(values*np.array([1., -1., 1.])[:, None, None, None], 2., axis=-1)
    dark = np.median(z[..., :18], axis=-1, keepdims=True)
    amp = np.median(z[..., -18:], axis=-1, keepdims=True)-dark
    ratio = (z-dark)/np.maximum(amp, .1)
    delta = np.diff(ratio, axis=-1)
    valid &= (amp[..., 0] >= 6.) & (np.maximum(-delta, 0.).sum(-1) < .48)
    pos = []
    for target in (.25, .5, .75):
        up = (ratio[..., :-1] <= target) & (ratio[..., 1:] > target)
        idx = np.argmax(np.where(up, delta, -1.), axis=-1)[..., None]
        valid &= up.any(-1)
        def value(arr):
            return np.take_along_axis(arr, idx, -1)
        pos.append((LEVELS[idx]+(target-value(ratio))/np.maximum(value(delta), 1.e-6)/72.)*span)
    length = (pos[2]-pos[0])/1.349
    valid &= ((length > 0.) & (length < .51*span) & (abs(pos[1]) < .67*span))[..., 0]
    return np.stack([pos[1][..., 0]*side[..., 0], length[..., 0], amp[..., 0], valid], axis=-1)


def rim_summary(data, radius):
    """Cancel tilt using opposed sampling heights. Do not pair unmatched heights."""
    good = data[..., 3].astype(bool)
    pair = good[:, :4] & good[:, :3:-1]
    mean = .5*(data[:, :4, 0]+data[:, :3:-1, 0])
    width = .5*(data[:, :4, 1]+data[:, :3:-1, 1])
    out = np.full(6, np.nan)
    for i, ok in enumerate(pair):
        if ok.sum() >= 2 and np.ptp(mean[i, ok]) <= .05*radius:
            out[i] = np.median(mean[i, ok])
            out[2+i] = np.median(width[i, ok])
    ok = pair.all(0)
    if np.isfinite(out[:2]).all() and ok.sum() >= 2:
        out[4] = np.median(mean[:, ok].mean(0))
        out[5] = np.median(.5*(mean[1, ok]-mean[0, ok]))
    return out


def compare_native(v, dest, item, rows):
    """Compare five camera/field packages on the original, unshifted UV coordinates."""
    data, vertical, t = item
    source = arrays(v.out/"aperture"/(v.name+"_reads.npz"))
    pid = source["paths"][:2]
    use = t["use"]
    packet = opening.opening_rows(data, vertical, adjusted=False)
    ref = np.array([float(r["inner_dx"]) for r in rows])
    require(np.array_equal([int(r["pts"]) for r in rows], t["pts"]), "stale rim sample")
    arms = dict(current=None, camera=dest/"separation"/"camera", plane=dest/"separation"/"plane",
                position=dest/"control", radius=dest/"candidate")
    values = {}
    for arm, root in arms.items():
        if root is None:
            g, c = field(v.w), v.camera()
        else:
            path = root/"parameters"/(v.name+".npz")
            require(digest(path) == read(root/"fit.json")["shots"][v.name]["sha256"], "changed position replay")
            g, c = house.load_trial(v, path)
        g.core.motion_projection_threads = 1
        trace = residuals(g, packet, c, init=packet["station"], guard_ring=True)
        err = np.linalg.norm(trace["duv"], axis=1)
        seq = aperture.projected(g, c, t["frame"], pid)
        curves = np.array([[aperture.conic(tr) for tr in u] for _, u in seq])
        require(len(curves) == len(ref) and np.isfinite(err).all(), "lost exposure in position trial")
        values[arm] = curves, err
    red = ref+values["position"][0][:, 1, 0]
    scores = defaultdict(list)
    for arm, (curves, err) in values.items():
        for label, a in (("open", err), ("upper", err[::2]), ("lower", err[1::2]),
                         ("red_midpoint", abs(red-curves[:, 1, 0])),
                         ("inferred", abs(t["inferred"][use]-curves[use, 0, :1]-
                                          curves[use, 0, 2:3]*opening.SIDES).ravel()),
                         ("light_midpoint", abs(t["visible"][use].mean(1)-curves[use, 0, 0]))):
            scores[label].append(a[np.isfinite(a)])
    return {name:np.column_stack(val) for name, val in scores.items() if len(val[0])}


def summarize_native(views, comparisons):
    outputs = defaultdict(list)
    for v, result in zip(views, comparisons, strict=True):
        for metric, values in result.items():
            for label in ("all", v.name, v.pg, v.mount):
                outputs[label, metric].append(values)
    for (label, metric), batches in outputs.items():
        a = np.vstack(batches)
        row = dict(group=label, material=metric, n=len(a))
        for key, errors in zip(("current", "camera", "plane", "position", "radius"), a.T, strict=True):
            row[key+"_p50"], row[key+"_p95"] = np.percentile(errors, [50, 95])
            row[key+"_ge8"] = (errors >= 8.).sum()
        yield row


def run(views, ref, workers):
    """Use one cohort and immutable measurements for all motion and ink comparisons."""
    from csv import DictReader
    from ..session.ptz_experiment import position_trials
    dest = ref/"opening_joint"
    out = (dest/"separation").resolve()
    require(out.parent == dest and workers > 0, "invalid position output")
    source = read(dest/"support.json")
    require(source["result"] == digest(dest/"summary.json") and
            source["table"] == digest(dest/"support.csv"), "different support review")
    with (dest/"support.csv").open(encoding="utf-8-sig", newline="") as stream:
        support = list(DictReader(stream))
    key = dict(parent=digest(dest/"support.json"), code=digest(Path(__file__)))
    index = out/"inputs.json"
    if index.exists():
        require(read(index) == key, "changed separation inputs")
    evidence = position_trials(views, ref, workers)
    variants = (dest/"candidate", dest/"control", out/"camera", out/"plane")
    pinned = {}
    for folder in variants:
        doc = read(folder/"summary.json")
        require(doc["held_out"] == 0 and doc["shots"] == len(views) and
                all(digest(folder/h) == sha for h, sha in doc["hashes"].items()),
                "changed position ledger")
        pinned[folder.name] = digest(folder/"summary.json")
    if (out/"summary.json").exists():
        summary = read(out/"summary.json")
        require(index.exists() and digest(index) == summary["inputs"] and summary["trials"] == pinned
                and all(digest(out/k) == sha for k, sha in summary["hashes"].items()),
                "changed position report")
        return 0
    save_json(index, key)
    by_shot = defaultdict(dict)
    for r in support:
        by_shot[r["programme"], r["shot"]][int(r["frame"])] = int(r["candidate_ge8"])
    active = [v for v in views if v.name in evidence]
    require(sum(map(len, by_shot.values())) == source["frames"], "duplicate position exposures")
    with ThreadPoolExecutor(workers) as pool:
        def native(v):
            return collect(v, dest, by_shot[v.pg, v.shot])
        rims = dict(zip(evidence, pool.map(native, active), strict=True))
        def derive(v):
            vert = {r["pts"]:r for r in evidence[v.name][1]}
            return differential(v, dest, rims[v.name], vert)
        relative = [r for result in pool.map(derive, active) for r in result]
        require(len(relative) == source["frames"], "lost position exposure")
        csv_file(out/"raw_rims.csv", [r for vv in rims.values() for r in vv])
        csv_file(out/"relative.csv", relative)
        comparison = transfer(relative)
        if comparison:
            csv_file(out/"transfer.csv", comparison)
        print("Native rim measurements", len(relative), flush=True)
        def evaluate(v):
            return compare_native(v, dest, evidence[v.name], rims[v.name])
        csv_file(out/"native.csv", list(summarize_native(active, pool.map(evaluate, active))))
        def probe(v):
            ink = photometry(v, dest, rims[v.name])
            marginal = marginal_shot(v, dest, ink)
            print(v.name, "light fits", len(ink), "paired rim probes", len(marginal), flush=True)
            return ink, marginal
        batches = list(pool.map(probe, active))
    ink = [r for rows, _ in batches for r in rows]
    margins = [r for _, rows in batches for r in rows]
    csv_file(out/"ink.csv", ink)
    csv_file(out/"marginal.csv", margins)
    csv_file(out/"optical.csv", list(optical_groups(ink, margins, relative)))
    products = ["position", "raw_rims", "relative", "native", "ink", "marginal", "optical"]
    if comparison:
        products.append("transfer")
    save_json(out/"summary.json", dict(inputs=digest(index), trials=pinned, held_out=0,
              hashes={k+".csv":digest(out/(k+".csv")) for k in products},
              programmes=len(set(v.pg for v in views)), exposures=doc["exposures"],
              intervals=doc["intervals"], shots=len(views), measurements=len(ink),
              radius_cm=field_radius(views[0])))
    return 0


def field_radius(v):
    label = v.settings["house"]+":center"
    path = next(p for p in field(v.w).paths.values() if p["label"] == label)
    return 100.*v.w["metres"]*path["parameters"][3]


def stable_photo(row):
    """Report sensitivity separately. Saturated gradients cannot justify a physical radius."""
    if row["status"] != "good" or not np.isfinite(float(row["inner_dx"])):
        return False
    return (max(abs(float(row["slope_"+h])) for h in ("gx", "gy")) < .459
            and all(float(row[h+"_success"]) for h in ("flat", "narrow", "wide"))
            and abs(float(row["flat_dx"])-float(row["slope_dx"])) <= .10*float(row["a"])
            and max(abs(float(row[k+"_size"])-float(row["slope_size"])) for k in ("narrow", "wide")) < .10)


def optical_groups(ink, margins, relative):
    groups = defaultdict(list)
    by_frame = {(r["name"], int(r["pts"])):r for r in margins}
    differences = {(r["name"], int(r["pts"])):r for r in relative}
    for r in ink:
        k = r["name"], int(r["pts"])
        for label in ("all", r["mount"], r["programme"], r["name"]):
            groups[label].append((r, by_frame.get(k), differences[k]))
    for label, cases in groups.items():
        row = dict(group=label, n=len(cases))
        good = [r for r, _, _ in cases if r["status"] == "good" and np.isfinite(float(r["inner_dx"]))]
        strict = [r for r in good if stable_photo(r)]
        row["photo"], row["saturated"], row["stable_photo"] = len(good), sum(
            max(abs(float(r["slope_"+h])) for h in ("gx", "gy")) >= .459 for r in good), len(strict)
        for key, data in (("photo", good), ("stable", strict)):
            ids = ["ratio_"+str(n) for n in (70, 76, 84, 90, 100)]
            ok = [r for r in data if all(float(r[h+"_ok"]) for h in ids)]
            row[key+"_all_converged"] = len(ok)
            for h in ids:
                row[key+"_"+h] = np.mean([float(r[h]) for r in ok]) if ok else None
        rel = [r for _, _, r in cases if np.isfinite(float(r["x"]))]
        row["coupled"] = len(rel)
        row["coupled_left"] = sum(float(r["x"]) < 0. for r in rel)
        row["relative_x"] = np.median([float(r["x"]) for r in rel]) if rel else None
        stable = [r for _, r, _ in cases if r and r["status"] == "stable"]
        row["full_rim"] = sum(r is not None for _, r, _ in cases)
        row["marginal"] = len(stable)
        row["marginal_left"] = sum(float(r["ref_x_center"])*float(r["a"]) < float(r["red_dx"]) for r in stable)
        row["marginal_dx"] = np.median([float(r["ref_x_center"])*float(r["a"])-float(r["red_dx"])
                                        for r in stable]) if stable else None
        for mode in ("ref", "less", "more", "trim"):
            for axis in ("x", "y"):
                key = mode+"_"+axis+"_radius"
                row[key] = np.median([float(r[key]) for r in stable]) if stable else None
        yield row


def carriers(v, trial, idx):
    """Measure displacement of other visible materials, in their own normal directions."""
    camera = v.camera()
    _, f, raw, station = next(house.packets(v, field(v.w), camera))
    names = [p["label"].partition(":")[0] for p in f.paths.values()]
    labels = np.array(names)[raw["path"]]
    relevant = np.isin(raw["frame"], idx) & (labels != v.settings["house"])
    out = defaultdict(dict)
    if not relevant.any():
        return out
    packet = {k:raw[k][relevant] for k in ("frame", "row", "path", "uv", "fixed", "keep", "station", "radius")}
    types = np.array(["ice" if s.startswith("ice.") else "panel" for s in names])[packet["path"]]
    for model, c in (("base", camera), ("control", trial)):
        trace = residuals(f, packet, c, init=station[relevant], guard_ring=True)
        for j in idx:
            for kind in ("ice", "panel"):
                use = (packet["frame"] == j) & (types == kind) & ~packet["fixed"]
                normal = trace["normal"][use]
                err = trace["err"][use]
                shift = material_offset(normal, err)
                for tag, x in zip(("dx", "dy", "info", "n"), shift):
                    out[j][model+"_"+kind+"_"+tag] = x
    return out


def material_offset(normal, err):
    valid = np.isfinite(err) & np.isfinite(normal).all(1)
    A, y = normal[valid], err[valid]
    dx = np.zeros(2)
    for _ in range(5):
        w = 1./np.hypot(1., (y-A@dx)/2.)
        H = (A.T*w)@A
        dx = np.linalg.solve(H+np.eye(2)*1.e-7, A.T@(w*y))
    info = H[0, 0]-H[0, 1]**2/max(1.e-8, H[1, 1])
    if len(y) < 6 or info < .65 or np.count_nonzero(abs(A[:, 0]) > .15) < 3:
        dx[:] = np.nan
    return *dx, info, len(y)

def frame_set(v, dest, stamps, pid):
    g, c = house.load_trial(v, dest/"control"/"parameters"/(v.name+".npz"))
    g.core.motion_projection_threads = 1
    masks = edges.mask_data(v)
    shapes = {j:np.array([aperture.conic(row) for row in curves])
              for j, curves in aperture.projected(g, c, stamps, pid)}
    require(len(shapes) == len(stamps), "missing projected house")
    for first, last in edges.intervals(np.isin(np.arange(len(c.pts)), stamps)):
        for offset, planes, gate in frames(v.w, c.pts[first:last]):
            j = first+offset
            if j not in shapes:
                continue
            boxes = edges.occlusions(v, c, masks, j, gate)
            require(boxes is not None, "unknown obstruction")
            yield j, planes[0], boxes, shapes[j], c


def collect(v, dest, use):
    t = arrays(dest/(v.name+"_cuts.npz"))
    z, _ = aperture.checked(v, v.out/"aperture")
    idx = t["frame"]
    require(np.array_equal(t["pts"], v.camera().pts[idx]), "wrong tip references")
    g, c = house.load_trial(v, dest/"control"/"parameters"/(v.name+".npz"))
    g.core.motion_projection_threads = 1
    anchor = carriers(v, c, idx)
    c0 = v.camera()
    path = z["paths"][0]
    seq = np.arange(len(c.pts))
    xyz = np.asarray(g.paths[g.keys[path]]["parameters"][:3])
    motion = c.project(g.core, seq, np.tile(xyz, (len(seq), 1)))["uv"]
    old = c0.project(g.core, seq, np.tile(xyz, (len(seq), 1)))["uv"]
    speed = np.gradient(motion[:, 0])
    measures = []
    for i, (j, image, boxes, shapes, _) in enumerate(frame_set(v, dest, idx, z["paths"])):
        require(idx[i] == j, "mixed opening samples")
        x, y, a, b, k = shapes[0]
        cuts = rim_measure(image, boxes, shapes[1:])
        item = dict(name=v.name, programme=v.pg, mount=v.mount, frame=j, pts=int(c.pts[j]),
                    failed=use[j], cx=x, cy=y, a=a, b=b, k=k, pan=speed[j], ptz=motion[j, 0]-old[j, 0],
                    paired=int(t["paired"][i]), admitted=int(t["use"][i]),
                    tip_dx=t["visible"][i].mean()-x, **anchor[j])
        for r, name in enumerate(aperture.BODY[1:]):
            values = rim_summary(cuts[r], shapes[1+r, 2])
            item.update({name+"_"+key:val for key, val in
                         zip(("left", "right", "bx_l", "bx_r", "dx", "dr"), values)})
        measures.append(item)
    require(len(measures) == len(idx), "missing native cuts")
    return measures


def fit_light(part, shape, blur, *, sweep=False):
    """Separate drift of ice brightness from directional contrast inside the disk."""
    from scipy.optimize import least_squares
    x, y, data, mask = part
    src = data[mask]
    cx, cy, rx, ry, shear = shape
    u = (x[:, None]-cx)/rx
    v = (y-cy-u*shear)/ry
    basis = np.stack([np.ones_like(v), u+0.*v, v, u*u+0.*v, u*v, v*v], -1)
    dark, light = np.percentile(src, [20, 90])
    # dx, dy, size, contrast, gain slopes, baseline polynomial
    p0 = np.r_[0., 0., 1., max(5., light-dark), 0., 0., dark, np.zeros(5)]
    upper = np.r_[.70*rx, max(ry, 5.), 1.38, 55., .46, .46, 244., 14., 14., 6., 6., 6.]
    lower = -upper
    lower[[2, 3, 6]] = [.4, 1., 105.]
    out = {}
    jobs = [("flat", False, None, 1.), ("slope", True, None, 1.)]
    if sweep:
        jobs += [("narrow", True, None, .75), ("wide", True, None, 1.25)]
        jobs += [("ratio_"+str(int(round(100*r))), True, r, s)
                 for r in (.70, .76, .84, .90, 1.) for s in (1.,)]
    for key, slope, fixed, factor in jobs:
        p = out.get("slope", out.get("flat", p0))[:12].copy()
        if fixed is not None:
            p[2] = fixed
        free = np.array([i for i in range(12) if not ((i == 2 and fixed is not None) or
                                                       (i == 4 and not slope))])
        def compute(t, jac):
            p[free] = t
            a = p[2]
            curve = cx+p[0], cy+p[1], rx*a, ry*a, shear*a
            disk, d = aperture.optics.disk(x, y, curve, factor*blur[0], factor*blur[1], jac)
            local = 1.+p[4]*u+p[5]*v
            amp = p[3]*local
            if jac:
                j = np.stack((amp*d[0], amp*d[1], amp*(rx*d[2]+ry*d[3]+shear*d[4]),
                              local*disk, p[3]*u*disk, p[3]*v*disk), axis=-1)
                return np.vstack((np.column_stack((j[mask], basis[mask]))[:, free],
                                  2.*np.eye(12)[4:6, free]))
            return np.r_[(basis@p[6:]+amp*disk)[mask]-src, 2.*p[4:6]]
        r = least_squares(lambda t:compute(t, False), np.clip(p, lower, upper)[free],
                          jac=lambda t:compute(t, True), bounds=(lower[free], upper[free]),
                          loss="soft_l1", f_scale=1.6, x_scale="jac", ftol=3.e-5, max_nfev=25)
        p[free] = r.x
        loss = np.mean(2.*1.6**2*(np.hypot(1., r.fun[:-2]/1.6)-1.))
        mad = np.median(abs(r.fun[:-2]))
        sigma = np.sqrt(np.maximum(0., np.diag(np.linalg.pinv(r.jac.T@r.jac))))*max(1., 1.48*mad)
        out[key] = np.r_[p, loss, mad, int(r.success), sigma[0], sigma[2] if fixed is None else 0.]
    return out


def rim_blur(row, by, ratio):
    """Use the rim only, without using the unknown opening diameter or its edge widths."""
    widths = []
    for k in ("inner_bx_l", "inner_bx_r"):
        width = float(row[k])
        if np.isfinite(width):
            # Propagate short-axis blur into a sheared cut at the median off-axis height.
            widths.append(np.sqrt(max(1., width**2-(.30*ratio*by)**2)))
    return np.mean(widths) if widths else np.nan


def photometry(v, dest, records):
    z, _ = aperture.checked(v, v.out/"aperture")
    t = arrays(dest/(v.name+"_cuts.npz"))
    rows = []
    names = ("dx", "dy", "size", "gain", "gx", "gy", "level", "lx", "ly", "xx", "xy", "yy",
             "loss", "mad", "success", "se_x", "se_size")
    for i, (j, image, boxes, curves, _) in enumerate(frame_set(v, dest, t["frame"], z["paths"])):
        src = records[i]
        require(int(src["frame"]) == j and int(src["pts"]) == t["pts"][i], "unmatched rim exposure")
        row = dict(src)
        row.update(status="blur", by=t["by"][i], bx=np.nan)
        rows.append(row)
        a, b = curves[0, 2:4]
        by = row["by"]
        if not np.isfinite(by):
            continue
        bx = rim_blur(row, by, a/b)
        row["bx"] = bx
        if not np.isfinite(bx) or bx < .025*a or bx > .60*a:
            continue
        part = aperture.pixels(image, boxes, curves[0])
        if part is None:
            row["status"] = "coverage"
            continue
        full = np.isfinite(float(row["inner_dx"]))
        fits = fit_light(part, curves[0], [bx, by], sweep=full)
        row["pixels"] = part[-1].sum()
        for key, val in fits.items():
            if key.startswith("ratio_"):
                row[key] = val[12]
                row[key+"_ok"] = val[14]
            else:
                row.update({key+"_"+n:x for n, x in zip(names, val, strict=True)})
        p = fits["slope"]
        good = (p[14] == 1. and p[3] > 6. and p[13] < .2*p[3] and abs(p[0]) < .68*a
                and .42 < p[2] < 1.36 and p[15] < .15*a and p[16] < .1)
        row["status"] = "good" if good else "weak"
    require(len(rows) == len(records), "missing photometry")
    return rows


def differential(v, dest, records, vertical):
    """Lift same-column opening minus red-rim displacement into the local ice-plane basis."""
    z, _ = aperture.checked(v, v.out/"aperture")
    pid = z["paths"][0]
    g, c = house.load_trial(v, dest/"control"/"parameters"/(v.name+".npz"))
    g.core.motion_projection_threads = 1
    jobs = np.array([int(r["frame"]) for r in records])
    refs = z["curves"][np.searchsorted(z["clock"], jobs)]
    base = g.exact(g.keys[pid], np.arange(64)/64.)
    # +/- 0.5 cm finite differences include row timing and perspective.
    step = .005/v.w["metres"]
    xyz = np.vstack([base+s*axis*step for axis in np.eye(3)[:2] for s in (-1., 1.)])
    q = c.project(g.core, np.repeat(jobs, len(xyz)), np.tile(xyz, (len(jobs), 1)))
    require(not q["status"].any(), "lost opening in physical offset test")
    perturbed = np.array([aperture.conic(t) for t in q["uv"].reshape(-1, 64, 2)]).reshape(-1, 2, 2, 5)
    projections = aperture.projected(g, c, jobs, z["paths"][:2])
    result = []
    for i, (record, (j, traces)) in enumerate(zip(records, projections, strict=True)):
        t = int(record["pts"])
        require(int(record["frame"]) == j and t == c.pts[j], "changed relative exposure")
        a, red = [aperture.conic(u) for u in traces]
        x = a[0]

        def at(shape):
            return shape[1]+shape[4]*(x-shape[0])/shape[2]

        dx = float(record["tip_dx"])-float(record["inner_dx"])
        dy = float(vertical[t]["relative"])+at(refs[i, 0])-at(refs[i, 1])-at(a)+at(red)
        J = np.array([[r[1, 0]-r[0, 0], at(r[1])-at(r[0])] for r in perturbed[i]]).T
        require(np.isfinite(J).all() and np.linalg.cond(J) < 100., "ill-conditioned offset axes")
        offset = np.linalg.solve(J, np.array([dx, dy]))
        result.append(dict(name=v.name, programme=v.pg, mount=v.mount, pts=t, frame=j, x=dx, y=dy,
                           gained=int(record["admitted"]), a=a[2], b=a[3], world_x=offset[0], world_y=offset[1],
                           j00=J[0, 0], j01=J[0, 1], j10=J[1, 0], j11=J[1, 1]))
    return result


def transfer(rows):
    """Compare one shared eccentricity with independent fits. Never change the registered field."""
    good = [r for r in rows if np.isfinite(r["x"])]
    if not good:
        return []
    offsets = np.array([[r["world_x"], r["world_y"]] for r in good])
    pg = np.array([r["programme"] for r in good])
    mount = np.array([r["mount"] for r in good])
    observed = np.array([[r["x"], r["y"]] for r in good])
    jac = np.array([[r[k] for k in ("j00", "j01", "j10", "j11")] for r in good]).reshape(-1, 2, 2)
    report = []
    for label in ("concentric", "pooled", *sorted(set(mount))):
        use = mount == label if label in mount else np.ones(len(pg), bool)
        centers = [np.median(offsets[use & (pg == group)], 0) for group in np.unique(pg[use])]
        shift = np.zeros(2) if label == "concentric" else np.median(centers, 0)
        for other in sorted(set(mount)):
            check = mount == other
            residual = abs(observed[check]-jac[check]@shift)
            report.append(dict(fitted=label, tested=other, n=int(check.sum()), x_cm=shift[0], y_cm=shift[1],
                               x_med=np.median(residual[:, 0]), y_med=np.median(residual[:, 1]),
                               x_p95=np.percentile(residual[:, 0], 95), y_p95=np.percentile(residual[:, 1], 95)))
    return report


# The projection of a filled disk onto either axis has a semicircular profile.
# Under Gaussian blur its 1-D marginal is independent of the spread on the other axis.
ANGLE = (np.arange(80)+.5)*(np.pi/80.)
ABSCISSA = np.cos(ANGLE)
MASS = np.sin(ANGLE)**2/40.


def marginal(x, center, radius, sigma):
    d = (x[:, None]-center-radius*ABSCISSA)/sigma
    w = np.exp(-.5*d*d)*MASS/(np.sqrt(2.*np.pi)*sigma)
    return w.sum(1), (w*d).sum(1)/sigma, ((w*d)@ABSCISSA)/sigma


def diameter(x, y, sigma):
    from scipy.optimize import least_squares
    low = np.array([-.55, .38, 100., -16., .1])
    high = np.array([.55, 1.40, 245., 16., 80.])
    def forward(p, derivative=False):
        values, dx, dr = marginal(x, p[0], p[1], sigma)
        if derivative:
            return np.column_stack([p[4]*dx, p[4]*dr, np.ones(len(x)), x, values])
        return p[2]+p[3]*x+p[4]*values-y
    initial = np.clip([0., .86, np.percentile(y, 25), 0., max(1., 1.4*np.ptp(y))], low, high)
    opt = least_squares(forward, initial, jac=lambda p:forward(p, True), bounds=(low, high),
                        x_scale="jac", loss="soft_l1", f_scale=.7, ftol=1.e-5, max_nfev=24)
    mad = np.median(abs(opt.fun))
    return np.r_[opt.x, mad, int(opt.success)]


def marginal_read(image, boxes, curve, bx, by):
    cx, cy, a, b, k = curve
    # Restrict the entire scan to the red band. No interpolation across masks or missing sides.
    xs, ys = np.linspace(-1.74, 1.74, 89), np.linspace(-1.74, 1.74, int(np.ceil(3.48*b))+1)
    x, y = np.meshgrid(xs, ys)
    xy = np.stack([cx+a*x, cy+b*y+k*x], axis=-1)
    if edges.footprint(xy.reshape(-1, 2), np.ones(2), boxes).any():
        return None
    values = cv2.remap(image, xy.astype("f"), None, cv2.INTER_LINEAR).astype(float)
    if values.min() < 105. or values.max() >= 244.:
        return None
    out = {}
    for mode, factor, extent in (("ref", 1., 1.74), ("less", .75, 1.74),
                                  ("more", 1.25, 1.74), ("trim", 1., 1.48)):
        sx = factor*bx/a
        sy = np.sqrt((factor*by)**2+(k*sx)**2+1./6.)/b
        for axis, coord, line, sigma in (
                ("x", xs, values[abs(ys) <= extent].mean(0), sx),
                ("y", ys, values[:, abs(xs) <= extent].mean(1), sy)):
            p = diameter(coord, line, sigma)
            out.update({mode+"_"+axis+"_"+name:v for name, v in
                        zip(("center", "radius", "level", "slope", "amp", "mad", "ok"), p, strict=True)})
    return out


def stable_marginals(d):
    for axis in ("x", "y"):
        for tag in ("ref", "less", "more", "trim"):
            p = tag+"_"+axis+"_"
            if not (d[p+"ok"] and .40 < d[p+"radius"] < 1.38 and abs(d[p+"center"]) < .53
                    and d[p+"amp"] > 2.5 and d[p+"mad"] < .20*d[p+"amp"]
                    and abs(d[p+"radius"]-d["ref_"+axis+"_radius"]) < .13
                    and abs(d[p+"center"]-d["ref_"+axis+"_center"]) < .10):
                return False
    return True


def marginal_shot(v, dest, records):
    z, _ = aperture.checked(v, v.out/"aperture")
    index = {int(r["frame"]):r for r in records if np.isfinite(float(r["inner_dx"]))
             and np.isfinite(float(r["bx"])) and .025 < float(r["bx"])/float(r["a"]) < .60}
    if not index:
        return []
    out = []
    for j, image, boxes, shapes, c in frame_set(v, dest, np.array(sorted(index)), z["paths"]):
        r = index[j]
        require(int(c.pts[j]) == int(r["pts"]), "unmatched marginal clock")
        dx = float(r["inner_dx"])
        bx, by = float(r["bx"]), float(r["by"])
        measurement = marginal_read(image, boxes, shapes[0], bx, by)
        row = dict(name=v.name, programme=v.pg, mount=v.mount, frame=j, pts=c.pts[j],
                   red_dx=dx, a=shapes[0, 2], b=shapes[0, 3], bx=bx, by=by, failed=r["failed"])
        if measurement is None:
            row.update(status="coverage")
        else:
            row.update(status="stable" if stable_marginals(measurement) else "sensitive", **measurement)
        out.append(row)
    return out
