"""Frozen-rig line geometry experiment. No path to registration or camera selection."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import cv2
import numpy as np

from ..session import ptz_autofit as auto
from ..session.ptz_reconstruct import prepare
from . import ptz_batch as batch, ptz_material_geometry as geo
from . import ptz_motion_trial as trial, ptz_motion_report as motion
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_comparison import replace_camera
from .ptz_geometry import field
from .ptz_inputs import read, require, digest
from .ptz_report import csv_file
from .ptz_ring_audit import audit_root


def component(name):
    require(name and re.fullmatch(r"[a-zA-Z0-9_-]+", name) and not Path(name).is_reserved(),
            "invalid run or programme id")
    return name


def bind(path, value):
    if path.exists():
        require(read(path) == value, "incompatible geometry experiment " + str(path))
    else:
        save_json(path, value)


def sources(w, audit, reference, info):
    """Use only successful same-field zero-holdout runs from the specified batch."""
    roots = {info["programme"]: w["out"]}
    ref = audit.parent/component(reference)/"inputs.json"
    for row in read(ref)["runs"]:
        name = component(row["programme"])
        root = w["out"].parent.parent/name/reference
        fn = root/"automatic/summary.json"
        record = read(fn)
        sig = record["binding"]
        require(name not in roots and name == record["programme"] and record["held_out"] == 0
                and row["field"] == sig["field"] == w["field"] and digest(fn) == row["summary"]
                and all(sig[k] == row[k] for k in ("source", "tb", "step", "scope")),
                "foreign or repeated reference " + name)
        roots[name] = root
    require(len(roots) > 1, "missing reference programmes")
    return roots


def acquire(w, f, cache, roots, names, workers):
    """Create raw packets and design matrices together. Bind reuse to the original sources."""
    target = w["scope"]["programme_id"]
    jobs = []
    for who, root in roots.items():
        (cache/who).mkdir(parents=True, exist_ok=True)
        for k, item in read(root/"automatic/summary.json")["shots"].items():
            jobs.append((who, root, k, item))

    def collect(job):
        who, root, k, item = job
        dest = cache/who/(k+".npz")
        path = root/"automatic"/item["selected"]/(k+".npz")
        pix = path.with_suffix(".pixels.npz")
        raw = root/(k+"_final_data.npz")
        if not dest.exists():
            geo.packet(root, k, item, f, w["metres"], w["field"], dest)
        with np.load(dest) as packet:
            require(str(packet["field"]) == w["field"] and str(packet["mount"]) == item["mount"]
                    and digest(path) == str(packet["camera"]) == item["final"]["camera"]
                    and digest(pix) == str(packet["ledger"]) == item["final"]["ledger"]
                    and digest(raw) == str(packet["data"]) == item["data"], "changed measurement " + k)
        cam = replace_camera(path)
        if who == target:
            columns = dest.with_suffix(".columns.npz")
            if not columns.exists():
                geo.capture(w, k, f, cam, geo.replay.arrays(pix), names, columns)
            with np.load(columns) as measured:
                require(str(measured["camera"]) == item["final"]["camera"]
                        and str(measured["field"]) == w["field"] and str(measured["mask"]) == digest(w["mask"])
                        and np.array_equal(measured["tb"], w["tb"]) and np.array_equal(measured["pts"], cam.pts)
                        and str(measured["source"]) == w["source_sha256"], "unbound column capture " + k)
        with np.load(raw) as data, np.load(path) as z:
            require(str(z["data_sha256"]) == item["data"] and str(data["field_sha256"]) == w["field"],
                    "different projection basis " + k)
            a = {h:data[h] for h in ("frame", "weight", "path", "uv", "fixed")}
            fit = {h:z[h] for h in ("station", "duv", "normal")}
            return geo.design(f, w["metres"], cam, a, fit, names)

    with ThreadPoolExecutor(workers) as pool:
        blocks = list(pool.map(collect, jobs))
    values = np.vstack(blocks)
    ids = np.repeat(np.arange(len(jobs)), [len(v) for v in blocks])
    groups = np.array([(who, k, item["mount"]) for who, _, k, item in jobs])
    bind(cache/"measurements.json",
         {str(p.relative_to(cache)):digest(p) for who in roots for p in sorted((cache/who).glob("*.npz"))})
    return values, ids, groups


def support(f, cache, groups, target, names):
    """A separate source group per shot for independent same-column ice minus top measurements."""
    parts, ids = [], []
    for i, (who, k, _) in enumerate(groups):
        if who != target:
            continue
        with np.load(cache/who/(k+".columns.npz")) as z:
            if not len(z["frame"]):
                continue
            labels = z["labels"][z["path"]]
            for j, name in enumerate(names):
                chosen = np.flatnonzero((labels == name) & z["agree"] & ~z["conflict"] & z["top_valid"])
                if not len(chosen):
                    continue
                u = z["coords"][chosen]
                key = f.keys[int(z["path"][chosen[0]])]
                pos = f.exact(key, np.array([0., 1.]))
                dx, dy = pos[1,:2] - pos[0,:2]
                cross = np.array([-dy, dx]) / np.hypot(dx, dy)
                rel = u[:,10] - z["blue"][chosen]
                parts.append(np.c_[np.full(len(u), j), z["frame"][chosen], chosen, u[:,2], rel,
                                   u[:,14:16] @ cross, u[:,16], np.zeros(len(u)), np.ones(len(u))])
                ids.append(np.full(len(u), i + len(groups)))
    require(parts, "no independent co-column evidence")
    return np.vstack(parts), np.concatenate(ids)


def envelope(design, limit=4.):
    """Optimistic first-order feasible vertices for two endpoint offsets AND two heights.

    Relax fixed landmarks, changing normals and all non-line guards. Allow a different best
    vertex per observation. This is a sensitivity diagnostic, never an acceptance test.
    """
    from scipy.spatial import HalfspaceIntersection
    use = (design[:,7] == 0) & (abs(design[:,4]) < limit)
    data = design[use]
    s, e, dx, dz = data[:,3:7].T
    weights = np.c_[1-s, s]
    J = np.c_[weights*dx[:,None], weights*dz[:,None]]
    require(0 < limit <= 4 and len(J) >= 4 and np.linalg.matrix_rank(J) == 4, "unbounded line response")
    half = np.r_[np.c_[J, -4.-e], np.c_[-J, -4.+e]]
    half = half[np.linalg.norm(half[:,:4], axis=1) > 1.e-10]
    vertices = HalfspaceIntersection(half, np.zeros(4)).intersections
    require(np.isfinite(vertices).all() and len(vertices) >= 5, "invalid response polytope")
    return vertices, len(data)

def splits(code):
    order = np.argsort(code)
    if not len(order):
        return []
    return np.split(order, np.flatnonzero(np.diff(code[order]))+1)


def matched(cache, groups, names, target):
    """One sample per exposure, material and two metre Y bin. Keep focal lengths in pixels."""
    buckets = defaultdict(list)
    for who, k, mount in groups:
        with np.load(cache/who/(k+".npz")) as z:
            points, fx, labels = z["points"], z["fx"], z["labels"]
        frame, path, _, _, origin, x = points[:,:6].T
        valid = np.isfinite(points[:,10])
        top = np.flatnonzero((origin == 7) & valid)
        if not len(top):
            continue
        for label in names:
            i = np.flatnonzero((origin == 1) & valid & (labels[path.astype(int)] == label))
            if not len(i):
                continue
            m = geo.closest(frame[i], x[i], frame[top], x[top], 110.)
            band = (np.floor(points[i,12]/2)*2).astype(int)
            for ids in splits(frame[i]*1024 + band):
                good = ids[m[ids] >= 0]
                if len(ids) < 2 or not len(good):
                    continue
                row = i[good]
                high = top[m[good]]
                focal = int(fx[int(frame[row[0]])]//1000)*1000
                key = ("programme" if who == target else "reference", label, mount, band[ids[0]], focal)
                buckets[key].append((who, k, np.median(points[row,10] - points[high,10]),
                                     np.median(points[high,11])))
    for key, rows in sorted(buckets.items()):
        scope, label, mount, y, focal = key
        by_shot = defaultdict(list)
        for who, k, value, _ in rows:
            by_shot[(who,k)].append(value)
        yield dict(scope=scope, label=label, mount=mount, y_from_m=y, fx_from_px=focal,
                   programmes=len(set(r[0] for r in rows)), shots=len(by_shot), samples=len(rows),
                   median_px=np.median([r[2] for r in rows]), top_x_m=np.median([r[3] for r in rows]),
                   shot_median_px=np.median([np.median(v) for v in by_shot.values()]))


def word_alignment(words, label, n):
    """Image similarity from the two most widely separated legible words per exposure.

    Use only fixed ink. Leave invalid or poorly spread pairs unavailable.
    """
    gain = np.full(n, np.nan, complex)
    offset = np.full(n, np.nan, complex)
    if not len(words):
        return gain, offset
    words = words[(words["status"] == "ok") & (words["label"] == label)]
    for group in splits(words["frame"]):
        row = words[group]
        anchor = []
        for word in np.unique(row["word"]):
            parts = row[row["word"] == word]
            anchor.append([np.median(parts[h]) for h in ("x", "y", "dx", "dy")])
        x, y, dx, dy = np.array(anchor).T
        if np.ptp(x) < 480.:
            continue
        left, right = np.argmin(x), np.argmax(x)
        p, d = x + 1j*y, dx + 1j*dy
        j = row["frame"][0]
        gain[j] = 1. + (d[right]-d[left])/(p[right]-p[left])
        offset[j] = d[left] - (gain[j]-1.)*p[left]
    return gain, offset


def after_alignment(x, y, slope, residual, gain, offset):
    """Return the vertical intercept residual of the transformed local tangent at measured x."""
    p = gain*(x + 1j*y) + offset
    t = gain*(1. + 1j*slope)
    with np.errstate(invalid="ignore", divide="ignore"):
        return y + residual - p.imag - (x-p.real)*t.imag/t.real


def same_columns(w, f, cache, info, names, variants, systems):
    """Replay the original x and the same raw centres even if detections disappear."""
    values, ids, groups = systems
    target = info["programme"]
    focus = groups[ids,0] == target
    bounds = {}
    for j, name in enumerate(names):
        data = values[focus & (values[:,0] == j)]
        if not len(data):
            continue
        try:
            bounds[name], _ = envelope(data)
        except ValueError as error:
            if str(error) != "unbounded line response":
                raise
    for k, item in info["shots"].items():
        path = w["out"]/"automatic"/item["selected"]/(k+".npz")
        with np.load(cache/target/(k+".columns.npz")) as z:
            if not len(z["frame"]):
                continue
            frame, mat, col, u = z["frame"], z["path"], z["col"], z["coords"]
            valid = z["agree"] & ~z["conflict"] & z["top_valid"] & z["print_valid"] & (z["panel"] >= 0)
            rail, ad = z["blue"], z["print_delta"]
            edge = (z["half"] - z["gradient"]).mean(axis=1)
            panels = z["labels"][z["panel"]]
            top_y, top_slope, ad_y, ad_slope = z["top"], z["tilt"], z["ad"], z["angle"]
        with np.load(path.with_suffix(".pixels.npz")) as q:
            if "pid" not in q:
                continue
            original = q["labels"][q["pid"]]
            source = q["frame"]*len(geo.gr.X) + q["col"]
            used = q["flags"] == 0
            words = q.get("words", np.empty(0))
        alignments = {panel:word_alignment(words, panel, len(w["shots"][k]["pts"]))
                      for panel in np.unique(panels[valid])}
        cam = replace_camera(path)
        for j in np.unique(mat[valid]):
            key = f.keys[j]
            label = f.paths[key]["label"]
            old = source[used & (original == label)]
            i = np.flatnonzero(valid & (mat == j) & np.isin(frame*len(geo.gr.X) + col, old))
            if not len(i):
                continue
            error = u[i,10]
            metrics = dict(ice=error, top=rail[i], ad=ad[i], ice_top=error-rail[i], ice_ad=error-ad[i],
                           top_ad=rail[i]-ad[i], detector_delta=edge[i])
            if label in bounds:
                xy = f.exact(key, np.array([0., 1.]))
                dx, dy = xy[1,:2] - xy[0,:2]
                response = u[i,14:16] @ (np.array([-dy, dx])/np.hypot(dx, dy))
                bases = np.c_[1-u[i,2], u[i,2]]
                J = np.c_[bases*response[:,None], bases*u[i,16,None]]
                upper = (J @ bounds[label].T).max(axis=1)
                metrics.update(optimistic_delta=upper, optimistic_gap=error-rail[i]-upper)
            for name, coef in variants.items():
                candidate = geo.displaced(f, w["metres"], names, coef)
                _, y, _, ok = geo.gr.at_x(candidate, cam, key, frame[i], u[i,5], u[i,2])
                dy = np.where(ok, u[i,6]-y, np.nan)
                metrics[name+"_top"] = dy - rail[i]
                metrics[name+"_ad"] = dy - ad[i]
            for panel in np.unique(panels[i]):
                take = np.flatnonzero(panels[i] == panel)
                gain, offset = alignments[panel]
                a, b = gain[frame[i]], offset[frame[i]]
                metrics["scale_change"] = abs(a) - 1.
                metrics["angle_deg"] = np.degrees(np.angle(a))
                for field_name, y, slope, value in (("ice", u[:,8], u[:,9], error),
                                                     ("rail", top_y, top_slope, rail[i]),
                                                     ("ad", ad_y, ad_slope, ad[i])):
                    metrics["aligned_"+field_name] = after_alignment(u[i,5], y[i], slope[i], value, a, b)
                for piece in splits(frame[i[take]]):
                    index = take[piece]
                    row = dict(shot=k, mount=item["mount"], pts=cam.pts[frame[i[index[0]]]],
                               line=label, panel=panel, columns=len(index))
                    for h, v in metrics.items():
                        part = v[index]
                        row[h] = np.median(part) if len(index) >= 3 and np.isfinite(part).all() else None
                    yield row

def confirmed_columns(columns, pts, arm):
    """Only persistent, same-sign disagreement against BOTH vertical references.

    Keep the native comparison's three-column and five-consecutive-exposure requirements.
    A missing candidate reading cannot close the original evidence.
    """
    from .ptz_visual_check import runs
    keys = ("ice_top","ice_ad") if arm == "baseline" else (arm+"_top",arm+"_ad")
    index = {int(t):i for i,t in enumerate(pts)}
    series = {}
    measured = set()
    for row in columns:
        stamp = int(row["pts"])
        require(stamp in index, "outside column clock")
        if int(row["columns"]) < 3 or any(row[h] in ("", None) for h in keys):
            continue
        top, ad = (float(row[h]) for h in keys)
        if not np.isfinite([top,ad]).all():
            continue
        pair = row["line"], row["panel"]
        measured.add((*pair, stamp))
        if top*ad <= 0:
            continue
        if pair not in series:
            series[pair] = np.full(len(pts), np.nan)
        series[pair][index[stamp]] = np.sign(top)*min(abs(top), abs(ad))
    confirmed = set()
    for pair, values in series.items():
        for group in runs(values, 4., 5):
            confirmed.update((*pair,int(pts[i])) for i in group)
    return measured, confirmed


def guard_counts(columns, pts, arm, old, now, status, step):
    before = confirmed_columns(columns, pts, "baseline")[1]
    active, confirmed = confirmed_columns(columns, pts, arm)
    missing = before-active
    previous = {t for _,_,t in trial.signal_ticks(trial.direct(old), step)}
    current = {t for _,_,t in trial.signal_ticks(trial.direct(now), step)}
    flagged = {t for _,_,t in confirmed}
    queue = current | flagged | {t for _,_,t in missing}
    return dict(covered=len({t for _,_,t in active}), confirmed=len(flagged),
                confirmed_clear=sum(status[t]=="clear" for t in flagged),
                risk_unread=len(missing), risk_new_pairs=len(confirmed-before),
                risk_false_exit=len(flagged & (previous-current)),
                guarded_exposures=len(queue), guarded_visits=sum(t-step not in queue for t in queue))


def decision(base, row):
    """Keep the two workload measures separate. Any protected regression vetoes the arm."""
    clean = not any(row[key] for key in row if key.startswith("risk_"))
    better = (row["exposures"] < base["exposures"] and row["visits"] < base["visits"]
              and row["retained_exposures"] < base["retained_exposures"]
              and row["checks"] + row["weak"] < base["checks"] + base["weak"]
              and all(row[h] <= base[h] for h in ("checks", "intervals", "retained_visits",
                                                   "guarded_exposures", "guarded_visits")))
    return dict(preserved=clean, reduced=better, advance=clean and better)


def summarize(w, info, dest, signature, f):
    """Recompute queues from the window files. Verify every original address and clock."""
    labels = np.asarray([v["label"] for v in f.paths.values()])
    columns = defaultdict(list)
    for entry in table(dest/"columns.csv"):
        columns[entry["shot"]].append(entry)
    records = []
    for k, item in info["shots"].items():
        current = read(dest/(k+".json"))
        require(current.keys() == signature["variants"].keys(), "incomplete comparison")
        old = auto.issues(w, {k:item})
        path = w["out"]/"automatic"/item["selected"]/(k+".npz")
        original = geo.replay.arrays(path)
        with np.load(w["out"]/(k+"_final_data.npz")) as a:
            outside = ~np.isin(labels[a["path"]], signature["targets"])
        for arm in ("baseline", *current):
            record = current.get(arm)
            folder = dest/"automatic"/arm if record else path.parent
            def suffix(h):
                return folder/(k+"."+h)
            statuses = {int(r["pts"]):r["status"] for r in table(suffix("exposures.csv"))}
            pts = original["pts"]
            require(np.array_equal(list(statuses), pts), "exposure clock " + k)
            links = table(suffix("intervals.csv"))
            require(len(links) == len(pts)-1 and all(
                int(r["pts"]) == t and int(r["next_pts"]) == u and int(r["mid_num"]) == t+u
                and int(r["mid_den"]) == 2 and np.isfinite(float(r["curvature_px"]))
                for r,t,u in zip(links,pts,pts[1:])), "interval clock " + k)
            now = trial.current_windows(w, k, item, dest, arm) if record else old
            repairs = table(suffix("repairs.csv")) if record else []
            counts = motion.burden(old, now, statuses, repairs, w["step"])
            require(counts["checks"] == sum(v=="check" for v in statuses.values()), "wrong check queue")
            if record:
                require(record["baseline"] == digest(path) and record["trial"] == digest(dest/"variants.json")
                        and record["files"] == trial.measurements(folder, k)
                        and all(record[h] == v for h,v in counts.items()), "changed trial " + k)
                candidate = geo.replay.arrays(suffix("npz"))
                require(all(np.array_equal(candidate[h], original[h]) for h in
                            ("ctrl","rig","pts","time","dt","first","station","data_sha256"))
                        and np.allclose(candidate["duv"][outside], original["duv"][outside], rtol=0., atol=1.e-6),
                        "changed projection outside experiment " + k)
                risks = read(suffix("risks.json"))
                before, after = abs(original["err"]), abs(candidate["err"])
                for key, limit in (("crossed",4.), ("severe",2.)):
                    require(risks[key] == np.flatnonzero((before<limit) & (after>=4.)).tolist(), "risk ledger")
                counts.update({"risk_"+h:len(v) for h,v in risks.items()})
                counts["returned"] = int(((before>=4.) & (after<4.)).sum())
            else:
                counts.update({h:0 for h in next(iter(current.values())) if h.startswith("risk_") or h=="returned"})
            counts.update(guard_counts(columns[k], original["pts"], arm, old, now, statuses, w["step"]))
            records.append(dict(arm=arm, shot=k, **counts, attention=counts["checks"]+counts["weak"],
                                measurements=len(original["err"]), frames=len(statuses), gaps=len(statuses)-1,
                                motion=(record["verification"] if record else item["final"])["counts"]["motion"]))
    csv_file(dest/"shots.csv", records)
    totals = {}
    for arm in ("baseline", *signature["variants"]):
        selected = [r for r in records if r["arm"] == arm]
        totals[arm] = {key:sum(r[key] for r in selected) for key in selected[0] if key not in ("arm","shot")}
    csv_file(dest/"totals.csv", [dict(arm=k, **r) for k,r in totals.items()])
    result = dict(programme=info["programme"], camera=digest(w["out"]/"export/camera.npz"),
                  held_out=info["held_out"], totals=totals,
                  tests={h:decision(totals["baseline"], totals[h]) for h in signature["variants"]})
    result.update(reader=digest(Path(__file__)), inputs=digest(dest.parent/"inputs.json"),
                  measurements=digest(dest.parent/"measurements.json"), variants=digest(dest/"variants.json"),
                  files={h:digest(dest/h) for h in ("shots.csv", "totals.csv", "columns.csv", "matched.csv")})
    save_json(dest/"summary.json", result)
    return result


def run(args):
    path = args.job.resolve()
    audit, programmes = audit_root(path, args.output)
    require(programmes == [None] and args.workers > 0 and not any((args.shot, args.mount, args.programme,
            args.from_navigation, args.use_registered, args.marking_depth_mm, args.calibrate_head, args.source_ice)),
            "geometry comparison takes a complete frozen programme")
    w = prepare(path, args.output)
    w.update(closed=True, verified=True, solution="solution", source_ice=True,
             calibrate_head=True, marking_depth_mm=0.)
    info, _ = batch.read_programme(w)
    roots = sources(w, audit, args.geometry_reference, info)
    names = list(read(path)["wide_lines"])
    target = info["programme"]
    trial_name = component(args.trial_id)
    require(names and trial_name not in roots, "missing wide lines or ambiguous trial name")
    cache = audit/"cross_geometry"
    dest = cache/trial_name
    dest.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    f = field(w)
    f.core.motion_projection_threads = 1
    runs = {who:digest(r/"automatic/summary.json") for who,r in roots.items()}
    bind(cache/"inputs.json", dict(runs=runs, targets=names, reader=digest(geo.__file__)))
    values, ids, groups = acquire(w, f, cache, roots, names, args.workers)
    extra, extra_ids = support(f, cache, groups, target, names)
    focus = groups[ids,0] == target
    variants = dict(pooled=geo.estimate(values, ids, len(names)).tolist(),
                    relative=geo.estimate(np.vstack([extra, values[focus]]), np.r_[extra_ids, ids[focus]],
                                          len(names), depth=True).tolist())
    signature = dict(targets=names, variants=variants, field=w["field"], baseline=runs[target],
                     reader=digest(geo.__file__))
    bind(dest/"variants.json", signature)
    csv_file(dest/"matched.csv", list(matched(cache, groups, names, target)))
    csv_file(dest/"columns.csv", list(same_columns(w, f, cache, info, names, variants, (values, ids, groups))))

    def compare(k):
        return geo.compare_shot(w, dest, f, k, info["shots"][k], names, variants)

    jobs = [k for k in info["shots"] if not (dest/(k+".json")).exists()]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(compare, sorted(jobs, key=lambda k:-len(w["shots"][k]["pts"]))))
    result = summarize(w, info, dest, signature, f)
    print(dest, result["tests"], flush=True)
    return 0
