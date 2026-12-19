"""Counterfactuals on frozen cameras. Nothing in this module selects a new camera."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtri

from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_ice_segments import intervals
from .ptz_inputs import digest, frames, read, require
from .ptz_pixels import people
from .ptz_report import csv_file
from . import ptz_ring_audit
from .ptz_ring_audit import audit_root, selected
from .ptz_ring_check import band_residual, band_support, conic
from .ptz_visual_check import policy


def subset(rows, *fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def float_rows(path):
    for x in table(path):
        yield {k: (v if k in ("programme", "shot", "mount", "material", "legacy", "model", "other") else
                   int(v) if k in ("frame", "path", "pts", "sample", "alarm") else float(v))
               for k, v in x.items() if v}


def measured_blur(cuts):
    # Width between two transition levels in the original, unsqueezed image.
    both = np.isfinite(cuts[1]).all(0)
    require(both.sum() >= 3, "no bilateral transition")
    sigma = abs(cuts[2]-cuts[0])[:, both]/(ndtri(.65)-ndtri(.35))
    return np.median(sigma, axis=1)


def blur_trial(image, boxes, outer, small, big, sigma):
    """Use the original model and sampling convention. Hold only horizontal blur fixed."""
    cx, cy, a, b, tilt = big
    x, y = np.meshgrid(np.arange(max(int(cx-a*1.37), 3), min(int(cx+a*1.37), 1917), max(2, int(a/64))),
                       np.arange(max(int(cy-1.55*b-abs(tilt)-5), 3), min(int(cy+1.55*b+abs(tilt)+5), 1077),
                                 max(1, int(b/24))))
    h = (x-cx)/a
    r = np.hypot(h, (y-cy-tilt*h)/b)
    z = image[y, x].astype(float)
    minimum, edges = band_support(outer, small, big)
    mask = (r < 1.36) & (r > minimum) & (z > 106.) & (z < 244.)
    for x1, y1, x2, y2 in boxes:
        mask &= (x < x1-2) | (y < y1-2) | (x >= x2+2) | (y >= y2+2)
    args = ((x[mask], y[mask]), z[mask], edges)
    floor, base = np.percentile(z[mask], [22, 78])
    amp = np.clip(base-floor, 8., 30.)
    x0 = np.array([0., 0., 0., 0., 0., 0., 10., 2.2, base, 0., 0., amp, .75*amp])
    hi = np.array([max(50., .25*a), 12., .18, .21, 10., .20, 45., 8., 255., 30., 30., 60., 60.])
    lo = -hi
    lo[[6, 7, 8, 11, 12]] = [1., .65, 100., 4., 0.]
    result = dict(sigma_left=sigma[0], sigma_right=sigma[1])
    for fixed in (False, True):
        free = np.arange(len(x0)) != (6 if fixed else -1)
        if not outer:
            free[[5, 12]] = False
            x0[~free] = 0.
        def full(p):
            u = x0.copy()
            u[free] = p
            if fixed:
                u[6] = np.clip(np.mean(sigma), 1., 45.)
            return u
        fit = least_squares(lambda p: band_residual(full(p), *args), x0[free],
                            jac=lambda p: band_residual(full(p), *args, jac=True)[:, free],
                            bounds=(lo[free], hi[free]), loss="soft_l1", f_scale=3., ftol=1.e-5,
                            max_nfev=35, x_scale="jac")
        p = full(fit.x)
        prefix = "fixed" if fixed else "free"
        result.update({prefix+"_dx":p[0], prefix+"_width":2*a*p[2], prefix+"_sigma":p[6],
                       prefix+"_mad":np.median(abs(fit.fun)), prefix+"_ok":int(fit.success)})
    return result


def blur_shot(w, f, c, records, bands, labels, archive):
    names = {str(x): i for i,x in enumerate(labels)}
    path = {}
    for x in records:
        name, edge = x["material"].split(":")
        other = name+(":middle" if edge == "outer" else ":center")
        if other not in path:
            path[other] = f.exact(f.keys[names[other]], np.arange(64)/64.)
        x["other"] = other
    ids = np.array([x["frame"] for x in records])
    world = np.vstack([path[x["other"]] for x in records])
    q = c.project(f.core, np.repeat(ids, 64), world)
    require(not q["status"].any(), "inner boundary projection")
    boxes, stamps = people(w, c.pts)
    require(np.array_equal(stamps, c.pts), "mask alignment")
    cfg = policy(w)
    hud = cfg["hud"] if cfg else w["hud"]
    with np.load(archive) as z:
        cuts = z["cuts"]
        require(np.array_equal(z["frame_path"], bands[:, :2]) and np.array_equal(z["pts"], c.pts),
                "foreign transition archive")
    answers = []
    for start, end in intervals(np.isin(np.arange(len(c.pts)), ids)):
        for h, planes, gate in frames(w, c.pts[start:end]):
            i = h+start
            for ix in np.flatnonzero(ids == i):
                x = records[ix]
                hide = list(hud)+boxes[i]+([gate["xy_bounds"]] if gate else [])
                small = conic(q["uv"][ix*64:ix*64+64])
                big = bands[x["sample"], 7:12]
                trial = blur_trial(planes[0], hide, x["material"].endswith(":outer"),
                                   small, big, measured_blur(cuts[x["sample"]]))
                require(abs(trial["free_dx"]-x["original_dx"]) < .01 and
                        abs(trial["free_sigma"]-x["blur"]) < .01, "original fit did not reproduce")
                answers.append(dict(x, **trial))
    require(len(answers) == len(records), "incomplete paired replay")
    return answers


def blur_programme(task):
    from ..session.ptz_reconstruct import prepare
    path, tag, name, dest, run = task
    cv2.setNumThreads(1)
    w = prepare(path, tag, name)
    f = field(w)
    f.core.motion_projection_threads = 1
    folder = dest/run["programme"]
    shots = subset([r for r in float_rows(folder/"readings.csv") if r["alarm"] and "pair_dx" in r], "shot")
    answers = []
    for k, _, c, bands, labels, _ in selected(w):
        if (k,) in shots:
            answers.extend(blur_shot(w, f, c, shots[k,], bands, labels, folder/(k+".npz")))
    csv_file(folder/"blur.csv", answers)
    print(run["programme"], len(answers), "paired alarm replays", flush=True)
    return digest(folder/"blur.csv")


def regression_shot(w, k, binding, old, out):
    from . import ptz_visual_check as visual
    from .ptz_ring_audit import record_shot
    counts, tables = visual.check(w, k, binding, policy(w), old, out)
    _, _, c = visual.packet(w, k)
    f = field(w)
    f.core.motion_projection_threads = 1
    with np.load(out/(k+".npz")) as z:
        readings = record_shot(w, f, k, w["shots"][k]["mount"], c, z["bands"],
                               z["band_labels"], z["tip_pairs"], out/"native")
    return counts, tables, readings


def regression(path, out, pool):
    """Repeat the event's existing controls on their own registered historical cameras."""
    from ..session.ptz_reconstruct import prepare
    from . import ptz_acceptance as acceptance, ptz_visual_check as visual
    spec = read(path)
    w = prepare(path.parent/spec["job"], spec["output"])
    review = w["out"]/"review"
    info = read(review/"summary.json")
    w.update(closed=True, verified=True, solution="solution", marking_depth_mm=info.get("marking_depth_mm", 0.))
    require(spec["mask"] == digest(w["mask"]) and spec["source"] == w["source_sha256"]
            and all(w[k]==spec[k] for k in ("tb","step","field")) and info["held_out"]==0, "historical camera")
    for name in ("exposures", "windows"):
        require(digest(review/"visual"/(name+".csv")) == spec["old_"+name], "changed historical labels")
    old = table(review/"visual/windows.csv")
    state = {(r["shot"], int(r["pts"])):r["status"] for r in table(review/"visual/exposures.csv")}
    history = visual.prior_alerts(review, info)
    (out/"native").mkdir(exist_ok=True, parents=True)
    jobs = [pool.submit(regression_shot, w, k, binding, history.get(k, ()), out)
            for k,binding in spec["shots"].items()]
    results = [future.result() for future in jobs]
    status = {(r["shot"], r["pts"]):(state[r["shot"],r["pts"]], r["status"])
              for _,tables,_ in results for r in tables[0]}
    windows = [r for _,tables,_ in results for r in tables[2]]
    contours = [r for _,tables,_ in results for r in tables[4]]
    report, labels = acceptance.score(spec, old, windows, status, contours)
    readings = [r for _,_,rows in results for r in rows]
    csv_file(out/"readings.csv", readings)
    csv_file(out/"labels.csv", labels)
    csv_file(out/"windows.csv", windows)
    save_json(out/"summary.json", dict(report, manifest=digest(path),
                                      readings=digest(out/"readings.csv"), labels=digest(out/"labels.csv")))
    print("historical controls", report["totals"], flush=True)
    require(not report["failed"], "historical regression failed")


def run(args):
    from .ptz_ring_trials import compare
    path = args.job.resolve()
    require(not any((args.shot, args.mount, args.programme, args.from_navigation, args.use_registered,
                     args.marking_depth_mm, args.calibrate_head, args.source_ice)) and args.workers > 0,
            "report takes a full frozen run")
    dest, names = audit_root(path, args.output)
    inputs = read(dest/"inputs.json")
    require(inputs["job"] == digest(path) and len(names) == len(inputs["runs"])
            and inputs["reader"] == digest(ptz_ring_audit.__file__), "foreign inputs")
    tasks = []
    for name, job in zip(names, inputs["runs"]):
        require(job["programme"] == (name or path.parent.name) and
                digest(dest/job["programme"]/"readings.csv") == job["readings"], "foreign audit")
        tasks.append((path, args.output, name, dest, job))
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        controls = (path.parent if names[0] else path.parents[2])/"ptz_acceptance.json"
        if controls.exists():
            if not (dest/"controls/summary.json").exists():
                regression(controls, dest/"controls", pool)
            require(read(dest/"controls/summary.json")["manifest"] == digest(controls),
                    "changed historical targets")
        if (dest/"blur.json").exists():
            stamps = [digest(dest/r["programme"]/"blur.csv") for r in inputs["runs"]]
            require(read(dest/"blur.json")["runs"] == stamps, "changed blur trial")
        else:
            stamps = list(pool.map(blur_programme, tasks))
            save_json(dest/"blur.json", dict(runs=stamps))
        compare(tasks, pool, dest)
    from .ptz_ring_replay import audit_report
    print(audit_report(dest, inputs, args.output))
    return 0
