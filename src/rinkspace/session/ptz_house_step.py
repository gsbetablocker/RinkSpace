"""Backtrack one field and spline update against native local image windows."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..review import ptz_house_anchors as anchors
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file
from . import ptz_house_fit as house, ptz_house_local as local, ptz_house_support as support


def move(base, target, step):
    require(0. <= step <= 1. and np.array_equal(base.pts, target.pts)
            and np.array_equal(base.rig, target.rig) and np.array_equal(base.time, target.time)
            and base.first == target.first and base.dt == target.dt and base.ctrl.shape == target.ctrl.shape,
            "different support spline or clock")
    return replace(base, ctrl=base.ctrl+step*(target.ctrl-base.ctrl))


def limits(before, after):
    """Use the existing growth tests. Bound changes by the median absolute displacement on violations."""
    for key, start, mask, growth in local.windows(before, after):
        if key == "opening":
            continue
        bound = 2. if key in ("cap", "complete") else .50
        drift = float(np.median(abs(after[key][1][mask]-before[key][1][mask])))
        if growth > bound:
            require(drift+1.e-8 >= growth, "invalid step displacement")
            yield dict(family=key, start=start, n=int(mask.sum()), growth=growth, drift=drift, bound=bound,
                       fraction=bound/drift)


def guarded_fraction(probe):
    """One common step. Reproject every diagnostic after shortening, including windows previously passing."""
    step, history = 1., []
    while True:
        failures = probe(step)
        if not failures:
            return step, history+[dict(step=step, passed=True)]
        history.extend(dict(row, step=step, passed=False) for row in failures)
        # Round down with a small margin for projection nonlinearity. A zero
        # increment restores the original spline and geometry exactly.
        step = np.floor(step*min(r["fraction"] for r in failures)*64.)/64.
        require(0. <= step < history[-1]["step"], "non-decreasing field update")


def observed(v, g, c, extra, checks):
    values = local.readback(v, g, c, extra)
    if v.name in checks:
        rows = checks[v.name]
        idx = np.array(sorted(rows), int)
        caps = extra[1]
        kk = np.searchsorted(caps["idx"], idx)
        require(np.array_equal(caps["idx"][kk], idx) and
                np.array_equal(c.pts[idx], [int(rows[j]["pts"]) for j in idx]), "different complete tips")
        # A resolved outer edge does not imply a resolvable central opening.
        q = local.cap_projection(v, g, c, {"idx":idx})[:, 0]
        values["complete"] = idx, np.array([float(rows[j]["mid"]) for j in idx])+caps["base"][kk, 0]-q
    return values


def acceptable(groups, motion, prior_motion, windows):
    if windows or any(row["trial_p95"] > row["base_p95"] for row in groups):
        return False
    return bool(np.all(motion <= prior_motion+np.array([.02, .005])))


def polish(case, scaled, delta, evidence, labels, checks):
    """Recondition continuous PTZ at the shorter field step only where a measured tail grew."""
    from ..review import ptz_house_review as review
    from . import ptz_opening_fit as opening

    v, f, c, _, entry, base = case
    old, _ = review.grouped(v, c, scaled, delta, detail=False)
    if not np.any(house.increases(old) > 0.):
        return scaled, "bounded", []
    fixed, _, _, _ = support.build(v, entry, labels)
    block = fixed
    if v.name in evidence:
        for _ in range(4):
            part = house.condense(block, **v.settings["options"][v.mount])
            motion = part["conditional"]@np.r_[1., delta]
            block = opening.linearize(v, fixed, evidence[v.name], delta, motion, "both")
    proposal, mode = opening.solve_camera(v, delta, block)
    g = house.translated(f, v.settings["house"], delta, v.w["metres"])

    def movement(cam):
        data = review.movement(v, f, c, cam)
        return np.array([np.nanpercentile(data[k], 95) for k in ("flow", "mid")])

    initial = movement(scaled)
    trials = []
    for amount in (1., .5, .25, .125):
        cam = move(scaled, proposal, amount)
        quality, _ = review.grouped(v, c, cam, delta, detail=False)
        windows = list(limits(base, observed(v, g, cam, entry, checks))) if base else []
        motion = movement(cam)
        ok = acceptable(quality, motion, initial, windows)
        trials.append(dict(name=v.name, mode=mode, amount=amount, old_peak=np.max(house.increases(old)),
                           peak=np.max(house.increases(quality)), windows=len(windows), flow=motion[0],
                           mid=motion[1], selected=ok))
        if ok:
            return cam, "refit_"+mode, trials
    return scaled, "bounded", trials


def fit(views, extra, evidence, checks, source, out, key, pool):
    dest = out/"joint"
    parameters = dest/"parameters"
    parameters.mkdir(parents=True, exist_ok=True)
    local.bind(dest/"inputs.json", key)
    if (dest/"fit.json").exists():
        return
    direction = np.array(read(source/"joint"/"fit.json")["delta_cm"])
    require(direction.shape == (7,) and np.array_equal(direction[3:], np.zeros(4)), "changed print radii")

    def prepare(v):
        f, c = field(v.w), v.camera()
        f.core.motion_projection_threads = 1
        _, target = local.trial(v, source/"joint")
        entry = extra[v.name]
        visible = entry[0] is not None or (entry[1] is not None and len(entry[1]["idx"]))
        base = observed(v, f, c, entry, checks) if visible else {}
        return v, f, c, target, entry, base

    cases = list(pool.map(prepare, views))
    def probe(step):
        def check(case):
            v, f, c, target, entry, base = case
            if not base:
                return []
            g = house.translated(f, v.settings["house"], step*direction, v.w["metres"])
            current = observed(v, g, move(c, target, step), entry, checks)
            return [dict(r, name=v.name) for r in limits(base, current)]
        return [r for group in pool.map(check, cases) for r in group]

    step, history = guarded_fraction(probe)
    csv_file(out/"steps.csv", history)
    delta = direction*step
    print("common step", step, "fixed radii", delta, flush=True)
    labels = {(r["name"], int(r["frame"])):r for r in anchors.table(source/"horizontal.csv")}
    def save(case):
        v, _, c, target, _, _ = case
        scaled = move(c, target, step)
        trial, label, trials = polish(case, scaled, delta, evidence, labels, checks)
        if np.array_equal(c.ctrl, trial.ctrl):
            label = "unchanged"
        if trials:
            print(v.name, "conditional", label, len(trials), flush=True)
        return v.name, house.write_trial(v, delta, parameters, (trial, label)), trials
    shots, decisions = {}, []
    for name, shot, trials in pool.map(save, cases):
        shots[name] = shot
        decisions.extend(trials)
    csv_file(out/"refit.csv", decisions)
    save_json(dest/"fit.json", dict(inputs=digest(dest/"inputs.json"), delta_cm=delta.tolist(),
                                    shots=shots, step=step,
                                    notes={k:digest(out/k) for k in ("steps.csv", "refit.csv")}))


def run(args):
    views, ref = local.view_pool(args)
    root, ledger, _, _, _ = anchors.audit_inputs(views, ref)
    source = root.parent/"support"
    full, src = read(source/"summary.json"), read(source/"inputs.json")
    parent = source/"joint"
    validation = read(parent/"summary.json")
    original = read(parent/"fit.json")
    require(src["parent"] == digest(ledger/"summary.json") and src["code"] == digest(Path(support.__file__))
            and src["experiment"] == digest(ref/"inputs.json") and src["controls"] == digest(root/"summary.json")
            and src["opening"] == digest(Path(local.opening.__file__))
            and read(ledger/"summary.json")["inputs"]["local"] == digest(Path(local.__file__))
            and digest(ledger/"exposures.csv") == read(ledger/"summary.json")["hashes"]["exposures.csv"]
            and full["inputs"] == original["inputs"] == digest(source/"inputs.json")
            and full["held_out"] == 0 and validation["delta_cm"] == original["delta_cm"] == full["delta_cm"]
            and all(digest(source/k) == sha for k, sha in full["hashes"].items())
            and all(digest(source/k) == sha for k, sha in original["notes"].items())
            and digest(parent/"fit.json") == validation["hashes"]["fit.json"]
            and all(digest(parent/"parameters"/(v.name+".npz")) == original["shots"][v.name]["sha256"]
                    for v in views), "changed support trial")
    checks = {}
    for row in anchors.table(ledger/"exposures.csv"):
        if int(row["full"]) and int(row["n_read"]) == 6:
            checks.setdefault(row["name"], {})[int(row["frame"])] = row
    out = (root.parent/"guarded").resolve()
    require(out.parent == root.parent and out.name == "guarded", "invalid guarded output")
    out.mkdir(exist_ok=True)
    key = dict(code=digest(Path(__file__)), parent=digest(source/"summary.json"))
    local.bind(out/"inputs.json", key)
    with ThreadPoolExecutor(args.workers) as pool:
        evidence, extra = local.collect(views, ref, pool)
        require(all(digest(root/k) == sha for k, sha in read(root/"inputs.json")["measurements"].items()),
                "changed native measurements")
        fit(views, extra, evidence, checks, source, out, key, pool)
        local.execute(views, ref, out, pool, key, evidence, extra)
    print("verified guarded replay", read(out/"summary.json")["exposures"], flush=True)
    return 0
