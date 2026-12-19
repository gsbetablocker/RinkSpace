"""Revisit protected source rows, test exact cross-zoom constraints, and replay the full source population."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import ptz_panel_depth as base
from ..review import ptz_focal_transfer as image
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


BROWN = [31, 32, 33, 34, 35, 36, 39, 40, 41, 42]


def subset(row, keep):
    return SimpleNamespace(**{k:v[keep] if isinstance(v, np.ndarray) else v for k,v in vars(row).items()})


def restore(path, job):
    z = arrays(path)
    require(str(z["camera"]) == job.v.camera_sha and np.array_equal(z["pts"], job.c.pts) and
            np.array_equal(z["time"], job.c.time) and str(z["source"]) == job.v.w["source_sha256"],
            "different source for restored trial")
    return replace(job.c, ctrl=z["ctrl"], rig=z["rig"])


def prepare(v, ctx, cfg, out):
    job = base.shot(v, out, ctx.cfg, ctx.spec, ctx.risks[v.name])
    job.prior_camera = restore(out.parent/"panel_depth"/"solution"/"pooled"/(v.name+".npz"), job)
    if v.name == cfg["review"]["shot"]:
        resolve(job, ctx, cfg["review"], out)
    job.aux = list(base.constraints(job, out, ctx.plan, ctx.config))
    return job


def resolve(job, ctx, cfg, out):
    v, g, c = job.v, job.g, job.c
    batch, _, a, st = next(base.panel.material.packets(v, g, c))
    require(batch == "current", "wrong packet order")
    old = base.panel.arc.decisions(v, out.parent/"identity", ctx.risks[v.name])[batch]
    d = image.measurements(v, g, c, job.prior_camera, a, st, cfg, old)
    image.investigate(v, g, c, job.prior_camera, a, d, job.bands, cfg)
    reason = image.classify(d, cfg)
    csv_file(out/"identities.csv", list(image.ledger(d, reason)))
    base.house.save(out/"source.npz", verdict=reason, **{"data_"+k:x for k,x in d.items()})
    a, st, _ = base.image.correct(v, g, c, a, st, job.scans, ctx.cfg)
    a, st, keep = image.active_packet(a, st, d, reason, old)
    fresh = base.sample(g, c, a, st, batch, job.m, v.settings["house"])
    # Preserve every original stripe scan for evaluation. Only remove coincident extra fit votes.
    tree = cKDTree(np.c_[4096.*fresh.j, 4096.*fresh.pid, fresh.uv])
    groups = []
    for r in job.data:
        if r.name == "rebound":
            continue
        if r.name == "bands":
            far = tree.query(np.c_[4096.*r.j, 4096.*r.pid, r.uv])[0] > 8.
            job.counts["coincident"] = int((~far).sum())
            r = subset(r, far)
        groups.append(fresh if r.name == batch else r)
    job.data = groups
    job.counts["zero"] = int((~keep).sum())
    require(sum(len(r.j) for r in groups if r.name not in ("exterior", "bands"))+job.counts["zero"] ==
            sum(job.counts[k] for k in ("rows", "added", "renew", "sampled")), "changed packet count")
    conflict = np.isin(d["source"], [r["source"] for r in job.conflicts])
    job.review = dict(verdict=dict(Counter(reason.tolist())), conflicts=dict(Counter(reason[conflict].tolist())),
                      protected=int(d["protected"].sum()), coincident=job.counts["coincident"])
    print("reviewed", job.review, flush=True)


def anchors(jobs):
    """Initialise the ten absolute Brown terms from rays in each shot's own observed zoom range."""
    prior = np.array([j.c.rig for j in jobs])
    require(np.ptp(prior[:, [24, 38]], axis=0).max() < 1.e-10, "different lens coordinates")
    matrices, targets = [], []
    for job in jobs:
        c = job.c
        logf = c.pose(job.g.core, c.time)["log_f"]
        q = np.quantile(logf, np.linspace(0., 1., 41))
        rays = base.optics.responses(c.rig, q)[1].reshape(-1, 10)
        matrices.append(rays)
        targets.append(rays@c.rig[BROWN])
    common, _, rank, _ = np.linalg.lstsq(np.vstack(matrices), np.hstack(targets), rcond=1.e-10)
    require(rank == len(BROWN), "unobserved optical parameters")
    # A least-squares extrapolation of a set of telephoto calibrations can fold the wide ray disk.
    # Move only the wide k2 hinge at initialisation. The full IRLS fit may change it again.
    intervals = [base.optics.zoom_interval(j.c) for j in jobs]
    for k in range(41):
        seed = common.copy()
        seed[7] += k*.01
        trial = prior.copy()
        trial[:, BROWN] = seed
        if all(base.optics.disk_margin(r, interval, steps=128)[0] > .2 for r,interval in zip(trial, intervals)):
            common = seed
            break
    else:
        raise ValueError("no full sensor initialisation")
    pivot = np.median([j.c.rig[15:18]*j.m for j in jobs], axis=0)
    return common, pivot


def origin(job, shared, mode):
    rig = job.c.rig.copy()
    if mode in ("lens", "both"):
        rig[BROWN] = shared[0]
    if mode in ("pivot", "both"):
        rig[15:18] = shared[1]/job.m
    return replace(job.c, rig=rig)


def system(jobs, cfg, mode):
    """Use identical nuisance priors in all ablations. Ties apply to absolute values in physical units."""
    groups = [j.v.name if mode == "adaptive" else j.v.pg for j in jobs]
    p, ref, precision = base.mapping(groups, cfg, True)
    maps = [p[k].copy() for k in groups]
    for m in maps:
        if mode in ("lens", "both"):
            m[7:, base.N:] = 0.
        if mode in ("pivot", "both"):
            m[1:4, base.N:] = 0.
    return maps, ref, precision


def fit(jobs, pool, cfg, mode, shared, fixed):
    maps, ref, precision = system(jobs, cfg, mode)
    trials = [SimpleNamespace(**dict(vars(j), c=origin(j, shared, mode))) for j in jobs]
    offsets = np.zeros((len(jobs), base.N))
    offsets[:, 0] = [j.c.rig[37]*1000. for j in jobs]
    x = ref.copy()
    x[0] = fixed
    limits = cfg["readout_interval_ms"] if mode in ("balanced", "adaptive") else [fixed, fixed]
    local = [np.zeros(j.B.shape[1]) for j in jobs]
    history = []

    def updated(i):
        j = trials[i]
        return base.moved(j.c, j.m, maps[i]@x-offsets[i], j.B, local[i])

    def linearize(i):
        return base.normals(trials[i], maps[i]@x-offsets[i], local[i])

    for k in range(cfg["iterations"]):
        parts = list(pool.map(linearize, range(len(jobs))))
        dx = base.step(parts, maps, x, ref, precision, limits)
        optical = 1.
        if mode in ("lens", "both"):
            # Only shorten the common Brown step when the widest field approaches a fold.
            # Re-solve every other variable conditionally, including the continuous controls.
            free = np.r_[0:7, base.N:len(x)]
            dx_lens = dx[7:base.N].copy()
            for optical in (1., .5, .25, .125, .0625, .03125, .015625, 0.):
                dx[7:base.N] = optical*dx_lens
                if optical < 1.:
                    frozen = [m[:, 7:base.N]@dx[7:base.N] for m in maps]
                    reduced = [(a, b-a@d, s) for (a,b,s),d in zip(parts, frozen)]
                    dx[free] = base.step(reduced, [m[:, free] for m in maps], x[free], ref[free], precision[free], limits)
                def reachable(i):
                    j, m = trials[i], maps[i]
                    adj = parts[i][2]@np.r_[1., m@dx]
                    trial = base.moved(j.c, j.m, m@(x+dx)-offsets[i], j.B, local[i]+adj)
                    return base.optics.disk_margin(trial.rig, base.optics.zoom_interval(trial), steps=128)[0]
                if all(reachable(i) > .025 for i in range(len(jobs))):
                    break
        da = [sol@np.r_[1., m@dx] for (_, _, sol), m in zip(parts, maps)]
        last, control = x, local
        for fraction in (1., .5, .25, .125, .0625, .03125, .015625):
            x = last+dx*fraction
            local = [q+a*fraction for q,a in zip(control, da)]
            cameras = list(map(updated, range(len(jobs))))
            margin = min(base.optics.disk_margin(c.rig, base.optics.zoom_interval(c), steps=128)[0] for c in cameras)
            if margin > 0.:
                break
        require(margin > 0., ("unsafe lens extrapolation", mode, margin))
        history.append(dict(mode=mode, iteration=k+1, fraction=fraction, optical=optical, margin=margin,
                            max_step=float(np.max(abs(dx))), **dict(zip(base.PARAMS, x))))
        print(mode, k+1, round(x[0], 4), round(margin, 4), fraction, flush=True)
    if mode in ("pivot", "both"):
        require(np.ptp([c.rig[15:18]*j.m for j,c in zip(jobs, cameras)], axis=0).max() < 1.e-9, "pivot tie")
    if mode in ("lens", "both"):
        require(np.ptp([c.rig[BROWN] for c in cameras], axis=0).max() < 1.e-9, "lens tie")
    return cameras, history


def model(jobs, pool, ctx, cfg, out, shared, mode, key):
    folder = out/"solution"/mode
    require(folder.resolve() == folder, "unsafe trial folder")
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/"fit.json"
    paths = [folder/(j.v.name+".npz") for j in jobs]
    if receipt.exists():
        z = read(receipt)
        require(z["key"] == key and z["hashes"] == {p.name:digest(p) for p in paths}, "different trial inputs")
        cameras = [restore(p, j) for p,j in zip(paths, jobs)]
        history = z["history"]
    else:
        policy = "balanced" if mode == "matched" else mode
        cameras, history = fit(jobs, pool, ctx.cfg, policy, shared, cfg["readout_ms"])
        history = [dict(r, mode=mode) for r in history]
        for job, c in zip(jobs, cameras):
            base.save_candidate(job, out, c, mode)
        save_json(receipt, dict(key=key, hashes={p.name:digest(p) for p in paths}, history=history))
    return cameras, history, paths+[receipt]


def solve_key(out, root):
    return dict(parent=digest(out.parent/"panel_depth"/"summary.json"), config=digest(root/"ptz_focal_transfer.json"),
                identity=base.motion.local.source_key(image.profile_sites, image.flanks, image.neighbours,
                          image.reference_floor, image.measurements, image.closest_point, image.investigate,
                          image.classify, image.active_packet),
                model=base.motion.local.source_key(subset, restore, prepare, resolve, anchors, origin, system, fit),
                lens=BROWN)


FACETS = ("outer", "blue", "deck", "yellow")
RISE = (8., 1.5, 16., 21.)


def evidence(job, cfg, out):
    """Use a frozen source mask, before examining any candidate displacement."""
    v, c, g = job.v, job.c, job.g
    d = next(r for r in job.data if r.name == "current")
    ring = v.name == cfg["focus"][0]
    labels = np.array([p["label"] for p in g.paths.values()])[d.pid]
    keep = labels == cfg["outer"] if ring else np.isin(labels, ["board.top", "board.bottom"])
    row = subset(d, keep)
    code = image.facet(labels[keep], row.n)
    require(len(row.j) and np.array_equal(np.unique(code), [0] if ring else [1, 2, 3]), "missing target")
    # Check the deck assignment against provenance, independently of the gradient normal.
    if not ring:
        batch, _, a, _ = next(base.panel.material.packets(v, g, c))
        names, tags, _ = image.material.provenance(v, batch, a)
        i = np.isin(np.array([p["label"] for p in g.paths.values()])[a["path"]], ["board.top", "board.bottom"])
        require(np.array_equal(a["uv"][i], row.uv) and np.array_equal(a["frame"][i], row.j) and
                np.array_equal(names[tags[i]] == "source_ice_facing_edge_of_top_deck", code == 2),
                "deck identification failed")
    sign = image.edge_support(v, g, c, row, "outer" if ring else "rail")
    raw = np.sum(row.n*(row.uv-row.start), axis=1)
    verified = sign[:, 1] > 0.
    multiplier = image.emphasis(raw, verified, code, RISE)
    path = out/(v.name+"_profiles.npz")
    base.house.save(path, frame=row.j, pts=c.pts[row.j], uv=row.uv.astype(np.float32), kind=code,
                    signal=sign.astype(np.float32), multiplier=multiplier.astype(np.float32))
    require(verified.any() and np.all(multiplier[~verified] == 1.), "missing support")
    print(v.name, "verified", int(verified.sum()), "of", len(row.j), flush=True)
    return SimpleNamespace(row=row, signal=sign, verified=verified, code=code, scale=multiplier,
                           keep=keep, path=path)


def weighted(job, witness):
    if witness is None:
        return guard_exteriors(job)
    current = next(r for r in job.data if r.name == "current")
    weight = current.weight.copy()
    weight[witness.keep] *= witness.scale
    update = SimpleNamespace(**dict(vars(current), weight=weight))
    return SimpleNamespace(**dict(vars(job), data=[update if r is current else r for r in job.data]))


def joint_key(key):
    return dict(key, rise=list(RISE), focus=base.motion.local.source_key(evidence, weighted, guard_exteriors, image.edge_support,
                                                                        image.facet, image.emphasis))


def guard_exteriors(job):
    """Protect a reread side only at exposures with repeated, separated confirmations."""
    repair = {r["pid"] for r in job.scans if r.get("action") == "reread"}
    if not repair:
        return job
    groups = {}
    for r in job.scans:
        if r["valid"] and r["pid"] in repair:
            groups.setdefault((r["pid"], r["frame"]), []).append(r["y"])
    live = [(p, j) for (p, j), y in groups.items() if len(y) >= 2 and np.ptp(y) >= 5.]
    data = []
    for row in job.data:
        if row.name in ("current", "exterior"):
            weight = row.weight.copy()
            valid = np.isin(row.pid*len(job.c.pts)+row.j, [p*len(job.c.pts)+j for p,j in live])
            weight[valid] *= 3.
            row = SimpleNamespace(**dict(vars(row), weight=weight))
        data.append(row)
    return SimpleNamespace(**dict(vars(job), data=data))


def companion(job, cfg, out):
    """Verify the simultaneous ice witnesses, at their original locations and assigned materials."""
    cur = next(r for r in job.data if r.name == "current")
    labels = np.array([p["label"] for p in job.g.paths.values()])[cur.pid]
    data = {}
    for target, kind in zip(cfg["companion"], ("outer", "stripe"), strict=True):
        keep = labels == target
        d = subset(cur, keep)
        require(len(d.j) > 0, "missing ice witness")
        signal = (image.edge_support(job.v, job.g, job.c, d, kind) if kind == "outer" else
                  image.stripe_signal(job.v, job.c, d))
        verified = signal[:, 1] > 0.
        error = np.sum(d.n*(d.uv-d.start), axis=1)
        scale = image.emphasis(error, verified, np.zeros(len(d.j), int), [3.])
        require(verified.any(), "no independent ice gradients")
        path = out/(job.v.name+"_"+kind+".npz")
        base.house.save(path, pts=job.c.pts[d.j], frame=d.j, uv=d.uv.astype(np.float32), label=target,
                        signal=signal.astype(np.float32), multiplier=scale.astype(np.float32))
        data[target] = SimpleNamespace(row=d, signal=signal, scale=scale, verified=verified, path=path, keep=keep)
    return data


def combine(job, proofs):
    cur = next(r for r in job.data if r.name == "current")
    weight = cur.weight.copy()
    covered = np.zeros(len(weight), bool)
    for proof in proofs.values():
        require(not covered[proof.keep].any() and np.array_equal(cur.uv[proof.keep], proof.row.uv) and
                np.array_equal(cur.j[proof.keep], proof.row.j), "duplicate or shifted gradient")
        covered[proof.keep] = True
        weight[proof.keep] *= proof.scale
    new = SimpleNamespace(**dict(vars(cur), weight=weight))
    return SimpleNamespace(**dict(vars(job), data=[new if r is cur else r for r in job.data]))


def paired_models(jobs, masks, ice, cfg):
    rail = cfg["focus"][1]
    for job in jobs:
        current = weighted(job, masks.get(job.v.name))
        if job.v.name == rail:
            current = combine(current, ice)
        yield current


def pair_key(key, mode):
    return dict(joint_key(key), mode=mode, ice=base.motion.local.source_key(
                companion, image.stripe_signal, combine, paired_models, model))


MODES = ("untied", "lens", "pivot", "both", "balanced", "matched", "adaptive")
EVAL = ("working", "prior", *MODES)
REPLAY = ("working", "control", "previous", "prior", "adaptive", "balanced", "matched")


def rename(records):
    modes = dict(zip(base.COLUMNS, REPLAY))
    def rename_key(s):
        name, delim, end = s.partition("_")
        return modes.get(name, name)+delim+end
    return [{rename_key(k):v for k,v in row.items()} for row in records]


def by_zoom(job, modes, cfg):
    """Freeze bins by the original fx. Neither a zoom update nor a tie can redistribute the sample."""
    current = next(r for r in job.data if r.name == "current")
    fx = job.c.pose(job.g.core, job.c.time)["fx"]
    index = np.searchsorted(cfg["bands"], fx, side="right")
    trial = [job.c, job.prior_camera]+[modes[k] for k in MODES]
    err = base.residuals(current, trial).astype(np.float32)
    values = {}
    for band in np.unique(index):
        for i, group in enumerate(("ice", "rail", "print")):
            mask = (index[current.j] == band) & (current.group == i)
            if mask.any():
                values[int(band), group] = (np.unique(current.j[mask]).size, err[mask])
    return values


def zoom_rows(jobs, parts, cfg):
    bounds = [0, *cfg["bands"], ""]
    for field in ("all", "pg", "name"):
        groups = sorted({getattr(j.v, field, "all") for j in jobs})
        for label in groups:
            use = [d for j,d in zip(jobs, parts) if getattr(j.v, field, "all") == label]
            for band, group in sorted(set().union(*use)):
                frames, data = zip(*(d[band, group] for d in use if (band, group) in d))
                row = dict(group=label, low=bounds[band], high=bounds[band+1], material=group,
                           shots=len(data), exposures=sum(frames))
                yield base.score(row, np.vstack(data), EVAL)


def focus_rows(job, proof, modes):
    cams = [job.c, job.prior_camera]+[modes[k] for k in MODES]
    name = job.v.name
    if proof is not None:
        r = proof.row
        errors = base.residuals(r, cams)
        groups = {FACETS[i]:proof.code == i for i in np.unique(proof.code)}
        if "outer" in groups:
            # Split by normal direction, independent of the size or sign of any residual.
            groups["outer_oblique"] = abs(r.n[:, 0]) > .13
            groups["outer_flat"] = ~groups["outer_oblique"]
        for target, group in groups.items():
            for mask, domain in ((group, "raw"), (group & proof.verified, "verified")):
                if not mask.any():
                    continue
                row = dict(name=name, target=target, domain=domain, exposures=len(np.unique(r.j[mask])))
                yield base.score(row, errors[mask], EVAL)
                if domain == "verified":
                    # Signed subpixel location measured from the original UV. Kept out of the fit.
                    delta = proof.signal[mask, 2, None]
                    yield base.score(dict(row, domain="gradient_peak"), errors[mask]+delta, EVAL)
    for feature, readings, z in base.outlines(job, cams):
        yield base.score(dict(name=name, target=feature, domain="outside",
                              exposures=len({r["frame"] for r in readings})), z, EVAL)


def source_rows(job, modes, out):
    """Same-index UV comparison before and after reassignment, including every untrusted position."""
    z = arrays(out/"source.npz")
    d = {k[5:]:v for k,v in z.items() if k.startswith("data_")}
    reason = z["verdict"]
    move = reason == "rebind"
    active = np.isin(reason, ["control", "retain", "corroborated", "rebind"])
    cams = [job.c, job.prior_camera]+[modes[k] for k in MODES]
    for alt in (False, True):
        pid, s = d["path"].copy(), d["s"].copy()
        if alt:
            pid[move], s[move] = d["candidate"][move], d["candidate_s"][move]
        a = dict(frame=d["frame"], path=pid, uv=d["xy"], weight=np.ones(len(s)),
                 fixed=np.zeros(len(s), bool), keep=np.ones(len(s), bool))
        row = base.sample(job.g, job.c, a, s, "ledger", job.m, job.v.settings["house"])
        errors = base.residuals(row, cams)
        for group in ("all", "active", "moved", "inactive"):
            if alt and group not in ("active", "moved"):
                continue
            mask = {"all":np.ones(len(s), bool), "active":active, "moved":move, "inactive":~active}[group]
            for p in np.unique(d["path"][mask]):
                use = mask & (d["path"] == p)
                yield base.score(dict(original=d["labels"][p], binding="trial" if alt else "original", group=group,
                                      exposures=np.unique(row.j[use]).size), errors[use], EVAL)


def batch_metrics(tested, jobs):
    selected = [r for r in tested if r[0]["name"] in jobs]
    return [row for row in base.metrics(selected) if row["group"] in {"all", *(j.v.pg for j in jobs.values())}]


def check_reports(tested, metrics, out, jobs):
    current = {(r["group"], r["target"]):r for r in metrics}
    count = 0
    for r in base.motion.base.corners.read_rows(out.parent/"panel_depth"/"metrics.csv"):
        if r["target"].startswith(("fit_", "border_", "depth_")):
            continue
        new = current[r["group"], r["target"]]
        require(new["n"] == int(r["n"]) and abs(new["shared_p95"]-float(r["pooled_p95"])) < 3.e-5,
                ("prior replay mismatch", r["group"], r["target"]))
        count += 1
    require(count and len(jobs) == sum(r[0]["name"] in jobs for r in tested), "incomplete previous comparison")
    return count


def execute(views, root, out, cfg, workers, key):
    ctx = base.context(root, out, read(root/"ptz_panel_depth.json"))
    prior = read(out.parent/"panel_depth"/"summary.json")
    require(cfg["readout_ms"] == prior["readout_ms"]["pooled"], "changed timing reference")
    before = read(out.parent/"panel_blur"/"summary.json")
    ctx.reference = base.motion.base.corners.read_rows(out.parent/"panel_blur"/"metrics.csv")
    selected = [v for v in views if v.mount == ctx.cfg["mount"]]
    names = [v.name for v in selected]
    first = cfg["review"]["shot"]
    require({first, *cfg["focus"]} <= set(names) and len(set(names)) == len(names) and
            {v.pg for v in views} == {v.pg for v in selected}, "incomplete focal cohort")
    files = [out/"identities.csv", out/"source.npz"]
    history, rig, focus = [], [], []
    masks = {}
    trials = {name:{} for name in names}
    with ThreadPoolExecutor(workers) as pool:
        jobs = list(pool.map(lambda v:prepare(v, ctx, cfg, out), selected))
        by_name = dict(zip(names, jobs))
        shared = anchors(jobs)
        for mode in MODES:
            if mode == "balanced":
                ids = cfg["focus"]
                masks = dict(zip(ids, pool.map(lambda k:evidence(by_name[k], cfg, out), ids)))
                files.extend(p.path for p in masks.values())
                current = [weighted(j, masks.get(j.v.name)) for j in jobs]
                trial_key = joint_key(key)
            elif mode in ("matched", "adaptive"):
                if mode == "matched":
                    ice = companion(by_name[cfg["focus"][1]], cfg, out)
                    files.extend(p.path for p in ice.values())
                current = list(paired_models(jobs, masks, ice, cfg))
                trial_key = pair_key(key, mode)
            else:
                current, trial_key = jobs, key
            cameras, log, paths = model(current, pool, ctx, cfg, out, shared, mode, trial_key)
            files.extend(paths)
            history.extend(log)
            for job, cam in zip(jobs, cameras):
                trials[job.v.name][mode] = cam
                rig.append(base.rig_report(job, cam, mode))
            print("physical trial", mode, "ms", log[-1]["readout_ms"], flush=True)
        jac = [base.physical_check(by_name[k], trials[k]["adaptive"]) for k in (first, *cfg["focus"])]
        require(max(x for r in jac for k,x in r.items() if k != "name") < .001, "physical derivative mismatch")
        for name in (first, *cfg["focus"]):
            focus.extend(focus_rows(by_name[name], masks.get(name), trials[name]))
        rail = cfg["focus"][1]
        cams = [by_name[rail].c, by_name[rail].prior_camera]+[trials[rail][m] for m in MODES]
        for target, proof in ice.items():
            err = base.residuals(proof.row, cams)
            for domain, use in (("raw", np.ones(len(err), bool)), ("verified", proof.verified)):
                row = dict(name=rail, target=target, domain=domain, exposures=len(np.unique(proof.row.j[use])))
                focus.append(base.score(row, err[use], EVAL))
        ledger = list(source_rows(by_name[first], trials[first], out))
        zoom = list(pool.map(lambda j:by_zoom(j, trials[j.v.name], cfg), jobs))
        bands = list(zoom_rows(jobs, zoom, cfg))
        del zoom
        tables = dict(identification=ledger, focus=focus, focal=bands, rig=rig, history=history, jacobian=jac)
        for k, records in tables.items():
            path = out/(k+".csv")
            csv_file(path, records)
            files.append(path)

        def replay(v):
            job = by_name.get(v.name)
            test = None
            if job is not None:
                cams = dict(trials[v.name], prior=job.prior_camera)
                test = [cams[k] for k in REPLAY[3:]]
            return base.audit(v, out, job, test, ctx)

        print("replay source and midpoints", len(views), flush=True)
        tested = list(pool.map(replay, views))
    metrics = list(base.metrics(tested))
    totals = base.validate(tested, before, ctx, metrics, by_name)
    totals["prior_checks"] = check_reports(tested, metrics, out, by_name)
    totals["zero_precision"] = totals.pop("upstream_zero")
    totals["upstream_zero"] = prior["totals"]["upstream_zero"]
    totals["verified"] = {k:int(p.verified.sum()) for k,p in masks.items()}
    totals["companion"] = {k:int(p.verified.sum()) for k,p in ice.items()}
    tables = dict(metrics=metrics, secondary=batch_metrics(tested, by_name), clock=[r for r, _, _ in tested],
                  outside=[r for _,_,(rows,_) in tested for r in rows], drift=[r for _,_,(_,rows) in tested for r in rows],
                  exteriors=[r for j in jobs for r in j.scans if r["valid"]])
    for k, rows in tables.items():
        path = out/(k+".csv")
        csv_file(path, rename(rows))
        files.append(path)
    return dict(totals=totals, identities=by_name[first].review, field_fixed=True, registered=False,
                readout_ms={r["mode"]:r["readout_ms"] for r in history},
                anchor_brown=shared[0].tolist(), anchor_pivot_m=shared[1].tolist()), files


def run(args):
    cv2.setNumThreads(1)
    root = args.spec.resolve().parent
    base.run(args)
    views, ref = base.motion.local.view_pool(args)
    out = (ref/"opening_joint"/"separation").resolve()/"focal_transfer"
    require(out.resolve() == out and (out/"solution").resolve() == out/"solution", "invalid trial path")
    out.mkdir(exist_ok=True)
    cfg = read(root/"ptz_focal_transfer.json")
    require(cfg["schema"] == "rinkspace.ptz-focal-transfer/1", "wrong transfer version")
    key = solve_key(out, root)
    stamp = dict(key, session=digest(Path(__file__)), review=digest(Path(image.__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        report = read(receipt)
        require(report["key"] == stamp and all(digest(out/k) == h for k,h in report["hashes"].items()),
                "changed transfer evidence")
    else:
        report, files = execute(views, root, out, cfg, args.workers, key)
        save_json(receipt, dict(key=stamp, hashes={p.relative_to(out).as_posix():digest(p) for p in files}, **report))
    print("focal verification", report["totals"], report["readout_ms"], flush=True)
    return 0
