"""Check directional blur on a repeated print before a new joint PTZ trial."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import ptz_panel_recovery as recovery, ptz_panel_join as joint, ptz_panel_motion as motion
from ..review import ptz_panel_blur as image
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def rectangles(v, g, c, out, plan, data, cuts, source):
    task = image.schedule(g, c, plan, data, cuts)
    if task is None:
        return
    path = out/"crops"/(v.name+".npz")
    key = dict(**task, previous=digest(source), sampler=motion.local.source_key(
        image.schedule, image.capture, image.panel.edges.occlusions, image.panel.edges.footprint, image.frames))
    if not path.exists():
        joint.house.save(path, **key, **image.capture(v, c, task))
    cache = arrays(path)
    require(all(np.array_equal(cache[k], value) for k, value in key.items()), "changed image rectangle")
    return cache


def alternate(c, milliseconds):
    rig = c.rig.copy()
    rig[37] = milliseconds*.001
    return replace(c, rig=rig)


def centred(values, ratios, groups):
    """Remove one unknown reference tilt per upright/reference pair, accounting for scale."""
    out = values.copy()
    for group in np.unique(groups):
        ii = groups == group
        w = ratios[ii, None]
        out[ii] -= w*np.median(values[ii]/w, axis=0)
    return out


def witnesses(v, g, c, ledger, label, alternatives):
    """Independent printed uprights. No position or tilt from the tested artwork enters this check."""
    use = ((ledger["reason"] == "accepted") & (ledger["panel"] != label) &
           (ledger["fractional_ok"] == 1) & (ledger["fractional"] <= 1.))
    ref, path = ledger["reference"][use], ledger["pid"][use]
    if not len(path):
        return []
    _, group, counts = np.unique(np.c_[ref, path], axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    ok = counts[group] >= 4
    if not ok.any():
        return []
    ix = np.flatnonzero(use)[ok]
    path, group = path[ok], group[ok]
    j = np.repeat(ledger["frame"][ix], 2)
    ratio = ledger["ratio"][ix].astype(float)
    paths, points, *_ = motion.image.sweep.inventory(g)
    which = {pid:k for k,pid in enumerate(paths)}
    xyz = points[[which[p] for p in path], ::-1][:, [3, 13]].reshape(-1, 3)

    def position(cam):
        q = cam.project(g.core, j, xyz)
        require(not q["status"].any(), "lost upright during timing check")
        return q["uv"].reshape(-1, 2, 2)

    start = position(c)
    tangent = start[:, 1]-start[:, 0]
    slope = tangent[:, 0]/tangent[:, 1]
    obs = ledger["lower"][ix].astype(float)-ledger["upper"][ix]
    values = [obs]
    for camera in alternatives.values():
        change = np.diff(position(camera)-start, axis=1)[:, 0]
        values.append(obs-change[:, 0]+slope*change[:, 1])
    check = centred(np.column_stack(values), ratio, group)
    keys = ["working", *alternatives]
    for key, subset in [("all", np.ones(len(ix), bool)), ("fast", abs(ledger["speed"][ix]) >= 9.)]:
        if not subset.any():
            continue
        row = dict(name=v.name, pg=v.pg, mount=v.mount, motion=key, rig_ms=1000*c.rig[37],
                   n=int(subset.sum()), references=int(len(np.unique(group[subset]))))
        for name, col in zip(keys, np.abs(check[subset]).T):
            row[name+"_median"], row[name+"_p95"] = np.percentile(col, [50, 95])
        yield row


def slope_change(cuts, mask, values, span):
    y = cuts.uv[mask, 1]
    return float(image.panel.tr.slope(y, values[mask], .48*np.ptp(y))*span)


def inspect(v, out, plan, config):
    """Inspect all measurable high-speed QR sides. No residual threshold selects the sample."""
    label = plan["instance"]
    source = out.parent/"panel"/"native"/(v.name+"_"+label+".npz")
    if not source.exists():
        return []
    data = arrays(source)
    g, c, cm, _ = joint.setup(v, out)
    cuts = joint.transects(v, g, c, cm, data, plan, config)
    cache = rectangles(v, g, c, out, plan, data, cuts, source)
    if cache is None:
        return []
    ok = np.array(["y"+str(k) in cache for k in range(len(cache["idx"]))])
    slow = np.flatnonzero(ok & ~cache["fast"])
    plane = image.panel.Plane.create(g, label)
    pattern = image.panel.sections(g, plane, label, plan, v.w["metres"])
    where = data["idx"].searchsorted(cache["idx"])
    uv, sl, sc, _ = image.panel.geometry(g, c, pattern, cache["idx"], v.w["metres"])
    chroma = arrays(out.parent/"joint_panel"/"scans"/(v.name+"_qr.npz"))
    require(np.array_equal(chroma["pts"][where], cache["pts"]), "changed colour grid")
    observed = cuts.error+motion.displacement(cuts, cm, np.zeros(len(joint.PARAMS)))
    sides = ("qr_left", "qr_right")
    records = []
    for k in np.flatnonzero(cache["fast"]):
        j = cache["idx"][k]
        notes, repeat = {}, None
        if len(slow) and ok[k]:
            # Use the slowest fully visible reference with both sides directly measured.
            pool = [i for i in slow if all(((cuts.part == side) & (cuts.j == cache["idx"][i])).any()
                                           for side in sides)]
            if pool:
                h = min(pool, key=lambda i:np.linalg.norm(cache["velocity"][i]))
                result = image.register(cache, h, k)
                if result is not None:
                    notes, sharp, blurred = result
                    others = [i for i in pool if abs(cache["idx"][i]-cache["idx"][h]) >= 2]
                    if others:
                        alt = min(others, key=lambda i:np.linalg.norm(cache["velocity"][i]))
                        repeat = image.register(cache, alt, k)
        for side, code in enumerate(sides):
            mask = (cuts.part == code) & (cuts.j == j)
            if not mask.any():
                continue
            y = cuts.uv[mask, 1]
            span = float(np.ptp(y))
            row = dict(name=v.name, pg=v.pg, mount=v.mount, frame=int(j), pts=int(c.pts[j]),
                       feature=code, speed=cache["velocity"][k, 0], rig_ms=1000*c.rig[37], span=span,
                       raw=slope_change(cuts, mask, observed, span), status="unresolved" if ok[k] else "masked")
            records.append(row)
            if not notes:
                continue
            ref = cache["idx"][h]
            ref_mask = (cuts.part == code) & (cuts.j == ref)
            group = pattern[0][code]
            grid = uv[k, group]
            ratio = np.median(sc[k, group, 0]/sc[h, group, 0])
            factor = span/np.ptp(grid[:, 1])*.8
            base = slope_change(cuts, ref_mask, observed, np.ptp(uv[h, group, 1]))*ratio*factor/.8
            row.update(notes, status="measured", reference=int(c.pts[ref]), ratio=ratio, reference_px=base,
                       ref_span=np.ptp(uv[h, group, 1])*factor/.8,
                       texture_px=notes["texture"]*factor, margin_px=notes[code[3:]]*factor,
                       opposite_px=notes["left" if side else "right"]*factor)
            if repeat is not None:
                replay = repeat[0]
                alt_ref = cache["idx"][alt]
                alt_mask = (cuts.part == code) & (cuts.j == alt_ref)
                scale = np.median(sc[k, group, 0]/sc[alt, group, 0])
                offset = slope_change(cuts, alt_mask, observed, np.ptp(uv[alt, group, 1]))*scale*factor/.8
                row.update(repeat_pts=int(c.pts[alt_ref]), repeat_cc=replay["texture_cc"],
                           repeat_margin=offset+replay[code[3:]]*factor, repeat_texture=offset+replay["texture"]*factor)
                if replay["texture_cc"] >= .9 and max(replay["texture_test"], replay[code[3:]+"_test"]) <= .8:
                    row["repeat_error"] = max(abs(row["repeat_margin"]-base-row["margin_px"]),
                                              abs(row["repeat_texture"]-base-row["texture_px"]))
            colour = image.blue(chroma["values"][where, side*17:(side+1)*17],
                                data["safe"][where, group], h, k, ratio)
            row["colour_px"] = None if colour is None else colour*span/(grid[13, 1]-grid[3, 1])
            if not side:
                outer = pattern[0]["left"]
                blue = image.blue(data["chroma"][where, outer], data["safe"][where, outer], h, k,
                                  np.median(sc[k, outer, 0]/sc[h, outer, 0]))
                heights = uv[k, outer, 1]
                row["outer_blue_px"] = None if blue is None else blue*span/(heights[13]-heights[3])
            use = (grid[:, 1] >= y.min()-1.e-6) & (grid[:, 1] <= y.max()+1.e-6)
            for key, img in (("sim_sharp", sharp), ("sim_blur", blurred)):
                hit = image.replay_peak(img, grid-cache["lo"][k], sl[k, group], sc[k, group, 0],
                                        -1 if side else 1, use)
                row[key+"_hits"] = int(np.isfinite(hit).sum())
                row[key] = image.differential(grid[:, 1], hit, span, sc[k, group, 0])
            if row["sim_sharp"] is not None and row["sim_blur"] is not None:
                row["sim_bias"] = row["sim_blur"]-row["sim_sharp"]
    for item in records:
        item["precision"], item["reason"] = image.precision(item, config["contrast_sigma_px"])
    return records


def time_response(v, g, c, cm, K, B, moved, folder, spec, risk, baseline):
    """Profile a finite timing perturbation on the original spline and the restored anchor weights."""
    house = joint.house
    change = np.zeros(K.shape[0])

    def add(gf, a, station):
        if not len(station):
            return 0
        xyz, tangent, mark = house.support(gf, a, station, v.settings["house"])
        for first in range(0, len(station), house.ROW_BATCH):
            sl = slice(first, first+house.ROW_BATCH)
            frame = a["frame"][sl]
            uv, time, jac, _, spatial = house.response(c, gf, frame, xyz[sl], mark[sl], v.w["metres"])
            projected = moved.project(gf.core, frame, xyz[sl])
            require(not projected["status"].any(), "missing timing probe")
            normal = -motion.base.depth.anchors.normalize(np.einsum("nij,nj->ni", spatial, tangent[sl]))
            fixed = a["fixed"][sl]
            normal[fixed] = [1., 0.]
            ii = np.r_[np.arange(len(time)), np.flatnonzero(fixed)]
            normal = np.vstack((normal, np.tile([0., 1.], (fixed.sum(), 1))))
            residual = np.sum(normal*(a["uv"][sl]-uv)[ii], axis=1)
            shift = np.sum(normal*(projected["uv"]-uv)[ii], axis=1)
            weight = a["weight"][sl][ii]
            trust = weight**2/np.hypot(1., residual*weight/2.)*np.where(mark[sl][ii], 1., 2.)
            A = house.local_design(c, time[ii], np.einsum("ni,nij->nj", normal, jac[ii]), B)
            change[:] -= A.T@(shift*trust)
        return len(station)

    decisions = joint.arc.decisions(v, folder/"identity", risk)
    total = added = 0
    for batch, gf, a, st in joint.material.packets(v, g, c):
        if batch in decisions:
            ii, update, station, _ = joint.material.revised(a, st, c, decisions[batch])
            keep = np.ones(len(st), bool)
            keep[ii] = False
            # Some legacy rows already have zero precision in the restored system.
            # Include them in the source ledger, with the same zero derivative here.
            require(len(station) <= len(ii), "unexpected extra identity rows")
            total += add(gf, update, station)+len(ii)-len(station)
            a, st = motion.base.depth.subset(a, keep), st[keep]
        total += add(gf, a, st)
    prev = folder/"arc_scale"
    name = v.name+".npz"
    if (prev/"native"/name).exists():
        packet, st = joint.arc.fresh_packet(g, spec, arrays(prev/"rays"/name), arrays(prev/"native"/name))
        added = add(g, packet, st)
    require(total == int(baseline["rows"]) and added == int(baseline["added"]), "changed row count")
    update = B@splu(K.tocsc()).solve(change)
    require(np.isfinite(update).all(), "invalid timing response")
    return replace(moved, ctrl=cm.ctrl+update.reshape(cm.ctrl.shape))


def discount(linked, cuts, records):
    """Change only the additional slope precision. Correlated motion and every original pixel stay intact."""
    weights = {(r["feature"], r["frame"]):r["precision"] for r in records}
    if not weights:
        return linked
    require(len(weights) == len(records), "duplicate slope check")
    op = joint.incidence(cuts)
    ids = op.indices[op.indptr[:-1]]
    keys = list(zip(cuts.part[ids], cuts.j[ids]))
    require(weights.keys() <= set(keys), "missing slope")
    A, D, y = linked
    w = np.ones(len(y))
    w[:len(ids)] = np.sqrt([weights.get(k, 1.) for k in keys])
    require((w > 0.).all() and (w <= 1.).all(), "invalid contrast precision")
    return sparse.diags(w)@A, w[:, None]*D, w*y


def build(v, out, root, spec, risk, plan, config, records, timing, profiles, affected):
    _, target = motion.pairs(v, out, plan)
    # The preceding recovery stage changes only its explicitly verified material packets.
    if v.name in affected:
        require(timing is None and not records, "timing would need revised anchor packets")
        cfg = read(root/"ptz_panel_recovery.json")
        c, data, _ = recovery.requests(v, out, plan, cfg, profiles.get(v.name), root)
        source = out.parent/"panel_recovery"
        require((source/"profiles"/(v.name+".npz")).exists(), "missing sealed profiles")
        recovery.image.assess(data, *recovery.collect(v, source, data, c))
        trials, _ = recovery.system(v, out, spec, risk, plan, config, target, data, cfg["duplicate_px"])
        return dict.fromkeys(VERSIONS, trials["current"]), target, sum(r["add"] for r in data)
    if timing is None and not records:
        fit = motion.block(v, out, spec, risk, plan, config, target)
        return dict.fromkeys(VERSIONS, fit), target, 0

    g, c, cm, block = joint.setup(v, out)
    K, B, rows = joint.restored(v, g, c, cm, block, out.parent, spec, risk, plan, config)
    path = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
    native = arrays(path) if path.exists() else None
    fixed = joint.transects(v, g, c, cm, native, plan, config) if native is not None else None
    systems = {}
    for ms, raw, weighted in ((None, "previous", "blur"), (timing, "timing", "combined")):
        if raw == "timing" and ms is None:
            systems[raw], systems[weighted] = systems["previous"], systems["blur"]
            continue
        cam = cm if ms is None else time_response(v, g, c, cm, K, B, alternate(c, ms),
                                                  out.parent, spec, risk, block)
        cuts = fixed
        if ms is not None and fixed is not None:
            # A change in row time must not reselect transects or move the measured pixel.
            zero = np.zeros(len(joint.PARAMS))
            cuts = copy(fixed)
            cuts.error = fixed.error+motion.displacement(fixed, cm, zero)-motion.displacement(fixed, cam, zero)
        linked = motion.contrasts(v, g, c, cam, B, plan, config, cuts, target)
        factors = [joint.factors(r, c, cam, v.w["metres"], B) for r in rows]
        for key in (raw, weighted):
            if key == weighted and not records:
                systems[key] = systems[raw]
                continue
            op = linked if key == raw else discount(linked, cuts, records)
            fit = joint.eliminate(K, factors, op, config["contrast_sigma_px"])
            fit["response"] = (B@fit["response"]).reshape(*cm.ctrl.shape, -1)
            fit["response"][:, :, 0] += cam.ctrl-cm.ctrl
            systems[key] = fit
    return systems, target, 0


VERSIONS = ("previous", "blur", "timing", "combined")
# Pack the comparison into the established audit routines, which use a fixed column layout.
# The first two cameras remain working and continuous control as required by audit_cuts/clock.
TRIALS = (("previous", "ptz"), ("previous", "split"), ("blur", "split"), ("timing", "ptz"),
          ("timing", "split"), ("combined", "ptz"), ("combined", "split"))
COLUMNS = ("working", "control", *(key+"_"+model for key, model in TRIALS))


def named(row):
    # Translate only whole column names or the suffixes emitted by joint.metrics and joint.clock.
    columns = {src+s:dst+s for src, dst in zip(joint.MODES, COLUMNS)
               for s in ("", "_median", "_p95", "_px", "_mid", "_panel", "_panel_mid")}
    return {columns.get(k, k):val for k,val in row.items()}


def comparison(c, cm, systems, solutions, timing):
    require(len(COLUMNS) == len(joint.MODES) and joint.MODES[:2] == COLUMNS[:2], "audit layout changed")
    cameras = [c, cm]
    fields = [np.zeros(len(joint.PARAMS))]*2
    for key, model in TRIALS:
        camera = cm
        if systems is not None:
            response = systems[key]["response"]
            camera = replace(cm, ctrl=cm.ctrl+response@np.r_[1., solutions[key][model]])
        if key in ("timing", "combined") and timing is not None:
            camera = alternate(camera, timing)
        cameras.append(camera)
        fields.append(solutions[key][model])
    return cameras, dict(zip(joint.MODES, fields))


def relative(v, g, c, cameras, result, target, plan, config):
    sites = motion.paired_sites(g, c, v.w["metres"], plan, config, target)
    links = target[1]
    M, _ = motion.relative_matrix(links)
    obs = np.concatenate([link.shift for link in links])
    src = np.vstack([link.shift+link.ratio*link.anchor for link in links])
    pred = np.column_stack([motion.displacement(sites, cam, d) for cam, d in zip(cameras, result.values())])
    direct = (obs[:, None]-M@pred).reshape(len(links), 2, -1)
    absolute = src[:, :, None]-pred.reshape(len(links), 4, -1)[:, :2]
    features = np.array([link.part for link in links])
    groups = {}
    for key in np.unique(features):
        use = features == key
        groups["relative_"+key] = direct[use].reshape(-1, len(cameras))
        ok = use & np.isfinite(src).all(1)
        if ok.any():
            groups["inferred_"+key] = absolute[ok, 1]-absolute[ok, 0]
    return groups


def compare_native(c, row, cameras, result, records):
    """Compare native angular differences on the same height interval, without an inferred absolute target."""
    if not records:
        return
    prediction = np.column_stack([motion.displacement(row, cam, d) for cam, d in zip(cameras, result.values())])
    for r in records:
        if r["status"] != "measured":
            continue
        mask = row.part == r["feature"]
        at = mask & (row.j == r["frame"])
        ref = mask & (c.pts[row.j] == r["reference"])
        y, z = row.uv[at, 1], row.uv[ref, 1]
        # The two curves sample the same fractions of the printed height.
        require(abs(r["span"]-np.ptp(y)) < 1.e-8, "changed physical support")
        a = image.panel.tr.slope(y, prediction[at], .48*np.ptp(y))*r["span"]
        b = image.panel.tr.slope(z, prediction[ref], .48*np.ptp(z))
        # Convert reference slope to the target's physical interval using the projected height ratio.
        move = a-b*r["ratio"]*r["ref_span"]
        for name, delta in zip(COLUMNS, move):
            r[name+"_shift"] = delta
            r[name+"_texture"] = r["texture_px"]-delta
            r[name+"_margin"] = r["margin_px"]-delta
            if r["colour_px"] is not None:
                r[name+"_colour"] = r["colour_px"]-delta


def audit(v, out, jobs, records, solutions, timing, plan, config):
    g, c, cm, b = joint.setup(v, out)
    systems, target, _ = jobs.get(v.name, (None, None, 0))
    cameras, result = comparison(c, cm, systems, solutions, timing)
    info = dict(name=v.name, pg=v.pg, mount=v.mount)
    clock = named(joint.clock(info, g, b, cameras, v.w["metres"], plan, config, result))
    clock.update(rig_ms=c.rig[37]*1000., trial_ms=cameras[-1].rig[37]*1000.)
    scores, samples, external = {}, [], []
    if timing is not None:
        ledger = arrays(out.parent/"panel_motion"/"sides"/(v.name+".npz"))
        external = list(witnesses(v, g, c, ledger, plan["instance"], dict(zip(COLUMNS[1:], cameras[1:]))))
    if systems is not None:
        for batch, gf, a, st in joint.house.packets(v, g, c):
            if batch == "current" and (timing is not None or systems["previous"]["n"] or np.any(systems["previous"]["Q"])):
                scores.update(joint.other(gf, c, a, st, plan["instance"], cameras))
            ix = joint.select(gf, a, plan["instance"])
            if len(ix):
                source = joint.original(v, gf, c, a, st, ix, plan, config, batch)
                scores.update(joint.audit_source(source, cameras, result))
        path = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
        if path.exists():
            row = joint.transects(v, g, c, cm, arrays(path), plan, config)
            if row is not None:
                checks, samples = joint.audit_cuts(row, cameras, result, info)
                scores.update(checks)
                compare_native(c, row, cameras, result, records)
        if target:
            scores.update(relative(v, g, c, cameras, result, target, plan, config))
    return (clock, scores, [named(s) for s in samples]), external


GRID = tuple(range(0, 20))


def choose_timing(views, out, plan, pool):
    """Fit the common readout on non-target uprights only. Aggregate within each shot first."""
    def sample(v):
        c, g = v.camera(), joint.field(v.w)
        g.core.motion_projection_threads = 1
        ledger = arrays(out.parent/"panel_motion"/"sides"/(v.name+".npz"))
        cams = {"ms"+str(h):alternate(c, h) for h in GRID}
        return list(witnesses(v, g, c, ledger, plan["instance"], cams))

    rows = [r for table in pool.map(sample, views) for r in table]
    fast = [r for r in rows if r["motion"] == "fast"]
    if not fast:
        return None, rows
    def objective(ms):
        return np.average([r["ms"+str(ms)+"_median"] for r in fast], weights=[r["n"] for r in fast])
    return min(GRID, key=objective), rows


def verify(reference, previous, metrics, tested, blocks, jobs, clips):
    totals = {k:sum(t[k] for t, _, _ in tested) for k in ("rows", "added", "frames", "middle", "visible", "visible_mid")}
    links = sum(len(target[1]) for _, target, _ in jobs.values() if target)
    totals.update(shots=len(tested), programmes=len({r["pg"] for r, _, _ in tested}), clips=len(clips),
                  contrasts=sum(len(r) for _, _, r in tested), links=links,
                  archive=sum(len(z.get("archive", [])) for _, z, _ in tested),
                  source=sum(len(z.get("source", [])) for _, z, _ in tested))
    require(totals == reference["totals"] and sum(n for _, _, n in jobs.values()) == reference["recovery"]["add"],
            "lost upstream observation or clock")
    require(all(sum(b["n"] for b in work.values()) == totals["contrasts"]+2*links for work in blocks.values()),
            "lost motion or contrast")
    current = {(r["group"], r["target"]):r for r in metrics}
    for old in previous:
        # Timing affects the entire mount. Its comparison population includes additional shots.
        if old["target"] in ("ice", "rail", "other_print"):
            continue
        row = current[old["group"], old["target"]]
        require(row["n"] == int(old["n"]) and abs(row["previous_split_p95"]-float(old["split_p95"])) < 1.e-6,
                ("baseline mismatch", old["target"], old["group"]))
    return totals


def execute(views, root, out, plan, config, workers):
    source = out.parent/"panel_recovery"
    before = read(source/"summary.json")
    previous = motion.base.corners.read_rows(source/"metrics.csv")
    profiles = read(root/"ptz_panel_motion.json")["archive_profiles"]
    affected = {r["name"] for r in motion.base.corners.read_rows(source/"recovery.csv")}
    spec = read(root/"ptz_arc_scale.json")
    risks = motion.base.risks_by_shot(out.parent/"identity")
    used = {r["group"] for r in previous if r["target"] == "source"}
    timing, curves = {}, []
    with ThreadPoolExecutor(workers) as pool:
        records = dict(zip([v.name for v in views], pool.map(lambda v:inspect(v, out, plan, config), views)))
        for mount in sorted({v.mount for v in views if records[v.name]}):
            ms, rows = choose_timing([v for v in views if v.mount == mount], out, plan, pool)
            timing[mount] = ms
            curves.extend(rows)
            print("independent readout", mount, ms, "ms", "shots", len(rows)//2, flush=True)
        active = [v for v in views if timing.get(v.mount) is not None or v.name in used or v.prior or
                  (out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")).exists()]
        require(affected <= {v.name for v in active}, "changed source population")

        def shot(v):
            return build(v, out, root, spec, risks[v.name], plan, config, records[v.name],
                         timing.get(v.mount), profiles, affected)

        jobs = dict(zip([v.name for v in active], pool.map(shot, active)))
        blocks, results, models = {}, {}, {}
        for key in VERSIONS:
            blocks[key] = {k:w[0][key] for k,w in jobs.items()}
            results[key], models[key] = joint.solve(blocks[key], config["prior_mm"])
            print("trial", key, models[key]["split"]["params"], flush=True)
        for mode, report in before["models"]["current"].items():
            require(all(abs(models["previous"][mode]["params"][k]-x) < 1.e-7 for k,x in report["params"].items()),
                    "unable to reproduce recovered systems")

        def test(v):
            return audit(v, out, jobs, records[v.name], results, timing.get(v.mount), plan, config)
        tested, outside = zip(*pool.map(test, views))

    delta = {mode:results[key][fit] for mode, (key, fit) in zip(joint.MODES[2:], TRIALS)}
    delta.update(working=results["previous"]["working"], control=results["previous"]["control"])
    extra = list(joint.additional(views, root, out, plan, config, delta))
    metrics = [named(r) for r in joint.metrics(tested, "all")]
    totals = verify(before, previous, metrics, tested, blocks, jobs, extra)
    drift = [r for _, _, items in tested for r in items]
    ledger = [r for items in records.values() for r in items]
    index = {(r["name"], r["pts"], r["feature"]):r for r in drift}
    for row in ledger:
        direct = index[row["name"], row["pts"], row["feature"]]
        require(abs(row["raw"]-direct["working"]) < 1.e-6, "changed gradient measurement")
        row.update({key:direct[key] for key in COLUMNS})
        if row["status"] == "measured":
            for key in ("previous_split", "timing_split", "combined_split"):
                for feature in ("margin", "texture"):
                    row[key+"_inferred_"+feature] = row["reference_px"]+row[feature+"_px"]+row[key]-row["raw"]
    tables = dict(pixels=ledger, timing=curves, outside=[r for rows in outside for r in rows],
                  metrics=metrics, clock=[r for r, _, _ in tested],
                  drift=drift+[named(r) for _, _, items in extra for r in items],
                  extra=[named(r) for r in joint.metrics(extra, "broadcast")])
    for key, rows in tables.items():
        csv_file(out/(key+".csv"), rows)
    return dict(totals=totals, models=models, readout_ms=timing, added=before["recovery"]["add"],
                pixels=len(ledger), checked=sum(r["precision"] < 1. for r in ledger)), list(tables)


def run(args):
    cv2.setNumThreads(1)
    root = args.spec.resolve().parent
    recovery.run(args)
    views, ref = motion.local.view_pool(args)
    parent = (ref/"opening_joint"/"separation").resolve()
    out = parent/"panel_blur"
    require(out.resolve() == out and (out/"crops").resolve() == out/"crops", "invalid blur review folder")
    (out/"crops").mkdir(exist_ok=True, parents=True)
    key = dict(previous=digest(parent/"panel_recovery"/"summary.json"), session=digest(Path(__file__)),
               review=digest(Path(image.__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        result = read(receipt)
        require(key == result["key"] and all(digest(out/k) == val for k,val in result["hashes"].items()),
                "changed blur evidence")
        print("verified panel blur", result["totals"], result["readout_ms"], flush=True)
        return 0
    report, names = execute(views, root, out, read(root/"ptz_panel_shape.json"),
                            read(root/"ptz_panel_join.json"), args.workers)
    paths = [out/(k+".csv") for k in names]+[out/"crops"/(v.name+".npz") for v in views
                                             if (out/"crops"/(v.name+".npz")).exists()]
    hashes = {p.relative_to(out).as_posix():digest(p) for p in paths}
    save_json(receipt, dict(key=key, hashes=hashes, **report))
    print("panel blur", report["totals"], report["readout_ms"], flush=True)
    return 0
