"""Compare same-pixel material corrections and native rereadings with a common continuous camera model."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse.linalg import splu

from . import ptz_panel_motion as motion
from . import ptz_panel_join as joint
from . import ptz_house_fit as house
from ..review import ptz_panel_recovery as image
from ..review import ptz_panel_shape as panel
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import Camera, digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def seed_camera(file, v, c, profile):
    require(digest(file) == profile["camera"], "search camera mismatch")
    z = arrays(file)
    prefix = v.shot+"_"
    seed = Camera(*[z[prefix+k] for k in ("pts", "rig", "controls", "times", "first", "dt")])
    require(np.array_equal(seed.pts, c.pts) and str(z["geometry_sha256"]) == v.w["field"]
            and (int(z["time_base_num"]), int(z["time_base_den"])) == tuple(v.w["tb"])
            and str(z[prefix+"rig_id"]) == v.mount, "mismatched search camera or PTS")
    return seed


def replay_search(v, g, gf, c, seed, a, ix, plan, profile):
    """Replay the exact station used before fitting. Change only camera, then change template at that station."""
    path = motion.seed_profile(v, profile)
    d = arrays(path)["rows"]
    mat = profile["material"]
    d = d[(d["material"] == mat) & np.array([x.split("::")[0].split("/")[-1] == plan["instance"]
                                             for x in d["path"]])]
    use = ix[a["material"][a["mat"][ix]] == mat]
    lookup = {(int(r["pts"]), r["path"], *r["uv"]):i for i, r in enumerate(d)}
    j = a["frame"][use]
    pid = a["path"][use]
    ids = [lookup[int(c.pts[t]), gf.keys[a["path"][k]], *a["uv"][k]] for t, k in zip(j, use)]
    require(len(set(ids)) == len(ids) == len(d), "not all native profiles trace back")
    d = d[ids]
    sz, parts = joint.locations(gf, pid, d["station"], plan)
    xyz = panel.surface(gf, sz)
    q = seed.project(gf.core, j, xyz)
    w = c.project(gf.core, j, xyz)
    require(not q["status"].any() and not w["status"].any() and
            np.allclose(q["uv"], d["search_uv"], atol=1.e-6, rtol=0.) and
            np.allclose(d["uv"], d["search_uv"]+d["search_normal"]*d["offset_px"][:, None],
                        atol=1.e-5, rtol=0.) and (abs(d["offset_px"]) <= profile["radius_px"]).all(),
            "cannot reproduce archived search")
    delta = w["uv"]-q["uv"]
    qr = np.flatnonzero(np.char.startswith(parts, "qr_"))
    other = np.array([g.keys.index(k) for k in d["path"][qr]])
    target, branch = joint.locations(g, other, d["station"][qr], plan)
    require(np.array_equal(branch, parts[qr]), "QR branch changed")
    modern = c.project(g.core, j[qr], panel.surface(g, target))
    require(not modern["status"].any(), "lost current print")
    shift = np.full_like(delta, np.nan)
    shift[qr] = modern["uv"]-w["uv"][qr]
    summary = []
    group = parts.copy().astype("U128")
    glyph = group == "letters"
    group[glyph] = [s.split("::")[-1] for s in d["path"][glyph]]
    for label in np.unique(group):
        sel = group == label
        item = dict(name=v.name, feature=label, rows=int(sel.sum()), frames=len(np.unique(j[sel])),
                    replay_max_px=abs(q["uv"][sel]-d["search_uv"][sel]).max())
        for k, val in (("camera_x", delta[:, 0]), ("camera_y", delta[:, 1]),
                       ("template_x", shift[:, 0]), ("template_y", shift[:, 1])):
            if np.isfinite(val[sel]).all():
                item[k+"_p05"], item[k+"_median"], item[k+"_p95"] = np.percentile(val[sel], [5, 50, 95])
        summary.append(item)
    return dict(zip(use, d)), summary


def requests(v, out, plan, config, profile, root):
    """Only machine readings with a known origin are eligible for an alternative assignment."""
    g, c, cm, _ = joint.setup(v, out)
    label = plan["instance"]
    prev = out.parent/"panel_motion"
    cross = {(r["batch"], int(r["row"])):r for r in motion.base.corners.read_rows(prev/"cross.csv")
             if r["name"] == v.name}
    records, report = [], []
    for batch, gf, a, st in house.packets(v, g, c):
        ix = joint.select(gf, a, label)
        if not len(ix):
            continue
        gf.core.motion_projection_threads = 1
        data = {}
        if batch == "archive" and profile:
            seed = seed_camera(root/config["search_camera"][v.name], v, c, profile)
            data, report = replay_search(v, g, gf, c, seed, a, ix, plan, profile)
        if batch == "archive" and not data:
            continue
        row = joint.original(v, gf, c, a, st, ix, plan, read(root/"ptz_panel_join.json"), batch)
        neighbours = {k:r for r in config["neighbour_edges"] for k in set(a["path"][ix])
                      if gf.keys[k].endswith("."+r["source"])}
        targets = {}
        for i, k in enumerate(ix):
            pk = a["path"][k]
            ref = cross.get((batch, int(a["row"][k])))
            if data and k in data and pk in neighbours:
                tag = "neighbour"
                dest, branch = neighbours[pk]["target"], neighbours[pk]["branch"]
            elif ref and (k in data or (batch == "current" and ref["identity"] == "outer_left")):
                tag = str(row.part[i])
                require(tag in ("qr_left", "qr_right") and tag == ref["feature"] and
                        np.array_equal(a["uv"][k], [float(ref["x"]), float(ref["y"])])
                        and int(ref["pts"]) == c.pts[row.j[i]], "unmatched QR address")
                dest, branch = "left_vertical", "left"
            else:
                continue
            key = (pk, tag, dest, branch)
            targets.setdefault(key, []).append(i)
        for (pk, tag, dest, branch), ids in targets.items():
            ids = np.array(ids)
            j, uv = row.j[ids], row.uv[ids]
            segment = {"qr_left":3, "qr_right":1}.get(tag)
            other = image.path_id(gf, label, dest)
            xy = image.intersect(gf, c, pk, j, uv[:, 1], branch, segment)
            alt = image.intersect(gf, c, other, j, uv[:, 1], branch)
            second = image.intersect(gf, cm, other, j, uv[:, 1], branch)
            for i, h in enumerate(ids):
                k = ix[h]
                source = int(a["row"][k])
                ref = cross.get((batch, source), {})
                point = a["uv"][k]
                fixed = bool(a["fixed"][k])
                if batch == "archive":
                    protected = fixed or bool(a["gate_row"][k]) or k not in data
                    origin = str(a["material"][a["mat"][k]])
                else:
                    protected = (fixed or not v.automatic or ref["material"] != "native"
                                 or a["profile_index"][k] < 0 or a["crossing"][k] >= 0)
                    origin = ref["material"]
                item = dict(name=v.name, batch=batch, row=source, index=int(k), frame=int(row.j[h]),
                            pts=int(c.pts[row.j[h]]), feature=tag, origin=origin, path=int(pk),
                            protected=int(protected), bounded=int(np.isfinite(a["radius"][k])),
                            weight=float(a["weight"][k]), x=point[0], y=point[1],
                            station=st[k], projected=xy[i, 0], at_y=xy[i, 1], slope=xy[i, 2],
                            alt_path=other, outer=alt[i, 0], alt_st=alt[i, 1], alt_slope=alt[i, 2],
                            alt_control=second[i, 0], prior=ref.get("identity", ""),
                            unavailable=int(ref.get("unreachable") or 0))
                if k in data:
                    item.update(seed=data[k]["search_uv"][0], polarity=data[k]["normal"][0])
                for key in ("direct", "chroma", "transfer", "current"):
                    if ref.get(key):
                        item[key] = point[0]-float(ref[key])
                records.append(item)
    return c, records, report


def collect(v, out, records, c):
    j = np.array([r["frame"] for r in records])
    xy = np.array([[r["x"], r["y"]] for r in records])
    file = out/"profiles"/(v.name+".npz")
    key = dict(pts=c.pts[j], xy=xy, source=v.w["source_sha256"], mask=v.w["mask_sha256"],
               hud=str((v.w["hud"], v.settings["hud"])), sampler=motion.local.source_key(
                   image.capture, panel.tr.strip, panel.edges.mask_data, panel.edges.footprint,
                   panel.edges.occlusions, image.frames))
    if not file.exists():
        raw, valid = image.capture(v, c, j, xy)
        house.save(file, **key, raw=raw, valid=valid)
    d = arrays(file)
    require(all(np.array_equal(d[k], val) for k,val in key.items()), "changed recovery profiles")
    return d["raw"], d["valid"]


def packet_set(v, g, c, label):
    """Index the exact rows in the panel part of the restored normal equations."""
    packets = {}
    for batch, gf, a, st in house.packets(v, g, c):
        take = joint.select(gf, a, label)
        if not len(take):
            continue
        # Match only automated observations. An existing non-machine neighbour is left untouched.
        if batch == "archive":
            name = a["material"][a["mat"][take]]
            protected = a["gate_row"][take] | ~np.isin(name, ["panel_edge"])
        else:
            protected = np.full(len(take), not v.automatic)
            if v.automatic:
                # ptz_admission.panel_points encodes automatic height-consensus samples
                # with negative profile indices. They are not fixed crossings or manual stations.
                origin = a["profile_index"][take]
                upright = ((origin <= -1_000_000) & (origin > -2_000_000) & (a["family"][take] == 5)
                           & np.isclose(a["radius"][take], .15))
                protected |= ((origin < 0) & ~upright) | (a["crossing"][take] >= 0)
        protected |= a["fixed"][take]
        packets[batch] = (gf, joint.base.depth.subset(a, take), st[take].copy(), take, protected)
    return packets


def allocate(packets, records, distance, sigma):
    """Give a recovered source one precision budget. Cap overlapping samples without dropping raw rows."""
    from scipy.spatial import cKDTree

    labels, points, weights, locked, indices = [], [], [], [], {}
    for batch, (gf, a, _, take, protected) in packets.items():
        for i, k in enumerate(take):
            indices[batch, int(k)] = len(weights)+i
            labels.append(gf.keys[a["path"][i]])
        weights.extend(a["weight"])
        points.extend(np.c_[a["frame"]*(distance+1.), a["uv"]])
        locked.extend(protected)
    points, weights, locked = np.asarray(points), np.asarray(weights), np.asarray(locked)
    items = {}
    for r in records:
        i = indices[r["batch"], r["index"]]
        gf, a, _, take, _ = packets[r["batch"]]
        k = int(np.searchsorted(take, r["index"]))
        require(i not in items and int(a["row"][k]) == r["row"] and a["path"][k] == r["path"]
                and a["frame"][k] == r["frame"] and weights[i] == r["weight"]
                and np.array_equal(points[i, 1:], [r["x"], r["y"]]), "stale original row")
        require(not (r["protected"] and (r["rebind"] or r["reread"])), "protected observation")
        if r["rebind"]:
            labels[i] = gf.keys[r["alt_path"]]
            locked[i] = False  # verified machine origin for this archived profile
        r.update(local=k, add=0, nearby=0, matches=0, retained=1., share=1., new_share=0.)
        items[i] = r
    tree = cKDTree(points)
    accepted = {}
    # Strong, jointly verified native edges take precedence over continuity alone.
    order = sorted(items, key=lambda i:(-items[i]["confirmed"], items[i]["batch"], items[i]["row"]))
    for i in order:
        r = items[i]
        if not r["reread"]:
            continue
        query = points[i].copy()
        query[1] = r["luma_x"]
        fresh = accepted.setdefault(r["frame"], [])
        r["nearby"] = len(tree.query_ball_point(query, distance))+sum(
            np.linalg.norm(query-p) <= distance for p in fresh)
        if not r["nearby"]:
            fresh.append(query)
            r["add"] = 1
        if r["rebind"]:
            # Two different physical edges recovered from one observation.
            r["retained"] = .5 if r["add"] else 1.
        else:
            # A conflicting interior module has no registered stroke. Keep its raw observation
            # with a positive Cauchy weight based on disagreement with the measured border.
            r["retained"] = 1./(1.+((r["x"]-r["luma_x"])/sigma)**2)
        r["new_share"] = 1.-r["retained"] if r["add"] else 0.
        require(0. < r["retained"] <= 1. and r["retained"]+r["new_share"] <= 1.+1.e-12,
                "increased source precision")
    # Cap every overlapping neighbourhood at the strongest original precision.
    # Take the minimum cap over memberships, without merging chains of distinct stations.
    precision = weights**2
    for i, r in items.items():
        precision[i] *= r["retained"]
    cap = np.ones(len(weights))
    for i, r in items.items():
        if not r["rebind"]:
            continue
        near = np.array([k for k in tree.query_ball_point(points[i], distance) if labels[k] == labels[i]])
        r["matches"] = len(near)-1
        if len(near) > 1:
            require(not locked[near].any(), "protected duplicate must keep its original weight")
            cap[near] = np.minimum(cap[near], precision[near].max()/precision[near].sum())
    require((cap > 0.).all() and not np.any(cap[locked] < 1.), "invalid duplicate correction")
    changes = []
    for (batch, k), i in indices.items():
        if i in items:
            items[i]["share"] = cap[i]
        if cap[i] < 1.:
            _, a, _, take, _ = packets[batch]
            t = np.searchsorted(take, k)
            changes.append(dict(name=records[0]["name"], batch=batch, index=k, row=int(a["row"][t]),
                                local=int(t), frame=int(a["frame"][t]), x=points[i, 1], y=points[i, 2],
                                fraction=cap[i], previous=weights[i], effective=np.sqrt(precision[i]*cap[i])))
    return changes


def changed_packets(packets, records, changes, stage):
    """All original observations keep their UV, PTS and row. Added pixels are separate factors."""
    require(stage in ("material", "pixel", "balanced"), "invalid recovery stage")
    for batch, (gf, old, initial, take, _) in packets.items():
        a, st = {k:v.copy() for k,v in old.items()}, initial.copy()
        additions = []
        for r in records:
            if r["batch"] != batch:
                continue
            i = r["local"]
            if r["rebind"]:
                a["path"][i], st[i] = r["alt_path"], r["alt_st"]
            if stage != "material":
                a["weight"][i] *= np.sqrt(r["retained"])
                if r["add"]:
                    additions.append(r)
        if stage == "balanced":
            for entry in changes:
                if entry["batch"] == batch:
                    a["weight"][entry["local"]] *= np.sqrt(entry["fraction"])
        if additions:
            extra = joint.base.depth.subset(old, np.array([r["local"] for r in additions]))
            extra["uv"][:, 0] = [r["luma_x"] for r in additions]
            extra["weight"] *= np.sqrt([r["new_share"] for r in additions])
            a = {key:np.concatenate([a[key], value]) for key,value in extra.items()}
            st = np.r_[st, [r["at_y"] for r in additions]]
        n = len(take)
        require((a["weight"] > 0.).all() and np.all((st >= 0.) & (st <= 1.)) and
                all(np.array_equal(a[k][:n], old[k]) for k in ("uv", "row", "frame", "fixed", "keep")),
                "changed or missing source measurements")
        changed = np.flatnonzero((a["path"][:n] != old["path"]) | (a["weight"][:n] != old["weight"]))
        require(not old["fixed"][changed].any(), "changed a fixed point")
        yield batch, gf, old, initial, a, st, changed, additions


def current_frame(g, c, plan, j, y, side):
    """Locate the measured image ordinate on the corresponding side of the working QR template."""
    path = image.path_id(g, plan["instance"], plan["frame"].split(".")[-1])
    station = np.full(len(j), np.nan)
    for part, segment in (("qr_left", 3), ("qr_right", 1)):
        select = side == part
        if select.any():
            station[select] = image.intersect(g, c, path, j[select], y[select], "left", segment)[:, 1]
    require(np.isfinite(station).all(), "native coordinate outside current frame")
    return path, station


def revision(v, c, cm, K, B, packets, records, changes, stage, plan, config):
    """Update the doubled anchor Hessian and single data gradient at exactly the previous linearization."""
    # The spline step of the baseline is known. Recover its coordinates in the same low-bandwidth basis.
    base = splu((B.T@B).tocsc()).solve(B.T@(cm.ctrl-c.ctrl).ravel())
    require(np.allclose(B@base, (cm.ctrl-c.ctrl).ravel(), rtol=0., atol=1.e-10), "unrecoverable spline")
    gradient = -(K@base)
    rows = []
    weights = "balanced" if stage == "current" else stage
    for batch, gf, old, initial, a, st, changed, added in changed_packets(packets, records, changes, weights):
        if stage == "current" and batch == "archive" and added:
            # Old pixels stay on their own templates. Only new observations are moved to the working frame.
            g = packets["current"][0]
            extra = joint.base.depth.subset(a, np.arange(len(initial), len(st)))
            path, station = current_frame(g, c, plan, extra["frame"], extra["uv"][:, 1],
                                          np.array([r["feature"] for r in added]))
            extra["path"][:] = path
            normals = house.normal_rows(c, g, extra, station, B, v.settings, v.w["metres"])
            K, gradient = joint.material.alter(K, gradient, 1., normals)
            rows.append(joint.original(v, g, c, extra, station, np.arange(len(station)), plan, config, batch))
            a = joint.base.depth.subset(a, np.arange(len(initial)))
            st = st[:len(initial)]
        for sign, packet, station, use in ((-1., old, initial, changed),
                                           (1., a, st, np.r_[changed, np.arange(len(initial), len(st))])):
            if not len(use):
                continue
            subset = joint.base.depth.subset(packet, use)
            normals = house.normal_rows(c, gf, subset, station[use], B, v.settings, v.w["metres"])
            K, gradient = joint.material.alter(K, gradient, sign, normals)
        rows.append(joint.original(v, gf, c, a, st, np.arange(len(st)), plan, config, batch))
    step = splu(K.tocsc()).solve(-gradient)
    require(np.isfinite(step).all(), "invalid recovered camera")
    return K, replace(c, ctrl=c.ctrl+(B@step).reshape(c.ctrl.shape)), rows


def system(v, out, spec, risk, plan, config, target, records, distance):
    g, c, cm, b = joint.setup(v, out)
    K, B, original = joint.restored(v, g, c, cm, b, out.parent, spec, risk, plan, config)
    packets = packet_set(v, g, c, plan["instance"])
    cap = allocate(packets, records, distance, config["contrast_sigma_px"])
    file = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
    native = arrays(file) if file.exists() else None
    m = v.w["metres"]
    trials = {}
    for stage in STAGES:
        if stage == "previous":
            T, cam, rows = K, cm, original
        else:
            T, cam, rows = revision(v, c, cm, K, B, packets, records, cap, stage, plan, config)
        cuts = joint.transects(v, g, c, cam, native, plan, config) if native is not None else None
        contrasts = motion.contrasts(v, g, c, cam, B, plan, config, cuts, target)
        fit = joint.eliminate(T, (joint.factors(r, c, cam, m, B) for r in rows), contrasts, config["contrast_sigma_px"])
        fit["response"] = (B@fit["response"]).reshape(*cm.ctrl.shape, -1)
        fit["response"][:, :, 0] += cam.ctrl-cm.ctrl
        trials[stage] = fit
    return trials, cap


STAGES = ("previous", "material", "pixel", "balanced", "current")


def benchmark(v, out, plan, config, records, changes, systems, solutions):
    """Score each trial on identical rows, including the raw assignments and the separate chroma measurement."""
    g, c, cm, _ = joint.setup(v, out)
    packets = packet_set(v, g, c, plan["instance"])
    stats = []
    for batch, gf, old, initial, a, st, _, _ in changed_packets(packets, records, changes, "balanced"):
        part = [r for r in records if r["batch"] == batch]
        if not part:
            continue
        use = np.array([r["local"] for r in part])
        def score(packet, station, geom=gf, subset=use):
            row = joint.original(v, geom, c, packet, station, subset, plan, config, batch)
            data = {}
            for key, sys in systems.items():
                result = solutions[key]
                cams = joint.cameras(c, cm, sys, result)
                for mode in ("ptz", "split"):
                    name = key+"_"+mode
                    cam = cams[joint.MODES.index(mode)]
                    data[name] = np.sum((row.uv-joint.project(row, cam, result[mode]))*row.n, axis=1)
            data["control"] = np.sum((row.uv-joint.project(row, cm, np.zeros(len(joint.PARAMS))))*row.n, axis=1)
            return data

        original, revised = score(old, initial), score(a, st)
        qr = {k:v.copy() for k,v in old.items()}
        station = initial.copy()
        # The verification coordinate uses the colour line, never the fitted luma peak.
        for r in part:
            if r["unavailable"]:
                station[r["local"]] = r["at_y"]
                qr["uv"][r["local"], 0] = r["chroma"]
        verify = score(qr, station)
        check = np.array([r["unavailable"] == 1 for r in part])
        if check.any():
            fresh = joint.base.depth.subset(qr, use[check])
            path, new = current_frame(g, c, plan, fresh["frame"], fresh["uv"][:, 1],
                                      np.array([r["feature"] for r in part])[check])
            fresh["path"][:] = path
            current = score(fresh, new, g, np.arange(len(new)))
            now = {key:np.full(len(part), np.nan) for key in current}
            for key in current:
                now[key][check] = current[key]
        else:
            now = verify
        for tag, values in (("raw", original), ("corrected", revised), ("colour", verify)):
            for feature in sorted({r["feature"] for r in part}):
                sel = np.array([r["feature"] == feature and bool(r["unavailable"] if tag == "colour"
                                else r["rebind"]) for r in part])
                if not sel.any():
                    continue
                item = dict(name=v.name, batch=batch, feature=feature, test=tag, n=int(sel.sum()))
                for field, delta in values.items():
                    item[field+"_median"], item[field+"_p95"] = np.percentile(abs(delta[sel]), [50, 95])
                stats.append(item)
                if tag == "colour":
                    item = dict(item, test="colour_current")
                    for field, delta in now.items():
                        item[field+"_median"], item[field+"_p95"] = np.percentile(abs(delta[sel]), [50, 95])
                    stats.append(item)
        for i, row in enumerate(part):
            row.update(raw_control=original["control"][i], corrected_control=revised["control"][i],
                       raw_split=original["current_split"][i], corrected_split=revised["current_split"][i])
            if row["unavailable"]:
                row.update(colour_previous=verify["previous_split"][i], colour_split=verify["current_split"][i],
                           working_colour_previous=now["previous_split"][i], working_colour_split=now["current_split"][i])
    return stats


def execute(views, root, out, plan, config, cfg, profiles, workers):
    source = out.parent/"panel_motion"
    before = read(source/"summary.json")
    totals = before["totals"]
    previous = motion.base.corners.read_rows(source/"metrics.csv")
    gallery = motion.base.corners.read_rows(source/"cross.csv")
    affected = set(profiles) | {r["name"] for r in gallery if r["batch"] == "current" and r["identity"] == "outer_left"}
    used = {r["group"] for r in previous if r["target"] == "source"}
    active = [v for v in views if v.name in used or v.prior or
              (out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")).exists()]
    require(affected <= {v.name for v in active}, "missing eligible shot")
    risks = motion.base.risks_by_shot(out.parent/"identity")
    spec = read(root/"ptz_arc_scale.json")

    def build(v):
        _, target = motion.pairs(v, out, plan)
        if v.name not in affected:
            fit = motion.block(v, out, spec, risks[v.name], plan, config, target)
            return dict.fromkeys(STAGES, fit), target, [], [], []
        c, records, replay = requests(v, out, plan, cfg, profiles.get(v.name), root)
        image.assess(records, *collect(v, out, records, c))
        tests, changes = system(v, out, spec, risks[v.name], plan, config, target, records, cfg["duplicate_px"])
        print("native rows", v.name, len(records), sum(r["rebind"] for r in records),
              sum(r["add"] for r in records), flush=True)
        return tests, target, records, changes, replay

    with ThreadPoolExecutor(workers) as pool:
        jobs = dict(zip([v.name for v in active], pool.map(build, active)))
        results, reports = {}, {}
        for key in STAGES:
            blocks = {name:work[0][key] for name, work in jobs.items()}
            results[key], reports[key] = joint.solve(blocks, config["prior_mm"])
            print("fit", key, reports[key]["split"]["params"], flush=True)
        for mode, report in before["models"].items():
            require(all(abs(reports["previous"][mode]["params"][k]-v) < 1.e-7 for k,v in report["params"].items()),
                    "unable to reproduce previous solution")
        result = results["current"]
        tested = list(pool.map(lambda v:joint.audit(v, out, blocks.get(v.name), plan, config, result), views))
    checks, samples, ledger, weights, replay = [], [], [], [], []
    for v, (_, groups, _) in zip(views, tested):
        if v.name not in jobs:
            continue
        systems, target, records, changes, scans = jobs[v.name]
        if target:
            extra, details = motion.link_audit(v, out, blocks[v.name], result, plan, config, target)
            groups.update(extra)
            samples.extend(details)
        if not records:
            continue
        checks.extend(benchmark(v, out, plan, config, records, changes, systems, results))
        ledger.extend(records)
        weights.extend(changes)
        replay.extend(scans)
    more = list(joint.additional(views, root, out, plan, config, result))
    metrics = list(joint.metrics(tested, "all"))
    require({(r["group"], r["target"]):int(r["n"]) for r in previous} ==
            {(r["group"], r["target"]):r["n"] for r in metrics}, "changed audit population")
    counts = {k:sum(t[k] for t, _, _ in tested) for k in ("rows", "added", "frames", "middle", "visible", "visible_mid")}
    counts.update(shots=len(tested), programmes=len({v.pg for v in views}), clips=len(more),
                  contrasts=sum(len(r) for _, _, r in tested), links=len(samples),
                  archive=sum(len(z.get("archive", [])) for _, z, _ in tested),
                  source=sum(len(z.get("source", [])) for _, z, _ in tested))
    require(counts == totals and sum(b["n"] for b in blocks.values()) == counts["contrasts"]+2*len(samples),
            "lost upstream support")
    require(len({(r["name"], r["batch"], r["row"]) for r in ledger}) == len(ledger)
            and sum(r["unavailable"] for r in ledger) == before["identity"]["unreachable"], "incomplete examination")
    tables = dict(search=replay, recovery=ledger, weights=weights, checks=checks, metrics=metrics,
                  clock=[r for r, _, _ in tested], extra=list(joint.metrics(more, "broadcast")),
                  drift=[q for _, _, rows in tested+more for q in rows], relative=samples)
    for key, values in tables.items():
        csv_file(out/(key+".csv"), values)
    summary = dict(reviewed=len(ledger), adjusted=len(weights), matched=sum(r["matches"] > 0 for r in ledger),
                   **{k:sum(r[k] for r in ledger) for k in ("unavailable", "short_flank", "confirmed",
                                                          "rebind", "reread", "add")})
    return dict(totals=counts, recovery=summary, models=reports), list(tables)


def run(args):
    root = args.spec.resolve().parent
    cfg_file = root/"ptz_panel_recovery.json"
    cfg = read(cfg_file)
    profiles = read(root/"ptz_panel_motion.json")["archive_profiles"]
    plan, config = read(root/"ptz_panel_shape.json"), read(root/"ptz_panel_join.json")
    require(cfg["schema"] == "rinkspace.ptz-panel-recovery/1" and set(cfg["search_camera"]) == set(profiles)
            and 0. < cfg["duplicate_px"] < 5., "invalid recovery configuration")
    cv2.setNumThreads(1)
    motion.run(args)
    views, ref = motion.local.view_pool(args)
    parent = (ref/"opening_joint"/"separation").resolve()
    out = parent/"panel_recovery"
    require(out.resolve() == out and (out/"profiles").resolve() == out/"profiles", "invalid recovery directory")
    (out/"profiles").mkdir(exist_ok=True, parents=True)
    key = dict(previous=digest(parent/"panel_motion"/"summary.json"), config=digest(cfg_file),
               session=digest(Path(__file__)), review=digest(Path(image.__file__)),
               search={k:digest(root/f) for k,f in cfg["search_camera"].items()})
    receipt = out/"summary.json"
    if receipt.exists():
        record = read(receipt)
        require(record["key"] == key and all(digest(out/k) == val for k,val in record["hashes"].items()),
                "changed panel recovery evidence")
        print("verified panel recovery", record["totals"], record["recovery"], flush=True)
        return 0
    report, names = execute(views, root, out, plan, config, cfg, profiles, args.workers)
    paths = [out/(k+".csv") for k in names]+sorted((out/"profiles").glob("*.npz"))
    hashes = {p.relative_to(out).as_posix():digest(p) for p in paths}
    save_json(receipt, dict(key=key, hashes=hashes, **report))
    print("panel recovery", report["totals"], report["recovery"], flush=True)
    return 0
