"""Exact paired reprojection for an isolated house and the surrounding scene."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import numpy as np

from ..session import ptz_house_fit as fit
from ..session.ptz_curve_repair import intervals
from ..storage import AssetStore
from .ptz_compare import motion as registration_motion
from .ptz_geometry import field, residuals
from .ptz_inputs import digest, read, require
from .ptz_line_audit import grouped_percentile
from .ptz_pixels import model_samples
from .ptz_replay import motion
from .ptz_ring_check import conic


def metrics(before, after):
    a, b = np.asarray(before), np.asarray(after)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "unpaired replay")
    result = {"n":len(a)}
    for key, e in (("base", a), ("trial", b)):
        p50, p95, p99 = np.percentile(abs(e), [50, 95, 99])
        result.update({key+"_median":p50, key+"_p95":p95, key+"_p99":p99,
                       key+"_ge8":int((abs(e) >= 8.).sum())})
    return result


def conic_change(c, f, data):
    result = np.zeros((len(data), 3))
    for pid in np.unique(data[:, 1].astype(int)):
        idx = np.flatnonzero(data[:, 1] == pid)
        xyz = f.exact(f.keys[pid], np.arange(64)/64.)
        frame = np.repeat(data[idx, 0].astype(int), 64)
        q = c.project(f.core, frame, np.tile(xyz, (len(idx), 1)))
        require(not q["status"].any(), "lost contour")
        result[idx] = np.array([conic(t)[:3] for t in q["uv"].reshape(-1, 64, 2)])-data[idx, 7:10]
    return result


def contour_errors(c, f, data):
    return data[:, 12:14]-conic_change(c, f, data)[:, :2]


def support_error(c, f, a, xyz, tangent):
    """Compare unchanged material at the same solved stations, retaining its normal observation."""
    result = np.empty(len(xyz))
    for start in range(0, len(result), 80000):
        s = slice(start, start+80000)
        q = c.project(f.core, a["frame"][s], xyz[s], jac=True)
        require(not q["status"].any(), "lost original observation")
        t = np.einsum("nij,nj->ni", q["jacobian_xyz"], tangent[s])
        n = np.c_[-t[:, 1], t[:, 0]]
        u = a["uv"][s]-q["uv"]
        signed = np.sum(n*u, axis=1)/np.maximum(1.e-12, np.linalg.norm(n, axis=1))
        result[s] = np.where(a["fixed"][s], np.linalg.norm(u, axis=1), abs(signed))
    return result


def movement(v, f, c, trial):
    if v.automatic:
        baseline = v.w["out"]/"review"/(v.shot+".npz")
        with np.load(baseline) as z:
            require(str(z["camera_sha256"]) == v.camera_sha and np.array_equal(z["pts"], c.pts),
                    "flow reference")
            flow0, n0 = z["flow_median"], z["flow_n"]
        mv = motion(v.w, v.shot, trial, f)
        flow, n = mv["flow_median"], mv["flow_n"]
    else:
        root = AssetStore(Path.cwd()).data/"events"/v.w["event"]/v.settings["experiment"]["audit"]/v.pg/v.shot
        require(digest(root/"pixels.npz") == read(root/"pixels.json")["hashes"]["pixels.npz"], "flow audit")
        with np.load(root/"pixels.npz") as z:
            require(np.array_equal(z["pts"], c.pts) and np.array_equal(z["rig"], c.rig), "motion origin")
            shot = SimpleNamespace(flow=z["flow"], native=f.core)
        flow0, flow = [registration_motion(shot, q)[0][:-1] for q in (c, trial)]
        n = n0 = np.bincount(shot.flow[:, 0].astype(int), minlength=len(c.pts))[:-1]
    require(len(flow) == len(flow0) == len(c.pts)-1, "interval coverage")
    result = dict(flow0=flow0, flow=flow, support0=n0, support=n)
    for suffix, cam in [("0", c), ("", trial)]:
        p = model_samples(cam, f)
        mid = p["midpoint_px"][:-1]
        require(not p["invalid"].any() and np.isfinite(mid).all() and
                np.array_equal(p["times"][:-1, 3], .5*(c.time[1:]+c.time[:-1])), "invalid continuous replay")
        result["mid"+suffix] = mid
        q = intervals(cam)
        for key in ("error_bound", "reverse_bound"):
            require(np.isfinite(q[key]).all(), "curve bound")
            result[key+suffix] = q[key]
    return result


def compare(v, c, trial, delta, *, detail=True):
    f = field(v.w)
    f.core.motion_projection_threads = 2
    name, scale = v.settings["house"], v.w["metres"]
    n = len(c.pts)
    require(np.array_equal(trial.pts, c.pts) and np.array_equal(trial.time, c.time) and
            trial.first == c.first and trial.dt == c.dt and np.array_equal(trial.rig, c.rig), "changed clock or rig")
    result = dict(pts=c.pts, ctrl=trial.ctrl, rig=c.rig, time=c.time, dt=c.dt, first=c.first, tb=v.w["tb"],
                  source=v.w["source_sha256"], origin=v.camera_sha, field=v.w["field"], delta_cm=delta,
                  house=name, depth_mm=v.w.get("marking_depth_mm", 0.))
    if detail:
        result.update(movement(v, f, c, trial))
    raw = fit.readings(v, f, c)
    r = contour_errors(trial, fit.translated(f, name, delta, scale), raw)
    result.update(contour_frame=raw[:, 0].astype(int), contour_path=raw[:, 1].astype(int),
                  contour_before=raw[:, 12:14], contour_after=r)
    for label, sc, a, st in fit.packets(v, f, c):
        xyz, tangent, mark = fit.support(sc, a, st, name)
        base, after = [support_error(x, sc, a, xyz, tangent) for x in (c, trial)]
        if mark.any():
            part = {h:a[h][mark] for h in ("row","frame","path","station","keep","radius","uv","fixed")}
            for x, shape, arr in [(c, sc, base), (trial, fit.translated(sc, name, delta, scale), after)]:
                arr[mark] = abs(residuals(shape, part, x, init=st[mark], guard_ring=True)["err"])
        paths = list(sc.paths.values())
        family = np.array(["house" if p["label"].partition(":")[0] == name else
                           "ice" if p["layer"] == "ice" else "print" if p["kind"] == 8 else
                           "board" for p in paths])[a["path"]]
        code = "archive_" if label == "archive" else ""
        result[code+"frame_n"] = np.bincount(a["frame"], minlength=n)
        if detail:
            for suffix, y in [("0", base), ("", after)]:
                result[code+"frame_p95"+suffix] = grouped_percentile(a["frame"], y, n, .95)
        yield label, family, base, after, a, sc
    yield "check", result


def grouped(v, c, trial, delta, *, detail=True):
    records = []
    for item in compare(v, c, trial, delta, detail=detail):
        if item[0] == "check":
            packet = item[1]
            continue
        layer, family, b, a, data, sc = item
        for key in ("all", "house", "ice", "board", "print"):
            sel = slice(None) if key == "all" else family == key
            if len(b[sel]):
                records.append(dict(layer=layer, group=key, **metrics(b[sel], a[sel])))
        if layer == "current" and not v.automatic and "edge_control" in v.settings:
            from .ptz_house_edges import edge_file
            evidence = fit.replay.arrays(edge_file(v))
            if "row" in evidence:
                pair, changes = corrected_house(v, c, trial, delta, evidence, data, b, a, family)
                if any(r["action"] == "rebound" for r in changes):
                    records.append(dict(layer="revised", group="house", **metrics(*pair.T)))
    return records, packet


def components(v, c, trial, f, shifted, raw, after):
    """Disable one part at a time on the same observations, without refitting the rest."""
    errors = (raw[:, 12:14], contour_errors(c, shifted, raw), contour_errors(trial, f, raw), after)
    for i, row in enumerate(raw):
        frame = int(row[0])
        yield dict(programme=v.pg, shot=v.shot, mount=v.mount, frame=frame, pts=int(c.pts[frame]),
                   label=f.paths[f.keys[int(row[1])]]["label"], sectors=int(row[3]), arc=row[-1],
                   **{name+"_"+h:float(q[i, j]) for q, name in zip(errors, ("base", "paint", "ptz", "joint"))
                      for j, h in enumerate("xy")})


def corrected_house(v, c, trial, delta, packet, a, b, y, family):
    """Rescore the same UV under both associations, without altering the historical score."""
    from . import ptz_house_edges as edges
    f = field(v.w)
    g = fit.translated(f, v.settings["house"], delta, v.w["metres"])
    new, station = edges.apply(packet, a, np.zeros(len(a["frame"])))
    changed = new["path"] != a["path"]
    require(not np.any(changed & (family != "house")), "non-house edge")
    base, after = b.copy(), y.copy()
    if changed.any():
        part = {k:new[k][changed] for k in ("row","frame","path","station","keep","radius","uv","fixed")}
        for model, camera, dest in ((f, c, base), (g, trial, after)):
            dest[changed] = abs(residuals(model, part, camera, init=station[changed], guard_ring=True)["err"])
    actions = []
    ix = np.searchsorted(a["row"], packet["row"])
    decision = edges.classify(packet)
    competitor = packet.get("competitor", np.full(len(ix), -1))
    for j in np.flatnonzero(changed[ix] | (new["weight"][ix] != a["weight"][ix])):
        i = ix[j]
        label = f.paths[f.keys[a["path"][i]]]["label"]
        other = f.paths[f.keys[new["path"][i]]]["label"]
        k = decision["index"][j]
        alt = decision["alternate"][j]
        pid = competitor[j]
        actions.append(dict(programme=v.pg, shot=v.shot, mount=v.mount, row=int(a["row"][i]),
                            pts=int(c.pts[a["frame"][i]]), x=a["uv"][i, 0], y=a["uv"][i, 1],
                            action="rebound" if changed[i] else "conflict", label=label, revised=other,
                            ratio=new["weight"][i]/a["weight"][i], peak_y=packet["peak"][j, k],
                            paired=int(packet["pair"][j, k]), signed_contrast=packet["contrast"][j, k],
                            columns=int(packet["support"][j, k]), adjacent=packet["peak"][j, alt],
                            temporal_original=int(decision["stable"][j, 0]),
                            temporal_alternate=int(decision["stable"][j, 1]),
                            competing_path=f.paths[f.keys[pid]]["label"] if pid >= 0 else "",
                            clearance=packet["clearance"][j] if pid >= 0 else None,
                            renewed_y=None, renewed_base=None, renewed_trial=None,
                            base_old=b[i], trial_old=y[i], base_revised=base[i], trial_revised=after[i]))
    house = family == "house"
    return np.column_stack((base[house], after[house])), actions


def score_fresh(v, c, trial, shifted, evidence, original, pairs, actions):
    from . import ptz_house_edges as edges
    revised, _ = edges.apply(evidence, original, np.zeros(len(original["frame"])))
    extra = edges.supplement(evidence, revised)
    if extra is None:
        return
    scores = np.column_stack([abs(residuals(model, extra, camera, init=extra["station"], guard_ring=True)["err"])
                              for model, camera in ((field(v.w), c), (shifted, trial))])
    pairs["fresh", "house"] = scores
    entries = {a["row"]:a for a in actions}
    for row, uv, (b, a) in zip(extra["row"], extra["uv"], scores, strict=True):
        entries[row].update(renewed_y=uv[1], renewed_base=b, renewed_trial=a)


def check_links(links, correction, pairs):
    """Replay two actual endpoints including changes in both apparent half-widths."""
    i, j = links[:, :2].astype(int).T
    delta = (links[:, 4]*(correction[i, 0]+links[:, 2]*correction[i, 2])
             + links[:, 5]*(correction[j, 0]+links[:, 3]*correction[j, 2]))
    same = links[:, 2] == links[:, 3]
    for mask, name in ((same, "same_side_motion"), (~same, "cross_time")):
        if mask.any():
            for col, label in ((6, name), (7, name+"_off_axis")):
                x = links[mask, col]
                pairs["flat", label] = np.column_stack((x, x-delta[mask]))
    return delta


def check_tips(v, ledger, packet, pairs, trial, shifted):
    """Report failed and weak silhouettes too, with their unchanged raw comparison."""
    index = ledger["index_flat"]
    raw, factors = ledger["original"], ledger["factors"]
    require(np.array_equal(raw[:, :2], np.c_[packet["contour_frame"][index], packet["contour_path"][index]])
            and np.array_equal(raw[:, 12:14], packet["contour_before"][index]), "changed tip order")
    movement = packet["contour_after"][index, 0]-raw[:, 12]
    reliable = factors[:, 5] > 0
    valid = factors[:, 4] > 0
    for mask, name in ((valid, "bilateral"), (reliable, "consistent")):
        if mask.any():
            for values, key in ((raw[:, 12], "contour"), (factors[:, 0], "tips")):
                pairs["flat", name+"_"+key] = np.column_stack((values[mask], (values+movement)[mask]))
    if reliable.any():
        values = factors[reliable, 3]
        pairs["flat", "off_axis"] = np.column_stack((values, values+movement[reliable]))
    witness = ledger.get("witness", np.full(len(raw), np.nan))
    valid_check = np.isfinite(witness)
    if valid_check.any():
        for values, label in ((witness, "witness_off_axis"), (factors[:, 0], "witness_tips")):
            pairs["flat", label] = np.column_stack((values[valid_check], (values+movement)[valid_check]))
    links = ledger.get("links", ())
    linked = {}
    if len(links):
        correction = conic_change(trial, shifted, raw)
        delta = check_links(links, correction, pairs)
        for link, dx in zip(links, delta):
            i, j, a, b = link[:4].astype(int)
            linked[i] = (int(packet["pts"][int(raw[j, 0])]), a, b, link[6], link[6]-dx, link[7], link[8])
    fields = ("partner_pts", "side", "partner_side", "link", "trial_link", "link_check", "link_precision")
    for i, (r, q, d) in enumerate(zip(raw, factors, movement, strict=True)):
        cuts = ledger["cuts"][i]
        yield dict(programme=v.pg, shot=v.shot, mount=v.mount, pts=int(packet["pts"][int(r[0])]),
                   path=int(r[1]), rx=r[9], ry=r[10], dx=r[12], arc=r[-1], trial_dx=r[12]+d,
                   trial_arc=r[-1]+d, left=int(np.sum(cuts[:3, 0, -1] == 1)),
                   right=int(np.sum(cuts[:3, 1, -1] == 1)), bilateral=int(q[4]), consistent=int(q[5]),
                   tip=q[0] if q[4] else None, trial_tip=q[0]+d if q[4] else None,
                   off_axis=q[3] if q[5] else None, trial_off_axis=q[3]+d if q[5] else None,
                   original_precision=q[6], added_precision=q[7],
                   witness=witness[i] if valid_check[i] else None,
                   **dict(zip(fields, linked.get(i, (None,)*len(fields)))))


def score_scan(v, c, trial, shifted, pairs, packet):
    from .ptz_house_edges import scan_file
    data = fit.replay.arrays(scan_file(v))
    direct = {k[7:]:x for k,x in data.items() if k.startswith("direct_")}
    require(np.array_equal(data["pts"], c.pts[data["clock"]]) and
            str(data["source"]) == v.w["source_sha256"] and
            str(data["origin"]) == v.settings["print_control"]["reference_sha256"], "scan binding")
    seed, source = fit.scan_reference(v)
    f = field(v.w)
    scores = np.column_stack([abs(residuals(g, direct, cam, init=direct["station"], guard_ring=True)["err"])
                              for g, cam in ((f, c), (seed, source), (shifted, trial))])
    pairs["scan", "house"] = scores[:, [0, 2]]
    pairs["scan_seed", "house"] = scores[:, 1:]
    for pid in np.unique(direct["path"]):
        key = f.paths[f.keys[pid]]["label"].rsplit(":", 1)[1]
        pairs["scan", key] = scores[direct["path"] == pid][:, [0, 2]]
    packet.update(scan_error=scores, scan_row=direct["row"])


def score_print(v, raw, c, trial, shifted, pairs, readings):
    from .ptz_house_print import calibration_path
    with np.load(calibration_path(v, fit.optics_root(v))) as z:
        require(np.array_equal(raw[:, :2], z["addresses"]), "print order")
        r, u, outer = z["variable"], z["uniform"], z["outer"]
    move = conic_change(trial, shifted, raw)
    good = fit.print_quality(r)
    both = good & fit.print_quality(u)
    for name, valid in (("all", good), ("inner", good & ~outer), ("outer", good & outer)):
        if valid.any():
            for i, key in enumerate("xy"):
                xy = r[valid, i]
                pairs["print_fit", name+"_"+key] = np.column_stack((xy, xy-move[valid, i]))
            width = r[valid, 2]*raw[valid, 9]
            pairs["print_fit", name+"_radius"] = np.column_stack((width, width-move[valid, 2]))
    if both.any():
        pairs["photometry", "mad"] = np.column_stack((u[both, 15], r[both, 15]))
    for i, record in enumerate(readings):
        record.update(print_ok=int(good[i]), comparison_ok=int(both[i]),
                      original_opening=raw[i, 17], original_blur_x=raw[i, 18], original_blur_y=raw[i, 19],
                      original_mad=raw[i, 21], radius_x=raw[i, 9], radius_y=raw[i, 10],
                      uniform_x=u[i, 0], uniform_y=u[i, 1], uniform_mad=u[i, 15],
                      print_x=r[i, 0], print_y=r[i, 1], trial_print_x=r[i, 0]-move[i, 0],
                      trial_print_y=r[i, 1]-move[i, 1], sx=r[i, 2], sy=r[i, 3], opening=r[i, 5],
                      blur_x=r[i, 6], blur_y=r[i, 7], contrast=r[i, 11], hole_contrast=r[i, 12],
                      light_x=r[i, 13], light_y=r[i, 14], print_mad=r[i, 15], opening_se=r[i, 21],
                      delta_rx=move[i, 2])


def replay_shot(v, out, manifest):
    path = out/"parameters"/(v.name+".npz")
    require(digest(path) == manifest["shots"][v.name]["sha256"], "unbound trial")
    delta = np.asarray(manifest["delta_cm"])
    with np.load(path) as z:
        require(np.array_equal(delta, z["delta_cm"]), "per-shot geometry")
    shifted, trial = fit.load_trial(v, path)
    c = v.camera()
    pairs, actions, tips = {}, [], []
    evidence = {}
    if "edge_control" in v.settings:
        from .ptz_house_edges import edge_file
        evidence = fit.replay.arrays(edge_file(v))
    for item in compare(v, c, trial, delta):
        if item[0] == "check":
            packet = item[1]
            break
        layer, family, b, a, original, _ = item
        for group in ("house", "ice", "board", "print"):
            sel = family == group
            if sel.any():
                pairs[layer, group] = np.column_stack((b[sel], a[sel]))
        if evidence and layer == "current" and (layer, "house") in pairs:
            revised = pairs[layer, "house"]
            if "row" in evidence:
                revised, actions = corrected_house(v, c, trial, delta, evidence, original, b, a, family)
                if "renew" in evidence:
                    score_fresh(v, c, trial, shifted, evidence, original, pairs, actions)
            pairs["revised", "house"] = revised
    block = fit.equations(v)
    if block["scan_count"]:
        score_scan(v, c, trial, shifted, pairs, packet)
        require(len(pairs["scan", "house"]) == block["scan_count"], "scan population")
    data = {k:q for k, q in pairs.items() if k[0] in ("current", "archive")}
    require(sum(len(q) for q in data.values()) == block["count"][0] and
            sum(len(q) for (_, name), q in data.items() if name == "house") == block["count"][1] and
            len(pairs.get(("fresh", "house"), ())) == block["new_count"] and
            len(packet["contour_frame"]) == block["bands"], "changed replay population")
    b, a = packet["contour_before"], packet["contour_after"]
    if "index_flat" in evidence:
        tips = list(check_tips(v, evidence, packet, pairs, trial, shifted))
    readings = []
    if len(b):
        for i, name in enumerate(("contour_x", "contour_y")):
            pairs["image", name] = np.column_stack((b[:, i], a[:, i]))
        f = field(v.w)
        raw = fit.readings(v, f, c)
        readings = list(components(v, c, trial, f, shifted, raw, a))
        if "print_control" in v.settings:
            score_print(v, raw, c, trial, shifted, pairs, readings)
        arc = raw[:, -1]
        packet["arc_before"], packet["arc_after"] = arc, arc+a[:, 0]-b[:, 0]
        pairs["image", "arc_x"] = np.column_stack((arc, packet["arc_after"]))
    for key in ("mid", "flow", "error_bound", "reverse_bound"):
        x, y = packet[key+"0"], packet[key]
        ok = np.isfinite(x) & np.isfinite(y)
        require(len(x) == len(c.pts)-1 and np.array_equal(np.isfinite(x), np.isfinite(y)),
                "changed motion coverage")
        if ok.any():
            pairs["motion", key] = np.column_stack((x[ok], y[ok]))
    keep = {k:vec for k, vec in packet.items() if k.startswith(("frame_", "archive_", "flow", "support",
            "mid", "error_bound", "reverse_bound", "contour_", "arc_", "scan_")) or k == "pts"}
    return pairs, keep, readings, actions, tips


def summaries(pairs, **tags):
    for (layer, key), values in pairs.items():
        yield dict(**tags, layer=layer, group=key, **metrics(*values.T))
    for layer in ("current", "archive"):
        batch = [q for (name, _), q in pairs.items() if name == layer]
        if batch:
            yield dict(**tags, layer=layer, group="all", **metrics(*np.concatenate(batch).T))


def validate(all_views, out, pool, delta):
    """Pool individual residuals, keeping the archive separate from the working set."""
    from collections import defaultdict
    from .ptz_report import csv_file
    manifest = read(out/"fit.json")
    require(manifest["inputs"] == digest(out/"inputs.json") and
            set(manifest["shots"]) == {v.name for v in all_views} and
            np.allclose(manifest["delta_cm"], delta, atol=1.e-10, rtol=0.), "different joint fit")
    archive, partitions, shots, readings = {}, defaultdict(list), [], []
    actions, tips = [], []
    exposures = 0
    results = pool.map(lambda v: replay_shot(v, out, manifest), all_views)
    for v, (pairs, details, ablation, changes, flat) in zip(all_views, results, strict=True):
        actions.extend(changes)
        tips.extend(flat)
        readings.extend(ablation)
        tags = dict(programme=v.pg, mount=v.mount, shot=v.shot, mode=manifest["shots"][v.name]["mode"])
        shots.extend(summaries(pairs, **tags))
        exposures += len(details["pts"])
        archive.update({v.name+"_"+k:value for k, value in details.items()})
        for pg in (v.pg, "all"):
            for mount in (v.mount, "all"):
                partitions[pg, mount].append(pairs)
        print(v.name, "replayed", len(details["pts"]), flush=True)
    groups = []
    for (pg, mount), batches in partitions.items():
        keys = sorted(set().union(*(p.keys() for p in batches)))
        current = {k:np.concatenate([p[k] for p in batches if k in p]) for k in keys}
        groups.extend(summaries(current, programme=pg, mount=mount))
    csv_file(out/"shots.csv", shots)
    csv_file(out/"groups.csv", groups)
    csv_file(out/"ablation.csv", readings)
    outputs = ["fit.json", "shots.csv", "groups.csv", "ablation.csv", "replay.npz"]
    for file, table in (("edge_actions.csv", actions), ("tips.csv", tips)):
        if table:
            csv_file(out/file, table)
            outputs.append(file)
    fit.save(out/"replay.npz", **archive)
    total = {r["layer"]+"_"+r["group"]:r["n"] for r in groups if r["programme"] == r["mount"] == "all"}
    fit.save_json(out/"summary.json", dict(shots=len(all_views), exposures=exposures, held_out=0,
                  intervals=exposures-len(all_views), counts=total, delta_cm=manifest["delta_cm"],
                  hashes={k:digest(out/k) for k in outputs}))
