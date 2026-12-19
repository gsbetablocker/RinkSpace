"""Native motion checks across prints and a paired continuous-PTZ experiment."""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import sparse

from . import ptz_convergence as base, ptz_house_fit as house, ptz_house_local as local
from . import ptz_panel_join as joint
from ..review import ptz_panel_motion as image, ptz_panel_shape as panel
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def survey_key():
    return local.source_key(survey, image.candidates, image.capture, image.upright_records,
                            image.Match, image.match, image.midpoint, image.segment, image.centres,
                            image.sweep.inventory, image.sweep.ptz_conflicts.incidence,
                            image.tr.vertical_profiles, image.tr.vertical_step, image.frames,
                            panel.edges.mask_data, panel.edges.occlusions, panel.edges.footprint)+str(
        (image.PROBES, image.ENDS, image.sweep.HEIGHTS.tolist()))


def survey(v, out, code):
    """Decode into shot-local memory, store only the per-exposure ledger and a digest of the samples."""
    file = out/"sides"/(v.name+".npz")
    c = v.camera()
    key = dict(source=v.w["source_sha256"], camera=v.camera_sha, field=v.w["field"], code=code,
               mask=v.w["mask_sha256"], hud=str((v.w["hud"], v.settings["hud"])), clock=c.pts)
    if not file.exists():
        g = field(v.w)
        g.core.motion_projection_threads = 1
        sites = image.candidates(g, c)
        rows, raw_hash = [], ""
        if sites is not None:
            raw, safe = image.capture(v, c, sites)
            raw_hash = hashlib.sha256(raw.tobytes()+safe.tobytes()).hexdigest()
            rows = list(image.upright_records(g, c, sites, raw, safe))
            require(len(rows) == len(sites[0]), "missing side review")
        fields = {}
        for name in ("frame", "pts", "panel", "path", "side", "reason", "x", "y", "speed", "gradient",
                     "midpoint", "reference", "ratio", "ref_speed", "upper", "lower", "profile", "blur",
                     "rms", "test", "fractional", "fractional_ok", "transfer_error"):
            if name in ("pts", "frame", "reference", "path"):
                values = np.asarray([r.get(name, -1) for r in rows], dtype=np.int64)
            elif name in ("panel", "side", "reason"):
                values = np.asarray([r[name] for r in rows], dtype=str)
            else:
                values = np.asarray([r.get(name, np.nan) for r in rows], dtype=np.float32)
            fields["pid" if name == "path" else name] = values
        house.save(file, **key, raw_hash=raw_hash, **fields)
        print("uprights", v.name, len(rows), int((fields["reason"] == "accepted").sum()), flush=True)
    data = arrays(file)
    require(all(np.array_equal(data[k], val) for k, val in key.items())
            and np.array_equal(c.pts[data["frame"]], data["pts"]), "changed upright sample")
    return data


def pairs(v, out, plan):
    """Apply the same code to the two copies. Only the tested instance enters the trial."""
    result, target = [], None
    for label in (plan["instance"], plan["twin"]):
        path = out.parent/"panel"/"native"/(v.name+"_"+label+".npz")
        if not path.exists():
            continue
        g, c = field(v.w), v.camera()
        g.core.motion_projection_threads = 1
        data = arrays(path)
        sz, links, checks = image.panel_links(v, g, c, plan, label, data)
        result.extend(checks)
        if label == plan["instance"] and links:
            target = sz, links
    return result, target


def relative_matrix(links):
    """Subtract the scaled reference and whiten the covariance caused by reusing its two endpoint groups."""
    n = len(links)
    ratio = np.array([link.ratio for link in links])
    j = np.arange(2*n)
    target = 4*(j//2)+j%2
    M = sparse.csr_matrix((np.r_[np.ones(2*n), -np.repeat(ratio, 2)],
                           (np.r_[j, j], np.r_[target, target+2])), shape=(2*n, 4*n))
    # For unit noise on each original endpoint the covariance is I + r r^T
    # within each (reference exposure, physical side, endpoint) group.
    groups = {}
    for i, link in enumerate(links):
        groups.setdefault((link.part, link.reference), []).append(i)
    W = sparse.eye(n, format="lil")
    for use in groups.values():
        r = ratio[use]
        W[np.ix_(use, use)] = np.eye(len(r))-np.outer(r, r)*(1.-1./np.sqrt(1.+r@r))/(r@r)
    return M, sparse.kron(W.tocsr(), sparse.eye(2), format="csr")


def paired_sites(g, c, m, plan, config, target):
    sz, links = target
    j = np.array([[link.frame, link.reference] for link in links])
    h = np.array([link.stations for link in links])
    slope = np.array([link.slope for link in links]).reshape(-1)
    xy = sz[np.tile(h, (1, 2)).reshape(-1)]
    plane = panel.Plane.create(g, plan["instance"])
    row = SimpleNamespace(g=g, j=np.repeat(j.ravel(), 2), sz=xy, n=np.c_[np.ones(len(slope)), -slope],
                          xyz=panel.surface(g, xy), basis=joint.offsets(plane, xy, m, plan, config))
    row.uv = joint.project(row, c, np.zeros(len(joint.PARAMS)))
    return row


def displacement(row, cam, delta):
    return np.sum(row.n*(joint.project(row, cam, delta)-row.uv), axis=1)


def contrasts(v, g, c, cm, B, plan, config, cuts, target):
    """Share the additional precision of a side across slope and motion. Preserve all source normals."""
    eq, seen = [], set()
    if cuts is not None:
        M = joint.incidence(cuts)
        A, D = joint.design(cuts, cm, v.w["metres"], B, np.arange(len(cuts.j)), cuts.n)
        ids = M.indices[M.indptr[:-1]]
        keys = list(zip(cuts.part[ids], cuts.j[ids]))
        seen = set(keys)
        require(len(seen) == M.shape[0], "duplicate native contrast")
        matched = {(link.part, link.frame) for link in target[1]} if target else set()
        w = np.array([1./np.sqrt(3.) if k in matched else 1. for k in keys])
        op = sparse.diags(w)@M
        eq.append((op@A, op@D, op@cuts.error))
    if target:
        row = paired_sites(g, c, v.w["metres"], plan, config, target)
        links = target[1]
        M, W = relative_matrix(links)
        A, D = joint.design(row, cm, v.w["metres"], B, np.arange(len(row.j)), row.n)
        y = np.concatenate([link.shift for link in links])-M@displacement(row, cm, np.zeros(len(joint.PARAMS)))
        weight = [1./np.sqrt(3. if (link.part, link.frame) in seen else 2.) for link in links]
        L = sparse.diags(np.repeat(weight, 2))@W
        eq.append((L@(M@A), L@(M@D), L@y))
    if eq:
        return sparse.vstack([x[0] for x in eq], format="csr"), np.vstack([x[1] for x in eq]), np.concatenate([x[2] for x in eq])


def block(v, out, spec, risk, plan, config, target):
    g, c, cm, b = joint.setup(v, out)
    K, B, rows = joint.restored(v, g, c, cm, b, out.parent, spec, risk, plan, config)
    m = v.w["metres"]
    path = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
    cuts = joint.transects(v, g, c, cm, arrays(path), plan, config) if path.exists() else None
    linked = contrasts(v, g, c, cm, B, plan, config, cuts, target)
    fit = joint.eliminate(K, (joint.factors(r, c, cm, m, B) for r in rows), linked, config["contrast_sigma_px"])
    fit["response"] = (B@fit["response"]).reshape(*cm.ctrl.shape, -1)
    return fit


def link_audit(v, out, system, result, plan, config, target):
    """Report direct relative constraints separately from positions inferred via a reference edge."""
    g, c, cm, _ = joint.setup(v, out)
    row = paired_sites(g, c, v.w["metres"], plan, config, target)
    links = target[1]
    M, _ = relative_matrix(links)
    transfer = np.vstack([link.shift+link.anchor*link.ratio for link in links])
    y = np.concatenate([link.shift for link in links])
    relative, anchored = [], []
    for mode, cam in zip(joint.MODES, joint.cameras(c, cm, system, result)):
        pred = displacement(row, cam, result[mode])
        relative.append((y-M@pred).reshape(-1, 2))
        anchored.append(transfer-pred.reshape(-1, 4)[:, :2])
    values, absolute = np.stack(relative, axis=-1), np.stack(anchored, axis=-1)
    groups = {}
    parts = np.array([link.part for link in links])
    items = []
    for k, link in enumerate(links):
        item = dict(name=v.name, pg=v.pg, mount=v.mount, feature=link.part, pts=int(c.pts[link.frame]),
                    reference=int(c.pts[link.reference]), upper=link.shift[0], lower=link.shift[1])
        if np.isfinite(transfer[k]).all():
            item.update(inferred_top=transfer[k, 0], inferred_bottom=transfer[k, 1])
            item.update({name:err for name, err in zip(joint.MODES, absolute[k, 1]-absolute[k, 0])})
        items.append(item)
    for key in np.unique(parts):
        mask = parts == key
        groups["relative_"+key] = values[mask].reshape(-1, len(joint.MODES))
        use = mask & np.isfinite(transfer).all(1)
        if use.any():
            groups["inferred_"+key] = absolute[use, 1]-absolute[use, 0]
    return groups, items


def trial(views, root, out, plan, config, targets, workers):
    spec = read(root/"ptz_arc_scale.json")
    folder = out.parent/"joint_panel"
    previous = read(folder/"summary.json")["totals"]
    used = {r["group"] for r in base.corners.read_rows(folder/"metrics.csv") if r["target"] == "source"}
    active = [v for v in views if v.name in used or targets.get(v.name) or v.prior or
              (out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")).exists()]
    risks = base.risks_by_shot(out.parent/"identity")
    with ThreadPoolExecutor(workers) as pool:
        systems = dict(zip([v.name for v in active], pool.map(
            lambda v:block(v, out, spec, risks[v.name], plan, config, targets.get(v.name)), active)))
        result, report = joint.solve(systems, config["prior_mm"])
        print("new shear", report["split"], flush=True)
        tested = list(pool.map(lambda v:joint.audit(v, out, systems.get(v.name), plan, config, result), views))
    samples = []
    for v, (_, groups, _) in zip(views, tested):
        if v.name in targets:
            extra, details = link_audit(v, out, systems[v.name], result, plan, config, targets[v.name])
            groups.update(extra)
            samples.extend(details)
    extra = list(joint.additional(views, root, out, plan, config, result))
    csv_file(out/"clock.csv", [r for r, _, _ in tested])
    csv_file(out/"metrics.csv", list(joint.metrics(tested, "all")))
    csv_file(out/"extra.csv", list(joint.metrics(extra, "broadcast")))
    csv_file(out/"drift.csv", [q for _, _, rows in tested+extra for q in rows])
    csv_file(out/"relative.csv", samples)
    totals = {k:sum(t[k] for t, _, _ in tested) for k in ("rows", "added", "frames", "middle", "visible", "visible_mid")}
    totals.update(shots=len(tested), programmes=len({v.pg for v in views}), clips=len(extra),
                  contrasts=sum(len(r) for _, _, r in tested),
                  archive=sum(len(z.get("archive", [])) for _, z, _ in tested),
                  source=sum(len(z.get("source", [])) for _, z, _ in tested))
    require(all(val == previous[k] for k, val in totals.items())
            and sum(b["n"] for b in systems.values()) == totals["contrasts"]+2*len(samples),
            "lost baseline or motion support")
    totals["links"] = len(samples)
    return dict(totals=totals, models=report)


def sections(v, ledger, out, config):
    segments = config["segments"]
    if not np.any((ledger["reason"] == "no_anchor") & np.isin(ledger["panel"], list(segments))):
        return []
    c, g = v.camera(), field(v.w)
    g.core.motion_projection_threads = 1
    file = out/"segments"/(v.name+".npz")
    key = dict(ledger=digest(out/"sides"/file.name), segments=str(segments),
               sampler=local.source_key(image.short_sections, image.capture))
    if not file.exists():
        sites = image.short_sections(g, c, ledger, segments)
        if sites is None:
            return []
        raw, safe = image.capture(v, c, sites)
        house.save(file, **key, raw=raw, safe=safe, j=sites[0], pid=sites[1], sign=sites[2],
                   speed=sites[3], pitch=sites[4], centre=sites[5][:, 8])
    d = arrays(file)
    require(all(np.array_equal(d[k], x) for k, x in key.items()), "stale short section capture")
    # Only the coordinates at mid-height are recorded by upright_records.
    sites = (d["j"], d["pid"], d["sign"], d["speed"], d["pitch"],
             np.broadcast_to(d["centre"][:, None], (len(d["j"]), 17, 2)), None)
    return list(image.upright_records(g, c, sites, d["raw"], d["safe"]))


def source_check(v, out, plan, config, target):
    """Compare source x with the projected edge and two separate rereadings at the measured image row."""
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    label = plan["instance"]
    path = out.parent/"panel"/"native"/(v.name+"_"+label+".npz")
    lines = {}
    if path.exists():
        m = v.w["metres"]
        d = arrays(path)
        p = panel.Plane.create(g, label)
        pattern = panel.sections(g, p, label, plan, m)
        uv, _, scale, _ = panel.geometry(g, c, pattern, d["idx"], m)
        delta, _ = panel.read_sections(d, pattern, scale, plan)
        colour = joint.qr_readings(v, out.parent/"joint_panel", plan)
        blue = joint.obs.colour_delta(pattern, d, colour)
        qr = joint.obs.qr_sections(pattern)
        links = {(link.part, link.frame):link for link in target[1]} if target else {}
        for part in ("qr_left", "qr_right"):
            sl = pattern[0][part]
            ci = np.flatnonzero(np.isin(qr, np.arange(sl.start, sl.stop)))
            for i, j in enumerate(d["idx"]):
                key = part, int(j)
                x, y = uv[i, sl].T
                for method, a in (("direct", delta[i, sl]), ("chroma", blue[i, ci])):
                    ix = panel.line_fit(y, a, a, 36., 8)
                    if ix is not None:
                        pos = x[ix]+a[ix]
                        slope = panel.tr.slope(y[ix], pos, .48*np.ptp(y[ix]))
                        if slope is not None:
                            lines[key, method] = (y[ix].min(), y[ix].max(), slope, np.median(pos-slope*y[ix]))
                if key in links and np.isfinite(links[key].anchor).all():
                    link = links[key]
                    pos = x[[3, 13]]+link.shift+link.ratio*link.anchor
                    slope = (pos[1]-pos[0])/(y[13]-y[3])
                    lines[key, "transfer"] = (y[3], y[13], slope, pos[0]-slope*y[3])
    for batch, gf, packet, station in house.packets(v, g, c):
        use = joint.select(gf, packet, label)
        if not len(use):
            continue
        src = joint.original(v, gf, c, packet, station, use, plan, config, batch)
        proj = joint.project(src, c, np.zeros(len(joint.PARAMS)))
        names, material, locked = joint.material.provenance(v, batch, packet)
        plane = panel.Plane.create(gf, label)
        steps = np.linspace(0., 1., 33)
        sz = plane.coords(np.c_[steps*0., steps])
        ids = np.unique(src.j)
        left = panel.screen(gf, c, sz, ids)
        for k in np.flatnonzero(np.isin(src.part, ["qr_left", "qr_right"])):
            x, y = src.uv[k]
            j = int(src.j[k])
            index = use[k]
            row = dict(name=v.name, pg=v.pg, mount=v.mount, batch=batch, frame=j, pts=int(c.pts[j]),
                       feature=src.part[k], row=int(packet["row"][index]), x=x, y=y,
                       locked=int(locked[index]), material=names[material[index]], identity="unchanged",
                       working=float(src.n[k]@(src.uv[k]-proj[k])), model_x=proj[k, 0], model_y=proj[k, 1])
            i = ids.searchsorted(j)
            if src.part[k] == "qr_left" and not left["status"][i].any():
                xp, yp = left["uv"][i].T
                if (np.diff(yp) > 0.).all() and yp[0] <= y <= yp[-1]:
                    row["alternative"] = x-np.interp(y, yp, xp)
            for method in ("direct", "transfer", "chroma"):
                line = lines.get(((src.part[k], j), method))
                if line and line[0] <= y <= line[1]:
                    row[method] = x-(line[2]*y+line[3])
                    if method != "transfer":
                        row[method+"_slope"] = line[2]
            yield row


def seed_profile(v, profile):
    root = Path(v.prior["packet"]).resolve().parent.parent
    path = (root/profile["file"]).resolve()
    require(root in path.parents and digest(path) == profile["sha256"], "changed native search evidence")
    return path


def seed_distance(row, sample, method):
    """Signed shortest distance to the fitted edge. Any bounded normal search can cover at most its radius."""
    x, y = sample["search_uv"]
    slope = row[method+"_slope"]
    return (x-row["x"]+row[method]-slope*(y-row["y"]))/np.hypot(1., slope)


def attach_seeds(v, records, profile):
    """Join on the unmodified PTS, path and exact UV, without inferring the seed from the current camera."""
    path = seed_profile(v, profile)
    d = arrays(path)
    with np.load(v.prior["packet"]) as z:
        require(str(d["source_sha256"]) == str(z["source_sha256"]) == v.w["source_sha256"]
                and str(z["geometry_sha256"]) == str(d["geometry_sha256"])
                and (int(d["time_base_num"]), int(d["time_base_den"])) == tuple(v.w["tb"])
                and str(d["camera_sha256"]) == profile["camera"], "different search inputs")
        paths = z["path"]
    mat = profile["material"]
    data = d["rows"][d["rows"]["material"] == mat]
    samples = {(int(r["pts"]), r["path"], *r["uv"]):r for r in data}
    radius = profile["radius_px"]
    require(len(samples) == len(data) and np.isfinite(radius) and radius > 0., "ambiguous search records")
    n = 0
    for r in records:
        if r["batch"] != "archive" or r["material"] != mat:
            continue
        s = samples[r["pts"], paths[r["row"]], r["x"], r["y"]]
        require(abs(s["offset_px"]) <= radius and np.allclose(
            s["uv"], s["search_uv"]+s["offset_px"]*s["search_normal"], rtol=0., atol=1.e-5),
            "unexpected archived displacement")
        r.update(search_x=s["search_uv"][0], search_y=s["search_uv"][1], radius=radius,
                 measured_nx=s["normal"][0], offset=s["offset_px"])
        n += 1
        for method in ("direct", "chroma"):
            if method in r:
                r["seed_"+method] = seed_distance(r, s, method)
        if r["agree"]:
            r["unreachable"] = int(min(abs(r["seed_direct"]), abs(r["seed_chroma"])) > radius
                                   and r["seed_direct"]*r["seed_chroma"] > 0.)
    require(n > 0, "no corresponding search records")


def cross_check(records):
    """Interpolate current raw x only between bracketing rows on the same exposure and side."""
    current = {}
    for r in records:
        r["agree"] = int("direct" in r and "chroma" in r and abs(r["direct"]-r["chroma"]) <= 1.5)
        if r["agree"]:
            r["displaced"] = int(min(abs(r["direct"]), abs(r["chroma"])) > 5.)
        if r["batch"] == "current":
            current.setdefault((r["pts"], r["feature"]), []).append(r)
    for r in records:
        if r["batch"] != "archive":
            continue
        pts = current.get((r["pts"], r["feature"]), [])
        before = max((q for q in pts if q["y"] <= r["y"]), key=lambda q:q["y"], default=None)
        after = min((q for q in pts if q["y"] >= r["y"]), key=lambda q:q["y"], default=None)
        if before and after and 0. < after["y"]-before["y"] <= 32.:
            t = (r["y"]-before["y"])/(after["y"]-before["y"])
            r.update(current=r["x"]-((1.-t)*before["x"]+t*after["x"]), before=before["row"], after=after["row"])


def identity_check(v, out, plan, config, target, profile=None):
    items = list(source_check(v, out, plan, config, target))
    image.inspect_rows(v, v.camera(), items)
    cross_check(items)
    if profile:
        attach_seeds(v, items, profile)
    return items


LEDGER = ("panel", "side", "reason", "pts", "speed", "reference", "gradient", "midpoint", "upper", "lower",
          "profile", "blur", "rms", "test", "fractional", "fractional_ok", "transfer_error")


def combine(v, data, short):
    """One validation record per original (PTS, path), even after re-reading a shorter part."""
    n = len(data["frame"])
    z = {k:data[k].astype("U32") if k == "reason" else data[k].copy() for k in LEDGER}
    z.update(name=np.full(n, v.name), pg=np.full(n, v.pg), mount=np.full(n, v.mount),
             segmented=np.zeros(n, bool))
    lookup = {(t, k):i for i, (t, k) in enumerate(zip(data["pts"], data["pid"]))}
    require(len(lookup) == n, "duplicate visible panel side")
    for r in short:
        i = lookup[r["pts"], r["path"]]
        require(not z["segmented"][i] and z["reason"][i] == "no_anchor"
                and z["panel"][i] == r["panel"] and z["side"][i] == r["side"], "bad short edge")
        z["segmented"][i] = True
        for key in LEDGER:
            z[key][i] = r.get(key, -1 if key == "reference" else np.nan)
    return z


def side_summary(z):
    """Do not infer accuracy on missing midpoints or suppress failed perturbation tests."""
    reason = z["reason"]
    accepted = reason == "accepted"
    attempted = z["reference"] >= 0
    check = (z["fractional_ok"] == 1) & (z["fractional"] <= 1.)
    both = np.isfinite(z["gradient"]+z["midpoint"])
    speed = abs(z["speed"])
    groups = [("all", "all", np.ones(len(speed), bool))]
    for key in ("pg", "panel", "mount"):
        groups.extend((key, value, z[key] == value) for value in np.unique(z[key]))
    for key, name, subset in groups:
        for motion, mask in (("all", subset), ("slow", subset & (speed < 5.)),
                             ("medium", subset & (speed >= 5.) & (speed < 15.)), ("fast", subset & (speed >= 15.))):
            if not mask.any():
                continue
            row = dict(group=key, name=name, motion=motion, n=int(mask.sum()),
                       attempts=int((mask & attempted).sum()), segmented=int((mask & z["segmented"] & accepted).sum()),
                       caution=int((mask & accepted & ~check).sum()), checked=int((mask & accepted & check).sum()))
            for k in ("accepted", "unresolved", "unstable", "no_anchor", "masked", "scale_or_self"):
                row[k] = int((mask & (reason == k)).sum())
            for tag, take in (("all_pairs", attempted), ("paired", accepted), ("verified", accepted & check)):
                ix = mask & take & both
                row[tag] = int(ix.sum())
                if not ix.any():
                    continue
                for col in ("gradient", "profile"):
                    y = abs(z[col][ix]-z["midpoint"][ix])
                    row[tag+"_"+col+"_median"], row[tag+"_"+col+"_p95"] = np.percentile(y, [50, 95])
            yield row


def side_output(views, out, config, workers):
    code = survey_key()

    def read_view(v):
        data = survey(v, out, code)
        return combine(v, data, sections(v, data, out, config))

    with ThreadPoolExecutor(workers) as pool:
        all_data = list(pool.map(read_view, views))
    z = {k:np.concatenate([a[k] for a in all_data]) for k in all_data[0]}
    summary = list(side_summary(z))
    csv_file(out/"sides.csv", summary)
    risk = np.isin(z["reason"], ["unresolved", "unstable"]) | ((z["reason"] == "accepted") &
           ((z["fractional_ok"] != 1) | (z["fractional"] > 1.)))
    csv_file(out/"attention.csv", [{k:a[i] for k, a in z.items()} for i in np.flatnonzero(risk)])
    return {k:summary[0][k] for k in ("n", "attempts", "accepted", "segmented", "caution", "checked", "paired")}


def qr_output(views, out, plan, workers):
    with ThreadPoolExecutor(workers) as pool:
        items = list(pool.map(lambda v:pairs(v, out, plan), views))
    targets = {v.name:target for v, (_, target) in zip(views, items) if target is not None}
    records = [r for checks, _ in items for r in checks]
    old = {(r["name"], int(r["pts"])):r for r in base.corners.read_rows(out.parent/"joint_panel"/"width.csv")
           if r.get("injected_change")}
    current = [r for r in records if r["panel"] == plan["instance"]]
    require(len(old) == len(current) and set(old) == {(r["name"], r["pts"]) for r in current},
            "incomplete paired QR comparison")
    for row in current:
        prev = old[row["name"], row["pts"]]
        require(int(prev["reference"]) == row["reference"] and abs(float(prev["speed"])-row["speed"]) < 1.e-6,
                "different reference or motion")
        row.update(previous=float(prev["profile"]), previous_expand=float(prev["injected_change"]),
                   gradient=prev["gradient"])
    csv_file(out/"qr.csv", records)
    counts = dict(pairs=len(current), twin=len(records)-len(current),
                  previous_fail=sum(abs(r["previous_expand"]-6.) > 1. for r in current),
                  fail=sum(not r["valid"] or abs(r["expand"]-6.) > 1. for r in current))
    return targets, counts


def positions(views, out, targets, plan, config, workers, profiles):
    previous = base.corners.read_rows(out.parent/"joint_panel"/"metrics.csv")
    names = {r["group"] for r in previous if r["target"] == "source_qr"}
    active = [v for v in views if v.name in names or v.prior]
    with ThreadPoolExecutor(workers) as pool:
        require(set(profiles) <= {v.name for v in active}, "unknown archived shot")
        results = pool.map(lambda v:identity_check(v, out, plan, config, targets.get(v.name), profiles.get(v.name)), active)
        records = [r for group in results for r in group]
    expected = sum(int(r["n"]) for r in previous if r["group"] == "all" and
                   r["target"] in ("source_qr_left", "source_qr_right", "archive_qr_left", "archive_qr_right"))
    require(len(records) == expected, "incomplete source QR review")
    keys = ("name", "pts", "row", "feature", "batch", "material", "locked", "x", "y", "identity", "direct",
            "transfer", "chroma", "current", "before", "after", "agree", "displaced", "direct_slope",
            "chroma_slope", "search_x", "search_y", "radius", "measured_nx", "offset", "seed_direct",
            "seed_chroma", "unreachable")
    csv_file(out/"cross.csv", [{k:r[k] for k in keys if k in r} for r in records], keys)
    derived = set(keys[keys.index("chroma"):])
    csv_file(out/"positions.csv", [{k:v for k, v in r.items() if k not in derived} for r in records])
    flagged = [r for r in records if r["identity"] == "outer_left"]
    table = []
    for name, batch in sorted({(r["name"], r["batch"]) for r in flagged}):
        rows = [r for r in flagged if r["name"] == name and r["batch"] == batch]
        item = dict(name=name, batch=batch, n=len(rows), exposures=len({r["pts"] for r in rows}),
                    locked=sum(r["locked"] for r in rows))
        for col, values in (("source_x", [r["x"]-r["model_x"] for r in rows]),
                            ("source_y", [r["y"]-r["model_y"] for r in rows]),
                            ("outer_x", [r["alternative"] for r in rows])):
            item[col+"_median"], item[col+"_p95"] = np.percentile(np.abs(values), [50, 95])
        table.append(item)
    csv_file(out/"identity.csv", table)
    return dict(rows=len(records), outer=len(flagged), locked=sum(r["locked"] for r in flagged),
                seeds=sum("radius" in r for r in records), tested=sum("unreachable" in r for r in records),
                unreachable=sum(r.get("unreachable", 0) for r in records),
                exposures=len({(r["name"], r["pts"]) for r in flagged}))


def run(args):
    """Survey the paired prints, re-read source pixels and refit the declared panel with the continuous cameras."""
    root = args.spec.resolve().parent
    file = root/"ptz_panel_motion.json"
    conf = read(file)
    require(conf["schema"] == "rinkspace.ptz-panel-motion/1" and isinstance(conf["segments"], dict),
            "invalid motion survey")
    plan, config = read(root/"ptz_panel_shape.json"), read(root/"ptz_panel_join.json")
    cv2.setNumThreads(1)
    joint.run(args)
    views, ref = local.view_pool(args)
    profiles = conf.get("archive_profiles", {})
    for v in views:
        if v.name in profiles:
            seed_profile(v, profiles[v.name])
    parent = (ref/"opening_joint"/"separation").resolve()
    out = parent/"panel_motion"
    require(out.resolve() == out, "invalid motion review folder")
    for folder in (out/"sides", out/"segments"):
        require(folder.resolve() == folder, "invalid motion samples folder")
        folder.mkdir(exist_ok=True, parents=True)
    key = dict(previous=digest(parent/"joint_panel"/"summary.json"), config=digest(file),
               session=digest(Path(__file__)), review=digest(Path(image.__file__)),
               sampler=survey_key(), provenance=local.source_key(joint.material.provenance))
    receipt = out/"summary.json"
    if receipt.exists():
        record = read(receipt)
        require(record["key"] == key and all(digest(out/k) == val for k, val in record["hashes"].items()),
                "changed panel motion evidence")
        print("verified panel motion", record["totals"], record["qr"], record["identity"], flush=True)
        return 0
    sides = side_output(views, out, conf, args.workers)
    print("panel motion sides", sides, flush=True)
    targets, qr = qr_output(views, out, plan, args.workers)
    ids = positions(views, out, targets, plan, config, args.workers, profiles)
    print("paired QR", qr, ids, flush=True)
    result = trial(views, root, out, plan, config, targets, args.workers)
    paths = [out/(k+".csv") for k in ("sides", "attention", "positions", "identity", "qr", "cross",
                                      "metrics", "extra", "relative", "clock", "drift")]
    paths.extend(sorted((out/"sides").glob("*.npz")))
    paths.extend(sorted((out/"segments").glob("*.npz")))
    hashes = {p.relative_to(out).as_posix():digest(p) for p in paths}
    save_json(receipt, dict(key=key, hashes=hashes, sides=sides, qr=qr, identity=ids, **result))
    print("panel motion", result["totals"], flush=True)
    return 0
