"""Paired material readings, camera replay and decision evidence for a PTZ experiment."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from html import escape
from pathlib import Path

import numpy as np

from rinkspace.session.ptz_experiment import save_arrays
from .ptz_audit import save_json
from .ptz_compare import NAMES, median
from .ptz_experiment_report import (LABEL, MARGINS, audit_windows, metric_table,
                                     regression_segments, union_counts, worst_change)
from .ptz_geometry import field, on_ice
from .ptz_inputs import cameras, read, digest, require
from .ptz_materials import DIRECTIONS, LAYERS, READERS
from .ptz_mounts import identity, SCALES
from .ptz_report import csv_file
from .ptz_signals import finite, source_time

MODELS = ("baseline", "ptz", "shared", "recovered")
TITLES = ("登记", "仅 PTZ", "原共享方案", "筛选机座后重拟合")
METRICS = ("board_near", "board_far", "board_top", "board_bottom", "fixed_cm", "direct_px", "inferred",
           "inferred_cm", "tip", "right_px", "left_px", "edge", "target", "control", "lane", "other_ice",
           "ad_near", "ad_far", "fixed", "speed", "accel", "midpoint", "ice_shift_cm", "activity_cm")
LABELS = dict(LABEL, direct_px="直接冰面固定点", inferred="线条推算交点", inferred_cm="推算交点反投")


def summary(x):
    x = np.array(x, float)
    live = x[np.isfinite(x)]
    if not len(live):
        return dict(n=0, p25=None, p50=None, p75=None, mad=None)
    q = np.percentile(live, [25, 50, 75])
    return dict(n=len(live), p25=finite(q[0]), p50=finite(q[1]), p75=finite(q[2]),
                mad=finite(np.median(abs(live-q[1]))))


def robust_circles(xy):
    """Fit circles on the ice, never take an image ellipse centre as a world point."""
    good = np.isfinite(xy).all(axis=2)
    a = np.nan_to_num(xy)
    xy0 = np.sum(a, axis=1)/np.maximum(good.sum(axis=1)[:, None], 1)
    radius = np.linalg.norm(a-xy0[:, None, :], axis=2)
    r = (radius*good).sum(axis=1)/np.maximum(good.sum(axis=1), 1)
    valid = good.sum(axis=1) >= 10
    for _ in range(8):
        offset = a-xy0[:, None]
        length = np.linalg.norm(offset, axis=2)
        d = np.concatenate((offset/np.maximum(length[:, :, None], 1e-9),
                            np.ones((*good.shape, 1))), axis=2)
        error = length-r[:, None]
        w = good*np.minimum(1., 1.5/np.maximum(abs(error), 1e-7))
        h = d.transpose(0, 2, 1) @ (d*w[:, :, None])
        valid &= np.linalg.eigvalsh(h)[:, 0] > .02*np.maximum(w.sum(axis=1), 1.)
        g = np.einsum("nkj,nk->nj", d, w*error)
        step = np.linalg.solve(h[valid], g[valid, :, None])[..., 0]
        xy0[valid] += step[:, :2]
        r[valid] += step[:, 2]
    result = np.c_[xy0, r]
    result[~valid | (r <= 0)] = np.nan
    return result


def trial_camera(c, name, trial, dest):
    if name == "baseline":
        return c
    base = dest if name == "recovered" else trial
    with np.load(base/(name+".npz")) as z:
        require(np.array_equal(c.pts, z["pts"]) and np.array_equal(c.time, z["time"]), "camera clock")
        return replace(c, rig=z["rig"], ctrl=z["ctrl"])


def same_pixels(item, targets):
    """For a matched view pair, transport exactly the same set of opposing edge readings."""
    w, src, trial, dest = item
    with np.load(dest/"edges.npz") as z, np.load(dest/"material.npz") as a:
        pairs, labels, fits = z["pairs"], z["labels"], z["fits"]
        layer = z["rays"][:, :, :, 1]
        layout = a["layout"]
        pts = a["pts"]
    sides = [np.flatnonzero(labels[pairs[:, 1]] == t) for t in targets]
    both, i, j = np.intersect1d(pairs[sides[0], 0], pairs[sides[1], 0], return_indices=True)
    ab = np.stack((sides[0][i], sides[1][j]), axis=1)
    ok = np.isfinite(fits[ab, :, 1, 0]).all(axis=1)
    pair_idx, band_idx = np.nonzero(ok)
    which = ab[pair_idx].ravel()
    band = np.repeat(band_idx, 2)
    take = layer[which, band]
    paired = np.isfinite(take) & np.roll(np.isfinite(take), take.shape[1]//2, axis=1)
    ii, direction = np.nonzero(paired)
    q = layout[pairs[which, 1]]
    centre = q[:, :3]
    cm = w["metres"]*100
    r = q[np.arange(len(centre)), 3+band]
    xyz = centre[ii]+(r[ii]+take[ii, direction]/cm)[:, None]*DIRECTIONS[direction]
    times = pairs[which, 0][ii]
    stack = np.full((len(MODELS), len(which), 3), np.nan)
    uv = np.empty((len(ii), 2))
    if len(ii):
        c = cameras(w)[0]
        core = field(w).core
        projected = c.project(core, times, xyz)
        require(not projected["status"].any(), "source ray unavailable")
        uv = projected["uv"]
        for k, name in enumerate(MODELS):
            cam = trial_camera(c, name, trial, dest)
            back = on_ice(core, cam, times, uv)[0]
            xy = np.full((*take.shape, 2), np.nan)
            xy[ii, direction] = (back-centre[ii, :2])*cm
            fit = robust_circles(xy)
            fit[np.sum(np.isfinite(xy[:, :, 0]), axis=1) != paired.sum(axis=1)] = np.nan
            fit[:, 2] -= r*cm
            stack[k] = fit
    save_arrays(dest/"multi_view.npz", names=MODELS, pts=pts[pairs[which, 0]], band=band, pair_rows=which,
                point_row=ii, direction=direction, uv=uv, shifts=stack)
    return len(pair_idx)


def material_summary(items, spec, out):
    all_fits, matches, delta, compared = defaultdict(list), defaultdict(list), [], []
    records, rays, count, exposures = [], Counter(), 0, 0
    support = []
    for w, src, trial, dest in items:
        with np.load(dest/"edges.npz") as z, np.load(dest/"material.npz") as a:
            pairs, labels, fits, pts = z["pairs"], z["labels"], z["fits"], a["pts"]
            image, blocked = z["rays"], a["flags"]
            frames = pairs[:, 0]
            count += len(pairs)
            exposures += len(np.unique(frames))
            for j, label in enumerate(labels):
                subset = pairs[:, 1] == j
                if not np.any(subset):
                    continue
                for k, layer in enumerate(LAYERS):
                    data = image[subset, k]
                    flag = blocked[subset, k]
                    for m in ("all", w["mount"]):
                        all_fits[label, layer, m].append(fits[subset, k])
                    rec = dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], ring=label,
                               layer=layer, scans=len(data), rays=flag.size, clear=int((flag == 0).sum()),
                               out_or_invalid=int(((flag & 1) != 0).sum()), masked=int(((flag & 2) != 0).sum()),
                               short=int(((flag & 4) != 0).sum()))
                    rec.update({name:int(np.isfinite(data[:, :, i]).sum()) for i, name in enumerate(READERS)})
                    support.append(rec)
                    for n in np.flatnonzero(subset & np.isfinite(fits[:, k, 1, 0])):
                        v = fits[n, k]
                        records.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                            pts=int(pts[frames[n]]), time=source_time(pts[frames[n]], w["tb"]),
                            ring=label, layer=layer, dx=finite(v[1, 0]), dy=finite(v[1, 1]),
                            **{name:finite(v[m, 2]) for m, name in enumerate(READERS)}))
        with np.load(dest/"matches.npz") as z:
            ring = labels[z["house"]]
            material, kind = z["mat"], z["mats"]
            r, k, samples = z["radius"], z["layer"], z["samples"]
            valid = (z["hint"] == 0) & np.isfinite(samples[:, 1]) & (abs(r) <= 15)
            rays["raw"] += len(r)
            rays["matched"] += int(valid.sum())
            for label in np.unique(ring[valid]):
                for n, l in enumerate(LAYERS):
                    use = valid & (ring == label) & (k == n)
                    if not use.any():
                        continue
                    for idx in np.unique(material[use]):
                        part = use & (material == idx)
                        diff = np.c_[r[part], r[part, None]-samples[part]]
                        matches[label, l, "all"].append(diff)
                        matches[label, l, kind[idx]].append(diff)
        with np.load(dest/"multi_view.npz") as z:
            data = z["shifts"]
            pp = z["pair_rows"]
            for i, (a, b) in enumerate(pp.reshape(-1, 2)):
                k = int(z["band"][2*i])
                when = int(pts[frames[a]])
                meta = dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                            pts=when, time=source_time(when, w["tb"]), layer=LAYERS[k])
                for j, name in enumerate(MODELS):
                    first, second = data[j, 2*i:2*i+2]
                    compared.append(dict(**meta, camera=name, dx=finite(first[0]-second[0]),
                        dy=finite(first[1]-second[1]), dr_first=finite(first[2]), dr_second=finite(second[2])))
                for j, name in enumerate(READERS):
                    d = fits[a, k, j]-fits[b, k, j]
                    if np.isfinite(d[0]):
                        delta.append(dict(**meta, reader=name, dx=finite(d[0]), dy=finite(d[1])))
    inventory, material_rows = [], []
    for (ring, layer, mount), parts in sorted(all_fits.items()):
        a = np.vstack(parts)
        for j, reader in enumerate(READERS):
            v = a[:, j]
            matched = np.isfinite(v[:, 2]) & np.isfinite(a[:, 1, 2])
            difference = summary(v[matched, 2]-a[matched, 1, 2])
            inventory.append(dict(ring=ring, layer=layer, mount=mount, reader=reader,
                **summary(v[:, 2]), dx=summary(v[:, 0])["p50"], dy=summary(v[:, 1])["p50"],
                matched=difference["n"], paired_change=difference["p50"]))
    for (ring, layer, source), parts in sorted(matches.items()):
        a = np.vstack(parts)
        for j, reader in enumerate(READERS):
            d = a[:, j+1]
            with_data = d[np.isfinite(d)]
            if not len(with_data):
                continue
            material_rows.append(dict(ring=ring, layer=layer, source=source, reader=reader,
                **summary(d), median_absolute=finite(np.median(abs(with_data))),
                radial_median=summary(a[:, 0])["p50"]))
    rows = []
    for collection, var in ((compared, "camera"), (delta, "reader")):
        grouped = defaultdict(list)
        for row in collection:
            if row["dx"] is not None:
                grouped[row["mount"], row["layer"], row[var]].append(row)
        for (mount, layer, name), group in sorted(grouped.items()):
            xx = summary([r["dx"] for r in group])
            yy = summary([r["dy"] for r in group])
            per_shot = defaultdict(list)
            for r in group:
                per_shot[r["programme"], r["shot"]].append(r["dx"])
            rows.append(dict(mount=mount, layer=layer, variable=var, version=name, n=len(group),
                             shots=len(per_shot), largest=max(map(len, per_shot.values())), dx=xx["p50"],
                             x25=xx["p25"], x75=xx["p75"], dy=yy["p50"], y25=yy["p25"], y75=yy["p75"],
                             shot_median=finite(np.median([np.median(v) for v in per_shot.values()]))))
    for filename, data in (("material_support", support), ("radii", records), ("layers", inventory),
                           ("source_edges", material_rows), ("positions", delta), ("views", compared),
                           ("relative", rows)):
        csv_file(out/(filename+".csv"), data)
    return dict(samples=count, exposures=exposures, matches=dict(rays), layers=inventory, relative=rows,
                edges=[r for r in material_rows if r["source"] == "all"],
                lost_pairs=sum(row["dx"] is None for row in compared))



def shot_metrics(item):
    from .ptz_mounts import score_camera
    from types import SimpleNamespace
    w, src, trial, dest = item
    c = cameras(w)[0]
    f = field(w)
    arrays, detail = defaultdict(list), []
    with np.load(dest/"points.npz") as pt:
        points = tuple(pt[k] for k in ("idx", "measured", "uv", "xyz"))
        paths = pt["paths"]
    blank = (SimpleNamespace(n=0, a=dict(frame=np.empty(0, int))), [], np.empty(0, bool))
    px, cm = [], []
    with np.load(trial/"scores.npz") as old, np.load(dest/"recovered_replay.npz") as new:
        require(np.array_equal(old["pts"], new["pts"]) and list(old["names"]) == list(NAMES), "scores clock")
        require(np.isfinite(new["signed"]).all() and len(new["signed"]) == len(old["rows"]), "measured coverage")
        for model in MODELS:
            cam = trial_camera(c, model, trial, dest)
            scores, p, d, _ = score_camera(f, cam, blank, points, w["metres"]*100)
            px.append(p)
            cm.append(d)
            extra = dict(direct_px=scores["fixed"], inferred=scores["inferred"],
                         inferred_cm=scores["inferred_cm"])
            if model == "recovered":
                span = new["span_du"]
            else:
                with np.load(trial/(model+"_replay.npz")) as z:
                    span = z["span_du"]
            for j, key in enumerate(("left_px", "right_px", "upper_px", "lower_px")):
                extra[key] = abs(span[:, j])
            for key in (*METRICS, "upper_px", "lower_px"):
                v = extra[key] if key in extra else new[key] if model == "recovered" else old[key][NAMES.index(model)]
                arrays[key].append(v)
    for j, (i, measured, (p, q)) in enumerate(zip(points[0], points[1], paths)):
        label = f.paths[f.keys[p]]["label"]
        if q >= 0:
            label += " / "+f.paths[f.keys[q]]["label"]
        detail.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], row=j,
                           pts=int(c.pts[i]), time=source_time(c.pts[i], w["tb"]), material=label,
                           type="direct" if measured else "derived",
                           **{m+"_px":finite(v[j]) for m, v in zip(MODELS, px)},
                           **{m+"_cm":finite(v[j]) for m, v in zip(MODELS, cm)}))
    return {k:np.array(v) for k, v in arrays.items()}, detail, c.pts


def validate(item):
    w, src, trial, dest = item
    module = Path(__file__).resolve().parent
    require(read(dest/"material.json")["key"]["code"] == digest(module/"ptz_materials.py"),
            "changed polar reader, rerun sample")
    require(read(dest/"direct.json")["key"]["code"] == digest(module/"ptz_evidence.py"),
            "changed original pixel reader, rerun direct")
    require(read(dest/"recovered.json")["key"]["code"] == digest(module/"ptz_mounts.py"),
            "changed seed evaluation, rerun screen and refit")
    for name, payload in (("screen", None), ("recovered", None), ("edges", None),
                          ("material", "material.npz"), ("direct", "direct.npz")):
        m = read(dest/(name+".json"))
        entries = m["hashes"] if payload is None else {payload:m["sha256"]}
        for p, sha in entries.items():
            require(digest(dest/p) == sha, f"changed output {dest/p}")
    require(read(dest/"recovered.json")["key"]["screen"] == digest(dest/"screen.json"), "changed seed")
    require(read(dest/"edges.json")["key"] == digest(dest/"material.json"), "changed material")
    require(read(dest/"direct.json")["key"]["edges"] == digest(dest/"edges.json"), "changed scans")
    meta = read(trial/"comparison.json")
    for model in ("ptz", "shared"):
        name = model+"_replay.npz"
        require(digest(trial/name) == meta["hashes"][name], name)
        require(digest(trial/(model+".npz")) == meta["stamp"]["candidates"][model], "camera changed")
    require(meta["source"] == w["source_sha256"], "source mismatch")


def screen_decision(row):
    faults = []
    missing = [key for key in ("near", "far") if not row[key+"_n"]]
    if not row["fixed_n"] and not row["inferred_n"]:
        missing.append("ice")
    if row["failure"] or row["lost"]:
        faults.append("coverage")
    if row["worst"] is None or row["worst"] > 1:
        faults.append("change")
    if missing:
        faults.append("support")
    if not row["fixed_n"]:
        faults.append("no_direct_ice")
    return faults


def camera_summary(items, spec, out):
    from .ptz_mounts import rank_seeds
    selected = {identity(x):x for x in rank_seeds(items, out)}
    groups = defaultdict(lambda:defaultdict(list))
    anchors = defaultdict(lambda:defaultdict(list))
    regressions, peaks, points, windows, metrics, roster = [], [], [], [], [], []
    stops, counts = Counter(), Counter()
    rigs = {}
    for item in items:
        w, src, trial, dest = item
        validate(item)
        rec = read(dest/"recovered.json")
        candidate = selected[identity(w)]["candidate"]
        require(candidate == rec["key"]["selection"], "refit uses a different winner")
        group = w["epoch"]+"/"+w["mount"]
        with np.load(dest/"recovered.npz") as solved, np.load(dest/"seeds.npz") as z:
            j = list(z["names"]).index(candidate)
            rig = solved["rig"]
            require(np.array_equal(rig, z["rig"][j]) and np.array_equal(rigs.setdefault(group, rig), rig),
                    "multiple physical camera models in one installation")
            for key in SCALES:
                anchors[group][key].append(z[key][[0, 1, j]])
        stops[rec["stop"]] += 1
        counts.update({k:rec[k] for k in ("invalid", "lost_ice", "frames", "rows")})
        roster.append(dict(programme=w["programme"], shot=w["shot"], group=group, candidate=candidate,
                           source=w["source_sha256"], camera=w["camera_sha256"], rig_readout_ms=rig[37]*1000,
                           **{k:rec[k] for k in ("stop", "frames", "rows", "steps", "accepted", "invalid", "lost_ice")}))
        data, detail, pts = shot_metrics(item)
        points.extend(detail)
        labels = np.array([p[1] for p in read(src/"paths.json")])
        windows.extend(audit_windows(w, src, pts, labels, spec["targets"], data, MODELS))
        for key in METRICS:
            a = data[key]
            for label in ("all", group, "mount/"+w["mount"], "programme/"+w["programme"]):
                groups[label][key].append(a)
            metric = metric_table(a)
            for i, model in enumerate(MODELS):
                base = dict(programme=w["programme"], shot=w["shot"], group=group, model=model, metric=key)
                metrics.append(dict(**base, n=metric["n"], lost=metric["lost"], p50=metric["p50"][i],
                                    p95=metric["p95"][i], paired_delta=metric["median_change"][i]))
                if i == 0 or key not in MARGINS:
                    continue
                worst = worst_change(a[i], a[0], MARGINS[key])
                if worst:
                    j, d = worst
                    peaks.append(dict(**base, pts=int(pts[j]), time=source_time(pts[j], w["tb"]),
                                      baseline=finite(a[0, j]), trial=finite(a[i, j]), delta=finite(d),
                                      ratio=finite(d/MARGINS[key])))
                for hit in regression_segments(a[i], a[0], MARGINS[key]):
                    d = a[i, hit]-a[0, hit]
                    regressions.append(dict(**base, start=int(pts[hit[0]]), end=int(pts[hit[-1]]),
                        start_time=source_time(pts[hit[0]], w["tb"]), end_time=source_time(pts[hit[-1]], w["tb"]),
                        first_index=int(hit[0]), n=len(hit), delta=finite(np.median(d))))
    aggregate = {label:{k:metric_table(np.hstack(v)) for k,v in book.items()} for label,book in groups.items()}
    initial = {label:{k:metric_table(np.hstack(v)) for k,v in book.items()} for label,book in anchors.items()}
    peaks.sort(key=lambda r:-r["ratio"])
    gates = []
    for x in selected.values():
        group = x["epoch"]+"/"+x["mount"]
        faults = screen_decision(x)
        bad = [r for r in regressions if r["group"] == group and r["model"] == "recovered"]
        worst = next((r for r in peaks if r["group"] == group and r["model"] == "recovered"), None)
        shot_count, frames = union_counts(bad)
        gates.append(dict(**x, blocked=bool(faults), reasons=faults, shots=shot_count,
                          frames=frames, segments=len(bad), worst_after=worst))
    outcomes = {}
    for name in MODELS[1:]:
        runs = [r for r in regressions if r["model"] == name]
        n, frames = union_counts(runs)
        outcomes[name] = dict(shots=n, frames=frames, segments=len(runs), windows=len(windows),
                              improved=sum(r[name] < r["baseline"] for r in windows),
                              residual=sum(r[name] >= 14 for r in windows))
    for k, rows in (("points", points), ("peaks", peaks), ("windows", windows), ("metrics", metrics),
                    ("regressions", regressions), ("cameras", roster)):
        csv_file(out/(k+".csv"), rows)
    return dict(models=MODELS, totals=dict(counts), shots=len(items), stops=dict(stops), gates=gates,
                points=dict(Counter(x["type"] for x in points)), comparison=aggregate, initial=initial,
                outcomes=outcomes, worst=next((v for v in peaks if v["model"]=="recovered"), None))



def direct_summary(items, out):
    """Reader agreement at the very same material point, balancing frames as well as rows."""
    pool = defaultdict(list)
    totals = Counter()
    largest = 0.
    for s, (w, src, trial, dest) in enumerate(items):
        with np.load(dest/"matches.npz") as a, np.load(dest/"direct.npz") as b, np.load(dest/"edges.npz") as e:
            require(np.array_equal(a["rows"], b["rows"]), "raw row identity")
            ring, band = e["labels"][a["house"]], a["layer"]
            signal = b["offset"].astype(float)
            frames = b["frame"].astype(np.int64)+s*10**7
            mat, sources = a["mat"], a["mats"]
            flags = b["flags"]
            require(len(frames) == 0 or max(b["frame"]) < 10**7, "frame id")
        largest = max(largest, read(dest/"direct.json")["worst_uv"])
        totals.update(dict(rows=len(ring), usable=int((flags == 0).sum()), half=int(np.isfinite(signal[:, 1]).sum()),
                           paired=int(np.isfinite(signal[:, :4]).all(axis=1).sum())))
        for label in np.unique(ring):
            for layer_id, layer in enumerate(LAYERS):
                use = (ring == label) & (band == layer_id)
                if not use.any():
                    continue
                for i in np.unique(mat[use]):
                    ids = use & (mat == i)
                    d = np.c_[frames[ids], -signal[ids], flags[ids]]
                    pool[label, layer, "all"].append(d)
                    pool[label, layer, sources[i]].append(d)
    output = []
    for (label, layer, source), pieces in sorted(pool.items()):
        data = np.vstack(pieces)
        d = data[:, 1:-1]
        same = np.isfinite(d[:, :4]).all(axis=1)
        _, frame = np.unique(data[:, 0], return_inverse=True)
        for j, reader in enumerate(READERS):
            available = np.isfinite(d[:, j])
            ok = same if j < 4 else available & np.isfinite(d[:, 1])
            if not ok.any():
                continue
            x = d[ok, j]
            by_frame = median(frame[ok], abs(x), frame.max()+1)
            output.append(dict(ring=label, layer=layer, source=source, reader=reader,
                               raw=len(data), usable=int((data[:, -1] == 0).sum()), available=int(available.sum()),
                               **summary(x), median_abs=finite(np.median(abs(x))), p95_abs=finite(np.percentile(abs(x),95)),
                               exposures=int(np.isfinite(by_frame).sum()), frame_median=finite(np.nanmedian(by_frame))))
    csv_file(out/"direct_edges.csv", output)
    return dict(counts=dict(totals), worst_round_trip=largest, results=[v for v in output if v["source"] == "all"])


def write_results(items, spec, out, material):
    cameras_report = camera_summary(items, spec, out)
    direct = direct_summary(items, out)
    result = dict(targets=spec["targets"], cameras=cameras_report, direct=direct, material=material)
    decision = dict(registration="unchanged", evidence=digest(out/"evidence.json"),
                    refit=cameras_report["outcomes"]["recovered"], installations=cameras_report["gates"],
                    lost_pairs=material["lost_pairs"], stops=cameras_report["stops"])
    save_json(out/"decisions.json", decision)
    save_json(out/"result.json", result)
    (out/"index.html").write_text(page(result), encoding="utf-8")
    print(out/"index.html", flush=True)



def shift_plot(rows):
    """Show the central half of the per-exposure X estimates in one common coordinate scale."""
    if not rows:
        return ""
    extent = max(5., 5*np.ceil(max(max(abs(r[k]) for k in ("x25", "x75")) for r in rows)/5))
    x = lambda v: 485+v/extent*270
    height = len(rows)*34+56
    svg = [f'<svg viewBox="0 0 875 {height}" role="img" aria-label="同帧相对 X 偏差的中位及四分位区间">']
    for value in (-extent, -extent/2, 0, extent/2, extent):
        col = "#8597a3" if not value else "#d8e1e6"
        svg.append(f'<path d="M{x(value)} 29 V{height-8}" stroke="{col}"/>'
                   f'<text x="{x(value)}" y="19" text-anchor="middle">{value:g}</text>')
    for j, row in enumerate(rows):
        y = 49+j*34
        name = TITLES[MODELS.index(row["version"])]
        label = {"main":"主机", "secondary":"副机", "end":"低位"}.get(row["mount"], row["mount"])
        color = "#007869" if row["mount"] == "main" else "#97451e"
        svg.append(f'<text x="8" y="{y+5}">{escape(name)} · {escape(label)}</text>'
                   f'<path d="M{x(row["x25"])} {y} H{x(row["x75"])}" stroke="{color}" stroke-width="4"/>'
                   f'<circle cx="{x(row["dx"])}" cy="{y}" r="5.5" fill="{color}"/>'
                   f'<text x="864" y="{y+5}" text-anchor="end">{row["dx"]:+.2f} cm</text>')
    return "".join(svg)+"</svg>"


def page(result):
    camera, mat = result["cameras"], result["material"]
    targets = result["targets"]
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"
    def table(headers, rows):
        return ('<div class="scroll"><table><thead><tr>' +
                "".join("<th>"+escape(s)+"</th>" for s in headers) + "</tr></thead><tbody>" +
                "".join("<tr>"+"".join("<td>"+escape(str(c))+"</td>" for c in row)+"</tr>" for row in rows)
                + "</tbody></table></div>")
    def comparisons(record):
        rows = []
        for key, values in record.items():
            units = {"speed":"px/帧", "accel":"px/帧²"}.get(key, "cm" if key.endswith("_cm") else "px")
            rows.append([LABELS[key]+" · "+units, values["n"], values["lost"],
                         *(fmt(p)+" / "+fmt(q) for p,q in zip(values["p50"], values["p95"]))])
        return table(["指标","共同曝光","缺失",*TITLES], rows)
    def initial(record):
        return table(["初值指标", "共同曝光", "登记", "历史共享初值", "本轮候选初值"],
                     [[k, v["n"], *(fmt(a)+" / "+fmt(b) for a,b in zip(v["p50"],v["p95"]))]
                      for k,v in record.items()])
    labels = dict(zip(LAYERS, ("中心斑","内环","中环","外环")))
    readers = dict(zip(READERS, ("25%","50%","75%","梯度峰值","窄窗 50%","色度")))
    layers = table(["靶圈","层","有效曝光","半径中位","P25","P75"],[
        [v["ring"], labels[v["layer"]], v["n"], fmt(v["p50"]), fmt(v["p25"]), fmt(v["p75"])]
        for v in mat["layers"] if v["ring"] in targets and v["reader"] == "half" and v["mount"] == "all"])
    edges = table(["靶圈","读法","同点数","曝光","有符号差","绝对差","按曝光平衡"],[
        [v["ring"],readers[v["reader"]],v["n"],v["exposures"],fmt(v["p50"]),fmt(v["median_abs"]),
         fmt(v["frame_median"])] for v in result["direct"]["results"]
        if v["ring"] in targets and v["layer"] == "inner" and v["reader"] in READERS[:4]])
    relative = sorted([v for v in mat["relative"] if v["variable"]=="camera" and v["layer"] in ("inner","middle")],
                      key=lambda v:(v["layer"], MODELS.index(v["version"]), v["mount"]))
    plot = shift_plot([v for v in relative if v["layer"] == "middle"])
    views = table(["层","相机解","机位","曝光","镜头","单镜最多","ΔX","ΔY","等镜权 ΔX"], [
        [labels[v["layer"]],TITLES[MODELS.index(v["version"])],v["mount"],v["n"],v["shots"],v["largest"],
         fmt(v["dx"]),fmt(v["dy"]),fmt(v["shot_median"])] for v in relative])
    faults = dict(coverage="投影丢失", change="局部退化", support="证据缺失", no_direct_ice="缺直接冰面点")
    selection = table(["机位组","诊断初值","近板","远板","直接冰面点","推算交点","初筛提示","重拟合后退化镜数"],[
        [g["epoch"]+"/"+g["mount"],g["candidate"],g["near_n"],g["far_n"],g["fixed_n"],g["inferred_n"],
         "、".join(faults[v] for v in g["reasons"]) or "未触发",g["shots"]] for g in camera["gates"]])
    groups = "".join("<details><summary>"+escape(k)+"</summary>"+
                     (initial(camera["initial"][k]) if k in camera["initial"] else "")+
                     comparisons(v)+"</details>" for k,v in camera["comparison"].items() if k != "all")
    links = {"direct_edges.csv":"原像素复读", "layers.csv":"分层统计", "relative.csv":"多视角位置",
             "points.csv":"冰面点", "seeds.csv":"候选机座", "screen.csv":"初筛逐镜", "metrics.csv":"重拟合逐镜",
             "windows.csv":"重点段", "peaks.csv":"退化峰值", "regressions.csv":"持续退化",
             "decisions.json":"筛查结果", "result.json":"完整结果"}
    nav = "".join(f'<a href="{p}">{name}</a>' for p,name in links.items())
    s = camera["outcomes"]["recovered"]
    stalled = camera["stops"].get("cost_progress_stagnation_without_convergence", 0)
    return f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>材料读边与机位初值复核</title>
<style>
body{{margin:0;background:#f1f5f6;color:#143344;font:15px/1.65 system-ui,sans-serif}}
main{{max-width:1220px;margin:auto;padding:3vw}}header{{border-top:4px solid #007869;padding:18px 0}}
h1{{font-size:clamp(25px,3vw,39px);margin:5px 0}}h2{{font-size:22px;margin-top:32px}}
p{{max-width:95ch;color:#3e5965}}nav{{display:flex;flex-wrap:wrap;gap:8px 20px;margin:15px 0}}
a,summary{{color:#00695e}}.scroll{{overflow:auto;margin:12px 0;border:1px solid #d6e0e6;border-radius:8px}}
table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;white-space:nowrap;padding:7px 11px;font-size:14px;border-bottom:1px solid #e5ebef}}
th:first-child,td:first-child{{text-align:left;position:sticky;left:0;background:inherit}}
thead tr{{color:white;background:#123342}}tbody tr{{background:#fff}}tbody tr:hover{{background:#effaf7}}
details{{margin:8px 0}}summary{{cursor:pointer;font-weight:600}}svg{{width:100%;min-width:690px;max-width:980px;font-size:14px;fill:#304f5d;background:white}}
</style><main><header>RINKSPACE　/　材料与机位
<h1>材料读边与机位初值复核</h1>
<b>{camera["shots"]} 镜　·　{camera["totals"]["frames"]:,} 次曝光　·　{mat["samples"]:,} 组径向剖面　·　{result["direct"]["counts"]["paired"]:,} 条四种读法均有效的原读点</b>
<nav>{nav}</nav></header>
<h2>换读法，边界会移动多少</h2>
<p>以原始 UV 为中心向内外复读。单位为 cm，正值表示原读点比复读位置更靠外。四种读法取相同有效行，最后一列先在曝光内取绝对差中位数。</p>{edges}
<h2>同心四层的半径偏差</h2>
<p>独立于原材料行的完整径向采样。按亮度过渡的 50% 读位置，负值表示偏内。单位为 cm，各层覆盖不同。</p>{layers}
<h2>两圈相对位置是否跨视角一致</h2>
<p>按 {escape(targets[0])} 减 {escape(targets[1])} 的顺序计算相对圆心相对登记的变化。下图为中环的 X 分量，中点和线段分别表示中位数与四分位区间。各版反投相同像素。单位为 cm。</p><div class="scroll">{plot}</div>
<details><summary>内环、中环与样本集中度</summary>{views}</details>
<h2>机位初筛与重拟合</h2>
<p>每组只选一个可复算的初值做诊断。近远板、直接冰面点、推算交点均按有支持的曝光计。机座保持共享，全镜重新求 PTZ。{s["shots"]} 镜出现持续退化。原优先段中 {s["improved"]}/{s["windows"]} 段改善，仍有 {s["residual"]} 段中位误差达到 14 px。{stalled} 次拟合因代价改善停滞而停止，未达到收敛判据。没有写回登记。</p>
{selection}
<h2>同一批曝光对照</h2>
<p>每格为中位数 / P95。身体活动区使用人物框底部反投，显示相对登记的变化。主副机的固定点来源和覆盖不同。点击分组可查看各自的分布。</p>
{comparisons(camera["comparison"]["all"])}{groups}</main></html>"""
