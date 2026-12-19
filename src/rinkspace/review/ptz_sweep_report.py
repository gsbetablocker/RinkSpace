"""Same-shot and same-station comparisons with reproducible hardware interventions."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import ptz_sweep as sw, ptz_sweep_controls as co
from .ptz_audit import save_json
from .ptz_identity_page import read_rows
from .ptz_inputs import digest, read, require
from .ptz_offset_report import median
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import source_time
from .ptz_sweep_replay import NAMES as CELL_MODELS
from ..session import ptz_sweep as ss


def swaps(jobs, src):
    by = {ss.tag(j): j for j in jobs}
    runs = {(v["programme"]+"/"+v["shot"], int(v["first"]), v["contour"]): v
            for v in read_rows(src/"runs.csv") if v["model"] == "joint_zoom"}
    requests = defaultdict(set)
    links = []
    for v in read_rows(src/"run_pairs.csv"):
        a = v["programme"]+"/"+v["shot"]
        b = v["other"]+"/"+v["other_shot"]
        first = int(v["first"])
        other = int(v["other_first"])
        p, q = (runs[t, u, v["contour"]] for t, u in ((a, first), (b, other)))
        slots = sorted(set(map(int, v["slots"].split())))
        require(p["change"] != q["change"] and a != b and len(slots) == int(v["common"]), "wrong comparison")
        links.append((a, b, p, q, slots))
        for t, ref, r in ((a, b, p), (b, a, q)):
            requests[t, ref].update(range(int(r["first"]), int(r["last"])+1))
    names = {k:f"swap_{i:02d}" for i, k in enumerate(sorted(requests))}
    plans = defaultdict(list)
    for (a, b), name in names.items():
        plans[a].append((by[b], sorted(requests[a, b]), name))
    return plans, names, links


def publish(jobs, out, args):
    src = Path(read(out/"bindings.json")["depth"])
    plans, names, links = swaps(jobs, src)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = {pool.submit(co.worker, j, plans[ss.tag(j)], args.stage):ss.tag(j) for j in jobs}
        count = 0
        for i, future in enumerate(as_completed(work), 1):
            count += future.result()
            if i % 10 == 0 or i == len(work):
                print("controls", i, work[future], count, flush=True)
    from . import ptz_sweep_panels as panels, ptz_sweep_width as width
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, module in (("panels", panels), ("width", width)):
            work = {pool.submit(module.worker, j, args.stage):ss.tag(j) for j in jobs}
            reads = 0
            for i, future in enumerate(as_completed(work), 1):
                reads += future.result()
                if i % 10 == 0 or i == len(work):
                    print(name, i, work[future], reads, flush=True)
    from . import ptz_sweep_replay as replay
    import hashlib
    fits, parameters = replay.solve(jobs, count)
    key = hashlib.sha256("".join(digest(j[1]/"controls.json") for j in jobs).encode()).hexdigest()
    csv_file(out/"parameters.csv", parameters)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = {pool.submit(replay.worker, j, fits, key, args.stage):ss.tag(j) for j in jobs}
        total = 0
        for i, future in enumerate(as_completed(work), 1):
            total += future.result()
            if i % 10 == 0 or i == len(work):
                print("native", i, work[future], total, flush=True)
    require(total == count*len(replay.TRIALS), "missing replay")
    from . import ptz_sweep_transfer as transfer
    if count:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            work = {pool.submit(transfer.worker, j, fits[transfer.NAME], args.stage):ss.tag(j) for j in jobs}
            total = 0
            for i, future in enumerate(as_completed(work), 1):
                total += future.result()
                if i % 10 == 0 or i == len(work):
                    print("transfer", i, work[future], total, flush=True)
        fit_mount(jobs, out, args)
        from . import ptz_sweep_station as station
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            work = {pool.submit(station.worker, j, fits[transfer.NAME], args.stage):ss.tag(j) for j in jobs}
            checked = 0
            for i, future in enumerate(as_completed(work), 1):
                checked += future.result()
                if i % 10 == 0 or i == len(work):
                    print("stations", i, work[future], checked, flush=True)
        require(checked == total, "unpaired stations")
        from . import ptz_sweep_reference as reference
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            work = {pool.submit(reference.worker, j, args.stage):ss.tag(j) for j in jobs}
            verified = 0
            for i, future in enumerate(as_completed(work), 1):
                verified += future.result()
                if i % 10 == 0 or i == len(work):
                    print("reference", i, work[future], verified, flush=True)
        require(verified == total, "unpaired input cameras")
    if args.stage != "compare":
        report(jobs, out, names, links, count)


MODELS = (*CELL_MODELS, "mount_fit")
KEYS = ("programme", "shot", "mount")
require(set(KEYS).isdisjoint(MODELS), "trial collides with shot metadata")
METHODS = ("previous", "hold", "free", "roll", "vs_foot", "vs_top")
MAIN = .05


def make_id(w):
    return {k:w[k] for k in KEYS}


def time(w, pts, frame):
    i = int(frame)
    return dict(make_id(w), frame=i, pts=int(pts[i]), time=source_time(int(pts[i]), w["tb"]))


def methods(s, hold):
    return np.c_[s[:, sw.PREV], hold, s[:, sw.REST], s[:, sw.ROLL],
                 s[:, sw.REST]-s[:, sw.FOOT], s[:, sw.REST]-s[:, sw.TOP]]


def contrasts(v):
    require(v.shape[:2] == (2, 3), "need both full triples")
    m = np.median(v, axis=1)
    return m[1]-m[0]


def sweeps(w, s, c, labels, tables):
    a = s["samples"]
    values = methods(a, c["hold"])
    groups = defaultdict(list)
    for j, limit, state, k in sw.pairs(a):
        name = labels[int(a[j, sw.M])]
        key = dict(make_id(w), contour=name, limit=limit)
        rec = dict(key, slot=int(a[j, sw.K]), status=state)
        if k is not None:
            delta = contrasts(values[k])
            for side, ids in zip(("left", "right"), k):
                idx = int(a[ids[1], 0])
                rec[side] = idx
                rec[side+"_pts"] = int(s["pts"][idx])
                for t in (sw.X, sw.Y, sw.FX, sw.PITCH, sw.Z):
                    rec[side+"_"+sw.COLUMNS[t]] = median(a[ids, t])
            rec.update(dict(zip(METHODS, delta)))
        groups[name, limit].append(rec)
        tables["pairs"].append(rec)
    for (name, limit), rows in groups.items():
        subset = [v for v in rows if v["status"] == "paired"]
        item = dict(make_id(w), contour=name, limit=limit, stations=len(rows), pairs=len(subset))
        for status in ("missing_side", "pitch_or_row", "focal"):
            item[status] = sum(v["status"] == status for v in rows)
        for method in METHODS:
            valid = [v for v in subset if np.isfinite(v[method])]
            item[method+"_n"] = len(valid)
            item[method] = median([v[method] for v in valid])
            if method not in METHODS[:3]:
                item[method+"_reference"] = median([v["free"] for v in valid])
        tables["sweeps"].append(item)


def crossing(out, names, links, labels, tables):
    cache = {}
    for (a, b), name in names.items():
        folder = out/a
        s = load_file(folder/"sweep.npz")
        ctrl = load_file(folder/"controls.npz")
        h = load_file(folder/(name+".npz"))
        require(np.array_equal(h["pts"], s["pts"]), "swap clock")
        v = s["samples"][h["selected"]]
        arms = methods(v, ctrl["hold"][h["selected"]])
        cache[a, b] = (v, arms, h)
        for block, data in zip(co.BLOCKS, h["metrics"].swapaxes(0, 1)):
            for info in data:
                tables["swaps"].append(dict(target=a, donor=b, block=block, pts=int(h["pts"][int(info[0])]),
                                            **dict(zip(co.CROSS, info))))
    for seq, (a, b, p, q, slots) in enumerate(links):
        key = dict(pair=seq, a=a, b=b, first=int(p["first"]), other=int(q["first"]), contour=p["contour"])
        def extract(target, source, run):
            v, arms, h = cache[target, source]
            sel = ((v[:, 0] >= int(run["first"])) & (v[:, 0] <= int(run["last"]))
                   & (v[:, 1] == labels.index(run["contour"])))
            plane = h["metrics"]
            bad = plane[:, :, -1].any(1)
            ok = ~np.isin(v[:, 0], plane[bad, 0, 0]) & np.isfinite(h["errors"]).all(1)
            result = []
            for slot in slots:
                ids = sel & (v[:, 2] == slot)
                require(ids.sum() >= 3, "missing common station")
                safe = ids & ok
                base = np.median(arms[ids], axis=0)
                exact = (np.median(h["errors"][safe], axis=0) if safe.sum() >= 3
                         else np.full(len(co.BLOCKS), np.nan))
                result.append(np.r_[base, exact])
                tables["stations"].append(dict(key, target=target, slot=slot, n=int(ids.sum()), valid=int(safe.sum()),
                     **dict(zip(METHODS, base)), **dict(zip(co.BLOCKS, exact))))
            return np.stack(result)
        left, right = extract(a, b, p), extract(b, a, q)
        delta = right-left
        row = dict(key, common=len(slots), exact=int(np.isfinite(delta[:, -1]).sum()))
        for j, name in enumerate((*METHODS, *co.BLOCKS)):
            row[name] = median(delta[:, j])
            if name in co.BLOCKS:
                row["both_a_"+name] = median(right[:, j]-left[:, len(METHODS)])
                row["both_b_"+name] = median(right[:, len(METHODS)]-left[:, j])
        tables["cross"].append(row)


def width_alert(previous, candidate, minimum=4.):
    return (np.abs(candidate)-np.abs(previous) >= minimum)


def pieces(frames, minimum=6):
    v = np.asarray(sorted(set(frames)), int)
    return [p for p in np.split(v, np.flatnonzero(np.diff(v) != 1)+1) if len(p) >= minimum]


def alert_runs(w, pts, rows, tables, kind, name, label, prior, candidate):
    bad = [v["frame"] for v in rows]
    which = {v["frame"]:v for v in rows}
    for ids in pieces(bad):
        mid = ids[len(ids)//2]
        rec = time(w, pts, mid)
        rec.update(test=kind, model=name, material=label, n=len(ids), first=ids[0], last=ids[-1],
                   start=source_time(int(pts[ids[0]]), w["tb"]), stop=source_time(int(pts[ids[-1]]), w["tb"]),
                   before=median([which[j][prior] for j in ids]), after=median([which[j][candidate] for j in ids]))
        tables["alerts"].append(rec)


def panels(w, scale, y, tables):
    from . import ptz_sweep_width as width
    from .ptz_geometry import field
    f = field(w)
    by = defaultdict(list)
    sides = scale["sides"]
    pairs = width.pairs(sides)
    require(len(pairs) == len(scale["widths"]), "lost panel pairing")
    for a, v in zip(sides, y["sides"]):
        row = time(w, y["pts"], a[0])
        row.update(path=f.keys[int(a[1])], x=a[4], y=a[5], registered=a[6], span=a[-1])
        tables["sides"].append(dict(row, **dict(zip(MODELS, v))))
    for (l, r), a in zip(pairs, scale["widths"]):
        diff = y["sides"][r]-y["sides"][l]
        require(sides[l, 0] == a[0] and sides[l, 1] == a[1] and sides[r, 1] == a[2]
                and np.allclose(diff[:3], a[6:9]), "crossed panel clocks")
        label = f.paths[f.keys[int(a[1])]]["label"]
        row = time(w, y["pts"], a[0])
        row.update(panel=label, x0=a[3], x1=a[4], registered=a[5], active=int(a[10]),
                   span=a[9], span_zoom=a[11], **dict(zip(MODELS, diff)))
        for key in (*MODELS[1:], "span"):
            alarm = bool(a[10] and width_alert(row["previous"], row[key]))
            row[key+"_bad"] = int(alarm)
            if alarm:
                by[key, label].append(row)
        tables["widths"].append(row)
    for (key, label), rows in by.items():
        alert_runs(w, y["pts"], rows, tables, "width", key, label, "previous", key)


def residuals(w, s, ctrl, d, scale, y, labels, tables, pool):
    from . import ptz_sweep_replay as replay, ptz_depth_report as dr
    from .ptz_offset_model import WALL
    pts = s["pts"]
    block = w["programme"], dr.installation(w)
    z, values = d["cells"], y["cells"]
    extra = np.full(len(values), np.nan)
    extra[scale["ids"]] = scale["residual"]
    stats = {int(r[0]):r for r in ctrl["stats"]}
    roll = {int(r[0]):r for r in s["wall"]}
    by = defaultdict(list)
    groups = ("wall", "ice", "all")
    moves = {int(i):y["details"][k] for i, k in sw.by_frame(y["details"][:, 0]).items()}
    for i, k, v in replay.active(d, ctrl):
        key = time(w, pts, i)
        y0 = values[k]
        mat = (v[:, 1].astype(int)-4)//2
        masks = [mat < 0, mat >= 0, np.ones(len(k), bool)]
        n = len(k)
        detail = moves[i]
        rec = dict(key, epoch=block[1], cells=n, wall_cells=int(masks[0].sum()),
                   **dict(zip(co.CONTROL[1:], stats[i][1:])))
        if i in roll:
            rec.update(dict(zip(sw.WALL[2:], roll[i][2:])))
        for r in detail:
            name = MODELS[int(r[1])]
            rec[name+"_height"] = r[5]
            rec[name+"_error"] = r[6]
            rec[name+"_zoom"] = r[4]
            rec[name+"_step"] = max(abs(r[2:5]))
        for name, mask in zip(groups, masks):
            r2 = np.sum(y0[mask]**2, axis=0)
            pool[block, name].append(np.r_[r2, mask.sum()]/n)
            rec.update({name+"_"+m:np.sqrt(r2[j]/mask.sum()) for j, m in enumerate(MODELS)})
        tables["controls"].append(rec)
        for material in np.unique(mat[masks[1]]):
            sub = mat == material
            out = dict(key, contour=labels[material], cells=int(sub.sum()), required=int(d["required"][i, material]))
            out["registered"] = np.median(v[sub, 6])
            out["registered_abs"] = np.median(abs(v[sub, 6]))
            err = np.median(abs(y0[sub]), axis=0)
            signed = np.median(y0[sub], axis=0)
            for j, name in enumerate(MODELS):
                out[name], out[name+"_abs"] = signed[j], err[j]
            if np.isfinite(extra[k]).all():
                out["span"], out["span_abs"] = np.median(extra[k[sub]]), np.median(abs(extra[k[sub]]))
            tables["materials"].append(out)
            for j, name in enumerate(MODELS[1:], 1):
                if err[0] <= 2. and err[j] >= 4.:
                    by["ice_worse", name, labels[material]].append(out)
                if err[j] <= 2. and err[0] >= 4.:
                    by["ice_better", name, labels[material]].append(out)
        for kind in np.unique(v[masks[0], 1].astype(int)):
            sub = v[:, 1] == kind
            err = np.median(abs(y0[sub]), axis=0)
            for j, name in enumerate(MODELS[1:], 1):
                if err[0] <= 2. and err[j] >= 4.:
                    by["wall_worse", name, WALL[kind]].append(dict(key, previous_abs=err[0], **{name+"_abs":err[j]}))
    for (kind, name, label), rows in by.items():
        alert_runs(w, pts, rows, tables, kind, name, label, "previous_abs", name+"_abs")


def summaries(pool, tables, src):
    controls, mats = tables["controls"], tables["materials"]
    active = [v for v in tables["widths"] if v["active"]]
    reference = {r["model"]:r for r in read_rows(src/"native.csv")}
    totals = {}
    for label in ("all", "wall", "ice"):
        if not controls:
            return
        p = np.sum([np.mean(v, axis=0) for (b, k), v in pool.items() if k == label], axis=0)
        totals[label] = np.sqrt(p[:-1]/p[-1])
        for key, j in (("prior", 2), ("joint_zoom", 3)):
            require(abs(float(reference[key][label+"_rms"])-totals[label][j]) < 1.e-6, "depth mismatch")
    for j, name in enumerate(MODELS):
        rows = [v for v in tables["alerts"] if v["model"] == name]
        block = dict(model=name, n=len(controls), **{k+"_rms":v[j] for k, v in totals.items()},
                      panels=len(active), width_abs=median([abs(v[name]) for v in active]),
                      width_bad=sum(v.get(name+"_bad", 0) for v in active),
                      ice_bad=sum(v["previous_abs"] <= 2. and v[name+"_abs"] >= 4. for v in mats),
                      max_linear=max([v[name+"_error"] for v in controls]) if 3 <= j < len(CELL_MODELS) else None,
                      large_step=sum(v[name+"_step"] > 20. for v in controls) if 3 <= j < len(CELL_MODELS) else None)
        for test in ("width", "wall_worse", "ice_worse", "ice_better"):
            group = [r for r in rows if r["test"] == test]
            block[test+"_runs"] = len(group)
            block[test+"_n"] = sum(r["n"] for r in group)
        block["decision"] = ("baseline" if not j else "reject" if any(r["test"] != "ice_better" for r in rows)
                             else "no_sustained_alarm")
        tables["gate"].append(block)


def collect(jobs, out, names, links, count):
    src = Path(read(out/"bindings.json")["depth"])
    tables, meta, pool = defaultdict(list), {}, defaultdict(list)
    crossing(out, names, links, jobs[0][3], tables)
    for job in jobs:
        w, _, root, path = ss.context(job)
        dest = job[1]
        tag = ss.tag(job)
        files = ["sweep", "controls", "panels", "width", "replay", *(v for (a, _), v in names.items() if a == tag)]
        if count:
            files.extend(("transfer", "equations", "mount", "stations", "reference"))
            full_report(job, tables)
        products = {k:read(dest/(k+".json")) for k in files}
        meta[tag] = dict(baseline=str(path), sha256=job[2]["sha256"],
                         products={k:v["sha256"] for k, v in products.items()})
        s, ctrl, scale, y = (load_file(dest/(k+".npz")) for k in ("sweep", "controls", "width", "replay"))
        d = load_file(root/"depth.npz")
        require(all(np.array_equal(a["pts"], d["pts"]) for a in (s, ctrl, scale, y)), "shot clock changed")
        if count:
            include_mount(job, scale, y, d)
        sweeps(w, s, ctrl, job[3], tables)
        panels(w, scale, y, tables)
        residuals(w, s, ctrl, d, scale, y, job[3], tables, pool)
        tables["shots"].append(dict(make_id(w), epoch=w["epoch"], exposures=len(d["pts"]),
            samples=len(s["samples"]), paired=len(ctrl["stats"]), edges=len(scale["sides"]),
            panels=len(scale["widths"]), wide=len(scale["move"]), decoded=products["panels"]["seen"]))
    require(len(tables["controls"]) == count, "wrong exposure count")
    summaries(pool, tables, src)
    transfer_totals(tables)
    protected(tables, src)
    input_checks(tables)
    info = {k:sum(int(v[k]) for v in tables["shots"]) for k in
            ("exposures", "samples", "paired", "edges", "panels", "wide", "decoded")}
    info.update(shots=len(jobs), programmes=len({r["programme"] for r in tables["shots"]}),
                cross=len(links), swapped=len(tables["swaps"]), failed=sum(v["bad"] for v in tables["swaps"]))
    for limit in (.02, MAIN, .10):
        rows = [v for v in tables["sweeps"] if v["pairs"] and v["limit"] == limit]
        info[str(limit)] = dict(groups=len(rows), pairs=sum(v["pairs"] for v in rows))
    for key in ("input_shots", "input_runs", "input_normal", "input_agree", "agreed_runs", "input_checks", "shared", "shared_frames", "protected", "slopes", "gate", "swaps", "cross", "stations", "sweeps", "pairs", "materials", "widths",
                "sides", "alerts", "controls", "full_runs", "clock", "transfer", "full", "cost", "paired_runs", "jumps", "matched"):
        csv_file(out/(key+".csv"), tables[key])
    csv_file(out/"shots.csv", tables["shots"])
    save_json(out/"summary.json", info)
    return tables, meta, info


def full_report(job, tables):
    from . import ptz_sweep_transfer as tr
    from .ptz_geometry import field
    w = ss.context(job)[0]
    f = field(w)
    d = load_file(job[1]/"transfer.npz")
    from_input(job, tables, d, f, w)
    add_transfer(job, tables, d, tr.NAME, f, w)
    m = load_file(job[1]/"mount.npz")
    require(np.array_equal(d["pts"], m["pts"]), "unpaired mount")
    d.update(flow=np.c_[d["flow"][:, :2], m["flow"]], pose=m["pose"], after=m["after"])
    add_transfer(job, tables, d, "mount_fit", f, w)
    tables["cost"].append(dict(make_id(w), before=m["cost"][0], after=m["cost"][1]))


def add_transfer(job, tables, d, name_id, f, w):
    from . import ptz_sweep_transfer as tr
    pts = d["pts"]
    frame, path = d["frame"].astype(int), d["path"].astype(int)
    n = len(pts)
    orig = np.arange(len(frame)) < len(d["row"])
    weight = d["weight"]
    require((weight > 0).all() and len(d["pose"]) == 2*n-1 and np.array_equal(pts, ss.baseline(job).pts),
            "changed replay clock or weights")
    a, b = abs(d["before"]), abs(d["after"])
    sets = dict(original=orig, extra=~orig, fixed=d["fixed"], locked=d["locked"], all=np.ones(len(frame), bool))
    for j, layer in enumerate(tr.LAYERS):
        sets[layer] = d["layer"] == j
    for label, k in sets.items():
        if not k.any():
            continue
        r = dict(make_id(w), model=name_id, group=label, n=int(k.sum()), weight2=np.sum(weight[k]**2),
                 worse=((a[k] <= 2.) & (b[k] >= 4.)).sum(), better=((b[k] <= 2.) & (a[k] >= 4.)).sum())
        for name, e in (("before", a[k]), ("after", b[k])):
            r[name+"_median"], r[name+"_p95"] = np.percentile(e, [50, 95])
            r[name+"_sse"] = e@e
            r[name+"_weighted"] = np.sum((e*weight[k])**2)
            r[name+"_over4"] = int((e >= 4.).sum())
        tables["transfer"].append(r)
    t = d["pose"]
    delta = (t[:, 5:8]-t[:, 2:5])*1000.*w["metres"]
    for j, key in enumerate(("centres", "intervals")):
        loc = slice(j, None, 2)
        if len(t[loc]):
            tables["clock"].append(dict(make_id(w), model=name_id, sample=key, n=len(t[loc]),
                max_centre_mm=np.max(np.linalg.norm(delta[loc], axis=1)), max_angle_mrad=np.max(t[loc, 8]),
                min_height_mm=delta[loc, 2].min(), max_height_mm=delta[loc, 2].max(),
                **{key:median(v) for key, v in zip(("motion0", "acc0", "motion1", "acc1"), d["flow"].T)}))
    station = job[1]/"stations.npz"
    with np.load(station) as data:
        require(np.array_equal(pts, data["pts"]), "station time base mismatch")
        prefix = "mount" if name_id == "mount_fit" else name_id
        left, right, bound, ids, detail = (data[prefix+"_"+k] for k in ("before", "after", "bound", "ids", "detail"))
    r = dict(make_id(w), model=name_id, n=len(a), before=left@left, after=right@right, max_bound=max(bound),
             worse=np.sum((left <= 2.) & (right >= 4.)), better=np.sum((left >= 4.) & (right <= 2.)),
             old_worse=np.sum(a[ids] <= 2.), old_better=np.sum(b[ids] <= 2.),
             jumps=np.sum((detail[:, -1] >= 2.) & (bound[ids] < 2.)))
    tables["matched"].append(r)
    if len(ids):
        subset = np.flatnonzero((bound[ids] < 2.) & (detail[:, -1] >= 2.))
        if len(subset):
            k = subset[detail[subset, -1].argmax()]
            j = ids[k]
            tables["jumps"].append(dict(time(w, pts, frame[j]), model=name_id, path=f.keys[path[j]], row=j,
                source_row=int(d["row"][j]) if j < len(d["row"]) else None, x=d["uv"][j, 0], y=d["uv"][j, 1],
                old=a[j], new=b[j], paired_before=left[j], paired_after=right[j], bound=bound[j],
                u0=detail[k, 2], v0=detail[k, 3], u1=detail[k, 4], v1=detail[k, 5],
                fixed_x=detail[k, 6], fixed_y=detail[k, 7], jump=detail[k, -1]))
    for name, u, v in (("full_runs", a, b), ("paired_runs", left, right)):
        path_runs(d, f, w, name_id, u, v, tables[name])
    path_runs(d, f, w, name_id, left, right, tables["agreed_runs"], (a, b))


def path_runs(d, f, w, name_id, a, b, target, normal=None):
    from .ptz_signals import grouped
    from . import ptz_sweep_transfer as tr
    pts = d["pts"]
    frame, path = d["frame"].astype(int), d["path"].astype(int)
    n = len(pts)
    # Use the same row IDs at both ends. A long feature may carry many correlated samples.
    code = np.where(d["layer"] == 4, path+len(f.keys), path)
    key, inv = np.unique(code*n+frame, return_inverse=True)
    left, cnt = grouped(inv, a, len(key))
    right = grouped(inv, b, len(key))[0]
    if normal is not None:
        p, q = (grouped(inv, abs(e), len(key))[0] for e in normal)
    for name, keep in (("worse", (left <= 2.) & (right >= 4.)), ("better", (left >= 4.) & (right <= 2.))):
        if normal is not None:
            keep &= ((p <= 2.) & (q >= 4.)) if name == "worse" else ((p >= 4.) & (q <= 2.))
        pick = np.flatnonzero(keep & (cnt >= 3))
        for pid, sub in sw.by_frame(key[pick]//n).items():
            sub = pick[sub]
            sequence = key[sub] % n
            for ids in pieces(sequence):
                pos = sub[np.searchsorted(sequence, ids)]
                mid = int(ids[len(ids)//2])
                k = np.flatnonzero((frame == mid) & (code == pid))
                index = k[np.argmin(abs(b[k]-np.median(b[k])))]
                target.append(dict(time(w, pts, mid), model=name_id, change=name, path=f.keys[pid % len(f.keys)],
                    layer=tr.LAYERS[int(d["layer"][index])], first=ids[0], last=ids[-1], n=len(ids),
                    first_pts=int(pts[ids[0]]), last_pts=int(pts[ids[-1]]),
                    before=median(left[pos]), after=median(right[pos]), count=cnt[pos].sum(),
                    x=d["uv"][index, 0], y=d["uv"][index, 1]))
                if normal is not None:
                    target[-1].update(normal_before=median(p[pos]), normal_after=median(q[pos]))


def transfer_totals(tables):
    for trial, key in dict.fromkeys((row["model"], row["group"]) for row in tables["transfer"]):
        rows = [v for v in tables["transfer"] if v["group"] == key and v["model"] == trial]
        def total(k):
            return sum(v[k] for v in rows)
        r = dict(model=trial, group=key, n=total("n"), worse=total("worse"), better=total("better"))
        for name in ("before", "after"):
            r[name+"_rms"] = np.sqrt(total(name+"_sse")/r["n"])
            r[name+"_weighted"] = np.sqrt(total(name+"_weighted")/total("weight2"))
            r[name+"_over4"] = total(name+"_over4")
        tables["full"].append(r)
    rows = tables["full_runs"]
    for v in tables["gate"]:
        if v["model"] in ("fixed_joint", "mount_fit"):
            worse = [r for r in rows if r["model"] == v["model"] and r["change"] == "worse"]
            v.update(full_runs=len(worse), full_n=sum(r["n"] for r in worse))
            disputes = [r for r in tables["paired_runs"] if r["model"] == v["model"] and r["change"] == "worse"]
            v.update(paired_runs=len(disputes), paired_n=sum(r["n"] for r in disputes))
            both = [r for r in tables["agreed_runs"] if r["model"] == v["model"] and r["change"] == "worse"]
            v.update(agreed_runs=len(both), agreed_n=sum(r["n"] for r in both))
            if both:
                v["decision"] = "reject_full"
            elif worse or disputes:
                v["decision"] = "metric_disagreement"


def fit_mount(jobs, out, args):
    from . import ptz_sweep_mount as mount, ptz_depth_report as dr
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fits = None
        for name in ("equations", "mount"):
            work = {}
            for j in jobs:
                fit = fits[dr.installation(ss.context(j)[0])] if fits else None
                work[pool.submit(mount.worker, j, fit, args.stage)] = ss.tag(j)
            total = 0
            for i, future in enumerate(as_completed(work), 1):
                total += future.result()
                if i % 10 == 0 or i == len(work):
                    print(name, i, work[future], total, flush=True)
            if not fits:
                fits = mount.solve(jobs)
                csv_file(out/"mounts.csv", list(fits.values()))
            require(total == sum(v["rows"] for v in fits.values()), "incomplete full mount calibration")


def include_mount(job, scale, y, d):
    from . import ptz_sweep_width as width, ptz_sweep_mount as mount, ptz_sweep_replay as replay
    from .ptz_depth_report import replay as material_groups
    from .ptz_geometry import field
    fit = read(job[1]/"mount.json")["key"]["model"]
    w, _, _, _ = ss.context(job)
    c = mount.mount(ss.baseline(job), [fit[k] for k in mount.PARAMS], w["metres"])
    cells = np.full(len(y["cells"]), np.nan)
    valid = np.flatnonzero(np.isfinite(y["cells"][:, 0]))
    sides = scale["sides"]
    side = np.empty(len(sides))
    if len(valid):
        r = material_groups(job[0])
        z = d["cells"][valid]
        ids = np.concatenate([r.groups[i] for i in valid])
        n = z[:, 3].astype(int)
        p = c.project(r.f.core, np.repeat(z[:, 0].astype(int), n), r.xyz[ids])
        require(not p["status"].any(), "mount comparison")
        e = ((r.uv[ids]-p["uv"])*r.normal[ids]).sum(1)
        cells[valid] = np.add.reduceat(e, np.r_[0, np.cumsum(n)[:-1]])/n
    if len(sides):
        f = field(w)
        xyz = replay.anchors(f, job[1], sides)
        for i, k in sw.by_frame(sides[:, 0]).items():
            side[k] = sides[k, 4]-width.projection(f, c, i, xyz[k], sides[k, 5])
    y["cells"] = np.c_[y["cells"], cells]
    y["sides"] = np.c_[y["sides"], side]


def report(jobs, out, names, links, count):
    from . import ptz_sweep_page as page, ptz_sweep_mount as mount, ptz_sweep_panels as panels
    from . import ptz_sweep_replay as replay, ptz_sweep_transfer as transfer, ptz_sweep_width as width
    from . import ptz_sweep_station as station, ptz_sweep_reference as reference
    from ..session.ptz_segments import signature
    tables, meta, info = collect(jobs, out, names, links, count)
    page.gallery(jobs, out, tables)
    page.write(out, tables, info)
    csv_file(out/"examples.csv", tables["examples"])
    files = ["summary.json", "parameters.csv", "index.html", *(k+".csv" for k in tables),
             *(v[k] for v in tables["examples"] for k in ("source", "image"))]
    if count:
        files.append("mounts.csv")
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              session_code=digest(Path(ss.__file__)), dependencies=signature(sw, co, replay, panels, width,
              transfer, mount, station, reference, page), shots=meta, reports={k:digest(out/k) for k in files}))
    print(info, flush=True)


def protected(tables, src):
    """Report every earlier regression unchanged in duration, and simultaneous neighbouring materials."""
    lookup = defaultdict(dict)
    by_frame = defaultdict(list)
    for v in tables["materials"]:
        key = (v["programme"], v["shot"], v["frame"])
        require(v["contour"] not in lookup[key], "duplicate material")
        lookup[key][v["contour"]] = v
    for key, rows in lookup.items():
        for name, v in rows.items():
            if v["required"]:
                for other in rows:
                    if other != name:
                        by_frame[key[:2]+(name, other)].append((v, rows[other]))
    for (_, _, name, peer), pairs in by_frame.items():
        record = dict(make_id(pairs[0][0]), contour=name, peer=peer, n=len(pairs))
        for method in MODELS:
            for j, prefix in enumerate(("", "peer_")):
                record[prefix+method] = median([row[j][method] for row in pairs])
        tables["shared"].append(record)
        for v, u in pairs:
            tables["shared_frames"].append(dict({k:v[k] for k in (*KEYS, "contour", "frame", "pts", "time")},
                peer=peer, **{k:v[k] for k in MODELS}, **{"peer_"+k:u[k] for k in MODELS}))
    for row in read_rows(src/"runs.csv"):
        if row["model"] != "joint_zoom":
            continue
        group = [lookup[row["programme"], row["shot"], i][row["contour"]]
                 for i in range(int(row["first"]), int(row["last"])+1)]
        require(len(group) == int(row["n"]) and group[0]["pts"] == int(row["first_pts"])
                and group[-1]["pts"] == int(row["last_pts"]), "changed protected episode")
        rec = {k:row[k] for k in (*KEYS, "contour", "change", "n", "first", "last", "start", "stop",
                                   "first_pts", "last_pts")}
        for method in MODELS:
            rec[method] = median([v[method+"_abs"] for v in group])
        tables["protected"].append(rec)
    slopes = defaultdict(list)
    for v in tables["controls"]:
        if np.isfinite(v.get("slope_top", np.nan)) and np.isfinite(v.get("slope_foot", np.nan)):
            slopes[v["mount"]].append([v["slope_top"], v["slope_foot"], v["roll_mrad"]])
    for mount, samples in slopes.items():
        top, foot, roll = np.transpose(samples)
        tables["slopes"].append(dict(mount=mount, n=len(top), same=int((top*foot > 0).sum()),
            top=median(top), foot=median(foot), difference=median(abs(top-foot)), roll=median(roll)))


def from_input(job, tables, d, f, w):
    ref = load_file(job[1]/"reference.npz")
    pts = ref["pts"]
    pose = ref["pose"]
    require(np.array_equal(pts, d["pts"]) and len(pose) == 2*len(pts)-1, "inconsistent reference clocks")
    runs = []
    path_runs(d, f, w, "constrained", ref["before"], ref["after"], runs)
    tables["input_runs"].extend(runs)
    normal = abs(ref["input"]), abs(d["before"])
    path_runs(d, f, w, "constrained", *normal, tables["input_normal"])
    path_runs(d, f, w, "constrained", ref["before"], ref["after"], tables["input_agree"], normal)
    total = dict(make_id(w), exposures=len(pts), intervals=len(pts)-1, observations=len(ref["before"]),
                 original=len(d["row"]), objective_input=ref["objective"][0], objective_constrained=ref["objective"][1])
    for j, k in enumerate(("centre", "mid")):
        v = pose[j::2]
        if len(v):
            total[k+"_angle_mrad"] = v[:, 7].max()
            total[k+"_zoom_percent"] = 100.*max(abs(v[:, 9]/v[:, 8]-1.))
    for label, ids in (("all", np.ones(len(ref["before"]), bool)), ("ice", d["layer"] == 0),
                       ("board", np.isin(d["layer"], [1, 2])), ("print", d["layer"] == 3),
                       ("fixed", d["fixed"]), ("locked", d["locked"])):
        total[label+"_n"] = int(ids.sum())
        if ids.any():
            for source, key in (("before", "input"), ("after", "constrained")):
                total[label+"_"+key] = co.summarize(ref[source][ids])
    for j, k in enumerate(("motion_input", "acc_input", "motion_constrained", "acc_constrained")):
        total[k] = median(ref["flow"][:, j])
    tables["input_shots"].append(total)


def input_checks(tables):
    """Separate same-path regression counts from fresh ice cells and optical print checks."""
    def ident(r):
        return r["programme"], r["shot"]
    sets = defaultdict(list)
    for source, data, field in (("width", tables["widths"], "panel"), ("ice", tables["materials"], "contour")):
        for r in data:
            if source == "width" and not r["active"]:
                continue
            a, b = (abs(r["registered"]), abs(r["previous"])) if source == "width" else (
                    r["registered_abs"], r["previous_abs"])
            for name, u, v in (("worse", a, b), ("better", b, a)):
                alarm = width_alert(u, v) if source == "width" else u <= 2. and v >= 4.
                if alarm:
                    sets[ident(r), source, r[field], name].append((r, a, b))
    for (_, source, label, name), cases in sets.items():
        index = {r["frame"]:(r, a, b) for r, a, b in cases}
        for seq in pieces(index):
            middle = index[seq[len(seq)//2]][0]
            tables["input_checks"].append(dict({k:middle[k] for k in (*KEYS, "frame", "pts", "time")},
                source=source, label=label, change=name, n=len(seq), first=seq[0], last=seq[-1],
                first_pts=index[seq[0]][0]["pts"], last_pts=index[seq[-1]][0]["pts"],
                before=median([index[i][1] for i in seq]), after=median([index[i][2] for i in seq])))
    for r in tables["input_shots"]:
        match = lambda v:ident(v) == ident(r)
        for name, rows in (("path", tables["input_runs"]), ("normal", tables["input_normal"]),
                           ("agree", tables["input_agree"]), ("ice", tables["input_checks"]),
                           ("width", tables["input_checks"])):
            for change in ("worse", "better"):
                r[name+"_"+change] = sum(1 for v in rows if match(v) and v["change"] == change
                                          and v.get("source", name) == name)
        r["paired"] = sum(match(v) for v in tables["controls"])
        r["spans"] = sum(match(v) and v["active"] for v in tables["widths"])
        r["decision"] = ("regression" if any(r[k+"_worse"] for k in ("agree", "ice", "width"))
                         else "metric_disagreement" if r["path_worse"] or r["normal_worse"]
                         else "no_shared_view" if not r["paired"] else "no_sustained_alarm")
