"""Same-exposure contrasts and equal-programme comparisons at identical physical stations."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ptz_offset_model as model
from .ptz_audit import save_json
from .ptz_identity_page import read_rows
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_signals import finite, source_time


def median(x):
    a = np.asarray([v for v in x if v is not None], float)
    a = a[np.isfinite(a)]
    return finite(np.median(a)) if len(a) else None


def group(rows, keys):
    d = defaultdict(list)
    for v in rows:
        d[tuple(v[k] for k in keys)].append(v)
    return d


def wall_stats(cells):
    result = {}
    for index, name in enumerate(model.WALL):
        region = cells[cells[:, 1] == index]
        result[name+"_cells"] = len(region)
        result[name] = median(region[:, 7])
    return result


def eligible(n):
    return (np.isfinite(n["response"]) & (n["gain"] >= 5.) & (n["sensitivity"] <= 4.))


def station_rows(a, n, header, labels, original):
    """One value per shot and exact station. Pixels from long static sequences do not vote repeatedly."""
    use = eligible(n)
    for mode in ("all", "target"):
        keep = use.copy()
        if mode == "target":
            keep &= a["required"][a["frame"], a["material"]]
        ids = np.flatnonzero(keep)
        k = a["material"]*256+a["slot"]
        order = ids[np.argsort(k[ids], kind="stable")]
        for ii in np.split(order, np.flatnonzero(np.diff(k[order]))+1):
            if not len(ii):
                continue
            j = ii[0]
            label, slot = labels[a["material"][j]], int(a["slot"][j])
            offset = n["previous"][ii]-n["response"][ii]
            mm = 1000.*offset/n["gain"][ii]
            frame = a["frame"][ii]
            require(len(np.unique(frame)) == len(ii), "duplicate exposure vote")
            yield dict(header, scope=mode, contour=label, slot=slot, station=float(a["station"][j]),
                       exposures=len(ii), pts=int(a["pts"][frame[len(frame)//2]]),
                       registered=median(n["registered"][ii]), previous=median(n["previous"][ii]),
                       corrected=median(offset), equivalent_mm=median(mm), gain=median(n["gain"][ii]),
                       fy_sign=median(a["normal"][ii, 1]), fx=median(n["fx"][frame]),
                       spread_mm=median(abs(mm-np.median(mm))), sensitivity=median(n["sensitivity"][ii]),
                       nominated=int(slot in original[label]))


def comparison(stations):
    """Collapse shots first. Never count a second shot of the same programme as transfer evidence."""
    keys = ("contour", "slot")
    others = group([v for v in stations if v["scope"] == "all" and v["exposures"] >= 3], keys)
    for v in stations:
        if v["scope"] != "target" or v["exposures"] < 3:
            continue
        pool = others[(v["contour"], v["slot"])]
        peer = group([r for r in pool if r["programme"] != v["programme"]], ("programme", "mount"))
        for (programme, mount), rows in sorted(peer.items()):
            for row in rows:
                require(row["station"] == v["station"], "different station")
            shift = median([r["equivalent_mm"] for r in rows])
            expected = shift*v["gain"]/1000.
            yield dict(programme=v["programme"], shot=v["shot"], mount=v["mount"], contour=v["contour"],
                       slot=v["slot"], other=programme, other_mount=mount, shots=len(rows),
                       other_exposures=sum(r["exposures"] for r in rows), target_mm=v["equivalent_mm"],
                       other_mm=shift, observed=v["corrected"], predicted=finite(expected),
                       remaining=finite(v["corrected"]-expected), prior=abs(v["corrected"]),
                       same_sign=int(v["corrected"]*expected > 0))


def collapse(rows):
    """Block by programme, not the number of frames or shared samples."""
    for key, values in sorted(group(rows, ("programme", "shot", "mount", "contour", "other", "other_mount")).items()):
        yield dict(zip(("programme", "shot", "mount", "contour", "other", "other_mount"), key)) | dict(
                   slots=len(values), first_slot=min(v["slot"] for v in values), last_slot=max(v["slot"] for v in values),
                   target_mm=median([v["target_mm"] for v in values]), other_mm=median([v["other_mm"] for v in values]),
                   sign_agreement=finite(np.mean([v["same_sign"] for v in values])),
                   before=median([v["prior"] for v in values]), after=median([abs(v["remaining"]) for v in values]))


def measured_plane(a, n, header, labels):
    """Require actual reach on each side of the same baseline normal, without extending observations."""
    r = n["ground"]
    if not len(r):
        return
    frame, mat, slot = r[:, :3].astype(int).T
    for mode in ("all", "target"):
        take = np.ones(len(r), bool) if mode == "all" else a["required"][frame, mat]
        ids = np.flatnonzero(take)
        for k in model.by_frame(mat[ids]*256+slot[ids]).values():
            ii = ids[k]
            values = r[ii, 3]
            mid = np.median(values)
            v = ii[np.argmin(abs(values-mid))]
            i = frame[v]
            require(len(ii) == len(set(frame[ii])), "duplicate ground station")
            yield dict(header, scope=mode, contour=labels[mat[v]], slot=int(slot[v]), exposures=len(ii),
                       displacement=finite(mid), spread=finite(np.median(abs(values-mid))), frame=int(i),
                       pts=int(a["pts"][i]), segment_start=int(r[v, 4]), fraction=float(r[v, 5]),
                       example_mm=finite(r[v, 3]))


def same_normal(rows, within=False):
    ref = group([v for v in rows if v["scope"] == "all" and v["exposures"] >= 3], ("contour", "slot"))
    for v in rows:
        if v["scope"] != "target" or v["exposures"] < 3:
            continue
        peers = [r for r in ref[(v["contour"], v["slot"])]
                 if (r["programme"] == v["programme"]) == within and (not within or r["mount"] != v["mount"])]
        for (p, mount), candidates in sorted(group(peers, ("programme", "mount")).items()):
            delta = median([r["displacement"] for r in candidates])
            representative = min(candidates, key=lambda r:(abs(r["displacement"]-delta), -r["exposures"]))
            yield dict(programme=v["programme"], shot=v["shot"], mount=v["mount"], contour=v["contour"],
                       slot=v["slot"], other=p, other_mount=mount, other_shot=representative["shot"],
                       frames=v["exposures"], other_frames=sum(r["exposures"] for r in candidates),
                       target_mm=v["displacement"], other_mm=delta, difference_mm=finite(v["displacement"]-delta))


def summarise_normals(pairs):
    keys = ("programme", "shot", "mount", "contour", "other", "other_mount")
    for name, group_rows in sorted(group(pairs, keys).items()):
        yield dict(zip(keys, name)) | dict(slots=len(group_rows), first_slot=min(v["slot"] for v in group_rows),
             last_slot=max(v["slot"] for v in group_rows), target_mm=median([v["target_mm"] for v in group_rows]),
             other_mm=median([v["other_mm"] for v in group_rows]),
             mad_mm=median([abs(v["difference_mm"]) for v in group_rows]))


def by_case(job, tables, original, labels):
    t, dest, _, _ = job
    w = t[1][0][0][0][0][0][0]
    header = dict(programme=w["programme"], shot=w["shot"], mount=w["mount"])
    a = model.read_samples(dest/"ice.npz")
    n = model.read_samples(dest/"offsets.npz")
    require(np.array_equal(a["pts"], n["pts"]) and (np.diff(n["pts"]) == w["step"]).all(), "calendar")
    with np.load(dest/"wall.npz") as z:
        sampled = z["sampled"]
        require(np.array_equal(z["pts"], n["pts"]), "control clock")
    with np.load(dest/"ice.npz") as z:
        state = z["state"]
    valid = (state[..., 0] == 4) & (state[..., 1:].max(-1) < 4)
    require(valid.sum() == len(a.get("frame", [])), "station accounting")
    tables["shots"].append(dict(header, exposures=len(a["pts"]), ice_reads=int(a["sampled"].sum()),
             measured=int(valid.any((1, 2)).sum()), wall_reads=int(sampled.sum()), direct=int(valid.sum()),
             stable_wall=int(n["fit"][:, -1].sum()), candidates=int(a["take"].sum()),
             groups=int(valid.any(-1).sum()), control_hits=int((state[..., 1:] == 4).any(-1).sum()),
             vetoed=int(((state[..., 0] == 4) & ~valid).sum())))
    if len(a.get("frame", [])):
        tables["stations"].extend(station_rows(a, n, header, labels, original))
        tables["plane"].extend(measured_plane(a, n, header, labels))
        use = eligible(n)
        grouped = model.by_frame(a["frame"]*len(labels)+a["material"])
    else:
        grouped = {}
    axes = model.by_frame(n["cells"][:, 0])
    minimum = {(int(r[0]), int(r[1])):{k:finite(v) for k, v in zip(model.MINIMUM[2:], r[2:])}
               for r in n["minimum"]}
    for i in np.flatnonzero(a["take"].any(1)):
        cells = n["cells"][axes.get(i, [])]
        clock = dict(header, frame=int(i), pts=int(a["pts"][i]), time=source_time(a["pts"][i], w["tb"]))
        info = dict(clock, fx=finite(n["fx"][i]), **wall_stats(cells))
        info.update({k:finite(v) for k, v in zip(model.FIT, n["fit"][i])})
        vals = []
        for j in np.flatnonzero(a["take"][i]):
            ids = grouped.get(i*len(labels)+j, [])
            diag = minimum.get((i, j), {})
            row = dict(info, contour=labels[j], required=int(a["required"][i, j]), direct=len(ids),
                       supported=0, **diag)
            if len(ids):
                x = a["normal"][ids, 1]
                good = ids[abs(x) >= .85]
                support = good[use[good]]
                row["supported"] = len(support)
                row["interior"] = len(good)
                row["reg_y"] = median(n["registered"][good]/a["normal"][good, 1])
                row["prev_y"] = median(n["previous"][good]/a["normal"][good, 1])
                row["prior_y"] = median(n["previous"][support]/a["normal"][support, 1])
                row["rest_y"] = median((n["previous"][support]-n["response"][support])/a["normal"][support, 1])
                row["common_y"] = median(n["response"][support]/a["normal"][support, 1])
                row["x"] = median(a["uv"][ids, 0])
                row["y"] = median(a["uv"][ids, 1])
                row["reference_slots"] = int(np.isin(a["slot"][ids], list(original[labels[j]])).sum())
                row["checked_slots"] = int(np.isin(a["slot"][support], list(original[labels[j]])).sum())
                # Retain only the matching image columns for the local comparison.
                for kind, key in enumerate(model.WALL):
                    same = cells[(cells[:, 1] == kind) & np.isin(cells[:, 2], a["uv"][good, 0]//320)]
                    row[key+"_local"] = median(same[:, 7])
            vals.append(row)
            tables["groups"].append(row)
        for v in vals:
            if not v["required"]:
                continue
            for other in vals:
                if v is not other and v["direct"] and other["direct"]:
                    tables["synchronous"].append(dict(clock, contour=v["contour"], other=other["contour"],
                                 prev_y=v["prev_y"], other_y=other["prev_y"], rest_y=v["rest_y"],
                                 other_rest_y=other["rest_y"]))
            tables["targets"].append(v)


def summaries(tables, parent):
    groups, shots, targets = (tables[k] for k in ("groups", "shots", "targets"))
    counts = {k:sum(v[k] for v in shots) for k in ("exposures", "ice_reads", "wall_reads", "direct", "measured",
                                                  "groups", "stable_wall", "candidates", "control_hits", "vetoed")}
    require(len(groups) == counts["candidates"] and sum(v["direct"] for v in groups) == counts["direct"]
            and len(shots) == parent["shots"] and counts["exposures"] == parent["frames"]
            and len(targets) == parent["targets"] and sum(v["direct"] for v in targets) == parent["observed"],
            "cohort or previous measurement mismatch")
    for key, cases in sorted(group(targets, ("programme", "shot", "contour")).items()):
        seen = [v for v in cases if v["direct"]]
        fit = [v for v in seen if v["supported"] >= 3]
        test = [v for v in seen if "joint" in v]
        for limit in (1.5, 2., 2.5, 3., 4.):
            passed = [v for v in test if v["wall_nonlinear"] <= limit]
            tables["thresholds"].append(dict(programme=key[0], shot=key[1], contour=key[2], limit=limit,
                   tested=len(test), wall_ok=len(passed), hit_bound=sum(v["size"] >= 19.9999 for v in test),
                   conflict=sum(min(v["joint"], v["nonlinear"]) > limit for v in passed),
                   rail_ok=sum(v["rail_only"] <= limit for v in test),
                   rail_conflict=sum(v["rail_only"] <= limit < v["rail_joint"] for v in test)))
        clean = [v for v in test if v["wall_nonlinear"] <= 2.]
        strong = [v for v in clean if v["joint"] > 2. and v["nonlinear"] > 2.]
        def describe(items, names):
            return {name:median([r.get(name) for r in items]) for name in names}
        row = dict(zip(("programme", "shot", "contour"), key)) | dict(
            targets=len(cases), measured=len(seen), stable=len(fit), tested=len(test),
             wall_ok=len(clean), conflict=len(strong),
             foot_local_frames=sum(v.get("foot_local") is not None for v in seen),
             ink_y_local_frames=sum(v.get("ink_y_local") is not None for v in seen),
            rail_conflict=sum(r["rail_only"] <= 2. < r["rail_joint"] for r in test),
            **describe(seen, ("reg_y", "prev_y", *model.WALL, "top_local", "foot_local", "ink_y_local")),
            **describe(fit, ("prior_y", "common_y", "rest_y")),
            **describe(test, ("wall", "joint", "local", "nonlinear", "wall_nonlinear", "rail_only", "rail_joint")))
        tables["materials"].append(row)
    return dict(counts, shots=len(shots), targets=len(targets), repeated=sum(v["direct"] for v in targets))


def collect(jobs, out):
    config = read(out/"bindings.json")
    src = Path(config["contours"])
    require(digest(src/"manifest.json") == config["manifest"], "updated inputs")
    labels = config["labels"]
    original = defaultdict(set)
    for v in read_rows(src/"edges.csv"):
        original[v["contour"]].add(int(v["slot"]))
    tables, meta = defaultdict(list), {}
    scene = read(jobs[0][1]/"ice.json")["scene"]
    for job in jobs:
        t, dest, *_ = job
        require(scene == read(dest/"ice.json")["scene"], "different event, unit or station geometry")
        key = t[1][2]
        meta[key["tag"]] = dict(baseline=key["previous"]["trial"], sha256=key["previous"]["trial_sha256"],
                               products={k:digest(dest/(k+".npz")) for k in ("ice", "wall", "offsets")})
        by_case(job, tables, original, labels)
    tables["pairs"].extend(comparison(tables["stations"]))
    tables["transfer"].extend(collapse(tables["pairs"]))
    tables["plane_pairs"].extend(same_normal(tables["plane"]))
    tables["plane_transfer"].extend(summarise_normals(tables["plane_pairs"]))
    tables["within_pairs"].extend(same_normal(tables["plane"], within=True))
    tables["within"].extend(summarise_normals(tables["within_pairs"]))
    stats = summaries(tables, read(src/"summary.json"))
    for k, rows in tables.items():
        csv_file(out/(k+".csv"), rows)
    save_json(out/"summary.json", stats)
    return stats, tables, meta


def publish(jobs, out):
    from . import ptz_offset_page as page
    cv2.setNumThreads(1)
    stats, tables, meta = collect(jobs, out)
    config = read(out/"bindings.json")
    page.gallery(jobs, tables, out, config)
    csv_file(out/"examples.csv", tables["examples"])
    page.write(out, stats, tables)
    files = ["summary.json", "index.html", *(k+".csv" for k in tables),
             *(v[k] for v in tables["examples"] for k in ("image", "source"))]
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              page_code=digest(Path(page.__file__)), shots=meta, reports={k:digest(out/k) for k in files}))
    print(stats, flush=True)
