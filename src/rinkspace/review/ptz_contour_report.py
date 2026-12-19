"""Compare additive contour fits on the original population and on the new native reads."""
from __future__ import annotations

from collections import defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np

from ..session import ptz_contours as session
from . import ptz_arc_report as arc
from .ptz_audit import save_json
from .ptz_identity_page import read_rows
from .ptz_inputs import digest, read, require
from .ptz_junction_report import contrast, recheck_drift
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, grouped, source_time


def gap(uv, z, ids):
    """Interpolate only between adjacent simultaneous edge reads bracketing this pixel."""
    i = ids[:-1][np.diff(ids) == 1]
    if not len(i):
        return None
    v = z["uv"][i]
    seg = z["uv"][i+1]-v
    length = np.linalg.norm(seg, axis=1)
    frac = np.sum(seg*(uv-v), axis=1)/np.maximum(length**2, 1.e-8)
    delta = v+frac[:, None]*seg-uv
    use = (length > 1.) & (length <= 32.) & (frac >= 0.) & (frac <= 1.)
    distance = np.where(use, np.linalg.norm(delta, axis=1), np.inf)
    j = distance.argmin()
    if distance[j] <= 18.:
        return finite(delta[j]@z["normal"][i[j]])
    return None


def projected(shot, z, cams, ids):
    uv = []
    for cam in cams:
        q = cam.project(shot.f.core, z["frame"][ids], z["xyz"][ids])
        require(not q["status"].any() and np.isfinite(q["uv"]).all(), "lost projected station")
        uv.append(q["uv"])
    result = np.stack(uv, axis=1)
    return np.sum((z["uv"][ids, None]-result)*z["normal"][ids, None], axis=2)


def verify(shot, e, path, z):
    session.add(shot, z)
    cam = arc.trial(shot.c, path)
    require(all(np.array_equal(getattr(shot.c, k), getattr(cam, k)) for k in ("rig", "pts", "time")),
            "clock or rig")
    guard = arc.Limits(shot, e)
    rise = np.max(guard.excess(cam), initial=0.)
    mat, _ = arc.velocity_bounds(shot)
    with np.load(path) as f:
        step = np.max(abs(mat@f["delta"]), initial=0.)
        require(len(guard.ids) == int(f["protected"]) and f["final"] <= f["initial"]+1.e-6,
                "inconsistent fit")
        info = dict(stop=str(f["reason"]), initial=float(f["initial"]), final=float(f["final"]))
    require(rise <= 3.0001 and step <= .40001, "PTZ bounds")
    return dict(min_weight=float(shot.weight.min()), protected=len(guard.ids), max_rise=float(rise),
                max_step=float(step), **info)


def stats(data):
    return {key:finite(value) for key, value in zip(arc.ARMS, data)}


def original(v, i, shot, u, slot, e, r, old):
    """Recover the actual source pixel, including any difference from earlier automated readings."""
    uv = np.array([float(v["raw_u"]), float(v["raw_v"])])
    k = slot.get(i)
    tags = []
    if k is None:
        tags.append("absent")
    if any(t in v["material"].lower() for t in ("review", "accepted", "confirm", "manual", "user", "frozen")):
        tags.append("material")
    if shot.a["gate_row"][i]:
        tags.append("gate")
    if shot.a["fixed"][i]:
        tags.append("fixed")
    if np.isfinite(shot.a["radius"][i]):
        tags.append("bounded")
    if k is not None and u["locked"][k] and not tags:
        tags.append("inherited")
    require(int(v["pts"]) == e["pts"][e["frame"][i]] and int(v["row"]) == e["row"][i]
            and (k is None or np.array_equal(uv, u["original"][k])), "source mismatch")
    errors = np.r_[r["anchor_err"][i, 0], old["anchor_err"][i, 3:5], r["anchor_err"][i, 3:5]]
    errors += (uv-e["uv"][i])@e["normal"][i]
    require(abs(errors[2]-float(v["old_trial"])) < .00011, "prior source pixel")
    fields = ("episode", "row", "label", "alternative", "source_packet", "source_row", "origin", "material",
              "admission", "locked", "weight", "verdict", "raw_u", "raw_v")
    return {key:v[key] for key in fields} | stats(errors) | dict(protection=" ".join(tags),
                        previous_anchor=float(v["trial_anchor"]), severe=int(abs(float(v["trial_anchor"])) >= 8.))


def evidence(task, shot, e, u, r, old, cams, rows, tables):
    _, current, _, targets = task
    dest = current[1]
    w = current[0][0][0][0][0][0]
    a, z = (load_file(dest/(k+".npz")) for k in ("profiles", "links"))
    require(np.array_equal(a["pts"], e["pts"]) and not (z["accepted"] & ~z["observed"]).any(), "contour inputs")
    keep = np.flatnonzero(z["observed"])
    error = np.full((len(a["frame"]), len(cams)), np.nan)
    if len(keep):
        error[keep] = projected(shot, z, cams, keep)
    slot = {int(k):i for i, k in enumerate(u["index"])}
    source = {int(k):i for i, k in enumerate(e["row"])}
    with np.load(w["packet"]) as packet:
        raw = {key:packet[key] for key in ("pts", "path", "uv", "material")}
    wanted = np.zeros(len(e["pts"]), bool)
    wanted[[v[0] for v in targets]] = True
    for i, frame in arc.pictures(w, e["pts"], wanted):
        stamp = int(e["pts"][i])
        for _, p, label in (v for v in targets if v[0] == i):
            ids = np.flatnonzero((a["path"] == p) & (a["frame"] == i))
            require(a["target"][ids].all() and len(ids), "missing target")
            obs = ids[z["observed"][ids]]
            same = [v for v in rows if int(v["frame"]) == i]
            lane = {v["pid"] for v in same if int(v["rival"]) == p}
            selected = [v for v in same if v["pid"] in lane]
            pts = np.array([[float(v["raw_u"]), float(v["raw_v"])] for v in selected])
            prior = np.flatnonzero((raw["pts"] == stamp) & (raw["path"] == shot.f.keys[p]))
            image = f"ice/{len(tables['targets'])+1:04d}_{stamp}_{p}.png"
            header = dict(programme=w["programme"], shot=w["shot"], frame=i, pts=stamp,
                          time=source_time(stamp, w["tb"]), pid=p, contour=label, image=image)
            for v, uv in zip(selected, pts):
                row = int(v["row"])
                require(np.array_equal(raw["uv"][row], uv) and raw["material"][row] == v["material"]
                        and raw["pts"][row] == stamp, "original packet")
                entry = original(v, source[row], shot, u, slot, e, r, old)
                tables["rows"].append(dict(header, **entry, gap=gap(uv, z, obs)))
            for row in prior:
                uv = raw["uv"][row]
                tables["existing"].append(dict(header, row=row, material=raw["material"][row],
                      u=finite(uv[0]), v=finite(uv[1]), gap=gap(uv, z, obs)))
            for j in obs:
                tables["edges"].append(dict(header, slot=int(a["slot"][j]), station=float(a["station"][j]),
                     u=finite(z["uv"][j, 0]), v=finite(z["uv"][j, 1]), nx=finite(z["normal"][j, 0]),
                     ny=finite(z["normal"][j, 1]), contrast=finite(z["contrast"][j]), blue=finite(z["hue"][j]),
                     span=finite(z["shape"][j, 0]), line=finite(z["shape"][j, 2]), rms=finite(z["shape"][j, 3]),
                     count=int(z["count"][j]), accepted=int(z["accepted"][j]), **stats(error[j])))
            counts = {k:int(z[k][ids].sum()) for k in ("safe", "local", "arc", "stable", "minus", "plus",
                                                        "observed", "accepted")}
            counts.update(minus_safe=int(a["safe"][ids, 1].sum()), plus_safe=int(a["safe"][ids, 2].sum()))
            state = next((k for k in ("safe", "local", "arc", "stable", "observed") if not counts[k]), "measured")
            med = stats(np.median(abs(error[obs]), axis=0)) if len(obs) else {}
            tables["targets"].append(dict(header, state=state, **counts, **med))
            panel(dest.parents[1]/image, frame, z, ids, obs, pts, raw["uv"][prior])
    return z


def panel(path, frame, z, ids, obs, pts, prior):
    """Original and enhanced crops, then the same region with separate direct and historical evidence."""
    centre = np.median(pts, axis=0)
    size = np.array([1152, 166])
    xy = np.clip(np.rint(centre-size/2).astype(int), 0, np.array(frame.shape[1::-1])-size)
    x, y = xy
    original = frame[y:y+size[1], x:x+size[0]]
    plain = contrast(original)
    marked = plain.copy()
    for uv in z["base"][ids]:
        if np.isfinite(uv).all() and np.max(abs(uv)) < 1.e5:
            cv2.circle(marked, tuple(np.rint(uv-xy).astype(int)), 1, (245, 205, 0), -1)
    for j in obs:
        cv2.circle(marked, tuple(np.rint(z["uv"][j]-xy).astype(int)), 2, (60, 255, 70), -1)
    for uv in prior:
        cv2.drawMarker(marked, tuple(np.rint(uv-xy).astype(int)), (0, 215, 255), cv2.MARKER_SQUARE, 8, 1)
    for uv in pts:
        cv2.drawMarker(marked, tuple(np.rint(uv-xy).astype(int)), (45, 35, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
    cv2.imencode(".png", np.vstack([original, plain, marked]))[1].tofile(path)


def inspect_changes(out, w, shot, m, q, paired, tables):
    """Show which actual row crossed a group threshold, including the original crop."""
    def keys(arm):
        return {(int(v["pts"]), int(v["pid"])) for v in paired if v["candidate"] == arm
                and v["evidence"] == "supported" and v["rule"] == "absolute"}
    old, new = keys("guarded"), keys("limited")
    for stamp, pid in sorted(old ^ new):
        i, image = next(arc.pictures(w, m["pts"], m["pts"] == stamp))
        k = np.flatnonzero((m["frame"] == i) & (m["path"] == pid) & (m["kind"] == 1))
        uv = m["uv"][k]
        lo = np.maximum(0, np.floor(uv.min(0)-[68, 60]).astype(int))
        hi = np.minimum([1920, 1080], np.ceil(uv.max(0)+[68, 60]).astype(int))
        original = image[lo[1]:hi[1], lo[0]:hi[0]]
        height, width = original.shape[:2]
        scale = 2 if width <= 960 else 1
        original = cv2.resize(original, (width*scale, height*scale), interpolation=cv2.INTER_LINEAR)
        parts = [original]
        name = f"ice/change_{len(tables['alarm_rows'])+1:04d}_{stamp}_{pid}.png"
        header = dict(programme=w["programme"], shot=w["shot"], pts=stamp, time=source_time(stamp, w["tb"]),
                      pid=pid, path=shot.f.keys[pid], state="added" if (stamp, pid) in new else "dropped", image=name)
        for j in k:
            tables["alarm_rows"].append(dict(header, row=int(m["row"][j]), u=finite(m["uv"][j, 0]),
                       v=finite(m["uv"][j, 1]), **stats(q["anchor_err"][j])))
        for col, color in ((2, (255, 235, 0)), (4, (40, 255, 60))):
            marked = original.copy()
            projected = uv-q["anchor_err"][k, col, None]*m["normal"][k]
            for point, target in zip(uv, projected):
                a, b = np.rint((np.array([point, target])-lo+.5)*scale-.5).astype(int)
                cv2.drawMarker(marked, tuple(a), (24, 10, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
                cv2.drawMarker(marked, tuple(b), color, cv2.MARKER_CROSS, 11, 2)
            parts.append(marked)
        cv2.imencode(".png", np.vstack(parts))[1].tofile(out/name)


def active(task, rows, tables, base):
    _, current, _, _ = task
    (item, scope, *_), dest, key, _ = current
    job = item[0]
    w, src, *_ = job[0][0]
    common = dict(programme=w["programme"], shot=w["shot"])
    u = load_file(dest/"change.npz")
    previous = load_file(scope/"change.npz")
    require(u.keys() == previous.keys() and all(np.array_equal(u[k], v, equal_nan=v.dtype.kind == "f")
                                                for k, v in previous.items()), "prior decision changed")
    old = load_file(scope/"replay.npz")
    with np.load(dest/"links.npz") as pack:
        refit = bool(pack["accepted"].any())
    apps = ["free", "limited"]
    trial = dest/"limited.npz" if refit else Path(key["previous"]["trial"])
    r = old
    names = ["profiles", "links", "change"]
    if refit:
        require(arc.valid(dest, "replay", arc.replay.replay_key(dest, apps)), "incomplete replay")
        r = load_file(dest/"replay.npz")
        names.extend([*apps, "replay"])
    shot, e = arc.read_shot(job[0])
    require(all(np.array_equal(e[k], v[k]) for v in (r, old) for k in ("pts", "row"))
            and np.array_equal(r["faces"][:, 0], old["faces"][:, 0]), "original population changed")
    before = arc.prior.observations(e, u, old)[1]
    m, after = arc.prior.observations(e, u, r)
    q = arc.base.aligned(before, after)
    controls = arc.replay.cameras(job, scope, shot, read(scope/"replay.json")["arms"])[3:5]
    new = arc.replay.cameras(job, dest, shot, apps)[3:5] if refit else controls
    z = evidence(task, shot, e, u, r, old, [shot.c, *controls, *new], rows, tables)
    tracks = arc.replay.guard.tracks(load_file(job[0][1]/"tracks.npz"))
    border = arc.replay.guard.tracks(load_file(job[1]/"border.npz"))
    labels = read(src/"paths.json")
    paired = list(arc.prior.paired(w, labels, m, tracks, border, q, [(2, None), (4, None), (4, 2), (3, 1)]))
    inspect_changes(dest.parents[1], w, shot, m, q, paired, tables)
    for v in paired:
        tables["matched_alerts"].append(dict(common, **v) | {k:arc.NAMES.get(v[k], v[k])
                                                             for k in ("candidate", "against")})
    pts = e["pts"]
    support = m["kind"] == 1
    med = {name:grouped(m["frame"][support], abs(q["errors"][support, j]), len(pts))[0]
           for j, name in enumerate(arc.ARMS)}
    require(not r["invalid"][..., 4].any() and np.isfinite(q["midpoint"][:-1, 4]).all(), "invalid motion")
    count = np.bincount(z["frame"][z["accepted"]], minlength=len(pts))
    for i, t in enumerate(pts):
        tables["frames"].append(dict(common, pts=int(t), time=source_time(t, w["tb"]), added=int(count[i]),
            speed=finite(q["speed"][i, 4]), midpoint=finite(q["midpoint"][i, 4]),
            invalid=int(r["invalid"][i, :, 4].sum()), **{k:finite(v[i]) for k, v in med.items()}))
    ice = np.array([v[2] == "ice" for v in labels])[m["path"]]
    delta = abs(q["errors"][:, 4])-abs(q["errors"][:, 2])
    anchored = abs(q["anchor_err"][:, 4])-abs(q["anchor_err"][:, 2])
    drift = [dict(common, row=int(e["row"][i]), pts=int(pts[e["frame"][i]]), kind=int(m["kind"][i]),
                  path=shot.f.keys[m["path"][i]], delta=finite(delta[i]), anchor_delta=finite(anchored[i]))
             for i in np.flatnonzero(abs(delta) >= 1.)]
    if drift:
        prev = dict(key["previous"], limited=key["previous"]["trial"])
        recheck_drift((current[0], dest, dict(key, previous=prev), current[3]), drift)
        tables["drift"].extend(drift)
    for name, use in (("all", np.ones(len(ice), bool)), ("ice", support & ice), ("board", support & ~ice),
                      ("protected", np.isin(np.arange(len(ice)), u["index"][u["locked"]]))):
        if use.any():
            for kind in ("errors", "anchor_err"):
                data = abs(q[kind][use])
                tables["original_metrics"].append(dict(common, population=name, metric=kind, rows=len(data),
                    **stats(np.median(data, axis=0)), p95_previous=finite(np.percentile(data[:, 2], 95)),
                    p95_trial=finite(np.percentile(data[:, 4], 95)), worse_1px=int((data[:, 4]-data[:, 2]>=1).sum()),
                    better_1px=int((data[:, 2]-data[:, 4]>=1).sum())))
    check = {}
    if refit:
        expanded, work = session.assemble(item, u)
        check = verify(expanded, work, trial, z)
    require(len(e["row"]) == int(base["rows"]) and len(pts) == int(base["frames"]), "shot counts")
    tables["shots"].append(base | check | dict(refit=int(refit), added=int(count.sum())))
    return dict(key["previous"], hashes={k:digest(dest/(k+".npz")) for k in names}, reused=not refit,
                trial=str(trial), trial_sha256=digest(trial), baseline=str(scope))


def summary(tasks, tables, src, old_alerts):
    old = read(src/"summary.json")
    before = arc.alarm_keys(tables["matched_alerts"], "previous")
    after = arc.alarm_keys(tables["matched_alerts"], "trial")
    require(arc.alarm_keys(old_alerts, "trial") == before and len(before) == old["absolute"]["trial"],
            "changed baseline alarms")
    shots, frames = tables["shots"], tables["frames"]
    totals = {k:sum(int(v[k]) for v in shots) for k in ("frames", "intermediate", "rows", "edges", "border",
                                                       "tips", "invalid", "refit", "added")}
    require(len(shots) == len(tasks) and totals["frames"] == len(frames) and
            totals["intermediate"] == sum(v["midpoint"] not in ("", None) for v in frames)
            and all(totals[k] == old[k] for k in ("frames", "intermediate", "rows", "edges", "border", "tips"))
            and len({(v["programme"], v["shot"], int(v["pts"])) for v in frames}) == len(frames)
            and totals["added"] == sum(v["accepted"] for v in tables["edges"]), "incomplete replay")
    for k in sorted(before^after):
        tables["alarm_changes"].append(dict(programme=k[0], shot=k[1], pts=k[2], pid=k[3], evidence=k[4],
                                            state="dropped" if k in before else "added"))
    for v in tables["shots"]:
        key = v["programme"], v["shot"]
        left = {k for k in before if k[:2] == key}
        right = {k for k in after if k[:2] == key}
        v.update(previous_alerts=len(left), trial_alerts=len(right),
                 new_alerts=len(right-left), removed_alerts=len(left-right))
    targets = tables["targets"]
    require(len(targets) == sum(len(t[3]) for t in tasks), "target count")
    groups = sorted({(v["programme"], v["shot"], v["contour"]) for v in targets})
    for programme, shot, label in groups:
        def take(name):
            return [v for v in tables[name] if (v["programme"], v["shot"], v["contour"]) == (programme, shot, label)]
        selected, edges = take("targets"), take("edges")
        data = dict(programme=programme, shot=shot, contour=label, targets=len(selected),
                    measured=sum(v["observed"] > 0 for v in selected), edges=len(edges),
                    added=sum(v["accepted"] for v in edges))
        if edges:
            dif = np.array([[abs(v[k]) for k in arc.ARMS] for v in edges])
            data.update(stats(np.median(dif, axis=0)), previous_p90=finite(np.percentile(dif[:, 2], 90)),
                        trial_p90=finite(np.percentile(dif[:, 4], 90)), trial_8px=int((dif[:, 4]>=8).sum()))
        for name in ("rows", "existing"):
            values = [v for v in take(name) if name != "rows" or (v["severe"] and v["alternative"] == label)]
            gaps = [v["gap"] for v in values if v["gap"] is not None]
            data.update({name:len(values), name+"_paired":len(gaps), name+"_gap":finite(np.median(gaps)) if gaps else None})
        tables["materials"].append(data)
    return dict(totals, shots=len(shots), targets=len(targets), measured=sum(v["observed"]>0 for v in targets),
                observed=len(tables["edges"]), minus=sum(v["minus"] for v in targets),
                plus=sum(v["plus"] for v in targets), min_weight=min(float(v["min_weight"]) for v in shots),
                max_rise=max(float(v["max_rise"]) for v in shots), max_step=max(float(v["max_step"]) for v in shots),
                absolute=dict(previous=len(before), trial=len(after), added=len(after-before), dropped=len(before-after)))


def highlights(tables, focus):
    """Choose reproducible examples per material, without changing the evaluation population."""
    rows, refs, groups = defaultdict(list), defaultdict(int), defaultdict(list)
    for v in tables["rows"]:
        if v["severe"] and v["alternative"] == v["contour"]:
            rows[v["image"]].append(v)
    for v in tables["existing"]:
        if v["gap"] is not None:
            refs[v["image"]] += 1
    for v in tables["targets"]:
        item = rows[v["image"]]
        use = [r for r in item if r["gap"] is not None]
        v.update(severe=len(item), paired=len(use), unpaired=len(item)-len(use),
                 existing_paired=refs[v["image"]], locked=sum(int(r["locked"]) for r in item))
        require(item, "target without severe row")
        tag = v["programme"]+"/"+v["shot"]
        if tag in focus or not focus:
            groups[tag, v["contour"]].append(v)
    picks = defaultdict(list)
    for group in groups.values():
        for key, title in (("paired", "旧冰道点配对最多"), ("existing_paired", "原有轮廓点配对最多"),
                           ("trial", "实测轮廓中位偏差最大")):
            v = max(group, key=lambda a:a.get(key, 0))
            if v.get(key, 0) > 0:
                picks[v["image"]].append(title)
        missing = [v for v in group if not v["observed"]]
        if missing:
            picks[max(missing, key=lambda a:a["unpaired"])["image"]].append("缺少稳定轮廓")
    for v in tables["targets"]:
        v["example"] = " · ".join(picks[v["image"]])
    episodes = defaultdict(list)
    for v in tables["rows"]:
        if v["severe"]:
            episodes[v["episode"], v["programme"], v["shot"], v["contour"]].append(v)
    for (episode, programme, shot, contour), group in episodes.items():
        gaps = [v["gap"] for v in group if v["gap"] is not None]
        tables["episodes"].append(dict(episode=episode, programme=programme, shot=shot, contour=contour,
               start=min(v["pts"] for v in group), end=max(v["pts"] for v in group),
               exposures=len({v["pts"] for v in group}), severe=len(group),
               nominated=sum(v["alternative"] == contour for v in group),
               locked=sum(int(v["locked"]) for v in group), paired=len(gaps),
               paired_exposures=len({v["pts"] for v in group if v["gap"] is not None}),
               median_gap=finite(np.median(gaps)) if gaps else None, inward_over_2px=sum(x > 2. for x in gaps)))


def publish(tasks, out):
    cv2.setNumThreads(1)
    src = Path(tasks[0][2]["lanes"])
    (out/"ice").mkdir(exist_ok=True)
    tables, manifest = defaultdict(list), {}
    def tag(v):
        return v["programme"]+"/"+v["shot"]
    def groups(values):
        result = defaultdict(list)
        for v in values:
            result[tag(v)].append(v)
        return result
    shots = {tag(v):v for v in read_rows(src/"shots.csv")}
    old_alerts = list(read_rows(src/"matched_alerts.csv"))
    alerts = groups(v for v in old_alerts if v["candidate"] == "trial" and v["against"] == "absolute")
    rows = groups(read_rows(src/"rows.csv"))
    frames = groups(read_rows(src/"frames.csv"))
    for task in tasks:
        key = task[1][2]
        name = key["tag"]
        base = {k:v for k, v in shots[name].items() if k not in ("state", "prior", "flags", "changed",
                                                                 "windows", "alarm_frames", "refit")}
        if task[3]:
            manifest[name] = active(task, rows[name], tables, base)
        else:
            meta = key["previous"]
            manifest[name] = dict(meta, reused=True, hashes={}, baseline=str(task[1][0][1]))
            tables["shots"].append(dict(base, refit=0, added=0))
            for v in frames[name]:
                entry = {k:v[k] for k in ("programme", "shot", "pts", "time", "registered", "speed",
                                          "midpoint", "invalid", "trial_free", "trial")}
                tables["frames"].append(dict(entry, added=0, previous_free=v["trial_free"], previous=v["trial"]))
            for v in alerts[name]:
                tables["matched_alerts"].extend([dict(v, candidate="previous"), v])
        manifest[name].pop("state", None)
    highlights(tables, set(tasks[0][2]["focus"]))
    stats = summary(tasks, tables, src, old_alerts)
    for name, data in tables.items():
        csv_file(out/(name+".csv"), data)
    save_json(out/"summary.json", stats)
    page(out, stats, tables, set(tasks[0][2]["focus"]))
    files = ["summary.json", "index.html", *(name+".csv" for name in tables), *(v["image"] for v in tables["targets"]),
             *sorted({v["image"] for v in tables.get("alarm_rows", [])})]
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              shots=manifest, reports={k:digest(out/k) for k in files}))
    print(stats, flush=True)


def page(out, stats, tables, focus):
    summary = []
    for v in tables["materials"]:
        name = v["programme"]+"/"+v["shot"]
        label = "重点" if name in focus else "迁移"
        summary.append(f'<tr><td>{label}</td><td>{escape(name)}</td><td>{escape(v["contour"])}</td>'
                       f'<td>{v["measured"]} / {v["targets"]}</td><td>{v["edges"]}</td><td>{v["added"]}</td>'
                       + "".join(f'<td>{v.get(k, "—")}</td>' for k in ("registered", "previous", "trial"))+"</tr>")
    panels = []
    changes = {}
    for v in tables.get("alarm_rows", []):
        changes[v["image"]] = v
    for image, v in changes.items():
        title = escape(f'{v["programme"]} / {v["shot"]} · {v["path"]} · {v["time"]} · PTS {v["pts"]}')
        action = "新增" if v["state"] == "added" else "消失"
        panels.append(f'<article data-pick="1"><h3>{action}报警 · {title}</h3><p>从上到下为原画、上轮和本轮。红叉为观测，'
                      f'青色和绿色十字为各自的法向投影。</p><img alt="{title}" src="{image}"></article>')
    for v in tables["targets"]:
        title = f'{v["programme"]} / {v["shot"]} · {v["contour"]} · {v["time"]} · PTS {v["pts"]}'
        detail = f'实测 {v["observed"]}　新增 {v["accepted"]}　'
        detail += f'中位绝对偏差 {v["previous"]:.2f} → {v["trial"]:.2f} px' if v["observed"] else {
            "safe":"出画或遮挡", "local":"局部证据不足", "arc":"弧形不足", "stable":"时间支持不足",
            "observed":"偏移对照命中"}[v["state"]]
        reason = ("　"+v["example"]) if v["example"] else ""
        detail += f'　大偏差旧点配对 {v["paired"]} / {v["severe"]}　原有轮廓点配对 {v["existing_paired"]}'
        panels.append(f'<article data-pick="{int(bool(reason))}"><h3>{escape(title+reason)}</h3><p>{escape(detail)}</p>'
                      f'<img loading="lazy" width="1152" height="498" alt="{escape(title)}" src="{v["image"]}"></article>')
    html = fr"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>冰面材料外沿复读</title>
<style>body{{font:16px/1.55 system-ui;background:#111922;color:#e7edf5;max-width:1152px;margin:auto;padding:22px}}
article,table{{margin:18px 0 32px}}td,th{{padding:6px 10px;text-align:left;border-bottom:1px solid #364859}}
section{{position:sticky;top:0;background:#111922;padding:12px 0}}input{{padding:9px;width:45%}}
p{{color:#b6c6d5}}img{{max-width:100%;height:auto}}a{{color:#9acaff}}h3{{margin-bottom:4px}}</style>
<h1>靶圈外沿与球门蓝区弧线</h1>
<p>原片实测覆盖 {stats["measured"]} / {stats["targets"]} 组。原始观测 {stats["rows"]:,} 条，新增 {stats["added"]:,} 条。
下表为相同实测站位的法向绝对偏差中位数，单位为像素。</p>
<p>全片绝对报警 {stats["absolute"]["previous"]} → {stats["absolute"]["trial"]}，
新增 {stats["absolute"]["added"]}，消失 {stats["absolute"]["dropped"]}。相机结果仅存于试验目录。</p>
<table><tr><th>范围</th><th>镜头</th><th>轮廓</th><th>覆盖</th><th>实测</th><th>新增</th>
<th>登记</th><th>上轮</th><th>本轮</th></tr>{''.join(summary)}</table>
<a href="episodes.csv">报警段</a>　<a href="rows.csv">旧点追溯</a>　<a href="existing.csv">原有轮廓点</a>　<a href="edges.csv">实测读点</a>
<a href="matched_alerts.csv">报警</a>　<a href="frames.csv">整镜回放</a>
<section><input type="search" placeholder="在全部记录中搜索节目、镜头、时间、材料或 PTS">
　<label><input style="width:auto" type="checkbox"> 展开全部</label>　<span id="counter"></span>
<p>轮廓组上为原片裁切，中为增强，下为对照。<b style="color:#fb7367">红叉为旧冰道点</b>
<b style="color:#ffda59">黄框为原有轮廓点</b>　<b style="color:#57ddff">青点为登记投影</b>　
<b style="color:#62ff62">绿点为本次实测</b></p></section>
{''.join(panels)}
<script>
const [query,all]=document.querySelectorAll('input'), panels=[...document.querySelectorAll('article')]
function filterPanels(){{
 const q=query.value.trim().toLowerCase()
 for(const a of panels) a.hidden=q ? !q.split(/\s+/).every(s=>a.textContent.toLowerCase().includes(s))
                                    : !all.checked && a.dataset.pick!=='1'
 document.querySelector('#counter').textContent='显示 '+panels.filter(a=>!a.hidden).length+' / '+panels.length
}}
query.oninput=all.onchange=filterPanels
filterPanels()
</script></html>"""
    (out/"index.html").write_text(html, encoding="utf-8")
