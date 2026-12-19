"""Like-for-like camera comparisons, fixed historical denominators and source evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..session.ptz_direction import read_shot
from ..session.ptz_identity import overlay
from . import ptz_identity_page as prior, ptz_identity_report as replay
from .ptz_audit import save_json
from .ptz_geometry import residuals
from .ptz_guard_page import windows
from .ptz_ice_segments import HALO
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_quality_page import original
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, grouped, source_time

# The two identity controls are evaluated on the SAME revised rows as the trials.
ARMS = ("registered", "identity_free", "identity", "segments_free", "segments")
RENAME = dict(zip(replay.ARMS, ARMS))


def aligned(old, new):
    q = dict(new)
    for k in ("errors", "anchor_err", "track", "relative", "flow", "border", "speed", "midpoint"):
        q[k] = new[k][..., :5].copy()
        q[k][..., 1:3] = old[k][..., 3:5]
    return q


def patch_control(shot, e, ii, cam, q, col):
    if not len(ii):
        return
    a = {k:v[ii] for k, v in shot.a.items()}
    a.update(row=shot.idx[ii], keep=np.ones(len(ii), bool), uv=e["uv"][ii])
    q["errors"][ii, col] = residuals(shot.f, a, cam, init=a["s"])["err"]
    q["anchor_err"][ii, col] = replay.guard.project(shot, cam, a)
    require(all(np.isfinite(q[k][ii, col]).all() for k in ("errors", "anchor_err")), "control projection")


def segment_pixels(shot, dest, data, cameras, groups, common, tables):
    """Check stripe centres over the whole measured span, away from the points being reassigned."""
    is_line = data["action"] == "replace"
    codes = np.unique(data["trace"][is_line, :, 0].astype(int))
    if not is_line.any():
        return
    with np.load(dest/"profiles.npz") as f:
        keep = np.isin(data["codes"], codes[codes >= 0])
        x = {k:f[k][keep] for k in ("uv", "frame", "path", "station", "strong")}
    # Exclude the neighbourhood of every accepted proposal, including its traced locations.
    ix = data["trace"][is_line, :, 1].astype(int)
    ix = ix[ix >= 0]
    with np.load(dest/"profiles.npz") as f:
        target = np.c_[f["frame"][ix]*1.e4, f["uv"][ix]]
    far = cKDTree(target).query(np.c_[x["frame"]*1.e4, x["uv"]])[0] >= 36.
    ii = np.flatnonzero(far)
    if not len(ii):
        return
    a = {k:v[ii] for k, v in x.items()}
    a.update(row=ii, keep=np.ones(len(ii), bool), fixed=np.zeros(len(ii), bool), radius=np.full(len(ii), np.inf))
    err = np.stack([residuals(shot.f, a, c, init=a["station"])["err"] for c in cameras], 1)
    require(np.isfinite(err).all(), "lost stripe centres")
    groups["remote"].append(err)
    path = a["path"]
    for p in np.unique(path):
        for i in np.unique(a["frame"][path == p]):
            take = (path == p) & (a["frame"] == i)
            tables["spans"].append(dict(**common, pts=int(shot.c.pts[i]), pid=int(p), label=shot.names[p],
                samples=int(take.sum()), strong=int(a["strong"][take].sum()),
                **{name:finite(np.median(abs(err[take, j]))) for j, name in enumerate(ARMS)}))


def collect(groups, e, m, q, r, old, a, b, u, before, labels):
    """Keep soft and protected rows in the scoring population."""
    moved = u["action"] != before["action"]
    ids = u["index"][moved]
    support = m["kind"] == 1
    unchanged = support.copy()
    unchanged[ids] = False
    times = np.unique(e["frame"][ids])
    at = np.isin(e["frame"], times)
    board = np.array([v[2] == "board" for v in labels])[e["path"]]
    for key, take in (("supported", support), ("fixed", m["kind"] == 2), ("repaired", m["kind"] >= 3),
                      ("unchanged_at_change", unchanged & at), ("near_board", support & board & e["near"]),
                      ("far_board", support & board & ~e["near"]), ("ice_at_change", unchanged & at & ~board)):
        groups[key].append(q["errors"][take])
    ii = u["index"][moved & (u["action"] == "replace")]
    groups["new_binding"].append(q["anchor_err"][ii])
    groups["original_binding"].append(np.c_[r["anchor_err"][ii, 0], old["anchor_err"][ii, 3:5],
                                             r["anchor_err"][ii, 3:5]])
    groups["new_soft"].append(q["anchor_err"][u["index"][moved & (u["action"] == "soft")]])
    for k, g in (("track", a), ("border", b)):
        groups[k].append(q[k])
        groups[k+"_at_change"].append(q[k][np.isin(g["frame"], times)])
    for k in ("flow", "relative", "speed", "midpoint"):
        groups[k].append(q[k][:-1] if k in ("speed", "midpoint") else q[k])


def statistics(groups):
    output = {}
    for key, values in groups.items():
        z = np.vstack(values)
        a = abs(z[np.isfinite(z).all(1)])
        result = dict(rows=len(z), missing=len(z)-len(a))
        if len(a):
            for j, name in enumerate(ARMS):
                stats = np.percentile(a[:, j], [50, 95, 99, 100])
                v = dict(zip(("p50", "p95", "p99", "max"), map(finite, stats)))
                v.update(mean=round(float(a[:, j].mean()), 7))
                if j >= 3:
                    delta = a[:, j]-a[:, j-2]
                    v.update(better_1=int((delta <= -1.).sum()), worse_1=int((delta >= 1.).sum()),
                             best=finite(delta.min()), worst=finite(delta.max()))
                result[name] = v
        output[key] = result
    return output


def window_result(v, m, q, ii, compare, targets):
    """Account for single severe survivors even when a path drops below the group alarm threshold."""
    t, p, lo, hi = (int(v[k]) for k in ("pts", "pid", "start", "end"))
    stamps = m["pts"]
    start, end = np.searchsorted(stamps, [lo, hi])
    window = (m["frame"] >= start) & (m["frame"] <= end) & (m["kind"] == 1)
    path = window & (m["path"] == p)
    bad = abs(q["anchor_err"][:, 4]) >= 8.
    peak = path & (m["frame"] == np.searchsorted(stamps, t))
    hits = [h for h in compare if h["candidate"] == "limited" and h["start"] <= hi and h["end"] >= lo]
    severe = int(bad[ii].sum())
    old = int((path & bad).sum())
    other = int((window & np.isin(m["path"], targets) & bad).sum())
    if hits:
        state = "window_alert"
    elif old or severe or other:
        state = "residual"
    else:
        state = "quiet"
    return dict(window_status=state, window_alerts=len(hits),
                path_alerts=sum(h.get("pid") == p for h in hits),
                severe_peak_path=int((peak & bad).sum()), remaining_peak_path=int(peak.sum()),
                severe_episode_rows=severe, severe_original_path=old, severe_destinations=other,
                max_episode_px=finite(np.max(abs(q["anchor_err"][ii, 4]))))


def local_tables(common, w, d, u, old, r, q, z, records, compare, hits, tables, m):
    rows, at = z["rows"], z["peak"]
    alarms = {(h["candidate"], h["pid"], h["pts"]) for h in compare if h["rule"] == "absolute"}
    raw = {(h["pid"], h["pts"]) for h in hits if h["rule"] == "absolute"}
    for j, v in enumerate(records):
        take = (z["episode"] == j) & at
        actions = z["action"][take]
        ii = u["index"][rows[take]]
        selection = z["episode"] == j
        all_rows = u["index"][rows[selection]]
        targets = np.unique(u["target"][rows[selection & (z["action"] == "replace")]])
        state = window_result(v, m, q, all_rows, compare, targets)
        p, t = int(v["pid"]), int(v["pts"])
        def med(x):
            return finite(np.median(abs(x[ii, 4])))
        tables["peaks"].append(dict(**common, time=v["time"], pts=t, pid=p, label=v["label"],
             start=int(v["start"]), end=int(v["end"]), exposures=int(v["exposures"]),
             source_rows=v["source_rows"], severe=len(ii), stable=int(z["stable"][take].sum()),
             replace=int((actions == "replace").sum()), soft=int((actions == "soft").sum()),
             keep=int((actions == "keep").sum()), reasons=" ".join(sorted(set(z["reason"][take]))),
             old_labels_old_camera=med(old["anchor_err"]), old_labels_new_camera=med(r["anchor_err"]),
             new_labels_old_camera=finite(np.median(abs(q["anchor_err"][ii, 2]))),
             new_labels_new_camera=med(q["anchor_err"]), original_alert=int((p, t) in raw),
             identity_alert=int(("guarded", p, t) in alarms), segments_alert=int(("limited", p, t) in alarms), **state))
    for j, k in enumerate(rows):
        i = d["index"][k]
        length, residual, tint, advantage = z["stats"][j]
        tables["rows"].append(dict(**common, pts=int(d["pts"][k]), time=source_time(d["pts"][k], w["tb"]),
             row=int(d["row"][k]), peak=int(at[j]), episode=int(z["episode"][j]), pid=int(d["path"][k]),
             family=d["family"][k], rival=int(d["rival"][k]), target=int(u["target"][k]),
             action=z["action"][j], reason=z["reason"][j], decision=z["decision"][j], prior_or_current=u["action"][k],
             locked=int(u["locked"][k]), scale=finite(u["scale"][k]), temporal=int(u["temporal"][k]),
             stable=int(z["stable"][j]), hits=int((z["trace"][j, :, 0] >= 0).sum()), span=finite(length),
             ordered=int(z["ordered"][j]), normal_error=finite(residual), tangent_gain=finite(advantage),
             tint=finite(tint), junction=finite(z["junction_distance"][j]), duplicate=finite(z["duplicate_distance"][j]),
             u=finite(u["uv"][k, 0]), v=finite(u["uv"][k, 1]), old_u=finite(d["original"][k, 0]),
             old_v=finite(d["original"][k, 1]), before=finite(old["anchor_err"][i, 4]),
             after_original=finite(r["anchor_err"][i, 4]),
             **{name:finite(q["anchor_err"][i, col]) for col, name in enumerate(ARMS)}))
    for row in z["intersections"]:
        if row[8] < 2:
            continue
        tables["crossings"].append(dict(**common, pts=int(r["pts"][int(row[0])]), p=int(row[1]), q=int(row[2]),
            model_x=finite(row[4]), model_y=finite(row[5]), measured_x=finite(row[6]), measured_y=finite(row[7]),
            distance=finite(np.linalg.norm(row[4:6]-row[6:8])), accepted=int(row[8] == 2),
            order=int(row[9]), method="direct" if row[10] == 1 else "four_arms"))


def evaluate(task, ref, tables, groups, manifest):
    item, dest, _, records = task
    job, src, key, _, back = item
    w, original_dir, _, rev, *_ = job[0][0]
    common = dict(programme=w["programme"], shot=w["shot"])
    tag = key["tag"]
    faces = read(src/"replay.json")["arms"]
    old = load_file(src/"replay.npz")
    before = load_file(src/"change.npz")
    r, u = old, before
    names = []
    active = False
    z = None
    if records:
        z = load_file(dest/"links.npz")
        active = bool((z["action"] != "keep").any())
        names = ["profiles", "links", "change"]
    if active:
        names.extend(["free", "limited", "replay"])
        require(valid(dest, "replay", replay.replay_key(dest, ["free", "limited"])), "stale replay")
        u, r = load_file(dest/"change.npz"), load_file(dest/"replay.npz")
    hashes = {k:read(dest/(k+".json"))["sha256"] for k in names}
    labels, e = read(original_dir/"paths.json"), load_file(rev/"evaluation.npz")
    pts, n = r["pts"], len(r["pts"])
    require(np.array_equal(pts, e["pts"]) and np.array_equal(old["pts"], pts)
            and np.array_equal(old["row"], r["row"]) and np.array_equal(e["row"], r["row"])
            and np.array_equal(u["row"], before["row"]) and (u["scale"] > 0).all()
            and np.array_equal(r["faces"][:, 0], old["faces"][:, 0]), "changed population "+tag)
    a = replay.guard.tracks(load_file(job[0][1]/"tracks.npz"))
    b = replay.guard.tracks(load_file(job[1]/"border.npz"))
    m, revised = prior.observations(e, u, r)
    control = prior.observations(e, before, old)[1] if active else revised
    q = aligned(control, revised)
    moved = u["action"] != before["action"]
    require(not ((before["locked"] | (before["action"] != "keep")) & moved).any(), "protected change")
    if active:
        shot, original_rows = read_shot(job[0])
        overlay(shot, original_rows, u)
        ii = u["index"][moved & (u["action"] == "replace")]
        cams = replay.cameras(job, src, shot, faces)[3:5]
        for j, c in enumerate(cams, 1):
            patch_control(shot, original_rows, ii, c, q, j)
        trials = replay.cameras(job, dest, shot, ["free", "limited"])[3:5]
        segment_pixels(shot, dest, z, [shot.c, *cams, *trials], groups, common, tables)
        del shot, original_rows
    collect(groups, e, m, q, r, old, a, b, u, before, labels)
    hits = list(prior.legacy(w, labels, e, a, b, r, job, back))
    compare = list(prior.paired(w, labels, m, a, b, q, [(2, None), (4, None), (4, 0), (4, 2), (3, 1)]))
    for v in compare:
        tables["matched_alerts"].append(dict(common, **v) | {k:RENAME.get(v[k], v[k]) for k in ("candidate", "against")})
    tables["original_alerts"].extend(dict(**common, **h) for h in hits)
    if records:
        local_tables(common, w, load_file(src/"materials.npz"), u, old, r, q, z, records, compare, hits, tables, m)
    quiet = m["kind"] == 0
    drift = abs(r["errors"][:, 4])-abs(old["errors"][:, 4])
    for j in np.flatnonzero(quiet & (abs(drift) >= 1.)):
        tables["unconfirmed"].append(dict(**common, pts=int(pts[e["frame"][j]]), row=int(e["row"][j]),
            path=labels[e["path"][j]][0], old=finite(old["errors"][j, 4]), new=finite(r["errors"][j, 4]),
            old_anchor=finite(old["anchor_err"][j, 4]), new_anchor=finite(r["anchor_err"][j, 4])))
    review = list(windows(pts, hits))
    flags = np.zeros(n, bool)
    for v in review:
        tables["queue"].append(dict(**common, time=source_time(v["pts"], w["tb"]), **v))
        flags[(pts >= v["start"]) & (pts <= v["end"])] = True
    def count(x):
        return np.bincount(x, minlength=n)
    clean = (m["kind"] == 1) | (m["kind"] == 5)
    clean[u["index"][u["disputed"] & (u["action"] != "replace")]] = False
    horizontal = count(m["frame"][clean & (abs(m["normal"][:, 0]) >= .85)])+count(a["frame"])+count(b["frame"])
    invalid = r["invalid"][..., 4].sum(axis=1)
    require(np.isfinite(q["midpoint"][:-1]).all(), "missing between-exposure checks")
    rules = sorted({h["rule"] for h in hits+compare if h["candidate"] == "limited"})
    if invalid.any():
        rules.append("invalid")
    missing = int((~np.isfinite(q["speed"][:-1, 4])).sum())
    state = "blocked" if rules else "incomplete" if missing or not horizontal.all() else "screened"
    mask = m["kind"] == 1
    medians = {name:grouped(m["frame"][mask], abs(q["errors"][mask, j]), n)[0] for j, name in enumerate(ARMS)}
    change = count(u["frame"][moved])
    for i, t in enumerate(pts):
        tables["frames"].append(dict(**common, pts=int(t), time=source_time(t, w["tb"]),
            changed=int(change[i]), alarm=int(flags[i]), clean_x=int(horizontal[i]), invalid=int(invalid[i]),
            speed=finite(q["speed"][i, 4]), midpoint=finite(q["midpoint"][i, 4]),
            **{k:finite(v[i]) for k, v in medians.items()}))
    camera = dest/"limited.npz" if active else Path(ref["limited"])
    require(digest(camera) == (hashes["limited"] if active else ref["limited_sha256"]), "wrong camera")
    with np.load(camera) as f:
        result = dict(initial=float(f["initial"]), final=float(f["final"]), stop=str(f["reason"]))
    cross = z["intersections"] if records else np.empty((0, 11))
    sp = z["spacing"] if records else np.empty((0, 8))
    tables["shots"].append(dict(**common, frames=n, intermediate=n-1, rows=len(e["row"]), edges=len(a["row"]),
        border=len(b["row"]), tips=read(job[1]/"guarded.json")["tips"], windows=len(review), alarm_frames=int(flags.sum()),
        peaks=len(records), samples=int(z["sampled"].sum()) if records else 0, live=int(z["live"]) if records else 0,
        segments=len(z["segments"]) if records else 0, junctions=len(cross), spacing=len(sp),
        spaced=int(((sp[:, 6] <= 8.) & (sp[:, 7] == 0)).sum()), changed_frames=int((change > 0).sum()),
        replace=int((moved & (u["action"] == "replace")).sum()), soft=int((moved & (u["action"] == "soft")).sum()),
        missing_motion=missing, missing_x=int((horizontal == 0).sum()), invalid=int(invalid.sum()),
        rise=finite(r["rise"][0]), refit=int(active), previous=ref["state"], state=state, flags=" ".join(rules), **result))
    manifest[tag] = dict(hashes=hashes, keep_camera=w["camera_sha256"], field=w["field"], source=w["source_sha256"],
        tb=w["tb"], pts=[int(pts[0]), int(pts[-1])], limited=str(camera), limited_sha256=digest(camera),
        reused=not active, state=state)


def summarize(tables, groups):
    shots, peaks, rows = (tables[k] for k in ("shots", "peaks", "rows"))
    totals = {k:sum(v[k] for v in shots) for k in ("frames", "intermediate", "rows", "edges", "border", "tips",
        "samples", "live", "segments", "junctions", "spacing", "spaced", "changed_frames", "replace", "soft",
        "missing_motion", "missing_x", "invalid", "windows", "alarm_frames", "refit")}
    matched, cross = tables["matched_alerts"], tables["crossings"]
    twins = {(v["programme"], v["shot"], v["pts"]) for v in cross if v["order"] > 0}
    return dict(**totals, shots=len(shots), states=Counter(v["state"] for v in shots),
        max_rise=max(v["rise"] for v in shots), exercised=len(rows), decisions=Counter(v["reason"] for v in rows),
        stable=sum(v["stable"] for v in rows), crossings=sum(v["accepted"] for v in cross),
        windows_by_status=Counter(v["window_status"] for v in peaks),
        survivors=sum(v["severe_peak_path"] > 0 and not v["segments_alert"] for v in peaks),
        distant=sum(1-v["accepted"] for v in cross), order_frames=len(twins), reversed=sum(v["order"] < 0 for v in cross),
        matched_regressions=Counter(h["rule"] for h in matched if h["against"] == "identity"),
        free_regressions=Counter(h["rule"] for h in matched if h["against"] == "identity_free"),
        peak_status=dict(targeted=len(peaks), any_replace=sum(v["replace"] > 0 for v in peaks),
           only_soft=sum(v["soft"] > 0 and not v["replace"] for v in peaks),
           untouched=sum(not v["replace"] and not v["soft"] for v in peaks),
           complete=sum(not v["keep"] for v in peaks), **{k:sum(v[k] for v in peaks) for k in
           ("exposures", "severe", "stable", "replace", "soft", "keep", "original_alert", "identity_alert", "segments_alert")}),
        metrics=statistics(groups))


def report(tasks, out):
    src = tasks[0][0][1].parents[1]
    refs = read(src/"manifest.json")["shots"]
    tables = {k:[] for k in ("shots", "frames", "rows", "peaks", "crossings", "spans", "queue", "original_alerts",
                              "matched_alerts", "unconfirmed")}
    groups, manifest = defaultdict(list), {}
    for i, task in enumerate(tasks):
        evaluate(task, refs[task[0][2]["tag"]], tables, groups, manifest)
        if (i+1) % 10 == 0:
            print("compared", i+1, flush=True)
    stats = summarize(tables, groups)
    def alarm_keys(rows, candidate):
        return {(v["programme"], v["shot"], int(v["pts"]), int(v["pid"]), v["evidence"])
                for v in rows if v["candidate"] == candidate and v["rule"] == "absolute"}
    old = alarm_keys(prior.read_rows(src/"matched_alerts.csv"), "limited")
    new = alarm_keys(tables["matched_alerts"], "segments")
    same = alarm_keys(tables["matched_alerts"], "identity")
    stats["absolute"] = dict(previous=len(old), now=len(new), added=len(new-old), dropped=len(old-new),
                             changed_by_camera=len(new ^ same))
    current = {(v["programme"], v["shot"], v["pts"], v["pid"]):v for v in tables["peaks"]}
    tables["followup"] = []
    for v in prior.read_rows(src/"followup.csv"):
        peak = current.get((v["programme"], v["shot"], int(v["pts"]), int(v["pid"])))
        tag = peak["window_status"] if peak else "awaiting_profiles"
        tables["followup"].append(dict(v, status=tag, replacements=peak["replace"] if peak else 0,
                                       soft=peak["soft"] if peak else 0))
    before = read(src/"summary.json")
    require(all(stats[k] == before[k] for k in ("shots", "rows", "frames", "intermediate", "edges", "border", "tips")),
            "incomplete replay")
    require(len(tables["peaks"]) == sum(len(t[3]) for t in tasks), "incomplete peak list")
    for name, rows in tables.items():
        csv_file(out/(name+".csv"), rows)
    save_json(out/"summary.json", stats)
    publish(tasks, out, tables, stats, manifest)
    print("compared", stats["states"], stats["peak_status"], flush=True)


def illustration(shot, camera, w, a, d, z, event):
    """Plain native crops, then two registered grid diagnostics on the identical crop."""
    sel = (z["episode"] == event) & z["peak"]
    rows = z["rows"][sel]
    i = int(d["frame"][rows[0]])
    target = d["uv"][rows]
    wh = np.clip(np.ceil(np.ptp(target, axis=0)+[570, 180]), [1024, 170], [1920, 1080]).astype(int)
    centre = .5*(target.min(0)+target.max(0))
    xy = np.clip(np.rint(centre-.5*wh).astype(int), 0, [1920, 1080]-wh)
    x, y = xy
    def raw(j):
        return original(w, int(shot.c.pts[j]))[y:y+wh[1], x:x+wh[0]]
    def caption(title, crop):
        label = np.full((26, wh[0], 3), (40, 32, 27), np.uint8)
        cv2.putText(label, title, (11, 18), cv2.FONT_HERSHEY_SIMPLEX, .49, (230, 236, 238), 1, cv2.LINE_AA)
        return np.vstack([label, crop])
    strips, times = [], []
    for j in (i-2, i, i+2):
        if 0 <= j < len(shot.c.pts):
            crop = raw(j)
            times.append(int(shot.c.pts[j]))
            strips.append(caption(f"{w['programme']}   {w['shot']}    PTS {times[-1]}     {j-i:+}    source", crop))
            if i == j:
                focus = crop
    base = np.clip((focus.astype(np.float32)-np.median(focus))*5.+162., 0., 255.).astype(np.uint8)
    measured = base.copy()
    colour = dict(soft=(0, 175, 255), replace=(52, 255, 75), keep=(255, 120, 0))
    codes = z["trace"][sel, HALO, 0].astype(int)
    if (codes >= 0).any():
        line = np.isin(z["codes"], codes[codes >= 0])
        for p in a["uv"][line]:
            cv2.circle(measured, tuple(np.rint(p-xy).astype(int)), 2, (255, 255, 0), -1)
    for p, act in zip(target, z["action"][sel]):
        pos = tuple(np.rint(p-xy).astype(int))
        cv2.circle(measured, pos, 8, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.circle(measured, pos, 8, colour[act], 2, cv2.LINE_AA)
    strips.append(caption("Contrast x5    cyan = read centres    green = rebind    orange = lower weight    blue = keep",
                          measured))
    for label, cam in zip(("Previous camera", "Trial camera"), camera):
        view = base.copy()
        for p in [int(d["path"][rows[0]]), *np.unique(d["rival"][rows[z["action"][sel] == "replace"]])]:
            t = np.linspace(0., 1., 4097)
            q = cam.project(shot.native, np.full(len(t), i), shot.f.exact(shot.f.keys[p], t))
            uv = q["uv"]-xy
            ids = np.flatnonzero((q["status"] == 0) & (uv >= 0.).all(1) & (uv < wh).all(1))
            col = (180, 45, 235) if p == d["path"][rows[0]] else (35, 210, 24)
            for part in np.split(ids, np.flatnonzero(np.diff(ids) > 1)+1):
                if len(part) > 1:
                    cv2.polylines(view, [np.rint(uv[part]).astype(np.int32)], False, col, 1, cv2.LINE_AA)
        for p in target:
            cv2.drawMarker(view, tuple(np.rint(p-xy).astype(int)), (255, 250, 10), cv2.MARKER_CROSS, 9, 1)
        strips.append(caption(label+"    magenta = original path    green = newly assigned stripe    cyan = reread", view))
    return np.vstack(strips), times, x, y


def gallery(tasks, out, manifest):
    from .ptz_quality_replay import trial
    folder = out/"evidence"
    folder.mkdir(exist_ok=True)
    result = []
    for item, dest, _, records in tasks:
        if not records:
            continue
        job, src, key, *_ = item
        w = job[0][0][0]
        shot, _ = read_shot(job[0])
        meta = manifest[key["tag"]]
        old = replay.cameras(job, src, shot, read(src/"replay.json")["arms"])[4]
        pair = (old, trial(shot.c, Path(meta["limited"])))
        z = load_file(dest/"links.npz")
        d = load_file(src/"materials.npz")
        with np.load(dest/"profiles.npz") as f:
            a = dict(uv=f["uv"]) if "uv" in f else {}
        for j, row in enumerate(records):
            image, times, x, y = illustration(shot, pair, w, a, d, z, j)
            name = f"evidence/{len(result)+1:03d}_{int(row['pts'])}.png"
            ok, enc = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 4])
            require(ok, "image encoding")
            enc.tofile(out/name)
            result.append(dict(programme=w["programme"], shot=w["shot"], pts=int(row["pts"]), pid=int(row["pid"]),
                               native_pts=" ".join(map(str, times)), x=int(x), y=int(y), image=name))
    return result


def page(out, tables, s, examples):
    status = dict(window_alert="区间仍报警", residual="仍有大偏差", quiet="未见两类问题")
    peak, metrics = s["peak_status"], s["metrics"]
    body = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>冰面材料复读与 PTZ 对照</title>
<style>
body{margin:0;background:#f5f6f4;color:#172e3b;font:16px/1.58 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1110px;margin:auto;padding:2rem 3%} h1,h2{letter-spacing:-.03em;margin:.7em 0 .25em}
p{max-width:72em}a{color:#00675f}nav a{margin-right:1em;white-space:nowrap}
summary{cursor:pointer;padding:12px 8px;font-variant-numeric:tabular-nums}
summary:hover{background:#e1efe9}details{border-bottom:1px solid #cbd5d5}details[open]{background:white;padding:0 1% 1%}
img{display:block;width:100%;max-width:100%;height:auto}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{text-align:right;padding:.4em .65em;border-bottom:1px solid #ced8db}td:first-child,th:first-child{text-align:left}
small{color:#496271}strong{color:#8b3c18}.table{overflow-x:auto}select,input{padding:.55em;font:inherit;max-width:95%}
</style><main><small>共同场地 · 时变 PTZ ／ 原片复读</small><h1>冰线身份与相机变化分开看</h1>"""]
    body.append(f"<p>在 {peak['targeted']} 个旧峰值中，{peak['any_replace']} 个有直线改绑，"
                f"{peak['only_soft']} 个仅降权，{peak['untouched']} 个未处理。"
                f"核对整个区间后，<strong>{s['windows_by_status'].get('window_alert', 0)} 个仍有报警</strong>，"
                f"{s['windows_by_status'].get('residual', 0)} 个虽未触发组报警，仍有至少一行偏差达到 8 px。</p>")
    body.append("<nav>"+" ".join(f'<a href="{file}.csv">{label}</a>' for file, label in
        (("rows", "逐点记录"), ("peaks", "峰值和区间"), ("followup", "剩余线索"), ("spans", "远段复测"),
         ("crossings", "交点"), ("shots", "整镜结果"), ("frames", "逐曝光"), ("matched_alerts", "同口径报警")))+"</nav>")
    body.append('<h2>误差对照</h2><div class="table"><table><tr><th>观测</th><th>点数</th><th>登记中位</th>'
                '<th>上版中位</th><th>本次中位</th><th>上版 P95</th><th>本次 P95</th></tr>')
    for k, label in (("original_binding", "改绑点沿用旧材料"), ("new_binding", "改绑点用新材料"),
                     ("new_soft", "本次降权点"), ("remote", "同线远处实测中心"),
                     ("unchanged_at_change", "同曝光其余支持点"), ("supported", "全体支持点")):
        a = metrics.get(k, {})
        if not a.get("rows"):
            continue
        body.append(f"<tr><td>{label}</td><td>{a['rows']:,}</td>"+"".join(f'<td>{a[name][p]:.3f}</td>'
            for p, names in (("p50", ("registered", "identity", "segments")), ("p95", ("identity", "segments")))
            for name in names)+"</tr>")
    body.append("</table></div><p>单位为像素。各列在同一行上使用相同读数。前两行用的是同一批点，"
                "只改变所属材料及对应读边。降权点保留原位置和正权重。旧版和本次均展示受约束相机。</p>")
    body.append(f"<p>覆盖 {s['shots']} 个镜头，重拟合 {s['refit']} 个。按原口径有 {s['windows']} 个报警区间。"
                f"按共同修订读点比较，两版相机的绝对报警集合相差 {s['absolute']['changed_by_camera']} 项。"
                f"直接核对到 {s['crossings']} 个交点，能比较交点次序的只有 {s['order_frames']} 次曝光。</p>")
    body.append("""<h2>峰值原画</h2><p>依次看相隔两次曝光的原片裁切、增强对比后的读点、上版相机和本次相机的投影。
青色小点为实测中心。绿圈改绑，橙圈降权，蓝圈保留。末两行的紫线为旧材料，绿线为新材料。
“未见两类问题”仅表示该区间无共同口径报警，且检查的原路径、改绑目标和原严重行中未发现 8 px 偏差。</p>
<input id="search" placeholder="筛选节目、镜头或 PTS" type="search">
<select id="state"><option value="">全部状态</option>""")
    for k, label in status.items():
        body.append(f'<option value="{k}">{label}</option>')
    body.append("</select> <span id='count'></span>")
    for v, ex in zip(tables["peaks"], examples, strict=True):
        require(all(v[k] == ex[k] for k in ("programme", "shot", "pts", "pid")), "gallery order")
        title = escape(f"{v['programme']} / {v['shot']}　{v['time']}　PTS {v['pts']}　{v['label']}")
        tag = v["window_status"]
        link = ex["image"]
        body.append(f'<details data-state="{tag}"><summary>{title}　<b>{status[tag]}</b>　'
                    f'改绑 {v["replace"]} · 降权 {v["soft"]} · 保留 {v["keep"]}</summary>'
                    f'<p>原峰值旧路径还有 {v["severe_peak_path"]} 个大偏差点。整个区间原严重行的最大残差为 '
                    f'{v["max_episode_px"]:.2f} px。<a href="{link}">按原尺寸看图</a></p>'
                    f'<img loading="lazy" src="{link}" alt="{title}"></details>')
    body.append("""</main><script>
const search=document.querySelector('#search'), state=document.querySelector('#state')
function update(){
  let n=0
  for (const el of document.querySelectorAll('details')){
    el.hidden=!(el.querySelector('summary').textContent.toLowerCase().includes(search.value.toLowerCase().trim()) &&
      (!state.value || el.dataset.state===state.value))
    if(!el.hidden)n++
  }
  document.querySelector('#count').textContent=n+' 项'
}
search.oninput=state.onchange=update
update()
</script></html>""")
    (out/"index.html").write_text("\n".join(body), encoding="utf-8")


def publish(tasks, out, tables, stats, manifest):
    examples = gallery(tasks, out, manifest)
    csv_file(out/"examples.csv", examples)
    page(out, tables, stats, examples)
    files = ["index.html", "examples.csv", "summary.json", *(k+".csv" for k in tables), *(v["image"] for v in examples)]
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), shots=manifest,
              report_code=digest(Path(__file__)), reports={k:digest(out/k) for k in files}))
