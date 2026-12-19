"""Native exposure and common-population comparisons for historical reader conflicts."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np

from ..session.ptz_arc_review import control
from ..session.ptz_direction import extend, read_shot
from ..session.ptz_identity import overlay
from ..session.ptz_limits import Limits, velocity_bounds
from . import ptz_identity_page as prior, ptz_identity_report as replay, ptz_segment_report as base
from .ptz_audit import save_json
from .ptz_guard_page import windows
from .ptz_inputs import digest, read, require
from .ptz_pixels import model_samples
from .ptz_profiles import valid
from .ptz_quality_replay import trial
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, grouped, source_time

ARMS = ("registered", "previous_free", "previous", "trial_free", "trial")
NAMES = dict(zip(replay.ARMS, ARMS))


def raw_errors(uv, measured, normal, errors):
    """Return to exactly the historical pixel before comparing two material identities."""
    return errors+np.sum((uv-measured)*normal, axis=1)[:, None]


def counters(hits):
    return {(h["pid"], h["pts"]) for h in hits if h["rule"] == "absolute"}


def evidence(common, w, e, before, u, old, r, q, z, directory, hits, compare, unique, tables, groups):
    ids, frame = z["ids"], z["frame"]
    ix = before["index"][ids]
    updated = z["action"] == "replace"
    duplicated = z["repeated"]
    with np.load(directory/"profiles.npz") as f:
        src = {k:f[k] for k in ("origin_row", "source_packet", "source_row", "family", "admission_reason")}
    original_error = np.c_[r["anchor_err"][ix, 0], old["anchor_err"][ix, 3:5], r["anchor_err"][ix, 3:5]]
    prior_uv = before["original"][ids]
    raw = raw_errors(prior_uv, e["uv"][ix], e["normal"][ix], original_error)
    current = raw.copy()
    current[updated] = q["anchor_err"][ix[updated]]
    require(np.array_equal(z["row"], before["row"][ids]) and np.array_equal(z["pts"], e["pts"][frame])
            and np.array_equal(updated, u["action"][ids] == "replace")
            and np.array_equal(u["uv"][ids], prior_uv), "lost raw observation")
    for key, sel in (("all", np.ones(len(ids), bool)), ("changed", updated), ("kept", ~updated),
                     ("distinct", updated & ~duplicated), ("correlated", duplicated)):
        groups[key+"_old"].append(raw[sel])
        groups[key+"_new"].append(current[sel])
    for j, k in enumerate(ids):
        row = dict(**common, pts=int(z["pts"][j]), time=source_time(z["pts"][j], w["tb"]),
             row=int(z["row"][j]), origin=int(src["origin_row"][j]), source_packet=int(src["source_packet"][j]),
             source_row=int(src["source_row"][j]), admission=src["admission_reason"][j],
             raw_u=float(prior_uv[j, 0]), raw_v=float(prior_uv[j, 1]), historical=src["family"][j],
             old=int(z["pid"][j]), rival=int(z["rival"][j]), target=int(u["target"][k]),
             previous_reason=before["reason"][k], action=z["action"][j], reason=z["verdict"][j],
             historical_lock=int(before["locked"][k]), manual_record=int(z["manual"][j]),
             auto_origin=int(z["lineage"][j]), bounded=int(z["bounded"][j]), multiplier=finite(u["scale"][k]),
             duplicate=int(duplicated[j]), duplicate_px=finite(z["duplicate_distance"][j]),
             trace=int((z["trace"][j, :, 0] >= 0).sum()), stable=int(z["stable"][j]),
             arc_pixels=int(z["arc"][frame[j], 0]), arc_frames=int(z["arc_count"][j]),
             arc_shape=int(z["arc_confirmed"][j]), arc_local=int(z["local_arc"][j]),
             closest_arc_read=finite(z["nearest_measured"][j, 0]), nearest_station=finite(z["old_station"][j]),
             circle_registered=finite(z["circle_gap"][j, 0]), circle_previous=finite(z["circle_gap"][j, 1]),
             old_nearest=finite(z["original_gap"][j, 1]), rival_nearest=finite(z["alternative_gap"][j, 1]),
             centre_check=finite(z["raw_shift"][j]), extrapolation=finite(z["remote"][j, 0]),
             arms=int(z["both"][j]), min_arm=finite(z["remote"][j, 4]), ordered=int(z["ordered"][j]),
             colour=int(z["hue"][j]), junction=finite(z["junction_distance"][j]),
             **{"old_"+k:finite(v) for k, v in zip(ARMS, raw[j])},
             **{"new_"+k:finite(v) for k, v in zip(ARMS, current[j])})
        tables["rows"].append(row)
    fixed = counters(hits)
    on_previous = counters(h for h in compare if h["candidate"] == "guarded")
    on_trial = counters(h for h in compare if h["candidate"] == "limited")
    dedup = counters(unique)
    for i in np.unique(frame):
        t = int(e["pts"][i])
        sel = frame == i
        paths = set(z["pid"][sel])
        relevant = paths | set(z["rival"][sel])
        other = sum(pt == t for pid, pt in on_trial if pid not in relevant)
        def alarm(values, targets):
            return int(any((p, t) in values for p in targets))
        tables["targets"].append(dict(**common, pts=t, time=source_time(t, w["tb"]), rows=int(sel.sum()),
             changed=int(updated[sel].sum()), correlated=int(duplicated[sel].sum()),
             arc_shape=int(z["arc_confirmed"][sel].any()), old_path_alarm=alarm(fixed, paths),
             prior_with_relabels=alarm(on_previous, relevant), trial_with_relabels=alarm(on_trial, relevant),
             unique_alarm=alarm(dedup, relevant), unrelated_alerts=other, severe_rows=int((abs(current[sel, 4]) >= 8).sum()),
             max_after=finite(np.max(abs(current[sel, 4]))), median_before=finite(np.median(abs(raw[sel, 2]))),
             median_after=finite(np.median(abs(current[sel, 4])))))
    for i in np.flatnonzero(z["sampled"]):
        count, span, bend, gain, rms = z["arc"][i]
        tables["curve"].append(dict(**common, pts=int(e["pts"][i]), nominated=int(i in frame),
            centres=int(count), span=finite(span), bend=finite(bend), ratio=finite(gain), rms=finite(rms),
            resolved=int(z["arc_clear"][i])))


def verify(shot, e, u, camera, tracks, border):
    """Reassemble all evidence, check actual nonlinear limits with native row times."""
    n = len(shot.idx)
    require(shot.n == n and (u["scale"] > 0).all(), "row count")
    extend(shot, tracks)
    extend(shot, border)
    require((shot.weight > 0).all(), "zero weight")
    cam = trial(shot.c, camera)
    require(all(np.array_equal(getattr(shot.c, k), getattr(cam, k)) for k in ("rig", "pts", "time")), "clock or rig")
    model = model_samples(cam, shot.f)
    require(not model["invalid"].any() and np.isfinite(model["midpoint_px"][:-1]).all(), "invalid PTZ")
    guard = Limits(shot, e)
    rise = np.max(guard.excess(cam), initial=0.)
    mat, _ = velocity_bounds(shot)
    with np.load(camera) as f:
        step = np.max(abs(mat@f["delta"]), initial=0.)
        require(len(guard.ids) == int(f["protected"]) and f["final"] <= f["initial"]+1.e-6, "inconsistent fit")
        info = dict(stop=str(f["reason"]), initial=float(f["initial"]), final=float(f["final"]))
    require(rise <= 3.0001 and step <= .40001, "PTZ bounds")
    return dict(min_weight=float(shot.weight.min()), protected=len(guard.ids), max_rise=float(rise),
                max_step=float(step), tips=len(shot.tips), **info)


def evaluate(task, dest, tables, groups, manifest):
    previous, _, key, *_ = task
    item = previous[0]
    job, _, _, _, back = item
    w, source, *_ = job[0][0]
    tag = key["tag"]
    common = dict(programme=w["programme"], shot=w["shot"])
    src = control(task)
    before, old = (load_file(src/(k+".npz")) for k in ("change", "replay"))
    z = load_file(dest/"links.npz") if (dest/"links.npz").exists() else None
    active = z is not None and bool((z["action"] == "replace").any())
    names = ["profiles", "links", "change"] if z is not None else []
    u, r = before, old
    if active:
        names.extend(["free", "limited", "replay"])
        require(valid(dest, "replay", replay.replay_key(dest, ["free", "limited"])), "unbound trial")
        u, r = (load_file(dest/(k+".npz")) for k in ("change", "replay"))
    camera = dest/"limited.npz" if active else Path(key["previous"]["limited"])
    hashes = {k:read(dest/(k+".json"))["sha256"] for k in names}
    require(digest(camera) == (hashes["limited"] if active else key["previous"]["limited_sha256"]), "camera hash")
    labels = read(source/"paths.json")
    tracks, border = load_file(job[0][1]/"tracks.npz"), load_file(job[1]/"border.npz")
    a, b = replay.guard.tracks(tracks), replay.guard.tracks(border)
    shot, e = read_shot(job[0])
    pts, n = e["pts"], len(e["pts"])
    require(all(np.array_equal(e[k], v[k]) for v in (old, r) for k in ("row", "pts"))
            and np.array_equal(r["faces"][:, 0], old["faces"][:, 0]), "population changed")
    m, revised = prior.observations(e, u, r)
    control_values = prior.observations(e, before, old)[1] if active else revised
    q = base.aligned(control_values, revised)
    moved = u["action"] != before["action"]
    for k in ("locked", "target", "scale", "uv", "station", "reason"):
        require(np.array_equal(before[k][~moved], u[k][~moved]), "unrelated edit "+k)
    work = dict(e, **{k:e[k].copy() for k in ("kind", "path", "normal", "uv")})
    overlay(shot, work, u)
    if active:
        require(np.array_equal(moved, u["automatic_revision"]) and np.array_equal(u["historical_lock"], before["locked"])
                and moved.sum() == (z["action"] == "replace").sum()
                and z["auto"][z["action"] == "replace"].all(), "scope")
        cams = replay.cameras(job, src, shot, read(src/"replay.json")["arms"])[3:5]
        for col, cam in enumerate(cams, 1):
            base.patch_control(shot, work, u["index"][moved], cam, q, col)
        tests = replay.cameras(job, dest, shot, ["free", "limited"])[3:5]
        base.segment_pixels(shot, dest, z, [shot.c, *cams, *tests], groups, common, tables)
    check = verify(shot, work, u, camera, tracks, border)
    base.collect(groups, e, m, q, r, old, a, b, u, before, labels)
    legacy = list(prior.legacy(w, labels, e, a, b, r, job, back))
    compare = list(prior.paired(w, labels, m, a, b, q, [(2, None), (4, None), (4, 0), (4, 2), (3, 1)]))
    tables["legacy_alerts"].extend(dict(common, **v) for v in legacy)
    for v in compare:
        tables["matched_alerts"].append(dict(common, **v) | {k:NAMES.get(v[k], v[k]) for k in ("candidate", "against")})
    repeated = u["index"][u["reason"] == "stripe_duplicate"]
    unique = [v for v in compare if v["candidate"] == "limited" and v["rule"] == "absolute"]
    if len(repeated):
        view = dict(m, kind=m["kind"].copy())
        # Diagnostic only. Never remove a row from the fit or the primary scoring population.
        view["kind"][repeated] = 0
        unique = list(prior.paired(w, labels, view, a, b, q, [(4, None)]))
    tables["distinct_alerts"].extend(dict(common, **h) for h in unique)
    if z is not None:
        evidence(common, w, e, before, u, old, r, q, z, dest, legacy, compare, unique, tables, groups)
    clean = (m["kind"] == 1) | (m["kind"] == 5)
    clean[u["index"][u["disputed"] & (u["action"] != "replace")]] = False
    clean[repeated] = False
    support = m["kind"] == 1
    def count(frame):
        return np.bincount(frame, minlength=n)
    horizontal = count(m["frame"][clean & (abs(m["normal"][:, 0]) >= .85)])+count(a["frame"])+count(b["frame"])
    changes = count(u["frame"][moved])
    missing = int((~np.isfinite(q["speed"][:-1, 4])).sum())
    flags = sorted({v["rule"] for v in legacy+compare+unique if v["candidate"] == "limited"})
    state = "blocked" if flags else "incomplete" if missing or not horizontal.all() else "screened"
    episodes = list(windows(pts, legacy))
    alarm = np.zeros(n, bool)
    for v in episodes:
        alarm[(pts >= v["start"]) & (pts <= v["end"])] = True
        tables["queue"].append(dict(**common, **v))
    med = {name:grouped(m["frame"][support], abs(q["errors"][support, j]), n)[0] for j, name in enumerate(ARMS)}
    for j, t in enumerate(pts):
        tables["frames"].append(dict(**common, pts=int(t), time=source_time(t, w["tb"]), alarm=int(alarm[j]),
            changes=int(changes[j]), horizontal=int(horizontal[j]), speed=finite(q["speed"][j, 4]),
            midpoint=finite(q["midpoint"][j, 4]), invalid=int(r["invalid"][j, :, 4].sum()),
            **{name:finite(v[j]) for name, v in med.items()}))
    # Keep individual drift visible even when it cannot trigger a group rule.
    diff = abs(q["errors"][:, 4])-abs(q["errors"][:, 2])
    for j in np.flatnonzero(abs(diff) >= 1.):
        tables["drift"].append(dict(**common, pts=int(pts[e["frame"][j]]), row=int(e["row"][j]),
            kind=int(m["kind"][j]), label=labels[m["path"][j]][1], delta=finite(diff[j]),
            anchor_delta=finite(abs(q["anchor_err"][j, 4])-abs(q["anchor_err"][j, 2]))))
    tables["shots"].append(dict(**common, frames=n, intermediate=n-1, rows=len(e["row"]), edges=len(a["row"]),
        border=len(b["row"]), windows=len(episodes), alarm_frames=int(alarm.sum()), changed=int(moved.sum()),
        correlated=len(repeated), missing_motion=missing, missing_x=int((horizontal == 0).sum()),
        invalid=int(r["invalid"][..., 4].sum()), refit=int(active), prior=key["previous"]["state"],
        state=state, flags=" ".join(flags), **check))
    manifest[tag] = dict(hashes=hashes, field=w["field"], packet=w["packet_sha256"], source=w["source_sha256"],
        camera=w["camera_sha256"], tb=w["tb"], pts=[int(pts[0]), int(pts[-1])], trial=str(camera),
        trial_sha256=digest(camera), reused=not active, state=state)


def alarm_keys(rows, arm=None):
    return {(v["programme"], v["shot"], int(v["pts"]), int(v["pid"]), v["evidence"]) for v in rows
            if (not arm or v["candidate"] == arm) and v["rule"] == "absolute"}


def summarize(tables, groups, src):
    shots, rows, targets = (tables[k] for k in ("shots", "rows", "targets"))
    keys = {(v["programme"], v["shot"]) for v in shots}
    historic = alarm_keys((v for v in prior.read_rows(src/"matched_alerts.csv")
                           if (v["programme"], v["shot"]) in keys), "segments")
    after = alarm_keys(tables["matched_alerts"], "trial")
    control_events = alarm_keys(tables["matched_alerts"], "previous")
    unique = alarm_keys(tables["distinct_alerts"])
    additions = sorted(after-historic)
    for programme, shot, t, p, source in sorted(historic ^ after):
        tables["alarm_changes"].append(dict(programme=programme, shot=shot, pts=t, pid=p, evidence=source,
                state="added" if (programme, shot, t, p, source) in after else "dropped"))
    for v in targets:
        k = v["programme"], v["shot"], v["pts"]
        v["before_any"] = int(any(x[:3] == k for x in historic))
        v["after_any"] = int(any(x[:3] == k for x in after))
        v["status"] = ("alert" if v["after_any"] or v["unique_alarm"] else
                       "residual" if v["severe_rows"] else "quiet")
    metrics = base.statistics(groups)
    rename = dict(zip(base.ARMS, ARMS))
    metrics = {k:{rename.get(key, key):val for key, val in item.items()} for k, item in metrics.items()}
    totals = {k:sum(v[k] for v in shots) for k in ("frames", "intermediate", "rows", "edges", "border", "tips",
              "windows", "alarm_frames", "invalid", "protected", "changed", "correlated", "refit",
              "missing_motion", "missing_x")}
    return dict(**totals, shots=len(shots), states=Counter(v["state"] for v in shots),
             stops=Counter(v["stop"] for v in shots), min_weight=min(v["min_weight"] for v in shots),
             max_rise=max(v["max_rise"] for v in shots), max_step=max(v["max_step"] for v in shots),
             inputs=len(rows), exposure_count=len(targets), sampled=len(tables["curve"]),
             source=Counter(v["historical"] for v in rows), human=sum(v["manual_record"] for v in rows),
             automatic=sum(v["auto_origin"] for v in rows), reasons=Counter(v["reason"] for v in rows),
             arc_shape=sum(v["arc_shape"] for v in targets), arc_local=sum(v["arc_local"] for v in rows),
             affected=sum(v["changed"] > 0 for v in targets), before_any=sum(v["before_any"] for v in targets),
             target_status=Counter(v["status"] for v in targets),
             remaining_severe=sum(v["severe_rows"] for v in targets),
             absolute=dict(previous=len(historic), relabelled=len(control_events), trial=len(after),
                           dropped=len(historic-after), added=len(additions), changed_by_camera=len(after ^ control_events),
                           distinct=len(unique), distinct_difference=len(after ^ unique)),
             regressions=Counter(v["rule"] for v in tables["matched_alerts"] if v["against"] == "previous"),
             free_regressions=Counter(v["rule"] for v in tables["matched_alerts"] if v["against"] == "previous_free"),
             metrics=metrics)


def cohort(tasks, out, subset):
    src = tasks[0][0][1].parents[1]
    groups, tables, manifest = defaultdict(list), defaultdict(list), {}
    for i, task in enumerate(tasks):
        dest = task[1]/subset
        if subset and not (dest/"links.npz").is_file():
            continue
        evaluate(task, dest, tables, groups, manifest)
        if (i+1) % 10 == 0:
            print("verified", i+1, flush=True)
    if not manifest:
        return {}, {}, {}
    stats = summarize(tables, groups, src)
    if not subset:
        before = read(src/"summary.json")
        require(all(stats[k] == before[k] for k in ("frames", "intermediate", "shots", "rows", "edges",
                                                    "border", "tips", "invalid")), "incomplete replay")
    require(stats["changed"] == sum(v["action"] == "replace" for v in tables["rows"]), "action count")
    folder = out/subset
    folder.mkdir(parents=True, exist_ok=True)
    for k, rows in tables.items():
        csv_file(folder/(k+".csv"), rows)
    save_json(folder/"summary.json", stats)
    return tables, stats, manifest


def report(tasks, out):
    studies, files, images = {}, [], []
    for subset in ("additional", ""):
        tables, stats, manifest = cohort(tasks, out, subset)
        if not stats:
            continue
        folder = out/subset
        examples = gallery(tasks, folder, subset, tables, manifest)
        csv_file(folder/"examples.csv", examples)
        page(folder, examples, stats, bool(subset))
        studies[subset or "primary"] = manifest
        files.extend((folder/k).relative_to(out).as_posix() for k in [
            "summary.json", "index.html", "examples.csv", *(name+".csv" for name in tables)])
        images.extend((folder/v["image"]).relative_to(out).as_posix() for v in examples)
        print(subset or "primary", stats["reasons"], stats["absolute"], flush=True)
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              studies=studies, reports={k:digest(out/k) for k in files+images}))


def pictures(w, clock, wanted):
    """Sequential native decoding, stopping at the shot boundaries for every requested strip."""
    import av
    from fractions import Fraction
    from .ptz_ice_segments import intervals
    with av.open(w["source"]) as stream:
        video = stream.streams.video[0]
        require(video.time_base == Fraction(*w["tb"]), "gallery clock")
        video.thread_type, video.thread_count = "AUTO", 2
        for lo, hi in intervals(wanted):
            stream.seek(int(clock[lo]), stream=video)
            i = lo
            for frame in stream.decode(video):
                if frame.pts < clock[lo]:
                    continue
                require(frame.pts == clock[i], "lost gallery exposure")
                if wanted[i]:
                    yield i, frame.to_ndarray(format="bgr24")
                i += 1
                if i == hi:
                    break
            require(i == hi, "truncated gallery input")


def image_panel(shot, cams, a, z, u, i, crops, origin):
    from .ptz_ice_segments import HALO
    frame = crops[i]
    group = z["frame"] == i
    xy = u["original"][z["ids"][group]]-origin
    y0, x0 = np.rint(xy.mean(0)).astype(int)[::-1]
    band = frame[max(0, y0-35):y0+36, max(0, x0-320):x0+321]
    bg = np.median(band)
    clean = np.clip((frame.astype(np.float32)-bg)*5+154, 0, 255).astype(np.uint8)
    panels = []
    def add(title, view):
        strip = np.full((25, view.shape[1], 3), (45, 33, 26), np.uint8)
        cv2.putText(strip, title, (12, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (244, 245, 244), 1, cv2.LINE_AA)
        panels.extend([strip, view])
    for f in sorted(crops):
        add(f"{shot.w['programme']}  {shot.w['shot']}     {f-i:+}    PTS {int(shot.c.pts[f])}    source", crops[f])
    view = clean.copy()
    ids = np.flatnonzero(a["frame"] == i)
    codes = z["trace"][group, HALO, 0].astype(int)
    marked = np.isin(z["codes"][ids], codes[codes >= 0])
    for subset, color in ((ids[marked], (255, 244, 15)), (ids[z["measured"][ids]], (210, 74, 255))):
        for point in a["uv"][subset]:
            cv2.circle(view, tuple(np.rint(point-origin).astype(int)), 2, color, -1)
    for p, v, repeat in zip(xy, z["action"][group], z["repeated"][group]):
        col = (255, 130, 15) if v == "keep" else (0, 170, 255) if repeat else (48, 243, 58)
        pos = tuple(np.rint(p).astype(int))
        cv2.circle(view, pos, 5, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.circle(view, pos, 5, col, 2, cv2.LINE_AA)
    add("Raw UV    green: rebind    orange: correlated    blue: kept      samples    cyan: stripe    violet: arc", view)
    for title, cam in zip(("Previous PTZ", "Trial PTZ"), cams):
        view = clean.copy()
        for path in np.unique(np.r_[z["pid"][group], z["rival"][group], a["circle"]]):
            xyz = shot.f.exact(shot.f.keys[path], np.linspace(0., 1., 4097))
            pr = cam.project(shot.native, np.full(len(xyz), i), xyz)
            pixels = pr["uv"]-origin
            take = np.flatnonzero((pr["status"] == 0) & (pixels >= 0).all(1)
                                  & (pixels < view.shape[1::-1]).all(1))
            col = (220, 36, 226) if path == a["circle"] else (0, 87, 234) if shot.names[path] in a["red"] else (247, 130, 4)
            for part in np.split(take, np.flatnonzero(np.diff(take) > 1)+1):
                if len(part) > 1:
                    cv2.polylines(view, [np.rint(pixels[part]).astype(np.int32)], False, col, 1, cv2.LINE_AA)
        for p in xy:
            cv2.drawMarker(view, tuple(np.rint(p).astype(int)), (42, 255, 35), cv2.MARKER_CROSS, 7, 1)
        add(title+"    magenta: circle    blue / red: straight carriers    green: historical source pixel", view)
    return np.vstack(panels)


def gallery(tasks, out, subset, tables, manifest):
    folder = out/"evidence"
    folder.mkdir(parents=True, exist_ok=True)
    examples = []
    targets = {(v["programme"], v["shot"], int(v["pts"])):v for v in tables["targets"]}
    for task in tasks:
        prior_task, base_dir, key, *_ = task
        dest = base_dir/subset
        tag = key["tag"]
        if tag not in manifest or not (dest/"links.npz").is_file():
            continue
        job, _, _, policy, _ = prior_task[0]
        shot, _ = read_shot(job[0])
        w = shot.w
        t = shot.c.pts
        v = manifest[tag]
        cams = (trial(shot.c, Path(key["previous"]["limited"])), trial(shot.c, Path(v["trial"])))
        z, u = load_file(dest/"links.npz"), load_file(dest/"change.npz")
        with np.load(dest/"profiles.npz") as f:
            a = {k:f[k] for k in ("frame", "uv", "circle")}
        a["red"] = [name for name, hue in policy["stripes"].items() if hue == "red"]
        needed = defaultdict(list)
        origins, buffers = {}, defaultdict(dict)
        for i in np.unique(z["frame"]):
            xy = u["original"][z["ids"][z["frame"] == i]]
            wh = np.clip(np.ceil(np.ptp(xy, axis=0)+[860, 230]), [1120, 240], [1920, 1080]).astype(int)
            centre = .5*(xy.max(0)+xy.min(0))
            origins[i] = (np.clip(np.rint(centre-.5*wh).astype(int), 0, [1920, 1080]-wh), wh)
            for j in (i-2, i, i+2):
                if 0 <= j < len(t):
                    needed[j].append(i)
        wanted = np.zeros(len(t), bool)
        wanted[list(needed)] = True
        for j, bgr in pictures(w, t, wanted):
            for i in needed[j]:
                origin, wh = origins[i]
                x, y = origin
                crops = buffers[i]
                crops[j] = bgr[y:y+wh[1], x:x+wh[0]].copy()
                if j != (i+2 if i+2 < len(t) else i):
                    continue
                panel = image_panel(shot, cams, a, z, u, i, crops, origin)
                name = f"evidence/{len(examples)+1:03d}_{int(t[i])}.png"
                ok, png = cv2.imencode(".png", panel, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                require(ok, "gallery encoding")
                png.tofile(out/name)
                target = targets.pop((w["programme"], w["shot"], int(t[i])))
                examples.append(dict(target, x=int(x), y=int(y), image=name,
                                      native_pts=" ".join(str(int(t[p])) for p in sorted(crops))))
                del buffers[i]
        require(not buffers, "incomplete exposure set")
    require(not targets, "missing gallery target")
    return examples


def page(out, examples, stats, additional):
    s = stats
    state = {"alert":"画面仍报警", "residual":"仍有大偏差", "quiet":"未见两类问题"}
    title = "线段复读追加的独立试验" if additional else "历史中圈与直线的原画核查"
    page = [f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>
body{{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;background:#f6f7f5;color:#192f38;margin:0}}
main{{max-width:1220px;margin:auto;padding:2rem 3%}}p{{max-width:75em}}small{{color:#556b74}}
a{{color:#00675f;margin-right:.8em}}b{{color:#924126}}h1,h2{{margin:.65em 0 .3em}}
summary,td,th{{font-variant-numeric:tabular-nums}}summary{{padding:.7em .35em;cursor:pointer}}
details{{border-bottom:1px solid #cbd6d9}}summary:hover{{background:#e4eee9}}details[open]{{background:white;padding:0 .55em .55em}}
input,select{{font:inherit;max-width:95%;padding:.38em}}table{{border-collapse:collapse;min-width:680px;width:100%}}
td,th{{border-bottom:1px solid #ccd5d5;text-align:right;padding:.35em .6em}}td:first-child,th:first-child{{text-align:left}}
img{{width:100%;height:auto}}.table{{overflow:auto}}</style>
<main><small>共同场地 · 时变 PTZ ／ 原始像素不变</small><h1>{title}</h1>
<p>{s['inputs']} 行来自 {s['exposure_count']} 次曝光。改绑 {s['changed']} 行，其中 {s['correlated']} 行与相邻证据重合，
残差系数至多为 0.05。其余 {s['inputs']-s['changed']} 行维持原状。{s['arc_shape']} 次曝光中能在本次和相邻画面反复测到中圈曲率。
缺少弧线支持时，仅允许通过独立的直线延伸、颜色或邻线检查。</p>"""]
    if additional:
        page.append('<p>本组单独从上一版相机和观测包出发，未叠加主批次修订。<a href="../index.html">返回主批次</a></p>')
    elif (out/"additional"/"summary.json").is_file():
        page.append('<p><a href="additional/index.html">另看线段复读追加的独立试验</a></p>')
    page.append("<nav>"+" ".join(f'<a href="{file}.csv">{label}</a>' for file, label in (
        ("rows", "逐行来源"), ("targets", "逐次结果"), ("curve", "弧线证据"), ("spans", "实测远段"),
        ("alarm_changes", "报警增减"), ("frames", "全部曝光"), ("shots", "整镜")))+"</nav>")
    page.append('<h2>同一批点的偏差</h2><div class="table"><table><tr><th>观测</th><th>行数</th>'
                '<th>登记中位</th><th>上版中位</th><th>本次中位</th><th>上版 P95</th><th>本次 P95</th></tr>')
    for key, label in (("changed_old", "原材料与登记站位"), ("changed_new", "新材料与同一像素"),
                       ("distinct_new", "其中未重复的读点"), ("kept_new", "保留行"),
                       ("remote", "同线远处中心"), ("unchanged_at_change", "同曝光其余支持点"), ("supported", "全部支持点")):
        metric = s["metrics"].get(key, {})
        if not metric.get("rows"):
            continue
        cells = "".join(f"<td>{metric[k][p]:.3f}</td>" for p, names in
                        (("p50", ("registered", "previous", "trial")), ("p95", ("previous", "trial"))) for k in names)
        page.append(f"<tr><td>{label}</td><td>{metric['rows']:,}</td>{cells}</tr>")
    v = s["absolute"]
    page.append(f"""</table></div><p>单位为像素。前两行锁定原始读点，只替换材料及对应站位。
全镜头原定义下有 {v['previous']} 项绝对报警，换标签保留上版相机有 {v['relabelled']} 项，重拟合后有 {v['trial']} 项。
共减少 {v['dropped']} 项，新增 {v['added']} 项。独立剔除重复点对组报警的计数贡献后，报警集合相差 {v['distinct_difference']} 项。</p>
<h2>原片与实测剖面</h2>
<p>先看相隔两次曝光的原画裁切，再看对比度增强后的实测读点及两版相机投影。圆圈标记中，绿色为改绑，橙色为重复改绑，
蓝色为保留。青色小点为实测直线中心，紫色小点为弧线候选读数。投影图的紫线表示中圈，红蓝线为竞争直线，绿十字标注历史像素。
画面报警检查该曝光的所有材料，另查本批次是否仍有行偏差达到 8 px。</p>
<input type="search" id="query" placeholder="节目、镜头或 PTS"><select id="state"><option value="">全部结果</option>""")
    for key, name in state.items():
        page.append(f'<option value="{key}">{name}</option>')
    page.append("</select> <span id='count'></span>")
    for ex in examples:
        name = escape(f"{ex['programme']} / {ex['shot']}　{ex['time']}　PTS {ex['pts']}")
        link, status = ex["image"], ex["status"]
        page.append(f'<details data-status="{status}"><summary>{name}　<b>{state[status]}</b>　'
                    f'改绑 {ex["changed"]} / {ex["rows"]}　其中重复 {ex["correlated"]}</summary>'
                    f'<p>本组仍有 {ex["severe_rows"]} 行偏差达到 8 px，最大 {ex["max_after"]:.2f} px。'
                    f'<a href="{link}">原尺寸</a></p><img src="{link}" loading="lazy" alt="{name}"></details>')
    page.append("""</main><script>
const q=document.querySelector('#query'), s=document.querySelector('#state')
function filter(){
 let n=0
 for(const e of document.querySelectorAll('details')){
  e.hidden=!!((s.value && s.value!==e.dataset.status) ||
    !e.querySelector('summary').textContent.toLowerCase().includes(q.value.trim().toLowerCase()))
  if(!e.hidden)n++
 }
 document.querySelector('#count').textContent=n+' 项'
}
q.oninput=s.onchange=filter
filter()
</script></html>""")
    (out/"index.html").write_text("\n".join(page), encoding="utf-8")
