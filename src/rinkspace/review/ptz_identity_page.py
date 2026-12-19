"""Export a traceable decision for each observation and each whole shot."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from html import escape
from pathlib import Path

import cv2
import numpy as np

from . import ptz_guard_report as guard
from .ptz_audit import save_json
from .ptz_conflicts import hidden_alerts
from .ptz_guard_page import windows
from .ptz_identity_report import ARMS, replay_key
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_quality_page import original
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, grouped, source_time


def observations(e, u, r):
    """Create identical revised observations for all arms, including both controls."""
    ids = r["replace"]
    selected = u["action"] == "replace"
    require(np.array_equal(ids, u["index"][selected]), "replacement order")
    matched = dict(e)
    for k in ("kind", "path", "uv", "normal"):
        matched[k] = e[k].copy()
    matched["path"][ids], matched["uv"][ids] = u["target"][selected], u["uv"][selected]
    matched["normal"][ids] = r["normal"]
    matched["kind"][ids] = np.where(u["reason"][selected] == "stroke", 5, 1)
    values = dict(r)
    for k in ("errors", "anchor_err"):
        values[k] = r[k].copy()
        values[k][ids] = r["new_"+k]
    return matched, values


def paired(w, labels, e, a, b, r, trials):
    """Use the same episode rules on the same data for each pair of fits."""
    mask = e["kind"] == 1
    board = np.array([x[2] == "board" for x in labels])[e["path"]] & mask
    batches = [("track", a, r["track"], r["track"]), ("border", b, r["border"], r["border"])]
    if len(b["frame"]):
        both = {k:np.r_[a[k], b[k]] for k in ("row", "frame", "path", "uv", "kind")}
        both["pts"] = e["pts"]
        merged = np.vstack([r["track"], r["border"]])
        batches.append(("joint", both, merged, merged))
    for name, take in (("supported", mask), ("repaired", e["kind"] >= 3), ("fixed", e["kind"] == 2),
                       ("near_board", board & e["near"]), ("far_board", board & ~e["near"])):
        group = {k:e[k][take] for k in ("row", "frame", "path", "uv")}
        group.update(kind=np.ones(take.sum(), np.int8), pts=e["pts"])
        batches.append((name, group, r["errors"][take], r["anchor_err"][take]))
    for j, ref in trials:
        common = dict(candidate=ARMS[j], against="absolute" if ref is None else ARMS[ref])
        seen = set()
        for name, sample, sliding, fixed in batches:
            if not len(sample["frame"]):
                continue
            # guard.compare receives a 3-column projection, independent of arm labels.
            cols = [0, ref or 0, j]
            for h in guard.compare(w, sample, sliding[:, cols], fixed[:, cols], labels,
                                   None if ref is None else 1, 2):
                tag = (h["rule"], h["pid"], h["start"], h["end"])
                if name in ("near_board", "far_board", "joint") and tag in seen:
                    continue
                seen.add(tag)
                yield dict(**common, evidence=name, **h)
        if ref is not None:
            for h in guard.motion_alerts(e["pts"], r["speed"], r["midpoint"], ref, j):
                yield dict(**common, evidence="movement", **h)


def legacy(w, labels, e, a, b, r, job, back):
    # Identical populations and three historical references as the boundary report.
    old = load_file(job[1]/"replay.npz")
    data = {k:np.concatenate([old[k][..., :4], r[k][..., 4:5]], axis=-1) for k in
            ("errors", "anchor_err", "track", "border", "speed", "midpoint")}
    for h in guard.alerts(w, labels, e, a, b, data):
        if h["candidate"] == "guarded":
            yield dict(h, candidate="limited")
    for h in hidden_alerts([dict(v, pts=int(v["pts"]), pid=int(v["pid"]), row=int(v["row"]),
                                 guarded=float(v["guarded"])) for v in back]):
        yield dict(h, candidate="limited")


def peak_status(prev, e, u, r, q, current, compare):
    """Keep the old episodes as a fixed denominator, even after splitting or merging."""
    ix = u["index"]
    alarm = {(h.get("pid"), h["pts"]) for h in current if h["rule"] == "absolute"}
    matched = {(h["candidate"], h["pid"], h["pts"]) for h in compare if h["rule"] == "absolute"}
    for v in prev:
        t, p = int(v["pts"]), int(v["pid"])
        affected = ((e["frame"] == np.searchsorted(e["pts"], t)) & (e["path"] == p)
                    & (e["kind"] == 1) & (abs(r["anchor_err"][:, 2]) >= 8.))
        take = affected[ix]
        n = int(affected.sum())
        require(n >= 3 and take.sum() == n and v["rule"] == "absolute", "missing priority peak")
        revised = take & (u["action"] == "replace")
        soft = take & (u["action"] == "soft")
        protected = take & u["locked"] & u["disputed"]
        seen = revised | soft | protected
        yield dict(**v, severe=n, replaced=int(revised.sum()), softened=int(soft.sum()),
                   locked_conflict=int(protected.sum()), undecided=int(n-seen.sum()),
                   conflicts=" ".join(sorted(set(u["reason"][seen]))),
                   old_label_still_alerts=int((p, t) in alarm),
                   matched_guarded_alerts=int(("guarded", p, t) in matched),
                   matched_limited_alerts=int(("limited", p, t) in matched),
                   previous=finite(np.median(abs(r["anchor_err"][affected, 2]))),
                   same_points=finite(np.median(abs(r["anchor_err"][affected, 4]))),
                   revised_points=finite(np.median(abs(q["anchor_err"][affected, 4]))))


def details(key, w, d, u, r, q):
    for j, i in enumerate(u["index"]):
        yield dict(**key, pts=int(d["pts"][j]), time=source_time(d["pts"][j], w["tb"]),
              row=int(u["row"][j]), pid=int(u["path"][j]), material=d["material"][j],
              family=d["source"][j] if d["source"][j] != "ice" else d["family"][j],
              rival=int(d["rival"][j]), target=int(u["target"][j]),
              lock=int(u["locked"][j]), disputed=int(u["disputed"][j]), action=u["action"][j],
              reason=u["reason"][j], weight=finite(u["weight"][j]), multiplier=finite(u["scale"][j]),
              old_u=finite(u["original"][j, 0]), old_v=finite(u["original"][j, 1]),
              u=finite(u["uv"][j, 0]), v=finite(u["uv"][j, 1]), station=float(u["station"][j]),
              raw_frames=int(d["seen"][j].sum()), colour_u=finite(u["color"][j, 0]),
              colour_v=finite(u["color"][j, 1]), width=finite(u["strength"][j, 1, 2]),
              duplicate_px=finite(u["duplicate_distance"][j]),
              **{"old_"+arm:finite(r["anchor_err"][i, k]) for k, arm in enumerate(ARMS)},
              **{arm:finite(q["anchor_err"][i, k]) for k, arm in enumerate(ARMS)})


def unresolved(peaks, d, u, r):
    """Keep acquisition failures separate from measured but ambiguous material identities."""
    for v in peaks:
        if v["undecided"] != v["severe"]:
            continue
        ids = np.flatnonzero((u["pts"] == int(v["pts"])) & (u["path"] == int(v["pid"]))
                             & (abs(r["anchor_err"][u["index"], 2]) >= 8.))
        require(len(ids) == v["severe"], "priority row mismatch")
        offered = int((d["family"][ids] != "unknown").sum())
        sampled = int(d["seen"][ids].all(1).sum())
        measured = int(u["temporal"][ids].sum())
        if u["spatial"][ids].any():
            stage = "weak_chroma"
        elif measured >= 3:
            stage = "ambiguous_or_sparse"
        elif sampled >= 3:
            stage = "unstable_profile"
        elif offered >= 3:
            stage = "incomplete_view"
        else:
            stage = "few_candidates"
        yield dict(**v, next_check=stage, candidates=offered, triplets=sampled, stable=measured,
                   families=" ".join(sorted(set(d["family"][ids]))),
                   source_rows=" ".join(map(str, u["row"][ids])))


def accumulate(groups, e, u, r, q, a, b):
    support = e["kind"] == 1
    constant = support.copy()
    constant[u["index"][u["action"] != "keep"]] = False
    clean = constant.copy()
    clean[u["index"][u["disputed"]]] = False
    groups["supported_original"].append(r["errors"][support])
    groups["unchanged"].append(r["errors"][constant])
    groups["unchanged_x"].append(r["errors"][constant & (abs(e["normal"][:, 0]) >= .85)])
    groups["unchanged_other"].append(r["errors"][constant & (abs(e["normal"][:, 0]) < .85)])
    groups["fixed"].append(r["errors"][e["kind"] == 2])
    groups["repaired"].append(r["errors"][e["kind"] >= 3])
    groups["supported_revised"].append(q["errors"][support])
    groups["locked_conflict"].append(r["anchor_err"][u["index"][u["locked"] & u["disputed"]]])
    groups["soft"].append(r["anchor_err"][u["index"][u["action"] == "soft"]])
    for reason in ("stripe", "stroke"):
        ids = u["index"][(u["reason"] == reason) & (u["action"] == "replace")]
        groups[reason+"_old"].append(r["anchor_err"][ids])
        groups[reason+"_new"].append(q["anchor_err"][ids])
    for k in ("track", "border", "relative", "flow", "speed", "midpoint"):
        groups[k].append(r[k][:-1] if k in ("speed", "midpoint") else r[k])
    frames = np.unique(u["frame"][u["action"] != "keep"])
    groups["common_at_change"].append(r["errors"][clean & np.isin(e["frame"], frames)])
    for name, data in (("track", a), ("border", b)):
        groups[name+"_at_change"].append(r[name][np.isin(data["frame"], frames)])


def quantities(groups):
    out = {}
    for label, parts in groups.items():
        v = np.vstack(parts)
        good = np.isfinite(v).all(1)
        a = abs(v[good])
        summary = dict(rows=len(v), missing=int((~good).sum()))
        if len(a):
            for j, name in enumerate(ARMS):
                summ = np.percentile(a[:, j], [50, 95, 99, 100])
                summary[name] = dict(zip(("p50", "p95", "p99", "max"), map(finite, summ)))
                summary[name]["mean"] = round(float(a[:, j].mean()), 6)
            for j, ref in ((3, 1), (4, 2), (5, 4)):
                delta = a[:, j]-a[:, ref]
                summary[ARMS[j]].update(better_1=int((delta <= -1).sum()), worse_1=int((delta >= 1).sum()),
                                        worst=finite(delta.max()), best=finite(delta.min()))
        out[label] = summary
    return out


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            yield row


def analyze(item, prior, tables, groups, manifest):
    job, dest, key, policy, back = item
    parent = job[0]
    w, src, _, revision, *_ = parent[0]
    common = dict(programme=w["programme"], shot=w["shot"])
    tag = key["tag"]
    status = read(dest/"replay.json")
    names = status["arms"]
    require(valid(dest, "replay", replay_key(dest, names)), "stale identity replay")
    files = ["materials", "change", *names, "replay"]
    hashes = {name:read(dest/(name+".json"))["sha256"] for name in files}
    labels = read(src/"paths.json")
    d, u, r = (load_file(dest/(k+".npz")) for k in ("materials", "change", "replay"))
    a, b = guard.tracks(load_file(parent[1]/"tracks.npz")), guard.tracks(load_file(job[1]/"border.npz"))
    e = load_file(revision/"evaluation.npz")
    pts, n = r["pts"], len(r["pts"])
    require(np.array_equal(pts, e["pts"]) and np.array_equal(e["row"], r["row"])
            and np.array_equal(d["row"], u["row"]) and list(r["names"]) == list(ARMS), tag)
    m, q = observations(e, u, r)
    accumulate(groups, e, u, r, q, a, b)
    tables["rows"].extend(details(common, w, d, u, r, q))
    old_hits = list(legacy(w, labels, e, a, b, r, job, back))
    tables["original_alerts"].extend(dict(**common, **h) for h in old_hits)
    trials = [(2, None), (4, None), (4, 0), (4, 2), (3, 1), (5, 4)]
    compare = list(paired(w, labels, m, a, b, q, trials))
    tables["matched_alerts"].extend(dict(**common, **h) for h in compare)
    peaks = list(peak_status(prior, e, u, r, q, old_hits, compare))
    tables["peaks"].extend(peaks)
    tables["followup"].extend(unresolved(peaks, d, u, r))
    review = list(windows(pts, old_hits))
    tables["queue"].extend(dict(**common, time=source_time(v["pts"], w["tb"]), **v) for v in review)
    flags = np.zeros(n, bool)
    for v in review:
        flags[(pts >= v["start"]) & (pts <= v["end"])] = True
    def count(frame):
        return np.bincount(frame, minlength=n)
    support = e["kind"] == 1
    x = count(e["frame"][support & (abs(e["normal"][:, 0]) >= .85)])+count(a["frame"])+count(b["frame"])
    clean = (m["kind"] == 1) | (m["kind"] == 5)
    clean[u["index"][u["disputed"] & (u["action"] != "replace")]] = False
    horizontal = count(m["frame"][clean & (abs(m["normal"][:, 0]) >= .85)])+count(a["frame"])+count(b["frame"])
    blocked = sorted({v["rule"] for v in old_hits+compare if v["candidate"] == "limited"})
    if r["invalid"][..., 4].any() or not np.isfinite(r["midpoint"][:-1, 4]).all():
        blocked.append("invalid")
    missing = (~np.isfinite(r["speed"][:-1, 4])).sum()
    state = "blocked" if blocked else "incomplete" if missing or not horizontal.all() else "screened"
    rows, tracks, border = count(e["frame"]), count(a["frame"]), count(b["frame"])
    replacements = count(u["frame"][u["action"] == "replace"])
    soft = count(u["frame"][u["action"] == "soft"])
    locked = count(u["frame"][u["locked"] & u["disputed"]])
    medians = {name:grouped(e["frame"][support], abs(r["errors"][support, j]), n)[0]
               for j, name in enumerate(ARMS)}
    for j, t in enumerate(pts):
        tables["frames"].append(dict(**common, pts=int(t), time=source_time(t, w["tb"]),
             rows=int(rows[j]), track=int(tracks[j]), border=int(border[j]), alarm=int(flags[j]),
             replaced=int(replacements[j]), soft=int(soft[j]), locked=int(locked[j]),
             original_x=int(x[j]), clean_x=int(horizontal[j]), speed=finite(r["speed"][j, 4]),
             midpoint=finite(r["midpoint"][j, 4]), invalid=int(r["invalid"][j, :, 4].sum()),
             **{name:finite(v[j]) for name, v in medians.items()}))
    old = read(job[1]/"guarded.json")
    path = dest/"limited.npz" if "limited" in names else job[1]/"guarded.npz"
    with np.load(path) as z:
        tables["shots"].append(dict(**common, frames=n, intermediate=n-1, rows=len(e["row"]),
                edges=len(a["row"]), border=len(b["row"]), tips=old["tips"], windows=len(review),
                replaced=int(replacements.sum()), soft=int(soft.sum()), locked=int(locked.sum()),
                invalid=int(r["invalid"].sum()), missing_motion=int(missing), missing_x=int((x == 0).sum()),
                missing_clean_x=int((horizontal == 0).sum()), backface=len(r["faces"]),
                refit=int("limited" in names), test=int("sensitivity" in names), rise=float(r["rise"][0]),
                shadow_rise=float(r["rise"][1]), state=state, flags=" ".join(blocked), initial=float(z["initial"]),
                final=float(z["final"]), stop=str(z["reason"]), protected=int(z["protected"])))
    manifest[tag] = dict(tb=w["tb"], pts=[int(pts[0]), int(pts[-1])], input=key["stamp"], hashes=hashes,
                         packet=parent[2]["packet"], raw_packet=w["packet_sha256"], keep_camera=w["camera_sha256"],
                         limited=str(path), limited_sha256=digest(path), state=state, flags=blocked)


def report(items, out):
    guard_dir = items[0][0][1].parents[1]
    priors = defaultdict(list)
    spec = items[0][3]
    require(digest(guard_dir/"queue.csv") == read(guard_dir/"manifest.json")["reports"]["queue.csv"],
            "previous episodes")
    for row in read_rows(guard_dir/"queue.csv"):
        if row["label"] in spec["priority"]:
            priors[row["programme"]+"/"+row["shot"]].append(row)
    groups = defaultdict(list)
    tables = {k:[] for k in ("rows", "shots", "frames", "queue", "original_alerts", "matched_alerts",
                              "peaks", "followup")}
    manifest = {}
    for item in items:
        analyze(item, priors.pop(item[2]["tag"], []), tables, groups, manifest)
    require(not priors, "missing shot for priority windows")
    shots = tables["shots"]
    totals = {k:sum(v[k] for v in shots) for k in ("frames", "intermediate", "rows", "edges", "border",
              "tips", "windows", "replaced", "soft", "locked", "invalid", "missing_motion", "missing_x",
              "missing_clean_x", "backface", "refit", "test", "protected")}
    stats = dict(**totals, shots=len(shots), states=Counter(v["state"] for v in shots),
                 stops=Counter(v["stop"] for v in shots), metrics=quantities(groups),
                 peak_windows=len(tables["peaks"]), max_rise=max(v["rise"] for v in shots),
                 max_test_rise=max(v["shadow_rise"] for v in shots),
                 alarm_frames=sum(v["exposures"] for v in tables["queue"]))
    peaks = tables["peaks"]
    tables["followup"].sort(key=lambda v:(v["stable"] < 3, -float(v["peak"])))
    stats["followup"] = Counter(v["next_check"] for v in tables["followup"])
    stats["peak_status"] = dict(
        with_action=sum(bool(p["replaced"]+p["softened"]) for p in peaks),
        locked_only=sum(p["locked_conflict"] > 0 and not (p["replaced"]+p["softened"]) for p in peaks),
        no_decision=sum(p["undecided"] == p["severe"] for p in peaks),
        **{key:sum(p[key] for p in peaks) for key in ("severe", "replaced", "softened", "locked_conflict",
            "undecided", "old_label_still_alerts", "matched_guarded_alerts", "matched_limited_alerts")})
    for name, rows in tables.items():
        csv_file(out/(name+".csv"), rows)
    save_json(out/"summary.json", stats)
    examples = gallery(items, tables, out)
    csv_file(out/"examples.csv", examples)
    page(out, stats, examples)
    files = [k+".csv" for k in tables]+["index.html", "summary.json", "examples.csv", "panel.csv"]
    files.extend(v["image"] for v in examples)
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), shots=manifest,
              report_code=digest(Path(__file__)), reports={k:digest(out/k) for k in files}))
    print("review", stats["states"], stats["windows"], stats["peak_windows"], flush=True)


def halfheight(y, x0, y0):
    """Small diagnostic on a nearly vertical edge, independent of the fitted station."""
    x, v = int(round(x0)), int(round(y0))
    if x < 44 or x+44 >= y.shape[1] or v < 2 or v+2 >= y.shape[0]:
        return None, "crop", []
    raw = y[v-2:v+3, x-44:x+45]
    profile = raw.astype(float).mean(0)
    left, right = np.median(profile[:14]), np.median(profile[-14:])
    contrast = right-left
    if abs(contrast) < 30.:
        return None, "weak", profile
    signed = np.sign(contrast)*(profile-.5*(left+right))
    ix = np.flatnonzero((signed[:-1] <= 0) & (signed[1:] > 0))
    if len(ix) != 1:
        return None, "multiple", profile
    j = ix[0]
    if j < 14 or j > 74 or max(np.ptp(profile[:14]), np.ptp(profile[-14:])) > 14:
        return None, "plateau", profile
    return x-44+j-signed[j]/(signed[j+1]-signed[j]), "measured", profile


def panel_checks(item, out):
    """Check old and supplementary panel points near the contested glyph on common scanlines."""
    from .ptz_inputs import frames
    from .ptz_pixels import people
    from .ptz_profiles import footprint
    parent = item[0][0]
    w, src, qual, revision, _, spec, _ = parent[0]
    labels = read(src/"paths.json")
    d = load_file(item[1]/"materials.npz")
    u = load_file(item[1]/"change.npz")
    hit = np.flatnonzero((d["source"] == "letter") & (u["action"] != "keep"))
    if not len(hit):
        return
    e = load_file(revision/"evaluation.npz")
    a = guard.tracks(load_file(parent[1]/"tracks.npz"))
    pts = e["pts"]
    boxes = people(w, pts)[0]
    with np.load(qual/"profiles.npz") as z:
        timer = z["timer_on"]
    for i in np.unique(d["frame"][hit]):
        sub = hit[d["frame"][hit] == i]
        names = {labels[p][1] for p in d["path"][sub]}
        ids = np.flatnonzero(a["frame"] == i)
        for p in np.unique(a["path"][ids]):
            if labels[p][1] not in names:
                continue
            new = ids[a["path"][ids] == p]
            old = np.flatnonzero((e["frame"] == i) & (e["path"] == p))
            if not len(old) or len(new) < 2 or np.min(abs(a["normal"][new, 0])) < .98:
                continue
            mid = float(np.median(a["uv"][new, 0]))
            _, (y, _, _), gate = next(frames(w, pts[i:i+1]))
            masks = w["hud"]+list(boxes[i])+([spec["timer_xyxy"]] if timer[i] else [])
            if gate:
                masks.append(gate["xy_bounds"])
            visible = []
            for name, rows, obs in (("packet", old, e), ("track", new, a)):
                for k in rows:
                    x0, y0 = obs["uv"][k]
                    x, reason, profile = halfheight(y, mid, y0)
                    if footprint(np.array([[mid, y0]]), np.array([[45., 3.]]), masks)[0]:
                        x, reason = None, "masked"
                    if x is not None:
                        visible.append((x, y0))
                    meta = dict(programme=w["programme"], shot=w["shot"], pts=int(pts[i]),
                                time=source_time(pts[i], w["tb"]), pid=int(p), label=labels[p][1])
                    yield dict(**meta, origin=name, row=int(obs["row"][k]), kind=int(obs["kind"][k]),
                               u=finite(x0), v=finite(y0), x0=int(round(mid))-44, status=reason,
                               half=finite(x) if x is not None else None,
                               delta_x=finite(x0-x) if x is not None else None,
                               mean_y=" ".join(f"{s:.1f}" for s in profile))
            yield dict(**meta, origin="image", samples=[e["uv"][old], a["uv"][new], visible])


def picture(w, t, samples, out, title, paths=()):
    from .ptz_geometry import field
    from .ptz_inputs import cameras
    raw = original(w, t)
    pos = np.vstack([np.asarray(v).reshape(-1, 2) for v in samples if len(v)])
    left, top = np.clip(np.rint(np.median(pos, 0)).astype(int)-[300, 175], 0, [1320, 730])
    crop = raw[top:top+350, left:left+600]
    right = crop.copy()
    # A second view with local contrast helps inspect diffuse paint on bright ice.
    if title in ("stripe", "house_overlap", "crease_overlap", "spot_overlap", "duplicate", "weak_chroma",
                 "new_alarm", "old_peak"):
        right = cv2.addWeighted(crop, 4., cv2.GaussianBlur(crop, (0, 0), 22), -4., 150)
    if paths:
        f, c = field(w), cameras(w)[0]
        i = np.searchsorted(c.pts, t)
        require(c.pts[i] == t, "example clock")
        for p, col in zip(paths, [(0, 162, 255), (255, 248, 0)]):
            xyz = f.exact(f.keys[p], np.linspace(0., 1., 2049))
            q = c.project(f.core, np.full(len(xyz), i), xyz)
            xy = q["uv"]-[left, top]
            ix = np.flatnonzero((q["status"] == 0) & (xy >= -20).all(1) & (xy < [620, 370]).all(1))
            for seq in np.split(ix, np.flatnonzero(np.diff(ix) > 1)+1):
                if len(seq) > 1:
                    cv2.polylines(right, [np.rint(xy[seq]).astype(np.int32)], False, col, 1, cv2.LINE_AA)
    for j, (points, color) in enumerate(zip(samples, [(0, 162, 255), (255, 248, 0), (80, 255, 60)])):
        for point in points:
            p = tuple(np.rint(np.asarray(point)-[left, top]).astype(int))
            if j == 2:
                cv2.drawMarker(right, p, color, cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
            else:
                cv2.circle(right, p, 5-j, color, 1, cv2.LINE_AA)
    file = f"{w['programme']}_{w['shot']}_{t}_{title}"+"".join(f"_{p}" for p in paths)+".png"
    cv2.imencode(".png", np.hstack((crop, right)))[1].tofile(out/file)
    return file


def gallery(items, tables, out):
    shots = {(v[0][0][0][0]["programme"], v[0][0][0][0]["shot"]):v for v in items}
    cases = defaultdict(list)
    for row in tables["rows"]:
        if row["reason"] not in ("unresolved", "corner_or_mismatch"):
            key = tuple(row[k] for k in ("programme", "shot", "pts", "pid", "reason", "action", "rival"))
            cases[key].append(row)
    examples, chosen = [], {}
    for key, rows in cases.items():
        programme, shot, t, p, reason, action, rival = key
        if action == "keep" and not (reason in ("duplicate", "weak_chroma") and rows[0]["family"] != "letter"):
            continue
        title = (reason, programme if reason in ("backface", "opposite_flank") else rival if reason == "stripe" else "")
        score = (len(rows), np.median([abs(z["old_guarded"]) for z in rows]))
        if title not in chosen or chosen[title][0] < score:
            chosen[title] = score, key
    for _, key in chosen.values():
        pg, s, t, p, reason, action, rival = key
        rows = cases[key]
        w = shots[(pg, s)][0][0][0][0]
        old = [(v["old_u"], v["old_v"]) for v in rows]
        new = [(v["u"], v["v"]) for v in rows] if action == "replace" else []
        paths = [p, rival] if reason == "stripe" else []
        file = picture(w, t, [old, new], out, reason, paths)
        examples.append(dict(programme=pg, shot=s, pts=t, time=source_time(t, w["tb"]), pid=p,
                             reason=reason, action=action, rows=len(rows), image=file))
    # Include the largest original miss of each priority path, even if
    # unchanged, and the worst new miss introduced by camera motion.
    def ident(row):
        return row["programme"], row["shot"], int(row["pts"]), int(row["pid"])
    matched = [r for r in tables["matched_alerts"] if r["rule"] == "absolute"]
    before = {ident(r) for r in matched if r["candidate"] == "guarded"}
    extra = [r for r in matched if r["candidate"] == "limited" and ident(r) not in before]
    cases = []
    for label in items[0][3]["priority"]:
        seq = [v for v in tables["peaks"] if v["label"] == label]
        if seq:
            cases.append(("old_peak", max(seq, key=lambda v:float(v["peak"]))))
    if extra:
        cases.append(("new_alarm", max(extra, key=lambda v:v["peak"])))
    for title, peak in cases:
        pg, s, t, p = ident(peak)
        w = shots[(pg, s)][0][0][0][0]
        rows = [r for r in tables["rows"] if ident(r) == ident(peak)]
        if not rows:
            continue
        old = [(v["old_u"], v["old_v"]) for v in rows]
        file = picture(w, t, [old], out, title, [p])
        examples.append(dict(programme=pg, shot=s, pts=t, time=source_time(t, w["tb"]),
                             pid=p, reason=title, action="audit", rows=len(rows), image=file))
    checks = []
    for item in items:
        for row in panel_checks(item, out):
            if row["origin"] == "image":
                samples = row.pop("samples")
                file = picture(item[0][0][0][0], row["pts"], samples, out, "scan"+str(row["pid"]))
                examples.append(dict(**row, reason="panel", action="audit", rows=len(samples[0]), image=file))
            else:
                checks.append(row)
    csv_file(out/"panel.csv", checks)
    return examples


def page(out, stats, examples):
    words = dict(old_peak="原峰值复查", new_alarm="本轮新增报警", stripe="直线改绑",
                 stroke="字形换边", duplicate="邻点重复", weak_chroma="色差不足",
                 house_overlap="冰壶圆环区", spot_overlap="红点区", crease_overlap="球门区",
                 opposite_flank="反向亮度过渡", backface="广告背面", panel="同一广告边的两批读点")
    legend = dict(keep="保留", replace="重读", soft="降权", audit="复核")
    cards = []
    for row in examples:
        title = f'{row["programme"]} / {row["shot"]}　{row["time"]}　PTS {row["pts"]}　路径 {row["pid"]}'
        cards.append(f'<article><b>{words[row["reason"]]} · {legend[row["action"]]}</b>　{escape(title)}'
                     f'<img loading="lazy" src="{escape(row["image"])}" alt="{escape(title)}"></article>')
    summaries = []
    for name, label in (("unchanged", "未变更的原支持曲线"), ("common_at_change", "有修订的曝光上其余可比曲线"),
                        ("track", "独立补边"), ("border", "出画边界补测"), ("stripe_old", "改绑行，旧身份"),
                        ("stripe_new", "改绑行，新身份"), ("stroke_old", "换边行，旧点"),
                        ("stroke_new", "换边行，新点"), ("flow", "水平光流")):
        v = stats["metrics"][name]
        if "limited" in v:
            cells = "".join(f'<td>{v[k]["p95"]:.4f}</td>' for k in ARMS)
            summaries.append(f'<tr><td>{label}</td><td>{v["rows"]:,}</td>{cells}</tr>')
    links = "".join(f'<a href="{p}">{k}</a>　' for p, k in [
        ("peaks.csv", "原报警归因"), ("followup.csv", "未定峰值分组"), ("rows.csv", "观测处置"),
        ("panel.csv", "广告逐行亮度"),
        ("shots.csv", "整镜决定"), ("frames.csv", "逐曝光回放"), ("queue.csv", "原口径区间"),
        ("original_alerts.csv", "原口径明细"), ("matched_alerts.csv", "同条件复测"),
        ("summary.json", "统计"), ("manifest.json", "输入与产物")])
    pk = stats["peak_status"]
    body = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>PTZ 材料身份复核</title>
<style>body{{background:#f5f7f9;color:#1f3342;font:16px/1.7 system-ui;max-width:1200px;margin:2em auto;padding:0 1em}}
a,b{{color:#066569}}article,table{{padding:1em;background:white;border-radius:9px;margin:1em auto}}
img{{display:block;width:100%;margin-top:1em}}td,th{{text-align:right;padding:.25em .6em}}
td:first-child{{text-align:left}}th{{background:#deefec}}table{{width:100%}}</style>
<h1>PTZ 材料身份复核</h1><p>保留现有登记。{stats["shots"]} 镜，{stats["frames"]:,} 次原生曝光。
重读 {stats["replaced"]:,} 行，降权 {stats["soft"]:,} 行。主候选保留 {stats["locked"]:,} 行受保护冲突的原权重。
旧口径回放得到 {stats["windows"]} 个区间。</p><p>{links}</p>
<h2>上一轮的 {stats["peak_windows"]} 个重点区间</h2>
<p>固定检查各区间的原峰值曝光和路径。{pk["with_action"]} 处至少重读或降权一行，
{pk["locked_only"]} 处仅检出受保护冲突，{pk["no_decision"]} 处仍未定。
按原标签仍报警 {pk["old_label_still_alerts"]} 处。按修订标签，上轮约束相机报警
{pk["matched_guarded_alerts"]} 处，本轮约束相机报警 {pk["matched_limited_alerts"]} 处。</p>
<h2>同一批点的绝对误差 95 分位 · px</h2><table><tr><th>证据</th><th>行数</th><th>登记</th>
<th>原自由</th><th>原约束</th><th>新自由</th><th>新约束</th><th>保护点降权试验</th></tr>{"".join(summaries)}</table>
<p>每行横向比较相机。改绑、换边行用固定站位，普通曲线用滑动站位。原口径保留所有旧标签与旧坐标。
保护点降权试验仅检查影响。原片读数和各次失败保留在逐镜头文件中。</p>
<h2>原画与读数</h2><p>左侧为原片。右侧橙圈为旧点，青圈为重读或新增点。冰面右图增强局部对比度。
橙色曲线为登记相机投出的原路径，青色曲线为同一相机投出的改绑路径。
广告对照中绿十字标出同一高度的亮度半高位置，靠近角部及遮挡时结合原片判断。</p>{"".join(cards)}</html>"""
    (out/"index.html").write_text(body, encoding="utf-8")
