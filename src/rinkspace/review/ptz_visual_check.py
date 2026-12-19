"""Check a reconstructed programme against native pixels, including missed ice.

Search is driven by the projected model, never by the set of accepted fit
rows.  Keep signed offsets, absence of evidence and motion separate.
"""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import ptz_storage
from . import ptz_grazing as gr, ptz_rail_profiles as rail
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_pixels import people
from .ptz_replay import packet, record
from .ptz_report import csv_file


def policy(w):
    path = w["job"].parent / "ptz_grazing.json"
    if not path.exists():
        return None
    cfg = read(path)
    require(cfg["schema"] == "rinkspace.grazing/1" and cfg["min_focal"] > 0, "visual ice policy")
    return dict(mounts=cfg["mounts"], stripes=cfg["stripes"], rings=cfg["rings"],
                min_focal=cfg["min_focal"], hud=w["hud"] + cfg["hud"], sha256=digest(path))


def house_policy(w):
    """The scene defines the search space, even when no tips entered the solver."""
    path = w["job"].parent / "ptz_identity.json"
    if not path.is_file():
        return (), ""
    cfg = read(path)
    require(cfg["schema"] == "rinkspace.ptz-identity/1" and w["field"] in cfg["fields"],
            "visual identity policy does not match field")
    houses = cfg["houses"]
    require(houses and len(set(houses)) == len(houses), "invalid ring search list")
    return houses, digest(path)


def source_scan(w, k, f, c, cfg, *, houses=None):
    """One decode, no persistent video or strip cache. Preserve each failed search."""
    cv2.setNumThreads(1)
    boxes, stamps = people(w, c.pts)
    require(np.array_equal(c.pts, stamps), "visual mask clock")
    eligible = np.zeros(len(c.pts), bool)
    if cfg and w["shots"][k]["mount"] in cfg["mounts"]:
        pose = c.pose(f.core, c.time)
        eligible = (pose["fx"] >= cfg["min_focal"]) & (pose["status"] == 0)
    raw = np.empty((len(c.pts), len(gr.X), 3, 1080), np.uint16) if eligible.any() else None
    seen = np.zeros(len(c.pts), bool)
    from .ptz_ring_check import contour_grid, measure_band, BAND_COLUMNS, BAND_REASONS
    identity = ""
    if houses is None:
        houses, identity = house_policy(w)
    grid = contour_grid(f, c, houses) if houses else {}
    from .ptz_ring_controls import TipScan
    tips = TipScan(f, c, houses) if houses else None
    results = []
    gates = {g["pts"]: g["xy_bounds"] for g in w["gates"]}

    def collect(i, planes):
        seen[i] = True
        if i in grid or (tips and i in tips.grid):
            hide = list(hud)+list(boxes[i])
            if c.pts[i] in gates:
                hide.append(gates[c.pts[i]])
            if tips and boxes[i]:
                tips.collect(i, planes[0], hide)
            for pid, outer, small, big in grid.get(i, ()):
                if not boxes[i]:
                    results.append([i, pid, BAND_REASONS.index("mask_gap"), 0, 0, 0, 0,
                                    *([np.nan]*(len(BAND_COLUMNS)-7))])
                    continue
                result = measure_band(planes[0], hide, outer, small, big)
                results.append([i, pid, *result])
        if eligible[i]:
            raw[i] = gr.strip_sums(planes[0])

    hud = cfg["hud"] if cfg else w["hud"]
    a = rail.scan(w, f, c, boxes, hud, visit=collect)
    require(seen.all(), "missing native frames")
    a.update(rail.detect_rows(a))
    del a["raw"]
    q = dict(flags=np.empty(0, np.uint8), frame=np.empty(0, int), labels=[])
    if raw is not None:
        strips = dict(pts=c.pts, tb=w["tb"], source=w["source_sha256"], raw=raw, x=gr.X,
                      boxes=np.asarray([b for seq in boxes for b in seq]).reshape(-1, 4),
                      offsets=np.r_[0, np.cumsum(list(map(len, boxes)))])
        q = gr.measure(strips, f, c, cfg)
    q.update(pts=c.pts, eligible=eligible, masked=np.array([not b for b in boxes]))
    if houses:
        q.update(tips.finish(f, c))
        q.update(identity_sha256=identity, bands=np.array(results, float).reshape(-1, len(BAND_COLUMNS)),
                 band_columns=BAND_COLUMNS, band_reasons=BAND_REASONS,
                 band_labels=[p["label"] for p in f.paths.values()])
    return q, a


def save_scan(path, q, a, **bindings):
    """The ledger keeps measured coordinates and rejection codes, never image stacks."""
    with ptz_storage.staging(path) as tmp:
        with tmp.open("wb") as output:
            np.savez_compressed(output, **q, **{"rail_"+key: v for key, v in a.items()}, **bindings)
        ptz_storage.publish(tmp, path)


def rails_by_frame(a, n):
    # In the upper scan, the outside chroma half-height is the first blue
    # transition, not necessarily the front lip of the cap. Keep it separate.
    ix = np.flatnonzero(a["valid"])
    addr = a["use"][ix]
    t = a["frame"][addr//2]
    result = {}
    for side, key in enumerate(("top", "bottom")):
        use = addr % 2 == side
        value = rail.SIGNS[side] * a["values"][ix[use], 0]
        result[key+"_count"], result[key] = gr.grouped(t[use], value, n)
    return result


def ice_by_frame(q, top, fitted):
    """One median per branch, requiring support in three disjoint columns."""
    n = len(top)
    expected = np.zeros(n, int)
    readable = np.zeros(n, int)
    missing = np.zeros(n, int)
    signals = []
    if not len(q["flags"]):
        return expected, readable, missing, signals
    for pid in np.unique(q["pid"]):
        label = q["labels"][pid]
        take = q["pid"] == pid
        is_ring = pid >= int(q["stripes"])
        visible = np.bincount(q["frame"][take], minlength=n) >= (3 if is_ring else 4)
        expected += visible
        ids = np.flatnonzero(take & (q["flags"] == 0))
        t = q["frame"][ids]
        valid = np.bincount(t, minlength=n) >= 3
        readable += valid
        missing += valid & ~fitted.get(label, np.zeros(n, bool))
        d = q["edges"][ids] - q["y"][ids]
        for name, delta in ([("far", d[:, 0]), ("near", d[:, 1])] if is_ring else [("centre", d.mean(1))]):
            count, bias = gr.grouped(t, delta, n)
            signals.append((label, name, count, bias, bias-top))
    return expected, readable, missing, signals


def runs(values, threshold, minimum):
    """Gaps, changes of sign and weak single-frame outliers break a run."""
    ids = np.flatnonzero(np.isfinite(values) & (abs(values) >= threshold))
    cuts = (np.diff(ids) != 1) | (np.diff(np.sign(values[ids])) != 0)
    for group in np.split(ids, np.flatnonzero(cuts)+1):
        if len(group) >= minimum:
            yield group


def motion_flags(r):
    n = len(r["pts"])-1
    flow = r["flow_median"]
    missing = ~np.isfinite(flow) | (r["flow_n"] < 8)
    drift = np.full(n, np.nan)
    if "slow_drift" in r:
        drift = np.fmax.reduce(np.linalg.norm(r["slow_drift"], axis=2), axis=1)
    alarm = (flow > 1.5) & ~missing
    alarm |= drift > 1.
    require(len(flow) == n and np.isfinite(r["mid"][:n]).all() and not r["status"][:n, 3].any(),
            "missing intermediate projections")
    return missing, drift, alarm


def prior_alerts(review, summary):
    """Collect already verified source checks, with their original locations."""
    alerts = {}
    for name in ("print_alerts.csv", "short_side_alerts.csv", "windows.csv", "flank_pairs.csv"):
        if name not in summary["evidence"]:
            continue
        path = review / name
        require(digest(path) == summary["evidence"][name]["sha256"], "changed "+name)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("flag") == "recovery":
                    continue
                alerts.setdefault(row["shot"], []).append((name, row))
    return alerts


def flank_signals(pts, rows):
    """Keep a translation common to both ends separate from a diameter mismatch."""
    by_label = {}
    for row in rows:
        t = int(row["pts"])
        i = np.searchsorted(pts, t)
        require(i < len(pts) and pts[i] == t, "flank clock")
        label = row["label"]
        if label not in by_label:
            by_label[label] = np.full((2, len(pts)), np.nan)
        values = by_label[label]
        require(np.isnan(values[:, i]).all(), "duplicate flank pair")
        values[:, i] = float(row["centre_dx_px"]), float(row["width_delta_px"])
        require(np.isfinite(values[:, i]).all(), "invalid flank pair")
    return by_label


def confirmed_tips(q):
    """Two direct ends with repeated support, two different photometric estimators."""
    for i, p, left, right, a, b in q.get("tip_pairs", ()):
        centre, chord = .5*(left+right), .5*(a+b)
        if left*right > 0 and centre*chord > 0 and min(abs(centre), abs(chord)) >= 8.:
            yield int(i), str(q["band_labels"][int(p)]), centre


def diagnose(k, mount, q, rails, fitted, r, previous=()):
    pts = r["pts"]
    n = len(pts)
    require(np.array_equal(pts, q["pts"]) and np.all(np.diff(pts) > 0), "visual clock")
    expected, seen, missed, signals = ice_by_frame(q, rails["top"], fitted)
    reasons = [set() for _ in pts]
    warnings = [set() for _ in pts]
    windows = []
    details = []

    def mark(ids, code, material, peak, value, level="check"):
        bag = warnings if level == "weak" else reasons
        for i in ids:
            bag[i].add(code)
        windows.append(dict(shot=k, mount=mount, level=level, reason=code, material=material,
                            first_pts=pts[ids[0]], last_pts=pts[ids[-1]], peak_pts=pts[peak],
                            exposures=len(ids), peak_px=value))

    def signal(code, material, values, threshold=4., minimum=5):
        for ids in runs(values, threshold, minimum):
            peak = ids[np.argmax(abs(values[ids]))]
            mark(ids, code, material, peak, values[peak])

    def weak(code, mask):
        for ids in runs(mask.astype(float), 1., 1):
            mark(ids, code, "", ids[len(ids)//2], None, "weak")

    for label, side, count, bias, rel in signals:
        name = label+"/"+side
        signal("ice_vs_blue", name, rel)
        signal("ice_offset", name, bias)
        support = fitted.get(label, np.zeros(n, bool))
        for i in np.flatnonzero(np.isfinite(bias)):
            details.append(dict(shot=k, pts=pts[i], label=label, branch=side, columns=count[i],
                                fitted=int(support[i]), ice_px=bias[i], blue_px=rails["top"][i],
                                relative_px=rel[i]))
    for key in ("top", "bottom"):
        signal("rail_offset", key, rails[key])
    if int(q.get("stripes", 0)) == 2 and len(q["flags"]):
        from .ptz_ice import select_columns, stripe_pairs
        empty = dict(family=np.empty(0, int), frame=np.empty(0, int), uv=np.empty((0, 2)))
        bands, decision = select_columns(q, empty)
        if bands is not None:
            pairs = stripe_pairs(bands, decision, n)
            if len(pairs):
                first, second = pairs.T
                errors = bands["y"] - q["y"][bands["index"], 0]
                _, gap = gr.grouped(bands["frame"][first], errors[first]-errors[second], n)
                signal("stripe_spacing", "/".join(q["labels"][:2]), gap)
    signal("row_p95", "", r["p95"], 8.)
    if "bands" in q:
        from .ptz_ring_check import contour_signals
        for label, dx in contour_signals(q["bands"], q["band_labels"], n).items():
            signal("ring_contour", label, dx, 8., 3)
        failed = q["bands"][q["bands"][:, 2] != 0, 0].astype(int)
        weak("ring_gap", np.bincount(failed, minlength=n) > 0)
        for i, label, shift in confirmed_tips(q):
            mark([i], "ring_tips", label, i, shift)
    flanks = flank_signals(pts, (row for path, row in previous if path == "flank_pairs.csv"))
    for label, (shift, span) in flanks.items():
        signal("ring_shift", label, shift, 8., 3)
        signal("ring_width", label, span, 12., 3)
    for path, row in previous:
        if path == "flank_pairs.csv":
            continue
        start, end, peak = (int(row[t+"_pts"]) for t in ("first", "last", "peak"))
        ids = np.flatnonzero((pts >= start) & (pts <= end))
        require(len(ids) and start == pts[ids[0]] and end == pts[ids[-1]] and peak in pts[ids],
                "alert clock")
        code = {"print_alerts.csv":"print", "short_side_alerts.csv":"short_side", "windows.csv":"fit"}[path]
        material = "/".join(row[s] for s in ("name", "label", "word", "part", "signal", "flag") if row.get(s))
        if row.get("signal") == "insufficient":
            mark(ids, "short_side_gap", material, np.searchsorted(pts, peak), None, "weak")
        else:
            mark(ids, code, material, np.searchsorted(pts, peak), float(row.get("peak", row.get("worst"))))
    missing, drift, motion = motion_flags(r)
    if "reversal_alarm" in r:
        for i, sector in np.argwhere(r["reversal_alarm"]):
            label = ("left","middle","right")[sector//2]+"."+"xy"[sector%2]
            mark([i], "reversal", label, i, r["reversal_delta"][i,sector])
    gap = np.zeros(n, bool)
    between = []
    for i in range(n-1):
        gap[i:i+2] |= missing[i]
        if motion[i]:
            last = i+int(r["slow_steps"]) if drift[i] > 1 else i+1
            mark(np.arange(i, last+1), "drift" if drift[i] > 1 else "flow", "", i,
                 drift[i] if drift[i] > 1 else r["flow_median"][i])
        between.append(dict(shot=k, pts=pts[i], next_pts=pts[i+1], mid_num=int(pts[i])+int(pts[i+1]),
                            mid_den=2, curvature_px=r["mid"][i], pairs=r["flow_n"][i],
                            flow_px=r["flow_median"][i], drift_px=drift[i], weak=int(missing[i]),
                            reversal=int(r["reversal_alarm"][i].sum()) if "reversal_alarm" in r else 0,
                            alarm=int(motion[i])))
    weak("flow_gap", gap)
    weak("mask_gap", q["masked"])
    if "lens_margin" in r:
        weak("lens_domain", np.min(r["lens_margin"], axis=1) < .35)
    weak("no_ice", r["layers"][:, 0] == 0)
    weak("geometry", (r["ratio"] < .03) | ~np.isfinite(r["ratio"]) | ~np.isfinite(r["p95"]))
    if "x_weak" in r:
        weak("horizontal", r["x_weak"].astype(bool))
    weak("unreadable", seen < expected)
    weak("missing_in_fit", missed > 0)
    weak("no_blue", (expected > 0) & ~np.isfinite(rails["top"]))
    status = ["check" if bad else "weak" if low else "clear" for bad, low in zip(reasons, warnings)]
    frames = [dict(shot=k, mount=mount, pts=pts[i], status=status[i], alarms="|".join(sorted(reasons[i])),
                   gaps="|".join(sorted(warnings[i])), p95_px=r["p95"][i], ice_rows=r["layers"][i, 0],
                   eligible=int(q["eligible"][i]), searched=expected[i], reread=seen[i],
                   missed=missed[i], blue_px=rails["top"][i], yellow_px=rails["bottom"][i],
                   blue_n=rails["top_count"][i], yellow_n=rails["bottom_count"][i]) for i in range(n)]
    counts = dict(exposures=n, intervals=len(between), weak=status.count("weak"), check=status.count("check"),
                  clear=status.count("clear"), any_gap=sum(bool(z) for z in warnings), motion=int(motion.sum()),
                  searched=int((expected > 0).sum()), reread=int((seen > 0).sum()), missed=int((missed > 0).sum()),
                  paired=int(((seen > 0) & np.isfinite(rails["top"])).sum()),
                  ice_runs=sum(v["reason"] == "ice_vs_blue" for v in windows))
    if "bands" in q:
        counts.update(tip_pairs=len(q.get("tip_pairs", ())), tip_runs=sum(v["reason"] == "ring_tips" for v in windows),
                      contour_trials=len(q["bands"]), contour_reads=int((q["bands"][:, 2] == 0).sum()),
                      contour_runs=sum(v["reason"] == "ring_contour" for v in windows))
    if "lens_margin" in r:
        counts["lens_risk"] = int((np.min(r["lens_margin"], axis=1) < .35).sum())
    counts["reversals"] = sum(v["reason"] == "reversal" for v in windows)
    return counts, frames, between, windows, details


def check(w, k, info, cfg, previous, dest=None):
    from .ptz_ring_check import contour_rows
    a, _, c = packet(w, k)
    f = field(w)
    review = w["out"]/"review"
    replay = review/(k+".npz")
    sha = digest(w["out"]/w["solution"]/(k+".npz"))
    require(sha == info["camera_sha256"] and digest(replay) == info["replay_sha256"]
            and digest(w["out"]/(k+"_source.npz")) == str(a["profiles_sha256"]), k+" changed visual inputs")
    with np.load(replay) as z:
        require(np.array_equal(c.pts, z["pts"]) and str(z["camera_sha256"]) == sha, "visual replay")
        r = {h:z[h] for h in ("pts", "layers", "p95", "ratio", "x_weak", "mid", "status", "flow_n",
                               "flow_median", "slow_steps", "slow_drift", "reversal_alarm", "reversal_delta") if h in z}
        if len(c.rig) == 43:
            from ..session.ptz_resection import lens_domain
            # Exposure, top and bottom rows, then each in-shot midpoint.
            zoom = np.exp(z["ptz"][:, :, 2])
            r["lens_margin"] = lens_domain(c.rig, zoom.ravel())[0].reshape(zoom.shape)
    if "flanks_sha256" in a:
        from .ptz_ice import extra_rows
        extra_rows(w, k, a, "flanks")
        require(house_policy(w)[0], "missing visual ring policy")
    q, a_rail = source_scan(w, k, f, c, cfg)
    ledger = (dest or review/"visual")/(k+".npz")
    save_scan(ledger, q, a_rail, camera_sha256=sha, source_sha256=w["source_sha256"],
              field_sha256=w["field"], mask_sha256=digest(w["mask"]), tb_clock=w["tb"],
              policy_sha256=cfg["sha256"] if cfg else "")
    counts, tables = assess(w, k, f, a, q, a_rail, r, previous)
    print(k, "visual", counts, flush=True)
    counts.update(ledger=record(ledger), camera=sha)
    return counts, tables


def assess(w, k, f, a, q, a_rail, r, previous):
    from .ptz_ring_check import contour_rows
    n = len(r["pts"])
    fitted = {}
    for label in q["labels"]:
        pid = next(i for i, p in enumerate(f.paths.values()) if p["label"] == label)
        fitted[label] = np.bincount(a["frame"][a["path"] == pid], minlength=n) > 0
    counts, *tables = diagnose(k, w["shots"][k]["mount"], q, rails_by_frame(a_rail, n),
                               fitted, r, previous)
    tables.append(list(contour_rows(k, q)))
    return counts, tables


def print_support(review, summary, step):
    """Index re-decoded words separately from fitted strokes, in the same image zone."""
    from collections import defaultdict
    from collections import deque
    words, zones = defaultdict(list), defaultdict(list)
    history = {}
    lookback = summary.get("print_groups", {}).get("lookback_frames", 1)
    for name in ("print_groups.csv", "print_regions.csv"):
        if name not in summary["evidence"]:
            continue
        path = review/name
        require(digest(path) == summary["evidence"][name]["sha256"], "changed "+name)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["shot"], int(row["pts"]), row["label"]
                is_word = name == "print_groups.csv"
                if is_word:
                    if row["selected"] != "True" or row["status"] != "ok":
                        continue
                    zone = int(float(row["x"])//480)
                    identity = (row["word"], row["part"])
                else:
                    zone = int(row["zone"])
                    identity = (zone,)
                ledger = words if is_word else zones
                for axis in ("x", "y"):
                    if not is_word and int(row["n"+axis]) < 5:
                        continue
                    signal = "d"+axis
                    value = float(row[signal])
                    if not np.isfinite(value):
                        continue
                    ledger[key+(signal,)].append((zone, value))
                    seq = history.setdefault((key[0], key[2], identity, axis), deque(maxlen=lookback))
                    if seq and seq[-1][0]+step != key[1]:
                        seq.clear()
                    if seq:
                        ledger[key+("change_"+signal,)].append((zone, value-seq[0][1]))
                    seq.append((key[1], value))
    return words, zones


def print_verdict(row, step, words, zones):
    """Short or unsupported changes stay in the evidence table for another reader."""
    parts = row["material"].split("/")
    if len(parts) == 4:
        return "word" if row["exposures"] >= 3 else "brief_word"
    if len(parts) != 3 or not parts[1].isdigit():
        return "unresolved"
    label, zone, signal = parts
    zone = int(zone)
    count, across, stable = 0, 0, 0
    for stamp in range(int(row["first_pts"]), int(row["last_pts"])+1, step):
        key = row["shot"], stamp, label, signal
        offsets = zones.get(key, ())
        v = next((d for z,d in offsets if z == zone and np.isfinite(d)), None)
        if v is None or abs(v) < 3.:
            continue
        at = [d for z,d in words.get(key, ()) if z == zone]
        count += any(abs(d) >= 3. and d*v > 0. for d in at)
        stable += bool(at) and all(abs(d) <= 2. for d in at)
        across += any(z != zone and abs(d) >= 3. and d*v > 0. for z,d in offsets)
    if count >= 2:
        return "local_word"
    if stable >= 2:
        return "word_disagrees"
    if across >= 3 and row["exposures"] >= 5:
        return "two_zones"
    return "brief_stroke" if row["exposures"] < 5 else "stroke_only"


def triage(windows, step, support):
    """Make a short queue without declaring any unsupported window correct.

    Keep every check in the ledger. Only union actual overlapping support
    of the same class in a shot. Do not bridge an unreadable exposure.
    """
    checks = []
    groups = {}
    for row in windows:
        if row["level"] != "check":
            continue
        code = row["reason"]
        material = row["material"].split("/")[0]
        family = code
        decision = "native"
        if code == "print":
            family = "print/"+material
            decision = print_verdict(row, step, *support)
        elif code == "fit":
            family = "fit/"+material
            decision = ("sustained_tail" if row["exposures"] >= 10 and abs(row["peak_px"]) >= 10.
                        else "fit_only")
        elif code == "row_p95":
            decision = "sustained_tail"
        elif code in ("ice_vs_blue", "ice_offset"):
            family = "ice/"+row["material"]
        elif code in ("ring_shift", "ring_width", "ring_contour", "ring_tips"):
            family = "ring/"+material.rsplit(":", 1)[0]
        elif code in ("flow", "drift"):
            family = "motion"
        elif code == "rail_offset":
            family = "rail/"+material
        elif code == "short_side":
            family = "board"
        item = dict(row, basis=decision, case="")
        checks.append(item)
        if decision in ("native", "sustained_tail", "word", "local_word", "two_zones"):
            groups.setdefault((row["shot"], family), []).append(item)
    cases = []
    for (shot, family), group in groups.items():
        batches = []
        for row in sorted(group, key=lambda v: v["first_pts"]):
            if not batches or row["first_pts"] > last:
                batches.append([])
                last = row["last_pts"]
            batches[-1].append(row)
            last = max(last, row["last_pts"])
        for batch in batches:
            representative = max(batch, key=review_score)
            start, stop = batch[0]["first_pts"], max(v["last_pts"] for v in batch)
            # Single motion intervals retain a separate acute path.
            if family == "motion" and stop-start <= step and abs(representative["peak_px"]) < 2.:
                for item in batch:
                    item["basis"] = "isolated_motion"
                continue
            case = f"{shot}-{family}-{start}"
            for item in batch:
                item["case"] = case
            cases.append(dict(representative, first_pts=start, last_pts=stop, case=case,
                              exposures=(stop-start)//step+1, windows=len(batch),
                              peak_first_pts=representative["first_pts"], peak_last_pts=representative["last_pts"]))
    cases.sort(key=lambda r: -review_score(r))
    return cases, checks


def review_score(row):
    reason = row["reason"]
    grade = 3 if reason in ("ice_vs_blue", "ice_offset", "stripe_spacing", "ring_shift", "ring_width",
                            "ring_contour", "ring_tips") else 2 if reason in (
        "rail_offset", "short_side", "print", "drift", "flow") else 1
    if row["exposures"] < 5 and reason not in ("drift", "flow"):
        grade = 1
    return grade*min(abs(row["peak_px"]), 16.)*np.log1p(min(row["exposures"], 100))


def write_triage(dest, windows, step, review, summary):
    cases, checks = triage(windows, step, print_support(review, summary, step))
    refs = {}
    for key, rows in (("cases", cases), ("decisions", checks)):
        path = dest/(key+".csv")
        with ptz_storage.staging(path) as temp:
            csv_file(temp, rows, fields=None if rows else ["shot", "case", "basis"])
            ptz_storage.publish(temp, path)
        refs[key] = record(path)
    return cases, refs


def prioritize(windows):
    """Collapse overlapping alarms for presentation only. Preserve every native run."""
    candidates = []
    for row in windows:
        if row["level"] != "check":
            continue
        candidates.append((review_score(row), row))
    chosen = []
    for _, row in sorted(candidates, key=lambda u: -u[0]):
        if any(p["shot"] == row["shot"] and p["first_pts"] <= row["last_pts"]
               and p["last_pts"] >= row["first_pts"] for p in chosen):
            continue
        chosen.append(row)
    return chosen


def gallery(w, dest, totals, windows, cases):
    """A short queue, one source and one native projection per representative exposure."""
    from html import escape
    from .ptz_inputs import frames
    from .ptz_reconstruction import render

    items = prioritize(windows)
    short = []
    for r in cases:
        if sum(x["mount"] == r["mount"] for x in short) >= 2:
            continue
        if any(x["shot"] == r["shot"] for x in short):
            continue
        short.append(r)
    text = {"ice_vs_blue": "冰面相对蓝条", "ice_offset": "冰面投影", "rail_offset": "围挡边缘",
            "ring_shift": "靶圈两端同向偏移", "ring_width": "靶圈两端间距",
            "ring_contour": "靶圈整带横移",
            "stripe_spacing": "同列带心间距",
            "short_side": "短边材料", "print": "广告局部", "flow": "背景位移",
            "drift": "局部累积漂移", "fit": "材料残差", "row_p95": "整帧 P95"}
    page = ["""<!doctype html><html lang="zh"><meta charset="utf-8"><title>原画复核</title>
<style>body{background:#101b24;color:#e7eff3;font:16px/1.65 system-ui;margin:3% 5%;max-width:1920px}
a,b{color:#8ce1c9}span{color:#ffcc83}section{margin-top:2em}img{display:block;width:100%}
label{cursor:pointer}input:checked~.source,input:not(:checked)~.overlay{display:none}</style>"""]
    page.append(f'<h1>{escape(w["scope"]["programme_id"])} · 原画复核</h1>')
    page.append(f'<p>{totals["exposures"]} 次曝光，{totals["intervals"]} 个镜内间隔。'
                f'其中 {totals["reread"]} 次重新读到浅角冰面，{totals["paired"]} 次能同时比较蓝条。'
                f'有 {totals["any_gap"]} 次至少一项支持不足，{totals["check"]} 次触发检查，两类可能重叠。</p>')
    page.append('<p>下方优先展示跨镜头的持续偏差。勾选可切换同一曝光的原画和投影。'
                '差值为原画读数减投影。纵差为正表示投影偏高，靶圈横移为正表示实测靠右，'
                '直径差为正表示实测较宽。蓝条取外侧蓝色过渡。'
                '弱支持、未测和冲突均保留在明细。</p>')
    page.append(f'<p>优先复核 {len(cases)} 段。短时读数、局部笔画与字组冲突保留在分流明细。'
                '同列带心间距按第一条线的纵差减去第二条线的纵差计算。每段显示一个代表性峰值。</p>')
    page.append('<a href="cases.csv">优先复核</a> · <a href="decisions.csv">分流明细</a> · ')
    if totals.get("contour_trials"):
        page.append(f'<a href="contours.csv">靶圈整带 {totals["contour_reads"]} / '
                    f'{totals["contour_trials"]} 次通过</a> · ')
    page.append(' · '.join(f'<a href="{key}.csv">{title}</a>' for key,title in
                (("windows","全部区间"),("exposures","曝光"),("intervals","帧间"),
                 ("materials","带心和分弧"),("priority","去重队列"))))
    csv_file(dest/"priority.csv", items, fields=list(windows[0]) if windows else ["shot"])
    evidence = {"priority": record(dest/"priority.csv")}
    for index, row in enumerate(short):
        k, stamp = row["shot"], row["peak_pts"]
        _, _, c = packet(w, k)
        j = np.searchsorted(c.pts, stamp)
        require(c.pts[j] == stamp, "gallery address")
        (_, source, _), = frames(w, c.pts[j:j+1], bgr=True)
        projection = render(w, field(w), c, j, source.copy(), k)[:, :source.shape[1]]
        seconds = int(stamp)*w["tb"][0]/w["tb"][1]
        page.append(f'<section><b>{escape(k)} · {escape(row["mount"])} · '
                    f'{int(seconds//60):02d}:{seconds%60:06.3f} · PTS {stamp}</b>　'
                    f'{text[row["reason"]]} {escape(row["material"])}　'
                    f'<span>{row["peak_px"]:+.2f} px · {row["exposures"]} 帧</span><br>'
                    '<label><input type="checkbox"> 显示投影')
        for name, im in (("source", source), ("overlay", projection)):
            path = dest/f"case{index+1}_{name}.jpg"
            require(cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 96]), "visual still")
            evidence[path.name] = record(path)
            page.append(f'<img class="{name}" src="{path.name}" alt="{name}">')
        page.append('</label></section>')
    (dest/"index.html").write_text("".join(page)+"</html>", encoding="utf-8")
    evidence["gallery"] = record(dest/"index.html")
    return evidence


def run(w, args):
    require(not args.shot, "visual report requires the complete programme")
    root = w["out"]/"review"
    dest = root/"visual"
    dest.mkdir(exist_ok=True)
    report = root/"summary.json"
    original = digest(report)
    summary = read(report)
    require(summary.get("marking_depth_mm", 0.) == w.get("marking_depth_mm", 0.)
            and summary["config_sha256"] == w["config_sha256"] and summary["scope_sha256"] == w["scope_sha256"]
            and summary["source_sha256"] == w["source_sha256"] and summary["geometry_sha256"] == w["field"]
            and list(summary["shots"]) == list(w["shots"]) and summary["held_out"] == 0, "review binding")
    cfg = policy(w)
    history = prior_alerts(root, summary)
    with np.load(w["mask"]) as z:
        require(str(z["source_sha256"]) == w["source_sha256"], "foreign mask")
    with ProcessPoolExecutor(min(args.workers, len(w["shots"]))) as pool:
        tasks = {k:pool.submit(check, w, k, summary["shots"][k], cfg, history.get(k, ())) for k in w["shots"]}
        results = {k:t.result() for k,t in tasks.items()}
    keys = {key for counts,_ in results.values() for key in counts} - {"ledger", "camera"}
    totals = {key:sum(v[0].get(key, 0) for v in results.values()) for key in sorted(keys)}
    require(totals["exposures"] == summary["exposures"] and
            totals["intervals"] == summary["exposures"]-len(results) and original == digest(report),
            "incomplete or changed review")
    evidence = {}
    names = ["exposures", "intervals", "windows", "materials"]
    if totals.get("contour_trials"):
        names.append("contours")
    for i, name in enumerate(names):
        rows = [row for _, tables in results.values() for row in tables[i]]
        if name == "windows":
            rows.sort(key=lambda v: (v["level"], -v["exposures"], -abs(v["peak_px"] or 0)))
            cases, refs = write_triage(dest, rows, w["step"], root, summary)
            evidence.update(refs)
            totals["cases"] = len(cases)
            evidence.update(gallery(w, dest, totals, rows, cases))
        path = dest/(name+".csv")
        with ptz_storage.staging(path) as tmp:
            csv_file(tmp, rows)
            ptz_storage.publish(tmp, path)
        evidence[name] = record(path)
    save_json(dest/"summary.json", dict(schema="rinkspace.ptz-visual/1", programme=w["scope"]["programme_id"],
              marking_depth_mm=w.get("marking_depth_mm", 0.),
              report_sha256=original, policy=cfg, time_base=w["tb"], totals=totals, evidence=evidence,
              shots={k:v[0] for k,v in results.items()}))
    print("visual", totals, dest, flush=True)


def compare_shot(w, job):
    """Evaluate the two fixed cameras from the same initial station in each ledger."""
    from .ptz_geometry import residuals, rows
    from .ptz_inputs import cameras
    from .ptz_replay import motion
    cv2.setNumThreads(1)
    k = job["shot"]
    f = field(w)
    data, _, current = packet(w, k)
    old = cameras(job)[0]
    require(w["source_sha256"] == job["source_sha256"] and w["field"] == job["field"]
            and w["tb"] == job["tb"] and w["shots"][k]["mount"] == job["mount"]
            and job["epoch"] == w["scope"]["rig_bindings"][job["mount"]]["installation_id"]
            and np.array_equal(current.pts, old.pts) and field(job).keys == f.keys, "unpaired camera trial")
    archive = rows(job["packet"], job, job["roles"], f, current.pts)
    result = {}
    for name, ledger in (("new_rows", data), ("archive_rows", archive)):
        take = ledger["keep"]
        require((ledger["path"][take] >= 0).all(), k+" unmodelled material")
        errors = []
        for scene,c in ((field(job),old), (f,current)):
            z = residuals(scene, ledger, c, guard_print="normal" in ledger, guard_ring=True)
            errors.append(z["err"][take])
        result[name] = np.column_stack(errors)
    result["flow"] = np.column_stack([motion(w, k, c, f)["flow_median"] for c in (old, current)])
    print(k, "compared", len(result["new_rows"]), len(result["archive_rows"]), "intervals",
          len(result["flow"]), flush=True)
    return result


def paired_stats(k, source, arr):
    good = np.isfinite(arr).all(axis=1)
    row = dict(shot=k, source=source, total=len(arr), paired=int(good.sum()),
               archive_invalid=int((~np.isfinite(arr[:, 0])).sum()),
               new_invalid=int((~np.isfinite(arr[:, 1])).sum()))
    for key, values in zip(("archive", "new"), arr[good].T):
        if len(values):
            row[key+"_p95"] = np.percentile(abs(values), 95)
            row[key+"_rms"] = np.sqrt(np.mean(values**2))
            row[key+"_over_10"] = int((abs(values) > 10).sum())
    return row


def compare(w, args):
    """Optional post-fit comparison. Never open archived target records during a cold run."""
    from .ptz_inputs import plan
    require(not args.shot, "compare the whole programme")
    folder = w["out"]/"review"
    report = read(folder/"summary.json")
    require(report.get("marking_depth_mm", 0.) == w.get("marking_depth_mm", 0.)
            and report["config_sha256"] == w["config_sha256"] and report["scope_sha256"] == w["scope_sha256"]
            and report["held_out"] == 0 and list(report["shots"]) == list(w["shots"])
            and "registered_observations" not in report, "expected completed independent reconstruction")
    for k in w["shots"]:
        require(report["shots"][k]["camera_sha256"] == digest(w["out"]/w["solution"]/(k+".npz")),
                k+" changed solution")
    jobs = plan(w["job"], programme=w["scope"]["programme_id"])
    require([j["shot"] for j in jobs] == list(w["shots"]), "different archive cuts")
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        results = list(pool.map(compare_shot, [w]*len(jobs), jobs))
    records = [paired_stats(j["shot"], tag, arr) for j, result in zip(jobs, results)
               for tag, arr in result.items()]
    for tag in results[0]:
        records.append(paired_stats("all", tag, np.concatenate([r[tag] for r in results])))
    csv_file(folder/"comparison.csv", records)
    save_json(folder/"comparison.json", dict(summary=record(folder/"summary.json"),
              marking_depth_mm=w.get("marking_depth_mm", 0.),
              reference_sha256=jobs[0]["camera_sha256"],
              archive_packets={j["shot"]:j["packet_sha256"] for j in jobs},
              evidence=record(folder/"comparison.csv"), totals=records[-len(results[0]):]))
