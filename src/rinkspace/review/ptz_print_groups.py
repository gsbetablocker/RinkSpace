"""Independent native-luma readings of named print regions on a frozen board.

The navigation pass supplies a search area, never an observation. Replay
projects from the finished camera and searches the source again from scratch.
"""
from __future__ import annotations

import cv2
import numpy as np

from .ptz_geometry import field
from .ptz_inputs import digest, frames, read, require
from .ptz_observations import occluders
from .ptz_profiles import footprint
from .ptz_reconstruction import seed_camera
from .ptz_short_side import locate
from ..session.ptz_experiment import save_arrays

# One candidate per visible span, including failed tests and redundant probes.
READING = np.dtype([
    ("frame", "i4"), ("label", "U32"), ("word", "U32"), ("part", "U32"),
    ("status", "U24"), ("selected", "?"), ("path", "i4"), ("station", "f8"),
    ("x", "f8"), ("y", "f8"), ("width", "f8"), ("height", "f8"),
    ("dx", "f8"), ("dy", "f8"), ("ncc", "f8"), ("gap", "f8"), ("contrast", "f8"),
    ("dx2", "f8"), ("dy2", "f8"), ("ncc2", "f8"), ("gap2", "f8"),
    ("blur", "i4"), ("blur2", "i4"), ("initial_dx", "f8"), ("initial_dy", "f8"),
    ("initial_ncc", "f8"), ("initial_gap", "f8")])
PROFILE_BASE = 2_000_000_000


def settings(w):
    p = w["job"].parent/"ptz_print_groups.json"
    if not p.is_file():
        return None
    spec = read(p)
    if spec["field_sha256"] != w["field"]:
        return None
    require(spec["schema"] == "rinkspace.ptz-print-groups/1" and spec["plates"]
            and min(spec["alarm_px"], spec["jump_px"], spec["min_spread_px"], spec["min_pitch_px"]) > 0,
            "print policy")
    labels = set()
    for plate in spec["plates"]:
        for label in plate["labels"]:
            require(label not in labels and 0 < len(label) <= 32, "duplicate print plate")
            labels.add(label)
        seen, paths = set(), set()
        for word in plate["words"]:
            units = word["units"]
            require(1 <= word["min_units"] <= len(units) and "".join(units) == word["name"]
                    and word["name"] not in seen and len(word["name"]) <= 32, "print units")
            seen.add(word["name"])
            for unit, loops in units.items():
                require(unit and loops and len(set(loops)) == len(loops) and not paths.intersection(loops),
                        "overlapping print sources")
                paths.update(loops)
            require(set(word.get("edge_units", [])) <= set(units) and
                    ("last" not in word or "tail" in word), "unknown isolated print")
            for tail in (word[key] for key in ("tail", "last") if key in word):
                a, b = tail["cuts"]
                require(0 < a < b < 1 and tail["anchor"] in units[tail["unit"]]
                        and tail["name"] not in units and 0 < len(tail["name"]) <= 32, "partial print")
    return dict(spec, sha256=digest(p))


def templates(f, spec):
    """Bind loops to one installation. Holes and outer contours travel together."""
    words, points = [], []
    offset = 0
    for plate in spec["plates"]:
        for label in plate["labels"]:
            paths = {key.split("::", 1)[-1]:(i, key, p) for i, (key, p) in enumerate(f.paths.items())
                     if p["label"] == label and p["kind"] == 8}
            for word in plate["words"]:
                entries = {}
                for unit, names in word["units"].items():
                    entries[unit] = []
                    for name in names:
                        require(name in paths, (label, name, "print missing"))
                        pid, key, path = paths[name]
                        xy = np.asarray(path["vertices"])
                        require(len(xy) >= 4 and np.linalg.norm(xy[0]-xy[-1]) < 1.e-5, "open print")
                        poly = cv2.approxPolyDP(xy.astype("f"), .000024, True)[:, 0].astype(float)
                        require(len(poly) >= 3, "degenerate print")
                        xyz = np.asarray(f.core.board_points(f.board, poly[:, 0], poly[:, 1]))
                        # Anchor translation at an actual segment near the centre of the contour.
                        knots = np.asarray(path["knots"])
                        use = np.flatnonzero(np.diff(knots) > 1.e-8)
                        mid = .5*(xy.max(0)+xy.min(0))
                        j = use[np.linalg.norm(xy[use]-mid, axis=1).argmin()]
                        station = .5*(knots[j]+knots[j+1])
                        point = f.at(key, np.array([station]))[0]
                        points.extend([xyz, point])
                        entries[unit].append((name, pid, station, slice(offset, offset+len(xyz)),
                                              offset+len(xyz)))
                        offset += len(xyz)+1
                words.append((label, plate["light"], word, entries))
    return words, np.vstack(points)


def visible_runs(valid, minimum):
    """Longest contiguous legible spans first. Do not bridge occlusions."""
    ids = np.flatnonzero(valid)
    runs = np.split(ids, np.flatnonzero(np.diff(ids) > 1)+1)
    return sorted([r for r in runs if len(r) >= minimum], key=len, reverse=True)


def candidate(i, label, word, part, status):
    row = np.zeros((), READING)
    for key in READING.names:
        if READING[key].kind == "f":
            row[key] = np.nan
    row["frame"], row["label"], row["word"], row["part"] = i, label, word, part
    row["status"], row["path"] = status, -1
    return row[()]


def blur_pair(y, v, split, hide, light, motion, initial):
    """Only recover a distinct peak stable under two plausible horizontal blurs."""
    dx, dy = np.abs(motion)
    if not np.isfinite(motion).all() or dx < 9 or dy > .18*dx:
        return None
    trials = []
    for width in range(9, min(38, int(dx*1.2)+2), 4):
        if width < .45*dx:
            continue
        r = locate(y, v, split, hide, radius=34, light=light, smear=width)
        if r and r[-1] and r[2] >= max(.78, initial[2]+.07):
            trials.append((width, r))
    if len(trials) < 2:
        return None
    trials.sort(key=lambda pair:-pair[1][2])
    a, b = trials[:2]
    if abs(a[0]-b[0]) > 4 or np.linalg.norm(np.subtract(a[1][:2], b[1][:2])) >= .7:
        return None
    return a, b


def measure(row, y, uv, loops, hide, light, tail=None, motion=None):
    polys = [uv[p[3]] for p in loops]
    v = np.vstack(polys)
    if not np.isfinite(v).all():
        return row
    lo, hi = v.min(0), v.max(0)
    centre = .5*(lo+hi)
    cut = 0.
    if tail:
        cut = tail["cuts"][0]
        lo[0] = np.floor(lo[0]+cut*(hi[0]-lo[0]))
        centre = .5*(lo+hi)
    row["width"], row["height"] = hi-lo
    if min(*lo, *([1919, 1079]-hi)) < 9 or min(hi-lo) < 9 or hi[0]-lo[0] < 12:
        row["status"] = "crop_or_small"
        return row
    if footprint(centre[None], .5*(hi-lo)+3, hide)[0]:
        row["status"] = "occluded"
        return row
    # A hole can serve as a station, but is never matched by itself.
    choices = [p for p in loops if p[0] == tail["anchor"]] if tail else loops
    _, pid, st, _, idx = min(choices, key=lambda p:np.linalg.norm(uv[p[4]]-centre))
    row["path"], row["station"] = pid, st
    row["x"], row["y"] = uv[idx]
    if not np.isfinite(uv[idx]).all() or (tail and uv[idx, 0] < lo[0]):
        row["status"] = "anchor_hidden"
        return row
    split = np.cumsum(list(map(len, polys)))[:-1]
    result = locate(y, v, split, hide, radius=20 if tail else 34, light=light, crop_left=cut)
    if result is None:
        row["status"] = "no_peak"
        return row
    row["initial_dx"], row["initial_dy"], row["initial_ncc"], row["initial_gap"] = result[:4]
    if not result[-1] and not tail and motion is not None and result[4] >= 8:
        match = blur_pair(y, v, split, hide, light, motion, result)
        if match:
            (row["blur"], result), (row["blur2"], z) = match
            row["dx2"], row["dy2"], row["ncc2"], row["gap2"] = z[:4]
    row["dx"], row["dy"], row["ncc"], row["gap"], row["contrast"], ok = result
    if not ok:
        row["status"] = ("weak" if result[2] < .54 else "ambiguous" if result[3] < .09 else
                         "low_contrast" if result[4] < 8 else "shift_occluded")
        return row
    if tail:
        z = locate(y, v, split, hide, radius=20, light=light, crop_left=tail["cuts"][1])
        row["status"] = "crop_disagreement"
        if z is None:
            return row
        row["dx2"], row["dy2"], row["ncc2"], row["gap2"] = z[:4]
        if (not z[-1] or min(result[2], z[2]) <= .72 or min(result[3], z[3]) <= .10
                or np.linalg.norm(np.subtract(z[:2], result[:2])) >= .6):
            return row
    row["status"] = "ok"
    return row


def probe(i, y, uv, hide, template, previous=None):
    label, light, word, units = template
    names = list(units)
    visible = []
    reason = "outside"
    for loops in units.values():
        v = uv[loops[0][3]]
        if not np.isfinite(v).all():
            visible.append(False)
            continue
        lo, hi = v.min(0), v.max(0)
        good = (lo >= 9).all() and (hi < [1911, 1071]).all()
        if (hi > 0).all() and (lo < [1920, 1080]).all():
            reason = "clipped"
        if good and footprint(((lo+hi)/2)[None], (hi-lo)/2+4, hide)[0]:
            good, reason = False, "occluded"
        visible.append(good)
    spans = [[names[j] for j in ids] for ids in visible_runs(visible, word["min_units"])]
    if not spans and sum(visible) == 1 and names[visible.index(True)] in word.get("edge_units", []):
        spans.append([names[visible.index(True)]])
    tail = word.get("tail")
    if tail and visible[names.index(tail["unit"])] and [tail["unit"]] not in spans:
        # A stable subword is also a useful independent alarm during full visibility.
        spans.append([tail["unit"]])
    readings = []
    for span in spans:
        loops = [p for key in span for p in units[key]]
        row = candidate(i, label, word["name"], "".join(span), reason)
        j = loops[0][4]
        motion = uv[j]-previous[j] if previous is not None else None
        readings.append(measure(row, y, uv, loops, hide, light, motion=motion))
    if tail and not visible[names.index(tail["unit"])]:
        loops = units[tail["unit"]]
        v = uv[loops[0][3]]
        if np.isfinite(v).all() and v[:, 0].min() < 9 < v[:, 0].max():
            row = candidate(i, label, word["name"], tail["name"], reason)
            readings.append(measure(row, y, uv, loops, hide, light, tail))
            if readings[-1]["status"] == "crop_or_small" and "last" in word:
                last = word["last"]
                row = candidate(i, label, word["name"], last["name"], reason)
                readings.append(measure(row, y, uv, units[last["unit"]], hide, light, last))
    if not readings:
        return [candidate(i, label, word["name"], "", reason)]
    # Only one displacement per physical word. Never add overlapping evidence twice.
    for r in readings:
        if r["status"] == "ok":
            r["selected"] = True
            break
    return readings


def qualify(readings, minimum):
    """Keep under-resolved matches for inspection. Verify lone letters at a handoff."""
    support = {}
    for r in readings:
        if r["status"] != "ok":
            continue
        if r["width"] < len(r["part"])*minimum:
            r["selected"], r["status"] = False, "under_resolved"
        elif r["selected"] and len(r["part"]) > 1:
            support[r["label"], r["word"], r["frame"]] = r
    for r in readings:
        if r["status"] != "ok" or len(r["part"]) != 1:
            continue
        i = int(r["frame"])
        near = (support.get((r["label"], r["word"], i+dt)) for dt in range(-6, 7) if dt)
        if (r["ncc"] < .82 or r["gap"] < .14 or r["width"] < 20 or
                not any(v is not None and r["part"] in v["part"] and
                        abs(r["dx"]-v["dx"]) <= 3. and abs(r["dy"]-v["dy"]) <= 2. for v in near)):
            r["selected"], r["status"] = False, "unconfirmed_edge"
    return readings


def scan(w, k, camera):
    cv2.setNumThreads(1)
    f = field(w)
    words, xyz = templates(f, w["print_groups"])
    boxes, _ = occluders(w, camera.pts)
    readings = []
    previous = None
    for i, planes, _ in frames(w, camera.pts):
        p = camera.project(f.core, np.full(len(xyz), i), xyz)
        uv = np.where(p["status"][:, None] == 0, p["uv"], np.nan)
        hide = w["hud"]+boxes[i]
        for template in words:
            readings.extend(probe(i, planes[0], uv, hide, template, previous))
        previous = uv
    return qualify(np.asarray(readings, dtype=READING), w["print_groups"]["min_pitch_px"])


def binding(w, k):
    return dict(policy_sha256=w["print_groups"]["sha256"], field_sha256=w["field"],
                reader_version=2,
                seed_sha256=digest(w["out"]/(k+"_seed.npz")), mask_sha256=digest(w["mask"]),
                source_sha256=w["source_sha256"], hud=np.asarray(w["hud"]))


def evidence(w, k, c):
    with np.load(w["out"]/(k+"_groups.npz")) as z:
        require(all(np.array_equal(z[key], val) for key, val in binding(w, k).items())
                and np.array_equal(z["pts"], c.pts), k+" stale print groups")
        return z["readings"]


def capture(w, k):
    c = seed_camera(w, k)
    path = w["out"]/(k+"_groups.npz")
    if w.get("reuse_groups") and path.is_file():
        evidence(w, k, c)
        return
    readings = scan(w, k, c)
    save_arrays(path, pts=c.pts, readings=readings, **binding(w, k))
    print(k, "print groups", int(readings["selected"].sum()), "from", len(c.pts), flush=True)


def coverage(a, n, minimum):
    """Horizontal information only. A well located horizontal line cannot fix zoom."""
    frame = a["frame"]
    x = a["uv"][:, 0]
    nx = np.where(a["fixed"], 1., abs(a["normal"][:, 0]))
    mass = (nx*a["weight"])**2

    def total(v):
        return np.bincount(frame, v, minlength=n)

    width = total(mass)
    mean = total(mass*x)/np.maximum(width, 1.e-12)
    spread = np.sqrt(total(mass*(x-mean[frame])**2)/np.maximum(width, 1.e-12))
    left, right = total(mass*(x < 960)), total(mass*(x >= 960))
    weak = (spread < minimum) | (np.minimum(left, right) < .05*width) | (width < 1.)
    return dict(left=left, right=right, spread=spread, weak=weak,
                nx_left=total((x < 960) & (nx > .76)).astype(int),
                nx_right=total((x >= 960) & (nx > .76)).astype(int))


def allocate(a, groups, extra, extra_group, support):
    """Reserve information for the sparse flank, sharing plate and layer ceilings."""
    frame, uv, weight = a["frame"], a["uv"], a["weight"]
    t = extra["frame"]
    x = extra["x"]+extra["dx"]
    side = np.where(x < 960, support["left"][t], support["right"][t])
    sparse = support["weak"][t] & (side < .1*(support["left"][t]+support["right"][t]))
    # An ambiguous peak never earns the full span budget through scarcity.
    confidence = np.clip((extra["ncc"]-.5)/.22, .15, 1.)*np.minimum(1., extra["gap"]/.14)
    reserve = np.where(sparse, 11., 8.)*confidence
    ink = np.flatnonzero(a["family"] == 5)
    stride = max(groups.max(initial=0), extra_group.max(initial=0))+1
    code = frame[ink]*stride+groups[ink]
    fresh = t*stride+extra_group
    want = np.bincount(fresh, reserve, minlength=int(max(code.max(initial=0), fresh.max(initial=0)))+1)
    # Keep positive weight for every original reading, even with three visible words.
    added = reserve*np.minimum(1., 17./np.maximum(1., want[fresh]))
    new_mass = np.bincount(fresh, added, minlength=len(want))
    old = weight[ink]**2
    used = np.bincount(code, old, minlength=len(want))
    old *= np.minimum(1., (20.-new_mass[code])/np.maximum(used[code], 1.))
    layer = np.bincount(np.r_[frame[ink], t], np.r_[old, added])
    scale = np.minimum(1., 30./np.maximum(layer, 1.))
    result = weight.copy()
    changed = (want[code] > 0) | (scale[frame[ink]] < 1.)
    result[ink[changed]] = np.sqrt((old*scale[frame[ink]])[changed])
    return np.r_[result, np.sqrt(added*scale[t])]


def augment(w, k, f, data, fixed, crossing, group, weight, camera):
    """Append exactly the selected 2-D sites, after closing the original observations."""
    readings = evidence(w, k, camera)
    indices = np.flatnonzero(readings["selected"])
    rows = readings[indices]
    n = len(rows)
    require((rows["status"] == "ok").all() and
            len(np.unique(rows[["frame", "label", "word"]])) == n, "duplicate or failed print")
    data["groups_sha256"] = digest(w["out"]/(k+"_groups.npz"))
    labels = [p["label"] for p in f.paths.values()]
    ids = np.unique(labels, return_inverse=True)[1][rows["path"]]
    require(np.array_equal(np.asarray(labels)[rows["path"]], rows["label"]), "print material")
    if n:
        a = dict(frame=data["frame"], uv=data["uv"], normal=data["normal"], family=data["family"],
                 fixed=fixed, weight=weight)
        support = coverage(a, len(camera.pts), w["print_groups"]["min_spread_px"])
        weight = allocate(a, group, rows, ids, support)
    for key in ("frame", "path", "station"):
        data[key] = np.r_[data[key], rows[key]]
    data["family"] = np.r_[data["family"], np.full(n, 5)]
    data["radius"] = np.r_[data["radius"], np.zeros(n)]
    data["normal"] = np.vstack([data["normal"], np.zeros((n, 2))])
    data["uv"] = np.vstack([data["uv"], np.c_[rows["x"]+rows["dx"], rows["y"]+rows["dy"]]])
    require((data["profile_index"] > -PROFILE_BASE).all(), "reserved print profile range")
    data["profile_index"] = np.r_[data["profile_index"], -PROFILE_BASE-indices]
    if "depth_bin" in data:
        from .ptz_short_side import depth_bins
        bins = depth_bins(w, f, camera, rows["frame"], rows["path"], rows["station"])
        data["depth_bin"] = np.r_[data["depth_bin"], bins]
        data["trim_inferred"] = np.r_[data["trim_inferred"], np.zeros(n, bool)]
    return np.r_[fixed, np.ones(n, bool)], np.r_[crossing, np.full(n, -1, int)], np.r_[group, ids], weight


def check_groups(w, k, a):
    path = w["out"]/(k+"_groups.npz")
    require(w.get("print_groups") and "groups_sha256" in a and digest(path) == str(a["groups_sha256"]),
            k+" changed print group measurements")
    readings = evidence(w, k, seed_camera(w, k))
    idx = np.flatnonzero(readings["selected"])
    keep = a["profile_index"] <= -PROFILE_BASE
    r = readings[idx]
    require(np.array_equal(a["profile_index"][keep], -PROFILE_BASE-idx)
            and all(np.array_equal(a[key][keep], r[key]) for key in ("frame", "path", "station"))
            and a["fixed"][keep].all() and (a["family"][keep] == 5).all()
            and np.array_equal(a["uv"][keep], np.c_[r["x"]+r["dx"], r["y"]+r["dy"]]),
            k+" changed or missing print group")
    return keep


def regions(f, a, current):
    """Spatial check on ordinary stroke residuals, including untemplated artwork.

    Report a component only where three measured normals constrain it.
    These are in-fit residuals, kept distinct from image template searches.
    """
    ids = np.flatnonzero((a["family"] == 5) & ~a["fixed"])
    if not len(ids):
        return np.empty(0, REGION)
    x = a["uv"][ids, 0]
    zone = np.clip(x//480, 0, 3).astype(int)
    codes = (a["frame"][ids]*(1+a["group"].max())+a["group"][ids])*4+zone
    order = np.argsort(codes)
    runs = np.split(order, np.flatnonzero(np.diff(codes[order]))+1)
    labels = np.array([p["label"] for p in f.paths.values()])
    out = np.empty(len(runs), dtype=REGION)
    for row, ix in zip(out, runs):
        g = ids[ix]
        j = g[0]
        row["frame"], row["label"], row["zone"] = a["frame"][j], labels[a["path"][j]], zone[ix[0]]
        row["x"], row["y"] = np.mean(a["uv"][g], axis=0)
        for axis, key in enumerate(("x", "y")):
            strong = g[abs(a["normal"][g, axis]) > .76]
            row["n"+key] = len(strong)
            row["d"+key] = np.median(current["duv"][strong, axis]) if len(strong) >= 3 else np.nan
    return out


REGION = np.dtype([("frame", "i4"), ("label", "U64"), ("zone", "i4"),
                   ("x", "f8"), ("y", "f8"), ("nx", "i4"), ("ny", "i4"),
                   ("dx", "f8"), ("dy", "f8")])


def alarms(k, pts, step, spec, measurements, lookback):
    """Never join across identities, cuts, sign changes, or missing exposures."""
    result = []
    for (kind, label, word, part), seq in measurements.items():
        t = np.array([r["frame"] for r in seq], int)
        if not len(t):
            continue
        require((np.diff(t) > 0).all(), "repeated print readout")
        split = np.flatnonzero(np.diff(pts[t]) != step)+1
        for axis in ("dx", "dy"):
            delta = np.array([r[axis] for r in seq], float)
            valid = np.isfinite(delta)
            jump = np.full(len(seq), np.nan)
            # Compare identical, uninterrupted patches. A missing reading is not zero.
            for ids in np.split(np.arange(len(t)), split):
                history = []
                for j in ids:
                    if not valid[j]:
                        history.clear()
                        continue
                    if history:
                        jump[j] = delta[j]-history[0]
                    history = (history+[delta[j]])[-lookback:]
            for signal, v, threshold in ((axis, delta, spec["alarm_px"]),
                                         ("change_"+axis, jump, spec["jump_px"])):
                ix = np.flatnonzero(abs(v) > threshold)
                if not len(ix):
                    continue
                cuts = (np.diff(pts[t[ix]]) != step) | (np.diff(np.sign(v[ix])) != 0)
                for run in np.split(ix, np.flatnonzero(cuts)+1):
                    j = run[np.argmax(abs(v[run]))]
                    result.append(dict(shot=k, kind=kind, label=label, word=word, part=part,
                        signal=signal, first_pts=pts[t[run[0]]], last_pts=pts[t[run[-1]]],
                        count=len(run), peak_pts=pts[t[j]], peak=v[j], median=np.median(v[run]),
                        x=seq[j]["x"], y=seq[j]["y"]))
    return result


def save_review(w, k, c, f, a, current):
    spec = w["print_groups"]
    dest = w["out"]/"review"
    reads = scan(w, k, c)
    patches = regions(f, a, current)
    sup = coverage(a, len(c.pts), spec["min_spread_px"])
    raw = a["profile_index"] > -PROFILE_BASE
    stroke = coverage({key:a[key][raw] for key in ("frame", "uv", "fixed", "normal", "weight")},
                      len(c.pts), spec["min_spread_px"])
    peak = np.zeros(len(c.pts))
    good = reads["status"] == "ok"
    np.maximum.at(peak, reads["frame"][good], abs(reads["dx"][good]))
    save_arrays(dest/(k+"_groups.npz"), pts=c.pts, readings=reads, regions=patches,
                policy_sha256=spec["sha256"], groups_sha256=a["groups_sha256"],
                camera_sha256=digest(w["out"]/w["solution"]/(k+".npz")))
    return dict(x_spread=sup["spread"], x_weak=sup["weak"], x_left=sup["left"], x_right=sup["right"],
                x_weak_without_groups=stroke["weak"], x_spread_without_groups=stroke["spread"],
                print_peak_x=peak, print_hits=np.bincount(reads["frame"][good], minlength=len(c.pts)))


def support_rows(k, pts, initial, replay, weak):
    """Pair by physical word, even when the readable span or admission changes."""
    def selected(records):
        return {(r["frame"], r["label"], r["word"]):r for r in records if r["selected"]}
    before, after = selected(initial), selected(replay)
    for key in sorted(before.keys() | after.keys()):
        i, label, word = key
        b, r = before.get(key), after.get(key)
        yield dict(shot=k, pts=pts[i], label=label, word=word, x_weak=int(weak[i]),
                   fit_part=b["part"] if b is not None else "", read_part=r["part"] if r is not None else "",
                   fit_blur=b["blur"] if b is not None else None,
                   status="gained" if b is None else "lost" if r is None else
                          "same" if b["part"] == r["part"] else "changed",
                   dx=r["dx"] if r is not None else None, dy=r["dy"] if r is not None else None)


def summarize(w, result):
    from collections import defaultdict
    from .ptz_report import csv_file
    from .ptz_replay import record
    dest = w["out"]/"review"
    keys = [k for k, info in result["lineage"].items() if "groups" in info["files"]]
    if not keys:
        return
    require(keys == list(w["shots"]), "incomplete print review")
    spec = w["print_groups"]
    lookback = max(1, round(.2*w["tb"][1]/(w["step"]*w["tb"][0])))
    rows, local, alerts, missing, weak, prior = [], [], [], 0, 0, 0
    support = []
    for k in keys:
        path = dest/(k+"_groups.npz")
        with np.load(path) as z, np.load(dest/(k+".npz")) as q:
            pts, reads, patches = z["pts"], z["readings"], z["regions"]
            require(str(z["policy_sha256"]) == spec["sha256"]
                    and str(z["groups_sha256"]) == result["lineage"][k]["files"]["groups"]
                    and str(z["camera_sha256"]) == result["shots"][k]["camera_sha256"]
                    and np.array_equal(pts, q["pts"])
                    and np.array_equal(np.unique(reads["frame"]), np.arange(len(pts))), "stale print replay")
            weak += int(q["x_weak"].sum())
            prior += int(q["x_weak_without_groups"].sum())
            with np.load(w["out"]/(k+"_groups.npz")) as z0:
                support.extend(support_rows(k, pts, z0["readings"], reads, q["x_weak"]))
        result["evidence"][path.name] = record(path)
        by_region = defaultdict(list)
        for r in reads:
            if r["status"] == "outside":
                continue
            item = dict(shot=k, pts=pts[r["frame"]])
            for key in READING.names:
                v = r[key].item()
                item[key] = None if isinstance(v, float) and not np.isfinite(v) else v
            rows.append(item)
            if r["status"] == "ok":
                by_region["template", r["label"], r["word"], r["part"]].append(r)
            else:
                missing += 1
        for r in patches:
            entry = dict(shot=k, pts=pts[r["frame"]], **{key:r[key] for key in REGION.names})
            local.append(entry)
            by_region["strokes", r["label"], "", str(r["zone"])].append(r)
        alerts.extend(alarms(k, pts, w["step"], spec, by_region, lookback))
    alerts.sort(key=lambda r:(r["kind"] != "template", -r["count"], -abs(r["peak"])))
    for name, data, fields in [
        ("print_groups", rows, ["shot", "pts", *READING.names]),
        ("print_support", support, ["shot", "pts", "label", "word", "x_weak", "fit_part", "read_part",
                                    "fit_blur", "status", "dx", "dy"]),
        ("print_regions", local, ["shot", "pts", *REGION.names]),
        ("print_alerts", alerts, ["shot", "kind", "label", "word", "part", "signal", "first_pts",
                                  "last_pts", "count", "peak_pts", "peak", "median", "x", "y"])]:
        file = dest/(name+".csv")
        csv_file(file, data, fields=fields)
        result["evidence"][file.name] = record(file)
    result["print_groups"] = dict(policy=spec, lookback_frames=lookback,
        fixed_rows=sum(r["print_groups"] for r in result["lineage"].values()),
        support={key:sum(row["status"] == key for row in support) for key in ("same", "changed", "lost", "gained")},
        blurred=sum(bool(row["fit_blur"]) for row in support),
        under_resolved=sum(row["status"] == "under_resolved" for row in rows),
        x_weak_without_groups=prior, x_weak=weak, matched=len(rows)-missing, failed=missing, tiles=len(local),
        alerts=len(alerts), template_alerts=sum(r["kind"] == "template" for r in alerts))
