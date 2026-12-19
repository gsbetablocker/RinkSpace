"""Independent grid coverage and measurements on the original presentation clock."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import numpy as np

from .ptz_inputs import digest, require
from .ptz_acceptance import table
from .ptz_report import csv_file


def runs(readings, step, *, legacy=False):
    """Keep every old missing-primary address. Detect persistent runs BEFORE joining grids."""
    traces = defaultdict(list)
    for r in readings:
        if r["final"] in (None, "") or (legacy and r["primary"] not in ("", None)):
            continue
        x = float(r["final"])
        if np.isfinite(x) and abs(x) >= float(r["limit"]):
            traces[r["programme"], r["shot"], r["reason"], r["material"], x > 0].append(r)
    for (name, shot, reason, material, _), group in sorted(traces.items()):
        group.sort(key=lambda r: int(r["pts"]))
        pts = np.array([int(r["pts"]) for r in group])
        require((np.diff(pts) > 0).all(), "duplicate supplementary time")
        for part in np.split(np.arange(len(pts)), 1 + np.flatnonzero(np.diff(pts) != step)):
            if not legacy and len(part) < {"ring_contour": 3, "ring_tips": 1}.get(reason, 5):
                continue
            peak = max((group[i] for i in part), key=lambda r: abs(float(r["final"])))
            severity = abs(float(peak["final"])) / float(peak["limit"])
            yield dict(
                programme=name,
                shot=shot,
                mount=peak["mount"],
                reason=reason,
                material=material,
                first_pts=int(pts[part[0]]),
                last_pts=int(pts[part[-1]]),
                peak_pts=int(peak["pts"]),
                peak_px=float(peak["final"]),
                exposures=len(part),
                severity=severity,
                level="check",
                evidence="measured",
                priority=severity * np.log1p(min(len(part), 100)),
                source="branch" if str(peak.get("branch")) == "True" else "independent_grid",
            )


def covered(windows, step):
    return {
        (w["programme"], w["shot"], t)
        for w in windows
        for t in range(int(w["first_pts"]), int(w["last_pts"]) + 1, step)
    }


def union(readings, step):
    """No double votes on overlaps. Preserve isolated supplementary discoveries too."""
    legacy = list(runs(readings, step, legacy=True))
    extended = list(runs(readings, step))
    keys = {
        (r["programme"], r["shot"], r["reason"], r["material"], t)
        for r in extended
        for t in range(r["first_pts"], r["last_pts"] + 1, step)
    }
    extended.extend(
        r
        for r in legacy
        if (r["programme"], r["shot"], r["reason"], r["material"], r["first_pts"]) not in keys
    )
    return legacy, extended


def replay_gaps(spec, dest, step):
    root = dest.parent / spec["tag"]
    for filename, h in spec["inputs"].items():
        require(digest(root / filename) == h, "changed grid controls")
    original = table(root / "supplement.csv")
    old = covered(table(root / "expanded_visits.csv"), step)
    windows = list(runs(original, step))
    new = old | covered(union(original, step)[1], step)
    gaps = covered(windows, step) - old
    omitted = [r for r in windows if not covered([r], step) & old]
    result = []
    for r in omitted:
        result.append(dict(r, passed=covered([r], step) <= new))
    csv_file(dest / "grid_replay.csv", result, fields=None if result else ["programme", "shot"])
    require(
        len(result) == spec["windows"]
        and len(gaps) == spec["exposures"]
        and gaps <= new
        and all(r["passed"] for r in result),
        "supplementary coverage regression",
    )
    return dict(windows=len(result), exposures=len(gaps), missed=len(gaps - new))


def score(fixed, secondary, step):
    """The original score stays intact. Missing secondary evidence cannot earn dual success."""
    output = []
    for row in fixed:
        if row["reason"] not in ("rail_offset", "ice_offset", "ice_vs_blue", "ring_contour", "ring_tips"):
            continue
        ticks = range(int(row["first_pts"]), int(row["last_pts"]) + 1, step)
        data = [
            secondary.get((row["programme"], row["shot"], row["reason"], row["material"], t)) for t in ticks
        ]
        valid = [(v, lim) for pair in data if pair is not None for v, lim in [pair] if np.isfinite(v)]
        bad = sum(abs(v) >= lim for v, lim in valid)
        passed = row["status"] == "resolved" and len(valid) == len(ticks) and not bad
        output.append(
            dict(
                row,
                grid_count=len(valid),
                grid_excess=bad,
                grid_missing=len(ticks) - len(valid),
                grid_peak=max((abs(v) for v, _ in valid), default=None),
                dual=passed,
            )
        )
    return output


def review_rails(w, c, f, wanted):
    """Reread on an independent lattice. Never erase a disagreement by majority vote."""
    from . import ptz_rail_profiles as rail, ptz_visual_check as visual
    from .ptz_pixels import people

    if not wanted:
        return []
    boxes, clock = people(w, c.pts)
    require(np.array_equal(clock, c.pts), "rail reread clock")
    cfg = visual.policy(w)
    hud = cfg["hud"] if cfg else w["hud"]
    idx = np.unique([i for i, _ in wanted])
    output = []
    for seq in np.split(idx, 1 + np.flatnonzero(np.diff(idx) > 10)):
        start, stop = seq[0], seq[-1] + 1
        cam = replace(c, pts=c.pts[start:stop], time=c.time[start:stop])
        grid = rail.scan(w, f, cam, boxes[start:stop], hud, spacing=0.051, cell=37)
        hits = rail.detect_rows(grid)
        loc, side = np.divmod(grid["use"], 2)
        frame = start + grid["frame"][loc]
        x = grid["uv"][loc, side, 0]
        for i in seq:
            for j, material in enumerate(("top", "bottom")):
                if (i, material) not in wanted:
                    continue
                a, b = wanted[i, material]
                hot = (frame == i) & (side == j)
                good = hot & hits["valid"]
                obs = rail.SIGNS[j] * hits["values"][good, 0]
                bins = x[good] // 320
                med = np.array([np.median(obs[bins == q]) for q in np.unique(bins)])
                y = float(np.median(med)) if len(med) else None
                spread = float(np.median(abs(med - y))) if len(med) else None
                if len(med) < 3 or len(obs) < 6:
                    state = "ambiguous_boundary" if (hot & hits["dual"]).any() else "sparse_or_occluded"
                elif spread > 1.25 or np.mean(abs(obs - y) <= 1.5) < 0.7:
                    state = "heterogeneous"
                else:
                    p, d = (v is not None and abs(y - v) <= 1.0 for v in (a, b))
                    state = "agree" if p and d else "primary" if p else "supplement" if d else "unresolved"
                output.append(
                    dict(
                        pts=int(c.pts[i]),
                        material=material,
                        primary=a,
                        secondary=b,
                        measured=y,
                        sites=len(obs),
                        cells=len(med),
                        mad=spread,
                        competing=int(sum(hot & hits["dual"])),
                        state=state,
                    )
                )
    return output


def sampling_columns(original, shift):
    require(isinstance(shift, (int, np.integer)) and 0 < shift < np.min(np.diff(original)),
            "invalid shift inside the primary lattice")
    return original[:-1] + shift


def offset_strips(w, f, c, q, *, shift=30):
    """Read a second, interleaved ice lattice on every projected branch, before looking at flags."""
    from . import ptz_grazing as gr, ptz_visual_check as visual
    from .ptz_inputs import frames
    from .ptz_pixels import people

    if not len(q["frame"]):
        return None
    boxes, clock = people(w, c.pts)
    require(np.array_equal(clock, c.pts), "ice lattice clock")
    gates = {g["pts"]: g["xy_bounds"] for g in w["gates"]}
    hud = visual.policy(w)["hud"]
    lookup = {p["label"]: key for key, p in f.paths.items()}
    # Both the decoded strip and the projected point use the same native column.
    # The standard lattice is half way between the primary stations.
    x = sampling_columns(gr.X, shift)
    raw = np.empty((len(c.pts), len(x), 3, 1080), np.uint16)
    ticks = np.unique(q["frame"])
    first, last = ticks[0], ticks[-1]
    mask = np.zeros(len(c.pts), bool)
    mask[ticks] = True
    for i, planes, _ in frames(w, c.pts[first : last + 1]):
        t = first + i
        if mask[t]:
            raw[t] = planes[0][:, gr.STRIP_X[:-1] + shift].sum(axis=3, dtype=np.uint16).transpose(1, 2, 0)
    parts = []
    for pid in np.unique(q["pid"]):
        ring = pid >= int(q["stripes"])
        ids = np.flatnonzero((q["pid"] == pid) & (q["col"] < len(x)))
        if not len(ids):
            continue
        i = q["frame"][ids]
        j = q["col"][ids]
        s, y, g, ok = gr.at_x(
            f,
            c,
            lookup[q["labels"][pid]],
            np.repeat(i, 2),
            np.repeat(x[j], 2),
            q["station"][ids].ravel(),
            iterations=5,
        )
        valid = (ok & (abs(g) < 0.13) & (y >= 230) & (y < 1080)).reshape(-1, 2).all(1)
        if ring:
            span = y[1::2] - y[::2]
            valid &= (span > 21.0) & (span < 140.0)
        if not valid.any():
            continue
        i, j = i[valid], j[valid]
        item = dict(frame=i, col=j, pid=np.full(len(i), pid))
        for name, v in (("y", y), ("station", s), ("slope", g)):
            item[name] = v.reshape(-1, 2)[valid]
        cuts = []
        for a in range(0, len(i), 2048):
            b = slice(a, a + 2048)
            cuts.append(gr.edges(raw, i[b], j[b], item["y"][b], item["slope"][b], ring))
        item.update({key: np.concatenate([z[key] for z in cuts]) for key in ("edges", "flags")})
        lo = item["edges"][:, 0] - 6
        hi = item["edges"][:, 1] + 6
        for t in np.unique(i):
            idx = np.flatnonzero(i == t)
            if not boxes[t]:
                item["flags"][idx] = 6
                continue
            for x0, y0, x1, y1 in [*hud, *boxes[t]] + ([gates[c.pts[t]]] if c.pts[t] in gates else []):
                h = (x[j[idx]] + 23 >= x0) & (x[j[idx]] - 23 < x1) & (hi[idx] >= y0) & (lo[idx] < y1)
                item["flags"][idx[h]] = 6
        gr.consensus(item, ring, c.time)
        parts.append(item)
    if not parts:
        return None
    return dict(
        {k: np.concatenate([r[k] for r in parts]) for k in parts[0]},
        pts=c.pts,
        labels=q["labels"],
        stripes=q["stripes"],
        x=x,
    )


def ice_values(f, c, q, v):
    from . import ptz_grazing as gr

    if v is None:
        return {}
    delta = gr.replay(f, c, q, v)[0]
    output = {}
    for m in np.unique(v["label"]):
        take = (v["label"] == m) & v["unique"] & np.isfinite(delta)
        if not take.any():
            continue
        _, val = gr.grouped(v["frame"][take], delta[take], len(c.pts))
        for i in np.flatnonzero(np.isfinite(val)):
            output["ice_offset", str(m), int(c.pts[i])] = (float(val[i]), 4.0)
    return output


def native_rails(w, f, cam, indices, *, spacing=.089, cell=53):
    """Rebuild grid membership and edge identity from the candidate, on native PTS."""
    from . import ptz_rail_profiles as rail, ptz_visual_check as visual
    from .ptz_pixels import people

    indices = np.unique(np.asarray(indices, int))
    if not len(indices):
        return None
    require(indices[0] >= 0 and indices[-1] < len(cam.pts), "rail window outside exposure range")
    boxes, clock = people(w, cam.pts)
    require(np.array_equal(clock, cam.pts), "secondary repeat clock")
    cfg = visual.policy(w)
    hud = cfg["hud"] if cfg else w["hud"]
    parts = []
    for group in np.split(indices, 1+np.flatnonzero(np.diff(indices) > 10)):
        sl = slice(group[0], group[-1]+1)
        c = replace(cam, pts=clock[sl], time=cam.time[sl])
        grid = rail.scan(w, f, c, boxes[sl], hud, spacing=spacing, cell=cell)
        hit = rail.detect_rows(grid)
        pos, side = np.divmod(grid["use"], 2)
        frame = sl.start + grid["frame"][pos]
        use = np.isin(frame, group)
        xy = grid["uv"][pos, side].copy()
        xy[:, 1] += rail.SIGNS[side]*hit["values"][:, 0]
        parts.append(dict(frame=frame[use], side=side[use], pid=grid["path"][side[use]],
                          station=grid["station"][pos[use]], uv=xy[use], valid=hit["valid"][use],
                          competing=hit["dual"][use], width=hit["values"][use, 2],
                          spread=hit["spread"][use]))
    return {h: np.concatenate([p[h] for p in parts]) for h in parts[0]}


def valid_rails(reads):
    return dict(rings=(), **{h: reads[h][reads["valid"]] for h in ("frame","side","pid","station","uv")})


def station_changes(old, new):
    """Separate lost/changed membership from subpixel edge migration at the same physical station."""
    index = {(int(t),int(j),float(s)): uv for t,j,s,uv in
             zip(old["frame"],old["side"],old["station"],old["uv"])}
    touched = set(zip(new["frame"], new["side"]))
    prior = defaultdict(int)
    for i,j,_ in index:
        if (i,j) in touched:
            prior[i,j] += 1
    detail = {}
    for i,j in sorted(touched):
        sites = (new["frame"] == i) & (new["side"] == j)
        mask = sites & new["valid"]
        diff = []
        for station, uv in zip(new["station"][mask],new["uv"][mask]):
            reference = index.get((i,j,float(station)))
            if reference is not None:
                diff.append(float(uv[1]-reference[1]))
        n = int(mask.sum())
        dual = int(sum(sites & new["competing"]))
        common = len(diff)
        q = float(np.percentile(np.abs(diff),90)) if diff else None
        if common < 3 or common*2 < max(n, prior[i,j]):
            identity = "insufficient_overlap"
        elif q > 1.5:
            identity = "edge_shift"
        elif common < max(n, prior[i,j]):
            identity = "membership_change"
        else:
            identity = "same_stations"
        detail[int(i),int(j)] = dict(identity=identity, common=common, removed=prior[i,j]-common,
                                     added=n-common, competing=dual, edge_p90=q)
    return detail
