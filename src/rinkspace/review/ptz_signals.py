"""Reduce correlated pixels to frame diagnostics before constructing review intervals."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np

from .ptz_inputs import read


# Triage thresholds in the named units. They are not release tolerances.
# threshold, minimum supported exposures, maximum step between detections
RULES = {
    "tip": (14, 5, 3), "span": (14, 5, 3), "height": (4, 6, 3),
    "stripe": (5, 6, 3), "edge": (5, 6, 3), "print": (6, 5, 3),
    "fixed": (8, 3, 5), "fixed_aux": (8, 3, 5), "fixed_cm": (25, 2, 12), "candidate_cm": (10, 10, 3),
    "activity_cm": (10, 10, 3), "change_cm": (10, 10, 3), "drift": (1.0, 4, 2),
    "pulse": (.85, 1, 1), "reversal": (.9, 1, 1), "speed": (1.35, 2, 2), "midpoint": (2, 2, 2),
    "clock": (.5, 1, 1), "repeat": (1, 1, 1), "invalid": (1, 1, 1),
    "missing": (3, 6, 3), "unknown": (6, 5, 2), "no_rows": (1, 1, 1), "conflict": (4, 3, 3),
    "regression": (3, 6, 3), "normal_speed": (1.35, 3, 2)
}


def grouped(bin_id, value, size):
    """Median and count of finite observations per bin, without row weighting across bins."""
    good = np.flatnonzero(np.isfinite(value))
    order = good[np.lexsort((value[good], bin_id[good]))]
    count = np.bincount(bin_id[order], minlength=size)
    use = count > 0
    last = np.cumsum(count)[use]
    n = count[use]
    lo, hi = last-1-n//2, last-1-(n-1)//2
    out = np.full(size, np.nan)
    out[use] = .5*(value[order[lo]] + value[order[hi]])
    return out, count


def intervals(values, rule, alternate=False):
    threshold, need, gap = rule
    idx = np.flatnonzero(np.isfinite(values) & (abs(values) >= threshold))
    if not len(idx):
        return
    split = np.diff(idx) > gap
    if not alternate:
        split |= np.diff(np.sign(values[idx])) != 0
    for span in np.split(idx, np.flatnonzero(split)+1):
        if len(span) >= need:
            yield span


def finite(x):
    return round(float(x), 4) if np.isfinite(x) else None


def source_time(pts, tb):
    ms = (int(pts)*tb[0]*1000 + tb[1]//2)//tb[1]
    return f"{ms//60000:02d}:{ms//1000%60:02d}.{ms%1000:03d}"


class Series:
    def __init__(self, w, model):
        self.w, self.model = w, model
        self.n = len(model["pts"])
        self.rows = []
        self.events = []

    def add(self, kind, label, current, old=None, counts=None, rows=None, hint=None, trigger=None):
        threshold, need, gap = RULES[kind]
        cols = [current, old, counts, rows, hint]
        now, prev, n, pointer, context = [np.full(self.n, np.nan) if x is None else x for x in cols]
        good = np.flatnonzero(np.isfinite(now) | np.isfinite(prev))
        if not len(good):
            return
        self.rows.append((kind, label, np.c_[good, now[good], prev[good], n[good], pointer[good], context[good]]))
        pts, fx = self.model["pts"], self.model["fx"]
        for state, values, other in [("current", now, prev), ("previous", prev, now)]:
            alternate = kind in ("pulse", "reversal")
            active = np.where(trigger[state], values, np.nan) if trigger is not None else values
            for span in intervals(active, (threshold, need, gap), alternate):
                j = span[np.argmax(abs(values[span]))]
                paired = span[np.isfinite(other[span])]
                q = np.median(abs(values[span]) if alternate else values[span])
                peer = np.median(abs(other[paired]) if alternate else other[paired]) if len(paired) else np.nan
                item = dict(programme=self.w["programme"], shot=self.w["shot"], mount=self.w["mount"],
                            epoch=self.w["epoch"], state=state, kind=kind, label=label,
                            start=int(pts[span[0]]), end=int(pts[span[-1]]), peak=int(pts[j]),
                            start_time=source_time(pts[span[0]], self.w["tb"]),
                            end_time=source_time(pts[span[-1]], self.w["tb"]),
                            peak_time=source_time(pts[j], self.w["tb"]), hits=len(span),
                            total=int(span[-1]-span[0]+1), median=finite(q), extreme=finite(values[j]),
                            peer=finite(peer), paired=len(paired), support=finite(n[j]),
                            row=finite(pointer[j]), hint=finite(context[j]), fx=round(float(np.median(fx[span]))),
                            score=round(abs(float(q))/threshold * np.log2(2+len(span)), 2))
                self.events.append(item)


def ring_signals(series, model, labels):
    tips = model["tips"]
    n = series.n
    count = 0
    paired = {}
    for axis, sign, suffix in [(0, 1, "right"), (0, -1, "left"), (1, -1, "top"), (1, 1, "bottom")]:
        group = (tips[:, 2] == axis) & (tips[:, 3] == sign)
        valid = (group & (tips[:, 12] < 5) & (abs(tips[:, 11]) <= 10) &
                 np.isfinite(tips[:, 7]) & (abs(tips[:, 6]-tips[:, 7]) <= 18))
        count += int(valid.sum())
        by = {}
        for pid in np.unique(tips[valid, 1]).astype(int):
            ix = np.flatnonzero(valid & (tips[:, 1] == pid))
            x = tips[ix]
            table = np.full((n, 7), np.nan)
            table[x[:, 0].astype(int)] = np.c_[x[:, 4+axis], x[:, 6:8], x[:, 10], x[:, 8:10], ix]
            by[labels[pid]] = table
            pos, d, peak, old, width, mask, pointer = table.T
            series.add("tip", labels[pid]+"."+suffix, d, pos+d-old, rows=pointer, hint=peak)
        for name, other in combinations(sorted(by), 2):
            p, a, ga, u = by[name][:, :4].T
            q, b, gb, v = by[other][:, :4].T
            # The sign of separation is invariant to the camera looking the other way.
            observed = abs((p+a)-(q+b))
            delta, check = observed-abs(p-q), abs((p+ga)-(q+gb))-abs(p-q)
            key = name+" / "+other+"."+suffix
            pair = np.isfinite(delta)
            if pair.any():
                paired[key] = dict(n=int(pair.sum()), delta=finite(np.median(delta[pair])),
                                   gradient=finite(np.median(check[pair])),
                                   agree=int((pair & (np.sign(delta) == np.sign(check))).sum()),
                                   mask_hint=int((pair & ((by[name][:, 5]+by[other][:, 5]) > 0)).sum()))
            # Keep all windows for diagnosis. Two gradient signs must agree for escalation.
            ok = (delta*check > 0) & (abs(check) >= 7)
            # The pointer identifies one end. Store both occlusion hints at the peak.
            series.add("span", key, np.where(ok, delta, np.nan),
                       np.where(pair, observed-abs(u-v), np.nan), rows=by[name][:, 6], hint=check,
                       counts=2-by[name][:, 5]-by[other][:, 5])
    return count, paired


def material_signals(series, a, pix, paths, labels, use):
    n = series.n
    group_name = np.array([p[1] for p in paths])
    names, assigned = np.unique(group_name, return_inverse=True)
    j = np.flatnonzero(use & ~a["gate_row"] & (a["path"] >= 0))
    frame, path = a["frame"][j], a["path"][j]
    name = assigned[path]
    key = name*n + frame
    size = len(names)*n
    previous = a.get("old_err")
    board = {}
    for fixed in [False, True]:
        idx = np.flatnonzero(a["fixed"][j] == fixed)
        where = j[idx]
        if not len(where):
            continue
        # An ad can have many glyphs; first collapse each contour at each exposure.
        bins, inv = np.unique(path[idx]*n + frame[idx], return_inverse=True)
        ids = bins//n
        bin_ids = assigned[ids]*n + bins%n
        def collapse(err):
            if err is None:
                return np.full(size, np.nan), np.zeros(size, int)
            med, support = grouped(inv, err[where], len(bins))
            ads = np.char.startswith(group_name[ids], "Ad")
            med[ads] = abs(med[ads])
            avg = grouped(bin_ids, med, size)[0]
            return avg, np.bincount(bin_ids, support, minlength=size)
        current, count = collapse(a["err"])
        old, _ = collapse(previous)
        first = np.full(size, len(a["row"]), int)
        np.minimum.at(first, key[idx], where)
        for k in np.unique(name[idx]):
            sl = slice(k*n, (k+1)*n)
            label = str(names[k])
            kind = "fixed" if fixed else ("print" if label.startswith("Ad") else "edge")
            ok = count[sl] >= (1 if fixed else 3)
            now = np.where(ok, current[sl], np.nan)
            prior = np.where(ok, old[sl], np.nan)
            series.add(kind, label, now, prior, counts=count[sl], rows=first[sl])
            if previous is not None:
                series.add("regression", label+"."+kind, np.maximum(0., abs(now)-abs(prior)),
                           counts=count[sl], rows=first[sl])
            if label in ("board.top", "board.bottom") and not fixed:
                # Compare matched x bins, not two medians of different visible spans.
                ii = j[idx[name[idx] == k]]
                x = a["uv"][ii, 0]
                code = a["frame"][ii]*40 + np.clip((x//48).astype(int), 0, 39)
                def vertical(duv):
                    dy = duv[ii, 1]
                    dy = np.where((abs(duv[ii, 0]) < 5) & (abs(dy) <= 60), dy, np.nan)
                    return grouped(code, dy, n*40)[0]
                board[label] = (vertical(a["duv"]), vertical(a["old_duv"]) if previous is not None else None)
    if "board.top" in board and "board.bottom" in board:
        values = []
        for top, bottom in zip(board["board.top"], board["board.bottom"]):
            if top is not None:
                v, cnt = grouped(np.arange(n*40)//40, bottom-top, n)
                values.append(np.where(cnt >= 3, v, np.nan))
                if len(values) == 1:
                    support = cnt
        series.add("height", "board.height", *values, counts=support)


def ice_signals(series, ice, a, pix, labels, frames):
    ix = ice["index"]
    fi, pid = a["frame"][ix], a["path"][ix]
    n = series.n
    for j, axis in enumerate("uv"):
        sensitivity = np.linalg.norm(ice["cm_per_px"][:, :, j], axis=1)
        frames["cm_per_"+axis] = grouped(fi, sensitivity, n)[0]
    frames["ice_count"] = np.bincount(fi, minlength=n)
    for key in ("candidate_cm", "prior_cm"):
        value, count = grouped(fi, ice[key], n)
        frames[key] = value
        series.add("candidate_cm" if key == "candidate_cm" else "change_cm", "ice", value, counts=count)
    fixed = np.isfinite(ice["fixed_cm"])
    for path in np.unique(pid[fixed]):
        for s in np.unique(np.round(a["s"][ix[fixed & (pid == path)]], 6)):
            keep = fixed & (pid == path) & (np.round(a["s"][ix], 6) == s)
            val, num = grouped(fi[keep], ice["fixed_cm"][keep], n)
            pointer = np.full(n, np.nan)
            pointer[fi[keep]] = ix[keep]
            old, _ = grouped(fi[keep], ice["old_fixed_cm"][keep], n)
            cross = np.unique(ice["crossing"][keep])
            detail = " / "+labels[cross[0]] if len(cross) == 1 and cross[0] >= 0 else f"@{s:.6f}"
            series.add("fixed_cm", str(labels[path])+detail, val, old, counts=num, rows=pointer)
    proxy = pix["proxy"]
    active = (np.abs(proxy[:, 3]) <= .5) & (np.abs(proxy[:, 4]) <= .26)
    for col, key in [(7, "candidate"), (8, "prior")]:
        values = np.full(n, np.nan)
        values[proxy[active, 0].astype(int)] = proxy[active, col]
        frames["activity_"+key+"_cm"] = values
        series.add("activity_cm", key, values)


def visual_signals(series, pix, labels, frames):
    n = series.n
    cov = pix["coverage"]
    ix, probe = cov[:, 0].astype(int), cov[:, 1].astype(int)
    pid = pix["probe_path"][probe]
    clear, read_near = (cov[:, 4] == 0), cov[:, 5] < 28
    strength = abs(cov[:, 8])
    wide = (strength >= 8) & (strength > 1.45*cov[:, 9]) & (abs(cov[:, 7]) < 29)
    distinct = clear & wide
    names, ids = np.unique(labels, return_inverse=True)
    bins = ids[pid]*n + ix
    for key, mask in [("in_frame", np.ones(len(ix), bool)), ("mask_hint", ~clear),
                      ("no_near_read", clear & ~read_near), ("ambiguous", clear & (strength >= 8) & ~wide),
                      ("weak", clear & (strength < 8)), ("distinct_unread", distinct & ~read_near)]:
        frames[key] = np.bincount(ix[mask], minlength=n)
    # Probe counts are coverage hints, never independent votes on geometric error.
    flat = distinct & ~read_near
    missing = np.bincount(bins[flat], minlength=n*len(names))
    total = np.bincount(bins[distinct], minlength=n*len(names))
    for j, name in enumerate(names):
        sl = slice(j*n, (j+1)*n)
        m, all_points = missing[sl], total[sl]
        series.add("missing", str(name), np.where(m >= .6*all_points, m, np.nan), counts=all_points)
    strata = pix["stripes"]
    for pid in np.unique(strata[:, 1]).astype(int):
        x = strata[strata[:, 1] == pid]
        label = labels[pid]
        choose = (x[:, 6] == 1) & (abs(x[:, 5]) <= 24)
        frame = x[choose, 0].astype(int)
        shift, count = grouped(frame, x[choose, 5], n)
        scatter = grouped(frame, abs(x[choose, 5]-shift[frame]), n)[0]
        value = np.where((count >= 4) & (scatter <= 3), shift, np.nan)
        second, cnt = grouped(frame, x[choose, 5]+x[choose, 8], n)
        disagreement = np.where(cnt >= 4, value-second, np.nan)
        trusted = np.where(abs(disagreement) < 4, value, np.nan)
        series.add("stripe", label, trusted, counts=count, hint=second)
        series.add("conflict", label, disagreement, counts=cnt, hint=value)
        frames[label+"_dy"] = trusted
        frames[label+"_colour_dy"] = value
        frames[label+"_gradient_dy"] = np.where(cnt >= 4, second, np.nan)
        # Coherent out-of-window colour runs with no associated model projection.
        reverse = x[x[:, 6] == 0]
        if len(reverse):
            # Require neighbouring columns in one narrow height band.
            ix = reverse[:, 0].astype(int)
            cell = ix*100 + (reverse[:, 3]//12).astype(int)
            cells = np.unique(cell*41 + reverse[:, 7].astype(int))//41
            cell_count = np.bincount(cells, minlength=n*100).reshape(n, 100)
            series.add("unknown", label, cell_count.max(axis=1), hint=cell_count.argmax(axis=1)*12)


def paired_reversal(ix, err, n):
    """Two opposite pulses with independent support on both sides, within one shot."""
    v, count = grouped(ix, err, n)
    scatter = grouped(ix, abs(err-v[ix]), n)[0]
    stable = np.bincount(ix[abs(err-v[ix]) < 1.25], minlength=n)
    v[(count < 3) | (scatter > .55) | (stable < 3) | (stable < .7*count)] = np.nan
    delta = np.r_[np.nan, np.diff(v)]
    rev = np.r_[np.nan, np.where(v[:-1]*v[1:] < 0, np.diff(v), np.nan)]
    paired = (rev[:-1]*rev[1:] < 0) & (np.minimum(abs(rev[:-1]), abs(rev[1:])) >= RULES["reversal"][0])
    return delta, count, np.r_[paired, False] | np.r_[False, paired]


def sector_pulses(frame, uv, diff, n):
    """Native, two-direction feature tracks. No interpolation or cross-cut neighbours."""
    values, alarms = [], []
    for side in range(3):
        use = uv[:,0]//640 == side
        for axis in (0,1):
            v, _, active = paired_reversal(frame[use], -diff[use,axis], n)
            values.append(v)
            alarms.append(active)
    return dict(reversal_delta=np.stack(values,1), reversal_alarm=np.stack(alarms,1))


def flow_signals(series, model, frames):
    n = series.n
    x = model["flow"]
    i = x[:, 0].astype(int)
    normal = x[:, 12:14]
    texture = x[:, 11] > 0
    regions = (x[:, 2]//320 + (x[:, 3]//270)*6).astype(int)
    def groups(sel):
        return np.bincount(np.unique(i[sel]*24 + regions[sel])//24, minlength=n)
    frames["tracks"] = np.bincount(i, minlength=n)
    frames["regions"] = groups(np.ones(len(i), bool))
    frames["texture"] = np.bincount(i[texture], minlength=n)
    def estimate(base, axis):
        err = x[:, 4:6] - x[:, base:base+2]
        along = np.sum(normal*err, axis=1)
        ok = (texture | (abs(normal[:, axis]) > .97)) & np.isfinite(err).all(axis=1)
        val = np.where(texture, err[:, axis], along*normal[:, axis])
        # Collapse each spatial bin first. Aperture-limited points only vote along their normal.
        bin_id = i[ok]*24 + regions[ok]
        cell = grouped(bin_id, val[ok], n*24)[0]
        med, cnt = grouped(np.arange(n*24)//24, cell, n)
        mad = grouped(np.arange(n*24)//24, abs(cell-np.repeat(med, 24)), n)[0]
        med[(cnt < 3) | (mad > .85)] = np.nan
        return med, cnt
    for axis, label in enumerate("xy"):
        cur, cnt = estimate(6, axis)
        old = estimate(8, axis)[0]
        frames["motion_"+label] = cur
        frames["old_motion_"+label] = old
        series.add("speed", label, cur, old, counts=cnt)
        def pulse(err):
            # Reversal must have two independently supported sides in this shot.
            a, b = err[:-1], err[1:]
            return np.r_[np.nan, np.where(a*b < 0, b-a, np.nan)]
        series.add("pulse", label, pulse(cur), pulse(old), counts=np.r_[0, np.minimum(cnt[1:], cnt[:-1])])
        # Zoom can reverse one side while the opposite side stays stationary.
        # Test each third on its own using only patches with two observable directions.
        for k, side in enumerate(("left", "middle", "right")):
            sel = texture & (x[:, 2]//640 == k)
            ix = i[sel]
            def local(col):
                err = x[sel, 4+axis] - x[sel, col+axis]
                return paired_reversal(ix, err, n)
            now, support, now_pair = local(6)
            was, _, old_pair = local(8)
            # Retain each actual measurement at a paired reversal in either version.
            series.add("reversal", side+"."+label, now, was,
                       counts=np.r_[0, np.minimum(support[1:], support[:-1])],
                       trigger={"current": now_pair, "previous": old_pair})
        def drift(err):
            if len(err) < 5:
                return np.full(n, np.nan)
            return np.r_[np.full(4, np.nan), np.convolve(err, np.ones(5)/5, mode="valid")]
        series.add("drift", label, drift(cur), drift(old))
    # Temporal phase along the measured motion of high-texture background patches.
    speed = np.linalg.norm(x[:, 4:6], axis=1)
    good = texture & (speed > 2)
    dot = np.sum((x[:, 4:6]-x[:, 6:8])*x[:, 4:6], axis=1)
    val, cnt = grouped(i[good], dot[good]/speed[good]**2, n)
    frames["phase_proxy"] = np.where((groups(good) >= 3) & (cnt >= 4), val, np.nan)
    t = model["times"][:, 0]
    dt = np.diff(model["pts"])*series.w["tb"][0]/series.w["tb"][1]
    frames["clock_steps"] = np.r_[np.diff(t)/dt, np.nan]
    series.add("clock", "time", frames["clock_steps"]-1)
    series.add("repeat", "luma", np.r_[model["repeat"], 0])
    series.add("midpoint", "PTZ", model["midpoint_px"])
    series.add("invalid", "PTZ", model["invalid"].any(axis=1).astype(int))


def line_motion(series, a, pix, frames, dest):
    """Aperture-limited fallback on sparse transitions. Never infer along-edge motion."""
    from scipy.spatial import cKDTree
    from .ptz_geometry import field
    from .ptz_inputs import cameras
    n = series.n
    missing = ~np.isfinite(frames["motion_x"]) & ~np.isfinite(frames["motion_y"])
    missing[-1] = False
    frames["normal_only_px"] = np.full(n, np.nan)
    trace = np.empty((0, 7))
    if missing.any():
        f = field(series.w)
        cam = cameras(series.w)[0]
        linear = np.array([p["kind"] in (0, 7) for p in f.paths.values()] + [False])
        active = (a["keep"] & a["current"] & ~a["fixed"] & linear[a["path"]] &
                  ~a["gate_row"] & (pix["support"] == 0) & (np.linalg.norm(a["duv"], axis=1) < 16))
        left = np.flatnonzero(active & np.isin(a["frame"], np.flatnonzero(missing)))
        right = np.flatnonzero(active & np.isin(a["frame"], np.flatnonzero(missing)+1))
        if len(left) and len(right):
            j = a["frame"][left]
            pred = cam.project(f.core, j+1, a["xyz"][left])
            valid = (pred["status"] == 0) & np.isfinite(pred["uv"]).all(axis=1)
            left, j, dest_xy = left[valid], j[valid], pred["uv"][valid]
            tree = cKDTree(np.c_[a["frame"][right]*1000, a["path"][right]*1000, a["uv"][right]])
            _, neighbor = tree.query(np.c_[(j+1)*1000, a["path"][left]*1000, dest_xy], distance_upper_bound=60)
            keep = neighbor < len(right)
            l, r, target = left[keep], right[neighbor[keep]], dest_xy[keep]
            normal = a["normal"][r]
            origin = a["uv"][l]-a["duv"][l]
            miss = ((a["uv"][r]-a["duv"][r]-target)*normal).sum(axis=1)
            # Nearby material may slide parallel to the edge. Bound the normal curvature error.
            ok = ((abs(miss) <= .3) & ((a["normal"][l]*normal).sum(axis=1) >= .998))
            measured = ((a["uv"][r]-a["uv"][l])*normal).sum(axis=1)
            predicted = ((target-origin)*normal).sum(axis=1)
            trace = np.c_[l, r, normal, measured, predicted, measured-predicted-miss][ok]
            l = l[ok]
            cell = (a["uv"][l, 1]//180)*8 + a["uv"][l, 0]//240
            for pid in np.unique(a["path"][l]):
                sel = a["path"][l] == pid
                ix = a["frame"][l[sel]]
                key = ix*48 + np.clip(cell[sel].astype(int), 0, 47)
                cells = grouped(key, trace[sel, 6], n*48)[0]
                bins = np.arange(n*48)//48
                med, cnt = grouped(bins, cells, n)
                mad = grouped(bins, abs(cells-np.repeat(med, 48)), n)[0]
                med[(cnt < 3) | (mad > 1)] = np.nan
                series.add("normal_speed", f.paths[f.keys[pid]]["label"], med, counts=cnt)
                frames["normal_only_px"] = np.fmax(frames["normal_only_px"], abs(med))
    np.savez(dest / "line_motion.npz", data=trace)


def supplemental_fixed(series, a, labels, w, dest):
    """Keep non-fitting corner pixels isolated from all admitted measurements."""
    from .ptz_geometry import field
    from .ptz_inputs import cameras
    j = np.flatnonzero(a["current"] & ~a["keep"] & a["fixed"] & np.isfinite(a["station"]) &
                       (a["path"] >= 0) & np.isin(a["pts"], series.model["pts"]))
    result = np.full((len(j), 4), np.nan)
    if len(j):
        f, (cam, old, _) = field(w), cameras(w)
        for path in np.unique(a["path"][j]):
            ix = np.flatnonzero(a["path"][j] == path)
            rows = j[ix]
            xyz = f.exact(f.keys[path], a["station"][rows])
            for col, camera in ((0, cam), (2, old)):
                if camera:
                    q = camera.project(f.core, a["frame"][rows], xyz)
                    valid = q["status"] == 0
                    result[ix[valid], col:col+2] = a["uv"][rows[valid]]-q["uv"][valid]
        for label in np.unique(labels[a["path"][j]]):
            sel = labels[a["path"][j]] == label
            frame = a["frame"][j[sel]]
            pointer = np.full(series.n, np.nan)
            pointer[frame] = j[sel]
            now, count = grouped(frame, np.linalg.norm(result[sel, :2], axis=1), series.n)
            prior = grouped(frame, np.linalg.norm(result[sel, 2:], axis=1), series.n)[0]
            series.add("fixed_aux", label, now, prior, counts=count, rows=pointer)
    np.savez(dest / "auxiliary.npz", index=j, duv=result[:, :2], old_duv=result[:, 2:])
    return j, result


def analyze(work, dest):
    paths = read(dest / "paths.json")
    labels = np.asarray([p[1] for p in paths])
    def load(name):
        with np.load(dest / (name+".npz")) as z:
            return dict(z)
    a, pix, ice = load("rows"), load("pixels"), load("ice")
    series = Series(work, pix)
    use = a["current"] & a["keep"]
    pts = pix["pts"]
    frames = dict(pts=pts, fx=pix["fx"], midpoint_px=pix["midpoint_px"],
                  rows=np.bincount(a["frame"][use], minlength=len(pts)))
    series.add("no_rows", "packet", (frames["rows"] == 0).astype(int))
    tips, pairs = ring_signals(series, pix, labels)
    material_signals(series, a, pix, paths, labels, use)
    extra, offset = supplemental_fixed(series, a, labels, work, dest)
    ice_signals(series, ice, a, pix, labels, frames)
    visual_signals(series, pix, labels, frames)
    flow_signals(series, pix, frames)
    line_motion(series, a, pix, frames, dest)
    # Exact trace of each incident's hit function, including subthreshold and old-version values.
    np.savez(dest / "signals.npz", keys=np.asarray([[k, label] for k, label, _ in series.rows]),
             offsets=np.cumsum([0] + [len(table) for _, _, table in series.rows]),
             data=np.concatenate([t for _, _, t in series.rows]))
    for event in series.events:
        row = event["row"]
        if row is None:
            continue
        j = int(row)
        if event["kind"] in ("tip", "span"):
            t = pix["tips"][j]
            event.update(u=finite(t[4]), v=finite(t[5]), width=finite(t[8]), mask_hint=int(t[9]))
            if event["kind"] == "span":
                event["mask_hint"] = int(event["support"] < 2)
        else:
            duv = a["duv" if event["state"] == "current" else "old_duv"][j]
            if event["kind"] == "fixed_aux":
                q = offset[np.searchsorted(extra, j)]
                duv = q[:2] if event["state"] == "current" else q[2:]
            event.update(u=finite(a["uv"][j, 0]), v=finite(a["uv"][j, 1]),
                         dx=finite(duv[0]), dy=finite(duv[1]), path=paths[a["path"][j]][0],
                         mask_hint=int(pix["support"][j]), material=str(a["material"][a["mat"][j]]))
    info = dict(verified_tips=tips, pairs=pairs, auxiliary=len(extra), masked_rows=int(np.sum(use & (pix["support"] > 0))),
                normal_only=int(np.isfinite(frames["normal_only_px"]).sum()),
                motion_supported=int(np.sum(np.isfinite(frames["motion_x"]) | np.isfinite(frames["motion_y"]))),
                p95_px=finite(np.nanpercentile(abs(a["err"][use]), 95)) if use.any() else None)
    return series.events, frames, info
