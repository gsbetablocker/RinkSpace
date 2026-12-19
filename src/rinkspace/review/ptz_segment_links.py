"""Local material checks using measured continuations, crossings and finite ends."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np

from .ptz_compare import lines_intersect
from .ptz_geometry import residuals
from .ptz_ice_segments import HALO, windows
from .ptz_identity_policy import occupied
from .ptz_inputs import require
from .ptz_mounts import line_fit, line_pair
from .ptz_revision_page import load_file


def split_runs(a, group):
    """Do not join over occlusions, implausible offsets, changing widths or long gaps."""
    live = group[a["live"][group]]
    if not len(live):
        return []
    xy = a["base"][live]
    gap = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    jump = np.abs(np.diff(a["score"][live, 0]))
    broad = np.abs(np.diff(a["score"][live, 2]))
    count = np.cumsum(~a["safe"][group])
    holes = np.diff(count[np.searchsorted(group, live)])
    broken = ((gap > 52.) | (holes > 0) | (jump > 2.4+.045*gap) | (broad > 6.+.04*gap))
    return np.split(live, np.flatnonzero(broken)+1)


def finite_ends(a, group, run):
    """A finite dark patch needs visible, lower-contrast shoulders on BOTH sides."""
    if len(run) < 7 or np.any(abs(a["station"][run]) > .64):
        return False
    width = np.ptp(a["station"][run])
    if not .30 <= width <= .82:
        return False
    start, stop = np.searchsorted(group, [run[0], run[-1]])
    for side in (group[max(0, start-6):start], group[stop+1:stop+7]):
        if len(side) < 4 or not a["safe"][side].all():
            return False
        level = np.median(a["score"][run, 1])
        if np.median(a["score"][side, 1]) > .68*level or a["live"][side].sum() > 2:
            return False
    return True


def segments(a):
    ids = np.flatnonzero((np.diff(a["path"]) != 0) | (np.diff(a["frame"]) != 0))+1
    sources, index = {}, defaultdict(list)
    code = np.full(len(a["path"]), -1, np.int32)
    info = []
    for group in np.split(np.arange(len(code)), ids):
        if not len(group):
            continue
        key = int(a["frame"][group[0]]), int(a["path"][group[0]])
        sources[key] = group
        for run in split_runs(a, group):
            if len(run) < 4:
                continue
            span = float(np.linalg.norm(a["uv"][run[0]]-a["uv"][run[-1]]))
            ends = key[1] < -1 and finite_ends(a, group, run)
            code[run] = len(info)
            tint = a["color"][run, 1]-a["color"][run, 0]
            info.append([*key, run[0], run[-1], len(run), span, np.median(tint), int(ends)])
            index[key].append((len(info)-1, run, span, ends))
    return sources, index, code, np.asarray(info, float).reshape(-1, 8)


def order_test(a, first, second):
    """Compare signed spacings at common image columns or rows, in projected and measured data."""
    if min(len(first), len(second)) < 8:
        return None
    along = int(np.argmax(np.ptp(a["base"][first], axis=0)))
    axis = 1-along
    # Local interpolation is allowed only between neighbouring real readings.
    x = a["base"][second, along]
    order = np.argsort(x)
    x = x[order]
    query = a["base"][first, along]
    j = np.searchsorted(x, query)
    take = (j > 0) & (j < len(x))
    j = np.clip(j, 1, len(x)-1)
    take &= (x[j]-x[j-1] < 40.) & (x[j]-x[j-1] > 1.e-5)
    gap = []
    for name in ("base", "uv"):
        pos = a[name][first, along]
        other = a[name][second[order]]
        if (np.diff(other[:, along]) <= 0).any():
            return None
        take &= (pos >= other[0, along]) & (pos <= other[-1, along])
        gap.append(a[name][first, axis]-np.interp(pos, other[:, along], other[:, axis]))
    take &= abs(gap[0]) >= 24.
    if take.sum() < 6 or np.ptp(query[take]) < 64.:
        return None
    x, y = gap[0][take], gap[1][take]
    return int(take.sum()), float(np.median(abs(y-x))), int((x*y <= 0).sum())


def bracket(first, second, centre):
    """At shallow angles, require separated readings on four arms outside the overlap."""
    arms, fits = [], []
    for pixels in (first, second):
        distance = np.linalg.norm(pixels-centre, axis=1)
        far = pixels[(distance >= 36.) & (distance <= 260.)]
        fit = line_fit(far)
        if fit is None:
            return None
        arms.append(far[fit[3]])
        fits.append(fit)
    matrix = np.array([v[1] for v in fits])
    if abs(np.linalg.det(matrix)) < .08:
        return None
    crossing = np.linalg.solve(matrix, [v[1]@v[0] for v in fits])
    for i, (pixels, (_, normal, axis, _)) in enumerate(zip(arms, fits)):
        along = (pixels-crossing)@axis
        across = (pixels-crossing)@matrix[1-i]
        sign = np.sign(axis@matrix[1-i])
        for end in (-1, 1):
            if ((end*along >= 32.) & (end*across*sign >= 4.)).sum() < 3:
                return None
    return crossing


def junctions(shot, a, stripes, runs):
    """Check only intersections bracketed independently on each marking."""
    f, c = shot.f, shot.c
    times = np.flatnonzero(a["sampled"])
    lines = {p:v["parameters"] for p, v in enumerate(f.paths.values()) if v["layer"] == "ice" and v["kind"] == 0}
    hits, spacing = [], []
    by_frame = defaultdict(list)
    for (i, p), parts in runs.items():
        for code, ids, span, _ in parts:
            if p in stripes and span >= 120. and a["strong"][ids].sum() >= 3:
                by_frame[i].append((p, code, ids))
    forbidden, corroborated = set(), set()
    for i, parts in by_frame.items():
        for (p, k, first), (q, l, second) in combinations(parts, 2):
            if p == q:
                continue
            result = order_test(a, first, second)
            if result is None:
                continue
            spacing.append([i, p, q, k, l, *result])
            if result[2]:
                forbidden.update((k, l))
            elif result[1] <= 8.:
                corroborated.update((k, l))
    for p in sorted(stripes):
        for q, path in lines.items():
            t = lines_intersect(lines[p], path)
            if t is None:
                continue
            u = lines_intersect(path, lines[p])
            xyz = f.exact(f.keys[p], np.array([t]))
            proj = c.project(f.core, times, np.repeat(xyz, len(times), axis=0))
            for i, uv, bad in zip(times, proj["uv"], proj["status"]):
                if bad or np.any(uv < 0) or np.any(uv >= [1920, 1080]):
                    continue
                record = [i, p, q, t, *uv, np.nan, np.nan, 0, 0, 0]
                hits.append(record)
                samples = []
                for pid, station in ((p, t), (q, u)):
                    parts = [v[1] for v in runs.get((i, pid), []) if v[2] >= 34.]
                    if not parts:
                        break
                    ids = np.concatenate(parts)
                    ids = ids[np.linalg.norm(a["uv"][ids]-uv, axis=1) <= 260.]
                    if len(ids) < 4 or np.min(a["station"][ids]) >= station or np.max(a["station"][ids]) <= station:
                        break
                    samples.append(a["uv"][ids])
                if len(samples) < 2:
                    continue
                record[8] = 1
                fit = line_pair(*(z[np.linalg.norm(z-uv, axis=1) <= 150.] for z in samples))
                point = fit[0] if fit is not None else bracket(*samples, uv)
                if point is None:
                    continue
                record[10] = 1 if fit is not None else 2
                record[6:8] = point.tolist()
                record[8] = 2 if np.linalg.norm(point-uv) <= 18. else 3
    good = defaultdict(list)
    for row in hits:
        if row[8] == 2:
            good[tuple(row[:2])].append(row)
            good[row[0], row[2]].append(row)
    for key, seq in good.items():
        axis = np.argmax(np.ptp(np.array([r[4:6] for r in seq]), axis=0))
        seq.sort(key=lambda v:v[4+axis])
        if len(seq) < 2:
            continue
        expected = np.array([r[4:6] for r in seq])
        observed = np.array([r[6:8] for r in seq])
        agree = np.sum(np.diff(expected, axis=0)*np.diff(observed, axis=0), axis=1) > 0
        for row in seq:
            if row[9] != -1:
                row[9] = 1 if agree.all() else -1
        if not agree.all():
            for row in seq:
                for p in row[1:3]:
                    forbidden.update(v[0] for v in runs.get((key[0], p), []))
    return (np.asarray(hits, float).reshape(-1, 11), np.asarray(spacing, float).reshape(-1, 8),
            forbidden, corroborated)


def continuation(uv, expected, old_normal):
    """Fit to the stripe away from the nominated patch, then predict back to the measured patch."""
    delta = uv-expected
    dist = np.linalg.norm(delta, axis=1)
    remote = (dist >= 36.) & (dist <= 270.)
    if remote.sum() < 7:
        return None
    fit = line_fit(uv[remote])
    if fit is None:
        return None
    centre, normal, axis, take = fit
    remote = np.flatnonzero(remote)[take]
    length = np.ptp(delta[remote]@axis)
    if len(remote) < 7 or length < 90.:
        return None
    err = abs((centre-expected)@normal)
    advantage = np.median(abs(delta[remote]@old_normal))-np.median(abs(delta[remote]@normal))
    return err, advantage, remote


def follow(a, runs, key, centre, old_normal, family, forbidden, ordered):
    """Use the closest actual sample. Failure to see a patch never supplies an observation."""
    fits = []
    for code, ids, span, ends in runs.get(key, []):
        dist = np.linalg.norm(a["uv"][ids]-centre, axis=1)
        k = ids[np.argmin(dist)]
        if dist.min() > 21. or code in forbidden:
            continue
        rel = abs((a["uv"][k]-centre)@a["normal"][k])
        if rel > 3.:
            continue
        adv, color, remote = np.nan, np.nan, ids
        if family in ("blue", "red"):
            if span < 180. or len(ids) < 12:
                continue
            fit = continuation(a["uv"][ids], centre, old_normal)
            if fit is None or fit[0] > 2.75:
                continue
            rel, adv, remote = fit[0], fit[1], ids[fit[2]]
            if a["strong"][remote].sum() < 2:
                continue
        elif family == "spot":
            if not ends or span < 36. or a["strong"][ids].sum() < 3:
                continue
        elif family == "crease":
            if span < 108. or len(ids) < 9 or np.median(a["score"][ids, 2]) < 10.:
                continue
        else:
            continue
        color = np.median(a["color"][remote, 1]-a["color"][remote, 0])
        fits.append([code, k, span, rel, adv, color, int(code in ordered), len(remote)])
    if len(fits) == 1:
        return fits[0]
    return None


def stable(trace):
    """Require a direct centre, support in both directions, and temporal extent beyond a triplet."""
    good = trace[:, 0] >= 0
    seq = np.flatnonzero(good)
    return (good[HALO] and good.sum() >= 5 and seq[0] <= HALO-2 and seq[-1] >= HALO+2
            and (np.diff(seq) <= 3).all())


def locate(shot, a, d, rows, runs, forbidden, ordered):
    ix = d["index"][rows]
    t = d["frame"][rows, None]+np.arange(-HALO, HALO+1)
    valid = (t >= 0) & (t < len(shot.c.pts))
    cols, steps = np.nonzero(valid)
    j, time = rows[cols], t[cols, steps]
    q = shot.c.project(shot.native, time, d["world"][j])
    require(not q["status"].any(), "lost local projection")
    direction = np.empty((len(rows), 3))
    for p in np.unique(d["path"][rows]):
        sub = d["path"][rows] == p
        direction[sub] = shot.f.at(shot.f.keys[p], shot.a["s"][ix[sub]])[1]
    old = shot.c.project(shot.native, time, shot.a["xyz"][ix[cols]], jac=True)
    tangent = np.einsum("ijk,ik->ij", old["jacobian_xyz"], direction[cols])
    normal = tangent[:, ::-1]*[-1., 1.]/np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1.e-9)
    trace = np.full((len(rows), 2*HALO+1, 8), np.nan)
    trace[:, :, :2] = -1
    for col, step, k, frame, centre, norm, bad in zip(cols, steps, j, time, q["uv"], normal, old["status"]):
        if bad or d["family"][k] == "unknown":
            continue
        sample = follow(a, runs, (frame, d["rival"][k]), centre, norm, d["family"][k], forbidden, ordered)
        if sample is not None:
            trace[col, step] = sample
    return trace


def selections(d, u, episodes):
    rows, peaks, event = [], [], []
    for j, win in enumerate(episodes):
        ids = np.flatnonzero((d["frame"] >= win.start) & (d["frame"] <= win.end)
                            & (d["path"] == win.path) & (abs(d["old_error"][:, 1]) >= 8.))
        peak = d["frame"][ids] == win.peak
        require(tuple(d["row"][ids[peak]]) == win.rows and u["temporal"][ids[peak]].sum() == win.stable,
                "changed original peak")
        rows.extend(ids.tolist())
        peaks.extend(peak.tolist())
        event.extend([j]*len(ids))
    require(len(set(rows)) == len(rows) and len(rows), "duplicate or empty episode")
    return np.array(rows), np.array(peaks), np.array(event)


def decisions(d, u, rows, trace, crossings):
    """Classify evidence before changing any camera. Areas supply negative evidence only."""
    n = len(rows)
    family, frame = d["family"][rows], d["frame"][rows]
    shift = u["strength"][rows, 1, 0]
    xy = d["uv"][rows]+shift[:, None]*d["normal"][rows]
    enough = np.array([stable(x) for x in trace], bool)
    stats = np.full((n, 4), np.nan)
    near = np.full(n, np.inf)
    for j in np.flatnonzero(enough):
        v = trace[j, trace[j, :, 0] >= 0]
        stats[j, :3] = np.median(v[:, [2, 3, 5]], axis=0)
        if family[j] in ("blue", "red"):
            stats[j, 3] = np.median(v[:, 4])
            matches = crossings[(crossings[:, 0] == frame[j]) & (crossings[:, 1] == d["rival"][rows[j]])]
            # Even an unmeasurable projected intersection can veto assignment.
            for pos in (matches[:, 4:6], matches[matches[:, 8] == 2, 6:8]):
                near[j] = min(near[j], np.min(np.linalg.norm(pos-xy[j], axis=1), initial=np.inf))
    _, error, tint, advantage = stats.T
    ordered = (trace[:, HALO, 6] == 1) & ((trace[:, :, 6] == 1).sum(1) >= 4)
    stripe = np.isin(family, ["blue", "red"])
    hue = ((family == "blue") & (tint <= -.35)) | ((family == "red") & (tint >= .8))
    contrary = ((family == "blue") & (tint > .25)) | ((family == "red") & (tint < -.25))
    confident = hue | (ordered & ~contrary & (advantage >= 6.))
    previous = np.min(abs(d["old_error"][rows]), 1)
    distance = np.max(abs(d["distance"][rows]+shift[:, None]), 1)
    clear = ((distance <= 5.) & (previous >= 9.) & (previous-distance >= 6.)
             & (d["other"][rows] > distance+2.5))
    usable = enough & u["temporal"][rows] & (error <= 1.5)
    line = usable & stripe & confident & (near > 26.) & clear & (advantage >= 4.)
    disk = usable & (family == "spot") & (previous >= 10.) & (tint >= .65)
    area = (usable & (family == "crease") & clear & (tint <= -1.)
            & (u["strength"][rows, 1, 2] >= 10.))
    reason = np.full(n, "discontinuous", "U28")
    reason[enough] = "weak_patch"
    reason[usable] = "ambiguous_area"
    reason[usable & stripe] = "distance_or_tangent"
    reason[usable & stripe & ~confident] = "weak_colour_and_order"
    reason[usable & stripe & (near <= 26.)] = "near_junction"
    reason[disk], reason[area], reason[line] = "finite_red_patch", "filled_blue_patch", "stripe"
    return dict(stable=enough, stats=stats, ordered=ordered, junction_distance=near,
                line=line, area=area | disk, proposal=xy, decision=reason)


def apply_links(shot, e, d, u, rows, data):
    """Only change previously untouched, unprotected rows. No added factors."""
    eligible = (u["action"][rows] == "keep") & ~u["locked"][rows]
    rival, frame, idx = (d[k][rows] for k in ("rival", "frame", "index"))
    xy, reason = data["proposal"], data["decision"].copy()
    candidate = data["line"] & eligible
    distance = occupied(dict(frame=frame, index=idx), e, shot, xy, rival, candidate)
    duplicate = (distance < 6.) & candidate
    reason[duplicate] = "duplicate"
    reason[u["locked"][rows]] = "protected"
    reason[u["action"][rows] != "keep"] = "prior_action"
    soft = (data["area"] | duplicate) & eligible
    action = np.full(len(rows), "keep", "U12")
    change = {k:v.copy() for k, v in u.items()}
    action[soft] = "soft"
    change["scale"][rows[soft]] = .05
    ids = np.flatnonzero(candidate & ~duplicate)
    if len(ids):
        a = dict(row=d["row"][rows[ids]], path=rival[ids], frame=frame[ids], uv=xy[ids],
                 keep=np.ones(len(ids), bool), fixed=np.zeros(len(ids), bool),
                 station=np.full(len(ids), np.nan), radius=np.full(len(ids), np.inf))
        s = residuals(shot.f, a, shot.c)
        ok = (np.isfinite(s["err"]) & (s["s"] > .015) & (s["s"] < .985)
              & (np.linalg.norm(s["duv"], axis=1) <= 6.))
        reason[ids[~ok]] = "corner_or_mismatch"
        chosen = ids[ok]
        action[chosen] = "replace"
        update = rows[chosen]
        change["target"][update] = rival[chosen]
        change["uv"][update] = xy[chosen]
        change["station"][update] = s["s"][ok]
        if len(chosen):
            groups = rival[chosen]*len(shot.c.pts)+frame[chosen]
            used = e["path"]*len(shot.c.pts)+e["frame"]
            _, inv = np.unique(groups, return_inverse=True)
            orig = np.bincount(used, weights=shot.weight[:shot.n]**2, minlength=int(groups.max())+1)[groups]
            demand = np.bincount(inv, weights=shot.weight[idx[chosen]]**2)[inv]
            change["scale"][update] = np.sqrt(np.minimum(1., np.maximum(1., 12.-orig)/demand))
    revised = action != "keep"
    select = rows[revised]
    change["proposed"][rows[candidate]] = xy[candidate]
    change["duplicate_distance"][rows[candidate]] = distance[candidate]
    change["reason"][select] = reason[revised]
    change["action"][select] = action[revised]
    change["disputed"][select] = True
    require(eligible[revised].all() and u["temporal"][select].all() and (change["scale"] > 0).all(),
            "ineligible revision")
    data.update(action=action, reason=reason, duplicate_distance=distance)
    return change


def analyze(task):
    from ..session.ptz_direction import read_shot
    from ..session.ptz_identity import overlay
    item, dest, _, records = task
    job, src, _, spec, _ = item
    shot, e = read_shot(job[0])
    d, u = load_file(src/"materials.npz"), load_file(src/"change.npz")
    overlay(shot, e, u)
    with np.load(dest/"profiles.npz") as file:
        a = {k:file[k] for k in file if k != "raw"}
    episodes, wanted = windows(shot.c.pts, records)
    require(np.array_equal(shot.c.pts, a["pts"]) and np.array_equal(wanted, a["sampled"])
            and all(np.array_equal(d[k], u[k]) for k in ("index", "row", "frame", "pts", "path")), "trace clock")
    rows, peak, episode = selections(d, u, episodes)
    if "path" not in a:
        a.update(path=np.empty(0, int), frame=np.empty(0, int), live=np.empty(0, bool))
    _, runs, code, info = segments(a)
    stripes = {p for p, v in enumerate(shot.names) if v in spec["stripes"]}
    cross, spacing, forbidden, ordered = junctions(shot, a, stripes, runs)
    trace = locate(shot, a, d, rows, runs, forbidden, ordered)
    data = decisions(d, u, rows, trace, cross)
    data.update(rows=rows, peak=peak, episode=episode, trace=trace, codes=code, segments=info,
                intersections=cross, spacing=spacing, sampled=a["sampled"], live=a["live"].sum())
    change = apply_links(shot, e, d, u, rows, data)
    return change, data
