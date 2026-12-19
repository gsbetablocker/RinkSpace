"""Identify interrupted straight paint from repeated native transverse profiles."""
from __future__ import annotations

import numpy as np

from .ptz_arc_policy import nearest_path
from .ptz_identity_policy import occupied
from .ptz_inputs import require
from .ptz_mounts import line_fit
from .ptz_quality_replay import trial
from .ptz_stripe_tracks import CENTRE, HALO, REASONS


def junction_distance(prior, indices, pixel):
    """Check every point, including those for which no prior track was formed."""
    distance = np.full(len(indices), np.inf)
    crossings = prior["intersections"]
    for n, (j, xy) in enumerate(zip(indices, pixel)):
        m = crossings[(crossings[:, 0] == prior["frame"][j]) & (crossings[:, 1] == prior["rival"][j])]
        pts = np.r_[m[:, 4:6], m[m[:, 8] == 2, 6:8]]
        if len(pts):
            distance[n] = np.min(np.linalg.norm(pts-xy, axis=1))
    return np.minimum(distance, prior["junction_distance"][indices])


def profile_agreement(raw, offset):
    """Compare actual paint cross-sections after removing brightness and a linear background."""
    x = np.arange(-10, 11)
    indices = np.clip(np.rint(offset).astype(int)[..., None]+24+x, 0, 48)
    y = np.take_along_axis(raw[..., 0, :], indices, axis=-1).astype(np.float32)
    y -= y.mean(-1, keepdims=True)
    y -= ((y@x)/(x@x))[..., None]*x
    y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1.e-5)
    return (y*y[:, HALO, CENTRE][:, None, None]).sum(-1)


def temporal_component(good):
    """Keep the component attached to this direct exposure, never crossing three absences."""
    result = np.zeros_like(good, bool)
    if good[HALO]:
        ids = np.flatnonzero(good)
        for run in np.split(ids, np.where(np.diff(ids) > 3)[0]+1):
            if HALO in run:
                result[run] = True
                break
    return result


def sustained(mask, minimum=5):
    return bool(mask[HALO] and mask.sum() >= minimum and mask[:HALO-1].any() and mask[HALO+2:].any())


def connected(direct, safe, cross_time, gap=5):
    """Stop at the first mask. Longer breaks need direct support on the same stations in other frames."""
    take = np.zeros_like(direct)
    if not direct[CENTRE] or not safe[CENTRE]:
        return take
    take[CENTRE] = True
    for delta in (-1, 1):
        last = CENTRE
        for k in range(CENTRE+delta, len(take) if delta > 0 else -1, delta):
            if not safe[k] or abs(k-last) > 11:
                break
            if direct[k]:
                if abs(k-last) > gap and not cross_time[min(k,last)+1:max(k,last)].all():
                    break
                take[k] = True
                last = k
    return take


def consistent(a):
    offset, amp, width = np.moveaxis(a["score"][..., :3], -1, 0)
    corr = profile_agreement(a["raw"], offset)
    centre = offset[:, :, CENTRE, None]
    ref = width[:, HALO, CENTRE, None, None]
    similar = ((abs(width-ref) <= np.maximum(2.25, .40*ref)) & (corr >= .78)
               & (abs(offset-centre) <= 2.25) & (abs(offset) <= 5.5))
    local = (a["live"][:, :, CENTRE] & similar[:, :, CENTRE]
             & (abs(centre[:, :, 0]-centre[:, HALO, 0, None]) <= 1.8)
             & (corr[:, :, CENTRE] >= .88))
    direct = a["live"] & similar & local[:, :, None]
    # A gap can only be crossed where the same visible stripe recurs in neighbouring exposures.
    # Weak or projected samples never count as centres, far support, or new factors.
    repeated = direct.sum(1) >= 3
    live = direct & repeated[:, None, :]
    return corr, local, live, repeated


# One record per actual exposure. The two spans are relative to the direct centre.
ERROR, COUNT, SPAN, SIDE, ARM, RMS, TINT, STRONG, LENGTH, EDGE, SHIFT = range(11)


def support(a, n, t, live, repeated, pixel):
    keep = connected(live, a["safe"][n, t], repeated)
    xy = a["uv"][n, t]
    centre = xy[CENTRE] if t != HALO else pixel
    shift = np.linalg.norm(xy[CENTRE]-centre)
    distance = np.linalg.norm(xy-centre, axis=1)
    remote = np.flatnonzero(keep & (distance >= 36.) & (distance <= 320.))
    chosen = np.zeros_like(keep)
    stats = np.full(11, np.nan)
    stats[SHIFT] = shift
    fit = line_fit(xy[remote])
    if fit is None:
        return chosen, stats
    origin, normal, axis, subset = fit
    far = remote[subset]
    chosen[far] = True
    along = (xy[far]-centre)@axis
    # A cropped arm must actually leave the image. A person, HUD or failed read is not a crop.
    edge = False
    for step in (-1, 1):
        side = CENTRE+step*np.arange(1, 9)
        inside = a["inside"][n, t, side]
        if (not inside.all() and a["projected"][n, t, side].all()
                and a["safe"][n, t, side[inside]].all() and np.all((far-CENTRE)*step < 8)):
            edge = True
    chroma = a["color"][n, t, far]
    stats[:] = [abs((origin-centre)@normal), len(far), np.ptp(along),
                min((along < -36.).sum(), (along > 36.).sum()), min(along.max(), -along.min()),
                np.sqrt(np.mean(((xy[far]-origin)@normal)**2)), np.median(chroma[:, 1]-chroma[:, 0]),
                a["strong"][n, t, far].sum(), np.max(abs(along)), int(edge), shift]
    return chosen, stats


def track(a, pixel):
    corr, local, live, repeated = consistent(a)
    actual = np.zeros_like(live)
    features = np.full(live.shape[:2]+(11,), np.nan)
    for n, t in zip(*np.nonzero(local)):
        actual[n, t], features[n, t] = support(a, n, t, live[n, t], repeated[n], pixel[n])
    shared = (actual & actual[:, HALO:HALO+1]).sum(2)
    good = ((features[..., ERROR] <= 2.25) & (features[..., COUNT] >= 7) & (features[..., SPAN] >= 90.)
            & (features[..., STRONG] >= 2) & (shared >= 5) & (features[..., RMS] <= 1.2))
    tracks = np.stack([temporal_component(row) for row in good])
    bilateral = (features[..., SIDE] >= 3) & (features[..., ARM] >= 76.)
    long_side = ((features[..., LENGTH] >= 210.) & (features[..., SPAN] >= 150.)
                 & (features[..., COUNT] >= 12) & (features[..., RMS] <= .85) & (features[..., ERROR] <= 1.))
    return dict(correlation=corr, local=local, live_grid=live, actual=actual, features=features,
                shared=shared, tracks=tracks, bilateral=bilateral, long_side=long_side)


def classify(a, result, prior, pixel, red):
    j = a["positions"]
    tr, ft = result["tracks"], result["features"]
    gap = junction_distance(prior, j, pixel)
    shift = np.linalg.norm(a["uv"][:, HALO, CENTRE]-pixel, axis=1)
    reason = np.full(len(j), "stripe", "U32")
    hue = np.zeros(len(j), bool)
    edge = np.zeros(len(j), bool)
    bracket = np.zeros(len(j), bool)
    local_hue = np.zeros(len(j), bool)
    tint = np.full(len(j), np.nan)
    for n, idx in enumerate(j):
        mask = tr[n]
        current = ft[n, HALO]
        both = result["bilateral"][n] & mask
        long_side = result["long_side"][n] & mask
        if mask.any():
            tint[n] = np.median(ft[n, mask, TINT])
        hue[n] = tint[n] >= .8 if red[n] else tint[n] <= -.35
        # Faint distant sections may have near-zero chroma. Demand repeated colour
        # at this exact station, including the present exposure, and agreement in sign.
        chroma = a["color"][n, :, CENTRE, 1]-a["color"][n, :, CENTRE, 0]
        coloured = (chroma >= .8 if red[n] else chroma <= -.35) & mask
        local_hue[n] = (sustained(coloured, 7) and coloured.sum() >= .7*mask.sum()
                        and (tint[n] > 0. if red[n] else tint[n] < 0.))
        opposite = tint[n] < -.25 if red[n] else tint[n] > .25
        explicit = hue[n] or local_hue[n] or prior["ordered"][idx]
        edge[n] = (current[EDGE] == 1 and long_side[HALO] and long_side.sum() >= 5
                   and sustained(mask, 7) and explicit and shift[n] <= 1.)
        # A short but visible arm requires full bilateral observations both before and after.
        bracket[n] = (not both[HALO] and current[SIDE] >= 2 and current[ARM] >= 50.
                      and both.sum() >= 4 and both[:HALO].any() and both[HALO+1:].any()
                      and explicit and current[ERROR] <= 1. and shift[n] <= 1. and sustained(mask, 7))
        if gap[n] <= 26.:
            reason[n] = "near_junction"
        elif not a["safe"][n, HALO, CENTRE]:
            reason[n] = "masked"
        elif (not result["local"][n, HALO] or shift[n] > 1.75 or prior["raw_shift"][idx] > 1.75
              or a["score"][n, HALO, CENTRE, 1] < 6.):
            reason[n] = "missing_centre"
        elif not sustained(temporal_component(result["local"][n])):
            reason[n] = "weak_time_support"
        elif not mask[HALO]:
            reason[n] = "short_current"
        elif not sustained(mask) or np.median(ft[n, mask, ERROR]) > 1.35:
            reason[n] = "weak_far_track"
        elif opposite or not (explicit or prior["local_arc"][idx]):
            reason[n] = "colour_or_order"
        elif not ((both[HALO] and both.sum() >= 3) or edge[n] or bracket[n]):
            reason[n] = "missing_arm"
    return dict(verdict=reason, raw_shift=shift, junction_distance=gap, tint=tint, hue=hue | local_hue, edge=edge,
                bracket=bracket, local_hue=local_hue,
                both=result["bilateral"][:, HALO], stable=np.array([sustained(s) for s in tr]),
                remote=ft[:, HALO, :5])


def geometry(shot, previous, src, z, pixel):
    """The prior PTZ trial may differ from the PTZ used to nominate the original conflict."""
    control = trial(shot.c, previous)
    frame, path = z["frame"], z["pid"]
    circle = np.full_like(path, int(src["circle"]))
    old = nearest_path(shot, control, frame, pixel, path)
    alt = nearest_path(shot, control, frame, pixel, z["rival"])
    arc = old if np.array_equal(path, circle) else nearest_path(shot, control, frame, pixel, circle)
    for key, fit in (("original_gap", old), ("alternative_gap", alt), ("circle_gap", arc)):
        z[key][:, 1] = np.linalg.norm(fit["duv"], axis=1)
    z["margin"] = np.minimum(z["original_gap"].min(1), z["circle_gap"].min(1))-z["alternative_gap"].max(1)
    return (z["margin"] >= 6.) & (z["original_gap"].min(1) >= 9.) & (z["circle_gap"].min(1) >= 9.) & (
        z["alternative_gap"].max(1) <= 5.) & (z["nearest_measured"][:, 0] >= 8.)


def apply(shot, e, u, z):
    """Add only the new assignments. The previous changes and the original locks remain auditable."""
    k = z["ids"]
    take = z["verdict"] == "stripe"
    ids = k[take]
    frame = z["frame"]
    pixel = u["original"][k]
    require(np.array_equal(z["row"], u["row"][k]) and np.array_equal(z["pts"], u["pts"][k])
            and (u["action"][k] == "keep").all() and u["locked"][k].all()
            and (u["scale"][k] == 1.).all() and z["auto"][take].all(), "protected or changed input")
    distance = occupied(dict(frame=frame, index=u["index"][k]), e, shot, pixel, z["rival"], take)
    repeated = take & (distance < 6.)
    change = {key:v.copy() for key, v in u.items()}
    change["prior_revision"] = u["automatic_revision"].copy()
    change["historical_lock"] = u["locked"].copy()
    change["automatic_revision"][:] = False
    change["automatic_revision"][ids] = True
    change["locked"][ids] = False
    change["action"][ids] = "replace"
    change["reason"][ids] = np.where(repeated[take], "stripe_duplicate", "stripe")
    change["duplicate_distance"][ids] = distance[take]
    change["target"][ids] = z["rival"][take]
    change["station"][ids] = z["station"][take]
    change["proposed"][ids] = u["original"][ids]
    # Bound the added squared influence per exposure and path after all previous assignments.
    scale = np.where(repeated[take], .05, 1.)
    for p, f in np.unique(np.c_[z["rival"][take], frame[take]], axis=0):
        at = (change["target"][ids] == p) & (frame[take] == f)
        used = (e["path"] == p) & (e["frame"] == f)
        left = max(1., 12.-np.sum(shot.weight[:shot.n][used]**2))
        request = np.sum((u["weight"][ids[at]]*scale[at])**2)
        scale[at] *= min(1., np.sqrt(left/request))
    change["scale"][ids] = scale
    require(np.array_equal(change["uv"][k], pixel) and (change["scale"] > 0).all(), "moved or removed source")
    z.update(action=np.where(take, "replace", "keep"), duplicate_distance=distance, repeated=repeated)
    return change


def compact(a, src, z):
    """Expose the measured centres to the shared replay, without counting overlapping grids twice."""
    n, t = np.nonzero(z["tracks"])
    trace = np.full(z["tracks"].shape+(2,), -1, np.int32)
    order = np.argsort(z["action"][n] != "replace", kind="stable")
    n, t = n[order], t[order]
    codes = np.arange(len(t), dtype=np.int32)
    trace[n, t] = np.c_[codes, codes]
    # Keep all trace centre references so the replay can remove the entire 36 px neighbourhood.
    ids, step, pos = np.nonzero(z["actual"] & z["tracks"][:, :, None])
    priority = np.argsort(z["action"][ids] != "replace", kind="stable")
    ids, step, pos = ids[priority], step[priority], pos[priority]
    buckets = {}
    selected = []
    for i, (j, h, x) in enumerate(zip(ids, step, pos)):
        key = int(a["times"][j, h]), int(a["path"][j])
        xy = a["uv"][j, h, x]
        cell = tuple(np.floor(xy/6.).astype(int))
        table = buckets.setdefault(key, {})
        if any(np.sum((xy-point)**2) < 36. for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               for point in table.get((cell[0]+dx, cell[1]+dy), [])):
            continue
        table.setdefault(cell, []).append(xy)
        selected.append(i)
    ids, step, pos = ids[selected], step[selected], pos[selected]
    far_codes = trace[ids, step, 0]
    row = np.r_[n, ids]
    col = np.r_[t, step]
    site = np.r_[np.full(len(t), CENTRE, int), pos]
    arc = src["arc_indices"]
    z["trace"] = trace
    z["codes"] = np.r_[codes, far_codes, np.full(len(arc), -1, np.int32)]
    z["measured"] = np.arange(len(z["codes"])) >= len(row)
    return dict(frame=np.r_[a["times"][row, col], src["frame"][arc]],
                uv=np.vstack([a["uv"][row, col, site], src["uv"][arc]]),
                station=np.r_[a["s"][row, site], src["station"][arc]],
                path=np.r_[a["path"][row], src["path"][arc]],
                strong=np.r_[a["strong"][row, col, site], src["strong"][arc]],
                circle=src["circle"], **{k:src[k][a["positions"]] for k in
                 ("origin_row", "source_packet", "source_row", "family", "admission_reason")})


def assess(shot, e, previous, prior, src, u, a, red):
    j = a["positions"]
    z = {k:prior[k][j].copy() for k in ("ids", "row", "frame", "pts", "pid", "rival", "station",
         "nearest_measured", "original_gap", "alternative_gap", "circle_gap", "old_station", "arc_confirmed",
         "arc_count", "local_arc", "ordered", "manual", "auto", "lineage", "bounded")}
    k = z["ids"]
    require(float(a["offset"]) == 0. and np.array_equal(a["pts"], shot.c.pts)
            and np.array_equal(a["row"], z["row"]) and np.array_equal(a["path"], z["rival"])
            and np.array_equal(a["times"][:, HALO], z["frame"]) and np.array_equal(z["pid"], u["path"][k])
            and np.array_equal(src["ids"][j], k) and np.isin(prior["verdict"][j], REASONS).all()
            and u["temporal"][k].all() and z["auto"].all(), "grid row mismatch")
    pixel = u["original"][k]
    ok = geometry(shot, previous, src, z, pixel)
    result = track(a, pixel)
    z.update(result, **classify(a, result, prior, pixel, red))
    z["verdict"][~ok] = "camera_disagreement"
    z.update(prior_reason=prior["verdict"][j], sampled=a["sampled"], arc=prior["arc"],
             arc_clear=prior["arc_clear"])
    src["arc_indices"] = np.flatnonzero(prior["measured"] & a["sampled"][src["frame"]])
    change = apply(shot, e, u, z)
    return compact(a, src, z), z, change
