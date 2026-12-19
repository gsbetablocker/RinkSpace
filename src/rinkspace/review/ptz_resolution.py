"""Resolve confused stripe shoulders and print edges on the original exposures."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .ptz_admission import load_camera
from .ptz_geometry import field, on_ice
from .ptz_inputs import digest, frames, require
from .ptz_observations import occluders
from .ptz_profiles import footprint
from .ptz_quality import LINE, PRINT, RISE, FALL
from .ptz_reconstruction import seed_camera
from ..session.ptz_experiment import save_arrays


def half_contrast(y):
    """One monotone transition per visible side, with two flat shoulders."""
    y = np.asarray(y, float)
    h = y.shape[1]//2
    lo = np.median(y[:, :9], 1)
    hi = np.median(y[:, -9:], 1)
    ramp = (y-lo[:, None])/np.maximum(1., hi-lo)[:, None]
    def crossing(v):
        ix = np.arange(len(y))
        j = np.argmax(ramp >= v, 1).clip(1)
        a = ramp[ix, j-1]
        return j-1-h+np.clip((v-a)/np.maximum(1.e-5, ramp[ix, j]-a), 0, 1)
    width = crossing(.9)-crossing(.1)
    monotone = (np.maximum.accumulate(ramp, axis=1)-ramp).max(1)
    center = crossing(.5)
    ok = ((hi-lo >= 20.) & (width > 0.) & (width < h) & (monotone < .21)
          & (np.ptp(ramp[:, :8], 1) < .20) & (np.ptp(ramp[:, -8:], 1) < .20))
    return center, width, ok


def single_band(signal):
    """Both boundaries must belong to the same continuous coloured stripe."""
    n = signal.shape[1]
    peak = np.max(signal[:, n//3:2*n//3], axis=1)
    shoulder = np.maximum(signal[:, :10].mean(1), signal[:, -10:].mean(1))
    level = shoulder+.5*(peak-shoulder)
    above = signal > level[:, None]
    left = np.argmax(above, 1)
    right = n-1-np.argmax(above[:, ::-1], 1)
    inside = (np.arange(n) >= left[:, None]) & (np.arange(n) <= right[:, None])
    gaps = (inside & ~above).sum(1)
    center = signal[np.arange(len(peak)), (left+right)//2]
    return (peak-shoulder >= 5) & (gaps <= 1) & (center > level) & (right-left >= 7)


def ring_competition(f, cam, a, use, spots, unit):
    """Resolve same-polarity concentric edges and line/arc confusion."""
    rival = np.full(len(use), -1, np.int32)
    for offset in range(0, len(use), 40000):
        ix = use[offset:offset+40000]
        xy, jac = on_ice(f.core, cam, a["frame"][ix], a["uv"][ix])
        kind = a["family"][ix]
        pid = a["path"][ix]
        normal = a["normal"][ix]
        best = np.full(len(ix), np.inf)
        for center in spots:
            near = np.linalg.norm(xy*unit-center, axis=1) < .55
            rival[offset:offset+len(ix)][near & (kind == LINE)] = -2
        for j, p in enumerate(f.paths.values()):
            if p["kind"] != 1 or not p["label"].endswith((":inner", ":outer", ":middle", ":center")):
                continue
            radius = p["parameters"][3]
            r = xy-p["parameters"][:2]
            d = np.linalg.norm(r, axis=1)
            gradient = np.einsum("ni,nij->nj", r/np.maximum(1.e-9, d[:, None]), jac)
            magnitude = np.maximum(1.e-9, np.linalg.norm(gradient, axis=1))
            dot = np.sum(gradient*normal, axis=1)/magnitude
            sign = 1 if p["label"].endswith((":outer", ":inner")) else -1
            same = (kind == LINE) | (dot*sign*np.where(kind == RISE, 1, -1) > .92)
            distance = abs(d-radius)/magnitude
            hit = ((pid != j) & same & (abs(dot) > .92) & (distance < 3.25) & (distance < best))
            rival[offset:offset+len(ix)][hit] = j
            best[hit] = distance[hit]
    return rival


def rail_conflict(f, c, a, ids, support=None):
    out = np.zeros(len(ids), bool)
    for j in np.unique(a["path"][ids]):
        p = f.paths[f.keys[j]]
        part = np.flatnonzero(a["path"][ids] == j)
        ix = ids[part]
        s = np.interp(a["station"][ix], p["knots"], np.array(p["vertices"])[:, 0])
        guard = np.full(len(ix), 10.)
        # A complete image match can resolve an individual stroke even when
        # the old fixed guard would consume half a small installation.
        if support is not None and p["label"] in support["by_label"]:
            t = a["frame"][ix]
            match = support["by_label"][p["label"]][t]
            seed = support["seed"]
            ref = seed.project(f.core, t, f.at(f.keys[j], a["station"][ix])[0])
            delta = a["uv"][ix]-ref["uv"]-match[:, 4:6]
            along = np.abs(np.sum(delta*a["normal"][ix], axis=1))
            agree = (match[:, -1] == 1) & (ref["status"] == 0) & (along <= 2.5)
            guard[agree] = support["guard"][t[agree]]
        for level in (0., f.board[5]):
            world = np.asarray(f.core.board_points(f.board, s % f.period, np.full(len(ix), level)))
            q = c.project(f.core, a["frame"][ix], world)
            gap = (q["uv"][:, 1]-a["uv"][ix, 1])*(1 if not level else -1)
            out[part] |= (q["status"] == 0) & (gap < guard)
    return out


def winding(f, paths, s):
    """Resolve holes by containment, independent of SVG names or winding order."""
    sign = np.zeros(len(paths))
    loops = {}
    for j, p in enumerate(f.paths.values()):
        if p["kind"] != 8:
            continue
        loop = np.array(p["vertices"], np.float32)
        if len(loop) < 4 or np.linalg.norm(loop[0]-loop[-1]) > 1.e-5:
            continue
        loops.setdefault(p["label"], {})[j] = (loop, loop.min(0), loop.max(0))
    for group in loops.values():
        for pid, (loop, lo, hi) in group.items():
            p = f.paths[f.keys[pid]]
            depth = 0
            for j, (other, lower, upper) in group.items():
                if j == pid or not (np.all(lo > lower) and np.all(hi < upper)):
                    continue
                if all(cv2.pointPolygonTest(other, tuple(point), False) > 0 for point in loop[:-1]):
                    depth += 1
            area = cv2.contourArea(loop, oriented=True)
            ids = paths == pid
            dz = np.diff(loop[:, 1])[np.searchsorted(p["knots"], s[ids]).clip(1)-1]
            sign[ids] = np.sign(area*dz)*(-1 if depth % 2 else 1)
    return sign


@dataclass
class InkGroup:
    rows: np.ndarray
    shift: float
    peaks: np.ndarray
    valid: np.ndarray
    # Only ambiguous groups need the original three signed gradient strips.
    strips: np.ndarray | None = None


def ink_peaks(local, shift):
    """Measure individual strokes in this exposure, never copy a neighbour's UV."""
    pos = np.arange(local.shape[2]) - (local.shape[2]-1)*.5
    window = abs(pos-shift) <= 4
    # Match the original strip reader's precision before applying the sign.
    score = local.astype(np.float32, copy=False).mean(1).astype(float)
    best = np.argmax(np.where(window, score, -np.inf), axis=1)
    n = np.arange(len(best))
    top = score[n, best]
    l, r = score[n, best-1], score[n, best+1]
    peak = pos[best]+np.clip((r-l)*.5/np.maximum(1.e-6, 2*top-l-r), -.5, .5)
    side = np.ptp(np.argmax(np.where(window, local, -np.inf), axis=2), axis=1)
    accept = ((top > 13.) & (top >= .6*abs(score).max(1)) & (side <= 3)
              & (abs(peak-shift) < 3.5) & (top >= l) & (top >= r))
    return peak, accept


def recheck_ink(groups, frame, label, site, path, base, pts, tb):
    """Check competing letter spacing peaks between two reliable views of the same sites."""
    strong = defaultdict(list)
    for g in groups:
        if g.strips is None:
            strong[label[g.rows[0]]].append(g)
    audit, original = [], []
    for g in groups:
        if g.strips is None:
            continue
        rows = g.rows
        i, name = frame[rows[0]], label[rows[0]]
        sides = {}
        for ref in strong[name]:
            j = frame[ref.rows[0]]
            dt = int(pts[j])-int(pts[i])
            if not dt or abs(dt)*tb[0]*10 > 3*tb[1]:
                continue
            sign = 1 if dt > 0 else -1
            if sign in sides and abs(dt) >= sides[sign][0]:
                continue
            # A label can cover disjoint words. Require common physical stations.
            common = np.intersect1d(site[rows], site[ref.rows[ref.valid]])
            if len(common) >= 5:
                sides[sign] = abs(dt), ref, j
        if len(sides) != 2:
            continue
        (_, left, before), (_, right, after) = sides[-1], sides[1]
        centre = .5*(left.shift+right.shift)
        if abs(left.shift-right.shift) > 3. or abs(centre-g.shift) <= 7.:
            continue
        # Neighbours only nominate a second search window. It must win on the
        # current raw pixels, with the same signed contrast and peak tests.
        links = []
        for ref in (left, right):
            _, a, b = np.intersect1d(site[rows], site[ref.rows], return_indices=True)
            links.append((a, ref.valid[b], ref.peaks[b]))
        # Use the original half-pixel lattice. A broad maximum can be split
        # across multiple adjacent shifts when different letters come into view.
        low = max(-31.5, max(left.shift, right.shift)-3.)
        high = min(31.5, min(left.shift, right.shift)+3.)
        options = []
        for shift in np.arange(low, high+.5):
            peaks, valid = ink_peaks(g.strips, shift)
            agree = valid.copy()
            for a, seen, offset in links:
                match = np.zeros(len(rows), bool)
                match[a] = seen & (abs(peaks[a]-offset) <= 3.)
                agree &= match
            options.append(((agree.sum(), valid.sum(), -abs(shift-centre)), shift, peaks, valid, agree))
        _, shift, peaks, valid, agree = max(options, key=lambda option: option[0])
        replace = (valid.sum() > g.valid.sum() and valid.mean() >= .8 and agree.sum() >= 5
                   and len(np.unique(path[rows[agree]])) >= 3 and np.ptp(base[rows[agree], 0]) >= 60.)
        audit.append((i, name, before, after, g.shift, shift, g.valid.sum(), valid.sum(), agree.sum(), replace))
        original.append(np.c_[np.full(len(rows), len(audit)-1), rows, g.peaks, g.valid, peaks, valid, agree])
        if replace:
            g.shift, g.peaks, g.valid = shift, peaks, valid
    return (np.asarray(audit).reshape(-1, 10),
            np.vstack(original) if original else np.empty((0, 7)))


def ink_consensus(y, base, normal, label, pid, winding, *, votes=None, reference=None):
    """Independently score the horizontal edges of a whole print.

    Separate halves must agree on a unique displacement. Only actual local
    peaks are returned as new readings. No common displacement is a pixel.
    """
    groups = []
    valid = ((abs(normal[:, 0]) > .76) & (base[:, 0] >= 48) & (base[:, 0] < 1872)
             & (winding != 0))
    if valid.sum() < 10:
        return groups
    select = np.flatnonzero(valid)
    # Average a small vertical strip, allowing for each edge's own slope.
    dx = np.arange(-41, 42)
    dy = np.array([-3, 0, 3])
    x = (base[select, 0, None, None]+dx[None, None, :]-
         (normal[select, 1]/normal[select, 0])[:, None, None]*dy[None, :, None])
    v = np.broadcast_to(base[select, 1, None, None]+dy[None, :, None], x.shape)
    grid = np.stack([x, v], -1).astype("f").reshape(-1, len(dx), 2)
    sample = cv2.remap(y, grid, None, cv2.INTER_LINEAR).reshape(-1, 3, len(dx)).astype("f")
    edges = sample[:, :, 5:]-sample[:, :, :-5]
    raw = edges.mean(1)*winding[select, None]
    pos = .5*(dx[5:]+dx[:-5])
    for h in np.unique(label[select]):
        cols = np.flatnonzero(label[select] == h)
        order = cols[np.argsort(base[select[cols], 0])]
        for ii in np.split(order, np.flatnonzero(np.diff(base[select[order], 0]) > 240)+1):
            if len(ii) < 10 or np.ptp(base[select[ii], 0]) < 72:
                continue
            scales = abs(raw[ii]).max(1)
            vote = raw[ii]/np.maximum(20., scales[:, None])
            signed = vote.mean(0)
            m = abs(signed).argmax()
            polarity = np.sign(signed[m])
            resolved = False
            if reference is not None:
                known = reference[pid[select[ii]]]
                known = known[known != 0]
                if len(known) >= len(ii)*.5 and abs(known.mean()) >= .8:
                    resolved = True
                    polarity = np.sign(known.mean())
                    m = np.argmax(signed*polarity)
            combined = signed*polarity
            dist = abs(pos-pos[m])
            if (abs(pos[m]) > 32 or combined[m] < .48 or
                    combined[dist >= 7].max() > .82*combined[m] or
                    (not resolved and -combined.min() > .94*combined[m])):
                continue
            halves = [np.argmax(polarity*vote[j::2].mean(0)) for j in (0, 1)]
            if abs(halves[0]-halves[1]) > 3:
                continue
            local = edges[ii]*winding[select[ii], None, None]*polarity
            peak, accept = ink_peaks(local, pos[m])
            if accept.sum() >= 5:
                if votes is not None:
                    if combined[m] >= .64 and -combined.min() < .79*combined[m]:
                        votes.extend((p, polarity) for p in np.unique(pid[select[ii[accept]]]))
                if reference is not None:
                    expected = reference[pid[select[ii]]]
                    accept &= (expected == 0) | (expected == polarity)
                    if accept.sum() < 5:
                        continue
                    same = (expected == 0) | (expected == polarity)
                    strips = local[same] if accept[same].mean() < .8 else None
                    groups.append(InkGroup(select[ii[same]], pos[m], peak[same], accept[same], strips))
                else:
                    groups.append(InkGroup(select[ii], pos[m], peak, accept))
    return groups


def ink_votes(w, k):
    """Ink polarity votes come from other visible strokes of the same physical path."""
    cv2.setNumThreads(1)
    f, root = field(w), w["out"]
    c = seed_camera(w, k)
    boxes, _ = occluders(w, c.pts)
    with np.load(root/(k+"_source.npz")) as z:
        path, site = z["site_path"], z["site"]
        sign = winding(f, path, z["site_station"])
        keep = (z["site_family"] == PRINT) & ~z["site_panel"] & (sign != 0)
        row = np.flatnonzero(keep[site] & ~np.isin(z["flags"], [1, 2]))
        base, normal, frame = z["base"][row], z["normal"][row], z["frame"][row]
        site = site[row]
    labels = np.unique([p["label"] for p in f.paths.values()], return_inverse=True)[1]
    bounds = np.searchsorted(frame, np.arange(len(c.pts)+1))
    data = []
    for i, planes, _ in frames(w, c.pts):
        ix = np.arange(bounds[i], bounds[i+1])
        if len(ix) < 10:
            continue
        ix = ix[~footprint(base[ix], np.array([44., 5.]), w["hud"]+boxes[i])]
        ids = site[ix]
        votes = []
        ink_consensus(planes[0], base[ix], normal[ix], labels[path[ids]], path[ids], sign[ids], votes=votes)
        # A duplicated edge can never cast a second vote in the same frame.
        data.extend((i, p, int(v)) for p, v in sorted(set(votes)) if (p, -v) not in votes)
    save_arrays(root/(k+"_ink.npz"), votes=np.array(data, int).reshape(-1, 3),
                profiles_sha256=digest(root/(k+"_source.npz")))
    print(k, "ink votes", len(data), flush=True)


def ink_reference(votes, n):
    ids, sign = votes[:, 1:].T
    count = np.bincount(ids, minlength=n)
    net = np.bincount(ids, sign, minlength=n)
    return np.where((count >= 8) & (abs(net) >= .8*count), np.sign(net), 0).astype(np.int8)


def signed_edges(y, xy, normal, polarity):
    """Test the archived pixel itself, without searching for a closer edge."""
    dy = np.array([-2., 0., 2.])
    dx = np.array([-4., -3., 3., 4.])
    x = (xy[:, 0, None, None]+dx[None, None, :]-
         (normal[:, 1]/normal[:, 0])[:, None, None]*dy[None, :, None])
    v = np.broadcast_to(xy[:, 1, None, None]+dy[None, :, None], x.shape)
    g = np.stack([x, v], -1).reshape(-1, 4, 2).astype("f")
    s = cv2.remap(y, g, None, cv2.INTER_LINEAR).reshape(-1, 3, 4).astype("f")
    gradient = (s[:, :, 2:].mean(2)-s[:, :, :2].mean(2))*polarity[:, None]
    return np.where(gradient.min(1) >= 12., 1, np.where(gradient.max(1) <= -12., -1, 0))


def same_stroke(p, q):
    """Match physical outlines across resampling and small placement corrections."""
    if p["label"] != q["label"]:
        return False
    a, b = (np.asarray(x["vertices"], float) for x in (p, q))
    if min(len(a), len(b)) < 4 or any(np.linalg.norm(z[0]-z[-1]) > 1.e-5 for z in (a, b)):
        return False
    if np.array_equal(a, b):
        return True
    lo, hi = np.minimum(a.min(0), b.min(0)), np.maximum(a.max(0), b.max(0))
    if np.any(hi-lo < 1.e-8):
        return False
    def mask(v):
        grid = np.rint(95*(v-lo)/(hi-lo)).astype(np.int32)
        return cv2.fillPoly(np.zeros((96, 96), np.uint8), [grid], 1)
    left, right = mask(a), mask(b)
    return (left & right).sum() >= .60*(left | right).sum()


def registered_edges(w, k, current, original, a, c):
    """Check stroke polarity against independent votes for the same closed shape."""
    with np.load(w["out"]/(k+"_resolved.npz")) as z:
        signs = z["polarity"]
    # Same key alone is insufficient when the artwork has changed.
    ref = np.zeros(len(original.keys), np.int8)
    for i, key in enumerate(original.keys):
        if key not in current.ids or not signs[current.ids[key]]:
            continue
        p, q = current.paths[key], original.paths[key]
        if same_stroke(p, q):
            ref[i] = signs[current.ids[key]]
    state = np.zeros(len(a["frame"]), np.int8)
    ix = np.flatnonzero((ref[a["path"]] != 0) & ~a["fixed"] & (abs(a["normal"][:, 0]) > .76)
                        & (a["uv"] >= [8, 4]).all(1) & (a["uv"] < [1912, 1076]).all(1))
    if not len(ix):
        return state
    ix = ix[np.argsort(a["frame"][ix])]
    pid = a["path"][ix]
    expected = winding(original, pid, a["station"][ix])*ref[pid]
    bins = np.searchsorted(a["frame"][ix], np.arange(len(c.pts)+1))
    boxes, _ = occluders(w, c.pts)
    for i, (y, _, _), _ in frames(w, c.pts):
        select = np.arange(bins[i], bins[i+1])
        if not len(select):
            continue
        uv = a["uv"][ix[select]]
        use = select[~footprint(uv, np.array([8., 4.]), w["hud"]+boxes[i])]
        if len(use):
            rows = ix[use]
            state[rows] = signed_edges(y, a["uv"][rows], a["normal"][rows], expected[use])
    return state


def confirm(w, k):
    from .ptz_replay import packet
    from .ptz_inputs import read
    cv2.setNumThreads(1)
    a, seed, c = packet(w, k)
    f, root = field(w), w["out"]
    with np.load(root/(k+"_source.npz")) as z:
        frame = z["frame"]
        site = z["site"]
        path = z["site_path"][site]
        station = z["site_station"][site]
        panel = z["site_panel"][site]
        stats, base, normal, flags = z["stats"], z["base"], z["normal"], z["flags"]
        family = z["site_family"][site]
    label = np.unique([p["label"] for p in f.paths.values()], return_inverse=True)[1][path]
    with np.load(root/(k+"_source.npz")) as z:
        entry = winding(f, z["site_path"], z["site_station"])[z["site"]]
    evidence, vote_hash = [], []
    for shot in w["shots"]:
        file = root/(shot+"_ink.npz")
        with np.load(file) as z:
            if shot == k:
                require(str(z["profiles_sha256"]) == digest(root/(k+"_source.npz")), "stale ink votes")
            evidence.append(z["votes"])
            vote_hash.append(digest(file))
    polarity = ink_reference(np.vstack(evidence), len(f.keys))
    origin = a["profile_index"]
    direct = origin >= 0
    decision = np.zeros(len(origin), np.uint8)
    curve = np.flatnonzero(direct & np.isin(a["family"], [LINE, RISE, FALL]))
    identity = w["job"].parent/"ptz_identity.json"
    spec = read(identity) if identity.is_file() else {}
    spots = []
    if w["field"] in spec.get("fields", []):
        spots = list(spec["spot_search_xy_m"])
        spots.extend([np.asarray(p["parameters"][:2])*w["metres"] for p in f.paths.values()
                      if p["label"] in spec["spot_centres"]])
    other = ring_competition(f, c, a, curve, spots, w["metres"])
    decision[curve[other != -1]] = 1
    # Do not attach the coloured board trim to the nearest letter.
    ink = np.flatnonzero(direct & (a["family"] == PRINT))
    # Panel edges already passed the signed exterior-shoulder test.
    glyph = ink[~panel[origin[ink]]]
    from .ptz_short_side import rail_support
    trim = rail_support(w, k, seed)
    decision[glyph[rail_conflict(f, c, a, glyph, trim)]] = 2
    # Fast motion plus an already broad, asymmetric intensity ramp on a
    # letter cannot establish which of two nearby strokes produced it.
    with np.load(root/(k+"_track.npz")) as tr:
        o, flow = tr["offsets"], tr["flow"]
        d = np.zeros((len(o), 2))
        for i, (l0, r0) in enumerate(zip(o, o[1:])):
            block = flow[l0:r0]
            block = block[block[:, 6] > 0]
            if len(block):
                d[i] = np.median(block[:, 2:4]-block[:, :2], axis=0)
        d[-1] = d[-2]
        vel = d[np.isin(tr["pts"], c.pts)]
    speed = abs(np.sum(vel[a["frame"][ink]]*a["normal"][ink], axis=1))
    ambiguous = (~panel[origin[ink]] & (speed > 15.) & (stats[origin[ink], 2] > 8.)
                 & (stats[origin[ink], 5] > .42))
    decision[ink[ambiguous]] = 7
    u = a["uv"].copy()
    endpoint = np.flatnonzero(origin <= -1_000_000)
    with np.load(root/(k+"_panels.npz")) as z:
        ix = -origin[endpoint]-1_000_000
        row = z["row"][ix]
        sign = 2*z["edges"][row, 3]-1
        raw = z["raw"][ix, 0].astype(float)*sign[:, None]
        peak, width, clean = half_contrast(raw)
        # Smooth pans can have a whole plateau of equal maximum gradient.
        # Measure mid-level directly for wide, single transitions.
        use = clean & (width >= 6.)
        center = z["uv"][ix, 0]+peak
        u[endpoint[use], 0] = center[use]
        # Distinct edges along one panel must have a coherent centreline.
        for r in np.unique(row):
            ids = np.flatnonzero(row == r)
            if use[ids].sum() >= 5:
                consensus = np.median(peak[ids[use[ids]]])
                x = u[endpoint[ids], 0]-z["uv"][ix[ids], 0]
                decision[endpoint[ids[abs(x-consensus) > 3.]]] = 3
    wide = np.flatnonzero(direct & (stats[origin.clip(0), -1] < 0))
    signs = np.array([1 if w["spec"]["wide_lines"].get(p["label"]) == "red" else -1
                      for p in f.paths.values()])
    boxes, _ = occluders(w, c.pts)
    reverse = np.full(len(frame), -1, int)
    reverse[origin[direct]] = np.flatnonzero(direct)
    bounds = np.searchsorted(frame, np.arange(len(c.pts)+1))
    additional, support, candidates = [], [], []
    for i, planes, _ in frames(w, c.pts):
        ids = wide[a["frame"][wide] == i]
        if len(ids):
            r = origin[ids]
            p = base[r, None]+normal[r, None]*np.arange(-144, 145, 2)[None, :, None]
            grid = ((p-.5)*.5).astype("f")
            signal = [cv2.remap(plane, grid, None, cv2.INTER_LINEAR).astype("f") for plane in planes[1:]]
            color = (signal[1]-signal[0])*signs[path[r], None]
            ok = single_band(cv2.GaussianBlur(color.astype("f"), (5, 1), 1.))
            decision[ids[~ok]] = 4
        rr = np.arange(bounds[i], bounds[i+1])
        rr = rr[(family[rr] == PRINT) & ~panel[rr] & ~np.isin(flags[rr], [1, 2])]
        if len(rr) < 10:
            continue
        rr = rr[~footprint(base[rr], np.array([44., 5.]), w["hud"]+boxes[i])]
        groups = ink_consensus(planes[0], base[rr], normal[rr], label[rr], path[rr], entry[rr],
                               reference=polarity)
        for group in groups:
            group.rows = rr[group.rows]
            candidates.append(group)
    audit, peaks = recheck_ink(candidates, frame, label, site, path, base, c.pts, w["tb"])
    for group in candidates:
        src, shift, x, valid = group.rows, group.shift, group.peaks, group.valid
        pos = reverse[src]
        supported = pos >= 0
        q = pos[supported]
        residual = (u[q, 0]-base[src[supported], 0])*normal[src[supported], 0]
        residual += (u[q, 1]-base[src[supported], 1])*normal[src[supported], 1]
        conflict = abs(residual-shift*normal[src[supported], 0]) > 7.
        decision[q[conflict]] = 5
        new = valid & (~supported | (decision[pos] == 5))
        if new.any():
            additional.append(np.c_[src[new], x[new]])
        support.append([frame[src[0]], label[src[0]], len(src), shift, valid.sum(), conflict.sum()])
    extra = np.vstack(additional) if additional else np.empty((0, 2))
    ix = extra[:, 0].astype(int)
    pts = base[ix]+np.c_[extra[:, 1], np.zeros(len(ix))]
    add = dict(frame=frame[ix], path=path[ix], station=station[ix], uv=pts, normal=normal[ix],
               profile_index=ix, radius=np.full(len(ix), .08), family=family[ix])
    if len(ix):
        ok = ~rail_conflict(f, c, add, np.arange(len(ix)), trim)
        add = {key:value[ok] for key, value in add.items()}
    # The crossing is an inference from measured arms. Do not double count
    # if any of the supporting rows is now physically unresolved.
    with np.load(root/(k+"_checked_crossings.npz")) as z:
        ids = np.flatnonzero(a["family"] == 7)
        require(len(ids) == len(z["frame"]), "crossing identity")
        for h, u0 in enumerate(ids):
            l, r = z["offsets"][2*h:2*h+3:2]
            if np.any(decision[z["rows"][l:r]]):
                decision[u0] = 6
    source = root/(k+"_checked_data.npz")
    changed = np.linalg.norm(u-a["uv"], axis=1) > 1.e-6
    save_arrays(root/(k+"_resolved.npz"), decision=decision, support=np.array(support).reshape(-1, 6),
                ink_rechecks=audit, ink_alternatives=peaks,
                polarity=polarity, ink_sha256=np.array(vote_hash),
                updated=np.flatnonzero(changed), updated_uv=u[changed], curve=curve, rival=other,
                **{"new_"+key:v for key, v in add.items()}, data_sha256=digest(source),
                camera_sha256=digest(root/"refined"/(k+".npz")))
    print(k, "raw checks", np.bincount(decision, minlength=7), "remeasured", changed.sum(),
          "verified stylized edges", len(add["frame"]), flush=True)
