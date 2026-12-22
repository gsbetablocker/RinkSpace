"""Check ice material identity in the local metric of the frozen playing surface."""

from __future__ import annotations

import numpy as np

from .ptz_geometry import on_ice
from .ptz_quality import LINE, RISE

# Negative profile IDs have disjoint namespaces for corners, panels, new
# ice measurements and print groups. Never classify ink by a one-sided test.
PROFILE_RANGE = 100_000_000
SUPPLEMENT_BASE = 600_000_000
GRAZING_BASE = 1_000_000_000
FLANK_BASE = GRAZING_BASE + PROFILE_RANGE
COLUMN_BASE = FLANK_BASE + PROFILE_RANGE


def rings(f):
    circles = {
        p["label"]: np.asarray(p["parameters"][:4])
        for p in f.paths.values()
        if p["layer"] == "ice" and p["kind"] == 1
    }
    for label in circles:
        if label.endswith(":outer"):
            name = label.removesuffix(":outer")
            keys = [name + ":" + end for end in ("center", "inner", "middle", "outer")]
            if all(key in circles for key in keys):
                group = np.stack([circles[key] for key in keys])
                if np.allclose(group[:, :2], group[0, :2]) and (np.diff(group[:, 3]) > 0).all():
                    yield name, group[0, :2], group[:, 3]


def ring_chord(xy, centre, radii):
    """Count rays within ONE painted band, including tangential profiles."""
    d = np.linalg.norm(xy - centre, axis=-1)
    inner = (d >= radii[0]) & (d <= radii[1])
    outer = (d >= radii[2]) & (d <= radii[3])
    return np.maximum(inner.sum(axis=1), outer.sum(axis=1))


def stripe_conflict(xy, normals, centre, radii):
    """A true, narrow stripe can cross the band. Measure across the finite line.

    Use the projected footprint along the line's *world* normal. A slanted
    image scan can be long in world space even when the paint is narrow.
    """
    count = ring_chord(xy, centre, radii)
    span = abs(np.sum((xy[:, -1] - xy[:, 0]) * normals, axis=1))
    d = np.linalg.norm(xy[:, 2] - centre, axis=1)
    band = np.where(d < (radii[1] + radii[2]) * 0.5, radii[1] - radii[0], radii[3] - radii[2])
    ratio = span / band
    return count, ratio, (count >= 4) & (ratio >= 0.60)


def central_chord(xy, centre, radii, ratio):
    """A scan crosses both painted halves of the inner band and the unpainted spot.

    Endpoints must be near opposite outer edges, both shoulders on paint and the
    world width across the stripe appreciable. No image residual enters the test.
    """
    rel = xy - centre
    d = np.linalg.norm(rel, axis=2)
    far = d[:, [0, 4]] / radii[1]
    span = (rel[:, 0] * rel[:, -1]).sum(1)
    shoulders = d[:, [1, 3]]
    return (
        (ratio >= .35)
        & (d[:, 2] <= radii[0] + .1 * (radii[1] - radii[0]))
        & (span < -.55 * radii[1]**2)
        & ((far > .75) & (far < 1.2)).all(1)
        & ((shoulders > radii[0]) & (shoulders < radii[1])).all(1)
    )


def line_chords(f, c, a, stats, *, central_only=False):
    """Repeat the measured full width on the inverse rolling projection."""
    houses = list(rings(f))
    if not houses:
        return
    axes = np.zeros((len(f.paths), 2))
    for i, p in enumerate(f.paths.values()):
        if p["kind"] == 0 and p["layer"] == "ice":
            seg = np.reshape(p["parameters"], (2, 3))
            delta = seg[1, :2] - seg[0, :2]
            axes[i] = delta[::-1] * [-1.0, 1.0] / max(1.0e-12, np.linalg.norm(delta))
    raw = a["profile_index"]
    ids = np.flatnonzero((a["family"] == LINE) & (raw >= 0))
    ids = ids[stats[raw[ids], 2] >= 6.0]
    for start in range(0, len(ids), 12000):
        ii = ids[start : start + 12000]
        width = stats[raw[ii], 2]
        half = a["normal"][ii] * width[:, None] * 0.5
        uv = a["uv"][ii, None] + half[:, None] * np.linspace(-1.0, 1.0, 5)[None, :, None]
        xy, _ = on_ice(f.core, c, np.repeat(a["frame"][ii], 5), uv.reshape(-1, 2),
                       plane=getattr(f, "marking_plane", None))
        xy = xy.reshape(-1, 5, 2)
        normal = axes[a["path"][ii]]
        for name, centre, radii in houses:
            count, ratio, conflict = stripe_conflict(xy, normal, centre, radii)
            h = central_chord(xy, centre, radii, ratio) if central_only else count >= 4
            if h.any():
                yield name, ii[h], count[h], width[h], ratio[h], conflict[h]


def ambiguous_lines(f, c, a, stats, arms, offsets):
    marked = np.zeros(len(a["frame"]), bool)
    for _, ii, _, _, _, conflict in line_chords(f, c, a, stats):
        marked[ii[conflict]] = True
    for h, row in enumerate(np.flatnonzero(a["family"] == 7)):
        marked[row] = np.any(marked[arms[offsets[2 * h] : offsets[2 * h + 2]]])
    return marked


def patch_lines(w, k, cam, a, arms, offsets):
    """Identify competing ice artwork in rink coordinates before joint refinement."""
    from .ptz_inputs import read, digest, require
    from .ptz_geometry import field

    file = w["job"].parent / "ptz_ice_patches.json"
    if not file.is_file():
        return None
    spec = read(file)
    require(spec.get("schema") == "rinkspace.ptz-ice-patches/1", "ice patch schema")
    if spec["field_sha256"] != w["field"] or w["shots"][k]["mount"] not in spec["mounts"]:
        return None
    # This is the optical plane used to measure the footprint, independent
    # of the depth under test in the subsequent fit.
    f = field(dict(w, marking_depth_mm=spec["marking_depth_mm"]))
    marked = np.zeros(len(a["frame"]), bool)
    labels = np.array([p["label"] for p in f.paths.values()])
    for patch in spec["patches"]:
        lo, hi = (np.array(patch[key], float) for key in ("xy_min_m", "xy_max_m"))
        match = np.flatnonzero(labels == patch["line"])
        require(len(match) == 1 and lo.shape == hi.shape == (2,) and (hi > lo).all(), "ice patch")
        ids = np.flatnonzero((a["family"] == LINE) & (a["profile_index"] >= 0) & (a["path"] == match[0]))
        if not len(ids):
            continue
        xy, _ = on_ice(f.core, cam, a["frame"][ids], a["uv"][ids], plane=f.marking_plane)
        xy *= w["metres"]
        marked[ids[((xy >= lo) & (xy <= hi)).all(1)]] = True
    for h, row in enumerate(np.flatnonzero(a["family"] == 7)):
        marked[row] = np.any(marked[arms[offsets[2*h]:offsets[2*h+2]]])
    return marked, digest(file)


def coincident_lines(a, old, path):
    """An archived observation must sample the very same stripe in the same exposure."""
    from scipy.spatial import cKDTree

    flag = np.zeros(len(old["frame"]), bool)
    mask = (a["ring_ambiguous"] | a.get("patch_ambiguous", False)) & (a["family"] == LINE)
    if mask.any():

        def place(packet, paths, use):
            return np.c_[packet["frame"][use] * 20.0, paths[use] * 20.0, packet["uv"][use]]

        tree = cKDTree(place(a, a["path"], mask))
        use = np.flatnonzero(~old["fixed"] & np.isin(path, a["path"][mask]))
        flag[use] = tree.query(place(old, path, use), distance_upper_bound=3.0)[0] < 3.0
    return flag


def dark_stripes(y):
    """Estimate both flanks of a narrow, dark band against a sloping ice background."""
    # Each side is allowed its own brightness. A ramp or single step cannot win.
    import cv2

    smooth = cv2.GaussianBlur(y.astype('f'), (5, 1), 0.88)
    i = np.arange(len(y))
    x = np.arange(7, y.shape[1] - 7)
    l = smooth[:, x - 6] * 0.5 + smooth[:, x - 5] * 0.5
    r = smooth[:, x + 6] * 0.5 + smooth[:, x + 5] * 0.5
    contrast = np.minimum(l, r) - smooth[:, x]
    k = np.argmax(contrast, axis=1)
    j = x[k]
    amp = contrast[i, k]
    rival = np.max(np.where(abs(x[None, :] - j[:, None]) > 5, contrast, 0.0), axis=1)
    edges = []
    for direction, shoulder in ((-1, l), (1, r)):
        limit = 0.5 * (smooth[i, j] + shoulder[i, k])
        g = j[:, None] + direction * np.arange(1, 7)
        above = smooth[i[:, None], g] >= limit[:, None]
        a = g[i, np.argmax(above, axis=1)]
        u = smooth[i, a - direction]
        t = np.clip((limit - u) / np.maximum(0.001, smooth[i, a] - u), 0.0, 1.0)
        edges.append(a + direction * (t - 1.0))
    centre = (edges[0] + edges[1]) * 0.5 - y.shape[1] // 2
    width = edges[1] - edges[0]
    # Reject one-sided shadows and multiply peaked reflections.
    ok = (
        (amp >= 1.6)
        & (rival < 0.65 * amp)
        & (smooth[i, j] > 120.0)
        & (width >= 2.0)
        & (width <= 9.0)
        & (np.maximum(l[i, k], r[i, k]) - smooth[i, j] < 3.0 * amp)
        & (k > 0)
        & (k < len(x) - 1)
    )
    return centre, width, amp, ok


def grazing_candidates(w, k, f, c):
    """Probe transverse colour bands where compression can erase their chroma.

    Columns are frame, original profile, u, v, nx, ny, m/px, path, offset,
    width, contrast, two half-strip offsets, chroma, clear, accepted.
    """
    from .ptz_inputs import frames
    from .ptz_observations import occluders
    from .ptz_profiles import footprint
    import cv2

    root = w["out"]
    with np.load(root / (k + "_source.npz")) as z:
        sites, paths, station = z["site"], z["site_path"], z["site_station"]
        frame = z["frame"]
    pose = c.pose(f.core, c.time)
    boxes, _ = occluders(w, c.pts)
    sign = np.array(
        [
            {"red": 1, "blue": -1}.get(w["spec"]["wide_lines"].get(p["label"]), 0) if p["kind"] == 0 else 0
            for p in f.paths.values()
        ]
    )
    records = []
    for pid in np.flatnonzero(sign):
        ix = np.flatnonzero(paths[sites] == pid)
        if not len(ix):
            continue
        xyz, vel = f.at(f.keys[pid], station[sites[ix]])
        t = frame[ix]
        pr = c.project(f.core, t, xyz, jac=True)
        axis = np.einsum("nij,nj->ni", pr["jacobian_xyz"], vel)
        axis /= np.maximum(1.0e-12, np.linalg.norm(axis, axis=1)[:, None])
        normal = axis[:, ::-1] * [-1, 1]
        normal[normal[:, 1] < 0] *= -1
        # Inverse metres per pixel across the mark, not the length of an oblique ray.
        grad = np.einsum("ni,nij->nj", normal, pr["jacobian_xyz"][:, :, :2])
        scale = w["metres"] / np.maximum(np.linalg.norm(grad, axis=1), 1.0e-9)
        base = pr["uv"]
        depth = np.linalg.norm(xyz - pose["centre"][t], axis=1) * w["metres"]
        use = (
            (pr["status"] == 0)
            & (scale >= 0.055)
            & (scale <= 0.35)
            & (normal[:, 1] > 0.92)
            & (depth >= w["short_side"]["min_depth_m"])
            & (base > 35).all(1)
            & (base < [1885, 1045]).all(1)
        )
        # Independent strips, with at most one probe in each 40-pixel column.
        ii = np.flatnonzero(use)
        _, ids = np.unique(t[ii] * 100 + (base[ii, 0] // 40).astype(int), return_index=True)
        ix0 = ii[ids]
        records.append(np.c_[t[ix0], ix[ix0], base[ix0], normal[ix0], scale[ix0], np.full(len(ix0), pid)])
    if not records:
        return np.empty((0, 16))
    raw = np.vstack(records)
    raw = raw[np.argsort(raw[:, 0], kind="stable")]
    span = np.searchsorted(raw[:, 0], np.arange(len(c.pts) + 1))
    result = []
    for i, planes, _ in frames(w, c.pts):
        block = raw[span[i] : span[i + 1]]
        if not len(block):
            continue
        base, n = block[:, 2:4], block[:, 4:6]
        valid = ~footprint(base, np.array([25.0, 25.0]), w["hud"] + boxes[i])
        tang = n[:, ::-1] * [1.0, -1.0]
        grid = (
            (
                base[:, None, None]
                + n[:, None, None] * np.arange(-17, 18)[None, None, :, None]
                + tang[:, None, None] * np.arange(-16, 17, 2)[None, :, None, None]
            )
            .reshape(-1, 35, 2)
            .astype('f')
        )
        y = cv2.remap(planes[0], grid, None, cv2.INTER_LINEAR).astype('f').reshape(-1, 17, 35)
        shift, width, amp, good = dark_stripes(y.mean(1))
        a, _, _, sa = dark_stripes(y[:, :8].mean(1))
        b, _, _, sb = dark_stripes(y[:, 9:].mean(1))
        grid = (grid - 0.5) * 0.5
        u, v = [
            cv2.remap(p, grid, None, cv2.INTER_LINEAR).astype('f').reshape(-1, 17, 35).mean(1) for p in planes[1:]
        ]
        chroma = (v - u) * sign[block[:, 7].astype(int), None]
        jj = np.clip(np.rint(shift).astype(int) + 17, 6, 28)

        def avg(delta):
            return np.take_along_axis(chroma, jj[:, None] + np.array(delta), axis=1).mean(1)

        hue = avg([-1, 0, 1]) - 0.5 * (avg([-6, -5]) + avg([5, 6]))
        ok = (
            good
            & (a - b <= 2.0)
            & (b - a <= 2.0)
            & (sa | sb)
            & valid
            & (hue >= -0.65)
            & (width * block[:, 6] <= 0.95)
        )
        result.append(np.c_[block, shift, width, amp, a, b, hue, valid, ok])
    return np.vstack(result) if result else np.empty((0, 16))


def agreed_stripes(raw):
    """Require spatial agreement within one frame and one physical stripe."""
    support = np.zeros(len(raw), bool)
    keep = np.flatnonzero(raw[:, 15] == 1)
    if not len(keep):
        return support
    key = raw[keep, 0] * (1 + raw[:, 7].max()) + raw[keep, 7]
    order = np.argsort(key)
    for ids in np.split(keep[order], np.flatnonzero(np.diff(key[order])) + 1):
        if len(ids) < 5:
            continue
        x, shift, width = raw[ids, 2], raw[ids, 8], raw[ids, 9]
        close = (
            (abs(x[:, None] - x) <= 360.0)
            & (abs(shift[:, None] - shift) <= 1.6)
            & (abs(width[:, None] - width) < 2.5)
        )
        span = np.max(np.where(close, x, -np.inf), 1) - np.min(np.where(close, x, np.inf), 1)
        support[ids] = (close.sum(1) >= 5) & (span >= 150.0)
    return support


def grazing_budget(frame, pid, strength, n_paths):
    """Limit correlated strips to roughly one physical ice feature per frame."""
    mass = np.clip(strength / 4.0, 0.4, 1.0)
    key = frame.astype(np.int64) * n_paths + pid
    mass *= np.minimum(1.0, 9.6 / np.maximum(1.0, np.bincount(key, mass)[key]))
    mass *= np.minimum(1.0, 12.8 / np.maximum(1.0, np.bincount(frame, mass)[frame]))
    return mass


def add_grazing(w, k, f, cam, a):
    """Recover weak, spatially coherent lines with wide native strips.

    The additional rows have their own source records. Do not count an
    existing direct measurement of the same strip twice.
    """
    from .ptz_inputs import digest, require
    from ..session.ptz_experiment import save_arrays
    from scipy.spatial import cKDTree

    root = w["out"]
    raw = grazing_candidates(w, k, f, cam)
    valid = agreed_stripes(raw)
    ii = np.flatnonzero(a["family"] == LINE)
    if len(ii) and valid.any():
        tree = cKDTree(np.c_[a["frame"][ii] * 50.0, a["path"][ii] * 50.0, a["uv"][ii]])
        query = np.c_[raw[:, 0] * 50.0, raw[:, 7] * 50.0, raw[:, 2:4] + raw[:, 4:6] * raw[:, 8:9]]
        valid &= tree.query(query, distance_upper_bound=18.0)[0] >= 18.0
    index = np.flatnonzero(valid)
    profile = raw[index, 1].astype(int)
    with np.load(root / (k + "_source.npz")) as z:
        sites = z["site"][profile]
        station = z["site_station"][sites]
        frame, pid = z["frame"][profile], z["site_path"][sites]
    require(np.array_equal(frame, raw[index, 0]) and np.array_equal(pid, raw[index, 7]), "stripe binding")
    normal = raw[index, 4:6]
    uv = raw[index, 2:4] + normal * raw[index, 8:9]
    # Cap the entire set on one stripe, and limit the contribution of a
    # barely visible band. All supported readings have strictly positive weight.
    mass = grazing_budget(frame, pid, raw[index, 10], len(f.keys))
    file = root / (k + "_grazing.npz")
    save_arrays(
        file,
        raw=raw,
        selected=index,
        pts=cam.pts,
        uv=uv,
        frame=frame,
        path=pid,
        station=station,
        weight=np.sqrt(mass),
        profiles_sha256=a["profiles_sha256"],
        source_sha256=w["source_sha256"],
        camera_sha256=digest(root / "refined" / (k + ".npz")),
    )
    a["grazing_sha256"] = digest(file)
    # Vertical panel boundaries constrain the lateral component that the
    # shallow horizontal strips cannot see. Exclude motifs and side anchors.
    origin = a["profile_index"]
    panel = (a["family"] == 5) & (origin <= -1_000_000) & (origin > -GRAZING_BASE) & (abs(a["normal"][:, 0]) > 0.9)
    a["weight"][panel] *= np.sqrt(2.0)
    n = len(index)
    zero = np.zeros(n, bool)
    groups = np.unique([p["label"] for p in f.paths.values()], return_inverse=True)[1]
    # Reserve a range separate from inferred corners, panels and print motifs.
    require(len(raw) < PROFILE_RANGE, "grazing index range")
    more = dict(
        uv=uv,
        frame=frame,
        path=pid,
        station=station,
        family=np.full(n, LINE),
        normal=normal,
        weight=np.sqrt(mass),
        keep=~zero,
        group=groups[pid],
        fixed=zero,
        depth_bin=np.full(n, 2),
        trim_inferred=zero,
        ring_ambiguous=zero,
        pts=cam.pts[frame],
        crossing=np.full(n, -1),
        parent=np.full(n, -1),
        radius=np.full(n, np.inf),
        profile_index=-GRAZING_BASE - index,
    )
    for key, values in more.items():
        a[key] = np.concatenate([a[key], values])
    a["row"] = np.arange(len(a["frame"]))
    print(k, "grazing stripes", n, "on", len(np.unique(frame)), "exposures", flush=True)


def select_columns(q, a):
    """Do not count covered ice or put two names on one physical edge."""
    from scipy.spatial import cKDTree
    from . import ptz_grazing as gr

    r = gr.readings(q)
    if r is None:
        return None, np.zeros(0, np.int8)
    t, ref = r["frame"], r["index"]
    side = (r["branch"] == 2).astype(int)
    r["slope"] = q["slope"][ref, side]
    r["selected"] = ref*2 + side
    # 0 admitted, 1 non-unique identity, 2 already represented, 3 short support.
    why = np.zeros(len(t), np.int8)
    edges = q["edges"][ref].copy()
    ring = r["branch"] > 0
    edges[ring] = r["y"][ring, None]
    # Reject a common shoulder even if the two fitted centres are distinct.
    coord = np.c_[np.repeat(32*t, 2), np.repeat(r["x"], 2), edges.ravel()]
    pairs = cKDTree(coord).query_pairs(3., output_type="ndarray")//2
    clash = pairs[r["pid"][pairs[:, 0]] != r["pid"][pairs[:, 1]]]
    why[clash.ravel()] = 1
    old = np.isin(a["family"], [0, 1, 2, 6])
    if old.any():
        tree = cKDTree(np.c_[32*a["frame"][old], a["uv"][old]])
        d = tree.query(np.c_[32*t, r["x"], r["y"]], distance_upper_bound=24.)[0]
        why[(why == 0) & (d < 24.)] = 2
    for pid in np.unique(r["pid"]):
        use = r["pid"] == pid
        coverage = np.bincount(t[use & (why != 1)], minlength=len(q["pts"]))
        # Two arc edges come from one column. Avoid borrowing across a gap.
        ids = np.flatnonzero(coverage >= (5 if pid < int(q["stripes"]) else 6))
        enough = np.zeros(len(coverage), bool)
        for segment in np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1):
            if len(segment) >= 5:
                enough[segment] = True
        why[use & ~enough[t] & (why == 0)] = 3
    return r, why


def stripe_pairs(r, decision, n):
    """Same exposure, same x, two independently read band centres.

    Already represented centres can support a contrast, never an extra
    absolute point. Reject shared edges and short or narrowly clustered runs.
    """
    from .ptz_inputs import require
    valid = (r["branch"] == 0) & np.isin(decision, [0, 2])
    key = r["frame"].astype(np.int64)*1920 + r["x"]
    left, right = [np.flatnonzero(valid & (r["pid"] == i)) for i in range(2)]
    for ids in (left, right):
        require(len(np.unique(key[ids])) == len(ids), "duplicate stripe column")
    _, a, b = np.intersect1d(key[left], key[right], return_indices=True)
    pairs = np.column_stack((left[a], right[b]))
    pairs = pairs[abs(np.diff(r["y"][pairs], axis=1)[:, 0]) >= 100.]
    t, x = r["frame"][pairs[:, 0]], r["x"][pairs[:, 0]]
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, t, x)
    np.maximum.at(hi, t, x)
    frames = np.flatnonzero((np.bincount(t, minlength=n) >= 5) & (hi-lo >= 240.))
    keep = np.zeros(n, bool)
    for part in np.split(frames, np.flatnonzero(np.diff(frames) != 1)+1):
        if len(part) >= 5:
            keep[part] = True
    return pairs[keep[t]]


class StripeSeparation:
    """One bounded information budget per exposure for a relative depth constraint."""

    @classmethod
    def from_scan(cls, f, q):
        from .ptz_grazing import readings
        if int(q.get("stripes", 0)) != 2:
            return None
        r = readings(q)
        if r is None:
            return None
        ix = stripe_pairs(r, q["decision"], len(q["pts"]))
        if not len(ix):
            return None
        obj = cls()
        obj.f = f
        obj.frame = r["frame"][ix[:, 0]]
        obj.x = r["x"][ix[:, 0]]
        obj.span = r["y"][ix[:, 0]] - r["y"][ix[:, 1]]
        obj.station = r["station"][ix]
        lookup = {v["label"]:key for key,v in f.paths.items()}
        obj.keys = [lookup[label] for label in q["labels"][:2]]
        obj.weight = 1.35/np.sqrt(np.bincount(obj.frame)[obj.frame])
        return obj

    def project(self, c):
        from .ptz_grazing import at_x
        from ..session.ptz_bundle import InvalidProjection
        pair = [at_x(self.f, c, key, self.frame, self.x, self.station[:, j])
                for j, key in enumerate(self.keys)]
        if not all(v[3].all() for v in pair):
            raise InvalidProjection("lost stripe at measured column")
        return pair

    def residual(self, c):
        first, second = self.project(c)
        return (first[1]-second[1]-self.span)*self.weight

    def linearize(self, b, c, state, ng):
        from ..session.ptz_shift import local_jacobian
        from .ptz_inputs import require
        require(len(state) == ng == len(b.units), "stripe camera chart")
        pair = self.project(c)
        xyz = np.vstack([self.f.at(key, p[0])[0] for key,p in zip(self.keys, pair)])
        frames = np.tile(self.frame, 2)
        slopes = np.concatenate([p[2] for p in pair])
        x = np.tile(self.x, 2)

        def error(cam):
            # Implicit derivative of y at *fixed* measured x. The two
            # exposures of a rolling sensor row have distinct spline times.
            p = cam.project(self.f.core, frames, xyz)
            require(not p["status"].any(), "stripe derivative")
            y = p["uv"][:, 1] - slopes*(p["uv"][:, 0]-x)
            first, second = np.split(y, 2)
            return (first-second-self.span)*self.weight

        return local_jacobian(b, c, state, self.frame, error, include_readout=True)


def column_mass(frame, path, strength, n_paths, blue_support):
    """Without an independent blue edge, limit all new columns to one point's mass."""
    mass = grazing_budget(frame, path, strength, n_paths)
    total = np.bincount(frame, mass)[frame]
    return mass / np.where(blue_support[frame] >= 3, 1., np.maximum(1., total))


def add_columns(w, k, f, cam, a):
    """Add native band and opposite-arc observations using a bounded information budget."""
    from . import ptz_visual_check as visual
    from .ptz_inputs import digest, require
    from .ptz_quality import family

    cfg = visual.policy(w)
    if cfg is None or w["shots"][k]["mount"] not in cfg["mounts"]:
        return
    # Columns alone enter this solve. The closed camera gets an independent
    # full contour and extremity pass, even if this packet has no ice rows.
    q, rails = visual.source_scan(w, k, f, cam, cfg, houses=())
    r, why = select_columns(q, a)
    root = w["out"]
    path = root/(k+"_columns.npz")
    visual.save_scan(path, q, rails, source_sha256=w["source_sha256"], field_sha256=w["field"],
                     policy_sha256=cfg["sha256"], profiles_sha256=a["profiles_sha256"],
                     camera_sha256=digest(root/"refined"/(k+".npz")), mask_sha256=digest(w["mask"]),
                     decision=why)
    a["columns_sha256"] = digest(path)
    if r is None or not (why == 0).any():
        print(k, "no additional independent columns", flush=True)
        return
    rows = {key:v[why == 0] for key, v in r.items()}
    index, t = rows["index"], rows["frame"]
    require(2*len(q["flags"]) < PROFILE_RANGE, "column profile range")
    lookup = {v["label"]:j for j,v in enumerate(f.paths.values())}
    path_ids = np.array([lookup[label] for label in q["labels"]])[rows["pid"]]
    labels = [p["label"] for p in f.paths.values()]
    groups = np.unique(labels, return_inverse=True)[1]
    kinds = np.array([family(w["materials"], label, "ice") for label in q["labels"]])
    slopes = rows["slope"]
    normal = np.c_[-slopes, np.ones(len(t))]/np.hypot(slopes, 1.)[:, None]
    blue = visual.rails_by_frame(rails, len(cam.pts))["top_count"]
    mass = column_mass(t, path_ids, q["contrast"][index].min(1), len(f.keys), blue)
    off = np.zeros(len(t), bool)
    more = dict(frame=t, path=path_ids, station=rows["station"], uv=np.c_[rows["x"], rows["y"]],
                family=kinds[rows["pid"]], normal=normal, weight=np.sqrt(mass), keep=~off,
                group=groups[path_ids], fixed=off, ring_ambiguous=off, pts=cam.pts[t],
                crossing=np.full(len(t), -1), parent=np.full(len(t), -1),
                radius=np.where(rows["branch"] == 0, np.inf, .025),
                profile_index=-COLUMN_BASE-rows["selected"])
    if "depth_bin" in a:
        more.update(depth_bin=np.full(len(t), 2), trim_inferred=off)
    for key, val in more.items():
        a[key] = np.concatenate((a[key], val))
    a["row"] = np.arange(len(a["frame"]))
    print(k, "new source columns", len(t), "on", len(np.unique(t)), "exposures", flush=True)


def check_columns(w, k, f, a):
    from .ptz_inputs import digest, require
    from .ptz_replay import arrays
    from .ptz_visual_check import policy, rails_by_frame

    take = (a["profile_index"] <= -COLUMN_BASE) & (a["profile_index"] > -COLUMN_BASE-PROFILE_RANGE)
    if "columns_sha256" not in a:
        require(not take.any(), "missing source columns")
        return take
    file = w["out"]/(k+"_columns.npz")
    require(digest(file) == str(a["columns_sha256"]), "changed source columns")
    q = arrays(file)
    shot = w["shots"][k]
    require(str(q["policy_sha256"]) == policy(w)["sha256"] and str(q["mask_sha256"]) == digest(w["mask"])
            and str(q["camera_sha256"]) == digest(w["out"]/"refined"/(k+".npz"))
            and str(q["profiles_sha256"]) == str(a["profiles_sha256"]) and str(q["field_sha256"]) == w["field"]
            and str(q["source_sha256"]) == w["source_sha256"] and np.array_equal(q["pts"], shot["pts"][shot["live"]]),
            "source column binding")
    supp = (a["profile_index"] <= -SUPPLEMENT_BASE) & (a["profile_index"] > -SUPPLEMENT_BASE - PROFILE_RANGE)
    r, why = select_columns(q, {key:a[key][~take & ~supp] for key in ("uv", "family", "frame")})
    use = why == 0
    require(np.array_equal(why, q["decision"]) and take.sum() == use.sum(), "source column admission")
    if r is not None:
        labels = np.asarray([p["label"] for p in f.paths.values()])
        rails = {key[5:]:v for key,v in q.items() if key.startswith("rail_")}
        support = rails_by_frame(rails, len(q["pts"]))["top_count"]
        mass = column_mass(r["frame"][use], a["path"][take], q["contrast"][r["index"][use]].min(1),
                           len(f.keys), support)
        slopes = r["slope"][use]
        normal = np.c_[-slopes, np.ones(len(slopes))]/np.hypot(slopes, 1.)[:, None]
        require(np.array_equal(a["profile_index"][take], -COLUMN_BASE-r["selected"][use])
                and np.array_equal(a["normal"][take], normal)
                and np.array_equal(a["weight"][take], np.sqrt(mass))
                and np.array_equal(a["radius"][take], np.where(r["branch"][use] == 0, np.inf, .025))
                and np.array_equal(a["uv"][take], np.c_[r["x"], r["y"]][use])
                and np.array_equal(a["station"][take], r["station"][use])
                and np.array_equal(a["frame"][take], r["frame"][use])
                and np.array_equal(labels[a["path"][take]], q["labels"][r["pid"][use]]),
                "changed source column rows")
    return take


def extra_rows(w, k, a, name):
    from .ptz_inputs import digest, require

    root = w["out"]
    base = {"grazing": GRAZING_BASE, "flanks": FLANK_BASE}[name]
    take = (a["profile_index"] <= -base) & (a["profile_index"] > -base - PROFILE_RANGE)
    if name + "_sha256" not in a:
        require(not take.any(), "missing " + name + " profiles")
        return take
    file = root / (k + "_" + name + ".npz")
    require(digest(file) == str(a[name + "_sha256"]), "changed " + name + " profiles")
    with np.load(file) as z:
        if name == "flanks":
            require(
                str(z["policy_sha256"]) == digest(w["job"].parent / "ptz_identity.json")
                and np.array_equal(a["normal"][take], z["normal"]),
                "flank policy or side changed",
            )
        else:
            require(np.array_equal(a["normal"][take], z["raw"][z["selected"], 4:6]), "stripe direction")
        require(
            str(z["profiles_sha256"]) == str(a["profiles_sha256"])
            and str(z["camera_sha256"]) == digest(root / "refined" / (k + ".npz"))
            and str(z["source_sha256"]) == w["source_sha256"]
            and np.array_equal(z["pts"][z["frame"]], a["pts"][take])
            and np.array_equal(-a["profile_index"][take] - base, z["selected"])
            and all(np.array_equal(a[h][take], z[h]) for h in ("uv", "frame", "path", "station", "weight")),
            name + " evidence changed",
        )
    return take


def extremities(f, c, key):
    """Find horizontal extrema of the projected 3-D ring, with native row times."""
    station = np.arange(128) / 128.0
    xyz = f.exact(key, station)
    pieces = []
    for start in range(0, len(c.pts), 256):
        ix = np.arange(start, min(start + 256, len(c.pts)))
        v = c.project(f.core, np.repeat(ix, len(station)), np.tile(xyz, (len(ix), 1)))
        xy = v["uv"].reshape(len(ix), -1, 2)
        ok = (v["status"].reshape(len(ix), -1) == 0).all(1)
        x = xy[:, :, 0]
        y = xy[:, :, 1]
        j = np.stack([np.argmin(x, axis=1), np.argmax(x, axis=1)], axis=1)
        ii = np.arange(len(ix))[:, None]
        l, r, u = x[ii, (j - 1) % 128], x[ii, (j + 1) % 128], x[ii, j]
        den = 2.0 * (l + r - 2.0 * u)
        dn = np.divide(l - r, den, out=np.zeros_like(l), where=abs(den) > 1.0e-7)
        s = ((j + np.clip(dn, -0.5, 0.5)) / 128).ravel() % 1.0
        loc = c.project(f.core, np.repeat(ix, 2), f.exact(key, s))
        width = u[:, 1] - u[:, 0]
        tilt = (y[ii, j][:, 1] - y[ii, j][:, 0]) / np.maximum(1.0, width)
        height = np.ptp(y - tilt[:, None] * x, axis=1)
        pieces.append(
            np.c_[
                np.repeat(ix, 2),
                np.tile([-1, 1], len(ix)),
                s,
                loc["uv"],
                np.repeat(width, 2),
                np.repeat(height, 2),
                np.repeat(ok, 2) & (loc["status"] == 0),
            ]
        )
    return np.vstack(pieces)


def flank_read(planes, x, y, side, width, height):
    """Read the outermost supported half-contrast along the horizontal flank."""
    reach = int(np.clip(0.27 * width, 44.0, 128.0))
    h = int(np.clip(0.4 * height, 7, 23))
    x0, y0 = int(round(x)), int(round(y))
    import cv2

    # Always traverse the pink fill from the inside towards white.
    patch = planes[0][y0 - h - 1 : y0 + h + 2, x0 - reach : x0 + reach + 1][:, ::side]
    v = cv2.GaussianBlur(patch.astype("f"), (9, 3), 1.5, sigmaY=1.0)[1:-1]
    # Flat shoulders local to the visible side, robust to the inner white disc.
    a, b = int(0.14 * reach), int(0.48 * reach)
    lo = np.percentile(v[:, a:reach], 12, axis=1)
    hi = np.percentile(v[:, reach:-a], 88, axis=1)
    amp = hi - lo
    norm = (v - lo[:, None]) / np.maximum(1.0, amp[:, None])

    def crossing(level):
        above = norm >= level
        j = np.where((~above[:, :-1]) & above[:, 1:], np.arange(1, v.shape[1]), 0)
        i = np.arange(len(v))
        ix = j.max(1).clip(1)
        prev = norm[i, ix - 1]
        return ix - 1 + np.clip((level - prev) / np.maximum(1.0e-5, norm[i, ix] - prev), 0, 1) - reach

    d = crossing(0.5)
    # Compare luma on both sides near the transition itself.
    probe = np.rint(d).astype(int) + reach
    left = np.maximum(probe - b, 0)
    right = np.minimum(probe + b, 2 * reach)
    row = np.arange(len(d))
    den = v[row, right] - v[row, left]
    rev = np.max((np.maximum.accumulate(norm, 1) - norm)[:, a:-a], axis=1)
    keep = (abs(d) < 0.74 * reach) & (lo > 105.0) & (amp >= 7.0) & (den > 0.55 * amp) & (rev < 0.43) & (amp < 90.0)
    if keep.sum() < 5:
        return None
    peak = np.max(np.where(keep, d, -np.inf))
    cand = np.flatnonzero(keep & (d >= peak - max(4.0, 0.016 * width)))
    if len(cand) < 3:
        return None
    mid = int(round(np.median(cand)))
    if mid < 2 or mid > len(d) - 3:
        return None
    near = keep & (abs(row - mid) <= 2)
    if near.sum() < 3 or np.ptp(d[near]) > max(9.0, 0.03 * width):
        return None
    pos = np.median(d[near])
    # The flank should recede above and below its tip, never at the image border.
    back = [keep & (sign * (row - mid) >= 3) for sign in (-1, 1)]
    if any(not mask.any() or np.min(d[mask]) > pos - 1.0 for mask in back):
        return None
    return x0 + side * pos, y0 + mid - h, np.median(amp[near]), np.ptp(d[near]), keep.sum()


def find_flanks(w, f, c, only):
    """Frame, sign, station, u, v, width, height, path, mask half-sizes, status,
    x, y, contrast, scatter, row count. 0 HUD, 1 failed, 2 clear, 3 person box.
    """
    from .ptz_inputs import frames
    from .ptz_observations import occluders
    from .ptz_profiles import footprint

    cases = []
    for name, _, _ in rings(f):
        if name not in only:
            continue
        key = next(h for h in f.keys if f.paths[h]["label"] == name + ":inner")
        a = extremities(f, c, key)
        x, y, width, height = a[:, 3:7].T
        rx = np.clip(0.27 * width, 44.0, 128.0) + 2
        ry = np.clip(0.4 * height, 7.0, 23.0) + 3
        ok = (
            (a[:, -1] > 0)
            & (width >= 170.0)
            & (height >= 16.0)
            & (x >= rx)
            & (x < 1920 - rx)
            & (y >= ry)
            & (y < 1080 - ry)
        )
        if ok.any():
            cases.append(np.c_[a[ok, :7], np.full(ok.sum(), f.ids[key]), rx[ok], ry[ok]])
    if not cases:
        return np.empty((0, 16))
    a = np.vstack(cases)
    a = a[np.argsort(a[:, 0], kind="stable")]
    boxes, _ = occluders(w, c.pts)
    bounds = np.searchsorted(a[:, 0], np.arange(len(c.pts) + 1))
    result = np.full((len(a), 6), np.nan)
    result[:, 0] = 0
    for i, planes, _ in frames(w, c.pts):
        lo, hi = bounds[i : i + 2]
        if lo == hi:
            continue
        group = a[lo:hi]
        valid = ~footprint(group[:, 3:5], group[:, 8:10], w["hud"])
        for j in lo + np.flatnonzero(valid):
            q = a[j]
            r = flank_read(planes, q[3], q[4], int(q[1]), q[5], q[6])
            result[j, 0] = 1
            if r is not None:
                # A coarse person rectangle can overlap the search window
                # while both actual shoulders lie on clear ice.
                shoulder = np.array([0.48 * q[8], 4.0])
                blocked = footprint(np.array([r[:2]]), shoulder, boxes[i])[0]
                result[j] = [3 if blocked else 2, *r]
    return np.c_[a, result]


def flank_support(a, seconds):
    """Reject isolated edges. Neighbours confirm the same side, with no propagated coordinates."""
    use = np.zeros(len(a), bool)
    ids = np.flatnonzero(a[:, 10] >= 2)
    offset = a[ids, 11] - a[ids, 3]
    stamps = seconds[a[ids, 0].astype(int)]
    for j, row in enumerate(ids):
        neighbours = (
            (a[ids, 7] == a[row, 7])
            & (a[ids, 1] == a[row, 1])
            & (abs(stamps - stamps[j]) <= 0.18)
            & (abs(offset - offset[j]) <= 9.0)
        )
        use[row] = neighbours.sum() >= 3 and np.sum(a[ids[neighbours], 10] == 2) >= 2
        if a[row, 10] == 3:
            # A reading in a person rectangle needs clear witnesses and a
            # simultaneous unmasked opposite side. Never fill a missing tip.
            opposite = (a[:, 0] == a[row, 0]) & (a[:, 7] == a[row, 7]) & (a[:, 1] == -a[row, 1]) & (a[:, 10] == 2)
            use[row] &= opposite.any() and a[row, 14] <= 5.0
    return use


def flank_weights(rows, *, verify_span=False):
    """The two ends must corroborate the diameter to receive paired precision."""
    _, group, counts = np.unique(rows[:, [0, 7]], axis=0, return_inverse=True, return_counts=True)
    paired = counts[group] == 2
    if verify_span:
        side = rows[:, 1]
        paired &= np.bincount(group, side)[group] == 0
        # A pan shifts both tips, but cancels from their separation.
        gap = np.bincount(group, (rows[:, 11]-rows[:, 3])*side)[group]
        paired &= abs(gap) <= np.maximum(6., .025*rows[:, 5])
    return np.where(paired, 12., 4.)


def append_flanks(f, cam, a, raw, *, verify_span=False):
    index = np.flatnonzero(flank_support(raw, cam.time))
    if not len(index):
        return index
    rows = raw[index]
    n = len(index)
    ids = rows[:, 0].astype(int)
    pid = rows[:, 7].astype(int)
    group = np.unique([p["label"] for p in f.paths.values()], return_inverse=True)[1][pid]
    # Do not slide onto the upper or lower arc, where the normal is vertical.
    # A fixed station and one normal observation do not fix the tangential coordinate.
    normal = np.c_[rows[:, 1], np.zeros(n)]
    zero = np.zeros(n, bool)
    more = dict(
        uv=rows[:, 11:13],
        frame=ids,
        path=pid,
        station=rows[:, 2],
        family=np.full(n, RISE),
        normal=normal,
        weight=flank_weights(rows, verify_span=verify_span),
        keep=~zero,
        group=group,
        fixed=zero,
        ring_ambiguous=zero,
        pts=cam.pts[ids],
        crossing=np.full(n, -1),
        parent=np.full(n, -1),
        radius=np.zeros(n),
        profile_index=-FLANK_BASE - index,
    )
    for key, values in more.items():
        a[key] = np.concatenate([a[key], values])
    a["row"] = np.arange(len(a["frame"]))
    return index


def add_flanks(w, k, f, cam, a, spec):
    from .ptz_inputs import digest, require
    from ..session.ptz_experiment import save_arrays

    root = w["out"]
    raw = find_flanks(w, f, cam, spec["houses"])
    require(len(raw) < PROFILE_RANGE and "depth_bin" not in a, "flank packet binding")
    index = append_flanks(f, cam, a, raw, verify_span=w.get("calibrate_head") and w.get("source_ice"))
    take = flank_mask(a)
    file = root / (k + "_flanks.npz")
    save_arrays(
        file,
        raw=raw,
        selected=index,
        pts=cam.pts,
        source_sha256=w["source_sha256"],
        profiles_sha256=a["profiles_sha256"],
        camera_sha256=digest(root / "refined" / (k + ".npz")),
        policy_sha256=digest(w["job"].parent / "ptz_identity.json"),
        **{key: a[key][take] for key in ("uv", "frame", "path", "station", "weight", "normal")},
    )
    a["flanks_sha256"] = digest(file)
    print(k, "ring flanks", len(index), "on", len(np.unique(a["frame"][take])), "exposures", flush=True)


def flank_mask(a):
    return (-a["profile_index"] >= FLANK_BASE) & (-a["profile_index"] < FLANK_BASE + PROFILE_RANGE)


def flank_records(w, k, f, cam, a):
    from ..session.ptz_factors import tips_xy

    if "flanks_sha256" not in a:
        return []
    with np.load(w["out"] / (k + "_flanks.npz")) as z:
        raw, selected = z["raw"], z["selected"]
    take = np.zeros(len(raw), bool)
    take[selected] = True
    idx = np.flatnonzero(raw[:, 10] >= 2)
    if not len(idx):
        return []
    frame, side, path = raw[idx][:, [0, 1, 7]].astype(int).T
    _, projected = tips_xy(f, cam, np.c_[frame, path, frame * 0, side])
    return [
        dict(
            shot=k,
            pts=cam.pts[i],
            label=f.paths[f.keys[pid]]["label"],
            side="left" if sign < 0 else "right",
            profile=row,
            used=int(take[row]),
            person_box=int(raw[row, 10] == 3),
            x=raw[row, 11],
            y=raw[row, 12],
            contrast=raw[row, 13],
            spread=raw[row, 14],
            projected_x=u,
            dx_px=raw[row, 11] - u,
        )
        for row, i, pid, sign, u in zip(idx, frame, path, side, projected)
    ]


def paired_flanks(records):
    """Separate lateral translation of an apparent ellipse from its apparent width."""
    from collections import defaultdict
    from .ptz_inputs import require

    groups = defaultdict(dict)
    for row in records:
        if row["used"]:
            sides = groups[row["shot"], row["pts"], row["label"]]
            require(row["side"] not in sides, "duplicate ring flank")
            sides[row["side"]] = row
    frames = defaultdict(list)
    for (shot, pts, label), sides in groups.items():
        if len(sides) != 2:
            continue
        left, right = sides["left"], sides["right"]
        a, b = left["dx_px"], right["dx_px"]
        frames[shot, pts].append(
            dict(
                shot=shot,
                pts=pts,
                label=label,
                left_x=left["x"],
                right_x=right["x"],
                left_dx=a,
                right_dx=b,
                centre_dx_px=(a + b) * 0.5,
                width_delta_px=b - a,
            )
        )
    result = []
    for pairs in frames.values():
        dx = [r["centre_dx_px"] for r in pairs]
        for pair in pairs:
            pair.update(
                simultaneous=len(dx),
                centre_span_px=np.ptp(dx) if len(dx) > 1 else None,
                opposite=int(min(dx) < 0.0 < max(dx)),
            )
            result.append(pair)
    return result
