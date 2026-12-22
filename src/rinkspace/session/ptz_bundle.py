"""Frozen-field bundle adjustment: independent cubic PTZ, one rig per installation."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from ..core.gpu import ResidentResidualProblem
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field, house_centers, raised_path, residuals
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_mounts import intersections
from ..review.ptz_compare import lines_intersect
from ..review.ptz_reconstruction import seed_camera
from .ptz_direction import loss
from .ptz_experiment import eliminate, save_arrays
from .ptz_factors import backend
from .ptz_resection import blocks, difference, flow_error, shot_flow, slow_sectors


def support_weights(frame, path, family, panel, group, fixed, *, bins=None, uv=None, normal=None,
                    trim_inferred=None):
    """Cap the information of repeated samples, not their actual count."""
    # Pool strokes in each print installation and repeated samples per line.
    _, idx, count = np.unique(frame*(group.max()+1)+group, return_inverse=True, return_counts=True)
    cap = np.where(family == 5, 20, 12)
    value = np.minimum(1., cap/count[idx])
    # Avoid a dense region dominating all other layers in the same exposure.
    layer = np.where(family == 5, 2, np.where(np.isin(family, [3, 4]), 1, 0))
    if bins is not None:
        from ..review.ptz_short_side import spread_mass
        if trim_inferred is not None:
            # The second edge depends on a measured venue width. Use less
            # precision than for a fully resolved colour transition.
            value[trim_inferred] *= .65
        value = spread_mass(value, layer, frame, idx, bins, uv, normal, fixed & (family == 5))
        value *= np.minimum(1., cap/np.maximum(np.bincount(idx, value)[idx], 1.))
    index = frame*3+layer
    value *= np.minimum(1., 30./np.maximum(np.bincount(index, value)[index], 1.))
    value[panel] *= .85
    value[fixed & (family != 5)] = 1.25
    return np.sqrt(value)


def measurements(w, f, k, c):
    from ..review.ptz_short_side import anchors, depth_bins, evidence, trim_selection
    side = evidence(w, k, c)
    file = w["out"]/(k+"_source.npz")
    with np.load(file) as z:
        require(str(z["field_sha256"]) == w["field"] and str(z["source_sha256"]) == w["source_sha256"]
                and np.array_equal(z["path_keys"], f.keys) and np.array_equal(z["clock"], c.pts)
                and str(z["mask_sha256"]) == digest(w["mask"])
                and str(z["seed_sha256"]) == digest(w["out"]/(k+"_seed.npz")), "profile binding")
        keep = z["flags"] == 0
        require(np.sum(z["counts"][:, 0]) == keep.sum(), "admission count")
        if side is not None:
            tested, good = trim_selection(side, w["short_side"])
            keep[side["rows"][tested]] = good[tested]
        # Keep the immutable pixel ledger intact. Filter before deriving associations or weights.
        keep &= ~house_centers(f)[z["site_path"][z["site"]]]
        rows = np.flatnonzero(keep)
        site = z["site"][keep]
        pid = z["site_path"][site]
        fam = z["site_family"][site]
        t = z["frame"][keep]
        stats = z["stats"][keep]
        normal = z["normal"][keep].astype(float)
        uv = z["base"][keep].astype(float)+normal*stats[:, :1]
        panel = z["site_panel"][site]
        station = z["site_station"][site]
        extent = 24./z["rate"][keep]
        # Keep the association local on curved print paths. Full lines and
        # circular arcs retain their own native finite/periodic parameterization.
        radius = np.where(fam == 5, np.minimum(.15, extent), np.inf)
        if side is not None:
            hits = np.searchsorted(rows, side["rows"][good])
            uv[hits] = side["xy"][good]
            uv[hits, 1] += side["trim"][good, 0]
    if w.get("verified"):
        from ..review.ptz_admission import verify
        data = verify(w, k, f, c, dict(frame=t, path=pid, family=fam, profile_index=rows,
                      uv=uv, normal=normal, station=station, radius=radius, panel=panel), stats)
        rows, t, pid, fam, station, panel, radius, uv, normal = (data[name] for name in
              ("profile_index", "frame", "path", "family", "station", "panel", "radius", "uv", "normal"))
    direct = np.ones(len(rows), bool)
    a = dict(frame=t, path=pid, uv=uv, keep=direct, current=direct, gate_row=~direct, fixed=~direct)
    derived, counts = intersections(f, c, a, np.zeros(len(t), np.int8))
    idx = np.array([r[0] for r in derived], np.int32)
    pair = np.array([r[1:3] for r in derived], int).reshape(-1, 2)
    points = np.array([r[3] for r in derived]).reshape(-1, 2)
    at = np.array([lines_intersect(*(f.paths[f.keys[j]]["parameters"] for j in p)) for p in pair], float)
    arms = [ids for r in derived for ids in r[5:]]
    prefix = k+("_checked" if w.get("verified") else "")
    save_arrays(w["out"]/(prefix+"_crossings.npz"), frame=idx, pts=c.pts[idx], paths=pair, uv=points,
                station=at, offsets=np.r_[0, np.cumsum(list(map(len, arms)), dtype=int)],
                rows=np.array([int(i) for group in arms for i in group], int),
                attempted=counts.get("possible", 0), source_sha256=w["source_sha256"])
    if side is not None:
        it, ip, st, measured, _ = anchors(side)
        require(len(idx) < 500000 and len(it) < 500000, "profile index range")
        t, pid = np.r_[t, it], np.r_[pid, ip]
        station, uv = np.r_[station, st], np.vstack([uv, measured])
        fam = np.r_[fam, np.full(len(it), 5)]
        normal = np.vstack([normal, np.zeros((len(it), 2))])
        radius = np.r_[radius, np.zeros(len(it))]
        panel = np.r_[panel, np.zeros(len(it), bool)]
    n = len(t)+len(idx)
    frame, path = np.r_[t, idx], np.r_[pid, pair[:, 0]]
    family = np.r_[fam, np.full(len(idx), 7)]
    fixed = np.arange(n) >= len(rows)
    labels = [p["label"] for p in f.paths.values()]
    group = np.unique(labels, return_inverse=True)[1][path]
    uv = np.vstack([uv, points])
    normal = np.vstack([normal, np.zeros((len(idx), 2))])
    station = np.r_[station, at]
    bins = inferred = None
    if side is not None:
        rows = np.r_[rows, -500000-np.arange(len(it))]
        bins = depth_bins(w, f, c, frame, path, station)
        inferred = np.r_[np.isin(rows, side["rows"][good]), np.zeros(len(idx), bool)]
    weight = support_weights(frame, path, family, np.r_[panel, np.zeros(len(idx), bool)], group, fixed,
                             bins=bins, uv=uv, normal=normal, trim_inferred=inferred)
    require((weight > 0.).all(), "zero weight")
    return dict(frame=frame, path=path, family=family, group=group, station=station,
                **({"trim_inferred":inferred} if inferred is not None else {}),
                uv=uv, normal=normal, fixed=fixed, radius=np.r_[radius, np.zeros(len(idx))],
                weight=weight, row=np.arange(n),
                keep=np.ones(n, bool), profile_index=np.r_[rows, -np.arange(1, len(idx)+1)],
                crossing=np.r_[np.full(len(t), -1), pair[:, 1]])


def packets(w, k):
    from ..review.ptz_short_side import policy
    f, c = field(w), seed_camera(w, k)
    a = measurements(w, f, k, c)
    prefix = k+("_checked" if w.get("verified") else "")
    if policy(w, k):
        a.update(side_sha256=digest(w["out"]/(k+"_side.npz")))
    save_arrays(w["out"]/(prefix+"_data.npz"), **a, pts=c.pts[a["frame"]], source_sha256=w["source_sha256"],
                field_sha256=w["field"], profiles_sha256=digest(w["out"]/(k+"_source.npz")))
    print(k, "admitted", len(a["frame"]), "crossings", sum(a["family"] == 7), flush=True)


# One column per physically shared correction. Units are chosen on the prior
# scale. The zoom law, Brown form and native readout direction stay unchanged.
CHART = np.array([2, 6, 7, 8, 13, 14, 15, 16, 17, 20, 21, 24, 25, 26])
SLOTS = np.array([15, 16, 17, 22, 23, 26, 27, 28, 31, 32, 35, 36, 37])
PARAMS = ("roll", "pivot_x", "pivot_y", "height", "pupil1", "pupil2", "cx", "cy",
          "eta", "k1", "k1_zoom", "p1", "p2", "readout")
HEAD_PARAMS = ("pan_e1", "pan_e2", "tilt_axis", "arm_x", "arm_y", "arm_z", "spacing",
               "cx_zoom", "cy_zoom", "k2", "k2_zoom", "wide_k1", "wide_k2", "wide_p1", "wide_p2")
HEAD_CHART = np.r_[CHART, 3, 4, 5, 9, 10, 11, 12, 18, 19, 22, 23, 27:31]
HEAD_SLOTS = np.r_[18:22, 29, 30, 33, 34, 39:43]


def scales(metres):
    return np.r_[.001, np.array([.025, .025, .012, .012, .008])/metres,
                 5., 5., .001, .018, .012, .001, .001, .0015]


def head_scales(metres):
    # A shared head may have sizeable mounting offsets. Keep the sensor
    # readout close to its reference even during fast pans.
    return np.r_[.003, np.array([.125, .135, .035, .065, .065])/metres,
                 10., 12., .003, .024, .022, .005, .004, .00008,
                 .020, .020, .031, np.array([.145, .04, .145, .065])/metres,
                 16., 26., .032, .03, .14, .3, .006, .008]


def lateral_scales(metres):
    """Keep the shared head closer to calibration for tangential ring views."""
    units = head_scales(metres)
    units[:13] = np.sqrt(units[:13]*scales(metres)[:13])
    units[14:] *= .4
    return units


def pan_basis(p):
    axis = np.eye(3)[int(abs(p[0]) >= .8)]
    e1 = axis-(axis@p)*p
    e1 /= np.linalg.norm(e1)
    return np.stack((e1, np.cross(p, e1)))


def mount(base, x):
    rig = base.copy()
    rot = Rotation.from_rotvec([0., 0., x[0]]).as_matrix()
    rig[:9] = (rot@rig[:9].reshape(3, 3)).ravel()
    # Project the old tilt axis to the updated orthogonal complement, matching
    # the native local camera chart.
    if len(x) > len(PARAMS):
        require(len(x) == len(HEAD_CHART) and len(rig) == 43, "head chart")
        p = base[9:12]+x[14:16]@pan_basis(base[9:12])
        rig[9:12] = p/np.linalg.norm(p)
        rig[HEAD_SLOTS] += x[17:]
    pan = rig[:9].reshape(3, 3)@rig[9:12]
    tilt = rig[12:15]-pan*(rig[12:15]@pan)
    rig[12:15] = tilt/np.linalg.norm(tilt)
    if len(x) > len(PARAMS):
        rig[12:15] = Rotation.from_rotvec(pan*x[16]).apply(rig[12:15])
    rig[SLOTS] += x[1:len(PARAMS)]
    return rig


def camera_chart(seed, state, units, rig):
    """Pull the fixed installation chart into the current local GPU tangent."""
    table = np.zeros((31 if len(rig) == 43 else 27, len(units)))
    table[CHART if len(units) == len(CHART) else HEAD_CHART, np.arange(len(units))] = units
    if len(units) == len(CHART):
        return table
    axis = rig[:9].reshape(3, 3)@rig[9:12]
    tangent = np.cross(axis, rig[12:15])
    basis = pan_basis(rig[9:12])
    # R0 roll and pan affect the tangent plane on which tilt is normalized.
    for j in (0, 14, 15, 16):
        v = np.zeros_like(units)
        v[j] = 1.e-5
        dr = (mount(seed, units*(state+v))-mount(seed, units*(state-v)))/(2.e-5)
        table[3:5, j] = basis@dr[9:12]
        table[5, j] = tangent@dr[12:15]
    return table


def marking_chart(rig, basis):
    """Rigid dual of dz=da+y*db at z=0. Only used on painted rows.

    R0 becomes R0 Rx(db), pan and pivot rotate by -db, pivot.z also
    decreases by da. R0 pan is invariant so tilt stays in its tangent.
    The native rolling-row derivative then includes every PTZ cross term.
    """
    v = np.zeros((31 if len(rig) == 43 else 27, 2))
    v[8, 0] = -basis[0]
    w = np.array([basis[1], 0., 0.])
    v[:3, 1] = rig[:9].reshape(3, 3) @ w
    v[3:5, 1] = pan_basis(rig[9:12]) @ np.cross(rig[9:12], w)
    v[6:9, 1] = np.cross(rig[15:18], w)
    return v


def geometry_batches(f, a, chunk, basis):
    excluded = a.get("excluded_centers")
    if basis is None:
        for lo in range(0, len(a["row"]), chunk):
            if excluded is None:
                yield slice(lo, lo+chunk), False
            else:
                ids = lo + np.flatnonzero(~excluded[lo:lo+chunk])
                if len(ids):
                    yield ids, False
        return
    require(not np.any(f.marking_plane), "marking derivative requires a flat expansion point")
    ice = np.array([f.paths[h]["layer"] == "ice" for h in f.keys])[a["path"]]
    for painted in (False, True):
        ids = np.flatnonzero((ice == painted) & (True if excluded is None else ~excluded))
        for lo in range(0, len(ids), chunk):
            yield ids[lo:lo+chunk], painted


def observable_head(group):
    """Only expose the larger chart for a shared, physically ranged installation."""
    if len(group) < 2 or any(len(b.c.rig) != 43 for b in group):
        return False
    views = []
    for b in group:
        frame = b.a["frame"]
        if "depth_bin" in b.a:
            zone = b.a["depth_bin"]
            support = [np.bincount(frame[zone == z], minlength=len(b.c.pts)) for z in (0, 2)]
            both = (support[0] >= 4) & (support[1] >= 4)
        else:
            from ..review.ptz_ice import flank_mask
            if "profile_index" not in b.a:
                continue
            flank = flank_mask(b.a)
            if not flank.any():
                continue
            # Independently observed arc extrema and distant board material.
            ice = np.bincount(frame[flank], minlength=len(b.c.pts))
            wall = np.bincount(frame[np.isin(b.a["family"], [3, 4, 5])], minlength=len(b.c.pts))
            both = (ice > 0) & (wall >= 4)
        if both.sum() >= 12:
            pose = b.c.pose(b.f.core, b.c.time[both])
            views.append(np.c_[pose["pan"], pose["tilt"], np.log(pose["fx"])])
    return len(views) >= 2 and (np.ptp(np.vstack(views), axis=0) > [.25, .035, .35]).all()


def wide_support(segments):
    """Require repeated wide coverage in two cuts and a pooled 24 exposures."""
    lengths = []
    for mask in segments:
        ids = np.flatnonzero(mask)
        lengths.append(sum(len(run) for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1)
                           if len(run) >= 5))
    return sum(n > 0 for n in lengths) >= 2 and sum(lengths) >= 24


def sweep_timing(b):
    """Estimate rolling time from tilt, eliminating translations and static edge lean."""
    from ..review.ptz_balance import timing_fit

    a = b.a
    if "broad_panel" not in a:
        return None
    use = a["broad_panel"]
    frame, pid = a["frame"][use], a["path"][use]
    if len(np.unique(frame)) < 12:
        return None
    uv, station = a["uv"][use], a["station"][use]
    xyz = np.empty((len(pid), 3))
    for path in np.unique(pid):
        ii = pid == path
        xyz[ii] = b.f.exact(b.f.keys[path], station[ii])
    _, first, ix, count = np.unique(frame*len(b.f.keys)+pid, return_index=True,
                                   return_inverse=True, return_counts=True)
    h = uv[:, 1]-(np.bincount(ix, uv[:, 1])/count)[ix]
    norm = np.bincount(ix, h*h)
    def slope(dt):
        rig = b.c.rig.copy()
        rig[37] += dt*.001
        q = replace(b.c, rig=rig).project(b.f.core, frame, xyz)
        require((q["status"] == 0).all(), "invalid rolling panel")
        return np.bincount(ix, h*(q["uv"][:, 0]-uv[:, 0]))/norm
    rate = (slope(1.)-slope(-1.))*.5
    shift, info = timing_fit(rate, -slope(0.), pid[first])
    return shift, info


def consistent_timing(estimates):
    # The robust tilt scale is 0.008 px/px. Demand two independent
    # sweeps with sub-ms precision and compatible changes of readout.
    good = [dt for dt, info in estimates if info >= .008**2 and np.isfinite(dt)]
    return len(good) >= 2 and np.ptp(good) <= 3. and abs(np.median(good)) >= 2.


def calibrated_support(group):
    """Additional evidence for one shared installation at final close only."""
    from ..review.ptz_ice import StripeSeparation
    from ..review.ptz_replay import arrays

    if len(group) < 2 or any(len(b.c.rig) != 43 for b in group):
        return None
    outside = []
    pairs = []
    views = []
    for b in group:
        with np.load(b.w["out"]/(b.k+"_seed.npz")) as z:
            if "reference_focal" in z and bool(z.get("zoom_conditioned", False)):
                fx = b.c.pose(b.f.core, b.c.time)["fx"]
                outside.append(fx < z["reference_focal"][0])
        if "depth_bin" in b.a and b.has_columns:
            span = StripeSeparation.from_scan(b.f, arrays(b.w["out"]/(b.k+"_columns.npz")))
            if span is not None and len(np.unique(span.frame)) >= 12:
                pairs.append((b, span))
                p = b.c.pose(b.f.core, b.c.time[np.unique(span.frame)])
                views.append(np.c_[p["pan"], p["tilt"], np.log(p["fx"])])
    if len(pairs) >= 2 and np.ptp(np.vstack(views)[:, 2]) > .35:
        for b, span in pairs:
            b.pan_bounds = span
        return "separation"
    if wide_support(outside):
        return "wide"
    if any("broad_panel" in b.a for b in group):
        estimates = [v for b in group if (v := sweep_timing(b)) is not None]
        if consistent_timing(estimates):
            return "sweep" if observable_head(group) else "readout"
    return None


def relative_motion(c, idx, pairs, jac):
    """First-order response to a change in PTZ between two observed row times."""
    def basis(frame, y):
        t = (c.time[frame]+c.rig[37]*(y/1079.-.5)-c.first)/c.dt
        knot = np.floor(t).astype(int)
        u = t-knot
        coeff = np.column_stack(((1-u)**3, 4-6*u*u+3*u**3, 1+3*u+3*u*u-3*u**3, u**3))/6.
        cols = knot[:, None]+np.arange(-1, 3)
        require(np.all((cols >= 0) & (cols < len(c.ctrl))), "flow spline support")
        return sparse.csr_matrix((coeff.ravel(), cols.ravel(), np.arange(len(idx)+1)*4),
                                 shape=(len(idx), len(c.ctrl)))

    delta = basis(idx+1, pairs[:, 3])-basis(idx, pairs[:, 1])
    j = sparse.bsr_matrix((jac, np.arange(len(idx)), np.arange(len(idx)+1)),
                          shape=(2*len(idx), 3*len(idx)))
    return j.tocsr()@sparse.kron(delta, sparse.eye(3), format="csr")


def moving_sectors(speed, sector, idx, count, change):
    """Guard against an intermittent ice cue moving a well-tracked background."""
    # One frame interval with no reliable time alignment must not bridge
    # two supported stretches. Slow intervals retain their original weights.
    moving = (speed > 200.) & (speed <= 4500.) & ~change
    take = moving[idx]
    counts = np.bincount(3*idx[take]+sector[take], minlength=3*len(change)).reshape(-1, 3)
    # Linearized parallax is less reliable during a rapid zoom or pan.
    sigma = np.where(moving, .055+.000012*speed, .06)
    return count+counts, sigma


def motion_prior(w, k, f, c, motion, *, intermittent=False):
    """Bound rapid corrections with local image motion, keeping absolute field rows.

    Linearize once in the navigation chart. The auxiliary depths and texture
    tracks have no absolute position or derivatives into the installation.
    """
    path = w["out"]/(k+"_track.npz")
    with np.load(w["out"]/(k+"_matches.npz")) as z:
        require(str(z["track_sha256"]) == digest(path), "changed background tracks")
    idx, pairs, change = shot_flow(w, k, c)
    dt = c.time[1]-c.time[0]
    speed, sector, count = slow_sectors(idx, pairs, change, dt)
    sigma = np.full(len(change), .06)
    if intermittent:
        count, sigma = moving_sectors(speed, sector, idx, count, change)
    active = (count >= 8)
    take = active[idx, sector] & (active.sum(axis=1)[idx] >= 2)
    pos = np.flatnonzero(take)
    empty = sparse.csr_matrix((0, motion.shape[1])), np.empty(0), np.zeros(len(change), int)
    if not len(pos):
        return empty
    # Estimate the coherent component before measuring feature scatter. Real
    # camera shake or zoom affects many points together and should be followed.
    err, jac, valid = flow_error(f, c, idx[pos], pairs[pos])
    pos, err, jac = pos[valid], err[valid], jac[valid]
    if not len(pos):
        return empty
    frame, col = idx[pos], sector[pos]
    if len(c.ctrl) == len(c.pts)+4:
        focal = np.exp(c.ctrl[frame+2, 2])
    else:
        focal = c.pose(f.core,c.time)["fx"][frame]
    scaled = jac/np.column_stack([focal, focal, np.full(len(frame), 800.)])[:, None, :]
    quality = np.ones(len(frame))
    for _ in range(3):
        h, g = blocks(len(change), frame, scaled, err, quality)
        shift = np.linalg.solve(h+np.eye(3)*.01, g[..., None])[..., 0]
        noise = err-np.einsum("nij,nj->ni", scaled, shift[frame])
        quality = 1./(1.+np.sum(noise*noise, axis=1)/.30**2)
    mass = np.bincount(frame*3+col, quality, minlength=len(change)*3).reshape(-1, 3)
    use = (mass[frame, col] >= 6.) & ((mass[frame] >= 6.).sum(axis=1) >= 2)
    if not use.any():
        return empty
    i, j = frame[use], col[use]
    # One information budget per sector. Correlated corners from a single
    # textured patch cannot overwhelm the other side of the image.
    weights = np.sqrt(quality[use]/count[i, j])/sigma[i]
    design = relative_motion(c, i, pairs[pos[use]], jac[use]*weights[:, None, None])
    return design@motion, (err[use]*weights[:, None]).ravel(), np.bincount(i, minlength=len(change))


def registered_field(current, original):
    """Keep the two editions of the lettering distinct on one unchanged rink."""
    require(np.array_equal(current.board, original.board), "registered board changed")
    merged = copy(current)
    merged.paths = current.paths.copy()
    merged.tables = current.tables.copy()
    mapping = []
    for key, p in original.paths.items():
        if p["kind"] != 8:
            require(key in current.paths and p == current.paths[key], "registered ice or board changed")
            mapping.append(current.ids[key])
        else:
            name = "registered/"+key
            require(name not in merged.paths, "registered path collision")
            mapping.append(len(merged.paths))
            merged.paths[name] = p
    merged.keys = list(merged.paths)
    merged.ids = {key:i for i, key in enumerate(merged.keys)}
    return merged, np.asarray(mapping, np.int32)


def ground_metric(inverse):
    """Image metric for a fixed ice intersection, preserving the area scale.

    A shallow ray makes the same pixel offset more costly in one direction.
    Limit the gain so a single grazing ray cannot dominate the installation.
    """
    require(np.isfinite(inverse).all(), "invalid registered ice ray")
    _, sv, vt = np.linalg.svd(inverse)
    require((sv[:, 1] > 0).all(), "degenerate registered ice ray")
    gain = np.minimum(3., np.sqrt(sv[:, 0]/sv[:, 1]))
    return vt.transpose(0, 2, 1)@(vt*np.c_[gain, 1./gain][:, :, None])


def intersection_weights(count, inverse, metres, ranged):
    """Protect two-coordinate fixes against a dense set of new one-axis strips."""
    weight = np.minimum(9., 14./np.sqrt(count))
    if ranged:
        stretch = np.linalg.svd(inverse, compute_uv=False)[:, 0]*metres
        # At shallow incidence one pixel can represent several ice line
        # widths. Bound both the ray gain and the total per frame.
        weight *= 1.7*np.clip(stretch/.07, 1., 2.)
    return weight


class InvalidProjection(ValueError):
    """The trial left the domain of the native rolling projection."""


class BundleShot:
    def __init__(self, w, k, *, restart=None):
        from ..review.ptz_short_side import check_binding
        self.w, self.k = w, k
        self.c = seed_camera(w, k)
        if restart is not None:
            require(np.array_equal(self.c.pts,restart.pts) and np.array_equal(self.c.time,restart.time),
                    "bundle restart changed source clock")
            self.c = restart
        self.f = field(w)
        suffix = "_final" if w.get("closed") else "_checked" if w.get("verified") else ""
        packet_root = w.get("packet_dir", w["out"])
        self.file = packet_root/(k+suffix+"_data.npz")
        with np.load(self.file) as z:
            check_binding(w, k, z)
            if w.get("closed") and (w.get("print_groups") or "groups_sha256" in z):
                from ..review.ptz_print_groups import check_groups
                check_groups(w, k, z)
            self.has_columns = "columns_sha256" in z
            if self.has_columns:
                from ..review.ptz_ice import check_columns
                check_columns(w, k, self.f, z)
            require(str(z["field_sha256"]) == w["field"] and str(z["source_sha256"]) == w["source_sha256"]
                    and str(z["profiles_sha256"]) == digest(w["out"]/(k+"_source.npz"))
                    and np.array_equal(z["pts"], self.c.pts[z["frame"]]), k+" data provenance")
            self.a = {key:val for key in z.files if (val := z[key]).ndim > 0}
        require(not house_centers(self.f)[self.a["path"]].any(),
                "old centre contours in bundle, rebuild packets in a fresh output")
        lib = read(w["job"].parent/"ptz_experiment.json")["native_library"]
        self.core = backend(lib["path"], lib["sha256"])
        with np.load(w["geometry"]["snapshot"]["path"]) as z:
            self.layout = z["scene_values"][6:161]
        self.options = read(w["geometry"]["structure"]["path"])["shared_geometry_options"]
        self.units = scales(w["metres"])
        # Corrections relative to the flow-stabilized state in local pixel units.
        c = self.c
        n = len(c.ctrl)
        fc = np.exp(c.ctrl[:, 2])
        self.mag = np.c_[fc, fc, np.full(n, 800.)]
        self.motion = sparse.diags(1./self.mag.ravel(), format="csr")
        d = difference(n)
        dd = difference(n-1)@d
        self.L = sparse.vstack([sparse.eye(3*n)/16., d/.22, dd/.24], format="csr")
        self.offset = np.zeros(self.L.shape[0])
        self.flow_links = np.zeros(len(c.pts)-1, int)
        if w.get("closed"):
            from ..review.ptz_ice import flank_mask
            intermittent = flank_mask(self.a).any()
            response, residual, self.flow_links = motion_prior(w, k, self.f, c, self.motion,
                                                               intermittent=intermittent)
            self.L = sparse.vstack((self.L, response), format="csr")
            self.offset = np.r_[self.offset, residual]
        self.prior = self.L.T@self.L
        self.prior_gradient = self.L.T@self.offset
        self.station = self.a["station"].copy()
        self.normal = self.a["normal"].copy()
        self.n_current = len(self.station)
        self.ground_rows = np.empty(0, int)
        self.ground_matrix = np.empty((0, 2, 2))
        self.pan_bounds = None

    def add_registered(self, job, cam):
        from ..review.ptz_geometry import on_ice, rows
        from ..review.ptz_quality import family
        from ..review.ptz_resolution import registered_edges
        w = self.w
        mount_id = w["shots"][self.k]["mount"]
        require(job["source_sha256"] == w["source_sha256"] and job["tb"] == w["tb"] and
                job["mount"] == mount_id and job["epoch"] == w["scope"]["rig_bindings"][mount_id]["installation_id"]
                and job["metres"] == w["metres"], "registered source, clock or installation changed")
        original = field(job)
        self.f, mapping = registered_field(self.f, original)
        a = rows(job["packet"], job, job["roles"], original, cam.pts)
        require(a["keep"].all() and (a["path"] >= 0).all(), "incomplete registered material binding")
        # The historical trajectory is not loaded. Reconstruct the tangents
        # and placeholder stations using the current programme's refined fit.
        r = residuals(original, a, cam)
        require(np.isfinite(r["err"]).all(), self.k+" invalid registered projection")
        a["station"][r["reseeded"]] = r["s"][r["reseeded"]]
        a["normal"] = r["normal"]
        paths = list(original.paths.values())
        fam = np.array([family(w["materials"], p["label"], p["layer"]) for p in paths])[a["path"]]
        panel = np.array([any(x in key for x in ("top_edge", "bottom_edge", "_vertical"))
                          for key in original.keys])[a["path"]]
        groups = np.unique([p["label"] for p in paths], return_inverse=True)[1][a["path"]]
        # Cap the repeat measurements per layer and per mark. Never let the
        # original sampling density or the number of letters set the weight.
        omitted = house_centers(original)[a["path"]]
        a["weight"] = np.zeros(len(omitted))
        if not omitted.all():
            a["weight"][~omitted] = support_weights(*(x[~omitted] for x in
                (a["frame"], a["path"], fam, panel, groups, a["fixed"])))
        self.edge_state = registered_edges(w, self.k, field(w), original, a, self.c)
        # A clearly reversed stroke is not a reliable lateral landmark.
        # Keep its original coordinates, assigned path and a small positive weight.
        a["weight"][self.edge_state < 0] *= .05
        # Fixed source intersections have two measured coordinates. Count the
        # support of both strips and bound the total influence per exposure.
        # Newly inferred intersections that reuse the same arms are not added here.
        ice = np.array([p["layer"] == "ice" for p in paths])[a["path"]]
        ii = np.flatnonzero(ice & a["fixed"] & ~omitted)
        if len(ii):
            frame = a["frame"][ii]
            _, inv = on_ice(original.core, cam, frame, a["uv"][ii])
            self.ground_matrix = ground_metric(inv)
            self.ground_rows = ii+self.n_current
            count = np.bincount(frame)[frame]
            a["weight"][ii] = intersection_weights(count, inv, w["metres"], "depth_bin" in self.a)
        print(self.k, "registered ink aligned / reversed", (self.edge_state > 0).sum(),
              (self.edge_state < 0).sum(), flush=True)
        a["path"] = mapping[a["path"]]
        from ..review.ptz_ice import coincident_lines
        self.registered_ring = coincident_lines(self.a, a, a["path"])
        a["weight"][self.registered_ring] *= .05
        fields = ("frame", "path", "uv", "normal", "fixed", "weight", "station", "radius", "keep")
        self.a = {h:np.concatenate([self.a[h], a[h]]) for h in fields}
        if omitted.any():
            # Archived diagnostics need the original row numbers. No GPU row or trial cost.
            self.a["excluded_centers"] = np.r_[np.zeros(self.n_current, bool), omitted]
            self.a["weight"][self.a["excluded_centers"]] = 0.
        self.a["row"] = np.arange(len(self.a["frame"]))
        self.station = self.a["station"].copy()
        self.normal = self.a["normal"].copy()

    def camera(self, x, rig):
        return replace(self.c, ctrl=self.c.ctrl+x.reshape(-1, 3)/self.mag, rig=rig)

    def linearize(self, x, rig, state=None, *, scene=None, reduce=True):
        cam = self.camera(x, rig)
        a = self.a
        nv, nc = len(x), len(self.units)
        ng = nc + (0 if scene is None else scene.directions.shape[1])
        h = sparse.block_diag((self.prior, sparse.csr_matrix((ng, ng))), format="csr")
        g = np.r_[self.prior@x+self.prior_gradient, np.zeros(ng)]
        D = sparse.hstack([self.motion, sparse.csr_matrix((nv, ng))], format="csr")
        local = camera_chart(self.c.rig, state, self.units, rig)
        chart = np.zeros((len(local), nv+ng))
        chart[:, nv:nv+nc] = local
        if scene is not None:
            scene_columns = np.zeros((len(scene.values), nv+ng))
            scene_columns[:, nv+nc:] = scene.directions
        cost = .5*np.sum((self.L@x+self.offset)**2)
        # A row contributes a triangular block before reduction. Longer shared
        # charts can otherwise require gigabytes for just one host-side export.
        chunk = 18000 if scene is not None and scene.directions.shape[1] > 3 and not reduce else 90000
        basis = getattr(scene, "plane_basis", None)
        for sl, painted in geometry_batches(self.f, a, chunk, basis):
            if basis is not None:
                chart[:, -2:] = marking_chart(rig, basis) if painted else 0.
            used, code = np.unique(a["path"][sl], return_inverse=True)
            n = len(code)
            fixed = a["fixed"][sl]
            rank = 1+fixed.astype(np.int32)
            offsets = np.r_[0, np.cumsum(rank*2)].astype(np.int32)
            weights = np.zeros(int(offsets[-1]))
            for r, length in ((1, 2), (2, 4)):
                ix = np.flatnonzero(rank == r)
                direction = self.normal[sl][ix] if r == 1 else np.array([1., 0., 0., 1.])
                weights[offsets[ix, None]+np.arange(length)] = a["weight"][sl][ix, None]*direction
            if isinstance(sl, slice):
                rows = self.ground_rows-sl.start
                use = (rows >= 0) & (rows < n)
            else:
                rows = np.searchsorted(sl, self.ground_rows)
                use = (rows < n) & (sl[rows.clip(max=n-1)] == self.ground_rows)
            if use.any():
                ix = rows[use]
                weights[offsets[ix, None]+np.arange(4)] = (a["weight"][sl][ix, None]*
                                                            self.ground_matrix[use].reshape(-1, 4))
            group = np.arange(n+1, dtype=np.int32)
            with ResidentResidualProblem(self.core, board=self.f.board, layout=self.layout, options=self.options,
                    rig=cam.rig, controls=cam.ctrl, first_control_time=cam.first, control_dt=cam.dt,
                    image_height=1080, codes=code, stations=self.station[sl], times=cam.time[a["frame"][sl]],
                    observed=a["uv"][sl]) as gpu:
                depth = getattr(self, "w", {}).get("marking_depth_mm", 0.)
                z = -depth*.001/self.w["metres"] if depth else 0.
                gpu.configure_geometry([raised_path(self.f.paths[self.f.keys[p]], z) for p in used])
                gpu.configure_projection_time_support(half_seconds=.018)
                if scene is not None:
                    gpu.configure_scene_parameters(values=scene.values, records=scene.records[used],
                                                   data=[0.], directions=scene_columns)
                gpu.configure_camera_parameters(directions=chart, max_readout=.019)
                gpu.configure_linearization(directions=D, local_ids=np.full(n, -1, np.int32),
                    local_scales=np.empty(0), group_offsets=group, members=group[:-1], ranks=rank,
                    weight_offsets=offsets, weights=weights, huber_delta=1.75)
                result = gpu.linearize()["summary"]
                b = gpu.export_sparse_blocks()
                require(not result["failed_rows"] and np.isfinite(result["huber_cost"]), "native linearization")
                cost += result["huber_cost"]
                top = sparse.csr_matrix((b["shared_values"], b["csr_columns"], b["csr_offsets"]), shape=h.shape)
                h += top+sparse.triu(top, k=1).T
                g += b["shared_g"]
        if self.pan_bounds is not None:
            e, jac = self.pan_bounds.linearize(self, cam, state, ng)
            h += jac.T @ jac
            g += jac.T @ e
            cost += .5 * (e @ e)
        # Whole-contour constraints involve several row times and must enter before PTZ elimination.
        return (eliminate(h, g, nv) if reduce else (h, g)), cost

    def evaluate(self, x, rig, update=False):
        cam = self.camera(x, rig)
        if self.w.get("verify_lens"):
            from .ptz_resection import trajectory_domain
            try:
                _, margin = trajectory_domain(cam, self.f)
            except ValueError as exc:
                raise InvalidProjection(self.k + " invalid readout") from exc
            if margin.min() < .35:
                raise InvalidProjection(self.k + " unsafe lens at native zoom")
        a = self.a
        r = residuals(self.f, a, cam, init=self.station, guard_print=self.w.get("closed", False),
                      guard_ring=self.w.get("guard_ring", False))
        if not np.isfinite(r["err"]).all():
            raise InvalidProjection(self.k+" invalid rolling projection")
        if update:
            self.normal, self.station = r["normal"], r["s"]
        weighted = r["err"]*a["weight"]
        ii = self.ground_rows
        if len(ii):
            delta = np.einsum("nij,nj->ni", self.ground_matrix, r["duv"][ii])
            weighted[ii] = np.linalg.norm(delta, axis=1)*a["weight"][ii]
        cost = loss(weighted, 1.75*np.sqrt(1.+a["fixed"])).sum()
        if self.pan_bounds is not None:
            e = self.pan_bounds.residual(cam)
            cost += .5 * (e @ e)
        return cost+.5*np.sum((self.L@x+self.offset)**2), r


def shared_step(parts, previous, precision):
    """Schur complements share only the installation columns."""
    n = len(previous)
    diag = np.diag(precision) if np.ndim(precision) else np.eye(n)*precision
    A = sum(q["H"] for q in parts)+diag
    b = sum(q["g"] for q in parts)+previous*precision
    R = np.linalg.cholesky((A+A.T)*.5).T
    result = lsq_linear(R, np.linalg.solve(R.T, -b), bounds=(-2.-previous, 2.-previous), method="bvls")
    require(result.success and np.isfinite(result.x).all(), "mount optimization")
    return result.x


def fit_group(w, mount_id, shots, workers):
    from concurrent.futures import ThreadPoolExecutor
    out = w["out"]/("solution" if w.get("closed") else "refined" if w.get("verified") else "bundle")
    out.mkdir(exist_ok=True)
    group = [BundleShot(w, k) for k in shots]
    seed = group[0].c.rig
    require(all(np.array_equal(b.c.rig, seed) for b in group), "seed mismatch within mount")
    mode = calibrated_support(group) if w.get("closed") and w.get("calibrate_head") else None
    extended = w.get("closed", False) and (mode in ("separation", "wide", "sweep") or observable_head(group))
    params = PARAMS+HEAD_PARAMS if extended else PARAMS
    if extended:
        chart_scales = head_scales if all("depth_bin" in b.a for b in group) else lateral_scales
        for b in group:
            b.units = chart_scales(w["metres"])
            if mode:
                # The two-sigma box must remain in the native rolling-row domain.
                b.units[13] = min(.008, (.018-abs(seed[37]))*.5)
                require(b.units[13] > 0., "invalid reference readout")
            if mode == "sweep":
                b.units[1:3] = head_scales(w["metres"])[1:3]
            if mode == "separation":
                b.units[4:6] = np.array([.045, .030])/w["metres"]
                b.units[8] = .006
                b.units[13] = min(b.units[13], .0065)
    elif mode == "readout":
        for b in group:
            b.units = scales(w["metres"]).copy()
            b.units[13] = min(.008, (.018-abs(seed[37]))*.5)
            require(b.units[13] > 0., "invalid reference readout")
    state = np.zeros(len(params))
    x = [np.zeros(b.motion.shape[1]) for b in group]
    if mode == "readout" and not extended:
        prior = np.full(len(params), 2400.)
        prior[13] = 20.
    else:
        prior = 240. if extended else 2400.
    history = []
    units = group[0].units
    rig = seed
    if w.get("verified"):
        previous = w["out"]/("refined" if w.get("closed") else "bundle")
        prev = read(previous/(mount_id+".json"))
        state = (np.array([prev["physical_change"].get(name, 0.) for name in params])/units
                 if (extended or mode == "readout") else np.array([prev["normalized"][name] for name in params]))
        rig = mount(seed, units*state)
        for i, b in enumerate(group):
            with np.load(previous/(b.k+".npz")) as z:
                require(np.allclose(z["rig"], rig, atol=1.e-12, rtol=0.), "inconsistent initializer")
                x[i] = z["delta_px"]
            if w.get("closed") and "registered" in w:
                b.add_registered(w["registered"][b.k], b.camera(x[i], rig))
    with ThreadPoolExecutor(min(len(shots), workers)) as pool:
        def replay(p, r):
            futures = [pool.submit(b.evaluate, dx, r) for b, dx in zip(group, p)]
            return [future.result() for future in futures]
        results = replay(x, rig)
        for b, (cost, r) in zip(group, results):
            b.normal, b.station = r["normal"], r["s"]
            save_arrays(out/(b.k+"_baseline.npz"), err=r["err"], duv=r["duv"], cost=cost)
        while True:
            start = sum(v[0] for v in results)+.5*float(state@(prior*state))
            parts = []
            for b, dx, (cost, _) in zip(group, x, results):
                q, gpu = b.linearize(dx, rig, state)
                require(abs(gpu-cost) < max(1., cost*.0005), (b.k, "CPU/CUDA cost mismatch", cost, gpu))
                parts.append(q)
            dz = shared_step(parts, state, prior)
            moves = [q["conditional"]@np.r_[1., dz] for q in parts]
            largest = max(abs(dx).max() for dx in moves)
            scale = min(1., 15./max(largest, 1.e-10))
            accepted = False
            cost = start
            invalid_trials = []
            while scale >= 1./128 and largest*scale > .005:
                trial = state+scale*dz
                test = mount(seed, units*trial)
                new = [v+scale*dv for v, dv in zip(x, moves)]
                try:
                    values = replay(new, test)
                except InvalidProjection as exc:
                    # Backtrack the entire shared step. Every observation must
                    # still project on the next trial and at the accepted state.
                    invalid_trials.append(dict(scale=float(scale), error=str(exc)))
                    scale *= .5
                    continue
                cost = sum(v[0] for v in values)+.5*float(trial@(prior*trial))
                if cost < start:
                    accepted = True
                    break
                scale *= .5
            history.append(dict(before=float(start), trial=float(cost), scale=float(scale if accepted else 0),
                                max_move_px=float(largest), accepted=accepted, invalid_trials=invalid_trials))
            print(mount_id, len(history), "cost", round(start), round(cost), "fraction",
                  scale if accepted else 0, "max change", round(largest, 3), flush=True)
            if not accepted:
                break
            x, state, rig, results = new, trial, test, values
            for b, (_, r) in zip(group, values):
                b.normal, b.station = r["normal"], r["s"]
            if (start-cost)/max(start, 1.) < .0001 or largest*scale < .015:
                break
        for b, dx, (cost, r) in zip(group, x, results):
            cam = b.camera(dx, rig)
            n = b.n_current
            history_rows = {}
            if len(r["err"]) > n:
                job = w["registered"][b.k]
                history_rows = dict(registered_station=r["s"][n:], registered_err=r["err"][n:],
                                    registered_ring_ambiguous=b.registered_ring,
                                    registered_edge_state=b.edge_state,
                                    registered_ground_rows=b.ground_rows-n,
                                    registered_ground_matrix=b.ground_matrix,
                                    registered_duv=r["duv"][n:], registered_weight=b.a["weight"][n:],
                                    registered_packet_sha256=job["packet_sha256"],
                                    registered_registration_sha256=job["registration_sha256"])
            if mode:
                history_rows.update(head_mode=mode, stripe_pairs=0 if b.pan_bounds is None else len(b.pan_bounds.frame))
            if w.get("marking_depth_mm"):
                history_rows.update(marking_depth_mm=w["marking_depth_mm"])
            save_arrays(out/(b.k+".npz"), pts=cam.pts, rig=rig, ctrl=cam.ctrl, first=cam.first,
                        time=cam.time, dt=cam.dt, delta_px=dx, cost=cost, err=r["err"][:n], duv=r["duv"][:n],
                        flow_links=b.flow_links,
                        station=r["s"][:n], normal=r["normal"][:n], data_sha256=digest(b.file),
                        seed_sha256=digest(w["out"]/(b.k+"_seed.npz")), **history_rows)
            with np.load(out/(b.k+"_baseline.npz")) as z:
                print(b.k, "median, p95, rms", *[np.round([*np.percentile(abs(v), [50, 95]),
                      np.sqrt(np.mean(v**2))], 3) for v in (z["err"], r["err"])], flush=True)
    save_json(out/(mount_id+".json"), dict(shots=shots, prior=prior.tolist() if np.ndim(prior) else prior, history=history,
              head_mode=mode, marking_depth_mm=w.get("marking_depth_mm", 0.),
              normalized=dict(zip(params, state)), physical_change=dict(zip(params, state*units)),
              inputs={b.k:digest(b.file) for b in group},
              native=read(w["job"].parent/"ptz_experiment.json")["native_library"]))


def fit(w, args):
    require(not args.shot, "fit all shots sharing each mount together")
    for mount_id in sorted({s["mount"] for s in w["shots"].values()}):
        if w.get("selected_mount", mount_id) != mount_id:
            continue
        keys = [k for k, s in w["shots"].items() if s["mount"] == mount_id]
        fit_group(w, mount_id, keys, args.workers)


def blended_stripes(a, stats):
    """Test transverse width and colour on the same stripe at nearby source sites."""
    origin = a["profile_index"]
    line = (origin >= 0) & (a["family"] == 0)
    wide = np.flatnonzero(line & (stats[origin.clip(0), -1] < 0))
    reject = np.zeros(len(origin), bool)
    if not len(wide):
        return reject
    group = a["frame"]*(1+a["path"].max())+a["path"]
    order = np.argsort(group, kind="stable")
    count = np.bincount(group)
    end = count.cumsum()
    for key in np.unique(group[wide]):
        ids = order[end[key]-count[key]:end[key]]
        ids = ids[line[ids]]
        if len(ids) < 5:
            continue
        uv = a["uv"][ids]
        value = stats[origin[ids]]
        for i in np.flatnonzero(value[:, -1] < 0):
            dist = np.linalg.norm(uv-uv[i], axis=1)
            close = (dist > 0.) & (dist < 200.)
            if close.sum() < 4:
                continue
            strength, width = np.median(value[close, 1:3], axis=0)
            if value[i, 2] > 2.5*width and value[i, 1] < .65*strength:
                reject[ids[i]] = True
    return reject


def close_packet(w, k):
    """Preserve every eligible source row, plus resolved individual ink peaks."""
    from ..review.ptz_replay import arrays
    from ..review.ptz_ice import ambiguous_lines, patch_lines
    from ..review.ptz_admission import load_camera
    from ..review.ptz_short_side import check_binding
    root = w["out"]
    src = root/(k+"_checked_data.npz")
    meta = root/(k+"_resolved.npz")
    a = arrays(src)
    check_binding(w, k, a)
    audit = arrays(meta)
    require(str(audit["data_sha256"]) == digest(src) and
            str(audit["camera_sha256"]) == digest(root/"refined"/(k+".npz")), "resolution binding")
    omitted = house_centers(field(w))
    use = (audit["decision"] == 0) & ~omitted[a["path"]]
    with np.load(root/(k+"_source.npz")) as z:
        stats = z["stats"]
        mixture = blended_stripes(a, stats) & use
    cam = load_camera(w, k, seed_camera(w, k), "refined")
    use[mixture] = False
    with np.load(root/(k+"_checked_crossings.npz")) as z:
        arms, offsets = z["rows"], z["offsets"]
        ring = ambiguous_lines(field(w), cam, a, stats, arms, offsets)
        patch = patch_lines(w, k, cam, a, arms, offsets) if w.get("source_ice") else None
        for h, row in enumerate(np.flatnonzero(a["family"] == 7)):
            if np.any(mixture[arms[offsets[2*h]:offsets[2*h+2]]]):
                mixture[row], use[row] = True, False
    save_arrays(root/(k+"_mixed.npz"), rows=np.flatnonzero(mixture), data_sha256=digest(src))
    a["uv"][audit["updated"]] = audit["updated_uv"]
    names = ("frame", "path", "station", "uv", "normal", "profile_index", "radius", "family")
    extra = ~omitted[audit["new_path"]]
    data = {key:np.concatenate([a[key][use], audit["new_"+key][extra]]) for key in names}
    n = len(data["frame"])
    n_extra = int(extra.sum())
    fixed = np.r_[a["fixed"][use], np.zeros(n_extra, bool)]
    crossing = np.r_[a["crossing"][use], np.full(n_extra, -1, int)]
    group = np.unique([p["label"] for p in field(w).paths.values()], return_inverse=True)[1][data["path"]]
    origin = data["profile_index"]
    require(len(np.unique(origin)) == n, k+" duplicate source rows")
    with np.load(root/(k+"_source.npz")) as z:
        direct = origin >= 0
        panel = origin <= -1_000_000
        panel[direct] = z["site_panel"][z["site"][origin[direct]]]
        require(np.array_equal(z["site_path"][z["site"][origin[direct]]], data["path"][direct]), "material")
        pts = z["clock"][data["frame"]]
    bins = inferred = None
    if "side_sha256" in a:
        from ..review.ptz_short_side import depth_bins
        require(str(a["side_sha256"]) == digest(root/(k+"_side.npz")), "stale short board")
        data["side_sha256"] = a["side_sha256"]
        inferred = np.r_[a["trim_inferred"][use], np.zeros(n_extra, bool)]
        data["trim_inferred"] = inferred
        bins = depth_bins(w, field(w), seed_camera(w, k), data["frame"], data["path"], data["station"])
        data["depth_bin"] = bins
    weights = support_weights(data["frame"], data["path"], data["family"], panel, group, fixed,
                              bins=bins, uv=data["uv"], normal=data["normal"], trim_inferred=inferred)
    if w.get("print_groups"):
        from ..review.ptz_print_groups import augment
        c = seed_camera(w, k)
        fixed, crossing, group, weights = augment(w, k, field(w), data, fixed, crossing, group, weights, c)
        pts = c.pts[data["frame"]]
        n = len(pts)
        n_extra = n-int(use.sum())
    if bins is not None:
        from ..review.ptz_short_side import range_weights
        # Partial words do not certify a second complete distant installation.
        base = slice(len(bins))
        weights[base] = range_weights(weights[base], data["frame"][base], bins, data["family"][base], fixed[base])
    # Keep the coordinates and a positive contribution, but do not give
    # painted chords the lateral authority of independent stripe centres.
    data["ring_ambiguous"] = np.r_[ring[use], np.zeros(n_extra, bool)]
    weights[data["ring_ambiguous"]] *= .05
    require(np.isfinite(weights).all() and (weights > 0).all(), "invalid mass")
    data.update(pts=pts, row=np.arange(n), keep=np.ones(n, bool), group=group, fixed=fixed, crossing=crossing,
                weight=weights, parent=np.r_[np.flatnonzero(use), np.full(n_extra, -1, int)])
    if bins is not None:
        from ..review.ptz_ice import add_grazing
        data["profiles_sha256"] = a["profiles_sha256"]
        add_grazing(w, k, field(w), cam, data)
        del data["profiles_sha256"]
        n = len(data["frame"])
    else:
        identity = w["job"].parent/"ptz_identity.json"
        spec = read(identity) if identity.is_file() else {}
        if w["field"] in spec.get("fields", ()) and w["shots"][k]["mount"] in spec.get("flank_mounts", ()):
            from ..review.ptz_ice import add_flanks
            data["profiles_sha256"] = a["profiles_sha256"]
            add_flanks(w, k, field(w), cam, data, spec)
            del data["profiles_sha256"]
            n = len(data["frame"])
    if w.get("source_ice"):
        from ..review.ptz_ice import add_columns
        data["profiles_sha256"] = a["profiles_sha256"]
        add_columns(w, k, field(w), cam, data)
        del data["profiles_sha256"]
        n = len(data["frame"])
    if w.get("calibrate_head") and w.get("source_ice") and "flanks_sha256" in data:
        from ..review.ptz_admission import add_broad_panels
        add_broad_panels(w, k, field(w), seed_camera(w, k), data)
        n = len(data["frame"])
    if patch is not None:
        suspect = np.zeros(n, bool)
        suspect[:use.sum()] = patch[0][use]
        data.update(patch_ambiguous=suspect, patches_sha256=patch[1])
        data["weight"][suspect & ~data["ring_ambiguous"]] *= .05
        print(k, "competing ice artwork", int(suspect.sum()), flush=True)
    require(not omitted[data["path"]].any(), "centre contour in supplemental fit rows")
    save_arrays(root/(k+"_final_data.npz"), **data, field_sha256=w["field"], source_sha256=w["source_sha256"],
                profiles_sha256=a["profiles_sha256"], resolution_sha256=digest(meta),
                mixture_sha256=digest(root/(k+"_mixed.npz")))
    print(k, "final measurements", n, "including", sum(data["family"] == 7), "derived intersections", flush=True)
