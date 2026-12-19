"""Joint translation of one painted house and continuous, row-timed PTZ corrections."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import sparse

from .. import ptz_storage
from ..review import ptz_replay as replay
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field, house_centers, rows
from ..review.ptz_inputs import cameras, digest, frames, plan, read, require
from ..review.ptz_ring_check import BAND_COLUMNS, BAND_REASONS, conic, contour_grid, contour_signals, measure_band
from ..storage import AssetStore
from .ptz_experiment import eliminate
from .ptz_grazing_fit import basis, local_design
from .ptz_line_fit import RegisteredShot, matrix, store_matrix
from .ptz_reconstruct import prepare

ROW_BATCH = 40000


@dataclass
class View:
    pg: str
    shot: str
    mount: str
    w: dict
    prior: dict | None
    settings: dict
    camera_sha: str
    raw: Path
    out: Path

    @property
    def name(self):
        return self.pg+"_"+self.shot

    @property
    def automatic(self):
        return "out" in self.w

    def camera(self):
        if self.automatic:
            from ..review.ptz_admission import load_camera
            from ..review.ptz_reconstruction import seed_camera
            return load_camera(self.w, self.shot, seed_camera(self.w, self.shot), "solution")
        return cameras(self.w)[0]


def views(root, spec, cfg, out, *, registered=False):
    job = root/spec["job"]
    settings = dict(cfg, experiment=spec, hud=read(root/"ptz_grazing.json")["hud"],
                    policy=digest(root/"ptz_grazing.json"))
    if registered:
        for name in cfg["registered"]:
            for w in plan(job, programme=name):
                k = w["shot"]
                yield View(name, k, w["mount"], w, None, settings, w["camera_sha256"],
                           out/(name+"_"+k+"_raw.npz"), out)
        return
    cache = out.parent/cfg["previous"]
    for name, rec in cfg["programmes"].items():
        w = prepare(root/"programmes"/name/"reconstruct.json", rec["version"])
        w.update(closed=True, verified=True, solution="solution", marking_depth_mm=rec.get("depth_mm", 0.))
        meta = read(w["out"]/"review"/"summary.json")
        require(meta.get("marking_depth_mm", 0.) == w["marking_depth_mm"] and meta["held_out"] == 0 and
                meta["source_sha256"] == w["source_sha256"] and meta["geometry_sha256"] == w["field"],
                "working edition changed")
        w["mask_sha256"] = digest(w["mask"])
        history = {u["shot"]:u for u in plan(job, programme=name)} if rec.get("archive") else {}
        if rec.get("archive"):
            require(history.keys() == w["shots"].keys(), "incomplete archive")
        for k, info in w["shots"].items():
            path = cache/(rec["prefix"]+"_"+k+"_contours.npz")
            if not path.exists() and (cache/(k+"_contours.npz")).exists():
                alt = cache/(k+"_contours.npz")
                with np.load(alt) as z:
                    if str(z["source_sha256"]) == w["source_sha256"]:
                        path = alt
            if not path.exists():
                path = out/(name+"_"+k+"_raw.npz")
            yield View(name, k, info["mount"], w, history.get(k), settings,
                       meta["shots"][k]["camera_sha256"], path, out)


def save(path, **data):
    ptz_storage.check_growth(sum(np.asarray(v).nbytes for v in data.values()), path)
    with ptz_storage.staging(path) as tmp:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **data)
        ptz_storage.publish(tmp, path)


RADII = ("center", "inner", "middle", "outer")


def radial_response(f, paths, xyz, translation, mark):
    """One contour's radius affects its radial direction only, at fixed material station."""
    columns = np.zeros((*translation.shape[:-1], len(RADII)))
    for pid in np.unique(paths[mark]):
        key = f.paths[f.keys[pid]]
        column = RADII.index(key["label"].rsplit(":", 1)[1])
        if RADII[column] == "center":
            continue
        take = mark & (paths == pid)
        centre = np.array(key["parameters"][:3])
        direction = (xyz[take]-centre)/key["parameters"][3]
        columns[take, ..., column] = np.einsum("i...j,ij->i...", translation[take], direction)
    return np.concatenate((translation, columns), axis=-1)


def print_quality(records):
    """Colour change, aperture and blur remain nuisance terms, never a radius prior."""
    return ((records[:, 31] == 1) & (records[:, 11] > 7.) & (records[:, 15] < .2*records[:, 11])
            & (records[:, 16] < 5.) & (records[:, 17] < .75)
            & (abs(records[:, 2]) < .13) & (abs(records[:, 3]) < .15))


def blend_print(raw, optics):
    """Share a fixed precision budget between the two reads of the same pixels."""
    xy = raw[:, 12:14].copy()
    if not optics:
        return xy
    r = optics["variable"]
    valid = print_quality(r)
    # Reduce influence of poorly determined offsets and weak photometric improvement.
    quality = np.clip((raw[valid, 21]-r[valid, 15])/np.maximum(raw[valid, 21], .01), 0., .4)
    mix = (.45+quality[:, None])/(1.+(r[valid, 16:18]/np.array([3., .5]))**2)
    xy[valid] += mix*(r[valid, :2]-xy[valid])
    return xy


def translated(f, house, delta_cm, scale):
    """Change only the four coaxial paint paths. Keep cached fields and physical ice untouched."""
    g = copy(f)
    g.tables, g.paths = {}, f.paths.copy()
    delta = np.asarray(delta_cm, float)*.01/scale
    require(delta.shape in ((3,), (7,)) and np.isfinite(delta).all(), "invalid house parameters")
    axes, radii = {}, {}
    for key, p in f.paths.items():
        if p["label"].partition(":")[0] != house:
            continue
        name = p["label"].partition(":")[2]
        require(p["kind"] == 1 and name not in axes, "not a circular paint boundary")
        q = np.array(p["parameters"], dtype=float)
        axes[name] = q[:3].copy()
        q[:3] += delta[:3]
        if len(delta) == 7:
            q[3] += delta[3+RADII.index(name)]
        radii[name] = q[3]
        g.paths[key] = dict(p, parameters=q.tolist())
    require(set(axes) == {"center", "inner", "middle", "outer"} and
            np.max(np.ptp(list(axes.values()), axis=0)) < 1.e-9, "missing or non-concentric house")
    require(np.all(np.diff([0.]+[radii[k] for k in RADII]) > 0.), "crossed house radii")
    return g


def capture(v, f, c):
    from ..review.ptz_ice_segments import intervals
    w = v.w
    grid = contour_grid(f, c, [v.settings["house"]])
    values, mode = [], np.zeros(len(c.pts), np.uint8)
    with np.load(w["mask"]) as z:
        stamps, box, offsets = z["pts"], z["boxes"], z["offsets"]
    for start, end in intervals(np.isin(np.arange(len(c.pts)), list(grid))):
        for h, planes, gate in frames(w, c.pts[start:end]):
            i = start+h
            if i not in grid:
                continue
            t = c.pts[i]
            j = stamps.searchsorted(t)
            ids = [j] if j < len(stamps) and stamps[j] == t else [j-1, j]
            masks = [box[offsets[r]:offsets[r+1]].tolist() for r in ids if 0 <= r < len(stamps)
                     and c.pts[0] <= stamps[r] <= c.pts[-1] and abs(stamps[r]-t) <= w["step"]*3]
            if len(masks) != len(ids) or not all(masks):
                continue
            mode[i] = len(ids)
            hide = list(w["hud"])+v.settings["hud"]+sum(masks, [])
            if gate:
                hide.append(gate["xy_bounds"])
            for pid, outer, small, big in grid[i]:
                values.append([i, pid, *measure_band(planes[0], hide, outer, small, big)])
    save(v.raw, bands=np.array(values, float).reshape(-1, len(BAND_COLUMNS)), columns=BAND_COLUMNS,
         reasons=BAND_REASONS, labels=[p["label"] for p in f.paths.values()], pts=c.pts,
         mask_sha256=w["mask_sha256"], camera_sha256=v.camera_sha, source_sha256=w["source_sha256"],
         field_sha256=w["field"], policy_sha256=v.settings["policy"], mask_mode=mode, house=v.settings["house"])


def readings(v, f, c):
    w = v.w
    if not v.raw.exists():
        require(v.raw.parent == v.out, "missing reference ledger")
        capture(v, f, c)
    with np.load(v.raw) as z:
        require(str(z["camera_sha256"]) == v.camera_sha and str(z["source_sha256"]) == w["source_sha256"]
                and str(z["field_sha256"]) == w["field"] and np.array_equal(z["pts"], c.pts)
                and str(z["policy_sha256"]) == v.settings["policy"]
                and str(z["mask_sha256"] if "mask_sha256" in z else z["source"]) == w["mask_sha256"]
                and np.array_equal(z["columns"], BAND_COLUMNS) and np.array_equal(z["reasons"], BAND_REASONS)
                and np.array_equal(z["labels"], [p["label"] for p in f.paths.values()]), "stale contour ledger")
        a, labels = z["bands"], z["labels"]
        contour_signals(a, labels, len(c.pts))
        target = v.settings["house"]
        require(str(z.get("house", target)) == target, "different target")
        use = np.isin(labels[a[:, 1].astype(int)], [target+":inner", target+":outer"])
        return a[use & (a[:, 2] == 0)]


def packets(v, f, c):
    """Yield every admitted row, keeping the archived glyphs on their own edition."""
    w, k = v.w, v.shot
    require(w["field"] == v.settings["field_sha256"], "unmatched field")
    if not v.automatic:
        b = RegisteredShot(w, f, c, v.settings["experiment"])
        yield "current", f, b.a, b.station
        return
    root = w["out"]
    file = root/"solution"/(k+".npz")
    require(v.camera_sha == digest(file), "changed camera")
    a, _, src = replay.packet(w, k)
    require(np.array_equal(c.ctrl, src.ctrl) and np.array_equal(c.pts, src.pts), "working spline mismatch")
    with np.load(file) as z:
        require(("registered_station" in z) == bool(v.prior), "missing archive binding")
        yield "current", f, a, z["station"][:len(a["frame"])]
        if v.prior:
            job = v.prior
            require(job["packet_sha256"] == str(z["registered_packet_sha256"]) and
                    job["registration_sha256"] == str(z["registered_registration_sha256"]) and
                    job["source_sha256"] == w["source_sha256"] and job["tb"] == w["tb"], "archive clock")
            g = field(job)
            data = rows(job["packet"], job, job["roles"], g, c.pts)
            data["weight"] = z["registered_weight"]
            yield "archive", g, data, z["registered_station"]


def support(f, a, station, house):
    n = len(station)
    require(n == len(a["frame"]) == len(a["weight"]) and (a["weight"] > 0).all()
            and a["keep"].all() and np.isfinite(station).all() and (a["path"] >= 0).all(), "incomplete rows")
    xyz, deriv = np.empty((n, 3)), np.empty((n, 3))
    from ..review.ptz_geometry import batches
    for ii in batches(a):
        xyz[ii], deriv[ii] = f.at(f.keys[a["path"][ii[0]]], station[ii])
    mark = np.array([p["label"].partition(":")[0] == house for p in f.paths.values()])[a["path"]]
    return xyz, deriv, mark


def response(c, f, frame, xyz, mark, scale):
    """Implicit row derivative under a constant shift of the three spline channels."""
    v = c.project(f.core, frame, xyz, jac=True)
    require(not v["status"].any(), "invalid projected measurement")
    uv = v["uv"]
    time = c.time[frame]+c.rig[37]*(v["row"]/1079.-.5)
    columns = []
    for d in np.eye(3)*1.e-7:
        q = replace(c, ctrl=c.ctrl+d).project(f.core, frame, xyz)
        require(not q["status"].any(), "invalid PTZ perturbation")
        columns.append((q["uv"]-uv)*1.e7)
    J = v["jacobian_xyz"]
    return uv, time, np.stack(columns, axis=-1), J*(.01/scale)*mark[:, None, None], J


def centre_response(trace, *, with_radius=False):
    """Conic centre and optionally horizontal half-width, eliminating height and shear."""
    cx, cy, a, b, k = conic(trace)
    h = (trace[:, 0]-cx)/a
    t = (trace[:, 1]-cy-k*h)/b
    gx, gy = (h-t*k/b)/a, t/b
    normal = np.c_[gx, gy]
    A = np.c_[normal, h*gx, t*gy, h*gy]
    return np.linalg.pinv(A)[:3 if with_radius else 2, :, None]*normal[None, :, :]


def link_rows(J, indices, selected, links):
    """The endpoint derivative is d(cx) + side*d(rx), evaluated at its own exposure."""
    for_rows = np.searchsorted(indices, selected[links[:, :2].astype(int)])
    safe = np.minimum(for_rows, len(indices)-1)
    inside = indices[safe] == selected[links[:, :2].astype(int)]
    require(np.array_equal(inside[:, 0], inside[:, 1]), "cross-band endpoints")
    take = inside[:, 0]
    if take.any():
        values = links[take]
        i, j = (3*for_rows[take]).T
        left = J[i]+J[i+2].multiply(values[:, 2:3])
        right = J[j]+J[j+2].multiply(values[:, 3:4])
        A = left.multiply(values[:, 4:5])+right.multiply(values[:, 5:6])
        yield A.tocsr(), values[:, 6], values[:, 8]


def normal_rows(c, f, a, station, B, settings, scale):
    xyz, tangent, mark = support(f, a, station, settings["house"])
    omitted = house_centers(f)[a["path"]]
    for start in range(0, len(station), ROW_BATCH):
        s = slice(start, start+ROW_BATCH)
        uv, t, ctrl, world, J = response(c, f, a["frame"][s], xyz[s], mark[s], scale)
        u = np.einsum("nij,nj->ni", J, tangent[s])
        fixed = a["fixed"][s]
        normal = np.c_[-u[:, 1], u[:, 0]]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-12)
        normal[fixed] = [1., 0.]
        ii = np.r_[np.arange(len(t)), np.flatnonzero(fixed)]
        normal = np.vstack((normal, np.tile([0., 1.], (fixed.sum(), 1))))
        y = np.sum(normal*(a["uv"][s]-uv)[ii], axis=1)
        ptz = np.einsum("ij,ijk->ik", normal, ctrl[ii])
        local = local_design(c, t[ii], ptz, B)
        scene = np.einsum("ij,ijk->ik", normal, world[ii])
        if settings.get("fit_radii"):
            scene = radial_response(f, a["path"][s][ii], xyz[s][ii], scene, mark[s][ii])
        weight = a["weight"][s][ii]
        robust = weight**2/np.sqrt(1.+(y*weight/2.)**2)
        robust[omitted[s][ii]] = 0.
        yield sparse.hstack([local, scene], format="csr"), y, robust, mark[s][ii]


def contour_rows(c, f, data, B, scale, flat=None, optics=None, fit_radii=False):
    trust = 1./(1.+((data[:, -1]-data[:, 12])/8.)**2)
    xy = blend_print(data, optics)
    x, precision = xy[:, 0], trust
    if flat:
        from ..review.ptz_house_edges import merge_horizontal
        x, precision = merge_horizontal(x, trust, flat["index_flat"], flat["factors"])
    for pid in np.unique(data[:, 1].astype(int)):
        pts = f.exact(f.keys[pid], np.arange(64)/64.)
        pick = data[:, 1] == pid
        rows = data[pick]
        n = len(rows)
        fr = np.repeat(rows[:, 0].astype(int), 64)
        uv, t, ctrl, world, _ = response(c, f, fr, np.tile(pts, (n, 1)), np.ones(len(fr)), scale)
        traces = uv.reshape(n, 64, 2)
        centres = np.array([conic(v)[:2] for v in traces])
        require(np.max(abs(centres-rows[:, 7:9])) < .002, "contour projection has changed")
        linked = flat is not None and len(flat.get("links", ())) > 0
        dim = 3 if linked else 2
        W = np.stack([centre_response(x, with_radius=linked) for x in traces])
        W = sparse.bsr_matrix((W.reshape(n, dim, 128), np.arange(n), np.arange(n+1)),
                              shape=(dim*n, 128*n)).tocsr()
        local = local_design(c, np.repeat(t, 2), ctrl.reshape(-1, 3), B)
        if fit_radii:
            world = radial_response(f, np.full(len(fr), pid), np.tile(pts, (n, 1)), world, np.ones(len(fr), bool))
        J = W @ sparse.hstack([local, world.reshape(-1, world.shape[-1])], format="csr")
        if linked:
            yield from link_rows(J, np.flatnonzero(pick), flat["index_flat"], flat["links"])
            J = J[np.arange(3*n) % 3 != 2]
        y = np.column_stack((x[pick], xy[pick, 1])).ravel()
        yield J, y, np.column_stack((precision[pick], 4.*trust[pick])).ravel()


def normal_file(v):
    return v.out/(v.name+"_normal.npz")


def optics_root(v):
    cfg = v.settings["print_control"]
    root = (v.out.parent/cfg["cache"]).resolve()
    require(root.parent == v.out.parent and root.name == cfg["cache"] and root != v.out, "print root")
    return root


def scan_reference(v):
    cfg = v.settings["print_control"]
    ref = (v.out.parent/cfg["reference"]).resolve()
    require(ref.parent == v.out.parent and ref.name == cfg["reference"] and ref != v.out, "scan root")
    source = ref/"all_programmes"
    path = source/"parameters"/(v.name+".npz")
    require(digest(source/"fit.json") == cfg["reference_sha256"]
            and digest(path) == read(source/"fit.json")["shots"][v.name]["sha256"], "changed scan seed")
    return load_trial(replace(v, out=ref), path)


def scan_packet(v, pack, a, extra):
    from ..review import ptz_house_edges as edges
    g, c = scan_reference(v)
    scan = edges.scan_native(v, g, c, pack["paths"])
    require(bool(scan), "empty scan grid")
    additions = edges.sampled(scan, a, extra)
    require(additions is not None, "no verified new measurements")
    save(edges.scan_file(v), **scan, **{"direct_"+k:x for k,x in additions.items()},
         origin=v.settings["print_control"]["reference_sha256"], source=v.w["source_sha256"],
         mask=v.w["mask_sha256"], tb=v.w["tb"])
    return additions


def build(v):
    f, c = field(v.w), v.camera()
    f.core.motion_projection_threads = 2
    cfg = v.settings
    B = basis(c, cfg["step_seconds"])
    size = B.shape[1]+len(cfg["control_sigma"])
    H = [sparse.csr_matrix((size, size)) for _ in range(3)]
    g = np.zeros((3, size))
    count = [0, 0]
    new_count = 0

    def accumulate(j, A, y, w):
        if len(y):
            M = A.T.multiply(w).tocsr()
            H[j] = H[j]+M@A
            g[j] -= M@y

    raw = readings(v, f, c)
    optics, scan_count = {}, 0
    if "print_control" in cfg:
        from ..review import ptz_house_print as paint
        folder = optics_root(v)
        folder.mkdir(exist_ok=True)
        optics = paint.acquire(v, f, c, raw, folder)
    pack, flat = {}, {}
    if "edge_control" in cfg:
        from ..review import ptz_house_edges as edges
        pack, flat = edges.prepare(v, c, raw)
    for batch, edition, a, st in packets(v, f, c):
        if pack and batch == "current":
            a, st = edges.apply(pack, a, st)
            extra = edges.supplement(pack, a) if "renew" in pack else None
            if extra is not None:
                new_count = len(extra["row"])
                for A, y, w, target in normal_rows(c, edition, extra, extra["station"], B, cfg, v.w["metres"]):
                    require(target.all(), "new reading on wrong path")
                    accumulate(1, A, y, w)
            if v.name in cfg.get("print_control", {}).get("rescan", []):
                points = scan_packet(v, pack, a, extra)
                scan_count = len(points["row"])
                for A, y, w, target in normal_rows(c, edition, points, points["station"], B, cfg, v.w["metres"]):
                    require(target.all(), "scanned wrong house")
                    accumulate(1, A, y, w)
        for A, y, w, target in normal_rows(c, edition, a, st, B, cfg, v.w["metres"]):
            for j, mask in enumerate((~target, target)):
                accumulate(j, A[mask], y[mask], w[mask])
        admitted = ~house_centers(edition)[a["path"]]
        count[0] += int(admitted.sum())
        ids = [i for i, p in enumerate(edition.paths.values()) if p["label"].partition(":")[0] == cfg["house"]]
        count[1] += int(np.count_nonzero(np.isin(a["path"], ids) & admitted))
    for A, y, w in contour_rows(c, f, raw, B, v.w["metres"], flat, optics, cfg.get("fit_radii", False)):
        accumulate(2, A, y, w)
    # Damping on changes to the original trajectory in image units, including intra-frame positions.
    from .ptz_curve_repair import spline_basis
    t = np.sort(np.r_[c.time, .5*(c.time[1:]+c.time[:-1])])
    knots = sparse.kron(spline_basis(c, t), sparse.eye(3), format="csr")@B
    fx = np.exp(spline_basis(c, t)@c.ctrl[:, 2])
    image = sparse.diags(np.c_[fx, fx, np.full(len(t), 900.)].ravel())@knots
    change = image[3:]-image[:-3]
    P = image.T@image
    if len(t) > 1:
        P = P+2./cfg["motion_px"]**2*(change.T@change)
    values = {}
    for key, M in zip(("anchor", "house", "contour", "prior"), [*H, P]):
        require(np.isfinite(M.data).all(), "ill-conditioned house block")
        store_matrix(values, key, M)
    require(np.isfinite(g).all(), "invalid gradient")
    if "edge_control" in cfg:
        values["profiles"] = digest(edges.edge_file(v))
        values["new_count"] = new_count
    if optics:
        values["optics"] = digest(paint.calibration_path(v, folder))
    if v.name in cfg.get("print_control", {}).get("rescan", []):
        require(scan_count > 0, "missing requested scan")
        values.update(scan_count=scan_count, scan=digest(edges.scan_file(v)))
    save(normal_file(v), **values, g=g, count=count, pts=c.pts, camera=v.camera_sha,
         controls=c.ctrl, target=cfg["house"], bands=len(raw), raw=digest(v.raw))
    print(v.name, *count, len(raw), flush=True)


def equations(v):
    z = replay.arrays(normal_file(v))
    if "optics" in z:
        from ..review.ptz_house_print import calibration_path
        require(str(z["optics"]) == digest(calibration_path(v, optics_root(v))), "changed print samples")
    if "scan" in z:
        from ..review.ptz_house_edges import scan_file
        require(str(z["scan"]) == digest(scan_file(v)), "changed scan samples")
    if "edge_control" in v.settings:
        from ..review.ptz_house_edges import edge_file
        require(str(z["profiles"]) == digest(edge_file(v)), "changed edge evidence")
    require(str(z["camera"]) == v.camera_sha and str(z["target"]) == v.settings["house"] and
            str(z["raw"]) == digest(v.raw), "changed house observations")
    return dict(g=z["g"], P=matrix(z, "prior"), count=z["count"], bands=int(z["bands"]),
                new_count=int(z.get("new_count", 0)), scan_count=int(z.get("scan_count", 0)),
                H=[matrix(z, k) for k in ("anchor", "house", "contour")])


def condense(block, strength=1., anchor=1., smooth=1., local=1.):
    """All image gradients survive. A separate trust cost bounds other materials' movement."""
    A, R, C = block["H"]
    P = block["P"]
    n = P.shape[0]
    H = A*(1.+anchor)+R*local+C*strength
    scene = H.shape[0]-n
    prior = sparse.block_diag((smooth*P+sparse.eye(n)*.01, sparse.csr_matrix((scene, scene))), format="csr")
    return eliminate(H+prior, np.array([1., local, strength])@block["g"], n)


def joint(parts, sigma):
    H = np.diag(1./np.square(sigma))+sum(z["H"] for z in parts)
    g = sum(z["g"] for z in parts)
    require(np.linalg.eigvalsh(H)[0] > 0 and np.isfinite(g).all(), "singular house adjustment")
    return np.linalg.solve(H, -g)


def shifted(v, c, part, delta):
    x = part["conditional"]@np.r_[1., delta]
    return replace(c, ctrl=c.ctrl+(basis(c, v.settings["step_seconds"])@x).reshape(-1, 3))


def guard_rows(v, c, delta, B, trial=None, *, revised=None):
    """Relinearize the visible arcs after translating the paint, on the original branches."""
    from ..review.ptz_geometry import residuals
    scale = v.w["metres"]
    cam = c if trial is None else trial
    for label, f, a, st in packets(v, field(v.w), c):
        if revised is not None:
            from ..review.ptz_house_edges import apply
            if label != "current":
                continue
            a, st = apply(revised, a, st)
        house = v.settings["house"]
        g = translated(f, house, delta, scale)
        names = np.array([0 if p["label"].partition(":")[0] == house else
                          1 if p["layer"] == "ice" else 2 if p["kind"] == 8 else 3
                          for p in f.paths.values()])[a["path"]]
        mark = names == 0
        if trial is None:
            old = np.zeros(len(st))
        else:
            from ..review.ptz_house_review import support_error
            xyz, tangent, _ = support(f, a, st, house)
            old = support_error(c, f, a, xyz, tangent)
            del xyz, tangent
        new = st.copy()
        if mark.any():
            part = {h:a[h][mark] for h in ("row","frame","path","station","keep","radius","uv","fixed")}
            old[mark] = abs(residuals(f, part, c, init=st[mark], guard_ring=True)["err"])
            new[mark] = residuals(g, part, cam, init=st[mark], guard_ring=True)["s"]
        mats = []
        for j, (A, y, w, is_ring) in enumerate(normal_rows(cam, g, a, new, B, v.settings, scale)):
            s = slice(j*ROW_BATCH, (j+1)*ROW_BATCH)
            n = len(names[s])
            fixed = a["fixed"][s]
            # The raw objective already contains both coordinates of every fixed point.
            # Use its radial change as a single guard rather than two independent tails.
            if fixed.any():
                i = np.flatnonzero(fixed)
                d = np.hypot(y[i], y[n:]).clip(1.e-9)
                take = sparse.csr_matrix((np.r_[np.ones(n), y[n:]/d],
                                           (np.r_[np.arange(n), i], np.arange(len(y)))), shape=(n,len(y)))
                take.data[take.indptr[i]] = y[i]/d
                A, y = take@A, take@y
            mats.append((A[:, :B.shape[1]], y))
        J = sparse.vstack([x for x,y in mats], format="csr")
        e = np.concatenate([y for x,y in mats])
        del mats
        if trial is None:
            old[~mark] = abs(e[~mark])
        accepted = ~house_centers(f)[a["path"]]
        if revised is not None:
            accepted &= mark
        yield J[accepted], e[accepted], old[accepted], names[accepted]


def guards(v, c, delta, B):
    """Smoothed tail guards by physical layer and by complete observation packet."""
    from scipy.special import expit
    for A, e, old, names in guard_rows(v, c, delta, B):
        for group in [-1, 0, 1, 2, 3]:
            which = np.arange(len(e)) if group == -1 else np.flatnonzero(names == group)
            if len(which) < 16:
                continue
            # The score includes both shoulder and tail. Its sign is positive for growth.
            levels = [.50, .95, .99] if group == 0 else [.95]
            if group in (2, 3):
                levels.insert(0, .50)
            if group in (0, 1, 2, 3) and (old[which] > 6.).sum() >= 8:
                levels.append(None)
            for p in levels:
                ref = old[which]
                level = 8. if p is None else np.quantile(ref, p)
                soft = .36 if p is None else np.clip(level*.06, .125, .32)
                keep = which[(ref > level-2.-4.*soft) | (abs(e[which]) > level-2.-4.*soft)]
                w = expit((old[keep]-level)/soft)
                norm = max(np.sum(w*(1-w))/soft, .0005*len(which))
                priority = .65 if p in (None, .50) else 1.
                if group == 0:
                    priority = 2. if p == .95 else .45
                if group == -1:
                    priority = 2.
                # Leave some margin for the nonlinear re-projection and for a
                # spread in the observed density close to the upper tail.
                margin = .024 if p == .95 else 0.
                yield A[keep], e[keep], w.sum()-norm*margin, level, soft, norm, priority


def guarded_step(v, c, delta, block, options, *, budget=.02, passes=12):
    """A damped SQP update of the continuous coefficients with soft material constraints."""
    from scipy.special import expit
    from scipy.sparse.linalg import splu
    B = basis(c, v.settings["step_seconds"])
    n = B.shape[1]
    if not (block["count"][1] or block["bands"]):
        return c
    anchor, local, strength, smooth = (options[k] for k in ("anchor", "local", "strength", "smooth"))
    A, R, C = block["H"]
    H = (1.+anchor)*A+local*R+strength*C
    Hx = H[:n,:n]+smooth*block["P"]+sparse.eye(n)*.01
    g = (np.array([1., local, strength])@block["g"])[:n]+H[:n,n:]@delta
    solver = splu(Hx.tocsc())
    free = solver.solve(-g)
    groups = list(guards(v, c, delta, B))
    if not groups:
        return replace(c, ctrl=c.ctrl+(B@free).reshape(-1,3))
    x = np.zeros(n)
    for _ in range(passes):
        values, normal, slack, offsets = [], [], [], []
        for J, y, base, level, width, scale, priority in groups:
            r = y-J@x
            offsets.append(r)
            z = expit((abs(r)-level)/width)
            values.append((z.sum()-base)/scale)
            normal.append(J.T@(-np.sign(r)*z*(1.-z)/(scale*width)))
            slack.append(budget/priority)
        L = np.array(normal)
        # Project the free step onto these soft inequalities in the full image Hessian.
        U = solver.solve(L.T.copy(order="F"))
        size = len(values)
        penalty = np.array(slack)**2/max(1., len(c.pts)*.35)
        Q = L@U+np.diag(penalty)
        from .ptz_limits import qp
        h = np.asarray(values)+L@(free-x)
        multipliers = qp(sparse.triu(sparse.csc_matrix((Q+Q.T)*.5)), -h,
                         -sparse.eye(size, format="csc"), np.zeros(size))
        step = free-U@multipliers-x
        if np.max(abs(B@step)) < 2.e-7:
            break
        # Re-evaluate the smoothed risks, since individual rows can enter
        # or leave the upper tail between quadratic subproblems.
        change = [q[0]@step for q in groups]
        descent = step@(Hx@(x-free))
        curvature = step@(Hx@step)
        old = np.maximum(values, 0.)**2
        alpha = 1.
        while alpha >= 1./128:
            risk = 0.
            for j, (_, _, base, level, width, scale, _) in enumerate(groups):
                e = abs(offsets[j]-alpha*change[j])
                score = (expit((e-level)/width).sum()-base)/scale
                risk += (max(score, 0.)**2-old[j])/penalty[j]
            if alpha*(2.*descent+alpha*curvature)+risk <= 0.:
                break
            alpha *= .5
        if alpha < 1./128:
            break
        x += alpha*step
    adjustment = (B@x).reshape(-1, 3)
    # Leave inactive legacy padding intact beyond the support of the first
    # and last exposed sensor rows.
    t = c.first+np.arange(len(c.ctrl))*c.dt
    reach = 2*c.dt+.5*abs(c.rig[37])
    adjustment[(t < c.time[0]-reach) | (t > c.time[-1]+reach)] = 0.
    return replace(c, ctrl=c.ctrl+adjustment)


def protect(v, c, trial, delta, block, options, *, revised=False):
    """Minimum-cost PTZ correction on refreshed normals for the residual tails that still grew."""
    from scipy.special import expit
    from scipy.sparse.linalg import splu
    from .ptz_limits import qp
    B = basis(c, v.settings["step_seconds"])
    n = B.shape[1]
    A, R, C = block["H"]
    H = (1.+options["anchor"])*A+options["local"]*R+options["strength"]*C
    solver = splu((H[:n, :n]+options["smooth"]*block["P"]+sparse.eye(n)*.01).tocsc())
    factors = []
    def constraints():
        yield from guard_rows(v, c, delta, B, trial=trial)
        if revised:
            from ..review.ptz_house_edges import edge_file
            evidence = replay.arrays(edge_file(v))
            yield from guard_rows(v, c, delta, B, trial=trial, revised=evidence)

    for J, e, old, names in constraints():
        for group in (-1, 0, 1, 2, 3):
            ix = np.arange(len(e)) if group < 0 else np.flatnonzero(names == group)
            if len(ix) < 16:
                continue
            ref = old[ix]
            for p in ([.95, .50] if group == 0 else [.95]):
                level = np.quantile(ref, p)
                width = np.clip(level*.025, .075, .22)
                # Rows far below the quantile occupy their original ranks.
                keep = ix[abs(e[ix]) > level-3.-5.*width]
                rank = p*(len(ix)-1)-(len(ix)-len(keep))
                if 0 <= rank and len(keep) > 1:
                    factors.append((J[keep], e[keep], level, width, rank/(len(keep)-1), None))
            if (ref > 6.).sum() >= 16:
                keep = ix[(ref > 4.) | (abs(e[ix]) > 4.)]
                factors.append((J[keep], e[keep], 8., .30, None, expit((old[keep]-8.)/.30).sum()))
    if not factors:
        return trial
    x = np.zeros(n)
    for _ in range(9):
        normal, growth = [], []
        for L, y, ref, width, fraction, count in factors:
            r = y-L@x
            values = abs(r)
            level = ref if fraction is None else np.quantile(values, fraction)
            w = expit((values-level)/width)
            density = w*(1.-w)
            mass = max(density.sum(), 1.e-8)
            growth.append((w.sum()-count)*width/max(mass, 1.) if fraction is None
                          else level-ref+.025)
            normal.append(L.T@(-np.sign(r)*density/mass))
        if max(growth) < .002:
            break
        M = np.array(normal)
        U = solver.solve(M.T.copy(order="F"))
        Q = M@U
        m = len(growth)
        mu = qp(sparse.triu(sparse.csc_matrix((Q+Q.T)*.5+np.eye(m)*1.e-8)),
                -np.asarray(growth), -sparse.eye(m), np.zeros(m))
        x -= .65*(U@mu)
    correction = (B@x).reshape(-1, 3)
    t = c.first+np.arange(len(c.ctrl))*c.dt
    reach = 2*c.dt+.5*abs(c.rig[37])
    correction[(t < c.time[0]-reach) | (t > c.time[-1]+reach)] = 0.
    return replace(trial, ctrl=trial.ctrl+correction)


def increases(records):
    return np.array([r["trial_p95"]-r["base_p95"] for r in records])


def needs_correction(records):
    return any(q > (0. if r["group"] in ("all", "house") else .01)
               for q, r in zip(increases(records), records))


def risk(records):
    positive = np.maximum(increases(records), 0.)
    return np.linalg.norm(positive)+max(positive, default=0.)


def accept_change(first, second, before, after):
    if risk(second) >= risk(first):
        return False
    for a, b in zip(first, second, strict=True):
        if b["group"] == "house" and b["trial_p95"] > max(a["base_p95"], a["trial_p95"])+.001:
            return False
    if len(after["contour_frame"]):
        med = lambda x: np.median(abs(x[:, 0]))
        if med(after["contour_after"]) > max(med(before["contour_after"]), med(before["contour_before"]))+.05:
            return False
    return True


def solve_shot(v, delta):
    from ..review.ptz_house_review import grouped
    block = equations(v)
    c = v.camera()
    options = v.settings["options"][v.mount]
    trial = guarded_step(v, c, delta, block, options)
    if trial is c:
        return trial, "unchanged"
    first, a = grouped(v, c, trial, delta, detail=False)
    if needs_correction(first):
        revised = any(r["layer"] == "revised" and r["trial_p95"] > r["base_p95"] for r in first)
        alt = protect(v, c, trial, delta, block, options, revised=revised)
        second, b = grouped(v, c, alt, delta, detail=False)
        if accept_change(first, second, a, b):
            return alt, "protected"
    return trial, "joint"


def parameter_packet(v, trial, mode, delta):
    return dict(pts=trial.pts, time=trial.time, dt=trial.dt, first=trial.first, rig=trial.rig, ctrl=trial.ctrl,
                source=v.w["source_sha256"], origin=v.camera_sha, tb=v.w["tb"], mount=v.mount,
                field=v.w["field"], depth_mm=v.w.get("marking_depth_mm", 0.), house=v.settings["house"],
                delta_cm=delta, mode=mode, bands=digest(v.raw), normal=digest(normal_file(v)))


def load_trial(v, path):
    """Restore a paired camera and field. Reject other clocks, rigs or paint editions."""
    with np.load(path) as z:
        delta = z["delta_cm"]
        c = v.camera()
        trial = replace(c, ctrl=z["ctrl"])
        require(trial.ctrl.shape == c.ctrl.shape and np.isfinite(trial.ctrl).all() and delta.shape in ((3,), (7,))
                and np.isfinite(delta).all(), "trial parameters")
        expected = parameter_packet(v, trial, str(z["mode"]), delta)
        require(all(np.array_equal(z[h], value) for h, value in expected.items()), "trial binding")
    return translated(field(v.w), v.settings["house"], delta, v.w["metres"]), trial


def parameters(vs, cfg):
    parts = [condense(equations(v), **cfg["options"][v.mount]) for v in vs]
    if cfg.get("translation_control"):
        require(cfg.get("fit_radii"), "matched control requires radius columns")
        fixed = [dict(H=r["H"][:3, :3], g=r["g"][:3]) for r in parts]
        return np.r_[joint(fixed, cfg["control_sigma"][:3]), np.zeros(4)]
    return joint(parts, cfg["control_sigma"])


def write_trial(v, delta, dest, choice=None):
    trial, mode = solve_shot(v, delta) if choice is None else choice
    path = dest/(v.name+".npz")
    save(path, **parameter_packet(v, trial, mode, delta))
    return dict(sha256=digest(path), mode=mode)


def input_key(specpath, cfgpath, all_views):
    root = specpath.resolve().parent
    extra = {}
    if "edge_control" in read(cfgpath):
        from ..review import ptz_house_edges as edges, ptz_house_review as review
        extra["edge_code"] = digest(Path(edges.__file__))
        extra["review_code"] = digest(Path(review.__file__))
    if "print_control" in read(cfgpath):
        from ..review import ptz_house_print as paint
        extra["print_code"] = digest(Path(paint.__file__))
    return dict(**extra, spec=digest(specpath), recipe=digest(cfgpath), job=digest(root/read(specpath)["job"]),
                code=digest(Path(__file__)), policy=digest(root/"ptz_grazing.json"),
                cameras={v.name:v.camera_sha for v in all_views})


def run(args):
    from ..review.ptz_house_review import validate
    spec, cfg = read(args.spec), read(args.house_fit)
    root = args.spec.resolve().parent
    data = AssetStore(Path.cwd()).data
    qa = (data/"events"/root.name/"qa").resolve()
    out = (data/args.out).resolve()
    require(cfg["schema"] == "rinkspace.ptz-house/1" and args.stage in ("all","normals","fit","replay")
            and out.parent == qa and qa.is_relative_to(data) and Path(cfg["previous"]).name == cfg["previous"]
            and cfg["previous"] != out.name and out.name not in ("..",".git"), "house recipe or data root")
    require(args.workers > 0 and cfg["step_seconds"] > 0 and cfg["motion_px"] > 0 and
            cfg["programmes"] and not set(cfg["programmes"]).intersection(cfg["registered"]), "house scope")
    require(len(cfg["control_sigma"]) == (7 if cfg.get("fit_radii") else 3)
            and np.all(np.array(cfg["control_sigma"]) > 0.), "invalid translation or radius priors")
    out.mkdir(parents=True, exist_ok=True)
    source = out
    if "edge_control" in cfg:
        edge = cfg["edge_control"]
        source = (qa/edge["parent"]).resolve()
        require(source.parent == qa and source.name == edge["parent"] and source != out and
                0 < edge["max_aspect"] < 1. and digest(source/"fit.json") == edge["fit_sha256"] and
                read(source/"fit.json")["inputs"] == digest(source/"inputs.json"), "invalid edge reference")
    primary = [replace(v, out=out) for v in views(root, spec, cfg, source)]
    transfer = [replace(v, out=out) for v in views(root, spec, cfg, source, registered=True)]
    all_views = primary+transfer
    if "print_control" in cfg:
        require("edge_control" in cfg and set(cfg["print_control"]["rescan"]) <= {v.name for v in transfer},
                "unknown scan scope")
    require(len({v.name for v in all_views}) == len(all_views), "duplicate programme or shot")
    inputs = input_key(args.spec, args.house_fit, all_views)
    index = out/"inputs.json"
    if index.exists():
        saved = read(index)
        if args.stage == "replay" and "edge_control" not in cfg:
            # Reprojection reads sealed coefficients and checks the full fit manifest.
            # A new solver revision still requires a fresh directory for fitting.
            inputs["code"] = saved["code"]
        require(args.resume and saved == inputs, "changed house experiment")
    else:
        require(args.stage in ("all","normals") and not any(out.iterdir()), "choose an empty experiment folder")
        save_json(index, inputs)
    dest = out/"parameters"
    with ThreadPoolExecutor(args.workers) as pool:
        if args.stage in ("all", "normals"):
            list(pool.map(build, all_views))
            if args.stage == "normals":
                return 0
        delta = parameters(all_views if cfg.get("translation_control") else primary, cfg)
        if args.stage in ("all", "fit"):
            dest.mkdir(exist_ok=True)
            # A matched radius control uses the same programme pool as the free radii.
            records = list(pool.map(lambda v:write_trial(v, delta, dest), all_views))
            save_json(out/"fit.json", dict(inputs=digest(index), delta_cm=delta.tolist(),
                                            shots=dict(zip((v.name for v in all_views), records))))
        if args.stage in ("all", "replay"):
            validate(all_views, out, pool, delta)
    return 0
