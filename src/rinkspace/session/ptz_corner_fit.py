"""Controlled lane-stripe and continuous camera trial, leaving registered cameras untouched."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse

from . import ptz_house_fit as house
from ..review import ptz_house_corners as corners, ptz_house_depth as depth
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def design(kx, kz, station):
    """Linearized shift in cm, end-to-end difference in cm, apparent height in mm."""
    return np.column_stack((kx, kx*(station-.5), kz))


def profile(rows):
    groups, inverse, counts = np.unique([r["name"] for r in rows], return_inverse=True, return_counts=True)
    get = lambda k: np.array([float(r[k]) for r in rows])
    A = design(get("kx"), get("kz"), get("station"))
    y = get("relative")
    require(np.isfinite(A).all() and np.isfinite(y).all() and len(groups) > 1, "insufficient controls")
    # Same total precision per shot, independent of window length or broadcast frame repetition.
    weights = 1./counts[inverse]
    fits = {}
    for label, cols in (("position", [0]), ("elevation", [2]), ("both", [0, 2]), ("all", [0, 1, 2])):
        delta = np.zeros(3)
        delta[cols] = depth.regression(A[:, cols], y, weights)[0]
        fits[label] = delta
    return A, y, weights, fits


def cross_terms(g, c, a, st, B, label, scale):
    """Restore just the missing scene columns. The old normal matrix already has the PTZ part."""
    ids = [i for i, p in enumerate(g.paths.values()) if p["label"] == label]
    ii = np.flatnonzero(np.isin(a["path"], ids))
    size = B.shape[1]
    if not len(ii):
        return np.zeros((size, 3)), np.zeros((3, 3)), np.zeros(3), 0
    require(len(ids) == 1, "ambiguous transverse material")
    xyz, tan = g.at(g.keys[ids[0]], st[ii])
    uv, time, ctrl, _, jac = house.response(c, g, a["frame"][ii], xyz, np.zeros(len(ii)), scale)
    normal = -depth.anchors.normalize(np.einsum("nij,nj->ni", jac, tan))
    fixed = a["fixed"][ii]
    normal[fixed] = [1., 0.]
    j = np.r_[np.arange(len(ii)), np.flatnonzero(fixed)]
    normal = np.vstack((normal, np.tile([0., 1.], (fixed.sum(), 1))))
    ptz = house.local_design(c, time[j], np.einsum("ni,nij->nj", normal, ctrl[j]), B)
    world = np.einsum("ni,nij->nj", normal, jac[j])/scale
    X = design(world[:, 0]*.01, world[:, 2]*.001, st[ii[j]])
    y = np.sum(normal*(a["uv"][ii]-uv)[j], axis=1)
    weight = a["weight"][ii[j]]
    robust = weight**2/np.hypot(1., y*weight/2.)
    W = X*robust[:, None]
    return ptz.T@W, X.T@W, -W.T@y, len(ii)


def equations(v, spec, parent):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    raw = arrays(parent/"native"/(v.name+".npz"))
    require(str(raw["normal"]) == digest(house.normal_file(v)) and str(raw["camera"]) == v.camera_sha
            and np.array_equal(c.pts[raw["idx"]], raw["pts"]), "different normal or native evidence")
    block = house.equations(v)
    B = house.basis(c, v.settings["step_seconds"])
    n = B.shape[1]
    P = block["P"]
    require(P.shape == (n, n), "changed PTZ spacing")
    anchor, ring, contour = [q[:n, :n] for q in block["H"]]
    # Match the house solve's displacement trust term. R3 stays fixed in both controls.
    K = 2.*anchor+ring+contour+P+sparse.eye(n)*.01
    b = block["g"][:, :n].sum(axis=0)
    cross, H, rhs, total = np.zeros((n, 3)), np.zeros((3, 3)), np.zeros(3), 0
    for _, edition, a, st in house.packets(v, g, c):
        edition.core.motion_projection_threads = 1
        L, R, h, count = cross_terms(edition, c, a, st, B, spec["transverse"][0], v.w["metres"])
        cross += L
        H += R
        rhs += h
        total += count
    mat = sparse.bmat([[K, sparse.csr_matrix(cross)], [sparse.csr_matrix(cross.T), sparse.csr_matrix(H)]],
                      format="csr")
    result = house.eliminate(mat, np.r_[b, rhs], n)
    result.update(anchors=int(block["count"].sum()), stripe=total)
    return result


def shifted_xyz(xyz, station, delta, scale):
    out = xyz.copy()
    out[:, 0] += (.01/scale)*(delta[0]+delta[1]*(station-.5))
    out[:, 2] += (.001/scale)*delta[2]
    return out


def statistics(values):
    values = np.asarray(values)
    require(np.isfinite(values).all() and len(values), "nonfinite comparison")
    return dict(n=len(values), signed=np.median(values), mad=np.median(abs(values)),
                p95=np.percentile(abs(values), 95), worst=max(abs(values)))


def replay_points(v, g, c, a, station, z, spec):
    """Same native measurements for each model. Only the source observations supply the controls."""
    ids = depth.paths(g, spec)
    retained = z["state"] == 2
    ii = z["take"][retained]
    require(np.array_equal(a["row"][ii], z["row"][retained]), "source row identity changed")
    sel = np.isin(a["path"][ii], ids[[0, 1, 2, 3, 16]])
    take = ii[sel]
    frame = a["frame"][take]
    path = a["path"][take]
    s = station[take]
    offset = z["offset"][retained][sel]*.01
    use = (z["flags"][:, 2] >= 5) & (z["flags"][:, 0] == 1) & (z["grid"][:, 1] == 0)
    fr, _, address = z["grid"][use].T
    n = len(frame)
    frame = np.r_[frame, fr]
    s = np.r_[s, depth.STATIONS[address]]
    path = np.r_[path, np.full(len(fr), ids[4], dtype=int)]
    if not len(frame):
        return
    xyz, t = np.empty((len(frame), 3)), np.empty((len(frame), 3))
    for k in np.unique(path):
        mask = path == k
        xyz[mask], t[mask] = g.at(g.keys[k], s[mask])
    p = c.project(g.core, frame, xyz, jac=True)
    require(not p["status"].any(), "failed working projection")
    normal = depth.anchors.normalize(np.einsum("nij,nj->ni", p["jacobian_xyz"], t))
    y = np.sum(normal[:n]*(a["uv"][take]-p["uv"][:n]), axis=1)+offset
    prof = z["profile"][use]*.01
    y = np.r_[y, prof[:, 0]]
    valid = np.ones(len(y), bool)
    if len(fr):
        xy = p["uv"][n:]+y[n:, None]*normal[n:]
        d, _ = depth.alternatives(g, c, ids[4], fr, xy)
        good = ~((d < np.maximum(3., .5*prof[:, 3])) & (d < abs(y[n:])))
        valid[n:] = good & (np.bincount(fr[good], minlength=len(c.pts))[fr] >= 5)
    groups = {"R3": ids[:2], "F2": ids[2:4], "B1": ids[16:17], "bar": ids[4:5]}
    return frame, xyz, s, normal, y, p["uv"], {k: valid & np.isin(path, group) for k, group in groups.items()}


def clock_probe(g, c, a, st):
    """Test image travel at every exposure and halfway to the next using real nearby points."""
    first = np.full(len(c.pts), len(st), int)
    np.minimum.at(first, a["frame"], np.arange(len(st)))
    valid = np.flatnonzero(first < len(st))
    require(len(valid), "shot without camera support")
    frame = np.arange(len(c.pts))
    k = valid.searchsorted(frame).clip(0, len(valid)-1)
    idx = first[valid[k]]
    x = np.empty((len(frame), 3))
    for pid in np.unique(a["path"][idx]):
        take = a["path"][idx] == pid
        x[take] = g.at(g.keys[pid], st[idx[take]])[0]
    times = np.sort(np.r_[c.time, .5*(c.time[:-1]+c.time[1:])])
    ids = np.repeat(frame, 2)[:-1]
    uv = c.project(g.core, ids, x[ids], times=times)
    require(not uv["status"].any(), "unsupported clock probe")
    return ids, x[ids], times, uv["uv"]


def board_hits(g, c, frame, uv):
    """Test point-in-projected-board, excluding segments behind the camera or crossing a depth pole."""
    layers = {p["label"]: k for k, p in g.paths.items() if p["layer"] == "board"}
    s = np.linspace(0., g.period, 4097)
    xyz = np.vstack([g.exact(layers[tag], s) for tag in ("board.bottom", "board.top")])
    hit = np.zeros(len(frame), bool)
    for j in np.unique(frame):
        select = np.flatnonzero(frame == j)
        p = c.project(g.core, np.full(len(xyz), j), xyz)
        foot, top = p["uv"].reshape(2, len(s), 2)
        valid = (p["status"].reshape(2, len(s)) == 0).all(0)
        cells = np.stack([foot[:-1], foot[1:], top[1:], top[:-1]], axis=1)
        quad = cells[valid[:-1] & valid[1:]]
        if not len(quad):
            continue
        lo, hi = quad.min(1), quad.max(1)
        for i in select:
            mask = (lo <= uv[i]).all(1) & (hi >= uv[i]).all(1)
            a = quad[mask]-uv[i]
            cross = a[:, :, 0]*np.roll(a[:, :, 1], -1, axis=1)-a[:, :, 1]*np.roll(a[:, :, 0], -1, axis=1)
            hit[i] = np.any((cross >= 0).all(1) | (cross <= 0).all(1))
    return hit


def conflicts(v, g, c, a, station, z, spec):
    """Report risks in the confirmed B1 rows without modifying their identity or weight."""
    pid = depth.paths(g, spec)[16]
    use = (z["state"] == 2) & (a["path"][z["take"]] == pid)
    i = z["take"][use]
    if not len(i):
        return []
    frame = a["frame"][i]
    xyz, t = g.at(g.keys[pid], station[i])
    p = c.project(g.core, frame, xyz, jac=True)
    n = depth.anchors.normalize(np.einsum("nij,nj->ni", p["jacobian_xyz"], t))
    xy = a["uv"][i]+z["offset"][use, None]*.01*n
    error = np.sum((xy-p["uv"])*n, axis=1)
    m = np.flatnonzero(abs(error) > 10.)
    if not len(m):
        return []
    d, who = depth.alternatives(g, c, pid, frame[m], xy[m])
    on_board = board_hits(g, c, frame[m], xy[m])
    rows = []
    for k, j in enumerate(m):
        label = g.paths[g.keys[who[k]]]["label"] if who[k] >= 0 else ""
        rows.append(dict(name=v.name, mount=v.mount, pts=int(c.pts[frame[j]]), row=int(a["row"][i[j]]),
                         x=xy[j, 0], y=xy[j, 1], projected_x=p["uv"][j, 0], projected_y=p["uv"][j, 1],
                         residual=error[j], board=int(on_board[k]), rival=label, rival_px=d[k],
                         closer=int(d[k] < 3.)))
    return rows


def rig_checks(views, spec, settings, path, rows, source):
    """Re-read with each additional recorded rig, starting at the same wall-only seed."""
    by_name = {v.name: v for v in views}
    result = []
    for window in settings["windows"]:
        name = str(window["anchor"])
        selected = [r for r in rows if r["source"] == "broadcast" and r["name"] == name]
        if not selected:
            continue
        mounts = settings["mounts"][window["mount"]]
        view = by_name[mounts[0]]
        g = field(view.w)
        g.core.motion_projection_threads = 1
        z = arrays(path/(name+".npz"))
        pts = z["pts"]
        grid = corners.layout(g, spec, settings, view.w["metres"])
        ref = corners.panels(g, settings["print_paths"])
        im = corners.decode(source, pts, settings["tb"], settings["duration"])
        for head in mounts[1:]:
            rig = by_name[head].camera().rig
            initial = corners.initialise(g, rig, np.array(window["seed"]), ref[::10, :3], z["transform"])
            c, (idx, _, _, _, xy, distance, _) = corners.wall_fit(g, rig, initial, pts, settings["tb"], ref, im)
            for row in selected:
                j, tag = int(row["frame"]), row["tag"]
                require(pts[j] == int(row["pts"]), "rig probe on another PTS")
                sel = idx == j
                ok = sel.sum() >= 120 and np.ptp(xy[sel, 0]) >= 700. and np.median(abs(distance[sel])) <= 2.
                values, refs = corners.measures(g, c, j, im[j], window["exclude"]+settings["hud"], *grid)
                alt = corners.local_test(values, tag, refs)
                result.append(dict(name=name, head=head, pts=pts[j], tag=tag, wall=int(ok),
                                   usable=int(ok and bool(alt)), default=row["observed"], adjusted=row["relative"],
                                   new=alt.get("observed"), relative=alt.get("relative")))
    return result


def replay(v, block, modes, spec, parent):
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    _, _, a, st = next(house.packets(v, g, c))
    z = arrays(parent/"native"/(v.name+".npz"))
    samples = replay_points(v, g, c, a, st, z, spec)
    idx, x, times, p = clock_probe(g, c, a, st)
    base = dict(name=v.name, mount=v.mount, programme=v.pg)
    summary, clock = [], []
    errors = {}
    for mode, delta in modes.items():
        cam = c if mode == "working" else house.shifted(v, c, block, delta)
        q = cam.project(g.core, idx, x, times=times)
        require(not q["status"].any(), "lost exposure or midpoint")
        d = np.linalg.norm(q["uv"]-p, axis=1)
        clock.append(dict(base, mode=mode, frames=len(d[::2]), frame_max=d[::2].max(),
                          middle=len(d[1::2]), middle_max=d[1::2].max(initial=0.)))
        if samples is None:
            continue
        frame, xyz, s, normal, y, original, groups = samples
        points = xyz.copy()
        use = groups["bar"]
        points[use] = shifted_xyz(xyz[use], s[use], delta, v.w["metres"])
        result = cam.project(g.core, frame, points)
        require(not result["status"].any(), "lost original material")
        errors[mode] = y-np.sum(normal*(result["uv"]-original), axis=1)
    peaks = []
    if samples is not None:
        for material, select in groups.items():
            if not select.any():
                continue
            take = np.flatnonzero(select)
            for mode, err in errors.items():
                i = take[abs(err[take]).argmax()]
                summary.append(dict(base, mode=mode, material=material, pts=int(c.pts[frame[i]]),
                                    **statistics(err[take])))
            # Keep the worst baseline exposure and largest deterioration in each shot reproducible.
            for role, values in (("baseline", abs(errors["working"])),
                                 ("increase", abs(errors["joint"])-abs(errors["control"]))):
                i = take[values[take].argmax()]
                peaks.append(dict(base, role=role, material=material, pts=int(c.pts[frame[i]]),
                                  x=original[i, 0], y=original[i, 1],
                                  **{k: float(err[i]) for k, err in errors.items()}))
    return summary, clock, peaks, conflicts(v, g, c, a, st, z, spec)


def compare(rows, modes):
    result = []
    for name in sorted({r["name"] for r in rows}):
        rr = [r for r in rows if r["name"] == name]
        for tag in ("all", "bar0", "bar2"):
            sel = [r for r in rr if tag == "all" or tag == r["tag"]]
            if not sel:
                continue
            def values(key):
                return np.array([float(r[key]) for r in sel])
            X = design(values("kx"), values("kz"), values("station"))
            for mode, delta in modes.items():
                result.append(dict(name=name, source=rr[0]["source"], mount=rr[0]["mount"],
                                   tag=tag, mode=mode, exposures=len({r["pts"] for r in sel}),
                                   observed=np.median(values("observed")), predicted=np.median(values("predicted")),
                                   **statistics(values("relative")-X@delta)))
    return result


def run(views, spec, settings, parent, evidence, workers):
    out = (evidence/"verification").resolve()
    require(out.parent == evidence and out.name == "verification", "invalid verification output")
    out.mkdir(exist_ok=True)
    key = dict(measurements=digest(evidence/"observations.json"), fit=digest(Path(__file__)),
               house=digest(Path(house.__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        result = read(receipt)
        require(result["key"] == key and all(digest(out/k) == sha for k, sha in result["hashes"].items()),
                "corner trial changed")
        print("verified corner replay", result["exposures"], result["midpoints"], flush=True)
        return 0
    rows = [r for r in corners.read_rows(evidence/"readings.csv") if r.get("relative") and int(r["supported"])]
    X, y, w, fits = profile(rows)
    with ThreadPoolExecutor(workers) as pool:
        blocks = list(pool.map(lambda v: equations(v, spec, parent), views))
        # Differential observations are relative to the two measured depth controls, so the
        # first-order common camera motion cancels. Keep one unit of precision per shot.
        H = sum(q["H"] for q in blocks)
        rhs = sum(q["g"] for q in blocks)
        require(np.linalg.eigvalsh(H).min() > 0., "singular transverse trial")
        native = np.linalg.solve(H, -rhs)
        joint = np.linalg.solve(H+X.T@(w[:, None]*X), X.T@(w*y)-rhs)
        modes = dict(working=np.zeros(3), control=np.zeros(3), local=fits["all"], joint=joint)
        print("native and joint", native, joint, "local", fits["all"], flush=True)
        checks = list(pool.map(lambda v, b: replay(v, b, modes, spec, parent), views, blocks))
    checksheets = ("replay.csv", "clock.csv", "peaks.csv", "conflicts.csv")
    source = parent.parents[4]/"media"/"originals"/settings["source"]
    require(source.is_file(), "broadcast not found")
    csv_file(out/"rigs.csv", rig_checks(views, spec, settings, evidence, rows, source))
    for i, path in enumerate(checksheets):
        csv_file(out/path, [r for item in checks for r in item[i]])
    csv_file(out/"cases.csv", compare(rows, dict(**fits, joint=joint, working=modes["working"])))
    clock = [r for _, clocks, _, _ in checks for r in clocks if r["mode"] == "joint"]
    n = sum(r["frames"] for r in clock)
    mid = sum(r["middle"] for r in clock)
    require(n == read(parent/"summary.json")["totals"]["exposures"] and mid == n-len(views),
            "incomplete clock")
    save_json(receipt, dict(key=key, hashes={k: digest(out/k) for k in (*checksheets, "cases.csv", "rigs.csv")},
                            held_out=0, shots=len(views), programmes=len({v.pg for v in views}),
                            anchors=sum(q["anchors"] for q in blocks), stripe=sum(q["stripe"] for q in blocks),
                            exposures=n, midpoints=mid, local_rows=len(rows), local_shots=len({r["name"] for r in rows}),
                            units=["X_cm", "end_difference_cm", "apparent_z_mm"],
                            parameters={k: val.tolist() for k, val in dict(**fits, native=native, joint=joint).items()}))
    print("corner replay", len(rows), n, mid, flush=True)
    return 0
