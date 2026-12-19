"""Joint panel and continuous-PTZ trial using the accepted full control normals."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import ptz_arc_scale as arc, ptz_convergence as base, ptz_house_fit as house
from . import ptz_house_local as local, ptz_panel_shape as prior
from ..review import ptz_material_audit as material, ptz_panel_join as obs, ptz_panel_shape as panel
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import Camera, digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def setup(v, out):
    c, g = v.camera(), field(v.w)
    g.core.motion_projection_threads = 1
    b = arrays(out.parent/"convergence"/"conditioned"/(v.name+".npz"))
    return g, c, base.adjusted(c, v.w["metres"], b, np.zeros(4)), b


def scan(v, out, plan, config):
    g, _, cm, _ = setup(v, out)
    idx = obs.chart(g, cm, v.w["metres"], plan, config)[0]
    if not len(idx):
        return []
    file = out/"scans"/(v.name+".npz")
    key = dict(pts=cm.pts[idx], camera=v.camera_sha, source=v.w["source_sha256"],
               mask=v.w["mask_sha256"], field=v.w["field"], control=digest(out.parent/"convergence"/"conditioned"/file.name),
               schedule=str((plan, config["seam"], config["heights_m"])),
               sampler=local.source_key(obs.capture, obs.chart, panel.tr.strip, panel.edges.footprint,
                                        panel.frames, panel.edges.occlusions, panel.screen, panel.surface, panel.Plane))
    if not file.exists():
        house.save(file, **{**key, **obs.capture(v, g, cm, plan, config)})
    data = arrays(file)
    require(all(np.array_equal(data[k], val) for k, val in key.items()), "stale seam readings")
    return [dict(name=v.name, pg=v.pg, mount=v.mount, **r) for r in obs.measurements(data)]


# Scalar corrections in millimetres over the entire panel height. For each pair
# the first coefficient applies at the left and the second at the right.
PARAMS = ("left_linear", "right_linear", "left_shear", "right_shear", "left_normal", "right_normal",
          "left_x", "right_x", "down", "height")
FITS = {"ptz": (), "linear": (0, 1), "split": (2, 3), "graded": (1, 2, 3), "depth": (4, 5),
        "mixed": (2, 3, 4, 5), "installed": (2, 3, 6, 7, 8, 9)}
MODES = ("working", "control", *FITS)
VERTICAL = ("left", "right", "qr_left", "qr_right")


def offsets(plane, sz, m, plan, config):
    """A continuous printed surface in the developed (right, down, normal) chart."""
    u, v = plane.local(sz).T
    at = plan["seams_m"][config["seam"]]
    half = config["transition_half_m"]
    t = prior.bracket(u*(-plane.axes[0, 0]*m), at-half, at+half)
    basis = np.zeros((len(sz), 3, len(PARAMS)))
    linear = np.c_[1.-u, u]
    local_pair = np.c_[1.-t, t]*(v[:, None]-.5)
    basis[:, 0, :2] = linear*(v[:, None]-.5)
    basis[:, 0, 2:4] = local_pair
    basis[:, 2, 4:6] = local_pair
    basis[:, 0, 6:8] = linear
    basis[:, 1, 8] = 1.
    basis[:, 1, 9] = v-.5
    return basis/(m*1000.)


def axes(g, sz):
    d = np.array([1.e-5, 0.])
    right = (panel.surface(g, sz-d)-panel.surface(g, sz+d))/2.e-5
    down = np.broadcast_to([0., 0., -1.], right.shape)
    return np.stack([right, down, np.cross(down, right)], axis=2)


def deform(g, sz, basis, d):
    move = basis@d
    return panel.surface(g, sz-move[:, :2])+axes(g, sz)[:, :, 2]*move[:, 2:]


def select(g, a, label):
    ids = np.array([k.split("::")[0].split("/")[-1] == label for k in g.keys])
    return np.flatnonzero(ids[a["path"]])


def locations(g, pid, station, plan):
    sz = np.empty((len(pid), 2))
    part = np.empty(len(pid), dtype="U16")
    for k in np.unique(pid):
        key = g.keys[k]
        path = g.paths[key]
        take = pid == k
        vertices = np.asarray(path["vertices"])
        for d in range(2):
            sz[take, d] = np.interp(station[take], path["knots"], vertices[:, d])
        if key.endswith("."+plan["frame"].split(".")[-1]):
            require(len(vertices) == 5 and np.allclose(vertices[0], vertices[-1])
                    and vertices[1, 0] < vertices[0, 0] and vertices[2, 1] < vertices[1, 1], "QR orientation")
            seg = np.searchsorted(path["knots"][1:-1], station[take], side="right")
            part[take] = np.array(["qr_top", "qr_right", "qr_bottom", "qr_left"])[seg]
        else:
            part[take] = "letters" if ".print." in key else key.split(".")[-1].split("_")[0]
    return sz, part


def original(v, g, c, a, st, use, plan, config, batch):
    m = v.w["metres"]
    plane = panel.Plane.create(g, plan["instance"])
    pid, j = a["path"][use], a["frame"][use]
    sz, part = locations(g, pid, st[use], plan)
    uv, n, _, xyz, status = material.geometry(g, c, pid, st[use], j)
    # Original rows use the solver's subdivided chords. Carry their small sagitta
    # through every trial so that an infinitesimal update cannot move the baseline.
    require(not status.any() and np.max(np.linalg.norm(panel.surface(g, sz)-xyz, axis=1))*m < .0002,
            "changed unrolled path")
    return SimpleNamespace(batch=batch, g=g, j=j, sz=sz, part=part, n=n, xyz=xyz, uv=a["uv"][use],
                           weight=a["weight"][use], fixed=a["fixed"][use],
                           basis=offsets(plane, sz, m, plan, config))


def transects(v, g, c, cm, data, plan, config):
    """Use exactly the direct transects admitted in the panel comparison, including short usable spans."""
    m, label = v.w["metres"], plan["instance"]
    _, _, cuts = prior.signals(v, g, c, cm, plan, label, data)
    if not len(cuts):
        return None
    plane = panel.Plane.create(g, label)
    pattern = panel.sections(g, plane, label, plan, m)
    sections, sz, dim, _, _ = pattern
    j, code, h = cuts[:, :3].astype(int).T
    idx, inv = np.unique(j, return_inverse=True)
    uv, slope, _, _ = panel.geometry(g, c, pattern, idx, m)
    normals = np.empty((len(cuts), 2))
    normals[np.arange(len(cuts)), dim[h]] = 1.
    normals[np.arange(len(cuts)), 1-dim[h]] = -slope[inv, h]
    return SimpleNamespace(g=g, j=j, sz=sz[h], part=np.array(list(sections))[code],
                           n=normals, xyz=panel.surface(g, sz[h]), uv=uv[inv, h], error=cuts[:, 7],
                           basis=offsets(plane, sz[h], m, plan, config))


def incidence(row):
    """One zero-sum differential per exposure and upright. No independent vote per transect."""
    rr, cc, vv = [], [], []
    count = 0
    for part in VERTICAL:
        use = np.flatnonzero(row.part == part)
        for j in np.unique(row.j[use]):
            ii = use[row.j[use] == j]
            y = row.uv[ii, 1]
            v = y-y.mean()
            require(len(v) >= 2 and np.ptp(y) > 0., "collapsed upright")
            rr.extend([count]*len(v))
            cc.extend(ii)
            vv.extend(v*(np.ptp(y)/(v@v)))
            count += 1
    return sparse.csr_matrix((vv, (rr, cc)), shape=(count, len(row.j)))


def design(row, camera, m, B, idx, normals):
    _, t, jc, _, spatial = house.response(camera, row.g, row.j, row.xyz, np.zeros(len(row.j)), m)
    ptz = house.local_design(camera, t[idx], np.einsum("ni,nij->nj", normals, jc[idx]), B)
    full = spatial@axes(row.g, row.sz)@row.basis
    return ptz, np.einsum("ni,nij->nj", normals, full[idx])


def project(row, camera, d):
    xyz = row.xyz
    if np.any(d):
        xyz = xyz+(deform(row.g, row.sz, row.basis, d)-panel.surface(row.g, row.sz))
    q = camera.project(row.g.core, row.j, xyz)
    require(not q["status"].any() and np.isfinite(q["uv"]).all(), "lost panel measurement")
    return q["uv"]


def factors(row, c, cm, m, B):
    """Restore the single scene contribution on the original weights. The extra PTZ trust stays fixed."""
    ii = np.r_[np.arange(len(row.j)), np.flatnonzero(row.fixed)]
    n = row.n.copy()
    n[row.fixed] = [1., 0.]
    n = np.vstack([n, np.tile([0., 1.], (row.fixed.sum(), 1))])
    zero = np.zeros(len(PARAMS))

    def residual(camera):
        return np.sum(n*(row.uv-project(row, camera, zero))[ii], axis=1)

    w = row.weight[ii]
    return (*design(row, c, m, B, ii, n), residual(cm), w*w/np.hypot(1., residual(c)*w*.5))


def restored(v, g, c, cm, b, folder, spec, risk, plan, config):
    """Restore the accepted normal system, including the archive's own glyph paths and stations."""
    K, rhs, _ = material.control_system(v)
    B = house.basis(c, v.settings["step_seconds"])
    choices = arc.decisions(v, folder/"identity", risk)
    total, added = 0, 0
    rows = []

    def revise(sign, gf, pkt, s):
        nonlocal K, rhs
        if len(s):
            item = house.normal_rows(c, gf, pkt, s, B, v.settings, v.w["metres"])
            K, rhs = material.alter(K, rhs, sign, item)

    for batch, gf, a, st in material.packets(v, g, c):
        total += len(st)
        ix = select(gf, a, plan["instance"])
        if batch in choices:
            ii, update, station, _ = material.revised(a, st, c, choices[batch])
            require(not len(np.intersect1d(ix, ii)) and not len(select(gf, update, plan["instance"])),
                    "panel row changed identity")
            revise(-1., gf, base.depth.subset(a, ii), st[ii])
            revise(1., gf, update, station)
        if len(ix):
            rows.append(original(v, gf, c, a, st, ix, plan, config, batch))
    previous = folder/"arc_scale"
    name = v.name+".npz"
    if (previous/"native"/name).exists():
        a, st = arc.fresh_packet(g, spec, arrays(previous/"rays"/name), arrays(previous/"native"/name))
        added = len(st)
        revise(1., g, a, st)
    x = splu(K.tocsc()).solve(-rhs)
    require(total == int(b["rows"]) and added == int(b["added"]) and
            np.allclose(c.ctrl+(B@x).reshape(c.ctrl.shape), cm.ctrl, atol=1.e-9, rtol=0.),
            "different baseline camera or observation set")
    return K, B, rows


def eliminate(K, original_rows, contrast, sigma):
    """Eliminate the shot's continuous spline. Existing rows are already present in K."""
    X = np.zeros((K.shape[0], len(PARAMS)))
    r = np.zeros(K.shape[0])
    Q = np.zeros((len(PARAMS), len(PARAMS)))
    rhs = np.zeros(len(PARAMS))

    def add(A, D, y, w):
        X[:] += A.T@(D*w[:, None])
        Q[:] += D.T@(D*w[:, None])
        rhs[:] += D.T@(y*w)

    for row in original_rows:
        add(*row)
    n = 0
    if contrast is not None:
        A, D, y = contrast
        n = len(y)
        w = 1./(sigma*sigma*np.hypot(1., y/(2.*sigma)))
        K = K+A.T.multiply(w)@A
        r = A.T@(w*y)
        add(A, D, y, w)
    response = splu(K.tocsc()).solve(np.c_[r, -X])
    Q += X.T@response[:, 1:]
    rhs -= X.T@response[:, 0]
    require(np.allclose(Q, Q.T, atol=1.e-8) and np.isfinite(rhs).all(), "invalid reduced system")
    return dict(Q=Q, rhs=rhs, response=response, n=n)


def block(v, out, spec, risk, plan, config):
    g, c, cm, b = setup(v, out)
    K, B, rows = restored(v, g, c, cm, b, out.parent, spec, risk, plan, config)
    m = v.w["metres"]
    path = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
    row = transects(v, g, c, cm, arrays(path), plan, config) if path.exists() else None
    contrast = None
    if row is not None:
        M = incidence(row)
        A, D = design(row, cm, m, B, np.arange(len(row.j)), row.n)
        contrast = M@A, M@D, M@row.error
    fit = eliminate(K, (factors(r, c, cm, m, B) for r in rows), contrast, config["contrast_sigma_px"])
    fit["response"] = (B@fit["response"]).reshape(*cm.ctrl.shape, -1)
    print("panel normal", v.name, [len(r.j) for r in rows], fit["n"], flush=True)
    return fit


def solve(blocks, prior_mm):
    Q = sum(b["Q"] for b in blocks.values())
    y = sum(b["rhs"] for b in blocks.values())
    result = {name:np.zeros(len(PARAMS)) for name in MODES}
    report = {}
    for name, active in FITS.items():
        if not active:
            continue
        s = list(active)
        T = Q[np.ix_(s, s)]
        require(np.min(np.linalg.eigvalsh(T)) >= -1.e-7, "invalid field Hessian")
        d = np.linalg.solve(T+np.eye(len(s))/(prior_mm**2), y[s])
        result[name][s] = d
        report[name] = dict(params={PARAMS[i]:val for i, val in zip(s, d)},
                            condition=float(np.linalg.cond(T)), gain=float(2*y[s]@d-d@T@d))
    return result, report


def cameras(c, cm, system, result):
    values = [c, cm]
    for name in FITS:
        move = 0. if system is None else system["response"]@np.r_[1., result[name]]
        values.append(replace(cm, ctrl=cm.ctrl+move))
    return values


def audit_source(row, cameras0, result):
    cols = []
    for mode, candidate in zip(MODES, cameras0):
        delta = row.uv-project(row, candidate, result[mode])
        cols.append(np.where(row.fixed, np.linalg.norm(delta, axis=1), np.sum(row.n*delta, axis=1)))
    values = np.column_stack(cols)
    key = "source" if row.batch == "current" else row.batch
    groups = {key:values}
    for name in np.unique(row.part):
        groups[key+"_"+name] = values[row.part == name]
    qr = np.char.startswith(row.part, "qr_")
    if qr.any():
        groups[key+"_qr"] = values[qr]
    return groups


def audit_cuts(row, cameras0, result, info):
    """Reproject each admitted location at the same native instant. Preserve the signed endpoint drift."""
    ref = project(row, cameras0[1], result["control"])
    columns = []
    for mode, candidate in zip(MODES, cameras0):
        uv = project(row, candidate, result[mode])
        columns.append(row.error+np.sum((ref-uv)*row.n, axis=1))
    delta = np.column_stack(columns)
    scores, samples = {}, []
    for name in np.unique(row.part):
        ii = np.flatnonzero(row.part == name)
        scores["cut_"+name] = delta[ii]
        if name not in VERTICAL:
            continue
        drift = []
        for j in np.unique(row.j[ii]):
            t = ii[row.j[ii] == j]
            y = row.uv[t, 1]
            span = np.ptp(y)
            slope = panel.tr.slope(y, delta[t], .48*span)
            require(slope is not None, "lost native span")
            drift.append(span*slope)
            samples.append(dict(info, feature=name, pts=int(cameras0[0].pts[j]), frame=int(j),
                                y_span=span, **dict(zip(MODES, drift[-1]))))
        scores["drift_"+name] = np.asarray(drift)
    return scores, samples


def other(g, c, a, st, label, cameras0):
    """Original rows on the ice, rails and neighbouring prints. No rows of the modified instance."""
    checks = {}
    keep = np.ones(len(st), bool)
    keep[select(g, a, label)] = False
    kind = np.array([p["kind"] for p in g.paths.values()])[a["path"]]
    for name, group in (("ice", kind < 7), ("rail", kind == 7), ("other_print", kind == 8)):
        ii = np.flatnonzero(keep & group)
        if not len(ii):
            continue
        z = np.empty((len(ii), len(MODES)), dtype=np.float32)
        for start in range(0, len(ii), house.ROW_BATCH):
            sub = slice(start, start+house.ROW_BATCH)
            t = ii[sub]
            j = a["frame"][t]
            _, n, _, xyz, status = material.geometry(g, c, a["path"][t], st[t], j)
            require(not status.any(), "lost comparison row")
            for k, camera in enumerate(cameras0):
                q = camera.project(g.core, j, xyz)
                require(not q["status"].any(), "lost companion measurement")
                diff = a["uv"][t]-q["uv"]
                z[sub, k] = np.where(a["fixed"][t], np.linalg.norm(diff, axis=1), np.sum(n*diff, axis=1))
        checks[name] = z
    return checks


def clock(info, g, b, cameras0, m, plan, config, result):
    """Continuous camera at every exposure and midpoint, plus visible panel locations on both sides."""
    cm = cameras0[1]
    times = np.sort(np.r_[cm.time, (cm.time[:-1]+cm.time[1:])*.5])
    j = np.arange(len(times))//2
    row = dict(info, **{k:int(b[k]) for k in ("rows", "added", "frames", "middle")})
    require(row["frames"] == len(cm.pts) and row["middle"]+1 == len(cm.pts), "different clock counts")
    plane = panel.Plane.create(g, plan["instance"])
    qr = plane.local(panel.path(g, plan["instance"], plan["frame"]))[:2, 0]
    sz = plane.coords(np.array([[x, y] for x in (0., *qr, .5, 1.) for y in (0., .5, 1.)]))
    basis = offsets(plane, sz, m, plan, config)
    xyz = panel.surface(g, sz)
    p = cm.project(g.core, j, b["xyz"][j], times=times)
    q = cm.project(g.core, np.repeat(j, len(sz)), np.tile(xyz, (len(j), 1)), times=np.repeat(times, len(sz)))
    inside = (q["status"] == 0) & (q["uv"] >= 0).all(1) & (q["uv"] < [1920., 1080.]).all(1)
    ti, pi = np.where(inside.reshape(len(j), -1))
    row.update(visible=len(np.unique(ti[ti%2 == 0])), visible_mid=len(np.unique(ti[ti%2 == 1])))
    for mode, cam in zip(MODES, cameras0):
        require(np.array_equal(cam.pts, b["pts"]) and np.array_equal(cam.time, cm.time), "clock mismatch")
        r = cam.project(g.core, j, b["xyz"][j], times=times)
        require(not r["status"].any() and np.isfinite(r["uv"]).all(), "lost PTZ probe")
        diff = np.linalg.norm(r["uv"]-p["uv"], axis=1)
        row[mode+"_px"] = diff[::2].max()
        row[mode+"_mid"] = diff[1::2].max(initial=0.)
        if len(ti):
            pts = deform(g, sz, basis, result[mode])
            pr = cam.project(g.core, j[ti], pts[pi], times=times[ti])
            require(not pr["status"].any() and np.isfinite(pr["uv"]).all(), "lost visible panel")
            diff = np.linalg.norm(pr["uv"]-q["uv"][inside], axis=1)
            row[mode+"_panel"] = diff[ti%2 == 0].max(initial=0.)
            row[mode+"_panel_mid"] = diff[ti%2 == 1].max(initial=0.)
    return row


def audit(v, out, system, plan, config, result):
    info = dict(name=v.name, pg=v.pg, mount=v.mount)
    g, c, cm, b = setup(v, out)
    cameras0 = cameras(c, cm, system, result)
    timeline = clock(info, g, b, cameras0, v.w["metres"], plan, config, result)
    scores, samples = {}, []
    if system is not None:
        for batch, gf, a, st in house.packets(v, g, c):
            if batch == "current" and (system["n"] or np.any(system["Q"])):
                scores.update(other(gf, c, a, st, plan["instance"], cameras0))
            ix = select(gf, a, plan["instance"])
            if len(ix):
                source = original(v, gf, c, a, st, ix, plan, config, batch)
                scores.update(audit_source(source, cameras0, result))
        path = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
        if path.exists():
            row = transects(v, g, c, cm, arrays(path), plan, config)
            if row is not None:
                checks, samples = audit_cuts(row, cameras0, result, info)
                scores.update(checks)
    return timeline, scores, samples


def additional(views, root, out, plan, config, result):
    """Replay the six types of native evidence on the previously registered supplementary clips."""
    folder = out.parent/"panel"
    cfg = read(root/"ptz_ice_corners.json")
    for r in base.corners.read_rows(folder/"clips.csv"):
        if not int(r["selected"]):
            continue
        name, mount = r["name"], r["mount"]
        path = folder/"native"/("clip_"+name+".npz")
        data = arrays(path)
        src = out.parent/"corners"/"result"/(name+".npz")
        if not src.exists():
            src = out.parent/"edge_motion"/"broadcast"/src.name
        require(digest(src) == str(data["camera"]) and digest(path) == r["sha256"], "changed clip")
        a = arrays(src)
        pts = a["pts"]
        t = (pts-pts[0])*(cfg["tb"][0]/cfg["tb"][1])
        c = Camera(pts, a["rig"], a["ctrl"], t, -2*t[1], t[1])
        v = next(v for v in views if v.name == cfg["mounts"][mount][0])
        g = field(v.w)
        require(np.array_equal(pts[data["idx"]], data["pts"]) and np.array_equal(c.rig, v.camera().rig),
                "changed clip timestamps or mount")
        n = len(data["idx"])
        data.update(chroma=np.zeros((n, 34, 2, 65), np.uint8),
                    words=np.full((n, len(plan["words"]), 7), np.nan))
        info = dict(name=name, pg="broadcast", mount=mount)
        row = transects(SimpleNamespace(w=v.w, **info), g, c, c, data, plan, config)
        if row is not None:
            scores, samples = audit_cuts(row, [c]*len(MODES), result, info)
            yield info, scores, samples


def metrics(tested, overall):
    groups = {k for r, _, _ in tested for k in (r["pg"], r["mount"], r["name"])}
    for group in [overall]+sorted(groups-{overall}):
        sub = [z for r, z, _ in tested if group in (overall, r["pg"], r["mount"], r["name"])]
        for target in sorted(set().union(*(set(z) for z in sub))):
            values = np.abs(np.vstack([z[target] for z in sub if target in z]))
            require(np.isfinite(values).all() and values.shape[1] == len(MODES), "bad panel metrics")
            row = dict(group=group, target=target, n=len(values))
            for mode, med, tail in zip(MODES, *np.percentile(values, [50, 95], axis=0)):
                row[mode+"_median"] = med
                row[mode+"_p95"] = tail
            yield row


def execute(views, root, out, plan, config, workers):
    spec = read(root/"ptz_arc_scale.json")
    folder = out.parent/"panel"
    names = {v.name for v in views}
    # Include short glimpses with original rows but no resolved native scan, and check all archives.
    use = {r["group"] for r in base.corners.read_rows(folder/"metrics.csv")
           if r["target"] == "source" and r["group"] in names}
    use |= {r["name"] for r in base.corners.read_rows(folder/"coverage.csv")
            if r["panel"] == plan["instance"] and int(r["selected"])}
    active = [v for v in views if v.name in use or v.prior]
    risks = base.risks_by_shot(out.parent/"identity")
    with ThreadPoolExecutor(workers) as pool:
        seams = list(pool.map(lambda v:scan(v, out, plan, config), views))
        readings = [r for group in seams for r in group]
        csv_file(out/"junction.csv", readings)
        g = field(views[0].w)
        matched = obs.matched(readings, base.corners.read_rows(folder/"edges.csv"),
                              panel.Plane.create(g, plan["instance"]), views[0].w["metres"], g.board[5], plan, config)
        csv_file(out/"matched.csv", list(matched))
        contrasts = list(pool.map(lambda v:check_qr(v, out, plan), active))
        csv_file(out/"sensitivity.csv", [r for group, _ in contrasts for r in group])
        csv_file(out/"width.csv", [r for _, group in contrasts for r in group])
        systems = dict(zip([v.name for v in active], pool.map(
            lambda v:block(v, out, spec, risks[v.name], plan, config), active)))
        result, report = solve(systems, config["prior_mm"])
        print("joint panel", report, flush=True)
        tested = list(pool.map(lambda v:audit(v, out, systems.get(v.name), plan, config, result), views))
    extra = list(additional(views, root, out, plan, config, result))
    csv_file(out/"clock.csv", [r for r, _, _ in tested])
    csv_file(out/"metrics.csv", list(metrics(tested, "all")))
    csv_file(out/"extra.csv", list(metrics(extra, "broadcast")))
    csv_file(out/"drift.csv", [q for _, _, rows in tested+extra for q in rows])
    counts = {k:sum(r[k] for r, _, _ in tested) for k in ("rows", "added", "frames", "middle", "visible", "visible_mid")}
    counts.update(shots=len(tested), programmes=len({v.pg for v in views}), clips=len(extra),
                  junction=sum(map(len, seams)), contrasts=sum(b["n"] for b in systems.values()),
                  archive=sum(len(z.get("archive", [])) for _, z, _ in tested),
                  source=sum(len(z.get("source", [])) for _, z, _ in tested))
    ref = read(folder/"summary.json")["totals"]
    require(all(counts[k] == ref[k] for k in ("shots", "programmes", "frames", "middle", "source"))
            and counts["contrasts"] == sum(len(t) for _, _, t in tested), "incomplete validation")
    return dict(totals=counts, models=report)


def qr_readings(v, out, plan):
    path = out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz")
    if not path.exists():
        return
    g, c, _, _ = setup(v, out)
    data = arrays(path)
    file = out/"scans"/(v.name+"_qr.npz")
    key = dict(previous=digest(path), pts=data["pts"], sampler=local.source_key(
        obs.chroma, obs.qr_sections, panel.sample, panel.frames, panel.edges.occlusions))
    if not file.exists():
        house.save(file, **key, values=obs.chroma(v, g, c, plan, data))
    native = arrays(file)
    require(all(np.array_equal(native[k], val) for k, val in key.items()), "changed QR profiles")
    return native["values"]


def check_qr(v, out, plan):
    values = qr_readings(v, out, plan)
    if values is None:
        return [], []
    data = arrays(out.parent/"panel"/"native"/(v.name+"_"+plan["instance"]+".npz"))
    g, c, _, _ = setup(v, out)
    widths = []
    return list(obs.sensitivity(g, c, v, plan, data, values, widths)), widths


def run(args):
    """Check sealed inputs, solve without changing the bindings, and seal the compact evidence."""
    root = args.spec.resolve().parent
    file = root/"ptz_panel_join.json"
    plan, config = read(root/"ptz_panel_shape.json"), read(file)
    require(config["schema"] == "rinkspace.ptz-panel-join/1" and config["seam"] in plan["seams_m"]
            and all(np.isfinite(config[k]) and config[k] > 0. for k in
                    ("transition_half_m", "prior_mm", "contrast_sigma_px")), "invalid panel trial")
    cv2.setNumThreads(1)
    prior.run(args)
    views, ref = local.view_pool(args)
    parent = (ref/"opening_joint"/"separation").resolve()
    out = (parent/"joint_panel").resolve()
    require(out.parent == parent and out.name == "joint_panel" and (out/"scans").resolve() == out/"scans",
            "invalid joint panel folder")
    (out/"scans").mkdir(exist_ok=True, parents=True)
    key = dict(previous=digest(parent/"panel"/"summary.json"), config=digest(file),
               session=digest(Path(__file__)), review=digest(Path(obs.__file__)),
               readers=local.source_key(house.response, house.local_design, house.normal_rows, material.geometry,
                                        material.control_system, material.alter, material.packets, material.revised,
                                        arc.decisions, arc.fresh_packet, panel.tr.strip, panel.tr.slope),
               modes=list(MODES))
    receipt = out/"summary.json"
    if receipt.exists():
        record = read(receipt)
        require(record["key"] == key and all(digest(out/k) == val for k, val in record["hashes"].items()),
                "changed joint panel evidence")
        print("verified joint panel", record["totals"], flush=True)
        return 0
    result = execute(views, root, out, plan, config, args.workers)
    reference = read(parent/"convergence"/"summary.json")["totals"]
    require(all(result["totals"][k] == reference[k] for k in
                ("frames", "middle", "shots", "programmes", "rows", "added")), "lost upstream rows")
    paths = [out/(k+".csv") for k in ("metrics", "extra", "clock", "junction", "matched",
                                      "drift", "sensitivity", "width")]
    paths.extend(sorted((out/"scans").glob("*.npz")))
    hashes = {p.relative_to(out).as_posix():digest(p) for p in paths}
    save_json(receipt, dict(key=key, hashes=hashes, **result))
    print("joint panel", result["totals"], flush=True)
    return 0
