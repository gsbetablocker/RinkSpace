"""Constrained joint update of a verified continuous camera and optical marking plane."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
from scipy import sparse

from . import ptz_curve_repair as cp, ptz_line_fit as lf
from . import ptz_marking_profile as mp
from . import ptz_installation as pi
from . import ptz_observation_trust as ot
from .ptz_experiment import save_arrays
from .ptz_factors import correction_matrix
from ..review import ptz_circle_views as cv, ptz_grazing as gr, ptz_line_audit as la, ptz_rail_profiles as ra
from ..review.ptz_audit import save_json
from ..review import ptz_grazing_camera as gc
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays

# Linearization in native image pixels. Rig translations and marking parameters in cm.
RIG = ("pivot_x", "pivot_y", "height", "forward", "pupil1", "pupil2")
PLANE = ("marking_z", "marking_z_per_15m_y")
SLOTS = [15, 16, 17, 20, 22, 23]


def derivatives(f, c, frame, xyz, n, ice, metres):
    """Implicit row pullback at the measured branch, including the pupil's zoom law."""
    q = c.project(f.core, frame, xyz, jac=True)
    require(not q["status"].any(), "lost physical projection")
    t = c.time[frame] + c.rig[37] * (q["row"] / 1079.0 - 0.5)
    pose = c.pose(f.core, t)
    require(not pose["status"].any(), "lost physical camera")
    w = np.einsum("ni,nij->nj", n, q["jacobian_xyz"])
    axis = pose["rotation"]

    def dot(a, b):
        return np.sum(a * b, axis=1)

    pan = dot(w, np.cross(c.rig[9:12], xyz - c.rig[15:18]))
    local = np.einsum("nij,nj->ni", axis, xyz - pose["centre"])
    z = pose["zoom_log_ratio"]
    local += c.rig[18:21]
    local[:, 2] += c.rig[22] * z + c.rig[23] * z * z
    tilt = dot(np.einsum("nij,nj->ni", axis, w), np.cross(c.rig[12:15], local))
    # Uniform log-f perturbation has unit spline response at every row.
    other = replace(c, ctrl=c.ctrl + [0.0, 0.0, 1.0e-6]).project(f.core, frame, xyz)
    require(not other["status"].any(), "invalid focal derivative")
    zoom = dot(n, other["uv"] - q["uv"]) * 1.0e6
    translation = -w * (0.01 / metres)
    pupil = dot(translation, axis[:, 2])
    height = -translation[:, 2] * ice
    J = np.column_stack(
        (pan, tilt, zoom, translation, pupil, pupil * z, pupil * z * z, height, height * xyz[:, 1] * metres / 15.0)
    )
    require(np.isfinite(J).all(), "nonfinite physical response")
    return q["uv"], t, J


def paths(f, pid, s):
    xyz = np.empty((len(s), 3))
    order = np.argsort(pid, kind="stable")
    for i in np.split(order, np.flatnonzero(np.diff(pid[order])) + 1):
        if len(i):
            xyz[i] = f.at(f.keys[pid[i[0]]], s[i])[0]
    return xyz


def load_fit(item, base, cfg, trial, manifest):
    pg, k, m, primary, w, _, c, sha = item
    name = pg + "/" + k + ".npz"
    pf = trial / "diags" / "parameters"
    cam, tb, scene = la.open_camera(pf, name, full_scene=True)
    path = trial / "fit" / name
    require(manifest[name] == digest(path), "changed parent fit")
    z = arrays(path)
    require(
        str(z["source"]) == w["source_sha256"]
        and str(z["origin"]) == sha
        and np.array_equal(tb, w["tb"])
        and np.array_equal(c.pts, cam.pts)
        and all(np.array_equal(z[h], getattr(cam, h)) for h in ("rig", "ctrl", "pts", "time", "first", "dt"))
        and np.array_equal(z["scene_values"], scene["scene_values"])
        and np.array_equal(z["marking_plane"], scene["marking_plane"]),
        "changed fit input",
    )
    p, _, _ = lf.restore(base, cfg, item)
    b = p.b
    f = p.scene.shifted(b, scene["cm"])
    require(
        np.array_equal(z["labels"], [f.paths[h]["label"] for h in f.keys])
        and np.array_equal(z["pid"], b.a["path"])
        and np.array_equal(z["frame"], b.a["frame"])
        and np.array_equal(z["fixed"], b.a["fixed"])
        and int(z["primary"]) == b.n_current
        and np.all(z["weight"] > 0)
        and np.all(b.a["keep"]),
        "changed original address",
    )
    return f, cam, z, b.a, b.w.get("closed", False), b.station


def primary_view(item, base, cfg, trial, manifest):
    """Read only the measured prefix for overlays. Never synthesize fitting rows."""
    pg, k, _, current, w, _, cam, origin = item
    if not current:
        _, _, z, a, _, _ = load_fit(item, base, cfg, trial, manifest)
        return z, a["uv"][: int(z["primary"])]
    # The joint packet retains the original image coordinates independently
    # of the large transect caches used in the initial reconstruction.
    name = pg + "/" + k + ".npz"
    packet_name = pg + "/" + k + "_packet.npz"
    joint = base[5]
    fit = trial / "fit" / name
    require(manifest[name] == digest(fit), "changed parent fit")
    require(read(joint / "evidence.json")[packet_name] == digest(joint / packet_name), "changed joint packet")
    z = arrays(fit)
    n = int(z["primary"])
    with np.load(joint / packet_name, allow_pickle=False) as a:
        require(
            str(z["source"]) == w["source_sha256"]
            and str(z["origin"]) == origin
            and np.array_equal(z["tb"], w["tb"])
            and np.array_equal(z["pts"], cam.pts)
            and str(a["grid"]) == base[0][pg]["grid_hash"]
            and int(a["primary"]) == n
            and np.array_equal(a["frame"][:n], z["frame"][:n])
            and np.array_equal(a["fixed"][:n], z["fixed"][:n])
            and np.all(a["keep"][:n])
            and np.all(z["weight"][:n] > 0),
            "changed primary view address",
        )
        pid = a["path"][:n].copy()
        if "material_ids" in z:
            ids = z["material_ids"]
            take = ids < n
            require(
                np.all(ids >= 0) and np.array_equal(pid[ids[take]], z["material_before"][take]),
                "material ledger mismatch",
            )
            pid[ids[take]] = z["material_after"][take]
        uv = a["uv"][:n]
        require(
            np.array_equal(pid, z["pid"][:n]) and uv.shape == (n, 2) and np.isfinite(uv).all(),
            "changed primary view points",
        )
        return z, uv


def packet(item, base, cfg, trial, manifest, out, measurements, path):
    pg, k, m, primary, w, _, _, _ = item
    name = pg + "/" + k + ".npz"
    f, c, z, a, closed, _ = load_fit(item, base, cfg, trial, manifest)
    frame = z["frame"]
    layer = z["layers"][z["pid"]]
    code = np.select([layer == "ice", layer == "board", layer == "advertisement"], [0, 1, 2], default=-1)
    require((code >= 0).all(), "unknown material family")
    xyz = paths(f, z["pid"], z["station"])
    # The inherited rank-two locks must keep both image coordinates.
    fixed = np.flatnonzero(z["fixed"])
    n = z["normal"].copy()
    n[fixed] = [1.0, 0.0]
    rr = np.r_[np.arange(len(n)), fixed]
    normal = np.vstack((n, np.tile([0.0, 1.0], (len(fixed), 1))))
    uv = a["uv"][rr]
    raw = len(rr)
    world = xyz[rr]
    take = frame[rr]
    family = code[rr]
    weight = z["weight"][rr]
    extra = {}
    if name in measurements:
        source = out / "grazing" / "measurements" / name
        require(digest(source) == measurements[name]["sha"], "changed grazing observations")
        q = arrays(source)
        require(
            np.array_equal(q["pts"], c.pts)
            and np.array_equal(q["tb"], w["tb"])
            and str(q["source"]) == w["source_sha256"],
            "changed grazing clock",
        )
        r = gr.readings(q)
        if r is not None:
            e, s, d = gr.replay(f, c, q, r)
            require(np.isfinite(e).all(), "lost ice branch")
            ids = {v["label"]: f.ids[h] for h, v in f.paths.items()}
            pid = np.array([ids[h] for h in q["labels"]])[r["pid"]]
            world = np.vstack((world, paths(f, pid, s)))
            normal = np.vstack((normal, np.c_[-d, np.ones(len(d))]))
            uv = np.vstack((uv, np.c_[r["x"], r["y"]]))
            take = np.r_[take, r["frame"]]
            family = np.r_[family, 3 + r["branch"]]
            group = r["frame"] * len(q["labels"]) + r["pid"]
            weight = np.r_[weight, 1.0 / np.sqrt(np.bincount(group)[group])]
            extra = dict(site=r["index"], branch=r["branch"], material=r["pid"], ice_x=r["x"], ice_y=r["y"])
    # Independent rail readings are retained separately for the relative-error audit.
    if name in measurements:
        rail = ra.rail_sites(item, arrays(out / "rails" / name))
        extra.update({"rail_" + h: rail[h] for h in ("frame", "side", "station", "uv", "pid")})
    nt = len(take)
    times = np.empty(nt)
    J = np.empty((nt, 3 + len(RIG) + len(PLANE)))
    err = np.empty(nt)
    for start in range(0, nt, 65536):
        u = slice(start, start + 65536)
        pred, times[u], J[u] = derivatives(
            f, c, take[u], world[u], normal[u], (family[u] == 0) | (family[u] >= 3), w["metres"]
        )
        err[u] = np.sum((uv[u] - pred) * normal[u], 1)
    check = err[: len(n)].copy()
    check[fixed] = np.hypot(check[fixed], err[len(n) : raw])
    require(np.allclose(check, z["err"], rtol=0, atol=1.0e-5) and np.isfinite(err).all(), "station reproduction")
    if raw < nt:
        require(np.allclose(err[raw:], e, rtol=0, atol=0.005), "fixed column replay")
    path.parent.mkdir(exist_ok=True)
    save_arrays(
        path,
        frame=take.astype(np.int32),
        time=times,
        J=J,
        err=err,
        weight=weight,
        family=family.astype(np.int8),
        raw=raw,
        original=len(n),
        primary=z["primary"],
        pts=c.pts,
        tb=z["tb"],
        source=z["source"],
        mount=m,
        **extra,
    )
    return dict(sha=digest(path), original=len(n), primary=int(z["primary"]), new=nt - raw, mount=m)


def setup(ctx, cfg, out, gcfg):
    base, cc = lf.configure(ctx, ctx[-1] / cfg["metric"], cfg)
    trial = gr.trial_path(out, gcfg)
    replay = read(trial / "replay.json")
    require(replay["proposal"] == digest(trial / "proposal.json"), "changed trial proposal")
    cc = dict(cc, paint=read(trial / "proposal.json")["paint"])
    return base, cc, trial, replay["files"]


def prepare(ctx, job, cfg, out, gcfg, workers):
    measurements = gr.extract(ctx, job, out, gcfg, workers)
    base, cc, trial, manifest = setup(ctx, cfg, out, gcfg)
    root = out / "grazing" / "response"
    root.mkdir(exist_ok=True)
    key = dict(
        schema="rinkspace.grazing-response/1",
        measurements=digest(root.parent / "measurements" / "files.json"),
        parent=digest(trial / "replay.json"),
        parameters=digest(trial / "diags" / "parameters" / "cameras.json"),
    )
    if (root / "inputs.json").exists():
        require(read(root / "inputs.json") == key, "changed response inputs")
    else:
        save_json(root / "inputs.json", key)
    book = root / "files.json"
    records = read(book) if book.exists() else {}
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in cv.items(ctx, job):
            name = item[0] + "/" + item[1] + ".npz"
            if name in records:
                require(records[name]["sha"] == digest(root / name), "changed joint derivatives")
            else:
                pending[name] = pool.submit(
                    packet, item, base, cc, trial, manifest, out, measurements, root / name
                )
        for name, future in pending.items():
            records[name] = future.result()
            save_json(book, records)
            print(name, records[name]["original"], records[name]["new"], flush=True)
    return records


def basis(c, seconds):
    # Keep the exact old knots, padding, clock and duplicates. Only the update
    # is low bandwidth, preventing the new factors from introducing single-frame steps.
    return correction_matrix(len(c.ctrl), max(1, round(seconds / c.dt)))


def local_design(c, t, J, B):
    a = (cp.spline_basis(c, t) @ B[::3, ::3]).tocsr()
    a.eliminate_zeros()
    a.sort_indices()
    cols = (3 * a.indices[:, None] + np.arange(3)).ravel()
    data = (a.data[:, None] * np.repeat(J[:, :3] * [1, 1, 3], np.diff(a.indptr), axis=0)).ravel()
    return sparse.csr_matrix((data, cols, 3 * a.indptr), shape=(len(t), B.shape[1]))


def edge_guard(residual, family, active, strength):
    """Limit growth on supported board and print edges. Saturate on extreme outliers."""
    size = abs(residual)
    selected = active & ((family == 1) | (family == 2))
    return strength * selected * np.minimum(1.0, (size / 5.0) ** 2) / (1.0 + (size / 9.0) ** 4)


def linear_system(
    c,
    q,
    *,
    seconds=0.18,
    ice_weight=24.0,
    anchor=0.75,
    smooth=1.0,
    previous=None,
    grid=None,
    tail=0.0,
    relative=0.0,
    field=None,
    metres=None,
    flow=0.0,
    motion=None,
    print_guard=0.0,
    profile=None,
    sites=None,
    words=None,
    stripe=None,
    identities=None,
    precision=None,
    arcs=None,
    control=None,
    panels=None,
    crown=None,
):
    """Eliminate a shot's continuous PTZ while retaining the scene and rig cross terms."""
    from scipy.sparse.linalg import splu

    B = basis(c, seconds)
    d = B.shape[1]
    nr = int(q["raw"])
    n = len(q["time"])
    # The old fit also carries motion and landmark constraints. A trust term
    # bounds changes to each inherited observation, including low-support frames.
    H = sparse.csr_matrix((d, d))
    chart = gc.chart(c.ctrl, grid) if grid else None
    count = chart.shape[1] if grid else 0
    extra = np.ones(n)
    if tail and n > nr:
        frame = q["frame"][nr:]
        med = la.grouped_percentile(frame, abs(q["err"][nr:]), len(c.pts), 0.5)
        extra[nr:] += tail * np.clip((med[frame] - 3.0) / 4.0, 0.0, 1.0)
    width = mp.count(profile) if profile is not None else 0
    info = mp.response(field, sites, profile) if width else None
    if width and "err" in sites:
        extra[n - len(sites["err"]) :] *= profile["band_weight"] / ice_weight
    cross = np.zeros((d, len(RIG) + len(PLANE) + count + width + 1))
    shared = np.zeros((cross.shape[1],) * 2)
    guard_pts = None
    if control is not None and arcs is not None and "flags" in arcs:
        guard_pts = np.zeros(len(c.pts), bool)
        guard_pts[arcs["frame"][(arcs["flags"] == 0).any(1)]] = True
    for start in range(0, n, 64000):
        sl = slice(start, min(start + 64000, n))
        J = q["J"][sl]
        L = local_design(c, q["time"][sl], J, B)
        A = J[:, 3:]
        if grid:
            height = cp.spline_basis(c, q["time"][sl]) @ chart
            A = np.column_stack((A[:, : len(RIG)], J[:, 5, None] * height, A[:, len(RIG) :]))
        if width:
            A = np.column_stack((A, mp.columns(info, J, start)))
        e = q["err"][sl]
        old = np.arange(start, start + len(J)) < nr
        residual = e if previous is None else e - L @ previous[0] - A @ previous[1]
        huber = ot.huber_weight(residual, old)
        weight = q["weight"][sl] ** 2 * extra[sl] * np.where(old, 1.0, ice_weight)
        trust = anchor * old + print_guard * (q["family"][sl] == 2)
        if width:
            primary = np.arange(start, start + len(J)) < int(q["primary"])
            raw, guard, hold = ot.contributions(
                weight,
                huber,
                trust,
                ot.penalty(e, profile["guard"] * primary),
                None if precision is None else precision[sl],
            )
            measured = raw + guard
            scale = np.sqrt(measured + hold)
        else:
            measured = weight * huber
            scale = np.sqrt(weight * (huber + trust))
        rhs = e * measured
        if guard_pts is not None:
            # Only inherited board/print rows have support. Their derivatives
            # have no scene columns, so the old control uses just PTZ and rig.
            opts = profile["arcs"]
            pred = L @ control[0] + A[:, : len(control[1])] @ control[1]
            old_error = e - pred
            mass = edge_guard(old_error, q["family"][sl], old & guard_pts[q["frame"][sl]], opts["guard"])
            scale = np.sqrt(scale**2 + mass)
            rhs += mass * (pred + opts["pull"] * old_error)
        rhs /= scale
        L.data *= np.repeat(scale, np.diff(L.indptr))
        V = np.column_stack((A * scale[:, None], rhs))
        if panels is not None:
            # Preserve the inherited camera trust term without anchoring the
            # print to its old installation. Only measured rows move the panel.
            ix, D = panels
            lo, hi = np.searchsorted(ix, [start, start + len(J)])
            if hi > lo:
                pos = ix[lo:hi] - start
                W = D[lo:hi]
                part = slice(-1 - W.shape[1], -1)
                mass = measured[pos]
                alpha = mass / scale[pos]
                V[pos, part] = W * alpha[:, None]
                shared[part, part] += W.T @ (W * (mass - alpha**2)[:, None])
                diff_rhs = W.T @ (mass * e[pos] - alpha * rhs[pos])
                shared[part, -1] += diff_rhs
                shared[-1, part] += diff_rhs
        H += L.T @ L
        cross += L.T @ V
        shared += V.T @ V
    k = d // 3
    diff = sparse.diags([-1.0, 1.0], [0, 1], shape=(k - 1, k), format="csr")
    G = sparse.kron(diff, sparse.diags([5.0, 5.0, 2.0]))
    acc = sparse.kron(diff[:-1, :-1] @ diff, sparse.diags([12.0, 12.0, 5.0]))
    H += sparse.eye(d) * 0.075 + smooth * (G.T @ G + acc.T @ acc)
    if crown is not None:
        from ..review import ptz_cap_review

        rows = ptz_cap_review.rows(field, c, q, crown, B, chart, profile, metres)
        if rows is not None:
            L, V = rows
            H += L.T @ L
            cross += L.T @ V
            shared += V.T @ V
    if relative:
        rows = depth_rows(c, field, q, B, chart, metres, info)
        if rows is not None:
            L, V = rows
            H += relative * (L.T @ L)
            cross += relative * (L.T @ V)
            shared += relative * (V.T @ V)
    if flow:
        rows = flow_trust(field, c, B, chart, metres, motion)
        if rows is not None:
            L, V = rows
            if width:
                V = np.column_stack((V[:, :-1], np.zeros((len(V), width + 1))))
            H += flow * (L.T @ L)
            cross += flow * (L.T @ V)
            shared += flow * (V.T @ V)
    if stripe is not None:
        opts = profile["cross"]
        params = opts["added_weight"] if str(q["mount"]) in opts["mounts"] else opts["base_weight"]
        rows = mp.stripe_rows(c, field, stripe, B, chart, profile, params)
        if rows is not None:
            L, V = rows
            H += L.T @ L
            cross += L.T @ V
            shared += V.T @ V
    if identities is not None:
        rows = mp.rechecked_rows(c, field, identities, B, chart, profile)
        if rows is not None:
            L, V = rows
            H += L.T @ L
            cross += L.T @ V
            shared += V.T @ V
    if words is not None:
        rows = mp.word_rows(c, field, words, B, chart, metres, profile)
        if rows is not None:
            L, V = rows
            H += L.T @ L
            cross += L.T @ V
            shared += V.T @ V
    if arcs is not None:
        rows = mp.arc_rows(c, field, arcs, stripe, words, B, chart, metres, profile)
        if rows is not None:
            L, V = rows
            H += L.T @ L
            cross += L.T @ V
            shared += V.T @ V
    result = splu(H.tocsc()).solve(cross)
    reduced = shared - cross.T @ result
    return (reduced + reduced.T) / 2, result


def build_system(
    out,
    trial,
    options,
    workers,
    previous=None,
    *,
    grid=None,
    mounts=(),
    field=None,
    profile=None,
    folder=None,
    word_folder=None,
    stripe_folder=None,
    identity_folder=None,
    confidence_folder=None,
    confidence=None,
    arc_folder=None,
    control_steps=None,
    crown_folder=None,
    archives=None,
):
    import hashlib

    root = out / "grazing" / "response"
    records = read(root / "files.json")
    if arc_folder is not None:
        arc_book = read(arc_folder / "files.json")
        require(
            set(arc_book) == set(records)
            and word_folder
            and stripe_folder
            and "arcs" in profile
            and control_steps
            and set(control_steps) == set(records),
            "unbound annulus evidence",
        )
    require((confidence_folder is None) == (confidence is None), "unbound precision policy")
    if confidence is not None:
        require(profile and identity_folder is not None, "missing rechecked profile")
        ledger = read(confidence_folder / "files.json")
        require(set(ledger) == set(records), "incomplete confidence manifest")
    pf = trial / "diags" / "parameters"
    flow_files = read(out / "continuous" / "files.json") if options.get("flow") else {}
    if crown_folder:
        crown_book = read(crown_folder / "files.json")
        fits = read(trial / "replay.json")["files"]
        require(
            set(records) == set(crown_book) <= set(fits) and "installation" in profile, "missing installations"
        )

    def one(name):
        meta = records[name]
        require(digest(root / name) == meta["sha"], "changed derivatives")
        c, _, scene = la.open_camera(pf, name, full_scene=True)
        q = arrays(root / name)
        sites = None
        words = None
        if word_folder:
            words = arrays(word_folder / name)
            require(
                str(words["source"]) == str(q["source"]) and np.array_equal(words["tb"], q["tb"]),
                "foreign word evidence",
            )
        stripe = None
        if stripe_folder is not None:
            stripe = arrays(stripe_folder / name)
            require(
                str(stripe["source"]) == str(q["source"]) and np.array_equal(stripe["tb"], q["tb"]),
                "foreign stripe",
            )
        identities = None
        if identity_folder is not None:
            identities = arrays(identity_folder / name)
            require(
                str(identities["source"]) == str(q["source"])
                and np.array_equal(identities["tb"], q["tb"])
                and np.array_equal(identities["clock"], q["pts"]),
                "foreign rechecked evidence",
            )
        if profile:
            sites = arrays(folder / name)
            mp.extend(q, sites)
        precision = None
        if confidence is not None:
            require(digest(confidence_folder / name) == ledger[name], "changed confidence rows")
            precision = ot.precision(
                q, arrays(confidence_folder / name), confidence, guard=profile["guard"], anchor=options["anchor"]
            )
        # A shared reference head must remain identical wherever reused.
        group = meta["mount"] + "_" + hashlib.sha256(c.rig.tobytes()).hexdigest()[:16]
        motion = None
        if options.get("flow"):
            path = out / "continuous" / name
            require(flow_files[name] == digest(path), "changed tracking")
            motion = arrays(path)
            require(
                str(motion["source"]) == str(q["source"]) and np.array_equal(motion["tb"], q["tb"]),
                "foreign tracking",
            )
        arcs = None
        if arc_folder is not None:
            require(digest(arc_folder / name) == arc_book[name]["sha"], "changed arc profiles")
            arcs = arrays(arc_folder / name)
            require(
                all(np.array_equal(q[k], arcs[k]) for k in ("source", "pts", "tb"))
                and np.array_equal(arcs["labels"], profile["arcs"]["labels"]),
                "foreign arc profile",
            )
        panels = crown = None
        if crown_folder:
            path = trial / "fit" / name
            require(
                digest(path) == fits[name] and digest(crown_folder / name) == crown_book[name],
                "changed print or crown",
            )
            crown = arrays(crown_folder / name)
            panels = pi.original(field, arrays(path), q, profile, (archives or {}).get(name))
        H, x = linear_system(
            c,
            q,
            **options,
            motion=motion,
            grid=grid if meta["mount"] in mounts else None,
            field=field,
            metres=float(scene["metres"]),
            previous=None if not previous else previous[name],
            profile=profile,
            sites=sites,
            words=words,
            stripe=stripe,
            identities=identities,
            precision=precision,
            arcs=arcs,
            panels=panels,
            crown=crown,
            control=None if control_steps is None else control_steps[name],
        )
        extra = dict(profile=np.array([len(list(mp.line_axes(profile))), mp.count(profile)])) if profile else {}
        if arc_folder is not None:
            extra["arc_prior"] = np.array(profile["arcs"]["prior"])
        if crown_folder:
            extra["installation_prior"] = np.array(profile["installation"]["prior"])
        return name, dict(group=group, mount=meta["mount"], H=H, x=x, **extra)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, records))


def solve(
    system,
    *,
    active=RIG + PLANE + ("response", "carrier", "profile", "installation"),
    prior=None,
    freeze_ring=False,
    panel_step=None,
    reduced_print=False,
):
    """Shared increments only for identical input rigs, common optical plane across every fit."""
    prior = prior or dict(rig=2000.0, plane=10000.0, response=140.0)
    groups = {}
    penalties = []
    names = []
    shape = next(iter(system.values())).get("profile", (0, 0))
    lines, width = map(int, shape)
    for r in system.values():
        group = r["group"]
        require(np.array_equal(r.get("profile", (0, 0)), shape), "inconsistent shared markings")
        k = len(r["H"]) - len(PLANE) - width - 1
        require(k >= len(RIG) and (group not in groups or len(groups[group]) == k), "invalid camera group")
        if group in groups:
            continue
        groups[group] = len(names) + np.arange(k)
        names.extend([*RIG, *(["response"] * (k - len(RIG)))])
        penalties.extend(prior["rig"] / np.array([2.0, 2.0, 0.9, 4.0, 6.0, 4.0]) ** 2)
        penalties.extend([prior["response"]] * (k - len(RIG)))
    plane = len(names) + np.arange(len(PLANE) + width)
    names.extend(PLANE)
    penalties.extend([prior["plane"]] * len(PLANE))
    weights = next(iter(system.values())).get("arc_prior")
    panel = next(iter(system.values())).get("installation_prior", np.empty(0))
    end = len(names) + width - len(panel)
    if width:
        names.extend(["carrier"] * lines + ["profile"] * (width - lines))
        penalties.extend([prior["carrier"]] * lines + [prior["profile"]] * (width - lines))
        if weights is not None:
            require(
                len(weights) == 4
                and (weights > 0).all()
                and np.isfinite(weights).all()
                and all(np.array_equal(r.get("arc_prior"), weights) for r in system.values()),
                "inconsistent annulus prior",
            )
            penalties[end - len(weights) : end] = weights.tolist()
        if len(panel):
            require(
                len(panel) + len(weights) <= width - lines
                and np.all(panel > 0)
                and np.isfinite(panel).all()
                and all(np.array_equal(r.get("installation_prior"), panel) for r in system.values()),
                "inconsistent print prior",
            )
            penalties[end:] = panel.tolist()
            names[end:] = ["installation"] * len(panel)
    size = len(names)
    H = np.zeros((size + 1, size + 1))
    ids = {}
    for name, r in system.items():
        ii = np.r_[groups[r["group"]], plane]
        ids[name] = ii
        use = np.r_[ii, size]
        H[np.ix_(use, use)] += r["H"]
    take = np.isin(names, active)
    if freeze_ring:
        require(weights is not None and width >= len(weights), "missing annulus parameters")
        take[end - len(weights) : end] = False
    step = np.zeros(size)
    P = H[:-1, :-1] + np.diag(penalties)
    if reduced_print:
        require(len(panel) > 0 and take.all(), "partial print system")
        B = P[:end, end:]
        reduced = P[end:, end:] - B.T @ np.linalg.solve(P[:end, :end], B)
        target = H[end:-1, -1] - B.T @ np.linalg.solve(P[:end, :end], H[:end, -1])
        return (reduced + reduced.T) / 2, target
    if panel_step is None and len(panel) and take[end:].all():
        panel_step = next(iter(system.values())).get("screened")
    if panel_step is not None:
        require(
            len(panel) == len(panel_step) > 0 and take[end:].all() and np.isfinite(panel_step).all(),
            "bad print step",
        )
        step[end:] = panel_step
        take[end:] = False
    step[take] = np.linalg.solve(P[np.ix_(take, take)], (H[:-1, -1] - P @ step)[take])

    def values(name):
        x = system[name]["x"]
        delta = step[ids[name]]
        ptz = x[:, -1] - x[:, :-1] @ delta
        if width:
            return ptz, delta[:-width], delta[-width:]
        return ptz, delta

    return {name: values(name) for name in system}


def apply(c, scene, step, seconds=0.18, grid=None, profile=None):
    ptz, delta = step[:2]
    ctrl = c.ctrl + (basis(c, seconds) @ ptz).reshape(-1, 3)
    rig = c.rig.copy()
    rig[SLOTS] += delta[: len(RIG)] * (0.01 / float(scene["metres"]))
    cm = scene["cm"].copy()
    cm[-2:] += delta[-2:]
    cam = gc.adjusted(replace(c, rig=rig, ctrl=ctrl), grid, delta[len(RIG) : -2], float(scene["metres"]))
    result = dict(scene, cm=cm, marking_plane=cm[-2:] * scene["plane_basis"])
    require((len(step) == 3) == (profile is not None), "unpaired profile")
    if profile:
        result = mp.update(result, profile, step[2])
    return cam, result


def install(f, scene):
    from copy import copy
    from ..review.ptz_geometry import optical_model

    after = copy(f)
    after.marking_plane = optical_model(scene)
    if "optical_cm" in scene:
        mp.carriers(after, scene)
    after.tables = {k: v for k, v in f.tables.items() if f.paths[k]["layer"] != "ice"}
    if "crown_s" in scene or "print_indices" in scene:
        pi.install(after, scene)
    return after


def verify(item, base, cfg, trial, manifest, out, gcfg, dest, step, tracks):
    """Re-profile every original with its original branch and independently reproject new sites."""
    from ..review.ptz_geometry import residuals
    from ..review.ptz_optics_limits import disk_margin, zoom_interval
    from ..review.ptz_pixels import model_samples
    from ..review.ptz_line_replay import at_stations

    pg, k, m, primary, w, _, _, sha = item
    name = pg + "/" + k + ".npz"
    folder = out / "grazing"
    f, c, z, a, closed, seed = load_fit(item, base, cfg, trial, manifest)
    sc = arrays(trial / "diags" / "parameters" / "scene.npz")
    cam, scene = apply(c, sc, step, gcfg["fit"]["seconds"], gcfg["grid"], gcfg.get("profile"))
    after = install(f, scene)
    zoom = zoom_interval(cam)
    margin, _ = disk_margin(cam.rig, zoom, steps=4096)
    require(
        margin > 0
        and np.array_equal(cam.pts, c.pts)
        and np.array_equal(c.time, cam.time)
        and np.array_equal(after.board, f.board)
        and cam.rig[37] == c.rig[37],
        "camera or board guard",
    )
    samples = model_samples(cam, after)
    require(not samples["invalid"].any(), "invalid row or midpoint state")
    curve = cp.intervals(cam)
    parent = cp.intervals(c)
    result = residuals(after, a, cam, init=seed, guard_print=closed, guard_ring=True)
    require(np.isfinite(result["err"]).all() and len(result["err"]) == len(z["err"]), "lost original measurement")
    fixed = at_stations(after, cam, a, z["station"])
    before = z["err"]
    n = len(c.pts)
    q = arrays(folder / "response" / name)
    extra = {}
    if "profile" in gcfg:
        data = read(dest / "inputs.json")
        if "arcs" in data:
            from ..review import ptz_relative_arcs

            packet = arrays(folder / "arc_depth" / data["arcs"] / name)
            r = ptz_relative_arcs.readings(packet)
            if r is not None:
                e, s, _, _ = ptz_relative_arcs.project(after, cam, packet, r)
                require(np.isfinite(e).all(), "lost arc observation")
                extra.update(arc=e, arc_station=s)
        bands = folder / "bands" / data["bands"]
        packet = arrays(bands / name)
        if "words" in data:
            letters = arrays(folder / "words" / data["words"] / name)
            require(np.array_equal(letters["pts"], c.pts), "word clock mismatch")

            def word_replay(target):
                if not len(letters["frame"]):
                    return np.empty((0, 2))
                xyz = pi.words(after, letters["label"], letters["xyz"]) if target is cam else letters["xyz"]
                p = target.project(f.core, letters["frame"], xyz)
                require(not p["status"].any(), "lost printed word")
                return letters["xy"] - p["uv"]

            extra.update(word0=word_replay(c), word=word_replay(cam), stable=letters["stable"])
        if "err" in packet:
            wide = {key[7:]: v for key, v in packet.items() if key.startswith("sample_")}
            r = gr.readings(wide)
            e, station, _ = gr.replay(after, cam, wide, r)
            require(
                np.array_equal(r["frame"], packet["frame"])
                and np.array_equal(wide["pts"], c.pts)
                and np.isfinite(e).all(),
                "lost band observation",
            )
            extra.update(
                band=e,
                band_station=station,
                band0=packet["err"],
                band_frame=r["frame"],
                band_label=wide["labels"][r["pid"]],
                band_x=r["x"],
                band_y=r["y"],
            )
    if len(q["frame"]) > int(q["raw"]):
        obs = arrays(folder / "measurements" / name)
        r = gr.readings(obs)
        e, station, _ = gr.replay(after, cam, obs, r)
        require(
            np.array_equal(r["index"], q["site"])
            and np.array_equal(r["branch"], q["branch"])
            and np.array_equal(r["frame"], q["frame"][int(q["raw"]) :])
            and np.isfinite(e).all(),
            "lost grazing measurement",
        )
        extra.update(
            ice=e,
            ice_station=station,
            rail0=gr.rail_errors(f, c, q, w["metres"]),
            rail=gr.rail_errors(after, cam, q, w["metres"]),
        )
    # Replay observed background pairs, including slow movements and interrupted support.
    source = out / "continuous" / name
    require(digest(source) == tracks[name], "changed transition records")
    rec = arrays(source)
    require(
        str(rec["source"]) == w["source_sha256"]
        and str(rec["camera"]) == sha
        and np.array_equal(rec["tb"], w["tb"]),
        "different transition input",
    )
    old, new, counts = la.range_metrics(f, c, after, cam, rec)
    mid0 = model_samples(c, f)["midpoint_px"]
    for tag, d, poly, mid in (("before", old, parent, mid0), ("after", new, curve, samples["midpoint_px"])):
        for h in ("median", "high", "change", "angular"):
            extra[tag + "_" + h] = d[h]
        for h in ("error_bound", "sampled", "reverse_bound", "side_bound"):
            extra[tag + "_" + h] = poly[h]
        extra[tag + "_midpoint"] = mid[:-1]
    vertical = getattr(cam, "vertical", np.array([]))
    displacement = (samples["centre"] - model_samples(c, f)["centre"]) * float(sc["metres"]) * 100.0
    extra["centre_cm"] = displacement
    path = dest / "replay" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    save_arrays(
        path,
        pts=c.pts,
        tb=z["tb"],
        station=result["s"],
        err=result["err"],
        frozen=fixed,
        previous=before,
        support=old["n"],
        **extra,
    )
    output = dest / "parameters" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    packet = la.camera_packet(z)
    packet.update(
        ctrl=cam.ctrl,
        rig=cam.rig,
        margin=margin,
        logzoom=zoom,
        vertical=vertical,
        coefficients=step[1][len(RIG) : -2],
        mount=m,
        programme=pg,
        shot=k,
        delta=step[1],
    )
    save_arrays(output, **packet)
    return dict(
        name=name,
        parameters=digest(output),
        replay=digest(path),
        exposures=n,
        intervals=n - 1,
        primary=int(z["primary"]),
        original=len(before),
        additional=len(extra.get("ice", [])),
        **(dict(bands=len(extra.get("band", []))) if "profile" in gcfg else {}),
        **(dict(arc_edges=len(extra.get("arc", []))) if "arcs" in gcfg.get("profile", {}) else {}),
        p95_before=np.percentile(abs(before[: int(z["primary"])]), 95),
        p95_after=np.percentile(abs(result["err"][: int(z["primary"])]), 95),
        margin=margin,
    )


def depth_rows(c, f, q, B, chart, metres, info=None):
    """An exposure with two directly observed depths can constrain relative displacement.

    Average within a marking and the blue rail first. Require lateral coverage,
    then increase precision only for a sustained signed discrepancy. The yellow
    rim stays independent because snow and reflections can move its lower edge.
    """
    start = int(q["raw"])
    if start == len(q["frame"]):
        return None
    take = q.get("rail_screen", q["rail_side"] == 0)
    if not np.any(take):
        return None
    frame = q["rail_frame"][take]
    uv = q["rail_uv"][take]
    xyz, n, _, e = ra.rail_projection(f, c, frame, q["rail_pid"][take], q["rail_station"][take], uv, 0.0, metres)
    _, t, J = derivatives(f, c, frame, xyz, n, np.zeros(len(e)), metres)

    def pool(code, x, time, j, err, limit, ice=False):
        count = np.bincount(code, minlength=limit)
        med = la.grouped_percentile(code, err, limit, 0.5)
        good = abs(err - med[code]) < 2.8
        ids = code[good]
        size = np.bincount(ids, minlength=limit)
        low = np.full(limit, 2000.0)
        high = np.zeros(limit)
        np.minimum.at(low, ids, x[good])
        np.maximum.at(high, ids, x[good])
        valid = (size >= 3) & (high - low >= 120) & (size >= count * 0.5)
        avg = sparse.csr_matrix((1.0 / size[ids], (ids, np.flatnonzero(good))), shape=(limit, len(code)))
        local = avg @ local_design(c, time, j, B)
        columns = [j[:, 3:9]]
        if chart is not None:
            columns.append(j[:, 5, None] * (cp.spline_basis(c, time) @ chart))
        columns.append(j[:, 9:])
        if info is not None:
            columns.append(mp.columns(info, j, start) if ice else np.zeros((len(j), mp.count(info[-1]))))
        columns.append(err)
        return local, avg @ np.column_stack(columns), valid

    A, a, ok = pool(frame, uv[:, 0], t, J, e, len(c.pts))
    # Opposite arcs carry independent evidence on the ring width. Fitting
    # their mean can hide opposing biases and turn an initially good arc bad.
    protect = 0 if info is None else info[-1].get("branch_precision", 0)
    index = q["material"] if not protect else 3 * q["material"] + q["branch"]
    num = int(index.max() + 1)
    s = slice(start, None)
    code = q["frame"][s] * num + index
    D, d, m = pool(code, q["ice_x"], q["time"][s], q["J"][s], q["err"][s], len(c.pts) * num, True)
    ii = np.flatnonzero(m & np.repeat(ok, num))
    if not len(ii):
        return None
    v = d[ii] - a[ii // num]
    error = v[:, -1]
    strong = np.zeros(len(m))
    strong[ii] = np.sign(error) * np.clip((abs(error) - 2.0) / 3.0, 0.0, 1.0)
    from scipy.ndimage import uniform_filter1d

    score = uniform_filter1d(strong.reshape(-1, num), 5, axis=0, mode="constant").ravel()[ii]
    scale = np.sqrt(
        np.minimum(1.0, 5.0 / np.maximum(1.0e-6, abs(error))) * np.maximum(0.0, score * np.sign(error)) ** 2
    )
    if protect:
        support = uniform_filter1d(
            np.isin(np.arange(len(m)), ii).astype(float).reshape(-1, num), 5, axis=0, mode="constant"
        ).ravel()[ii]
        factor = np.where((ii % num) % 3 == 0, 1.0, 0.5)
        scale = np.sqrt(
            (scale**2 + protect * support**2) * factor * np.minimum(1.0, 6.0 / np.maximum(1.0e-6, abs(error)))
        )
    local = (D[ii] - A[ii // num]).multiply(scale[:, None]).tocsr()
    return local, v * scale[:, None]


def verify_all(ctx, job, cfg, out, gcfg, dest, steps, workers):
    base, cc, trial, manifest = setup(ctx, cfg, out, gcfg)
    pf = trial / "diags" / "parameters"
    parent = read(pf / "cameras.json")
    require(set(parent["files"]) == set(steps), "partial joint verification")
    tracks = read(out / "continuous" / "files.json")
    dest.mkdir(parents=True, exist_ok=True)
    book = dest / "verified.json"
    records = read(book) if book.exists() else {}
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in cv.items(ctx, job):
            name = item[0] + "/" + item[1] + ".npz"
            if name in records:
                require(
                    all(records[name][h] == digest(dest / h / name) for h in ("parameters", "replay")),
                    "changed replay",
                )
            else:
                pending[name] = pool.submit(
                    verify, item, base, cc, trial, manifest, out, gcfg, dest, steps[name], tracks
                )
        for name, future in pending.items():
            info = future.result()
            records[name] = info
            save_json(book, records)
            print(name, round(float(info["p95_before"]), 2), round(float(info["p95_after"]), 2), flush=True)
    require(
        set(records) == set(steps)
        and sum(r["original"] for r in records.values()) == read(trial / "proposal.json")["originals"],
        "incomplete original replay",
    )
    root = dest / "parameters"
    sc = arrays(pf / "scene.npz")
    values = next(iter(steps.values()))[1][-2:]
    require(all(np.array_equal(v[1][-2:], values) for v in steps.values()), "unshared optical plane")
    cm = sc["cm"].copy()
    cm[-2:] += values
    sc.update(cm=cm, marking_plane=sc["plane_basis"] * cm[-2:])
    if "profile" in gcfg:
        coeff = next(iter(steps.values()))[2]
        require(all(np.array_equal(v[2], coeff) for v in steps.values()), "unshared marking profile")
        sc = mp.update(sc, gcfg["profile"], coeff)
        cm = sc["cm"]
    save_arrays(root / "scene.npz", **sc)
    record = dict(
        schema="rinkspace.grazing-parameters/1",
        source=digest(pf / "cameras.json"),
        grid=gcfg["grid"],
        scene=digest(root / "scene.npz"),
        files={k: v["parameters"] for k, v in records.items()},
    )
    save_json(root / "cameras.json", record)
    for name, step in steps.items():
        cam, tb, scene = la.open_camera(root, name, full_scene=True)
        c, t, sc = la.open_camera(pf, name, full_scene=True)
        forward, rebuilt = apply(c, sc, step, gcfg["fit"]["seconds"], gcfg["grid"], gcfg.get("profile"))
        require(
            np.array_equal(cam.pts, c.pts)
            and np.array_equal(cam.time, c.time)
            and np.array_equal(tb, t)
            and np.array_equal(cam.ctrl, forward.ctrl)
            and np.array_equal(cam.rig, forward.rig)
            and np.array_equal(scene["cm"], cm),
            "camera roundtrip",
        )
        require(all(np.array_equal(scene[h], rebuilt[h]) for h in rebuilt), "scene roundtrip")
    return records


def load_system(dest, records):
    path = dest / "systems.npz"
    require(read(dest / "systems.json")["sha"] == digest(path), "changed joint system")
    system = {n: {} for n in records}
    for h, v in arrays(path).items():
        name, k = h.rsplit(":", 1)
        system[name][k] = v if v.ndim else str(v)
    require(all({"x", "H", "group", "mount"}.issubset(r) for r in system.values()), "incomplete joint system")
    return system


def fit(ctx, job, cfg, out, gcfg, workers):
    import hashlib
    import json

    gcfg = dict(gcfg)
    cap = gcfg.pop("cap", None)
    competition = gcfg.get("profile", {}).get("competition")
    confidence = gcfg.get("confidence")
    if "arcs" in gcfg.get("profile", {}):
        require(confidence is not None, "paired arcs require the confidence control")
    root = (out / "grazing").resolve()
    if confidence is not None:
        require(competition and "recheck" in gcfg["profile"], "confidence requires screened ice evidence")
    if competition:
        # A clean run also needs the stripe-only identity pass. Its verified
        # camera is an input to the veto, never a free choice per shot.
        ref = (root / competition["reference"]).resolve()
        require(ref.parent == root and "recheck" in gcfg["profile"], "invalid competing reference")
        if not (ref / "verified.json").is_file() or not (ref / "parameters/cameras.json").is_file():
            profile = {k: v for k, v in gcfg["profile"].items() if k not in ("competition", "arcs")}
            warm_cfg = dict(gcfg, profile=profile)
            warm_cfg.pop("confidence", None)
            warm, _ = fit(ctx, job, cfg, out, warm_cfg, workers)
            require(warm.resolve() == ref, "wrong preliminary pass")
    records = prepare(ctx, job, cfg, out, gcfg, workers)
    trial = gr.trial_path(out, gcfg)
    frame = next(iter(ctx[0].values()))
    scene = arrays(trial / "diags" / "parameters" / "scene.npz")
    field = la.candidate_field(frame, scene)
    folder = None
    word_folder = None
    stripe_folder = None
    identity_folder = None
    profile = gcfg.get("profile")
    if profile:
        folder = mp.sites(out / "grazing", trial, field, gcfg, workers)
        if profile.get("word_weight"):
            word_folder = mp.word_sites(ctx, job, out, workers, profile["lag_ms"])
        if profile.get("cross"):
            from ..review import ptz_band_review as br

            stripe_folder = br.prepare(ctx, job, out, gcfg, workers)
        if profile.get("recheck"):
            from ..review import ptz_material_recheck as mr

            require(stripe_folder is not None, "material checks require stripe measurements")
            pixels = mr.capture(ctx, job, cfg, out, gcfg, workers)
            identity_folder = mr.resolve(ctx, job, cfg, out, gcfg, pixels, stripe_folder, folder, workers)
    key = dict(
        schema="rinkspace.grazing-fit/1",
        config=gcfg,
        measurements=digest(out / "grazing" / "measurements" / "files.json"),
        response=digest(out / "grazing" / "response" / "files.json"),
        parameters=digest(trial / "diags" / "parameters" / "cameras.json"),
    )
    if folder:
        key.update(bands=folder.name, band_digest=digest(folder / "files.json"))
    if word_folder:
        key.update(words=word_folder.name, word_digest=digest(word_folder / "files.json"))
    if stripe_folder:
        key.update(cross=stripe_folder.name, cross_digest=digest(stripe_folder / "files.json"))
    if identity_folder:
        key.update(
            pixels=pixels.name,
            pixel_digest=digest(pixels / "files.json"),
            recheck=identity_folder.name,
            recheck_digest=digest(identity_folder / "files.json"),
        )
    confidence_folder = None
    if confidence is not None:
        confidence_folder = ot.prepare(ctx, job, cfg, out, gcfg, identity_folder, workers)
        key.update(confidence=confidence_folder.name, confidence_digest=digest(confidence_folder / "files.json"))
    arc_folder = None
    if profile and "arcs" in profile:
        from ..review import ptz_relative_arcs

        require(confidence_folder and word_folder and stripe_folder, "missing paired arc inputs")
        opts = profile["arcs"]
        binding = opts["reference"]
        control = (root / binding["key"]).resolve()
        require(control.parent == root, "invalid paired arc control")
        if not (control / "verified.json").is_file() or not (control / "parameters/cameras.json").is_file():
            base_profile = {k: v for k, v in profile.items() if k != "arcs"}
            parent, _ = fit(ctx, job, cfg, out, dict(gcfg, profile=base_profile), workers)
            require(parent.resolve() == control, "wrong annulus preliminary pass")
        require(
            digest(control / "systems.json") == binding["systems"]
            and digest(control / "verified.json") == binding["sha256"]
            and digest(control / "parameters/cameras.json") == binding["cameras"],
            "changed paired arc control",
        )
        control_field = la.candidate_field(frame, arrays(control / "parameters/scene.npz"))
        arc_folder = ptz_relative_arcs.capture(out, control, control_field, opts, gcfg["hud"], workers)
        key.update(arcs=arc_folder.name, arc_digest=digest(arc_folder / "files.json"))
        mr.baseline(key, control)
    crown_folder = None
    if cap is not None:
        from ..review import ptz_cap_review as cr

        binding = cap["reference"]
        ref = (root / binding["key"]).resolve()
        require(ref.parent == root and arc_folder is not None, "wrong crown baseline")
        if not (ref / "verified.json").is_file() or not (ref / "parameters/cameras.json").is_file():
            generated, _ = fit(ctx, job, cfg, out, gcfg, workers)
            require(generated.resolve() == ref, "wrong preliminary crown pass")
        require(
            read(ref / "inputs.json") == key
            and digest(ref / "systems.json") == binding["systems"]
            and digest(ref / "verified.json") == binding["sha256"]
            and digest(ref / "parameters/cameras.json") == binding["cameras"],
            "changed crown baseline",
        )
        crown_folder = cr.extract(out, workers)
        opts = {k: v for k, v in cap.items() if k != "installation"}
        metres = float(scene["metres"])
        reference_field = la.candidate_field(frame, arrays(ref / "parameters/scene.npz"))
        anchor = cr.calibrate(crown_folder, ref, reference_field, metres, opts, workers)
        profile = dict(
            profile,
            crown=dict(opts, metres=metres, **anchor),
            installation=pi.design(field, scene, cap["installation"]),
        )
        gcfg = dict(gcfg, profile=profile)
        key.update(config=gcfg, crowns=crown_folder.name, crown_digest=digest(crown_folder / "files.json"))
        mr.baseline(key, ref)
    token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    dest = out / "grazing" / token
    dest.mkdir(parents=True, exist_ok=True)
    inputs = dest / "inputs.json"
    if inputs.exists():
        require(read(inputs) == key, "different joint input")
    else:
        save_json(inputs, key)
    path = dest / "systems.npz"
    book = dest / "systems.json"
    screened = "rms_slack" in (profile or {}).get("installation", {})
    if screened:
        original, baseline = pi.control_input(key)
        warm = root / baseline
    if book.exists():
        system = load_system(dest, records)
        if screened:
            require(
                digest(dest / "screen.json") == read(book)["screen"]
                and all(
                    np.array_equal(x["screened"], read(dest / "screen.json")["bounded"]) for x in system.values()
                ),
                "changed print constraints",
            )
    elif screened and (warm / "systems.json").is_file():
        require(read(warm / "inputs.json") == original, "wrong print evidence")
        system = load_system(warm, records)
    else:
        system = build_system(
            out,
            trial,
            gcfg["fit"],
            workers,
            grid=gcfg["grid"],
            mounts=gcfg["mounts"],
            field=field,
            profile=profile,
            folder=folder,
            word_folder=word_folder,
            stripe_folder=stripe_folder,
            identity_folder=identity_folder,
            confidence_folder=confidence_folder,
            confidence=confidence,
            arc_folder=arc_folder,
            crown_folder=crown_folder,
            archives={
                pg + "/" + k + ".npz": (task, arch)
                for pg, task in ctx[0].items()
                for k, arch in task.get("registered", {}).items()
            },
            control_steps=solve(load_system(control, records), prior=gcfg["prior"]) if arc_folder else None,
        )
        raw_dest = warm if screened else dest
        if screened:
            raw_dest.mkdir(exist_ok=True)
            if (raw_dest / "inputs.json").exists():
                require(read(raw_dest / "inputs.json") == original, "wrong unscreened system")
            else:
                save_json(raw_dest / "inputs.json", original)
        save_arrays(
            raw_dest / "systems.npz", **{name + ":" + k: v for name, d in system.items() for k, v in d.items()}
        )
        save_json(raw_dest / "systems.json", dict(sha=digest(raw_dest / "systems.npz")))
    if screened and not book.exists():
        step, guards = pi.screen(system, gcfg, root, trial, field, word_folder, workers)
        save_json(dest / "screen.json", guards)
        for record in system.values():
            record["screened"] = step
        save_arrays(path, **{name + ":" + k: v for name, d in system.items() for k, v in d.items()})
        save_json(book, dict(sha=digest(path), screen=digest(dest / "screen.json")))
    steps = solve(system, prior=gcfg["prior"])
    print("joint verification", dest, flush=True)
    verified = verify_all(ctx, job, cfg, out, gcfg, dest, steps, workers)
    if arc_folder:
        book = read(arc_folder / "files.json")
        require(all(verified[n]["arc_edges"] == 2 * book[n]["sides"] for n in records), "lost paired arc")
    if folder:
        band_records = read(folder / "files.json")
        require(all(verified[n]["bands"] == band_records[n]["extra"] for n in records), "lost band sites")
    require(
        all(
            verified[n]["additional"] == r["new"] and verified[n]["original"] == r["original"]
            for n, r in records.items()
        ),
        "lost measurement",
    )
    return dest, system


def flow_trust(f, c, B, chart, metres, motion):
    """Limit change in predicted displacement at actual background track locations.

    A ray with approximate depth regularises motion only. It is not an additional
    measured world landmark. Use the full track set in the subsequent replay.
    """
    from .ptz_resection import navigation_xyz

    require(
        np.array_equal(c.pts, motion["pts"]) and np.array_equal(motion["checked"], np.arange(len(c.pts) - 1)),
        "incomplete motion clock",
    )
    a = motion["capture"]
    v = a[a[:, 9] > 0.0]
    if not len(v):
        return None
    # One position per occupied screen cell; cap the precision per interval.
    cell = (
        v[:, 0].astype(int) * 12
        + (v[:, 1] // 480).astype(int).clip(0, 3)
        + 4 * (v[:, 2] // 360).astype(int).clip(0, 2)
    )
    keep = np.unique(cell, return_index=True)[1]
    frame = v[keep, 0].astype(int)
    uv = v[keep, 1:3]
    pose = c.pose(f.core, c.time[frame] + c.rig[37] * (uv[:, 1] / 1079.0 - 0.5))
    xyz = navigation_xyz(f.board, pose, uv)
    ix = frame.repeat(2)
    normal = np.tile(np.eye(2), (len(frame), 1))
    weight = 1.0 / np.sqrt(np.bincount(frame)[ix])

    def design(i):
        _, t, J = derivatives(f, c, i, xyz.repeat(2, axis=0), normal, np.zeros(len(i)), metres)
        local = local_design(c, t, J, B)
        cols = [J[:, 3:9]]
        if chart is not None:
            cols.append(J[:, 5, None] * (cp.spline_basis(c, t) @ chart))
        cols.append(np.zeros((len(t), 3)))
        return local, np.column_stack(cols)

    A, a = design(ix)
    C, b = design(ix + 1)
    return (C - A).multiply(weight[:, None]).tocsr(), (b - a) * weight[:, None]
