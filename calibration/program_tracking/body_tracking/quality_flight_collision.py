"""Compact native-chart repair of intersecting rigid skates on ProgrammeMotion."""

import numpy as np
from .programme_skin_interior import closed_faces, inner_points
from .programme_surface import edge_triangle
from rinkspace.viewer3d.open_boot_topology import shell_triangles


def shell_geometry(m, t):
    st = m(t)
    return st["joints"][:, [7, 8], None] + np.einsum(
        "nfij,fvj->nfvi", st["rotations"][:, [7, 8]], m.packet["boot_shell_local_m"]
    )


def shell_screen(gear, reference):
    """All original triangle edges vs opposite faces + all vertices in both directions.

    Cap is used for winding only. Depth threshold is the existing >5mm witness definition.
    Global source & triangle indices here use (foot, local vertex), not whole-player numbering.
    """
    import torch

    T = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float32)
    faces = [shell_triangles(g) for g in reference]
    capped = [closed_faces(f, 14) for f in faces]
    n = len(gear)
    depth = np.zeros(n)
    counts = np.zeros(n, dtype=int)
    witness = []
    rows = np.stack(
        np.meshgrid(np.arange(len(faces[0])), np.arange(len(faces[1])), indexing="ij"), axis=-1
    ).reshape(-1, 2)
    for i, g0 in enumerate(gear):
        g = g0 - g0.mean(axis=(0, 1))
        best = None
        if ((g[0].min(0) <= g[1].max(0)) & (g[1].min(0) <= g[0].max(0))).all():
            a, b = [g[s][faces[s]] for s in range(2)]
            ta, tb = a[rows[:, 0]], b[rows[:, 1]]
            active = np.all((ta.min(1) <= tb.max(1)) & (tb.min(1) <= ta.max(1)), axis=1)
            if active.any():
                ta, tb = ta[active], tb[active]
                hit = np.zeros(len(ta), bool)
                for A, B in ((ta, tb), (tb, ta)):
                    for k in range(3):
                        hit |= edge_triangle(A[:, k], A[:, (k + 1) % 3], B)[0]
                counts[i] = hit.sum()
            for s in range(2):
                other = 1 - s
                tri, loops = capped[other]
                v = np.vstack((g[other], *[g[other, l].mean(0) for l in loops]))
                hits = inner_points(T(g[s]), T(v[tri]), len(faces[other]))
                for vertex, face, d, *_ in hits:
                    if d * 1000 > depth[i]:
                        depth[i] = d * 1000
                        best = dict(
                            from_side=s, vertex=vertex, to_side=other, face=faces[other][face].tolist()
                        )
        witness.append(best)
    return dict(face_pairs=counts, depth_mm=depth, witness=witness)


def separating_axes(g, root_r, jac):
    """Choose continuous half-space normals; the support values use EVERY rigid vertex.

    Normals are expressed in the rotating pelvis, not fixed in image or arena coordinates.
    A positive support gap is a conservative separation certificate even for a concave shell.
    """
    k = np.arange(196)
    y = 1 - 2 * (k + 0.5) / len(k)
    phi = k * (np.pi * (3 - np.sqrt(5)))
    s = np.sqrt(1 - y * y)
    directions = np.vstack([np.stack([s * np.cos(phi), y, s * np.sin(phi)], 1), np.eye(3), -np.eye(3)])
    body = (g - g.mean(axis=(1, 2), keepdims=True)) @ root_r[:, None]
    pro = body @ directions.T
    gap = pro[:, 0].min(1) - pro[:, 1].max(1)
    J = jac @ root_r
    uv = J @ directions.T
    visibility = np.linalg.norm(uv, axis=1) / np.linalg.norm(J, axis=-1).mean(-1)[:, None]
    cost = (np.maximum(0, 0.005 - gap) / 0.045) ** 2 * (0.7 + 0.9 * visibility**2) - 0.07 * np.clip(
        gap / 0.08, -2, 1
    )
    delta = 1 - np.clip(directions @ directions.T, -1, 1)
    links = 14 * delta
    d = cost[0]
    parents = []
    for row in cost[1:]:
        allc = d[:, None] + links
        best = allc.argmin(0)
        parents.append(best)
        d = allc.min(0) + row
    path = [int(d.argmin())]
    for parent in parents[::-1]:
        path.append(int(parent[path[-1]]))
    return directions[path[::-1]], gap[np.arange(len(gap)), path[::-1]]


def certify(m, native, max_depth=9):
    """Sufficient swept separation, in the moving pelvis frame; no static sphere proxy.

    Bound the true normalized-quaternion angular speed on each cubic subinterval using its
    Bezier derivative hull and a lower norm bound. A midpoint separating plane remains free
    of both rigid vertex hulls if its projected margin exceeds both swept-radius bounds.
    Never infer collision from an inconclusive certificate. Tiny numeric safety slack is
    subtracted; this is floating point engineering verification, not interval arithmetic.
    """
    from scipy.spatial import ConvexHull
    from scipy.interpolate import CubicHermiteSpline

    if not isinstance(m.rot, CubicHermiteSpline):
        raise ValueError("Only the registered native cubic chart has a derivative bound")
    native = np.asarray(native)
    idx = np.searchsorted(m.times, native)
    np.testing.assert_array_equal(m.times[idx], native)
    np.testing.assert_array_equal(np.diff(idx), 1)
    p = m.packet
    legs = np.array([[1, 4, 7], [2, 5, 8]])
    geo = p["boot_shell_local_m"]
    rest = p["rest"]
    rad = np.linalg.norm(geo, axis=2).max(1)
    lengths = np.linalg.norm(np.diff(rest[legs], axis=1), axis=2)
    radii = np.stack((rad + lengths.sum(1), rad + lengths[:, 1], rad), 1)
    edges = []
    faces = []
    for v in geo:
        tr = ConvexHull(v).simplices
        edges.append(
            np.unique(np.sort(np.concatenate([tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]]), axis=1), axis=0)
        )
        faces.append(tr)
    todo = np.stack((native[:-1], native[1:]), 1)
    good = []
    leaves = []
    evals = 0
    for level in range(max_depth + 1):
        if not len(todo):
            break
        failed = []
        for a, b in todo:
            h = b - a
            mid = (a + b) / 2
            st = m([mid])
            g = (shell_geometry(m, [mid])[0] - st["joints"][0, 0]) @ st["rotations"][0, 0]
            axes = []
            es = []
            for s in range(2):
                tri = g[s, faces[s]]
                axes.append(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
                ed = edges[s]
                es.append(g[s, ed[:, 0]] - g[s, ed[:, 1]])
            axes.append(np.cross(es[0][:, None], es[1][None]).reshape(-1, 3))
            d = np.vstack(axes)
            ln = np.linalg.norm(d, axis=1)
            d = d[ln > 1e-10] / ln[ln > 1e-10, None]
            pr = g @ d.T
            gap = float(np.maximum(pr[0].min(0) - pr[1].max(0), pr[1].min(0) - pr[0].max(0)).max())
            q0, q1 = m.rot([a, b])[:, legs]
            v0, v1 = m.rot([a, b], 1)[:, legs]
            B = np.stack([q0, q0 + h * v0 / 3, q1 - h * v1 / 3, q1])
            direction = m.rot([mid])[0, legs]
            direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
            rho = (B * direction).sum(-1).min(0)
            D = np.linalg.norm(np.diff(B, axis=0), axis=-1).max(0) * 3 / h
            bound = float((2 * D / np.maximum(rho, 1e-15) * radii).sum())
            lower = gap - h * 0.5 * bound - 2e-8
            evals += 1
            if rho.min() > 0 and lower > 0:
                good.append(lower)
            elif level < max_depth:
                failed.extend(((a, mid), (mid, b)))
            else:
                leaves.append([a, b])
        todo = failed
    return dict(
        certified=not leaves,
        leaves_certified=len(good),
        tested_intervals=evals,
        minimum_certified_clearance_mm=1000 * min(good) if good else None,
        unproven_leaf_s=leaves,
    )


def order_error(before, after):
    """Do not penalize a grazing zero crossing of two uncertain model centres."""
    return (-before.sign() * after - 0.003).clamp_min(0) * ((before.abs() - 0.003) / 0.008).clamp(0, 1)


def speed_tail(candidate, base):
    """Do not trade a real high-speed free foot for a sudden new loaded-foot peak."""
    excess = (candidate.amax(dim=(0, 2)) - base.amax(dim=(0, 2)) - 0.03).clamp_min(0)
    return (excess / 0.16).square().sum()


def image_nodes(st):
    # Knee outline proxy, lower white shoe (sole heel/toe midpoint), and finite steel polyline.
    sk = st["skates"]
    return np.concatenate((st["joints"][:, 4:6, None], sk[:, :, 1:3].mean(2, keepdims=True), sk[:, :, 3:]), 2)


def fit_window(m, cam, ix, observations, *, iterations=140, log=None, guard=1.0):
    """Small deterministic CPU trial. Native q controls; exact normalized Hermite through subframes.

    Image solve uses a local camera Jacobian; caller rechecks with exact moving-row projection.
    Returns a copy; only 6 explicitly authorized quaternions at strictly interior knots can differ.
    """
    import torch
    from .programme_world_player import equipment
    from .programme_world_motion import quat_matrices
    from .quality_leg import product, mat, angle_quat

    torch.set_num_threads(1)
    T = lambda x: torch.as_tensor(x, dtype=torch.float64)
    p = m.packet
    if "contact_curve_pts" in p or "stance_ik_curve_pts" in p:
        raise ValueError("Extra subframe rotations require an explicit chart")
    ix = np.asarray(ix)
    t = m.times[ix]
    dt = np.diff(t)
    n = len(t)
    legs = np.array([[1, 4, 7], [2, 5, 8]])
    if len(ix) < 8 or not np.all(np.diff(ix) == 1) or not np.allclose(dt, dt[0], atol=1e-12):
        raise ValueError("Needs contiguous uniform native knots")
    raw = p["local_quaternion"][ix[:, None, None], legs[None]]
    baseq = T(raw / np.linalg.norm(raw, axis=-1, keepdims=True))
    sec = np.r_[np.repeat(np.arange(n - 1), 4), n - 2]
    u = np.r_[np.tile(np.arange(4) / 4, n - 1), 1.0]
    ts = t[sec] + u * dt[sec]
    st = m(ts)
    roots = st["rotations"][:, 0]
    rr = T(roots)
    hip = T(st["joints"][:, 1:3])
    rest = p["rest"]
    geo = equipment(p)
    gear = T(geo)
    marks = T(
        np.concatenate((p["mount_local_m"][:, 1:3].mean(1, keepdims=True), p["mount_local_m"][:, 3:]), 1)
    )
    sc = cam.info["metres_per_scene_unit"]
    orig = image_nodes(st)[::4]
    uv, J = cam.with_jacobian(orig.reshape(n, -1, 3) / sc, ix)
    uv = T(uv.reshape(n, 2, 5, 2))
    J = J.reshape(n, 2, 5, 2, 3) / sc
    # Derivatives of the untouched end knots come from their real outside neighbours.
    dq = m.rot(t[[0, -1]], 1)[:, legs]
    ends = T(dq)
    h = T(
        np.stack(
            [
                2 * u**3 - 3 * u**2 + 1,
                (u**3 - 2 * u**2 + u) * dt[sec],
                -2 * u**3 + 3 * u**2,
                (u**3 - u**2) * dt[sec],
            ],
            1,
        )[:, :, None, None, None]
    )
    seg = torch.as_tensor(sec)
    ih = T(rest[[4, 5]] - rest[[1, 2]])
    ik = T(rest[[7, 8]] - rest[[4, 5]])
    it = T(rest[[10, 11]] - rest[[7, 8]])
    toe = T(quat_matrices(m.rot(ts)[:, [10, 11]]))
    lens = T(dt[0])
    center0 = T(st["com"])
    mass_i = np.flatnonzero(np.isin(p["mass_ids"], [1, 2, 4, 5, 7, 8, 10, 11]))
    massj = p["mass_ids"][mass_i]
    side = np.isin(massj, [2, 5, 8, 11]).astype(int)
    level = np.searchsorted([2, 5, 8, 11], massj)
    mass = T(p["mass_fraction"][mass_i])
    ofs = T(p["mass_offsets"][mass_i])
    inertia = T(p["mass_inertia"][mass_i])
    timestep = (ts[-1] - ts[0]) / (len(ts) - 1)
    mv = lambda A, x: (A @ x[..., None]).squeeze(-1)

    def state(q):
        v = (q[2:] - q[:-2]) / (2 * lens)
        v = v - q[1:-1] * (v * q[1:-1]).sum(-1, keepdim=True)
        v = torch.cat([ends[:1], v, ends[1:]])
        quat = h[:, 0] * q[seg] + h[:, 1] * v[seg] + h[:, 2] * q[seg + 1] + h[:, 3] * v[seg + 1]
        L = mat(quat / quat.norm(dim=-1, keepdim=True))
        R = rr[:, None] @ L[:, :, 0]
        K = R @ L[:, :, 1]
        A = K @ L[:, :, 2]
        k = hip + mv(R, ih)
        a = k + mv(K, ik)
        tr = a + mv(A, it)
        positions = torch.stack((hip, k, a, tr), 2)
        rots = torch.stack((R, K, A, A @ toe), 2)
        mr = rots[:, side, level]
        mc = positions[:, side, level] + mv(mr, ofs)
        cm = (mc * mass[None, :, None]).sum(1)
        dc = (mc[2:] - mc[:-2] - center0[2:, None] + center0[:-2, None]) / (2 * timestep)
        dr = (mr[2:] - mr[:-2]) @ mr[1:-1].transpose(-1, -2) / (2 * timestep)
        om = 0.5 * torch.stack(
            (
                dr[:, :, 2, 1] - dr[:, :, 1, 2],
                dr[:, :, 0, 2] - dr[:, :, 2, 0],
                dr[:, :, 1, 0] - dr[:, :, 0, 1],
            ),
            -1,
        )
        Im = mr[1:-1] @ inertia @ mr[1:-1].transpose(-1, -2)
        H = (
            (torch.cross(mc[1:-1] - center0[1:-1, None], dc, dim=-1) + mv(Im, om)) * mass[None, :, None]
        ).sum(1)
        g = a[:, :, None] + mv(A[:, :, None], gear)
        mark = torch.cat([k[:, :, None], a[:, :, None] + mv(A[:, :, None], marks)], 2)
        return cm, H, g, mark, k, a

    origstate = state(baseq)
    cm0, H0, g0, mark0, k0, a0 = origstate
    np.testing.assert_allclose(mark0.numpy()[::4], orig, atol=1e-10)
    Jq = np.stack([np.interp(ts, t, J[:, 0, 1, l, z]) for l in range(2) for z in range(3)], -1).reshape(
        -1, 2, 3
    )
    axes, _ = separating_axes(g0.numpy(), roots, Jq)
    direction = mv(rr, T(axes))
    jproj = T(J)
    params = torch.nn.Parameter(torch.zeros((n - 6, 2, 3, 3), dtype=torch.float64))
    zero = torch.zeros((3, 2, 3, 3), dtype=torch.float64)
    tracker = []
    active = {int(p["pts"][v]): i for i, v in enumerate(ix)}
    photos = []
    for row in observations:
        if row["pts"] not in active or row.get("use", "development") == "diagnostic":
            continue
        photos.append(
            (active[row["pts"]], int(row["side"]), row["kind"], T(row["xy"]), float(row["uncertainty_px"]))
        )

    def evaluate():
        v = torch.cat((zero, params, zero))
        q = product(baseq, angle_quat(v))
        cm, H, g, mark, k, a = state(q)
        change = cm - cm0
        d = direction[:, None, :]
        gap = (g[:, 0] * d).sum(-1).amin(-1) - (g[:, 1] * d).sum(-1).amax(-1)
        target = 0.004
        penetr = (target - gap).clamp_min(0)
        cm_speed = (change[2:] - change[:-2]) / (2 * timestep)
        cm_acc = (change[2:] - 2 * change[1:-1] + change[:-2]) / timestep**2
        duv = mv(jproj, (mark - mark0)[::4])
        pr = uv + duv
        photo = []
        for i, s, knd, xy, sigma in photos:
            if knd == "steel":
                rail = pr[i, s, 2:]
                diff = rail[1:] - rail[:-1]
                w = xy[:, None] - rail[:-1]
                frac = ((w * diff).sum(-1) / diff.square().sum(-1).clamp_min(0.01)).clamp(0, 1)
                res = (w - frac[..., None] * diff).square().sum(-1).amin(-1).mean() / sigma**2
            else:
                node = pr[i, s, 0 if knd == "knee" else 1]
                err = torch.maximum(xy[0] - node, node - xy[1]).clamp_min(0)
                res = err.square().sum() / sigma**2
            photo.append(2 * ((1 + res).sqrt() - 1))
        # Guard anatomically meaningful crossings: left/right order (body X, Z), and no extra shin crowding.
        local = lambda delta: mv(rr.transpose(-1, -2), delta)
        old = local(a0[:, 0] - a0[:, 1])
        new = local(a[:, 0] - a[:, 1])
        ordloss = (-torch.sign(old) * new).clamp_min(0) * old.abs().div(0.03).clamp(max=1)
        segments = torch.linspace(0.15, 1.0, 7, dtype=torch.float64)[None, None, :, None]
        sh = k[:, :, None] + segments * (a - k)[:, :, None]
        sho = k0[:, :, None] + segments * (a0 - k0)[:, :, None]
        dist = torch.cdist(sh[:, 0], sh[:, 1])
        dist0 = torch.cdist(sho[:, 0], sho[:, 1])
        shin = (torch.minimum(dist0, torch.full_like(dist0, 0.105)) - dist).clamp_min(0)
        pieces = dict(
            gap=(penetr / 0.00085).square().mean(),
            com=(change / 0.00042).square().mean() * guard,
            vcom=(cm_speed / 0.022).square().mean() * guard,
            acom=(cm_acc / 1.8).square().mean() * guard,
            momentum=((H - H0) / 0.012).square().mean() * guard,
            pose=(v / 0.105).square().mean(),
            smooth=(torch.diff(v, n=2, dim=0) / 0.045).square().mean(),
            film_drift=(duv / 11).square().mean(),
            order=(ordloss[:, [0, 2]] / 0.008).square().mean(),
            shin=(shin / 0.004).square().mean(),
            source=torch.stack(photo).mean() * 1.7 if photo else 0 * v.sum(),
        )
        if guard > 1:
            # Anatomical side order of physical shell material and knees, and both blades' velocity tails.
            S = lambda x: local(x[:, 0] - x[:, 1])
            x0 = g0[:, :, :14].mean(2)
            x = g[:, :, :14].mean(2)
            tail_speed = lambda x: torch.linalg.vector_norm(
                (x[2:, :, 2:] - x[:-2, :, 2:]) / (2 * timestep), dim=-1
            )
            pieces["material_order"] = (order_error(S(x0), S(x)) / 0.002).square().mean() + (
                order_error(S(k0), S(k)) / 0.002
            ).square().mean()
            pieces["steel_speed_excess"] = (
                ((tail_speed(mark) - tail_speed(mark0) - 0.8).clamp_min(0) / 0.7).square().mean()
            )
            pieces["source"] = pieces["source"] * 4
            if guard >= 8:
                pieces["per_foot_peak"] = speed_tail(tail_speed(mark), tail_speed(mark0))
        loss = sum(pieces.values())
        return loss, q, pieces

    opt = torch.optim.LBFGS(
        [params],
        lr=0.88,
        max_iter=iterations,
        history_size=35,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-11,
    )

    def closure():
        opt.zero_grad()
        loss, _, pieces = evaluate()
        loss.backward()
        tracker.append(float(loss.detach()))
        if log and (len(tracker) == 1 or len(tracker) % 35 == 0):
            log(
                stage="local_evaluation",
                evaluation=len(tracker),
                objective=tracker[-1],
                terms={k: float(a.detach()) for k, a in pieces.items()},
            )
        return loss

    opt.step(closure)
    loss, q, pieces = evaluate()
    out = p["local_quaternion"].copy()
    out[ix[3:-3, None, None], legs[None]] = q.detach().numpy()[3:-3]
    return out, dict(
        evaluations=len(tracker),
        first_loss=tracker[0],
        last_loss=float(loss.detach()),
        terms={k: float(a.detach()) for k, a in pieces.items()},
        active_native_pts=p["pts"][ix[3:-3]].tolist(),
        pelvis_axes=axes.tolist(),
        guard=guard,
    )
