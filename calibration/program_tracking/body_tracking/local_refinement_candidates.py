"""Bounded local proposals on a frozen exposure clock. All fit scales come from the request."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.linalg import solveh_banded
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from rinkspace.local_refinement.contracts import require
from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat
from .continuous_skate_mount import _swing, move_ankle_endpoints
from .local_refinement_splice import Q, LEGS, IK


def schedule(jobs, execute, workers):
    """Level barriers, stable input order and deterministic failures for a dependency DAG."""
    require(type(workers) is int and workers > 0, "invalid worker count")
    tasks = {j["id"]: j for j in jobs}
    require(len(tasks) == len(jobs), "duplicate job")
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while tasks:
            ready = [k for k, j in tasks.items() if set(j.get("after", ())) <= results.keys()]
            require(ready, "unknown or cyclic dependency")
            pending = [
                (k, pool.submit(execute, tasks[k], {i: results[i] for i in tasks[k].get("after", ())}))
                for k in ready
            ]
            for k, f in pending:
                results[k] = f.result()
                del tasks[k]
    return [results[j["id"]] for j in jobs]


def compare_combinations(groups, evaluate):
    """Every joint choice, including the all-parent and each single substitution."""
    require(
        len(groups) >= 2 and all(sum(item["parent"] for item in pool) == 1 for pool in groups),
        "joint baseline",
    )
    require(
        len({(r["parent_sha256"], r["observations_sha256"]) for pool in groups for r in pool}) == 1,
        "joint provenance",
    )
    result = []
    for members in product(*groups):
        mask = set()
        for r in members:
            area = set(r["footprint"])
            require(mask.isdisjoint(area), "interdependent candidates need a coupled solve")
            mask |= area
        result.append(dict(members=[r["id"] for r in members], **evaluate(members)))
    return result


def association_only(detections, hypotheses, min_axis_px):
    """Compete on source observations. Model predictions are never identity evidence."""
    detections = list(detections)
    raw = {d["id"]: d for d in detections}
    require(len(raw) == len(detections), "duplicate original")
    require(np.isfinite(min_axis_px) and min_axis_px > 0, "invalid projected length")
    answer = []
    for choices in hypotheses:
        seen = set()
        rows = []
        for c in choices:
            original = raw[c["raw_id"]]
            key = original.get("physical_edge_id", c["raw_id"])
            require(key not in seen, "edge already assigned")
            seen.add(key)
            require(
                c["reason"] and c["source_ids"] and c["basis"] in ("image", "manual", "adjacent_image"),
                "missing independent identity evidence",
            )
            uv = np.array(original["uv"], float)
            require(uv.shape in ((1, 2), (2, 2)) and np.isfinite(uv).all(), "image geometry")
            require(
                c["material"]
                in ("shoe", "upper", "blade", "unknown", "boot", "toe_pick", "sole", "bracket", "reflection"),
                "unknown material",
            )
            blade = c["material"] == "blade" and original["material"] in ("blade", "unknown")
            if c["material"] == "blade":
                require(blade, "shoe is not steel")
            require(c["side"] in ("L", "R", "unknown"), "side")
            segment = blade and len(uv) == 2 and np.linalg.norm(uv[1] - uv[0]) >= min_axis_px
            rows.append(
                dict(
                    c,
                    original=original,
                    segment=bool(segment),
                    ordered=bool(segment and original.get("ordered") and c["side"] != "unknown"),
                    uv=(uv if segment else uv.mean(0, keepdims=True)).tolist(),
                )
            )
        answer.append(
            dict(active=rows, untouched=[v for v in detections if v["id"] not in {r["raw_id"] for r in rows}])
        )
    return answer


def lm(residual, initial, opt):
    """Three-colour stencil. Factor only the lower block band of the damped normal matrix."""
    x = np.array(initial, dtype=float, copy=True)
    n, d = x.shape
    require(n and d and np.isfinite(x).all(), "empty or invalid seed")
    h, lam, rtol = opt["difference"], opt["damping"], opt["rtol"]
    require(min(h, lam, rtol, opt["iterations"], opt["attempts"]) > 0, "invalid solver policy")
    colors = 3 * d
    columns = np.arange(n * d)
    shift = np.eye(colors)[columns % colors].T.reshape(colors, n, d) * h
    r = residual(x[None])
    require(r.shape[:2] == (1, n + 2) and np.isfinite(r).all(), "non-local or nonfinite loss")
    cost = float(np.sum(r * r))
    width = r.shape[-1]
    row = (np.arange(3 * width)[None, :] + (columns // d)[:, None] * width).ravel()
    col = np.repeat(columns, 3 * width)
    why = "iterations"
    for iteration in range(1, opt["iterations"] + 1):
        values = ((residual(x + shift) - r) / h).reshape(colors, -1)
        j = csr_matrix((values[col % colors, row], (row, col)), shape=(r.size, x.size))
        normal = (j.T @ j).tocoo()
        keep = normal.row >= normal.col
        band = np.zeros((min(colors, x.size), x.size))
        band[normal.row[keep] - normal.col[keep], normal.col[keep]] = normal.data[keep]
        diag = band[0].copy()
        rhs = -(j.T @ r.ravel())
        for _ in range(opt["attempts"]):
            band[0] = diag + lam * (diag + opt["ridge"])
            change = solveh_banded(band, rhs, lower=True).reshape(n, d)
            pred = residual((x + change)[None])
            trial = float(np.sum(pred * pred))
            if trial < cost:
                break
            lam *= opt["up"]
        else:
            why = "no_descent"
            break
        gain = cost - trial
        x += change
        cost, r = trial, pred
        lam = max(np.finfo(float).eps, lam * opt["down"])
        if gain <= rtol * (cost + gain):
            why = "relative_gain"
            break
    return x, dict(iterations=iteration, termination=why, cost=cost, tolerance=rtol)


def rotate(x):
    return Rotation.from_rotvec(x.reshape(-1, 3)).as_matrix().reshape(*x.shape, 3)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.finfo(float).eps)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def mv(r, v):
    return (r @ v[..., None])[..., 0]


def pad(x):
    return np.pad(x, ((0, 0), (1, 1), (0, 0)))


def second(x):
    return pad(np.diff(x, n=2, axis=1))


def first(x):
    return np.pad(np.diff(x, axis=1), ((0, 0), (0, 1), (0, 0)))


def project(c, points):
    """Vectorized full lens model in millimetres; batch and joint axes remain independent."""
    v = (points - c[:, None, :3] * 1000) @ rotate(c[:, 3:6]).swapaxes(-1, -2)
    q = c.T[:, :, None]
    x, y = np.moveaxis(v[..., :2] / v[..., 2:], -1, 0)
    r = x * x + y * y
    scale = 1 + r * (q[7] + r * (q[8] + r * q[11]))
    u = x * scale + 2 * q[12] * x * y + q[13] * (r + 2 * x * x)
    v = y * scale + q[12] * (r + 2 * y * y) + 2 * q[13] * x * y
    return np.stack([q[9] + q[6] * (u + q[15] * v), q[10] + q[6] * (1 + q[14]) * v], axis=-1)


def equipment(packet):
    vertices = packet["skate_mesh_local_m"] * 1000

    def select(names):
        return vertices[:, np.unique(packet["skate_mesh_faces"][np.isin(packet["skate_mesh_parts"], names)])]

    steel = select(["steel_runner", "toe_pick_head"])
    landmarks = np.concatenate(
        (select(["upper"]).mean(1, keepdims=True), packet["skate_edge_local_m"].mean(1)[:, [0, -1]] * 1000),
        axis=1,
    )
    return steel, landmarks


def pole(hip, knee, ankle, goal, turn):
    base = unit(ankle - hip)
    axis = unit(goal - hip)
    normal = unit(knee - hip - dot(knee - hip, base)[..., None] * base)
    tangent = normal - (dot(normal, axis) / (1 + dot(axis, base)))[..., None] * (axis + base)
    transverse = tangent * np.cos(turn)[..., None] + np.cross(axis, tangent) * np.sin(turn)[..., None]
    a, b, d = (np.linalg.norm(v, axis=-1) for v in (knee - hip, ankle - knee, goal - hip))
    along = (a * a - b * b + d * d) / (2 * d)
    center = hip + along[..., None] * axis
    return (
        center + np.sqrt(np.maximum(a * a - along * along, np.finfo(float).eps))[..., None] * transverse,
        d - a - b,
    )


def local_leg(j, r, side, ankle, knee, attitude, turn):
    hip = j[:, 1 + side]
    femur = j[:, 4 + side] - hip
    shin = j[:, 7 + side] - j[:, 4 + side]
    ref = rotate(turn[:, None] * unit(ankle - hip)) @ _swing(femur + shin, ankle - hip)
    thigh = _swing(mv(ref, femur), knee - hip) @ ref @ r[:, 1 + side]
    calf = _swing(mv(ref, shin), ankle - knee) @ ref @ r[:, 4 + side]
    return make_quat(
        np.stack(
            [
                r[:, 0].transpose(0, 2, 1) @ thigh,
                thigh.transpose(0, 2, 1) @ calf,
                calf.transpose(0, 2, 1) @ attitude,
            ],
            axis=1,
        )
    )


def points(kn, ank, rot, local):
    return np.concatenate(
        (kn[..., None, :], ank[..., None, :], ank[..., None, :] + local @ rot.swapaxes(-1, -2)), axis=-2
    )


def image_terms(obs):
    targets = np.array(obs["target"], float)
    sigma = np.array(obs["sigma"], float)
    active = np.isfinite(targets)
    require(
        np.array_equal(active, np.isfinite(sigma)) and np.all(sigma[active] > 0) and active.any(),
        "image support",
    )
    require(
        np.isfinite(targets[:, 3:]).any(axis=(1, 2)).astype(int).sum() == sum(obs["allow_axis"]),
        "unjustified axis",
    )
    require(
        np.array_equal(np.isfinite(targets[:, 3:]).any(axis=(1, 2)), obs["allow_axis"]),
        "axis at wrong exposure",
    )
    return np.where(active, targets, 0), np.divide(1, sigma, out=np.zeros_like(sigma), where=active)


def free_leg(parent, score, camera, ids, b, obs, profile, solver):
    """One leg, three local rotation vectors per knot. Two immutable connection states."""
    c = camera.c[obs["rows"]]
    indices = np.ix_(ids, [1 + b, 4 + b, 7 + b])
    base = Rotation.from_matrix(quat_matrices(parent[Q][indices]).reshape(-1, 3, 3)).as_rotvec()
    base = np.rad2deg(base.reshape(len(ids), 9))
    ts = parent["motion_state_ns"][ids] * 1e-9
    init = base.copy()
    if "seed_indices" in profile:
        knots = profile["seed_indices"]
        require(knots[0] == 0 and knots[-1] == len(ids) - 1, "seed endpoints")
        init = PchipInterpolator(ts[knots], base[knots], axis=0)(ts)
    for impulse in profile.get("seed", []):
        init[:, impulse["column"]] += np.array(impulse["envelope"]) * impulse["degrees"]
    target, weight = image_terms(obs)
    weight /= profile["image_scale"]
    require((weight[1:-1] > 0).any(), "unobservable free leg")
    root = score["rotation"][ids, 0]
    hip = score["joint"][ids, 1 + b] * 1000
    bones = parent["rest"] - parent["rest"][parent["parents"]]
    local = equipment(parent)[1][b]
    optical = rotate(c[:, 3:6])[:, 2]

    def model(deg):
        m = rotate(np.deg2rad(deg.reshape(len(deg), len(ids), 3, 3)))
        thigh = root @ m[:, :, 0]
        tibia = thigh @ m[:, :, 1]
        kn = hip + thigh @ (bones[4 + b] * 1000)
        ank = kn + tibia @ (bones[7 + b] * 1000)
        return points(kn, ank, tibia @ m[:, :, 2], local)

    def loss(x):
        deg = base + pad(x)
        pts = model(deg)
        kn, ank = pts[:, :, 0], pts[:, :, 1]
        residual = (project(c, pts) - target) * weight
        terms = [
            residual.reshape(*deg.shape[:2], -1),
            (deg - init) / profile["prior"],
            first(deg) / profile["velocity"],
            second(deg) / profile["acceleration"],
            (deg - base) * np.array(profile["edge_weight"])[:, None],
            (
                np.maximum(deg - np.maximum(base, profile["upper"]), 0)
                + np.minimum(deg - np.minimum(base, profile["lower"]), 0)
            )
            / profile["limit_sd"],
            second(kn) / profile["knee_acc"],
            second(ank) / profile["ankle_acc"],
            first(ank) / profile["ankle_vel"],
            second(pts[:, :, 2]) / profile["shoe_acc"],
        ]
        if "depth_sign" in profile:
            error = profile["depth_min"] - profile["depth_sign"] * dot(ank - hip, optical)
            terms.append(np.maximum(error, 0)[..., None] / profile["depth_sd"])
        if "vertical_sign" in profile:
            terms.append(
                first(ank[:, :, 2:]) * 0
                + np.minimum(0, first(ank[:, :, 2:]) * np.array(profile["vertical_sign"])[:, None])
                / profile["vertical_sd"]
            )
        if "vertical_acc" in profile:
            terms.append(second(ank[:, :, 2:]) / profile["vertical_acc"])
        return np.concatenate(terms, axis=-1)

    opt, stats = lm(loss, init[1:-1] - base[1:-1], solver)
    quat = make_quat(rotate(np.deg2rad((base[1:-1] + opt).reshape(-1, 3, 3))))
    return dict(k=ids[1:-1], b=np.full(len(opt), b), quat=quat), stats


def proximal_seed(parent, score, ids, side, settings):
    """Swivel about the spine-to-stance-hip line, counter-rotate both hips and spine."""
    require(side in ("L", "R") and len(ids) >= 5, "single moving side required")
    fixed = 2 - "LR".index(side)
    k = ids[2:-2]
    cap = float(settings["max_mm"])
    angle = float(settings["degrees"])
    require(0 < abs(angle) <= settings["angle_limit_deg"] and np.isfinite(cap) and cap > 0, "swivel envelope")
    j = score["joint"][k]
    r = score["rotation"][k]
    origin = j[:, 3]
    axis = j[:, fixed] - origin
    require((np.linalg.norm(axis, axis=-1) > 0).all(), "degenerate swivel")
    ts = parent["motion_state_ns"][ids[1:-1]]
    pulse = np.sin(np.pi * (ts[1:-1] - ts[0]) / (ts[-1] - ts[0])) ** 2
    radius = np.linalg.norm(np.cross(unit(axis), j[:, 0] - origin), axis=1) * 1000
    angle_rad = np.sign(angle) * min(abs(np.deg2rad(angle)), cap / max(cap, float(radius.max())))
    turn = rotate(unit(axis) * (pulse * angle_rad)[:, None])
    pos = origin + mv(turn, j[:, 0] - origin)
    root = turn @ r[:, 0]
    inner = root[:, None].swapaxes(-1, -2) @ r[:, 1:4]
    quats = make_quat(np.concatenate([root[:, None], inner], axis=1))
    seed = dict(parent, local_quaternion=parent[Q].copy(), pelvis_world_m=parent["pelvis_world_m"].copy())
    old = seed[Q][k, :4]
    seed[Q][k, :4] = np.where((quats * old).sum(-1, keepdims=True) < 0, -quats, quats)
    seed["pelvis_world_m"][k] = pos
    return seed, dict(
        prox_k=k, prox_pos=pos, prox_quat=seed[Q][k][:, [0, 3, fixed]], prox_limit=np.asarray(cap)
    )


def proximal_audit(camera, parent, target, ids, side, cfg):
    """Enforce the full root envelope and check stance geometry and the upper chain."""
    old, new = [ProgrammeMotion.from_exposures(camera, p) for p in (parent, target)]
    fixed = 1 - "LR".index(side)
    t = old.times[ids]
    steps = np.ceil(np.diff(t) / cfg["step_s"]).astype(int)
    require((steps > 0).all(), "bad coupling resolution")
    times = np.r_[
        np.concatenate([np.linspace(a, b, int(n), endpoint=False) for a, b, n in zip(t, t[1:], steps)]), t[-1]
    ]
    steel, _ = equipment(parent)
    shoe = steel[fixed][ConvexHull(steel[fixed]).vertices]
    upper = [k for k in range(1, parent[Q].shape[1]) if k not in (1, 2, 4, 5, 7, 8, 10, 11)]
    peak = np.zeros(6)
    for start in range(0, len(times), 512):
        x = times[start : start + 512]
        a, b = old(x), new(x)
        dj = (a["joints"] - b["joints"]) * 1000
        dr = a["rotations"] - b["rotations"]
        foot = 7 + fixed

        def low(p):
            return p["joints"][:, foot, 2] * 1000 + (p["rotations"][:, foot, 2] @ shoe.T).min(-1)

        def length(v):
            return float(np.linalg.norm(v, axis=-1).max())

        # This bounds the change of transverse travel of *every* fixed material
        # point by twice the maximum displacement, including both endpoints.
        drift = length(dj[:, foot]) + np.linalg.norm(dr[:, foot], axis=(1, 2)).max() * length(shoe)
        peak = np.maximum(
            peak,
            [
                length(dj[:, 0]),
                length(dj[:, upper]),
                np.max(abs(dr[:, upper])),
                np.max(abs(low(a) - low(b))),
                2 * drift,
                np.rad2deg(
                    np.max(
                        np.linalg.norm(
                            Rotation.from_matrix(
                                b["rotations"][:, 0] @ a["rotations"][:, 0].swapaxes(1, 2)
                            ).as_rotvec(),
                            axis=1,
                        )
                    )
                ),
            ],
        )
    limits = [
        cfg["max_mm"],
        cfg["upper_mm"],
        cfg["upper_rotation"],
        cfg["stance_mm"],
        cfg["transverse_mm"],
        cfg["angle_limit_deg"],
    ]
    require(np.isfinite(peak).all() and np.isfinite(limits).all(), "nonfinite swivel")
    keys = ["pelvis_mm", "upper_mm", "upper_rotation", "stance_mm", "transverse_mm", "angle_deg"]
    return dict(
        samples=len(times),
        maximum=dict(zip(keys, peak.tolist())),
        limits=dict(zip(keys, limits)),
        exceeded=[k for k, v, tol in zip(keys, peak, limits) if v > tol],
    )


def contact_transfer(parent, score, camera, ids, obs, profile, solver, seed=None, *, side_mask="both"):
    from .exposure_action_trial import separate_shoes

    seed = parent if seed is None else seed
    if "separate" in profile:
        seed = separate_shoes(camera, seed, ids[1:-1], profile["separate"])
    ref = ProgrammeMotion.from_exposures(camera, seed)(parent["motion_state_ns"][ids] * 1e-9)
    joints, rots = ref["joints"], ref["rotations"]
    for name, values in (("joint", joints), ("rotation", rots)):
        values[[0, -1]] = score[name][ids[[0, -1]]]
    steel, marks = equipment(parent)
    mount = parent["shoe_mount_basis"]
    legs, trace = [], []
    require(side_mask in ("L", "R", "both"), "invalid contact side")
    for b, side in enumerate("LR"):
        if side_mask not in (side, "both"):
            continue
        cfg = profile[side]
        xyz = joints * 1000
        hip, knee, start = (xyz[:, i + b] for i in (1, 4, 7))
        attitude = rots[:, 7 + b]
        cloud = steel[b][ConvexHull(steel[b]).vertices]
        z = start[:, 2] + (attitude[:, 2] @ cloud.T).min(-1)
        goal = z.copy()
        for i, h in cfg["height"]:
            goal[i] = h
        mask = (goal > profile["free_height"]) & (z > profile["free_height"]) & np.array(cfg["movable"], bool)
        goal[[0, -1]] = z[[0, -1]]
        target, weight = image_terms(obs[side])
        c = camera.c[obs[side]["rows"]]
        init = project(c, points(knee, start, attitude, marks[b]))
        swap = np.linalg.norm(init[:, 3:] - target[:, 3:], axis=2).sum(1) > np.linalg.norm(
            init[:, 3:] - target[:, 4:2:-1], axis=2
        ).sum(1)
        target[swap, 3:] = target[swap, 4:2:-1]
        weight[:, 3:] /= profile["image_scale"]
        along = obs[side].get("material_projection")
        if along and "material_sigma_px" in profile:
            along_axis = np.asarray(along["axis"], float)
            along_value = np.asarray(along["scalar"], float)
            along_valid = np.isfinite(along_value)
            along_point = np.asarray(along["local_m"], float) * 1000
            require(
                along_axis.shape == (len(ids), 2)
                and along_point.shape == (3,)
                and along_value.shape == (len(ids),)
                and profile["material_sigma_px"] > 0
                and np.isfinite(along_axis[along_valid]).all()
                and np.allclose(np.linalg.norm(along_axis[along_valid], axis=1), 1.0),
                "material projection",
            )
        widths = np.where(
            np.maximum(goal[:-1], goal[1:]) < profile["grounded"], profile["slip"], profile["loose"]
        )
        normal = unit(xyz[:, 1] - xyz[:, 2] + profile["knee_mix"] * (xyz[:, 4] - xyz[:, 5])) * (1 - 2 * b)

        def model(x):
            dx = pad(x)
            phi = np.deg2rad(dx[..., 3])
            r = rotate(np.deg2rad(dx[..., 4:])) @ attitude
            h = goal + mask * dx[..., 2]
            a = np.concatenate(
                [start[:, :2] + dx[..., :2], (h - (r[..., 2, :] @ cloud.T).min(-1))[..., None]], axis=-1
            )
            k, excess = pole(hip, knee, start, a, phi)
            return dx, k, a, r, h, excess, phi

        def loss(x):
            dx, k, a, r, h, excess, _ = model(x)
            avg = (r[:, :-1] + r[:, 1:]) / 2
            material = cloud[(avg[..., 2, :] @ cloud.T).argmin(-1)]
            step = np.diff(a, axis=1) + mv(np.diff(r, axis=1), material)
            slip = dot(step[..., :2], unit((avg @ mount[b])[..., :2, 1]))
            repro = (project(c, points(k, a, r, marks[b])) - target) * weight
            spread = np.array(cfg["knee_out_mm"])
            widen = np.minimum(0, dot(k - knee, normal) - spread) * (spread > 0)
            terms = [
                repro.reshape(*dx.shape[:2], -1),
                dx / profile["prior"],
                np.maximum(excess + profile["reserve"], 0)[..., None] / profile["reach_sd"],
                widen[..., None] / profile["knee_sd"],
                (np.minimum(h - profile["lift_floor"], 0) * mask)[..., None] / profile["lift_sd"],
                first(dx)[:, :, :1] * 0 + np.pad((slip / widths)[..., None], ((0, 0), (0, 1), (0, 0))),
                first(dx) / profile["velocity"],
                second(dx) / profile["acceleration"],
                second(k) / profile["knee_acc"],
                second(a) / profile["ankle_acc"],
                second(a + mv(r, marks[b, 1])) / profile["shoe_acc"],
            ]
            if along and "material_sigma_px" in profile:
                uv = project(c, (a + mv(r, along_point))[..., None, :])[..., 0, :]
                residual = np.where(along_valid, dot(uv, along_axis) - along_value, 0.0)
                terms.append((residual / profile["material_sigma_px"])[..., None])
            if "toe_height_mm" in cfg:
                pick = parent["skate_mesh_faces"][parent["skate_mesh_parts"] == "toe_pick_head"]
                tooth = parent["skate_mesh_local_m"][b, np.unique(pick)] * 1000
                low = a[..., 2] + (r[..., 2, :] @ tooth.T).min(-1)
                terms.append(((low - cfg["toe_height_mm"]) * cfg["toe_weight"])[..., None])
            return np.concatenate(terms, axis=-1)

        opt, stats = lm(loss, np.zeros((len(ids) - 2, 7)), solver)
        _, kn, a, r, h, ex, phi = [v[0] for v in model(opt[None])]
        require(
            ex[1:-1].max() <= profile["reach_tolerance"], f"unreachable {side}, excess {ex[1:-1].max()} mm"
        )
        if "orbit_mm" in cfg:
            lateral = np.cross(unit(a - hip), kn - hip)
            direction = np.where(dot(lateral, normal) < 0.0, -1.0, 1.0)
            amount = (
                direction
                * np.asarray(cfg["orbit_mm"])
                / np.maximum(np.linalg.norm(lateral, axis=-1), profile["reserve"])
            )
            phi += np.clip(amount, -profile["max_orbit"], profile["max_orbit"])
            kn, _ = pole(hip, knee, start, a, phi)
        quat = local_leg(joints, rots, b, a / 1000, kn / 1000, r, phi)
        legs.append(dict(k=ids[1:-1], b=np.full(len(opt), b), quat=quat[1:-1], height=h[1:-1]))
        trace.append(stats)
    return {k: np.concatenate([d[k] for d in legs]) for k in legs[0]}, dict(
        iterations=sum(s["iterations"] for s in trace),
        termination="+".join(s["termination"] for s in trace),
        sides=trace,
        tolerance=solver["rtol"],
    )


def interval_only(parent, camera, lo, hi, side, settings):
    """Monotone height or fitted rolling material with immutable exterior values and tangents."""
    from .exposure_programme_refinement import rolling_support
    from .programme_world_motion import evaluate_fk
    from .exposure_body_fit import primary

    ns = parent["motion_state_ns"]
    require(0 <= lo < hi < len(ns) and side in (0, 1), "interval limits")
    nt = ns[lo : hi + 1]
    cols = np.arange(side, len(LEGS), 2)
    clock, d, r = (parent[IK + name] for name in ("ns", "delta", "rate"))
    if settings.get("rolling"):
        rows = primary(camera)
        window = dict(settings["rolling"], foot="LR"[side], frame_range=camera.frame[rows[[lo, hi]]].tolist())
        updated = rolling_support(camera, parent, [window], settings["subdivisions"])
        ticks = updated[IK + "ns"]
        idx = np.where((ticks >= nt[0]) & (ticks <= nt[-1]))[0]
        key = np.ix_(idx, cols)
        values, rate = updated[IK + "delta"][key], updated[IK + "rate"][key]
        grid = ticks[idx]
    else:
        grid = np.union1d(
            clock[(clock >= nt[0]) & (clock <= nt[-1])],
            np.arange(nt[0], nt[-1], settings["step_ns"], dtype=np.int64),
        )
        ts = grid / 1e9
        motion = ProgrammeMotion.from_exposures(camera, parent)
        raw = motion.rot(ts)
        source = CubicHermiteSpline(clock / 1e9, d, r)
        ref = raw.copy()
        ref[:, LEGS[cols]] -= source(ts)[:, cols]
        steel = equipment(parent)[0][side] / 1000

        def height(pose):
            pos, rot, *_ = evaluate_fk(motion.xyz(ts), quat_matrices(pose), parent, parent["mount_local_m"])
            return pos[:, 7 + side, 2] + (rot[:, 7 + side, 2] @ steel.T).min(-1)

        at = np.searchsorted(grid, nt)
        old = height(raw)
        goal = PchipInterpolator(nt / 1e9, old[at])(ts)
        ramp = np.minimum(grid - nt[0], nt[-1] - grid) / settings["transition_ns"]
        a = np.clip(ramp, 0, 1)
        blend = a**3 * (10 + a * (-15 + 6 * a))
        wanted = old + blend * (goal - old)
        shift = np.zeros((len(grid), 2, 3))
        shift[:, side, 2] = wanted - height(ref)
        require(np.max(abs(shift)) <= settings["max_offset_m"], "interval reach")
        matrix = quat_matrices(ref)
        bones = (parent["rest"][LEGS] - parent["rest"][parent["parents"][LEGS]]).reshape(3, 2, 3)
        move_ankle_endpoints(matrix, LEGS, np.arange(len(grid)), shift, bones)
        q = make_quat(matrix[:, LEGS[cols]])
        base = ref[:, LEGS[cols]]
        values = (
            q
            * np.linalg.norm(base, axis=-1, keepdims=True)
            * np.where((q * base).sum(-1, keepdims=True) < 0, -1.0, 1.0)
            - base
        )
        values[at] = d[np.ix_(clock.searchsorted(nt), cols)]
        edges = source(ts[[0, -1]], 1)[:, cols]
        rate = CubicSpline(ts, values, axis=0, bc_type=((1, edges[0]), (1, edges[1])))(ts, 1)
    bounds = np.ix_(clock.searchsorted(nt[[0, -1]]), cols)
    values[[0, -1]], rate[[0, -1]] = d[bounds], r[bounds]
    return dict(cols=cols, ns=grid, delta=values, rate=rate)


def upper_chain(parent, score, ids, side, config):
    """Transport roll with locked end effector or close a declared reachable arm orbit."""
    from . import exposure_arm_roll as roll, exposure_arm_brace as brace
    from .exposure_action_refiner import project_rotation

    require(side in (0, 1) and len(ids) > 2, "arm domain")
    states = ids[1:-1]
    arm = roll.CHAINS[side]
    shaft = roll.axes(parent)[side]
    q = parent[Q][np.ix_(states, arm)]
    poses = score["joint"][states]
    attitudes = score["rotation"][states]
    if "pelvis_degrees" in config:
        require(
            config.get("unlock_reason") == "unreachable"
            and config.get("pelvis_unlocked")
            and config.get("counterexample_ids")
            and "wrist_m" in config,
            "pelvis frozen",
        )
        base = attitudes[:, 0]
        pelvis = base @ rotate(np.deg2rad(np.asarray(config["pelvis_degrees"])))
        change = pelvis @ base.transpose(0, 2, 1)
        poses = poses[:, :1] + (poses - poses[:, :1]) @ change.transpose(0, 2, 1)
        attitudes = change[:, None] @ attitudes
    if "wrist_m" in config:
        require(
            config.get("unlock_reason") in ("unreachable", "grip_conflict", "arm_conflict"),
            "unlock needs an independent counterexample",
        )
        orbit = brace.ArmOrbit(parent, poses, attitudes, side)
        hand = project_rotation(np.array(config.get("hand_orientation", score["rotation"][states, arm[-1]])))
        local = orbit.validate(np.asarray(config["orbit_degrees"]), np.asarray(config["wrist_m"]), hand)
        q = make_quat(local)
    else:
        sweeps = np.deg2rad(np.asarray(config["roll_degrees"]))
        require(sweeps.shape == (len(states), 3), "roll dimensions")
        q = roll.transport(q, shaft, sweeps)
    more = []
    chunks = [q]
    if "finger_degrees" in config:
        require(config.get("unlock_reason") == "grip_conflict", "unjustified fingers")
        for key, angles in sorted(config["finger_degrees"].items()):
            j = int(key)
            require(j in range(25 + 15 * side, 40 + 15 * side), "wrong hand")
            more.append(j)
            mat = quat_matrices(parent[Q][states, j]) @ rotate(np.deg2rad(np.asarray(angles)))
            chunks.append(make_quat(mat)[:, None])
    if "pelvis_degrees" in config:
        more.append(0)
        chunks.append(make_quat(pelvis)[:, None])
    return dict(k=states, joints=np.r_[arm, np.asarray(more, dtype=int)], quat=np.concatenate(chunks, axis=1))


def assemble(parent, camera, score, chunks, settings, *, protected=(), value_tol, rate_tol):
    """Use only freshly solved controls, never an archived child curve."""
    from .local_refinement_splice import splice, interval_columns, OLD_BINDINGS
    from .local_refinement_verify import verify_packet
    from .exposure_programme_refinement import rolling_support
    from .exposure_body_fit import between_exposure_clearance

    support = parent["fitted_support"].copy() if "fitted_support" in parent else None
    intervals = set()
    leg, arm = [], []
    limits = {}
    for d in chunks:
        if "prox_k" in d:
            require(d["mode"] == "coupled", "proximal mode")
            limits.update({int(i): float(d["prox_limit"]) for i in d["prox_k"]})
            d = dict(d, mode="contact_transfer")
        if d["mode"] == "contact_transfer":
            support[d["k"], d["b"]] = d["support"]
        if d["mode"] == "interval_only":
            intervals.update(interval_columns(parent, d))
        if d["mode"] in ("upper_chain", "coupled"):
            arm.append(d)
        else:
            leg.append(d)
    remove = sorted(OLD_BINDINGS & parent.keys()) if chunks else []
    if leg:
        target, area, _ = splice(
            parent, leg, camera=camera, score=score, support=support, settings=settings, remove=remove
        )
    else:
        target = {k: v for k, v in parent.items() if k not in remove}
        area = np.zeros(parent[Q].shape[:2], bool)
    if arm:
        target[Q] = target[Q].copy()
        for d in arm:
            sel = np.ix_(d["k"], d["joints"])
            require(not area[sel].any(), "overlapping arm writes")
            before = parent[Q][sel]
            target[Q][sel] = np.where((before * d["quat"]).sum(-1, keepdims=True) < 0, -1.0, 1.0) * d["quat"]
            area[sel] = True
    if IK + "ns" not in target and settings.get("floor_subdivisions"):
        use = np.any(area[:-1, LEGS] | area[1:, LEGS], axis=1)
        target = between_exposure_clearance(camera, target, sub=settings["floor_subdivisions"], intervals=use)
    for d in leg:
        if d.get("rolling"):
            target = rolling_support(camera, target, d["rolling"], int(d["subdivisions"]))
    proof = verify_packet(
        parent,
        target,
        area,
        extra_intervals=intervals,
        pelvis_limits=limits,
        protected=protected,
        metadata=dict.fromkeys(remove),
        value_tol=value_tol,
        rate_tol=rate_tol,
    )
    return target, proof, remove
