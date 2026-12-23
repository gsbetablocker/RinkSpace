"""Recompose saved leg controls. No optimisation, candidate search or media access."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rinkspace.io import sha256
from rinkspace.local_refinement.contracts import require

LEGS = np.array([1, 2, 4, 5, 7, 8])
Q = "local_quaternion"
RATE = "stance_local_rate_rad_s"
IK = "stance_ik_curve_"
LINEAGE = {"repair_parent_sha256", "repair_choices_json", "repair_variant", "repair_windows"}
OLD_BINDINGS = {"detail_binding_sha256", "fitted_sha256", "solution_recipe_sha256"}


def load_packet(file, expected=None, keys=None):
    if expected is not None:
        require(sha256(Path(file)) == expected, "packet hash conflict")
    with np.load(file, allow_pickle=False) as data:
        return {k: data[k] for k in (data.files if keys is None else keys)}


def seconds(packet):
    if "motion_state_ns" in packet:
        return packet["motion_state_ns"] * 1.0e-9
    a, b = packet["time_base"]
    return packet["pts"] * float(a) / b


def tangents(q, t):
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    require(
        np.all(norm > 0) and np.isfinite(q).all() and len(t) >= 3 and np.all(np.diff(t) > 0),
        "invalid quaternion or axis",
    )
    unit = q / norm
    grad = np.gradient(unit, t, axis=0, edge_order=2)
    return grad - unit * (grad * unit).sum(-1, keepdims=True)


def bound_rates(before, after, times, rates):
    """Undo changes to the quadratic derivative stencil on fixed nodes, including one-sided ends."""
    edits = np.any(before != after, axis=-1)
    halo = np.zeros_like(edits)
    halo[1:] |= edits[:-1]
    halo[:-1] |= edits[1:]
    halo[0] |= edits[2]
    halo[-1] |= edits[-3]
    halo &= ~edits
    tangent = (tangents(before, times) - tangents(after, times))[halo]
    ref = before[halo].copy()
    ref /= np.linalg.norm(ref, axis=-1, keepdims=True)
    corrected = rates.copy()
    corrected[halo] += 2 * (
        ref[:, 3:] * tangent[:, :3] - ref[:, :3] * tangent[:, 3:] - np.cross(ref[:, :3], tangent[:, :3])
    )
    return corrected, halo


def interval_columns(parent, chunk):
    tick = "ns" if "motion_state_ns" in parent else "pts"
    axis = parent["motion_state_ns" if tick == "ns" else tick]
    x, cols = chunk[tick], chunk["cols"]
    require(
        cols.ndim == 1
        and len(cols)
        and cols.dtype.kind in "iu"
        and len(np.unique(cols)) == len(cols)
        and np.all((cols >= 0) & (cols < len(LEGS))),
        "interval chain",
    )
    require(x.ndim == 1 and x.dtype == axis.dtype and len(x) >= 2 and np.all(np.diff(x) > 0), "interval axis")
    left, right = axis.searchsorted(x[[0, -1]])
    require(right < len(axis) and (axis[left], axis[right]) == (x[0], x[-1]), "interval bounds")
    return [(i, int(col)) for i in range(int(left), int(right)) for col in cols]


def _interval(packet, chunk):
    """Splice supplied Hermite segments on exact knots. Preserve other channels by subdivision."""
    from .local_refinement_verify import _values

    interval_columns(packet, chunk)
    tick = "ns" if "motion_state_ns" in packet else "pts"
    x, cols = chunk[tick], chunk["cols"]
    old, value, rate = (packet[IK + k] for k in (tick, "delta", "rate"))
    require(np.isin(old[(old >= x[0]) & (old <= x[-1])], x).all(), "lost parent knots")
    grid = np.union1d(old, x)
    scale = 1.0e-9 if tick == "ns" else int(packet["time_base"][0]) / int(packet["time_base"][1])
    delta, tangent = _values(old, value, rate, grid, scale)
    sel = np.ix_(grid.searchsorted(x), cols)
    for key, target in (("delta", delta), ("rate", tangent)):
        data = chunk[key]
        require(
            data.shape == target[sel].shape and data.dtype == target.dtype and np.isfinite(data).all(),
            "interval controls",
        )
        require(np.array_equal(data[[0, -1]], target[sel][[0, -1]]), "interval seam")
        target[sel] = data
        packet[IK + key] = target
    packet[IK + tick] = grid


def apply_pose(parent, chunks):
    q = parent[Q].copy()
    area = np.zeros(q.shape[:2], bool)
    packet = dict(parent)
    for chunk in chunks:
        if chunk["mode"] == "interval_only":
            continue
        k, b, values = (chunk[key] for key in ("k", "b", "quat"))
        require(
            k.dtype.kind in "iu"
            and b.dtype.kind in "iu"
            and b.shape == k.shape
            and k.ndim == 1
            and len(k)
            and values.shape == (len(k), 3, 4),
            "control shape",
        )
        require(np.all((k >= 0) & (k < len(q))) and np.isin(b, [0, 1]).all(), "control index")
        require(len(set(zip(k, b))) == len(k), "duplicate control")
        joints = LEGS.reshape(3, 2).T[b]
        rows = k[:, None]
        require(not area[rows, joints].any(), "overlapping controls require joint selection")
        area[rows, joints] = True
        if "prox_k" in chunk:
            x = chunk["prox_k"]
            require(
                chunk["mode"] == "contact_transfer"
                and len(set(b)) == 1
                and len(x) > 0
                and x.dtype.kind in "iu"
                and np.all(np.diff(x) > 0)
                and set(x) <= set(k),
                "proximal control domain",
            )
            sel = np.ix_(x, [0, 3, 2 - int(b[0])])
            z = chunk["prox_quat"]
            require(not area[sel].any() and z.shape == q[sel].shape, "proximal control overlap")
            q[sel] = np.where((z * q[sel]).sum(-1, keepdims=True) < 0, -z, z)
            area[sel] = True
            if packet["pelvis_world_m"] is parent["pelvis_world_m"]:
                packet["pelvis_world_m"] = packet["pelvis_world_m"].copy()
            require(chunk["prox_pos"].shape == (len(x), 3), "pelvis shape")
            packet["pelvis_world_m"][x] = chunk["prox_pos"]
        norm = np.linalg.norm(values, axis=-1, keepdims=True)
        require(np.isfinite(norm).all() and np.all(norm > 0), "invalid quaternion")
        # Keep already unit-length archived controls bit-for-bit.
        values = np.where(abs(norm - 1) > 4 * np.finfo(q.dtype).eps, values / norm, values)
        ref = q[rows, joints]
        q[rows, joints] = values * np.where((ref * values).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    require(np.all((q[1:] * q[:-1]).sum(-1) >= 0), "hemisphere discontinuity")
    if not area.any():
        return dict(parent), area, area[:, LEGS]
    require(RATE in parent, "missing derivative channel for pose splice")
    fixed, halo = bound_rates(parent[Q][:, LEGS], q[:, LEGS], seconds(parent), parent[RATE])
    return dict(packet, local_quaternion=q, stance_local_rate_rad_s=fixed), area, halo


def _contact_curves(camera, packet, entries, score, settings):
    """Deterministic fixed-end Hermite reconstruction from saved ankle and height controls."""
    from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
    from scipy.spatial.transform import Rotation
    from .continuous_skate_mount import move_ankle_endpoints
    from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat

    old, delta, rate = [packet[IK + k] for k in ("ns", "delta", "rate")]
    ns, ts = packet["motion_state_ns"], seconds(packet)
    curve = CubicHermiteSpline(old / 1e9, delta, rate)
    step = settings["grid_step_ns"]
    period = settings["blend_duration_s"]
    require(step > 0 and period > 0, "contact sampling policy")
    ranges = [np.arange(e["k"].min() - 1, e["k"].max() + 2) for e in entries]
    require(all(k[0] >= 0 and k[-1] < len(ns) for k in ranges), "contact missing connection")
    grid = np.unique(
        np.concatenate([old] + [np.arange(ns[k[0]], ns[k[-1]], step, dtype=np.int64) for k in ranges])
    )
    dd, dr = curve(grid / 1e9), curve(grid / 1e9, 1)
    idx = np.searchsorted(grid, old)
    dd[idx], dr[idx] = delta, rate
    motion = ProgrammeMotion.from_exposures(camera, packet)
    faces = packet["skate_mesh_faces"][np.isin(packet["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])]
    steel = packet["skate_mesh_local_m"][:, np.unique(faces)]
    bones = (packet["rest"][LEGS] - packet["rest"][packet["parents"][LEGS]]).reshape(3, 2, 3)
    for k, entry in zip(ranges, entries, strict=True):
        index = np.flatnonzero((grid >= ns[k[0]]) & (grid <= ns[k[-1]]))
        tt = grid[index] / 1e9
        nodes = np.searchsorted(grid[index], ns[k])
        require(np.array_equal(grid[index][nodes], ns[k]), "missing contact node")
        raw = motion.rot(tt)
        local = quat_matrices(raw)
        pose = motion(tt)
        joints = pose["joints"]
        rel = (tt - tt[0]) / period
        blend = np.minimum(rel, (tt[-1] - tt) / period).clip(0, 1)
        smooth = (blend**3 * (10 + blend * (-15 + 6 * blend)))[:, None]
        win = np.minimum(blend * settings["tail_gain"], 1.0)
        win = win * win * (3 - 2 * win)
        for side in np.unique(entry["b"]):
            use = entry["b"] == side
            require(np.array_equal(entry["k"][use], k[1:-1]), "non-contiguous contact")
            ankle, knee, hip = (joints[:, base + side] for base in (7, 4, 1))
            rot = pose["rotations"][:, 7 + side]
            pos = ankle[nodes]
            z = score["steel_lowest"][k, side, 2].copy()
            z[1:-1] = entry["height"][use] / 1.0e3
            low = ankle[:, 2] + (rot[:, 2, :] @ steel[side].T).min(-1)
            q = make_quat(rot[nodes])
            q *= np.r_[1.0, np.cumprod(np.sign((q[1:] * q[:-1]).sum(-1)))][:, None]
            target = quat_matrices(CubicSpline(ts[k], q)(tt))
            rv = Rotation.from_matrix(target @ rot.swapaxes(-1, -2)).as_rotvec()
            target = Rotation.from_rotvec(smooth * rv).as_matrix() @ rot
            dest = ankle + smooth * (CubicSpline(ts[k], pos)(tt) - ankle)
            height = low * (1.0 - win) + PchipInterpolator(ts[k], z)(tt) * win
            dest[:, 2] = height - (target[:, 2, :] @ steel[side].T).min(-1)
            vec = dest - hip
            length = (
                np.linalg.norm(knee - hip, axis=-1)
                + np.linalg.norm(ankle - knee, axis=-1)
                - settings["reach_margin_m"]
            )
            cap = np.sqrt(np.maximum(0.0, length**2 - vec[:, 2] ** 2))
            dest[:, :2] = (
                hip[:, :2]
                + vec[:, :2]
                * np.minimum(1.0, cap / np.maximum(1.0e-9, np.linalg.norm(vec[:, :2], axis=-1)))[:, None]
            )
            dest[nodes], target[nodes] = ankle[nodes], rot[nodes]
            update = local.copy()
            offset = np.zeros((len(tt), 2, 3))
            offset[:, side] = dest - ankle
            move_ankle_endpoints(update, LEGS, np.arange(len(tt)), offset, bones)
            update[:, 7 + side] = update[:, 7 + side] @ rot.swapaxes(-1, -2) @ target
            cols = np.arange(side, len(LEGS), 2)
            ref = raw[:, LEGS[cols]]
            new = make_quat(update[:, LEGS[cols]])
            new *= np.where((ref * new).sum(-1, keepdims=True) < 0, -1.0, 1.0)
            correction = new * np.linalg.norm(ref, axis=-1)[..., None] - ref
            correction[nodes] = 0.0
            dd[np.ix_(index, cols)] += correction
            dr[np.ix_(index, cols)] += CubicSpline(tt, correction, bc_type="clamped")(tt, 1)
    packet.update(stance_ik_curve_ns=grid, stance_ik_curve_delta=dd, stance_ik_curve_rate=dr)


def restore_rolling(packet, records):
    """Historical final controls only on declared rolling footprints. Never fit offsets."""
    grid = packet[IK + "ns"]
    ns = packet["motion_state_ns"]
    used = set()
    for row in records:
        a, b, side = row["start"], row["end"], row["side"]
        require(0 <= a < b < len(ns) and side in (0, 1), "rolling range")
        domain = {(k, side) for k in range(a, b)}
        require(used.isdisjoint(domain), "overlapping rolling curves")
        used.update(domain)
        idx = np.flatnonzero((grid >= ns[a]) & (grid <= ns[b]))
        sel = np.ix_(idx, np.arange(side, len(LEGS), 2))
        require(np.array_equal(grid[idx], row["ns"]), "rolling delta time grid")
        for field in ("delta", "rate"):
            target = packet[IK + field]
            require(row[field].shape == target[sel].shape, "rolling delta shape")
            require(
                np.allclose(
                    row[field][[0, -1]], target[sel][[0, -1]], rtol=0, atol=np.finfo(target.dtype).eps
                ),
                "rolling end seam",
            )
            target[sel] = row[field]


def splice(
    parent,
    chunks,
    *,
    camera=None,
    score=None,
    support=None,
    settings=None,
    rolling=(),
    lineage=None,
    remove=(),
):
    """Pure in-memory replay. Each chunk declares its own affected side and mode."""
    require(chunks, "no eligible selection")
    packet, area, halo = apply_pose(parent, chunks)
    contacts, segments = [], []
    touched = set()
    for chunk in chunks:
        if chunk["mode"] == "interval_only":
            writes = set(interval_columns(parent, chunk))
            require(not writes & touched, "overlapping interval changes")
            require(
                not any(area[i : i + 2, LEGS[col]].any() for i, col in writes), "overlapping pose and curve"
            )
            touched |= writes
            segments.append(chunk)
    if "fitted_support" in parent:
        packet["fitted_support"] = parent["fitted_support"].copy()
    if IK + "ns" in parent:
        for f in ("delta", "rate"):
            packet[IK + f] = parent[IK + f].copy()
    for chunk in chunks:
        mode = chunk["mode"]
        if mode == "interval_only":
            continue
        require(mode in ("free_leg", "contact_transfer", "pose"), "unsupported splice mode")
        if mode == "pose":
            continue
        k, b = chunk["k"], chunk["b"]
        if mode == "contact_transfer":
            require(support is not None and camera is not None and score is not None, "support inputs")
            packet["fitted_support"][k, b] = support[k, b]
            contacts.append(chunk)
        else:
            packet["fitted_support"][k, b] = 0.0
            for side in np.unique(b):
                rows = k[b == side]
                cols = np.arange(side, len(LEGS), 2)
                packet[RATE][np.ix_(rows, cols)] = 0.0
                if IK + "ns" in parent:
                    axis, t = parent["motion_state_ns"], parent[IK + "ns"]
                    for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
                        keep = (t > axis[max(0, run[0] - 1)]) & (t < axis[min(len(axis) - 1, run[-1] + 1)])
                        for f in ("delta", "rate"):
                            packet[IK + f][np.ix_(keep, cols)] = 0.0
    if area.any() and "skate_upper_coefficients" in parent:
        from .programme_skate_assembly import refresh_shin_flex

        packet = refresh_shin_flex(packet)
    if contacts:
        _contact_curves(camera, packet, contacts, score, settings)
    if rolling:
        restore_rolling(packet, rolling)
    for segment in segments:
        _interval(packet, segment)
    require(set(remove) <= OLD_BINDINGS and set(lineage or {}) <= LINEAGE, "metadata not whitelisted")
    for key in remove:
        packet.pop(key)
    for key, v in (lineage or {}).items():
        packet[key] = np.asarray(json.dumps(v) if key == "repair_choices_json" else v)
    return packet, area, halo
