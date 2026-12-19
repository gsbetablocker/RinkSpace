"""Geometric refinement of registered motion, with the original exposure clock.

Keep the source fit as the data term. Resolve the ordering of crossing segments
over whole intervals before solving position increments. Rebuild local rotations
from the rigid chains, preserving segment lengths and the world footwear frame.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections import defaultdict
import struct

from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.sparse import diags, kron, identity, vstack
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .programme_world_motion import ProgrammeMotion, make_quat, with_local_quaternions

CHAINS = ((1, 4, 7), (2, 5, 8), (16, 18, 20), (17, 19, 21))
BONES = {child: parent for a, b, c in CHAINS for parent, child in ((a, b), (b, c))}
MOVING = tuple(BONES)
# Negative IDs stand for complete left and right skates.
PAIRS = [(a, b) for a, b in combinations(BONES, 2) if BONES[a] != b and BONES[b] != a]


def dot(x, y):
    return np.sum(x * y, axis=-1)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-12)


def closest(a, b, c, d):
    """Closest points on closed 3D segments, including nearly parallel cases."""
    u, v, r = b - a, d - c, a - c
    A, B, C, D, E = dot(u, u), dot(u, v), dot(v, v), dot(u, r), dot(v, r)
    det = np.maximum(A * C - B * B, 1.0e-18)
    s = np.clip((B * E - C * D) / det, 0, 1)
    t = np.clip((B * s + E) / np.maximum(C, 1.0e-15), 0, 1)
    s = np.clip((B * t - D) / np.maximum(A, 1.0e-15), 0, 1)
    return r + u * s[..., None] - v * t[..., None], s, t


def groups(ids, gap=1):
    ix = np.unique(ids)
    return [u for u in np.split(ix, np.flatnonzero(np.diff(ix) > gap) + 1) if len(u)]


def joint_state(packet):
    motion = ProgrammeMotion(packet)
    state = motion(motion.times)
    return state["joints"][:, :22], state["rotations"][:, :22]


def align(u, v):
    """Smallest rotation between the two bone axes, in world coordinates."""
    u, v = unit(u), unit(v)
    axis = np.cross(u, v)
    cosine = dot(u, v)
    if np.any(cosine < -0.999999):
        raise ValueError("Antipodal segment requires identity review")
    quat = np.concatenate((axis, (1 + cosine)[..., None]), axis=-1)
    return Rotation.from_quat(quat).as_matrix()


def posed(packet, J, R, target):
    # Leave each ankle's global orientation unchanged. Derive its local
    # correction from its parent, never translate the shoe independently.
    world = R.copy()
    for i, p in BONES.items():
        world[:, p] = align(J[:, i] - J[:, p], target[:, i] - target[:, p]) @ R[:, p]
    q = packet["local_quaternion"].copy()
    for i in sorted(set(BONES) | set(BONES.values())):
        p = int(packet["parents"][i])
        changed = np.max(abs(world[:, [i, p]] - R[:, [i, p]]), axis=(1, 2, 3)) > 1e-10
        q[changed, i] = (
            make_quat(world[changed, p].transpose(0, 2, 1) @ world[changed, i])
            if changed.any()
            else q[changed, i]
        )
        # Match each individual original sign before resolving sequence continuity.
        q[dot(q[:, i], packet["local_quaternion"][:, i]) < 0, i] *= -1
    return with_local_quaternions(packet, q)


def recompute_skates(packet):
    J, R = joint_state(packet)
    O = J[:, [7, 8]]
    M = R[:, [7, 8]]
    return dict(
        packet,
        skate_world_origin_m=O,
        skate_world_rotation=M,
        blade_endpoints_world_m=O[:, :, None] + np.einsum("nfij,fkj->nfki", M, packet["blade_pts_local_m"]),
    )


def _hulls(z, additional):
    hulls = {}
    for foot in (0, 1):
        vertices = z["skate_mesh_local_m"][foot].astype(float)
        if "skate_upper_coefficients" in z:
            ids = np.unique(z["skate_mesh_faces"][z["skate_mesh_parts"] == "upper"])
            coef = z["skate_upper_coefficients"][:, foot]
            extra = [
                vertices[ids] + np.einsum("i,ivj->vj", c, z["skate_upper_basis_local_m"][foot])
                for c in coef[ConvexHull(coef).vertices]
            ]
            vertices = np.concatenate([vertices, *extra])
        if additional is not None:
            vertices = np.vstack((vertices, additional[foot]))
        hulls[-1 - foot] = vertices[ConvexHull(vertices).vertices]
    return hulls


def _directions(n):
    z = np.arange(n) * 2 / n - 1 + 1 / n
    phi = np.arange(n) * (np.pi * (3 - np.sqrt(5)))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def _anchor(i):
    return i if i > 0 else 6 - i


def _shape(J, R, hulls, i, idx):
    if i > 0:
        return J[idx][:, [BONES[i], i]]
    p = _anchor(i)
    return J[idx, p, None] + hulls[i] @ R[idx, p].transpose(0, 2, 1)


def _constraints(J, R, hulls, pair, indices, margin):
    """Choose a continuous separating side across a risky time interval.

    Dynamic programming over normals in the moving pelvis frame. Each plane
    separates both endpoints of an exposure gap. A switch at a collision
    would allow the two parts to exchange sides without a physical path.
    """
    a, b = pair
    i0, i1 = max(int(indices[0]) - 6, 0), min(int(indices[-1]) + 7, len(J))
    idx = np.arange(i0, i1)
    pair_nodes = [[BONES[h], h] if h > 0 else [_anchor(h)] for h in pair]
    together = pair in ((7, 8), (20, 21))
    if together:
        pair_nodes = [[BONES[BONES[h]], BONES[h], h] for h in pair]
        A, B = [J[idx][:, nodes] for nodes in pair_nodes]
    else:
        A, B = (_shape(J, R, hulls, x, idx) for x in pair)
    frame = R[idx, 0 if a in (4, 5, 7, 8, -1, -2) else 9]
    grid = _directions(218)
    if a > 0 and b > 0:
        c = unit(np.cross(A[:, 1] - A[:, 0], B[:, 1] - B[:, 0]))
        axes = np.einsum("nij,ni->nj", frame, c)
        grid = np.vstack([grid, axes[:: max(1, len(axes) // 20)], -axes[:: max(1, len(axes) // 20)]])
    normals = grid @ frame.transpose(0, 2, 1)

    def sep(points, sign):
        return (sign * (points - J[idx, 0, None]) @ normals.transpose(0, 2, 1)).min(1)

    gap = sep(A, 1) + sep(B, -1)
    if together:
        # An ordering change cannot escape through either proximal segment.
        diff = np.einsum("nxd,nkd->nxk", A - B, normals)
        gap = np.minimum(diff.min(1), gap + 0.10)
        gap[diff[:, 0] < 0.009] = -0.9
    shortage = np.maximum(margin - gap, 0.0)
    cost = shortage[:-1] ** 2 + shortage[1:] ** 2
    if together:
        # Prefer planes perpendicular to the long axis of the limbs.
        axis = unit(A[:, -1] - A[:, 0] + B[:, -1] - B[:, 0])
        axial = np.abs(np.einsum("nd,nkd->nk", axis, normals))
        cost += 0.016 * (axial[1:] ** 2 + axial[:-1] ** 2)
    if a > 0 and not together:
        # Do not resolve an axial crossing by compressing a straight leg.
        arm = unit(A[:, 1] - A[:, 0])
        tang = np.einsum("nd,nkd->nk", arm, normals)
        penalty = np.maximum(abs(tang) - 0.62, 0.0) ** 2
        cost += (0.006 * penalty[:-1] + 0.006 * penalty[1:]) * (cost > 0)
    if together:
        # Skip the infeasible directions where neighboring legs exchange sides through the root.
        cost += 0.003 * np.maximum(0.0, 0.5 - ((diff[:-1, 0] + diff[1:, 0]) / 0.20)) ** 2
    if a < 0 and b < 0:
        # Avoid a projected vertical solution for two grounded skates.
        both = (A[:, :, 2].min(1) < 0.02) & (B[:, :, 2].min(1) < 0.02)
        cost += (shortage[:-1] * normals[:-1, :, 2] * both[:-1, None]) ** 2 * 4
    energy = cost[0]
    back = []
    delta = np.minimum(1.5, np.maximum(0.0, 1 - grid @ grid.T))
    for k in range(1, len(cost)):
        w = 0.0012 + min(0.015, 3 * float(shortage[k].min() + margin) ** 2)
        choices = energy[:, None] + delta * w + 1.0e3 * np.maximum(delta - 0.50, 0.0)
        back.append(choices.argmin(0))
        energy = choices.min(0) + cost[k]
    path = [int(np.argmin(energy))]
    for previous in reversed(back):
        path.append(int(previous[path[-1]]))
    path = np.asarray(path[::-1])
    for side in (0, 1):
        for t, l in enumerate(path):
            k = t + side
            if gap[k, l] > margin + 0.035:
                continue
            normal = normals[k, l]
            # All vertices of one rigid object get the same translation.
            # A bone has independent offsets at its two ends.
            aa = (
                [(a0, J[idx[k], a0]) for a0 in pair_nodes[0]]
                if a > 0
                else [(_anchor(a), A[k, np.argmin(A[k] @ normal)])]
            )
            bb = (
                [(b0, J[idx[k], b0]) for b0 in pair_nodes[1]]
                if b > 0
                else [(_anchor(b), B[k, np.argmax(B[k] @ normal)])]
            )
            for ii, p in aa:
                for jj, q in bb:
                    need = margin - (p - q) @ normal
                    if together and pair_nodes[0].index(ii) != pair_nodes[1].index(jj):
                        need -= 0.10
                    if need > -0.035:
                        yield idx[k], ii, jj, normal, need


def _opposed(J, R, hulls, legs, indices, margin):
    """Separate opposing limbs and the attached blades on the same side."""
    a, b = CHAINS[:2] if legs else CHAINS[2:]
    idx = np.arange(max(0, min(indices) - 5), min(len(J), max(indices) + 7))
    frame = R[idx, 0 if legs else 9]
    axis = unit((J[idx, a[2]] - J[idx, a[0]]) + (J[idx, b[2]] - J[idx, b[0]]))
    grid = _directions(360)
    normals = grid @ frame.transpose(0, 2, 1)
    aj = J[idx][:, a] - J[idx, 0, None]
    bj = J[idx][:, b] - J[idx, 0, None]
    basediff = (aj - bj) @ normals.transpose(0, 2, 1)
    ap = aj @ normals.transpose(0, 2, 1)
    bp = bj @ normals.transpose(0, 2, 1)
    if legs:
        for p, f in [(ap, 0), (bp, 1)]:
            foot = R[idx, 7 + f].transpose(0, 2, 1)
            sign = 1 - 2 * f
            p[:, 2] += sign * np.minimum(
                (sign * hulls[-1 - f] @ foot @ normals.transpose(0, 2, 1)).min(1), 0.0
            )
    gap = ap.min(1) - bp.max(1)
    short = np.maximum(margin - gap, 0.0)
    loss = short**2 + np.sum(np.maximum(0.02 - basediff, 0.0) ** 2, axis=1)
    loss += 0.0025 * np.einsum("nd,nkd->nk", axis, normals) ** 2
    loss[basediff[:, 0] < 0.012] = 10.0
    cost = loss[:-1] + loss[1:]
    energy = cost[0]
    steps = []
    distance = np.maximum(0.0, 1 - grid @ grid.T)
    jump = 0.005 * distance + np.maximum(0.0, distance - 0.38) ** 2
    for step in cost[1:]:
        table = energy[:, None] + jump
        steps.append(table.argmin(0))
        energy = table.min(0) + step
    path = [int(energy.argmin())]
    for prev in steps[::-1]:
        path.append(int(prev[path[-1]]))
    for k, i in enumerate(path[::-1]):
        for z in (k, k + 1):
            u = normals[z, i]
            for l, joint_l in enumerate(a):
                for r, joint_r in enumerate(b):
                    if l == r == 0:
                        continue
                    need = margin - (ap[z, l, i] - bp[z, r, i])
                    if need > -0.045:
                        yield idx[z], joint_l, joint_r, u, need


def _limit_spikes(J, dt):
    results = []
    for node in (20, 21, 7, 8):
        d = np.diff(J[:, node], axis=0)
        speed = norm(d) / dt
        limit = 12.5 if node > 8 else 12.5
        for k in np.flatnonzero(speed > limit * 0.95):
            results.append((k, node, unit(d[k]), limit * dt[k] - norm(d[k])))
    return results


def _solve(J, R, packet, contacts, hulls, reference, spikes, view=None, barriers=(), focus=None):
    """Sequential convex approximation with an exact rigid-chain FK readback."""
    import clarabel

    rows = []
    merged = {}
    for pair, ids in contacts.items():
        if set(pair).issubset({4, 5, 7, 8, -1, -2}):
            pair = (7, 8)
        if set(pair).issubset({18, 19, 20, 21}):
            pair = (20, 21)
        merged.setdefault(pair, []).extend(ids)
    for pair, ids in merged.items():
        if len(ids) == 0:
            continue
        for chunk in groups(ids, gap=5):
            margin = 0.036 if min(pair) > 0 else (0.013 if max(pair) > 0 else 0.010)
            if pair in ((7, 8), (20, 21)):
                rows.extend(_opposed(J, R, hulls, pair == (7, 8), chunk, 0.017 if pair == (7, 8) else 0.022))
            else:
                rows.extend(_constraints(J, R, hulls, pair, chunk, margin))
    active = np.zeros(len(J), bool)
    for k, *_ in rows + spikes:
        active[max(0, k - 9) : k + 11] = True
    if focus is not None:
        active[focus] = True
    if not active.any():
        return packet
    idx = np.flatnonzero(active)
    nv = len(idx) * len(MOVING) * 3
    layout = np.full((len(J), 22, 3), -1, int)
    for m, i in enumerate(MOVING):
        layout[idx, i] = np.arange(len(idx) * 3).reshape(-1, 3) + m * len(idx) * 3
    # Quadratic terms share a sparse row builder. Empty columns are fixed FK roots.
    values, cols, ri, targets = [], [], [], []

    def add(blocks, y, weight=1.0):
        n = len(y)
        weight = np.broadcast_to(weight, (n,))
        for columns, coeff in blocks:
            v = np.broadcast_to(coeff, columns.shape) * weight[:, None]
            u, w = np.nonzero((columns >= 0) & (v != 0))
            ri.extend(len(targets) + u)
            cols.extend(columns[u, w])
            values.extend(v[u, w])
        targets.extend(np.broadcast_to(y, (n,)) * weight)

    def matrix():
        A = sparse.coo_matrix((values, (ri, cols)), shape=(len(targets), nv)).tocsc()
        return A, np.asarray(targets)

    def block(keys, coeff):
        return keys.reshape(-1, 1), coeff

    for i, p in BONES.items():
        var = layout[idx, i]
        r = J[:, i] - reference[:, i]
        add([block(var, 1.0)], -r[idx].ravel(), 1.0 if i > 8 else 1.4)
        add([block(var, 1.0)], np.zeros(var.size), 1.0)
        if view is not None:
            axes = view[idx]
            for ax in (0, 1):
                add([(var, axes[:, ax])], -dot(axes[:, ax], r[idx]), 2.8)
        if i in (7, 8):
            sole = hulls[i * -1 + 6]
            low = (sole @ R[idx, i, 2, :, None]).min(1)[:, 0] + J[idx, i, 2]
            add([(var, [0, 0, 1])], -r[idx, 2], np.where(low < 0.025, 55.0, 2.0))
        # High weight on the first-order bone length equations. Final FK
        # enforces lengths exactly, even on the last nonlinear iteration.
        axis = unit(J[idx, i] - J[idx, p])
        add([(var, axis), (layout[idx, p], -axis)], np.zeros(len(idx)), 120.0)
        ii = np.flatnonzero(active[:-2] | active[1:-1] | active[2:])
        add(
            [block(layout[ii, i], 1.0), block(layout[ii + 1, i], -2.0), block(layout[ii + 2, i], 1.0)],
            -(r[ii] - 2 * r[ii + 1] + r[ii + 2]).ravel(),
            3.0,
        )
        # Damp isolated wrist reversals in the observations themselves.
        if i in (20, 21):
            acc = J[ii, i] - 2 * J[ii + 1, i] + J[ii + 2, i]
            w = np.clip((norm(acc) - 0.14) * 7, 0.0, 3.0)
            add(
                [block(layout[ii, i], 1.0), block(layout[ii + 1, i], -2.0), block(layout[ii + 2, i], 1.0)],
                -acc.ravel(),
                np.repeat(w, 3),
            )
    L, y = matrix()
    values, cols, ri, targets = [], [], [], []
    if rows:
        t, i, j, u, g = [np.asarray(x) for x in zip(*rows)]
        add([(layout[t, i], -u), (layout[t, j], u)], -g)
    if spikes:
        t, i, u, g = [np.asarray(x) for x in zip(*spikes)]
        add([(layout[t + 1, i], u), (layout[t, i], -u)], g)
    if barriers:
        for t, parts, u, g in barriers:
            l = int(t)
            f = t - l
            for h, a in parts:
                if h not in BONES:
                    continue
                for k, w in ((l, 1 - f), (l + 1, f)):
                    if w > 0 and layout[k, h, 0] >= 0:
                        ri.extend([len(targets)] * 3)
                        cols.extend(layout[k, h])
                        values.extend(-w * a * u)
            targets.append(-g)
    A, b = matrix()
    # Slack handles infeasible fixed-endpoint planes and near-straight limbs.
    h = len(b)
    P = sparse.block_diag([L.T @ L, sparse.eye(h) * (2500 if barriers else 450)], format="csc")
    C = sparse.hstack([A, -sparse.eye(h)], format="csc")
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1.0e-8
    settings.tol_feas = 1.0e-8
    solution = clarabel.DefaultSolver(
        P, np.r_[-L.T @ y, np.zeros(h)], C, b, [clarabel.NonnegativeConeT(h)], settings
    ).solve()
    if str(solution.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(str(solution.status))
    delta = np.array(solution.x[:nv])
    updates = delta.reshape(len(MOVING), len(idx), 3)
    updates /= np.maximum(norm(updates).max(0) / (0.024 if barriers else 0.045), 1.0)[None, :, None]
    target = J.copy()
    for node in MOVING:
        target[idx, node] += delta[layout[idx, node]]
    return posed(packet, J, R, target)


def clear_floor(packet, extra_vertices=None, floor=-0.0015):
    """Enforce ice clearance at exposures and between them via a smooth root lift."""
    motion = ProgrammeMotion(packet)
    t = motion.times
    times = np.r_[((t[:-1, None] + np.diff(t)[:, None] * np.arange(8) / 8).ravel()), t[-1]]
    hulls = _hulls(packet, extra_vertices)
    low = []
    for sec in np.array_split(times, max(len(times) // 1200, 1)):
        st = motion(sec)
        low.append(
            np.minimum.reduce(
                [
                    st["joints"][:, 7 + f, 2]
                    + (hulls[-1 - f] @ st["rotations"][:, 7 + f, 2, :, None]).min(1)[:, 0]
                    for f in (0, 1)
                ]
            )
        )
    gaps = np.maximum(floor - np.concatenate(low), 0)
    need = np.maximum.reduceat(gaps, np.arange(len(t)) * 8)
    need = np.maximum(need, np.r_[0.0, need[:-1]])
    change = np.maximum(need, gaussian_filter1d(maximum_filter1d(need, 5), 1.0))
    root = packet["pelvis_world_m"].copy()
    root[:, 2] += change
    return dict(packet, pelvis_world_m=root)


def crossing_intervals(J, subdivisions=1, guard=0.001):
    """Return near contacts and true interior side changes, by native interval."""
    out = {}
    for a, b in PAIRS:
        A, B, C, D = [J[:, i] for i in (BONES[a], a, BONES[b], b)]
        sep, u, v = closest(A, B, C, D)
        w = dot(A - C, np.cross(B - A, D - C))
        cross = np.flatnonzero((w[:-1] * w[1:] < 0) & (norm(sep[1:]) < 0.12) & (norm(sep[:-1]) < 0.12))
        alpha = abs(w[cross]) / (abs(w[cross]) + abs(w[cross + 1]))
        p, q, r, s = [x[cross] + (x[cross + 1] - x[cross]) * alpha[:, None] for x in (A, B, C, D)]
        delta, x, y = closest(p, q, r, s)
        hits = cross[(x > 0) & (x < 1) & (y > 0) & (y < 1) & (norm(delta) < 0.02)]
        close = np.flatnonzero(norm(sep) < guard)
        if len(close) or len(hits):
            out[(a, b)] = np.unique(np.r_[close, hits] // subdivisions)
    return out


def interpolate(packet, subdivisions=4):
    motion = ProgrammeMotion(packet)
    t = motion.times
    times = np.r_[
        (t[:-1, None] + np.diff(t)[:, None] * np.arange(subdivisions) / subdivisions).ravel(), t[-1]
    ]
    J = []
    R = []
    for sec in np.array_split(times, max(1, len(times) // 1200)):
        state = motion(sec)
        J.append(state["joints"][:, :22])
        R.append(state["rotations"][:, [7, 8]])
    return np.concatenate(J), np.concatenate(R)


def refine(packet, seeds, extra_vertices=None, view=None, passes=5, verbose=False):
    """Run local rigid-chain repairs around detected issues. Input poses are immutable."""
    reference, _ = joint_state(packet)
    hulls = _hulls(packet, extra_vertices)
    dt = np.diff(ProgrammeMotion(packet).times)
    contacts = {p: np.unique(ids) for p, ids in seeds.items()}
    for k in range(passes):
        J, R = joint_state(packet)
        if k and k % 3 == 0:
            sub, _ = interpolate(packet, 3)
            new = crossing_intervals(sub, 3, 0.006)
            for p, ids in new.items():
                contacts[p] = np.unique(np.r_[contacts.get(p, np.array([], int)), ids])
        spikes = _limit_spikes(J, dt)
        if verbose:
            print(
                "pass",
                k,
                "risks",
                sum(map(len, contacts.values())),
                "wrist/ankle",
                len(spikes),
                "step",
                norm(np.diff(J[:, [20, 21]], axis=0)).max(),
                "shift",
                norm(J - reference).max(),
                flush=True,
            )
        packet = _solve(J, R, packet, contacts, hulls, reference, spikes, view)
    return recompute_skates(clear_floor(packet, extra_vertices))


def closest_planes(J, A, ids, idx):
    if len(idx) == 0:
        return []
    i, j = ids
    result = []
    if j > 0:
        p, q, r, s = [J[:, k] for k in (BONES[i], i, BONES[j], j)]
        d, u, v = closest(p, q, r, s)
        distance = norm(d)
        mask = distance < 0.075
        if not mask.any():
            return []
        for ix in np.flatnonzero(mask):
            if distance[ix] < 1.0e-10:
                continue
            result.append(
                (
                    idx[ix],
                    [(BONES[i], 1 - u[ix]), (i, u[ix]), (BONES[j], v[ix] - 1), (j, -v[ix])],
                    d[ix] / distance[ix],
                    0.022 - distance[ix],
                )
            )
        return result
    # Surface constraints from support functions of the two local hulls.
    f = -1 - j
    origin = J[:, 7 + f]
    rot, mesh, support, grid = A
    if i < 0:
        near = norm(origin - J[:, 7]) < 0.50
    else:
        a, b = J[:, BONES[i]], J[:, i]
        t = np.clip(dot(origin - a, b - a) / np.maximum(1e-9, dot(b - a, b - a)), 0, 1)
        near = norm(a + t[:, None] * (b - a) - origin) < 0.31
    for kk in np.array_split(np.flatnonzero(near), int(near.sum() / 60) + 1):
        if not len(kk):
            continue
        axes = rot[kk, f] @ grid.T
        if i < 0:
            x = mesh[0] @ (rot[kk, 0].transpose(0, 2, 1) @ axes)
            s = x.min(1) + ((J[kk, 7] - origin[kk])[:, None] @ axes)[:, 0]
        else:
            diff = J[kk][:, [BONES[i], i]] - origin[kk, None]
            vals = diff @ axes
            s = vals.min(1)
        gap = s - support[f]
        best = gap.argmax(1)
        for l in np.flatnonzero(gap.max(1) < 0.045):
            q0 = kk[l]
            k = best[l]
            axis = axes[l, :, k]
            if i < 0:
                result.append((idx[q0], [(7, 1.0), (8, -1.0)], axis, 0.009 - gap[l, k]))
            else:
                for w, h in enumerate((BONES[i], i)):
                    req = 0.010 + support[f][k] - vals[l, w, k]
                    if req > -0.04:
                        result.append((idx[q0], [(h, 1.0), (7 + f, -1.0)], axis, req))
    return result


def protect(packet, ids, hulls, sub=3, viewer=False):
    """Local supporting half-spaces at exposures and interior sample times."""
    out = []
    motion = ProgrammeMotion(packet)
    phases = (np.arange(sub) / sub)[None, :]
    times = (ids[:, None] + phases).ravel()
    times = times[times <= len(motion.times) - 1]
    st = motion(np.interp(times, np.arange(len(motion.times)), motion.times))
    J = st["joints"][:, :22]
    R = st["rotations"][:, [7, 8]]
    if viewer:
        J, R = interpolated_pose(packet, times)
    grid = np.vstack((_directions(312), np.eye(3), -np.eye(3)))
    mesh = [hulls[-1], hulls[-2]]
    support = [(v @ grid.T).max(0) for v in mesh]
    A = R, mesh, support, grid
    for pair in PAIRS + [(-1, -2)] + [(h, -1 - f) for f in (0, 1) for h in MOVING if h not in (4 + f, 7 + f)]:
        out.extend(closest_planes(J, A, pair, times))
    return out


def polish(packet, original, extra_vertices, view=None, steps=9, verbose=False):
    reference, _ = joint_state(original)
    hulls = _hulls(original, extra_vertices)
    dt = np.diff(ProgrammeMotion(packet).times)
    J, R = joint_state(packet)
    focus = norm((J - J[:, 0, None]) - (reference - reference[:, 0, None])).max(1) > 0.0008
    ids = np.flatnonzero(maximum_filter1d(focus, 7))
    for step in range(steps):
        barriers = protect(packet, ids, hulls, sub=3 if step < steps - 2 else 5)
        spikes = _limit_spikes(J, dt)
        if verbose:
            print(step, len(ids), len(barriers), len(spikes), norm(J - reference).max(), flush=True)
        packet = _solve(J, R, packet, {}, hulls, reference, spikes, view, barriers=barriers, focus=ids)
        J, R = joint_state(packet)
    return recompute_skates(clear_floor(packet, extra_vertices))


def _bend(p0, m0, e0, angle, axis):
    # Rodrigues rotation of a bend plane. A swivel about the proximal-distal
    # chord preserves both the end effector and both segment lengths.
    u = unit(axis)
    c = np.cos(angle)[..., None]
    s = np.sin(angle)[..., None]

    def rot(v):
        return p0 + c * v + s * np.cross(u, v) + (1 - c) * u * dot(u, v)[..., None]

    return rot(m0 - p0), rot(e0 - p0)


def _test_path(points, a, b):
    A, B, C, D = [points[:, :, i] for i in (BONES[a], a, BONES[b], b)]
    dist = norm(closest(A, B, C, D)[0])
    side = dot(A - C, np.cross(B - A, D - C))
    flip = np.where((side[:, 1:] * side[:, :-1] < 0) & (dist[:, 1:] < 0.14) & (dist[:, :-1] < 0.14))
    if len(flip[0]):
        k, l = flip
        t = abs(side[k, l]) / (abs(side[k, l]) + abs(side[k, l + 1]))
        p, q, r, s = [x[k, l] + t[:, None] * (x[k, l + 1] - x[k, l]) for x in (A, B, C, D)]
        d, u, v = closest(p, q, r, s)
        cross = (u > 0) & (u < 1) & (v > 0) & (v < 1) & (norm(d) < 0.024)
        dist[k[cross], l[cross]] = 0.0
    return dist.min(1)


def detour(packet, pair, time, view=None, seed=0, draws=2100):
    """Resolve a remaining side change by testing compact bend-plane alternatives."""
    J, R = joint_state(packet)
    chains = [chain for chain in CHAINS if any(b in chain[1:] for b in pair)]
    rng = np.random.default_rng(seed)
    start = max(0, int(time) - 17)
    end = min(len(J), int(time) + 19)
    ix = np.arange(start, end)
    t = ix - time
    base = J[ix]
    best = []
    xq = np.arange(0, len(t) - 1, 0.25)
    l = xq.astype(int)
    alpha = (xq - l)[None, :, None, None]
    for n in range(0, draws, 96):
        num = min(96, draws - n)
        out = np.broadcast_to(base, (num, *base.shape)).copy()
        widths = rng.uniform(1.4, 5.6, (num, 1))
        offset = rng.uniform(-1.8, 1.8, (num, 1))
        envelope = np.exp(-0.5 * ((t[None, :] - offset) / widths) ** 2)
        envelope *= np.clip((16 - abs(t)) / 4, 0, 1)
        for root, joint, tip in chains:
            if tip < 10 and pair[1] > 10:
                continue
            vec = rng.normal(size=(num, 1, 3))
            axis = base[None, :, tip] - base[None, :, root]
            theta = rng.uniform(-2.2, 2.2, (num, 1)) * envelope
            mode = rng.random((num, 1))
            theta[mode[:, 0] < 0.12] = 0
            if tip < 10:
                # Only the free limb may swing about its hip.
                clearance = packet["blade_endpoints_world_m"][ix, tip - 7, :, 2].min(-1)
                if clearance[np.argmin(abs(t))] > 0.04:
                    free = mode > 0.22
                    axis = np.where(free[..., None], vec, axis)
                    theta = np.where(free, 0.64 * theta * np.clip((clearance - 0.015) / 0.12, 0, 1), theta)
            if tip > 10:
                swivel = mode < 0.42
                axis = np.where(swivel[..., None], axis, vec)
                theta = np.where(swivel, theta, 0.52 * theta)
            mid, pt = _bend(base[None, :, root], base[None, :, joint], base[None, :, tip], theta, axis)
            if tip > 10:
                # Change elbow flexion too. This gives a wrist an escape route
                # when two adjacent segments meet in the middle of a bone.
                vec2 = rng.normal(size=(num, 1, 3))
                hinge = rng.uniform(-1.3, 1.3, (num, 1)) * envelope
                hinge[mode[:, 0] < 0.74] = 0.0
                _, pt = _bend(mid, mid, pt, hinge, vec2)
            out[:, :, joint] = mid
            out[:, :, tip] = pt
        dense = out[:, l] + alpha * (out[:, l + 1] - out[:, l])
        stable = _test_path(dense, *pair) > 0.010
        for _, _, tip in chains:
            if tip < 10:
                clearance = packet["blade_endpoints_world_m"][ix, tip - 7, :, 2].min(-1)
                stable &= np.all(
                    (out[:, :, tip, 2] - base[:, tip, 2]) >= -np.maximum(0.0, clearance - 0.012) - 0.0001,
                    axis=1,
                )
        if not stable.any():
            continue
        dense = dense[stable]
        out = out[stable]
        ok = np.ones(len(out), bool)
        changed = {k for ch in chains for k in ch[1:]}
        for a, b in PAIRS:
            if (a in changed or b in changed) and (a, b) != pair:
                ok &= _test_path(dense, a, b) > 0.006
                if not ok.any():
                    break
        if not ok.any():
            continue
        rem = out[ok]
        d = (rem - base)[:, :, list(changed)]
        loss = dot(d, d).sum((1, 2))
        if view is not None:
            proj = np.einsum("tjd,ntkd->ntkj", view[ix, :2], d)
            loss += 1.6 * (proj**2).sum((1, 2, 3))
        speeds = norm(np.diff(rem[:, :, list(changed)], axis=1))
        loss += np.sum((np.maximum(speeds - 0.22, 0) * 6) ** 2, axis=(1, 2))
        loss += np.sum(np.diff(d, 2, axis=1) ** 2, axis=(1, 2, 3)) * 3
        best.extend([(float(loss[k]), rem[k]) for k in np.argsort(loss)[:4]])

    def candidate(target):
        trial = J.copy()
        trial[ix] = target
        result = posed(packet, J, R, trial)
        times = np.arange(start, end - 1, 0.125)
        T = ProgrammeMotion(result)
        samples = T(np.interp(times, np.arange(len(J)), T.times))
        pts = samples["joints"][:, :22]
        bad = crossing_intervals(pts, 8, 0.002)
        if bad or crossing_intervals(interpolated_pose(result, times)[0], 8, 0.003):
            return None
        h = hardware_hits(pts, pts[:, [7, 8]], samples["rotations"][:, [7, 8]], mesh_samples(packet, times))
        if h:
            return None
        if footwear_hits(pts[:, [7, 8]], samples["rotations"][:, [7, 8]], mesh_samples(packet, times)):
            return None
        return result

    for _, target in sorted(best, key=lambda x: x[0]):
        result = candidate(target)
        if result is not None:
            return result
    return None


def interpolated_pose(packet, index):
    """Evaluate an ankle-child player with linear translations and quaternion SLERP."""
    from .programme_world_motion import quat_matrices

    lo = index.astype(int)
    hi = np.minimum(lo + 1, len(packet["pts"]) - 1)
    u = (index - lo)[:, None, None]
    root = packet["pelvis_world_m"]
    q = packet["local_quaternion"][:, :22]
    a, b = unit(q[lo]), unit(q[hi])
    b = np.where(dot(a, b)[..., None] < 0, -b, b)
    theta = np.maximum(1.0e-8, np.arccos(np.clip(dot(a, b), -1.0, 1.0)))[..., None]
    local = quat_matrices(unit(a * np.sin(theta * (1 - u)) + b * np.sin(theta * u)))
    J = np.empty_like(local[:, :, :, 0])
    J[:, 0] = root[lo] + u[:, 0] * (root[hi] - root[lo])
    rest = packet["rest"]
    for child, parent in enumerate(packet["parents"][1:22], 1):
        J[:, child] = J[:, parent] + local[:, parent] @ (rest[child] - rest[parent])
        local[:, child] = local[:, parent] @ local[:, child]
    return J, local[:, [7, 8]]


def settle(packet, ids, extra_vertices, view=None, rounds=6):
    """Refine short local windows against both native and viewer interpolation."""
    reference, _ = joint_state(packet)
    hulls = _hulls(packet, extra_vertices)
    dt = np.diff(ProgrammeMotion(packet).times)
    ids = np.unique(np.clip(np.array(ids, dtype=int)[:, None] + np.arange(-7, 9), 0, len(reference) - 1))
    for step in range(rounds):
        barriers = protect(packet, ids, hulls, sub=10)
        barriers.extend(protect(packet, ids, hulls, sub=10, viewer=True))
        J, R = joint_state(packet)
        spikes = [s for s in _limit_spikes(J, dt) if s[0] in ids]
        packet = _solve(J, R, packet, {}, hulls, reference, spikes, view, barriers=barriers, focus=ids)
    return recompute_skates(packet)


def floor_both(packet, extra_vertices=None, sub=10):
    """Envelope of the complete native and web meshes at both interpolations."""
    hulls = _hulls(packet, extra_vertices)
    t = ProgrammeMotion(packet)
    grid = np.arange((len(t.times) - 1) * sub + 1) / sub
    low = []
    for ix in np.array_split(grid, len(grid) // 1400 + 1):
        sample = t(np.interp(ix, np.arange(len(t.times)), t.times))
        candidates = []
        for pos, rotation in [
            (sample["joints"], sample["rotations"][:, [7, 8]]),
            interpolated_pose(packet, ix),
        ]:
            for i in (0, 1):
                candidates.append(
                    pos[:, 7 + i, 2] + (hulls[-1 - i] @ rotation[:, i, 2, :, None]).min(1)[:, 0]
                )
        low.extend(np.minimum.reduce(candidates))
    need = np.maximum(-0.0018 - np.asarray(low), 0)
    need = np.maximum.reduceat(need, np.arange(len(t.times)) * sub)
    need = np.maximum(need, np.r_[0.0, need[:-1]])
    lift = np.maximum(need, gaussian_filter1d(maximum_filter1d(need, 5), 1.0))
    root = packet["pelvis_world_m"].copy()
    root[:, 2] += lift
    return recompute_skates(dict(packet, pelvis_world_m=root))


def segment_triangle(p, q, triangles):
    """Möller–Trumbore intersection of finite segments and triangular faces."""
    v0, v1, v2 = np.moveaxis(triangles, -2, 0)
    e1, e2, r = v1 - v0, v2 - v0, q - p
    h = np.cross(r, e2)
    det = dot(e1, h)
    good = abs(det) > 1e-14
    inv = 1 / np.where(good, det, 1)
    w = p - v0
    u = dot(w, h) * inv
    h2 = np.cross(w, e1)
    v = dot(r, h2) * inv
    t = dot(e2, h2) * inv
    return good & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


def hardware_hits(J, positions, orientations, meshes):
    """Test both arm chains and opposite leg against all footwear parts."""
    result = {}
    for f, (V, F) in enumerate(meshes):
        p = positions[:, f]
        M = orientations[:, f]
        lo = np.min(V.reshape(-1, 3), 0) - 0.010
        hi = np.max(V.reshape(-1, 3), 0) + 0.010
        for child, parent in BONES.items():
            if child in (4 + f, 7 + f):
                continue
            start, end = [np.einsum("nki,nk->ni", M, J[:, k] - p) for k in (parent, child)]
            step = end - start
            sign = np.where(abs(step) < 1.0e-14, 1.0e-14, step)
            a, b = (lo - start) / sign, (hi - start) / sign
            active = np.flatnonzero(
                np.maximum(np.minimum(a, b).max(1), 0.0) <= np.minimum(np.maximum(a, b).min(1), 1.0)
            )
            hits = []
            for i in range(0, len(active), 128):
                w = active[i : i + 128]
                faces = V[F] if V.ndim == 2 else V[w][:, F]
                hit = segment_triangle(start[w, None], end[w, None], faces)
                hits.extend(w[hit.any(1)])
            if hits:
                result[(child, -1 - f)] = np.array(hits, dtype=int)
    return result


def part_groups(vertices, faces, depth=7):
    if not depth or len(faces) < 8:
        return [faces]
    centres = vertices[faces].mean(1)
    dim = np.ptp(centres, axis=0).argmax()
    ids = faces[np.argsort(centres[:, dim])]
    mid = len(ids) // 2
    return part_groups(vertices, ids[:mid], depth - 1) + part_groups(vertices, ids[mid:], depth - 1)


def footwear_hits(positions, orientations, meshes):
    """Conservative support-plane rejection followed by two-way triangle tests.

    Each entry is a local mesh, optionally with vertices for every time sample.
    """
    data = []
    for f, (V, F) in enumerate(meshes):
        verts = V if V.ndim == 2 else V[0]
        centre = (verts.max(0) + verts.min(0)) / 2
        radius = norm(verts - centre).max()
        if V.ndim == 3:
            radius += np.max(norm(V - verts))
        data.append((positions[:, f] + orientations[:, f] @ centre, radius))
    dc = data[0][0] - data[1][0]
    ids = np.flatnonzero(norm(dc) < data[0][1] + data[1][1])
    # Reject pairs separated in at least one local axis, or along the centre line.
    for k in range(7):
        if not len(ids):
            return []
        axis = unit(dc[ids]) if k == 0 else orientations[ids, (k - 1) // 3, :, (k - 1) % 3]
        axis *= np.where(dot(axis, dc[ids]) >= 0, 1.0, -1.0)[:, None]
        separation = dot(axis, positions[ids, 0] - positions[ids, 1])
        for f, (V, _) in enumerate(meshes):
            d = np.einsum("nki,nk->ni", orientations[ids, f], axis) * (1 - 2 * f)
            if V.ndim == 2:
                separation += (d @ V.T).min(1)
            else:
                separation += np.einsum("nvi,ni->nv", V[ids], d).min(1)
        ids = ids[separation <= 1e-10]
    parts = []
    for f, (V, F) in enumerate(meshes):
        chunks = part_groups(V if V.ndim == 2 else V[0], F)
        size = max(map(len, chunks))
        parts.append(np.stack([np.pad(q, ((0, size - len(q)), (0, 0)), mode="edge") for q in chunks]))
    hits = []
    for s in range(0, len(ids), 32):
        keys = ids[s : s + 32]
        blocks = []
        for f, (V, F) in enumerate(meshes):
            pts = (V if V.ndim == 2 else V[keys]) @ orientations[keys, f].transpose(0, 2, 1) + positions[
                keys, f, None
            ]
            tri = pts[:, parts[f]]
            blocks.append((tri, tri.min((2, 3)), tri.max((2, 3))))
        (A, al, ah), (B, bl, bh) = blocks
        samples, ia, ib = np.where(
            ((al[:, :, None] <= bh[:, None]) & (bl[:, None] <= ah[:, :, None])).all(-1)
        )
        if not len(samples):
            continue
        at, bt = A[samples, ia], B[samples, ib]
        k, i, j = np.where(
            (
                (at.min(2)[:, :, None] <= bt.max(2)[:, None]) & (bt.min(2)[:, None] <= at.max(2)[:, :, None])
            ).all(-1)
        )
        if not len(k):
            continue
        x, y = at[k, i], bt[k, j]
        found = np.zeros(len(k), bool)
        for u, v in ((x, y), (y, x)):
            for e in range(3):
                found |= segment_triangle(u[:, e], u[:, (e + 1) % 3], v)
        hits.extend(np.unique(keys[samples[k[found]]]).tolist())
    return hits


def mesh_samples(packet, index):
    result = []
    for f in range(2):
        v = packet["skate_mesh_local_m"][f].astype(float)
        faces = packet["skate_mesh_faces"]
        if "skate_upper_coefficients" in packet:
            ids = np.unique(faces[packet["skate_mesh_parts"] == "upper"])
            basis = packet["skate_upper_basis_local_m"][f]
            coeff = packet["skate_upper_coefficients"][:, f]
            x = np.arange(len(coeff))
            c = np.stack([np.interp(index, x, column) for column in coeff.T], -1)
            v = np.broadcast_to(v, (len(index), *v.shape)).copy()
            v[:, ids] += np.einsum("nk,kvi->nvi", c, basis)
        result.append((v, faces))
    return result


def fit_wrist_near_thigh(z, cam, ids, obs, conf, anchors, release_frame, side=1):
    """Fit a wrist travelling near the opposite thigh, with hand-read UV anchors.

    ids and anchor keys are exposure indices, not elapsed milliseconds. obs/conf
    are full-sequence pixel coordinates (N,2,2) for the elbow and wrist and
    detector scores (N,2). cam contains the exposure-centred optical parameters
    and scene scale. Use rolling-shutter reprojection for the final review.
    """
    from .programme_motion_overlay import optical

    k = [16 + side, 18 + side, 20 + side]
    mirrored = np.array([1 if side == 1 else -1, 1, 1])
    if len(ids) < 10 or side not in (0, 1) or np.any(np.diff(ids) != 1):
        raise ValueError("Invalid arm review window")
    J, R = joint_state(z)
    w = J[ids]
    F = R[ids, 0]
    count = len(ids)
    X = w[:, k]

    def local(x):
        return (x - w[:, 0:1]) @ F

    def world(x):
        return x @ F.transpose(0, 2, 1) + w[:, 0:1]

    A = local(X)
    d = norm(np.diff(A, axis=1))
    uv = obs[ids].copy()
    cf = conf[ids].copy()
    weight = np.clip((cf - 0.44) / 0.40, 0.03, 1) / 16
    for i, (u, v) in anchors.items():
        ii = np.where(ids == int(i))[0][0]
        uv[ii, 1] = [u, v]
        weight[ii, 1] = 1 / 4
    sh = A[:, :1]
    thigh = w[:, 2 - side] * 0.72 + w[:, 5 - side] * 0.28
    m0 = np.stack([thigh, thigh], 1)
    B = local(m0)
    B[:, 1] += mirrored * np.array([-0.14, 0, -0.10])
    B[:, 0] = 0.5 * (B[:, 1] + sh[:, 0]) + mirrored * np.array([-0.055, 0, -0.028])
    B[:4] = A[:4, 1:]
    B[-5:] = A[-5:, 1:]
    prior = np.ones_like(B) * 0.095
    prior[:3] = 0.001
    prior[-4:] = 0.001
    prior[ids >= release_frame] = 0.3
    prior[-4:] = 0.001

    def loss(y):
        x = y.reshape(-1, 2, 3)
        pose = np.concatenate([sh, x], axis=1)
        arm = np.diff(pose, axis=1)
        lengths = norm(arm)
        linear = optical(world(x), cam, ids, cam["scale"])
        e = (linear - uv) * weight[:, :, None]
        e = np.where(weight[:, :, None] > 0.125, e, e / np.sqrt(1 + (e / 3) ** 2))
        return np.concatenate(
            [
                ((lengths - d) / 0.0003).ravel(),
                e.ravel(),
                ((x - B) / prior).ravel(),
                (np.diff(x, axis=0) / 0.043).ravel(),
                (np.diff(x, 2, axis=0) / 0.012).ravel(),
                (np.diff(world(x), 2, axis=0) / 0.028).ravel(),
            ]
        )

    blk = lambda k: kron(
        diags([np.ones(count - k)] * (k + 1), list(range(k + 1)), shape=(count - k, count)), np.ones((6, 6))
    )
    mask = vstack(
        [
            kron(identity(count), np.ones((2, 6))),
            kron(identity(count), np.ones((4, 6))),
            identity(count * 6),
            blk(1),
            blk(2),
            blk(2),
        ]
    ).tocsr()
    fit = least_squares(loss, B.ravel(), jac_sparsity=mask, ftol=5e-6, xtol=1.0e-6, max_nfev=110, verbose=0)
    T = J.copy()
    T[ids[:, None], np.array(k[1:])] = world(fit.x.reshape(-1, 2, 3))
    return recompute_skates(posed(z, J, R, T))


def fit_step_depth_order(z, u, cam, ids, obs, measured_span, order_priors):
    """Refit an overlapping step without moving the apparent supporting foot.

    z is the source fit, u the candidate to update, obs contains full-sequence
    knee/ankle UV pairs (left/right knees, left/right ankles). order_priors are
    (exposure index, knee depth difference, ankle depth difference) in metres.
    Positive depth means left is farther away. None inherits the source fit.
    """
    from .programme_motion_overlay import optical

    np.testing.assert_array_equal(z["pts"], u["pts"])
    if len(ids) < 13 or np.any(np.diff(ids) != 1):
        raise ValueError("Invalid step review window")
    J, R = joint_state(z)
    U, V = joint_state(u)
    w = J[ids]
    count = len(ids)
    F = cam["rotation"][ids]
    pts = w[:, [4, 5, 7, 8]]
    H = w[:, 1:3]

    def depth(x):
        return np.einsum("nki,ni->nk", x[:, [0, 2]] - x[:, [1, 3]], F[:, 2])

    def length(x):
        return norm(np.concatenate([x[:, :2] - H, x[:, 2:] - x[:, :2]], axis=1))

    dist = length(pts)
    target = optical(pts, cam, ids, cam["scale"])
    middle = (ids >= measured_span[0]) & (ids <= measured_span[1])
    measured = obs[ids]
    target[middle, :2] = 0.15 * target[middle, :2] + 0.85 * measured[middle, :2]
    target[middle, 2:] = 0.65 * target[middle, 2:] + 0.35 * measured[middle, 2:]
    actual = depth(pts)
    knots = np.array([p[0] for p in order_priors])
    if knots[0] != ids[0] or knots[-1] != ids[-1]:
        raise ValueError("Depth priors must bracket the interval")
    d = np.stack(
        [
            PchipInterpolator(
                knots, [actual[p[0] - ids[0], k] if p[k + 1] is None else p[k + 1] for p in order_priors]
            )(ids)
            for k in range(2)
        ],
        axis=1,
    )
    x = pts.copy()
    x[:, [0, 2]] += (d - actual)[:, :, None] * F[:, None, 2]
    anchor = np.ones((count, 4, 3)) * 0.19
    anchor[:, 3, :] = 0.006
    anchor[:, 1, :] = 0.09
    anchor[:6] = 0.0001
    anchor[-6:] = 0.0001
    vertices = z["skate_mesh_local_m"]
    low = (z["skate_world_rotation"][ids, :, 2:3] @ vertices.transpose(0, 2, 1)).min(-1)[:, :, 0] + z[
        "skate_world_origin_m"
    ][ids, :, 2]
    minz = J[ids, 7:9, 2] - low + 0.002
    x[:, 2:, 2] = np.maximum(x[:, 2:, 2], minz)

    def loss(y):
        X = y.reshape(-1, 4, 3)
        err = optical(X, cam, ids, cam["scale"]) - target
        x0 = X - pts
        return np.concatenate(
            [
                ((length(X) - dist) / 0.0004).ravel(),
                (err / 9).ravel(),
                ((depth(X) - d) / 0.032).ravel(),
                (x0 / anchor).ravel(),
                np.minimum(0.0, (X[:, 2:, 2] - minz) / 0.0003).ravel(),
                (np.diff(x0, axis=0) / 0.055).ravel(),
                (np.diff(X, 2, axis=0) / 0.012).ravel(),
            ]
        )

    blk = lambda k: kron(
        diags([np.ones(count - k)] * (k + 1), list(range(k + 1)), shape=(count - k, count)), np.ones((12, 12))
    )
    mask = vstack(
        [kron(identity(count), np.ones((p, 12))) for p in [4, 8, 2, 12, 2]] + [blk(1), blk(2)]
    ).tocsr()
    fit = least_squares(loss, x.ravel(), jac_sparsity=mask, ftol=1.0e-5, xtol=2.0e-6, max_nfev=180, verbose=0)
    X = fit.x.reshape(x.shape)
    vv = U.copy()
    r = V.copy()
    vv[ids] = w
    r[ids] = R[ids]
    t = vv.copy()
    t[ids[:, None], np.array([4, 5, 7, 8])] = X
    q = u["local_quaternion"].copy()
    q[ids, 1:9] = z["local_quaternion"][ids, 1:9]
    out = posed(with_local_quaternions(u, q), vv, r, t)
    out = recompute_skates(out)

    return out


def _packet_span(z, sl):
    keys = [k for k in z if z[k].ndim and z[k].shape[0] == len(z["pts"])]
    return {k: z[k][sl].copy() if k in keys else z[k] for k in z}


def refine_flight_order(orig, packed, hulls, cam, sl, start, end, exit_phase=None):
    """Refine the leg order for a reviewed interval of a fitted jump.

    Use absolute exposure indices. The support slice includes padding on both
    sides. When supplied, exit_phase gives a pelvis-frame separation direction
    in radians at offsets -4, -2, 0, 2, 4 from the end of the airborne core.
    These are pose hypotheses. Accept a candidate only after reprojection
    against the source and both geometry checks on the full sequence.
    """
    simple = exit_phase is None
    if not simple and (np.shape(exit_phase) != (5,) or not np.isfinite(exit_phase).all()):
        raise ValueError("Expected five finite exit angles")
    if (
        sl.step not in (None, 1)
        or sl.start is None
        or sl.stop is None
        or not (
            0 <= sl.start <= start - 2
            and start <= end
            and end + (2 if simple else 7) < sl.stop <= len(orig["pts"])
        )
    ):
        raise ValueError("Expected a padded exposure range")
    if not np.array_equal(orig["pts"], packed["pts"]) or not np.array_equal(
        orig["time_base"], packed["time_base"]
    ):
        raise ValueError("Inconsistent source clock")
    ref = _packet_span(orig, sl)
    p = _packet_span(packed, sl)
    ids = np.arange(start - sl.start, end - sl.start + (1 if simple else 6))
    leg = [1, 2, 4, 5, 7, 8]
    q = p["local_quaternion"].copy()
    q[:, leg] = ref["local_quaternion"][:, leg]
    p = with_local_quaternions(p, q)
    x0, r0 = joint_state(p)
    dt = np.diff(ProgrammeMotion(p).times)
    focus = np.arange(2, len(x0) - 2)
    lateral = r0[ids, 0, :, 0]
    forward = r0[ids, 0, :, 2]
    normal = unit(forward + lateral * 0.16)
    view = cam["rotation"][sl]
    # Apply the order prior early, taper it, then settle with geometric constraints alone.
    schedule = (14, 5, 9, 11, 7, 0.72) if simple else (21, 9, 13, 17, 13, 0.8)
    count, native_at, viewer_at, release_at, taper_at, taper = schedule
    if not simple:
        axis = ids + sl.start - end
        phase = np.interp(axis, [-4, -2, 0, 2, 4], exit_phase)
        separation = lateral * np.cos(phase)[:, None] + forward * np.sin(phase)[:, None]
        turn = abs(axis) <= 4
    for step in range(count):
        J, R = joint_state(p)
        binds = []
        if step >= native_at:
            binds = protect(p, focus, hulls, sub=3)
            if step >= viewer_at:
                binds += protect(p, focus, hulls, sub=5, viewer=True)
        if step < release_at:
            for li, ri, depth in [(4, 5, 0.053), (7, 8, 0.064)]:
                direction = normal if li == 4 else forward
                required = np.full(len(ids), depth)
                if not simple:
                    direction = np.where(turn[:, None], separation if li == 7 else lateral, direction)
                    required = np.where(turn, 0.152 if li == 7 else 0.08, depth)
                gap = dot(J[ids, li] - J[ids, ri], direction)
                targets = required * (1.0 if step < taper_at else taper) - gap
                for i, k in enumerate(ids):
                    binds.append((k, [(li, 1.0), (ri, -1.0)], direction[i], targets[i]))
        p = _solve(J, R, p, {}, hulls, x0, _limit_spikes(J, dt), view, binds, focus)
    q = packed["local_quaternion"].copy()
    q[sl, leg] = p["local_quaternion"][:, leg]
    return recompute_skates(with_local_quaternions(packed, q))


def fit_observed_skate(packet, cam, foot, anchors, support, extra_vertices=None, pixel_scale=10.0):
    """Fit a rigid skate from approximate heel and pick pixels. Rotate the shin
    about the knee with a small displacement prior on the ankle. Support readings are a soft near-ice prior on the
    full steel mesh, never frame times or a hard contact assignment.
    """
    from .programme_motion_overlay import optical

    if foot not in (0, 1) or not anchors or pixel_scale <= 0:
        raise ValueError("Invalid skate observations")
    readings = {int(i): np.asarray(xy, float).reshape(2, 2) for i, xy in anchors.items()}
    if not set(support) <= set(readings) or not np.isfinite(list(readings.values())).all():
        raise ValueError("Invalid contact readings")
    ids = np.arange(min(readings) - 3, max(readings) + 4)
    if ids[0] < 0 or ids[-1] >= len(packet["pts"]):
        raise ValueError("Insufficient skate context")
    idx = np.array(list(readings)) - ids[0]
    near = np.array(support, int) - ids[0]
    J, R = joint_state(_packet_span(packet, slice(ids[0], ids[-1] + 1)))
    ankle = 7 + foot
    O = J[:, ankle]
    M = R[:, ankle]
    ends = packet["blade_pts_local_m"][foot, [0, -1]]
    faces = packet["skate_mesh_faces"][np.isin(packet["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])]
    steel = packet["skate_mesh_local_m"][foot, np.unique(faces)]
    hull = _hulls(packet, extra_vertices)[-1 - foot]
    times = packet["pts"][ids].astype(float)
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError("Non-monotone source clock")
    step = np.median(dt) / dt

    def world(v):
        return M @ Rotation.from_rotvec(v).as_matrix()

    parent = int(packet["parents"][ankle])
    K = J[:, parent]

    def pose(x):
        v, w = np.split(np.pad(x.reshape(-1, 6), ((1, 1), (0, 0))), 2, axis=1)
        Q = Rotation.from_rotvec(w).as_matrix()
        return v, w, Q, K + np.einsum("nij,nj->ni", Q, O - K)

    # Sample the viewer between exposures with local rotation arcs.
    # Final clearance is checked separately on both exported trajectories.
    def arc(A, fractions):
        rv = Rotation.from_matrix(A[:-1].transpose(0, 2, 1) @ A[1:]).as_rotvec()
        return A[:-1, None] @ Rotation.from_rotvec(
            (rv[:, None] * fractions).reshape(-1, 3)
        ).as_matrix().reshape(len(rv), -1, 3, 3)

    sub = np.array([0.2, 0.4, 0.6, 0.8])[None, :, None]
    hip = int(packet["parents"][parent])
    upper = arc(R[:, 0], sub) @ arc(R[:, 0].transpose(0, 2, 1) @ R[:, hip], sub)
    pelvis = J[:-1, None, 0] + sub * (J[1:, 0] - J[:-1, 0])[:, None]
    rest = packet["rest"]
    knee = pelvis + arc(R[:, 0], sub) @ (rest[hip] - rest[0]) + upper @ (rest[parent] - rest[hip])
    bone = np.einsum("nji,nj->ni", R[:, parent], O - K)

    def loss(x):
        v, w, Q, B = pose(x)
        A = world(v)
        heel_pick = B[:, None] + ends @ A.transpose(0, 2, 1)
        uv = optical(heel_pick, cam, ids, cam["scale"])
        floors = B[:, 2] + (A[:, 2] @ hull.T).min(axis=1)
        heights = B[:, 2] + (A[:, 2] @ steel.T).min(axis=1)
        shin = Q @ R[:, parent]
        sm = upper @ arc(R[:, hip].transpose(0, 2, 1) @ shin, sub)
        am = sm @ arc(shin.transpose(0, 2, 1) @ A, sub)
        lift = knee[:, :, 2] + np.einsum("nsj,nj->ns", sm[:, :, 2], bone[:-1])
        mid = lift + (am[:, :, 2] @ hull.T).min(axis=-1)
        velocity = np.diff(v, axis=0) * step[:, None]
        local = shin.transpose(0, 2, 1) @ A
        rot = Rotation.from_matrix(local).as_rotvec()
        return np.concatenate(
            [
                (rot / np.array([0.52, 0.25, 0.25])).ravel(),
                (np.diff(rot, axis=0) / 0.225).ravel(),
                (np.diff(rot, n=2, axis=0) / 0.16).ravel(),
                ((uv[idx] - np.asarray(list(readings.values()))) / pixel_scale).ravel(),
                (np.diff(uv[idx] - np.asarray(list(readings.values())), axis=1) / pixel_scale).ravel(),
                ((B - O) / 0.049).ravel(),
                (w / np.array([0.19, 0.19, 0.29])).ravel(),
                (np.diff(w, axis=0) / 0.095).ravel(),
                (np.diff(w, n=2, axis=0) / 0.07).ravel(),
                (v / 0.42).ravel(),
                (velocity / 0.32).ravel(),
                (np.diff(velocity, axis=0) / 0.23).ravel(),
                np.minimum(0, floors - 0.001) / 0.0005,
                (heights[near] - 0.0025) / 0.002,
                (np.minimum(0, mid - 0.00095) / 0.00065).ravel(),
                np.diff(np.diff(heights) * step) / 0.043,
            ]
        )

    result = least_squares(loss, np.zeros((len(ids) - 2) * 6), max_nfev=240, ftol=1e-5)
    if not result.success:
        raise RuntimeError(result.message)
    v, w, Q, B = pose(result.x)
    A = world(v)
    q = packet["local_quaternion"].copy()
    shin = Q @ R[:, parent]
    q[ids[1:-1], parent] = make_quat((R[:, hip].transpose(0, 2, 1) @ shin)[1:-1])
    q[ids[1:-1], ankle] = make_quat((shin.transpose(0, 2, 1) @ A)[1:-1])
    return recompute_skates(with_local_quaternions(packet, q))


def fit_reviewed_trunk(packet, cam, first, last, observed, confidence, prior_projection):
    """Use the head and two shoulders across a shot boundary to constrain upper-body tilt.
    Leave the pelvis and lower body untouched. Use a broad head tolerance for
    the offset between the source landmark and the centre of the head.
    """
    from .programme_motion_overlay import optical

    if not 0 <= first < last < len(packet["pts"]):
        raise ValueError("Invalid trunk interval")
    ids = np.arange(max(0, first - 6), min(len(packet["pts"]), last + 7))
    n = len(ids)
    J, R = joint_state(_packet_span(packet, slice(ids[0], ids[-1] + 1)))
    origin = J[:, 3:4]
    nodes = J[:, 15:18]
    xy = optical(nodes, cam, ids, cam["scale"])
    target = observed[ids, :3] - prior_projection[ids, 15:18] + xy
    weights = confidence[ids, :3, None] / np.array([32.0, 12.0, 12.0])[None, :, None]
    weights = np.where(np.isfinite(target) & np.isfinite(weights), weights, 0.0)
    target = np.nan_to_num(target)
    scale = np.clip(np.minimum(ids - first + 6, last + 6 - ids) / 6, 0, 1)

    def rotations(x):
        return np.pad(x.reshape(-1, 3), ((1, 1), (0, 0))) * scale[:, None]

    def loss(x):
        vec = rotations(x)
        moved = origin + np.einsum("nij,nbj->nbi", Rotation.from_rotvec(vec).as_matrix(), nodes - origin)
        residual = optical(moved, cam, ids, cam["scale"]) - target
        return np.concatenate(
            [
                (residual * weights).ravel(),
                x / 0.30,
                (np.diff(vec, axis=0) / 0.095).ravel(),
                (np.diff(vec, n=2, axis=0) / 0.050).ravel(),
            ]
        )

    fit = least_squares(loss, np.zeros((n - 2) * 3), loss="soft_l1", f_scale=2.0)
    if not fit.success:
        raise RuntimeError(fit.message)
    q = packet["local_quaternion"].copy()
    M = Rotation.from_rotvec(rotations(fit.x)).as_matrix()
    q[ids[1:-1], 3] = make_quat((R[:, 0].transpose(0, 2, 1) @ M @ R[:, 3])[1:-1])
    return with_local_quaternions(packet, q)


def refine_projected_chains(packet, camera, indices, targets, confidence, prior_uv, *, sigma_px=10.,
                            trusted=None, changes=None, iterations=12):
    """Fit ankle and knee markers to rolling-shutter residuals over a whole episode.

    Keep the original ankle orientation and the support height. The marker
    offsets and readout shift are remeasured at the start of each pass.
    Preserve foreshortening by regularizing depth and the change in flexion.
    """
    from .programme_motion_overlay import optical
    from scipy.sparse.linalg import spsolve

    J, R = joint_state(packet)
    n = len(J)
    if prior_uv.shape != (n, 4, 2) or targets.shape != prior_uv.shape or confidence.shape != (n, 4):
        raise ValueError("Expected left/right knee and ankle markers at each native exposure")
    if n < 4 or sigma_px <= 0 or len(indices) != n:
        raise ValueError("Invalid leg fitting span")
    t = packet["pts"].astype(float) * np.divide(*packet["time_base"])
    step = np.diff(t)
    if np.any(step <= 0):
        raise ValueError("Non-increasing source times")

    def project(x):
        return optical(x, camera, indices, camera["scale"])

    idx = np.arange(n*6).reshape(n, 2, 3)
    size = n*6
    def mat(coeff, columns):
        return sparse.csr_matrix((coeff.ravel(), columns.ravel(),
                                 np.arange(0, coeff.size+1, coeff.shape[-1])),
                                 shape=(coeff.size//coeff.shape[-1], size))
    d = np.median(step)/step
    D1 = kron(diags([-d, d], [0, 1], shape=(n-1, n)), identity(6))
    D2 = kron(diags([d[:-1], -d[:-1]-d[1:], d[1:]], [0, 1, 2], shape=(n-2, n)), identity(6))
    desired = J.copy()
    for side in range(2):
        B = J[:, [4+side, 7+side]].copy()
        fixed = J[:, 1+side:2+side]
        x = B.copy()
        def vectors(y):
            return y - np.concatenate((fixed, y[:, :1]), axis=1)
        length = norm(vectors(B))
        raw = targets[:, side::2].astype(float)
        ok = np.isfinite(raw).all(-1) & np.isfinite(confidence[:, side::2])
        raw[~ok] = 0
        prior = prior_uv[:, side::2]
        error = norm(prior - raw)
        confidence_side = np.where(ok, np.clip((confidence[:, side::2]-.28)/.52, 0., 1.), 0.)
        strong = np.zeros_like(ok) if trusted is None else trusted[:, side::2]
        # Do not attract a leg towards an unmatched duplicate from the other side.
        opposite = norm(raw - prior_uv[:, 1-side::2])
        score = confidence_side * np.where(strong, 1.25, np.clip((opposite-error+65)/52., 0., 1.))
        score *= np.where(strong, 1., np.clip((205-error)/90., 0., 1.))
        target = raw - (prior-project(x))
        low = B[:, 1, 2] + (R[:, 7+side, 2] @ packet["skate_mesh_local_m"][side].T).min(1)
        planted = low < .025
        # Corrections are regularized along the optical ray and through time.
        scale = np.ones((n, 2)) if changes is None else changes[:, side::2]
        weight = 1./(np.array([.063, .079])*np.clip(scale, .001, 4.))
        ray = unit(B-camera["centre"][indices, None]*camera["scale"])
        G = mat(ray*weight[:, :, None], idx)
        W = np.repeat(weight.ravel(), 3)**2
        W[5::6] += np.where(planted, 1./.0010**2, 1./.048**2)
        M = diags(W) + G.T@G + (D1.T@D1)/.040**2 + (D2.T@D2)/.017**2
        initial = B.ravel()
        source = M @ initial
        M = M + (D2.T@D2)/.045**2
        initial_dir = unit(vectors(B))
        for k in range(iterations):
            u = project(x)
            jac = np.stack([(project(x+axis)-u)*1e5 for axis in np.eye(3)*1e-5], -1)
            wt = score / sigma_px * (1.+(norm(u-target)/62.)**2)**(-.25)
            P = mat(jac*wt[:, :, None, None], np.broadcast_to(idx[:, :, None], jac.shape))
            direction = unit(vectors(x))
            H = mat(direction, idx) - mat(direction*np.array([0.,1.])[None,:,None], np.maximum(0,idx-3))
            # Resist sideways knee flexion about the anatomical hinge.
            axis = R[:, 4+side, :, 0]
            L = np.stack((-axis*(1./length).sum(1)[:,None], axis/length[:,1:]), axis=1)
            A = mat(L.reshape(n,6), idx.reshape(n,6))
            bend = dot(axis, initial_dir[:,1]-initial_dir[:,0] - direction[:,1]+direction[:,0])
            g = source - M@x.ravel() + P.T@((target-u)*wt[:,:,None]).ravel() + A.T@bend/.08**2
            T = M + P.T@P + H.T@H/.0006**2 + A.T@A/.08**2 + identity(size)/.050**2
            update = spsolve(T.tocsc(), g).reshape(n, 2, 3)
            update *= np.minimum(.87, .045/np.maximum(norm(update).max(1), 1e-9))[:,None,None]
            x += update
            x = fixed + np.cumsum(unit(vectors(x))*length[:,:,None], axis=1)
            if norm(update).max() < .00005:
                break
        desired[:, [4+side,7+side]] = x
    return recompute_skates(posed(packet, J, R, desired))


def _arm_fit_fade(ids, first, last, count):
    """Anchor to neighbouring poses only where the requested span has neighbours."""
    pad = np.maximum(first - ids, ids - last)
    fade = np.clip((8 - pad) / 8, 0, 1)
    if first > 0:
        fade[:2] = 0.0
    if last < count - 1:
        fade[-2:] = 0.0
    return fade


def fit_observed_arm(
    packet,
    cam,
    first,
    last,
    observed,
    confidence,
    prior_projection,
    side,
    overrides=None,
    pixel_scale=11.0,
    trusted=False,
    world_targets=None,
):
    """Refine collar-to-wrist direction in a reviewed interval, retaining rigid lengths.

    Observations are the two shoulders, elbows and wrists interleaved by side.
    An override assigns a source pixel or withholds a dubious detector association
    for this *local adjustment* only. The baseline retains all original inputs.
    Camera samples are centred on each exposure. Retain the measured difference
    between the base's rolling-shutter and midpoint projections in the local fit,
    then check the final packet with the full row-dependent model.
    """
    from .programme_motion_overlay import optical
    from scipy.sparse.linalg import spsolve

    if side not in (0, 1) or not 0 <= first < last < len(packet["pts"]):
        raise ValueError("Invalid arm interval")
    lo = max(0, first - 8)
    hi = min(len(packet["pts"]), last + 9)
    ids = np.arange(lo, hi)
    n = len(ids)
    if n < 6:
        raise ValueError("Insufficient context")
    z = _packet_span(packet, slice(lo, hi))
    J, R = joint_state(z)
    chain = np.array([13, 16, 18, 20]) + side
    parent = chain[:-1]
    child = chain[1:]
    A = J[:, chain].copy()
    B = A[:, 1:].copy()
    fixed = A[:, :1]
    x = B.copy()
    length = norm(np.diff(A, axis=1))

    def project(x):
        return optical(x, cam, ids, cam["scale"])

    target = observed[ids, side::2].copy().astype(float)
    conf = confidence[ids, side::2].copy().astype(float)
    delta = prior_projection[ids][:, child] - project(x)
    errors = norm(prior_projection[ids][:, child] - target)
    score = np.clip((conf - 0.45) / 0.37, 0.0, 1.0)
    finite = np.isfinite(errors) & np.isfinite(conf)
    score[~finite] = 0
    target[~finite] = 0
    if not trusted:
        score *= np.clip((100 - errors) / 45, 0.0, 1.0)
        score[~finite] = 0
    score[(ids < first) | (ids > last)] *= 0.18
    for frame, over in (overrides or {}).items():
        i = int(frame) - lo
        if not 0 <= i < n:
            raise ValueError("Anchor outside the padded window")
        for k, v in over.items():
            j = int(k)
            if v is None:
                score[i, j] = 0
            else:
                target[i, j] = v
                score[i, j] = 2.25
    if not score.any() and world_targets is None:
        return packet
    target -= delta
    # Pin interior joins. Pinning the actual start/end of a programme instead
    # forces a snap back to the uncorrected gesture in the first/last two frames.
    fade = _arm_fit_fade(ids, first, last, len(packet["pts"]))
    change_prior = np.array([0.032, 0.115, 0.155] if trusted else [0.018, 0.063, 0.082])
    prior = (np.maximum(fade[:, None] ** 2, 0.002) * change_prior) ** -1
    size = n * 9
    indices = np.arange(size).reshape(n, 3, 3)

    def mat(coeff, idx):
        return sparse.csr_matrix(
            (coeff.ravel(), idx.ravel(), np.arange(0, coeff.size + 1, coeff.shape[-1])),
            shape=(coeff.size // coeff.shape[-1], size),
        )

    D2 = kron(
        diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)), identity(9)
    )
    D1 = kron(diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)), identity(9))
    P = diags(np.repeat(prior.ravel(), 3) ** 2)
    # Limit changes in depth along the viewing ray, which pixels alone cannot fix.
    ray = unit(B - cam["centre"][ids, None] * cam["scale"])
    depth = mat(ray * (0.67 * prior[:, :, None]), indices)
    M = P + depth.T @ depth + (D2.T @ D2) / 0.027**2 + (D1.T @ D1) / 0.060**2
    base = B.ravel()
    b = M @ base
    M = M + D2.T @ D2 / 0.048**2
    if world_targets is not None:
        goals, weights = world_targets
        w = np.zeros((n, 3))
        w[:, 2] = weights[ids]
        H = diags(np.repeat(w.ravel(), 3) ** 2)
        G = B.copy()
        G[:, 2] = goals[ids]
        M = M + H
        b = b + H @ G.ravel()
    # Linearize projection and lengths. Retract each update onto the exact chain.
    for step in range(21):
        xy = project(x)
        jac = np.stack([(project(x + e) - xy) / 1.0e-5 for e in np.eye(3) * 1.0e-5], -1)
        sigma = pixel_scale * np.array([1.6, 1.15, 1.0])
        weight = score / sigma
        err = norm(xy - target)
        weight *= np.where(score > 1.5, 1.0, (1 + (err / (110 if trusted else 48)) ** 2) ** -0.25)
        W = mat(jac * weight[:, :, None, None], np.broadcast_to(indices[:, :, None, :], jac.shape))
        y = ((target - xy) * weight[:, :, None]).ravel()
        direction = unit(x - np.concatenate((fixed, x[:, :2]), axis=1))
        back = direction.copy()
        back[:, 0] = 0.0
        H = mat(direction, indices) - mat(back, np.maximum(0, indices - 3))
        mu = 1.0 / (0.022 if step < 3 else 0.045) ** 2
        lhs = M + W.T @ W + H.T @ H / (0.002 if step < 5 else 0.0007) ** 2 + identity(size) * mu
        update = spsolve(lhs.tocsc(), b - M @ x.ravel() + W.T @ y).reshape(n, 3, 3)
        update *= min(0.84, 0.053 / max(float(norm(update).max()), 1.0e-10))
        x += update
        vec = unit(x - np.concatenate((fixed, x[:, :2]), axis=1))
        x = fixed + np.cumsum(vec * length[:, :, None], axis=1)
        if norm(update).max() < 1.0e-5:
            break
    x[fade == 0] = B[fade == 0]
    world = R.copy()
    for k, (p, c) in enumerate(zip(parent, child)):
        direction = x[:, k] - (x[:, k - 1] if k else fixed[:, 0])
        world[:, p] = align(J[:, c] - J[:, p], direction) @ R[:, p]
    q = packet["local_quaternion"].copy()
    for c in chain:
        p = int(z["parents"][c])
        qq = make_quat(world[:, p].transpose(0, 2, 1) @ world[:, c])
        qq[dot(qq, q[ids, c]) < 0] *= -1
        q[ids[fade > 0], c] = qq[fade > 0]
    return with_local_quaternions(packet, q)


def glb(w, m):
    f = (w / m["replay"]["path"]).resolve()
    if f.parent != w.resolve() or hashlib.sha256(f.read_bytes()).hexdigest() != m["replay"]["sha256"]:
        raise ValueError("Web replay hash or path mismatch")
    d = f.read_bytes()
    l = struct.unpack_from("<I", d, 12)[0]
    g = json.loads(d[20 : 20 + l])
    binary = memoryview(d)[28 + l :]

    def acc(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        if v.get("byteStride") or "sparse" in a:
            raise ValueError("Expected dense, tightly packed replay buffers")
        nr = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.frombuffer(
            binary,
            dtype={5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]],
            count=nr * a["count"],
            offset=v.get("byteOffset", 0) + a.get("byteOffset", 0),
        ).reshape(-1, nr)

    tr = {}
    for anim in g["animations"]:
        for c in anim["channels"]:
            key = g["nodes"][c["target"]["node"]]["name"], c["target"]["path"]
            sampler = anim["samplers"][c["sampler"]]
            time = acc(sampler["input"])[:, 0]
            clock = m["clock"]
            num, den = clock["time_base"]
            expected = np.arange(clock["frames"]) * clock["step_pts"] * num / den
            if (
                key in tr
                or sampler.get("interpolation") != "STEP"
                or len(time) != len(expected)
                or not np.allclose(time, expected.astype("f4"), rtol=0, atol=0.00002)
            ):
                raise ValueError("Web keys must follow the complete exposure clock")
            track = acc(sampler["output"])
            if len(track) != len(expected) or not np.isfinite(track).all():
                raise ValueError("Incomplete or non-finite web pose")
            tr[key] = track
    return g, acc, tr


def web_extract(w, m):
    g, acc, tr = glb(w, m)
    result = []
    for f in (0, 1):
        V = []
        F = []
        expected = {name + str(f) for name in ("boot_upper_", "boot_sole_", "blade_mesh_")}
        skate = next(n for n in g["nodes"] if n["name"] == ("left_skate", "right_skate")[f])
        for i, node in enumerate(g["nodes"]):
            if node["name"] in expected:
                primitives = g["meshes"][node["mesh"]]["primitives"]
                if (
                    len(primitives) != 1
                    or i not in skate["children"]
                    or any(k in node for k in ("matrix", "translation", "rotation", "scale"))
                    or any(k[0] == node["name"] for k in tr)
                ):
                    raise ValueError("Unexpected footwear mesh transform or primitive count")
                data = primitives[0]
                F.append(acc(data["indices"]).astype(int).reshape(-1, 3) + sum(len(v) for v in V))
                V.append(acc(data["attributes"]["POSITION"]).astype(float))
        node = skate
        if (
            len(V) != 3
            or len({g["nodes"][i]["name"] for i in skate["children"]} & expected) != 3
            or "matrix" in node
            or "scale" in node
            or g["nodes"].index(node) not in g["nodes"][8 + f]["children"]
            or (node["name"], "rotation") in tr
            or (node["name"], "translation") in tr
        ):
            raise ValueError("Expected rigidly ankle-mounted skates")
        result.append(
            (
                np.vstack(V) @ Rotation.from_quat(node["rotation"]).as_matrix().T
                + np.array(node["translation"]),
                np.vstack(F),
            )
        )
    return tr, result


def web_iter(w, m, subs):
    tr, mesh = web_extract(w, m)
    names = m["joints"]
    parents = m["parents"]
    g, acc, tr = glb(w, m)
    nodes = g["nodes"][1:23]
    tracks = {(name, "rotation") for name in names} | {(names[0], "translation")}
    if (
        names != [node["name"] for node in nodes]
        or set(tr) != tracks
        or len(parents) != len(nodes)
        or any(i + 1 not in nodes[parents[i]].get("children", []) for i in range(1, len(nodes)))
        or any("scale" in node or "matrix" in node for node in nodes)
    ):
        raise ValueError("Unexpected skeletal hierarchy or animated channels")
    offsets = np.array([n.get("translation", [0, 0, 0]) for n in nodes])
    for s in range(0, (m["clock"]["frames"] - 1) * subs + 1, 3000):
        ix = np.arange(s, min(s + 3000, (m["clock"]["frames"] - 1) * subs + 1)) / subs
        yield ix, web_positions(tr, mesh, names, parents, offsets, ix)


def web_positions(tr, mesh, names, parents, offsets, ix):
    i = ix.astype(int)
    f = (ix - i)[:, None]

    def mix(a, q=False):
        j = np.minimum(i + 1, len(a) - 1)
        x, y = a[i].astype(float), a[j].astype(float)
        if not q:
            return x + (y - x) * f
        y *= np.where(dot(x, y)[:, None] < 0, -1, 1)
        a = np.maximum(np.arccos(np.clip(dot(unit(x), unit(y)), -1.0, 1.0))[:, None], 1.0e-7)
        return Rotation.from_quat((x * np.sin(a * (1 - f)) + y * np.sin(a * f)) / np.sin(a)).as_matrix()

    J = np.empty((len(ix), 22, 3))
    R = np.empty((len(ix), 22, 3, 3))
    for ii, key in enumerate(names):
        rr = mix(tr[key, "rotation"], True)
        if ii == 0:
            J[:, 0] = mix(tr[key, "translation"])
            R[:, 0] = rr
        else:
            parent = parents[ii]
            R[:, ii] = R[:, parent] @ rr
            J[:, ii] = J[:, parent] + R[:, parent] @ offsets[ii]

    return J, J[:, [7, 8]], R[:, [7, 8]], mesh


def native_iter(z, subs):
    motion = ProgrammeMotion(z)
    n = len(motion.times)
    for s in range(0, (n - 1) * subs + 1, 1800):
        ix = np.arange(s, min(s + 1800, (n - 1) * subs + 1)) / subs
        st = motion(np.interp(ix, np.arange(n), motion.times))
        J = st["joints"][:, :22]
        yield ix, (J, J[:, [7, 8]], st["rotations"][:, [7, 8]], mesh_samples(z, ix))


def checks(iterator, sub):
    """Check all phases, keeping the last sample across chunks for bone sweeps."""
    bad = defaultdict(list)
    low = 1.0
    prev = None
    ic = 0
    for ix, (J, P0, R0, mesh) in iterator:
        if not all(np.isfinite(arr).all() for arr in (ix, J, P0, R0)):
            raise ValueError("Non-finite pose in clearance sweep")
        jj = np.concatenate([prev, J]) if prev is not None else J
        start = ix[0] * sub - int(prev is not None)
        prev = J[-1:]
        for p, ii in crossing_intervals(jj, 1, 0.00015).items():
            bad[str(p)] += ((ii + round(start)) / sub).tolist()

        ic += len(ix)
        for i, (V, F) in enumerate(mesh):
            minz = (V @ R0[:, i, 2, :, None]).min(1)[:, 0] + P0[:, i, 2]
            if not np.isfinite(minz).all() or not np.isfinite(V).all():
                raise ValueError("Non-finite footwear in clearance sweep")
            low = min(low, float(minz.min()))
            if (minz < -0.003).any():
                bad["ice" + str(i)].extend(ix[minz < -0.003].tolist())
        for p, ii in hardware_hits(J, P0, R0, mesh).items():
            bad[str(p)] += ix[ii].tolist()
        hits = footwear_hits(P0, R0, mesh)
        if hits:
            bad["both"] += ix[hits].tolist()
    return dict(n=ic, low=low, hits=bad)


# At 50 Hz a 1 ms sweep missed a fast shin/runner intersection.
# Keep the default release sweep at 0.1 ms for a 20 ms exposure interval.
RELEASE_SUBDIVISIONS = 200


def _sweep_segment(args):
    """Keep the Hermite neighbours at both ends of a disjoint interval range."""
    z, start, end, offset, subdivisions, viewer = args
    motion = ProgrammeMotion(z)
    def snapshots():
        for k in range(start, end, 1200):
            ix = np.arange(k, min(k + 1200, end)) / subdivisions - offset
            if viewer:
                J, R = interpolated_pose(z, ix)
            else:
                st = motion(np.interp(ix, np.arange(len(motion.times)), motion.times))
                J, R = st["joints"][:, :22], st["rotations"][:, [7, 8]]
            yield ix + offset, (J, J[:, [7, 8]], R, mesh_samples(z, ix))
    return checks(snapshots(), subdivisions)


def parallel_sweep(packet, subdivisions, pool, *, viewer=False, stride=12000):
    """Exact same geometry and sample clock as checks, with shared boundary samples."""
    if subdivisions < 1 or stride < 1:
        raise ValueError("Invalid sampling step")
    n = len(packet["pts"])
    total = (n - 1) * subdivisions
    if any(k in packet for k in ("mass_height_pts", "mass_plane_position_m", "contact_curve_pts", "fixed_pose_from_pts",
                                  "pelvis_midpoint_offset_m", "pelvis_quarter_offset_m", "quality_face_cut_pts")):
        raise ValueError("Windowed sweep requires a native pose packet without subframe offsets")
    def jobs():
        for k in range(0, total, stride):
            end = min(total, k + stride)
            a, b = max(0, k // subdivisions - 2), min(n, end // subdivisions + 4)
            yield _compact_span(packet, a, b), k, end + 1, a, subdivisions, viewer
    hits = defaultdict(list)
    count, lowest = 1, np.inf
    for result in pool.imap_unordered(_sweep_segment, jobs()):
        count += result["n"] - 1
        lowest = min(lowest, result["low"])
        for key, u in result["hits"].items():
            hits[key].extend(u)
    if count != total + 1:
        raise RuntimeError("Incomplete sweep")
    return dict(n=count, low=lowest, hits={k: sorted(set(ids)) for k, ids in hits.items() if ids})


def _compact_span(packet, start, stop):
    # Never send the entire parent spline or masks to every worker.
    keys = ("pts", "time_base", "local_quaternion", "pelvis_world_m", "rest", "parents",
            "mount_local_m", "mass_ids", "mass_offsets", "mass_fraction", "mass_inertia",
            "relative_mass_per_skate", "skate_mesh_local_m", "skate_mesh_faces", "skate_mesh_parts",
            "skate_upper_basis_local_m", "skate_upper_coefficients", "blade_pts_local_m",
            "blade_endpoints_world_m", "pelvis_velocity_offset_m")
    per_frame = {"pts", "local_quaternion", "pelvis_world_m", "skate_upper_coefficients",
                 "blade_endpoints_world_m", "pelvis_velocity_offset_m"}
    return {k: packet[k][start:stop].copy() if k in per_frame else packet[k]
            for k in keys if k in packet}


def _separate_span(job):
    start, packet, view, seed, flight, iterations, fine = job
    J, R = joint_state(packet)
    original = J
    dt = np.diff(ProgrammeMotion(packet).times)
    hulls = _hulls(packet, None)
    n = len(J)
    spans = np.concatenate(list(seed.values()) + [flight])
    focus = np.unique(np.clip(spans[:, None] + np.arange(-6, 8), 0, n - 1))
    for step in range(iterations):
        order = []
        if step < iterations - 2 and len(flight):
            # Establish a consistent order in pelvis coordinates during
            # the reviewed crossed-leg air phase, not at takeoff/landing.
            forward = R[flight, 0, :, 2]
            for l, r, gap in ((4, 5, .054), (7, 8, .079)):
                along = unit(forward + (.16 if l == 4 else 0.) * R[flight, 0, :, 0])
                need = gap - dot(J[flight, l] - J[flight, r], along)
                order.extend((k, [(l, 1.), (r, -1.)], v, g)
                             for k, v, g in zip(flight, along, need) if g > -.045)
        early = step < (2 if fine else 4)
        if not early and len(focus):
            sub = (6 if fine else 3) if step >= iterations - 3 else 2
            order.extend(protect(packet, focus, hulls, sub=sub))
            if step >= iterations - 3:
                order.extend(protect(packet, focus, hulls, sub=sub, viewer=True))
        packet = _solve(J, R, packet, seed if early else {}, hulls, original,
                        _limit_spikes(J, dt), view, barriers=order, focus=focus)
        J, R = joint_state(packet)
    return start, packet["local_quaternion"], float(norm(J-original).max())


def resolve_spans(packet, view, seeds, pool, *, crossed=(), passes=11, fine=False):
    """Repair disjoint interaction episodes using the calibrated camera axes.

    seeds maps bone/gear pairs to native frame indices. crossed contains
    reviewed crossed-leg intervals in integer source timestamps.
    """
    if len(view) != len(packet["pts"]) or not np.isfinite(view).all():
        raise ValueError("A camera orientation is required at each exposure")
    pts = packet["pts"]
    flight = np.zeros(len(pts), bool)
    for lo, hi in crossed:
        if lo not in pts or hi not in pts or hi < lo:
            raise ValueError("Crossed-leg range not on the source clock")
        flight |= (pts >= lo) & (pts <= hi)
    base = np.flatnonzero(flight)
    dt = np.diff(pts) * np.divide(*packet["time_base"])
    spikes = [s[0] for s in _limit_spikes(joint_state(packet)[0], dt)]
    active = np.unique(np.concatenate([base, np.array(spikes, dtype=int), *seeds.values()]))
    def jobs():
        for group in groups(active, gap=34):
            lo, hi = max(0, group[0]-17), min(len(pts), group[-1]+18)
            pick = lambda ids: ids[(ids >= lo) & (ids < hi)] - lo
            subset = {p: pick(v) for p, v in seeds.items() if len(pick(v))}
            yield lo, _compact_span(packet, lo, hi), view[lo:hi], subset, pick(base), passes, fine
    q = packet["local_quaternion"].copy()
    audit = []
    for start, local, maximum in pool.imap_unordered(_separate_span, jobs()):
        q[start:start+len(local)] = local
        audit.append((int(start), len(local), maximum))
    return recompute_skates(with_local_quaternions(packet, q)), sorted(audit)


def verify_clearance(motion, manifest=None, subdivisions=RELEASE_SUBDIVISIONS, *, pool=None, viewer=False):
    """Verify registered motion and optionally a coupled web replay.

    Motion times are given by integer PTS and the packet time base. Each
    interval is subdivided equally, including its first endpoint only.
    The GLB player steps through exposures. The separate web sweep stresses
    linear translation plus quaternion SLERP between adjacent keys.
    """
    if subdivisions < 1:
        raise ValueError("Invalid subdivision count")
    with np.load(motion, allow_pickle=False) as data:
        packet = dict(data)
    pts = packet["pts"]
    tb = packet["time_base"]
    if tb.shape != (2,) or not np.issubdtype(tb.dtype, np.integer) or (tb <= 0).any():
        raise ValueError("Expected a positive rational time base")
    if not np.issubdtype(pts.dtype, np.integer) or len(pts) < 2 or np.any(pts[1:] <= pts[:-1]):
        raise ValueError("Expected an increasing integer exposure clock")
    digest = hashlib.sha256(Path(motion).read_bytes()).hexdigest()
    J, R = joint_state(packet)
    np.testing.assert_allclose(J[:, [7, 8]], packet["skate_world_origin_m"], atol=4e-6, rtol=0)
    np.testing.assert_allclose(R[:, [7, 8]], packet["skate_world_rotation"], atol=4e-6, rtol=0)
    np.testing.assert_allclose(
        recompute_skates(packet)["blade_endpoints_world_m"],
        packet["blade_endpoints_world_m"],
        atol=5e-6,
        rtol=0,
    )
    result = dict(
        parameter_sha256=digest,
        frames=len(pts),
        subdivisions=subdivisions,
        maximum_sampling_step_s=float(np.diff(pts).max() * tb[0] / tb[1] / subdivisions),
        max_wrist_step_m=float(norm(np.diff(J[:, 20:22], axis=0)).max()),
    )
    if pool is None:
        if viewer:
            raise ValueError("Use a worker pool for the additional SLERP sweep")
        result["native"] = checks(native_iter(packet, subdivisions), subdivisions)
    else:
        result["native"] = parallel_sweep(packet, subdivisions, pool)
        if viewer:
            result["slerp"] = parallel_sweep(packet, subdivisions, pool, viewer=True)
    if manifest:
        path = Path(manifest)
        m = json.loads(path.read_text(encoding="utf8"))
        clock = m["clock"]
        if (
            m["parameter_sha256"] != digest
            or clock["time_base"] != tb.tolist()
            or clock["frames"] != len(pts)
            or clock["last_pts"] != pts[-1]
            or not np.array_equal(clock["first_pts"] + clock["step_pts"] * np.arange(len(pts)), pts)
        ):
            raise ValueError("Mismatched native and web registrations")
        result["web"] = checks(web_iter(path.parent, m, subdivisions), subdivisions)
        result["replay_sha256"] = m["replay"]["sha256"]
    result["passed"] = all(
        not result[key]["hits"] and result[key]["n"] == (len(pts) - 1) * subdivisions + 1
        for key in ("native", "web", "slerp")
        if key in result
    )
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel source-clock windows for rigid native packets")
    parser.add_argument("--also-slerp", action="store_true",
                        help="Also check linear translation and spherical pose interpolation")
    parser.add_argument(
        "--subdivisions",
        type=int,
        default=RELEASE_SUBDIVISIONS,
        help="Equal subdivisions of each native PTS interval (default %(default)s)",
    )
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.workers < 1:
        parser.error("workers must be positive")
    if opts.workers > 1 or opts.also_slerp:
        from multiprocessing import get_context
        with get_context("spawn").Pool(opts.workers) as pool:
            report = verify_clearance(opts.motion, opts.manifest, opts.subdivisions,
                                      pool=pool, viewer=opts.also_slerp)
    else:
        report = verify_clearance(opts.motion, opts.manifest, opts.subdivisions)
    text = json.dumps(report, indent=2, allow_nan=False)
    if opts.output:
        opts.output.write_text(text + "\n", encoding="utf8")
    else:
        print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
