"""Full-take exposure refinement. Scene, source and action bindings live with the programme."""

import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from rinkspace.storage import AssetStore
from . import exposure_body_fit as ef, programme_filmed_boot_fit as pf
from .rebuild_prepare import load, digest


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def norm(v):
    return np.linalg.norm(v, axis=-1)


def reviewed_pose_seed(track, packet, segments):
    """Restart ambiguous turns from inspected motion without editing any image evidence.

    Each row gives the original frame and integer PTS followed by either an
    unwrapped camera-relative yaw and a local tilt vector or a joint rotation
    vector (degrees). Interpolate on unique movement times, preserving the
    old samples on either side. These are *initial conditions*. Only optional
    heading cues are returned as soft constraints for the subsequent solve.
    """
    from .programme_world_motion import evaluate_fk, make_quat, quat_matrices, align_quaternion_signs
    from .programme_held_pose import blend_rotation
    from .programme_skate_assembly import refresh_shin_flex

    ax = track.motion_axis()
    np.testing.assert_array_equal(ax.time_ns, packet["motion_state_ns"])
    source = {(int(f), int(p)): i for i, (f, p) in enumerate(zip(track.frame, track.pts))}
    t = ax.seconds
    q = packet["local_quaternion"].copy()
    p = packet["pelvis_world_m"].copy()
    result = dict(packet)
    rates = packet.get("stance_local_rate_rad_s")
    if rates is not None:
        result["stance_local_rate_rad_s"] = rates.copy()
    marks = []
    up = Rotation.from_euler("x", np.pi / 2).as_matrix()

    def decode(rows, width):
        if not rows or any(len(r) != width + 2 for r in rows):
            raise ValueError("Expected timing and joint values for each reviewed pose")
        refs = np.array([source[f, pt] for f, pt, *_ in rows])
        ids = ax.row_to_state[refs]
        v = np.array([r[2:] for r in rows], float)
        if np.any(np.diff(ids) <= 0) or not np.isfinite(v).all():
            raise ValueError("Review samples must be finite and ordered on the movement axis")
        return refs, ids, v

    for segment in segments:
        lo, hi = segment["pts_range"]
        primary = ef.primary(track)
        i = np.flatnonzero((track.pts[primary] >= lo) & (track.pts[primary] <= hi))
        if len(i) < 3 or np.any(np.diff(i) != 1):
            raise ValueError("A pose restart must span contiguous movement states")
        blend = float(segment.get("fade_s", 0.16))
        if blend <= 0:
            raise ValueError("Positive transition time required")
        weight = np.clip(np.minimum(t[i] - t[i[0]], t[i[-1]] - t[i]) / blend, 0.0, 1.0)
        weight = 0.5 - 0.5 * np.cos(weight * np.pi)
        local = quat_matrices(q[i])
        if segment.get("headings"):
            refs, ids, v = decode(segment["headings"], 4)
            cam = track.c[refs, :2] - p[ids, :2]
            yaw = np.unwrap(np.arctan2(cam[:, 1], cam[:, 0])) + np.pi / 2 + np.deg2rad(v[:, 0])
            if np.any(np.abs(np.diff(yaw)) >= np.pi * np.diff(ids)):
                raise ValueError("Unresolvable revolution on the movement clock")
            phi = np.interp(t[i], t[ids], yaw)
            tilt = np.stack([np.interp(t[i], t[ids], d) for d in v[:, 1:].T], axis=1)
            target = (
                Rotation.from_euler("z", phi[:, None]).as_matrix()
                @ up
                @ Rotation.from_rotvec(tilt, degrees=True).as_matrix()
            )
            local[:, 0] = blend_rotation(local[:, 0], target, weight[:, None])
            for r, idx, theta in zip(refs, ids, yaw):
                if idx < i[0] or idx > i[-1]:
                    raise ValueError("Heading outside restart")
                if segment.get("heading_weight", 0.0) > 0:
                    marks.append(
                        dict(
                            state=int(idx),
                            frame=int(track.frame[r]),
                            pts=int(track.pts[r]),
                            theta_rad=float(theta),
                            weight=float(segment["heading_weight"]),
                        )
                    )
        for key, rows in segment.get("joints", {}).items():
            bone = int(key)
            if not 0 < bone < local.shape[1]:
                raise ValueError("Unexpected local joint")
            _, ids, v = decode(rows, 3)
            if ids[0] < i[0] or ids[-1] > i[-1]:
                raise ValueError("Joint outside restart")
            rot = Rotation.from_rotvec(v, degrees=True)
            if len(v) == 1:
                target = rot.as_matrix()[0]
            else:
                target = Slerp(t[ids], rot)(np.clip(t[i], t[ids[0]], t[ids[-1]])).as_matrix()
            local[:, bone] = blend_rotation(local[:, bone], target, weight[:, None])
        if segment.get("stance"):
            # Translate the pelvis with the stance ankle. Preserve the
            # observed travel; contact and any change of edge are refit.
            old, *_ = evaluate_fk(p[i], quat_matrices(q[i]), packet, packet["mount_local_m"])
            new, *_ = evaluate_fk(p[i], local, packet, packet["mount_local_m"])
            for side, a, b in segment["stance"]:
                joint = 7 + "LR".index(side)
                keep = (track.pts[primary[i]] >= a) & (track.pts[primary[i]] <= b)
                p[i[keep]] += (old[keep, joint] - new[keep, joint]).clip(-0.28, 0.28)
        q[i[1:-1]] = make_quat(local[1:-1])
        if rates is not None:
            result["stance_local_rate_rad_s"][i[1:-1]] *= 1.0 - weight[1:-1, None, None]
    result.update(local_quaternion=align_quaternion_signs(q), pelvis_world_m=p)
    return refresh_shin_flex(result), marks


def flight_turn_seed(track, packet, events, reviews):
    """Initialise a reviewed jump from its own front, side and back views.

    Only the photographed approach to the crossed position is blended. Pelvis
    angles are measured relative to the camera on each exposure, so a pan is
    separate from the skater's turn. The approximate anatomical pose is a
    starting point for the pixel and momentum solve, never a locked template.
    """
    from .programme_world_motion import evaluate_fk, make_quat, quat_matrices, align_quaternion_signs
    from .programme_held_pose import blend_rotation
    from .programme_skate_assembly import refresh_shin_flex
    from .exposure_action_refiner import gathered_arm_pose, support_frame

    ax = track.motion_axis()
    s = ef.primary(track)
    np.testing.assert_array_equal(ax.time_ns, packet["motion_state_ns"])
    np.testing.assert_array_equal(events["motion_ms"] * 1000000, ax.time_ns)
    q = packet["local_quaternion"].copy()
    p = packet["pelvis_world_m"].copy()
    support = packet["fitted_support"].copy()
    air = packet["air"].copy()
    kind = packet["event_kind"].copy()
    rates = packet.get("stance_local_rate_rad_s")
    if rates is not None:
        rates = rates.copy()
    changes = set()
    bones = np.array([1, 2, 4, 5, 7, 8, 10, 11])
    upper = np.array([13, 14, 16, 17, 18, 19, 20, 21])
    arms, _ = gathered_arm_pose(packet["rest"])
    marks = []
    for spec in reviews:
        a, b = support_frame(track, {"pts_range": spec["phase_pts"]})
        l, h = support_frame(track, spec)
        if not a < l <= h < b:
            raise ValueError("Crossed-foot interval lies outside the observed turn")
        i = np.arange(a, b + 1)
        if changes.intersection(i):
            raise ValueError("Flight intervals intersect")
        changes.update(i)
        np.testing.assert_array_equal(track.frame[s[i]], spec["frame"])
        np.testing.assert_array_equal(track.pts[s[i]], spec["pts"])
        raw = np.asarray(spec["facing_deg"], float)
        if raw.shape != i.shape or not np.isfinite(raw).all() or np.max(np.abs(np.diff(raw))) >= 180:
            raise ValueError("Expected consecutive unwrapped bearings on the motion clock")
        local = quat_matrices(q[i])
        t = ax.seconds
        weight = np.interp(t[i], t[[a, l, h, b]], [0.0, 1.0, 1.0, 0.0])
        cam = track.c[s[i], :2] - p[i, :2]
        phi = np.arctan2(cam[:, 1], cam[:, 0]) + np.pi / 2 + np.deg2rad(raw)
        for ix, angle in zip(i, phi):
            marks.append(
                dict(
                    state=int(ix),
                    frame=int(track.frame[s[ix]]),
                    pts=int(track.pts[s[ix]]),
                    theta_rad=float(angle),
                    weight=spec.get("heading_weight", 6.0),
                )
            )
        # SMPL-X uses +X toward the skater's left and +Z toward the toes.
        # An inward sweep of the free knee initiates the crossing. Both
        # boots retain their subject-specific mounts, lengths and ankle origins.
        leg = np.array(
            [
                [-0.32, -0.05, -0.158],
                [-0.045, 0.055, 0.123],
                [0.155, 0.0, 0.0],
                [0.145, 0.0, 0.0],
                [0.61, 0.0, 0.0],
                [0.57, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        )
        if spec["front"] == "R":
            leg = leg.reshape(-1, 2, 3)[:, ::-1].reshape(-1, 3) * [1.0, -1.0, -1.0]
        elif spec["front"] != "L":
            raise ValueError("Unknown front ankle")
        travel = np.interp(t[i], t[[l, h]], [0.0, 1.0])
        for channels, target in [
            (bones, Rotation.from_rotvec(leg).as_matrix()),
            (upper, arms if spec.get("arms") else None),
        ]:
            if target is None:
                continue
            # The endpoints retain the contact leg and the reaching arms.
            entry = np.broadcast_to(local[0, channels], (len(i), len(channels), 3, 3))
            origin = blend_rotation(entry, local[-1, channels], travel[:, None, None])
            local[:, channels] = blend_rotation(origin, target, weight[:, None, None])
        # Do not transport a bad upper-body twist into a different revolution.
        spine = np.array([3, 6, 9, 12, 15])
        local[:, spine] = blend_rotation(local[:, spine], np.eye(3), 0.83 * weight[:, None, None])
        start = local[:, 0]
        old = np.arctan2(start[:, 1, 0], start[:, 0, 0])
        upright = Rotation.from_euler("x", np.pi / 2).as_matrix()
        base = Rotation.from_euler("z", -old).as_matrix() @ start
        root = Rotation.from_euler("z", phi[:, None]).as_matrix() @ blend_rotation(
            base, upright, 0.65 * weight[:, None]
        )
        fade = np.minimum(np.arange(len(i)), np.arange(len(i))[::-1]).clip(0, 1)
        local[:, 0] = blend_rotation(start, root, fade[:, None])
        q[i] = make_quat(local)
        if rates is not None:
            rates[i[1:-1]] = 0.0
        air[i] = events["air"][i]
        kind[i] = events["kind"][i]
        support[i] = np.stack([events[k][i] for k in ("left", "right")], axis=1)
        # Fit an independent centre-of-mass parabola to the visible flight.
        # Preserve its entry and exit. The objective will refine the trajectory.
        _, _, _, cm = evaluate_fk(np.zeros_like(p[i]), local, packet, packet["mount_local_m"])
        dt = t[i] - t[i].mean()
        A = np.stack([np.ones(len(i)), dt], axis=1)
        off = cm + 0.5 * 9.80665 * dt[:, None] ** 2 * np.array([0.0, 0.0, 1.0])
        use = air[i].astype(bool)
        if use.sum() >= 3:
            pos = A @ np.linalg.lstsq(A[use], (p[i] + off)[use], rcond=None)[0] - off
            p[i] += (pos - p[i]).clip(-0.10, 0.10) * use[:, None]
    result = dict(
        packet,
        local_quaternion=align_quaternion_signs(q),
        pelvis_world_m=p,
        air=air,
        event_kind=kind,
        fitted_support=support,
    )
    if rates is not None:
        result["stance_local_rate_rad_s"] = rates
    return refresh_shin_flex(result), marks


def boot_associations(track, packet, score, source, windows, manual=()):
    """Infer the owner of an entire search from the two moving boots.

    Use the *same stations*, including the mounting transform, for either
    hypothesis. Never discard a weak or failed measurement, split a strip
    between two feet, or decide ambiguous overlap from the silhouette.
    Manual edits list specific original owners in named observations.
    """
    ax = track.motion_axis()
    np.testing.assert_array_equal(ax.time_ns, packet["motion_state_ns"])
    np.testing.assert_array_equal(track.pts, score["layer_pts"])
    np.testing.assert_array_equal(track.shot, score["layer_shot"])
    source = Path(source)
    web = load(source / "web.npz")
    if str(web["assembly_sha256"]) != str(packet["assembly_sha256"]):
        raise ValueError("Inconsistent mounted steel")
    scan = load(source / "search.npz")
    screen = load(source / "screen.npz")
    recs = list(pf.material_records(scan, screen, np.ones(len(scan["row"]), bool)))
    geom = json.loads(str(packet["assembly_registration_json"]))
    material = pf.filmed_material(pf.filmed_parameters(geom), packet["skate_dimensions_m"][2])
    changes = list(manual)
    for kind in ("profile", "material"):
        if kind == "profile":
            r, foot, points = web["row"], web["foot"].astype(int), web["position"]
            uv, weight = web["uv"], web["weight"]
            np.testing.assert_array_equal(web["pts"], track.pts[r])
            np.testing.assert_array_equal(web["motion_ns"], ax.time_ns[ax.row_to_state[r]])
        elif recs:
            r, foot, records = pf.read_filmed_material(track, recs)
            uv, weight, points = records[:, :, :2], records[:, :, 2], material
        else:
            continue
        s = ax.row_to_state[r]
        scale = norm(score["prediction"][r, 5] - score["prediction"][r, 11])
        enabled = np.zeros(len(r), bool)
        for lo, hi in windows:
            enabled |= (track.frame[r] >= lo) & (track.frame[r] <= hi)

        def hypothesis(k):
            rot = score["rotation"][s, 7 + k] @ packet["shoe_mount_basis"][k]
            local = points - packet["shoe_anchor_local_m"][k, None]
            world = local @ rot.transpose(0, 2, 1) + score["joint"][s, 7 + k, None]
            return pf.optical_batch(track.c[r], world)

        def mean(d):
            return (np.where(weight > 0, d, 0.0) * weight).sum(1) / np.maximum(weight.sum(1), 1e-9)

        pred, other = hypothesis(foot), hypothesis(1 - foot)
        old, alt = mean(norm(pred - uv)), mean(norm(other - uv))
        sep = mean(norm(pred - other))
        gain = np.maximum(16.0, scale * 0.104)
        use = (
            enabled
            & (sep > gain * 1.5)
            & (alt + gain < old)
            & (alt < 0.62 * old)
            & (alt < np.maximum(33.0, scale * 0.37))
        )
        for i in np.flatnonzero(use):
            changes.append(
                dict(
                    source=kind,
                    frame=int(track.frame[r[i]]),
                    pts=int(track.pts[r[i]]),
                    raw="LR"[foot[i]],
                    foot="RL"[foot[i]],
                    origin="boot_projection",
                    old_px=round(float(old[i]), 3),
                    new_px=round(float(alt[i]), 3),
                )
            )
    return changes


def apply_boot_associations(track, rows, feet, kind, decisions):
    """Apply the logged side decisions simultaneously, before all other overrides."""
    if not decisions:
        return
    lut = {}
    for rec in decisions:
        if rec["source"] != kind:
            continue
        key = (rec["frame"], rec["pts"], "LR".index(rec["raw"]))
        if key in lut:
            raise ValueError("Duplicated material decision")
        lut[key] = "LR".index(rec["foot"])
    if not lut:
        return
    seen = set()
    for i, key in enumerate(zip(track.frame[rows], track.pts[rows], feet.copy())):
        if key in lut:
            seen.add(key)
            feet[i] = lut[key]
    if len(seen) != len(lut):
        raise ValueError(f"{kind} reading is missing or on a different clock")


def associate_turns(track, pose, score, order, windows):
    """Reconcile mirrored limb labels with the turning, articulated body.

    Retain all detector coordinates and confidence scores. Ownership is
    estimated separately for shoulders, elbows and wrists, since a hand
    can be on the opposite side of the body while the shoulders stay clear.
    A very small separation or a doubled ankle is not evidence for a swap.
    Only the reviewed windows are eligible. No temporal votes across a cut.
    """
    np.testing.assert_array_equal(pose["frame"], track.frame)
    np.testing.assert_array_equal(score["layer_pts"], track.pts)
    np.testing.assert_array_equal(score["layer_shot"], track.shot)
    result = order.copy()
    enabled = np.zeros(len(track.frame), bool)
    for lo, hi in windows:
        enabled |= (track.frame >= lo) & (track.frame <= hi)
    scale = np.maximum(100.0, np.max(pose["boxes"][:, 2:] - pose["boxes"][:, :2], axis=1))
    obs = pose["whole"]
    pred = score["prediction"]
    ok = (track.shot[1:] == track.shot[:-1]) & enabled[1:] & enabled[:-1]
    for j in (5, 7, 9, 11, 13, 15):
        measured = obs[:, j : j + 2, :2]
        q = pred[:, j : j + 2]
        reliable = np.nan_to_num(obs[:, j : j + 2, 2]).clip(0.0, 1.0) ** 1.4
        d = np.maximum(0.012 * scale, 3.0)[:, None]
        direct = norm(measured - q)
        reverse = norm(measured - q[:, ::-1])
        score_delta = np.where(
            np.isfinite(reverse + direct), np.arcsinh(direct / d) - np.arcsinh(reverse / d), 0.0
        )
        vote = (reliable * score_delta).sum(1)
        sep = np.minimum(norm(measured[:, 0] - measured[:, 1]), norm(q[:, 0] - q[:, 1]))
        can_swap = (
            (sep > 0.052 * scale)
            & (reliable.max(1) > 0.22)
            & (np.minimum(direct, reverse).min(1) < 0.094 * scale)
            & (order[:, j] != order[:, j + 1])
            & enabled
        )
        # The epoch of a one-frame crossover need not match that of the
        # shoulder. Neighbours break ties but never override strong evidence.
        prior = np.where(order[:, j] == j, -1.0, 1.0)
        support = (np.r_[0.0, ok * vote[:-1]] + np.r_[ok * vote[1:], 0.0]) * 0.10
        choose = can_swap & (np.abs(vote) > 0.33) & ((vote + support) * prior < -0.62)
        reverse = choose & (vote > 0.0)
        normal = choose & (vote < 0.0)
        result[reverse, j : j + 2] = [j + 1, j]
        result[normal, j : j + 2] = [j, j + 1]
        if j == 15:
            result[reverse, 17:23] = [20, 21, 22, 17, 18, 19]
            result[normal, 17:23] = np.arange(17, 23)
    return result


def track_legs(track, packet, pose, flip, events, config):
    """Viterbi on the two label orders, using uncut sensor motion and both detector passes."""
    s = ef.primary(track)
    t = track
    fs = t.frame[s]
    shape = pose["whole"][s, :23].astype(float)
    f = np.searchsorted(flip["frame"], fs)
    np.testing.assert_array_equal(flip["frame"][f], fs)
    aux = flip["whole"][f][:, flip["permutation23"]]
    n = len(fs)
    sl = np.array([[13, 15, 17, 18, 19], [14, 16, 20, 21, 22]])
    H = np.clip(np.max(pose["boxes"][s, 2:] - pose["boxes"][s, :2], axis=1), 150, 1700)
    raw = pose["raw"][s]
    q = np.nan_to_num(shape[:, sl, :2])
    flipxy = np.nan_to_num(aux[:, sl, :2])
    conf = np.nan_to_num(shape[:, sl, 2]).clip(0, 1)
    for l in range(2):
        miss = norm(q[:, 0, l] - q[:, 1, l]) < 0.048 * H
        clear = norm(flipxy[:, 0, l] - flipxy[:, 1, l]) > 0.092 * H
        ok = miss & clear & (aux[:, sl[:, l], 2].min(1) > 0.26)
        for k in range(2):
            ok2 = ok & (norm(q[:, 1 - k, l] - flipxy[:, 1 - k, l]) < 0.065 * H)
            q[ok2, k, l] = flipxy[ok2, k, l]
    ref = (q[:, 0] - q[:, 1]) / H[:, None, None]
    w = np.minimum(conf[1:].min(1), conf[:-1].min(1)) * np.array([1.45, 1.75, 0.32, 0.32, 0.52])

    def rho(x):
        return np.log1p((norm(x) / 0.085) ** 2)

    same = (rho(np.diff(ref, axis=0)) * w).sum(1)
    invert = (rho(ref[1:] + ref[:-1]) * w).sum(1)
    y = np.nan_to_num(raw[:, 13:17, :2]).reshape(n, 2, 2, 2)
    yr = (y[:, :, 0] - y[:, :, 1]) / H[:, None, None]
    yc = raw[:, 13:17, 2].reshape(n, 2, 2).min(2).clip(0, 1)
    margin = ((rho(yr + ref[:, :2]) - rho(yr - ref[:, :2])) * yc).sum(1)
    cost = np.zeros((n, 2))
    back = np.zeros((n, 2), int)
    cost[:, 1] = 1.25 + 0.23 * np.nan_to_num(margin).clip(-6, 6)
    air = events["air"].astype(bool)
    old = packet["key_association"][s, 15] != 15
    lock = (np.char.find(events["element"].astype(str), "Sp") >= 0) | air | old
    cost[lock, 1] += 1000.0
    for line in config.get("reviewed_order", []):
        use = (fs >= line["frame_range"][0]) & (fs <= line["frame_range"][1])
        cost[use, 1 - int(line["swap"])] += 2000.0
    for i in range(1, n):
        pair = 0.0 if t.shot[s[i]] != t.shot[s[i - 1]] else invert[i - 1] - same[i - 1] + 0.85
        prev = cost[i - 1, :, None] + pair * np.array([[0.0, 1.0], [1.0, 0.0]])
        cost[i] += prev.min(0)
        back[i] = prev.argmin(0)
    state = np.zeros(n, int)
    state[-1] = cost[-1].argmin()
    for i in range(n - 2, -1, -1):
        state[i] = back[i + 1, state[i + 1]]
    return state.astype(bool)


def blade_motion(track, z, subdivisions=4):
    """Material displacement and reversals on the action clock.

    Use one fixed physical blade vertex per integration interval; do not
    difference positions of migrating tangencies. Exclude all cuts for
    inter-take comparisons, retain them in the observation ledger.
    """
    from .programme_world_motion import ProgrammeMotion

    mo = ProgrammeMotion.from_exposures(track, z)
    s = ef.primary(track)
    ns = mo.motion_axis.time_ns
    sh = track.shot[s]
    nominal_ns = round(1_000_000_000 * float(track.motion_rate[1]) / float(track.motion_rate[0]))
    pair = (np.diff(ns) == nominal_ns) & (sh[:-1] == sh[1:])
    st = mo(mo.times)
    u = st["rotations"][:, 7:9]
    h = st["joints"][:, 7:9]
    basis = z["shoe_mount_basis"]
    R = u @ basis
    loc = z["skate_edge_local_m"].mean(1)
    x = h[:, :, None] + loc[:, [0, loc.shape[1] // 2, -1]] @ u.swapaxes(-1, -2)
    v = np.diff(x, axis=0)

    def rotdeg(rot):
        delta = rot[1:] @ rot[:-1].swapaxes(-1, -2)
        return np.rad2deg(Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec().reshape(len(delta), 2, 3))

    turn = rotdeg(R)
    ankle = rotdeg(st["rotations"][:, 4:6].swapaxes(-1, -2) @ u)
    ids = np.unique(z["skate_mesh_faces"][np.isin(z["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])])
    steel = z["skate_mesh_local_m"][:, ids]

    def low(p, r):
        q = np.einsum("nfi,fvi->nfv", r[:, :, 2, :], steel)
        return p[:, :, 2] + q.min(-1), q.argmin(-1)

    def slip(p, r, pend, rend, pm, rm):
        zm, ix = low(pm, rm)
        material = steel[np.arange(2)[None], ix]
        delta = pend - p + np.einsum("nfij,nfj->nfi", rend - r, material)
        n = (rm @ basis)[:, :, :2, 1]
        side = (delta[:, :, :2] * n).sum(-1) / np.maximum(norm(n), 1.0e-12)
        return side * 1000, norm(delta) * 1000, zm

    def pose(frac):
        sample = mo(mo.times[:-1] + frac * np.diff(mo.times))
        return sample["joints"][:, 7:9], sample["rotations"][:, 7:9]

    height = low(h, u)[0]
    side, dis, zm = slip(h[:-1], u[:-1], h[1:], u[1:], *pose(0.5))
    one = (abs(height) < 0.003) & (height[:, ::-1] > 0.020)
    rate_scale = (float(track.motion_rate[1]) / float(track.motion_rate[0])) / 0.04
    use = (
        pair[:, None]
        & one[1:]
        & one[:-1]
        & (norm(turn) < 10 * rate_scale)
        & (dis > 40 * rate_scale)
        & (abs(zm) < 0.003)
    )
    partial = []
    last = h[:-1], u[:-1]
    for i in range(subdivisions):
        nxt = pose((i + 1) / subdivisions) if i + 1 < subdivisions else (h[1:], u[1:])
        partial.append(slip(*last, *nxt, *pose((i + 0.5) / subdivisions))[0])
        last = nxt
    across = np.sum(np.abs(partial), axis=0)
    dev = norm(np.diff(v, axis=0)) * 0.5 * 1000
    dev_ang = norm(np.diff(ankle, axis=0)) * 0.5
    return dict(
        frame=track.frame[s],
        pts=track.pts[s],
        motion_ns=ns,
        shot=sh,
        pair=pair,
        eligible=use,
        xyz=x,
        delta_mm=norm(v) * 1000,
        ankle_turn_deg=ankle,
        turn_deg=turn,
        height_mm=height * 1000,
        mid_height_mm=zm * 1000,
        side_mm=side,
        side_sum_mm=across,
        signed_sub_mm=np.stack(partial),
        departure_mm=dev,
        ankle_departure_deg=dev_ang,
    )


def rolling_offsets(steps, normals, subdivisions, *, smooth=0.005, speed=0.065, controls=6):
    """Fit a horizontal path between measured poses with fixed endpoints.

    Project the displacement of *one rigid material point per step* on
    the blade plane normal. The low point may migrate along the rocker.
    Penalize velocity and acceleration of the correction, in units of
    displacement per original interval. Never move an exposure knot.
    """
    from scipy.interpolate import CubicSpline

    steps = np.asarray(steps, dtype=float)
    normals = np.asarray(normals, dtype=float)
    if (steps.ndim != 2 or steps.shape[1] != 2 or normals.shape != steps.shape
            or not np.isfinite(steps).all() or not np.isfinite(normals).all()
            or subdivisions < 2 or len(steps) % subdivisions or not len(steps)
            or not 2 <= controls <= subdivisions or not (smooth > 0 and speed > 0)):
        raise ValueError("Invalid rolling interval or regularization")
    scale = norm(normals)
    if np.any(scale < 1.e-6):
        raise ValueError("No horizontal skate normal")
    N = normals / scale[:, None]
    count = len(steps) // subdivisions
    knots = np.linspace(0., count, count * controls + 1)
    free = np.flatnonzero(np.arange(len(knots)) % controls)
    basis = CubicSpline(knots, np.eye(len(knots))[:, free], bc_type="clamped")
    times = np.linspace(0., count, len(steps) + 1)
    B = basis(times)
    B[::subdivisions] = 0.
    velocity = subdivisions * np.diff(B, axis=0)
    acc = basis((times[:-1] + times[1:]) / 2, 2)
    A = np.einsum("ij,ik->ijk", velocity, N).reshape(len(steps), -1)
    target = -subdivisions * np.sum(steps * N, axis=1)
    reg = speed**2 * (velocity.T @ velocity) + smooth**2 * (acc.T @ acc)
    q = np.linalg.solve(A.T @ A + np.kron(reg, np.eye(2)), A.T @ target)
    return B @ q.reshape(-1, 2)


def rolling_support(track, packet, windows, subdivisions):
    """Resolve a reviewed support turn on the actual trajectory between exposures.

    Add an IK correction in the existing stance spline. Preserve both skate
    attitudes, the upper body, the other foot and every measured pose. Use
    only short, single-camera runs with a continuously loaded blade.
    """
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
    from . import programme_world_motion as wm
    from .continuous_skate_mount import move_ankle_endpoints

    legs = np.array([1, 2, 4, 5, 7, 8])
    if not np.array_equal(packet.get("stance_ik_curve_joints", legs), legs):
        raise ValueError("Rolling correction requires a two-leg stance spline")
    motion = wm.ProgrammeMotion.from_exposures(track, packet)
    rows = ef.primary(track)
    ns = motion.motion_axis.time_ns
    times = packet.get("stance_ik_curve_ns", ns)
    add = np.zeros((len(times), len(legs), 4))
    delta = packet.get("stance_ik_curve_delta", add)
    rate = packet.get("stance_ik_curve_rate", add)
    spline = CubicHermiteSpline(times / 1.e9, delta, rate)
    bones = (packet["rest"][legs] - packet["rest"][packet["parents"][legs]]).reshape(3, 2, 3)
    ii = np.unique(packet["skate_mesh_faces"][np.isin(packet["skate_mesh_parts"],
                                                     ["steel_runner", "toe_pick_head"])])
    spans = []
    for window in windows:
        a, b = window["frame_range"]
        f = "LR".index(window["foot"])
        lo, hi = [np.flatnonzero(track.frame[rows] == frame).item() for frame in (a, b)]
        width = np.diff(ns[lo:hi + 1])
        nominal = round(1.e9 * float(track.motion_rate[1]) / float(track.motion_rate[0]))
        if (hi <= lo or np.any(width != nominal) or len(set(track.shot[rows[lo:hi + 1]])) != 1
                or np.any(packet["air"][lo:hi + 1])):
            raise ValueError("Rolling support cannot span a cut, a gap or a flight")
        if any(k == f and start < hi and end > lo for start, end, k, *_ in spans):
            raise ValueError("Overlapping corrections for one skate")
        ticks = np.arange(subdivisions)
        clock = np.r_[(ns[lo:hi, None] + width[:, None] * ticks // subdivisions).ravel(), ns[hi]]
        t = clock / 1.e9
        state = motion(t)
        U = state["rotations"][:, 7 + f]
        X = state["joints"][:, 7 + f]
        steel = packet["skate_mesh_local_m"][f, ii]
        low = X[:, 2] + (U[:, 2] @ steel.T).min(1)
        if np.max(np.abs(low[::subdivisions])) > .001:
            raise ValueError("Support knot has no grounded blade")
        R = motion((t[1:] + t[:-1]) / 2)["rotations"][:, 7 + f]
        material = steel[(R[:, 2] @ steel.T).argmin(1)]
        step = np.diff(X, axis=0) + np.einsum("nij,nj->ni", np.diff(U, axis=0), material)
        normals = (R @ packet["shoe_mount_basis"][f])[:, :2, 1]
        xy = rolling_offsets(step[:, :2], normals, subdivisions, **window.get("fit", {}))
        if norm(xy).max() > window["max_offset_m"]:
            raise ValueError("Rolling correction exceeds reviewed motion range")
        # Interpolate the observed standoff rather than imposing a new ice level.
        gap = np.interp(t, t[::subdivisions], low[::subdivisions])
        offset = np.zeros((len(t), 2, 3))
        offset[:, f, :2] = xy
        offset[:, f, 2] = gap - low
        offset[::subdivisions] = 0.
        raw = motion.rot(t)
        rot = wm.quat_matrices(raw)
        move_ankle_endpoints(rot, legs, np.arange(len(t)), offset, bones)
        take = np.array([f, f + 2, f + 4])
        original = raw[:, legs[take]]
        target = wm.make_quat(rot[:, legs[take]])
        target *= np.where((target * original).sum(-1, keepdims=True) < 0., -1., 1.)
        correction = target * norm(original)[..., None] - original
        correction[::subdivisions] = 0.
        spans.append((lo, hi, f, clock, correction))

    if not spans:
        return packet
    clock = np.unique(np.concatenate([times] + [item[3] for item in spans]))
    t = clock / 1.e9
    delta, rate = spline(t), spline(t, 1)
    # Keep unedited samples bit-for-bit, including both sides of a cut.
    original = np.searchsorted(clock, times)
    delta[original] = packet.get("stance_ik_curve_delta", add)
    rate[original] = packet.get("stance_ik_curve_rate", add)
    for _, _, f, stamps, correction in spans:
        use = np.flatnonzero((clock >= stamps[0]) & (clock <= stamps[-1]))
        ts = stamps / 1.e9
        velocity = PchipInterpolator(ts, correction)(ts, 1)
        velocity[[0, -1]] = 0.
        curve = CubicHermiteSpline(ts, correction, velocity)
        sel = np.ix_(use, [f, f + 2, f + 4])
        delta[sel] += curve(t[use])
        rate[sel] += curve(t[use], 1)
    return dict(packet, stance_ik_curve_ns=clock, stance_ik_curve_delta=delta, stance_ik_curve_rate=rate)


def blade_summary(d, mask=None):
    eligible = d["eligible"] if mask is None else mask
    triple = d["pair"][1:] & d["pair"][:-1]

    def report(x):
        if not x.size:
            return None
        return dict(
            zip(("median", "p95", "p99", "max"), np.round(np.percentile(x, [50, 95, 99, 100]), 3).tolist())
        )

    a = np.abs(d["side_mm"][eligible])
    return dict(
        n=int(a.size),
        side_mm=report(a),
        over20=int((a > 20).sum()),
        side_total_mm=report(d["side_sum_mm"][eligible]),
        ankle_reversal_deg=report(d["ankle_departure_deg"][triple]),
        blade_midpoint_mm=report(d["departure_mm"][triple, :, 1]),
        tail_mm=report(d["departure_mm"][triple, :, 0]),
        front_mm=report(d["departure_mm"][triple, :, 2]),
    )


def refine_arm_passage(track, packet, pose, surface, spec, device="cuda"):
    """Fit the source elbow/wrist through a short occluded gesture, leaving all lower joints fixed."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat, align_quaternion_signs
    from .programme_world_surface_review import exposure_topology
    from .exposure_body_fit import support_frame

    lo, hi = support_frame(track, spec)
    ids = np.arange(lo, hi + 1)
    rows = ef.primary(track)[ids]
    m = ProgrammeMotion.from_exposures(track, packet)
    v = m(m.times[ids])
    J = v["joints"]
    R = v["rotations"]
    arm = "LR".index(spec["hand"])
    b = np.array([13, 16, 18, 20]) + arm
    parent = packet["parents"][b]
    n = len(ids)
    dt = np.diff(m.times[ids])
    if n < 7 or not np.allclose(dt, dt[0]):
        raise ValueError("Need an uninterrupted gesture on the action clock")

    def T(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    fall = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 3, 0, 1)
    fall = T(fall * fall * (3 - 2 * fall))[:, None, None]
    params = torch.nn.Parameter(T(np.zeros((n, 4, 3))))
    p0 = T(J[:, 9])
    r0 = T(R[:, 9])
    anatomy = T(np.diff(packet["rest"][np.r_[9, b]], axis=0))
    base = quat_matrices(packet["local_quaternion"][ids[:, None], b])
    ref = T(base).clone()
    photo = pose["whole"][rows][:, np.array([5, 7, 9]) + arm]
    p3 = J[:, b[1:]]
    p2 = pf.optical_batch(track.c[rows], p3)
    jac = T(
        np.stack(
            [
                (pf.optical_batch(track.c[rows], p3 + d) - pf.optical_batch(track.c[rows], p3 - d)) / 0.0004
                for d in 0.0002 * np.eye(3)
            ],
            axis=-1,
        )
    )
    delta = np.nan_to_num(photo[:, :, :2] - p2)
    target = T(delta * np.minimum(0.83, 12 / np.maximum(norm(delta), 0.1))[..., None])
    weight = T(np.maximum(0.55, np.nan_to_num(photo[:, :, 2]))) ** 2
    q0 = T(p3)
    parts = exposure_topology(packet)[2]
    # Rigid local hand samples preserve the solved individual finger posture.
    hp = surface[ids][:, np.flatnonzero(parts == 8 + arm)[::8]]
    hand = T((hp - J[:, b[-1], None]) @ R[:, b[-1]])
    u = T(np.linspace(0.0, 1.0, 12))[None, :, None]
    mode = spec["reference"]
    if mode == "nape":
        start, end = [support_frame(track, dict(pts_range=[pt, pt]))[0] - lo for pt in spec["anchor_pts"]]
        for k in range(4):
            base[start : end + 1, k] = Slerp([start, end], Rotation.from_matrix(base[[start, end], k]))(
                np.arange(start, end + 1)
            ).as_matrix()
        origin = T(J[:, 15])
        axes = T(R[:, 15])
        wear = T(np.interp(np.arange(n), spec["profile_knots"], spec["profile"]))
        guide = T(spec["wrist_m"])
        radii = T([0.092, 0.112, 0.118])
        center = T([-0.005, 0.038, -0.004])
    elif mode == "knee":
        knee = 4 + "LR".index(spec["side"])
        origin = T(J[:, knee])
        axes = T(R[:, knee])
        wear = T(np.interp(np.arange(n), spec["profile_knots"], spec["profile"]))
        guide = T(spec["wrist_m"])
    else:
        raise ValueError("Unknown passage frame")
    prior = T(base)

    def loss(scale):
        U = axis_angle_to_matrix(params * fall) @ prior
        Q = r0
        pos = p0
        frames = []
        points = []
        for k in range(4):
            pos = pos + (Q @ anatomy[k])
            Q = Q @ U[:, k]
            points.append(pos)
            frames.append(Q)
        p = torch.stack(points[1:], 1)
        shoulder, elbow, wrist = points[1:]
        err = (jac @ (p - q0)[..., None]).squeeze(-1) - target
        image = ((err / T([9.0, 6.0, 6.0])[None, :, None]).square().sum(-1) * weight).sum()
        limb = (U - ref).square().sum((-1, -2))
        reg = (limb * T([2.0, 0.58, 0.7, 0.48])).sum()
        acc = U[2:] + U[:-2] - 2 * U[1:-1]
        smooth = 2.1 * (U[1:] - U[:-1]).square().sum() + 12 * acc.square().sum()
        smooth += ((p[2:] + p[:-2] - 2 * p[1:-1]) / 0.046).square().sum()
        H = (wrist[:, None] + hand @ Q.transpose(1, 2) - origin[:, None]) @ axes
        rod = (((1 - u) * elbow[:, None] + u * wrist[:, None]) - origin[:, None]) @ axes
        W = ((wrist - origin)[:, None] @ axes)[:, 0]
        if mode == "nape":

            def barrier(x, r):
                d = (((x - center) / (radii + r)).norm(dim=-1) - 1) * 0.099
                return d.clamp_max(0).square()

            sh = (((1 - u) * elbow[:, None] + u * shoulder[:, None]) - origin[:, None]) @ axes

            def both(x, radius):
                native = barrier(x, radius).amax(1).sum()
                mid = barrier((x[1:] + x[:-1]) * 0.5, radius + 0.002).amax(1).sum()
                return native + mid

            cost = both(H, 0.005) + both(rod, 0.037) + both(sh, 0.039)
            closest = (H[:, :, 2].amax(1) - 0.003).clamp_min(0)
            penalty = (wear * ((W - guide) / T([0.055, 0.036, 0.022])).square().sum(-1)).sum()
            penalty += (wear * (closest / 0.021).square()).sum()
        else:
            # Keep the palm on the visible side of the knee during release.
            rad = rod[..., [0, 2]].norm(dim=-1)
            cost = wear * (
                (H[:, :, 2].amax(1) + 0.068).clamp_min(0).square()
                + 0.5 * (W[:, 2] + 0.097).clamp_min(0).square()
                + (0.095 - rad.amin(1)).clamp_min(0).square()
            )
            penalty = (wear * ((W - guide) / T([0.068, 0.06, 0.035])).square().sum(-1)).sum()
        return image + reg + smooth + penalty + (cost / (scale * scale)).sum(), U

    hist = []
    for scale in [0.022, 0.008, 0.0027]:
        opt = torch.optim.LBFGS(
            [params], lr=0.9, max_iter=110, history_size=22, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad()
            f, _ = loss(scale)
            f.backward()
            return f

        before = opt.step(closure)
        after, U = loss(scale)
        hist.append([float(before.detach()), float(after.detach())])
    q = packet["local_quaternion"].copy()
    q[ids[1:-1, None], b] = make_quat(U[1:-1].detach().cpu().numpy())
    return dict(packet, local_quaternion=align_quaternion_signs(q)), hist


def support_detail_masks(height, air, protected, dt, *, fade=0.16):
    """Choose the grounded leg once, taper towards fixed contacts and true double support.

    This is a parameterisation of a continuation solve, not a contact classifier.
    Height is the lowest steel station in metres, before changing any poses.
    """
    h = np.asarray(height, float)
    dt = np.asarray(dt, float)
    if h.ndim != 2 or h.shape[1] != 2 or dt.shape != (len(h) - 1,) or np.any(dt <= 0):
        raise ValueError("Expected two steel heights and ordered motion intervals")
    if not np.isfinite(h).all() or not np.isfinite(dt).all() or fade <= 0:
        raise ValueError("Non-finite timing or steel stations")
    clock = np.r_[0.0, np.cumsum(dt)]

    def ramp(locked, seconds, pad):
        j = clock[np.asarray(locked, bool)]
        if not len(j):
            return np.ones(len(h))
        w = np.searchsorted(j, clock)
        d = np.minimum(abs(j[np.maximum(0, w - 1)] - clock), abs(j[np.minimum(w, len(j) - 1)] - clock))
        u = np.clip((d - pad) / seconds, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    active = ramp(protected, fade, 0.085)
    pivot = h.argmin(1)
    free = h.max(1)
    dual = (free < 0.006) | np.asarray(air, bool) | (h.min(1) > 0.003)
    lower = active * ramp(dual, 0.080, 0.0) * np.clip((free - 0.006) / 0.016, 0.0, 1.0)
    return pivot, active, lower


def detail_fk(rot, parent, bone, path, pivot, anchor):
    """Re-root forward kinematics at fixed world-space support ankles."""
    import torch

    relative = path @ (rot[:, parent] @ bone[..., None]).squeeze(-1)
    row = torch.arange(len(rot), device=rot.device)
    pelvis = anchor - relative[row, 6 + pivot]
    joints = torch.cat((pelvis[:, None], pelvis[:, None] + relative), 1)
    local = torch.cat((rot[:, :1], rot[:, parent].transpose(-1, -2) @ rot[:, 1:]), 1)
    return joints, local


def glide_basis(track, packet, pivot, movement):
    """Material axes and eligible triples for small on-ice speed adjustments.

    Use the same foot, physical interval and tangent as the independent slip
    check. Freeze the selection before solving to avoid dropping hard cases.
    """
    kin = blade_motion(track, packet, subdivisions=1)
    rows = np.arange(len(pivot))
    good = kin["eligible"]
    trip = np.zeros(len(pivot), bool)
    trip[1:-1] = (good[:-1] & good[1:]).any(1)
    ok = np.r_[False, good.any(1)] | np.r_[good.any(1), False]
    blade = kin["xyz"][rows, pivot]
    axis = blade[:, 2, :2] - blade[:, 0, :2]
    axis = axis / np.maximum(norm(axis)[:, None], 1.0e-8)
    lateral = np.column_stack((-axis[:, 1], axis[:, 0]))
    basis = np.stack((axis, lateral), 1)
    # The same material station is used across all three exposures.
    middle = blade[:, 1, :2]
    forward = np.sum(np.diff(middle, n=2, axis=0) * axis[1:-1], 1)
    enabled = ok * movement
    # Do not chase a cut or an onset of a step by moving an isolated knot.
    enabled *= trip | np.r_[False, trip[:-1]] | np.r_[trip[1:], False]
    return basis, enabled, trip[1:-1], forward, good


def guided_detail(engine, opts, *, scale=None):
    """Refit native landmarks and free equipment about an existing supported solution.

    Preserve loaded blade inclination and height; only identified glides
    can change speed within a bounded in-plane displacement.
    Protected hand/steel curves are reused, including their end derivatives.
    Only the between-knot ground correction has to be recalculated downstream.
    """
    import torch
    from . import programme_world_motion as wm
    from .programme_skate_assembly import refresh_shin_flex
    from .exposure_action_refiner import axis_angle_to_matrix, robust, bearing_heights

    o = engine
    z = o.z
    if o.n != o.N or len(o.rows) != len(o.track.pts):
        raise ValueError("Use the full take for detail continuation")
    if opts["camera_sha256"] != str(z["camera_sha256"]) or opts["source_sha256"] != str(z["source_sha256"]):
        raise ValueError("Mismatched footage or camera")
    motion = wm.ProgrammeMotion.from_exposures(o.track, z)
    ref = motion(motion.times)
    contacts = ef.contact_minima(z, ref)["steel_lowest"]
    h = contacts[..., 2]
    locked = o.kind == "knee_slide"
    for g in o.cfg.get("grips", []):
        locked |= o.selected_span(dict(pts_range=g["approach_pts"]))
    for g in list(json.loads(str(z.get("arm_passages_json", "[]")))) + opts.get("fixed", []):
        locked |= o.selected_span(g)
    pivot, act, move = support_detail_masks(h, z["air"], locked, np.diff(o.times))
    if scale is not None:
        factor = np.asarray(scale)
        if factor.shape != act.shape or not np.all((0 <= factor) & (factor <= 1)):
            raise ValueError("Invalid trust profile")
        act *= factor
        move *= factor
    T = o.tensor
    ix = np.arange(o.n)
    pivot_index = o.index(pivot)
    anchor = o.J0[o.I, 7 + pivot_index]
    contact_offset = T((contacts - ref["joints"][:, 7:9])[ix, pivot])
    # Each adjustable bone has its own angular scale. Rotating a shin with
    # a grounded foot moves the hip much further than rotating the wrist.
    scales = np.array(
        [
            0.054,
            0.023,
            0.023,
            0.035,
            0.023,
            0.023,
            0.033,
            0.073,
            0.073,
            0.027,
            0,
            0,
            0.037,
            0.059,
            0.059,
            0.039,
            0.047,
            0.047,
            0.052,
            0.052,
            0.023,
            0.023,
        ]
    )
    mask = np.broadcast_to(act[:, None], (o.n, 22)).copy()
    mask[:, [0, 1, 2, 4, 5, 7, 8]] = move[:, None]
    mask[ix, 7 + pivot] = 0
    # The neck subtree is disjoint from both kinematic hand chains. It can
    # be fitted to the original head observations even during a blade hold.
    if opts.get("independent_neck"):
        if not np.array_equal(z["parents"][[12, 15]], [9, 12]) or np.any(
            np.isin(z["parents"][16:22], [12, 15])
        ):
            raise ValueError("Unexpected neck hierarchy")
        mask[:, [12, 15]] = 1.0
    for line in opts.get("unheld_arm", []):
        side = "LR".index(line["hand"])
        a0, a1 = np.flatnonzero(o.selected_span(line))[[0, -1]]
        d = np.minimum(o.times - o.times[a0], o.times[a1] - o.times).clip(0, 0.19)
        share = 0.5 - 0.5 * np.cos(np.pi * d / 0.19)
        for grip in o.cfg.get("grips", []):
            if grip["hand"] == line["hand"] and np.any(
                share[o.selected_span(dict(pts_range=grip["approach_pts"]))] > 0
            ):
                raise ValueError("Cannot change a holding arm")
        arm = np.array([13, 16, 18, 20]) + side
        mask[:, arm] = np.maximum(mask[:, arm], share[:, None])
    inc = T(mask * scales)[:, :, None]
    x = torch.zeros((o.n, 22, 3), device=o.device, requires_grad=True)
    glide = opts.get("glide")
    params = [x]
    if glide:
        axes, allow, trip, baseline, pairs = glide_basis(o.track, z, pivot, move)
        axes, allow, trip, baseline = map(T, (axes, allow, trip, baseline))
        path_x = torch.zeros((o.n, 3), device=o.device, requires_grad=True)
        params.append(path_x)
        limit = T([glide["travel_m"], glide["side_m"]])
        lengths = T([0.008, 0.00085])
        rows, feet = np.where(pairs)
        g_i, g_f = o.index(rows), o.index(feet)
        g_frac = T(np.full(len(rows), 0.5))
        g_ang = T(np.c_[trip.cpu().numpy() * (pivot[1:-1] == 0), trip.cpu().numpy() * (pivot[1:-1] == 1)])
        mesh = z["skate_mesh_local_m"]
        steel = np.unique(
            z["skate_mesh_faces"][np.isin(z["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])]
        )
        g_steel = T(mesh[:, steel])
        rate_legs = T(z["stance_local_rate_rad_s"]) if "stance_local_rate_rad_s" in z else None

    def adjust():
        if not glide:
            return torch.zeros_like(anchor), inc * x
        dx = limit * torch.tanh(path_x[:, :2] * lengths / limit) * allow[:, None]
        xy = (dx[:, None] @ axes).squeeze(1)
        yaw = allow * glide.get("yaw_rad", 0.0) * torch.tanh(0.21 * path_x[:, 2])
        heading = yaw[:, None] * o.eye[2]
        offset = contact_offset - (axis_angle_to_matrix(heading) @ contact_offset[:, :, None]).squeeze(2)
        rot = inc * x
        rot[o.I, 7 + pivot_index] = heading
        return torch.cat((xy + offset[:, :2], torch.zeros_like(xy[:, :1])), 1), rot

    def states():
        translation, correction = adjust()
        R = axis_angle_to_matrix(correction) @ o.R0
        R = torch.cat([R[:, :10], R[:, 7:9] @ o.U0[:, 10:12], R[:, 12:]], 1)
        J, U = detail_fk(R, o.parent, o.bone, o.path[1:], pivot_index, anchor + translation)
        return J, R, U

    # Compare the exact report mapping against untouched detector slots.
    # Keep the original confidence and observation weights on every layer.
    v = o.view
    weight = v.key_w[:, :17] * T(
        [0.50, 0.35, 0.35, 0.34, 0.34, 1.1, 1.1, 0.94, 0.94, 0.78, 0.78, 1.48, 1.48, 1.25, 1.25, 0.82, 0.82]
    )
    sigma = (0.45 * o.sigma + 1.65).clamp(2.9, 6.5)
    regional = []
    if hasattr(v, "landmarks"):
        row, foot, local, uv, w, sig = v.landmarks
        a = o.row[row]
        strength = np.ones(len(row))
        cnt = opts["_free_count"]
        extra = len(o.cfg.get("extra_reads", []))
        start = len(row) - cnt - extra - int(opts["_rim_count"])
        strength[start : start + cnt] = opts.get("free_weight", 3.0)
        for line in opts.get("profile_weights", []):
            select = (o.track.frame[row.cpu().numpy()] >= line["frame_range"][0]) & (
                o.track.frame[row.cpu().numpy()] <= line["frame_range"][1]
            )
            select &= foot.cpu().numpy() == "LR".index(line["foot"])
            select[:start] = False
            strength[select] *= line["scale"]
        v.landmarks = (row, foot, local, uv, w * T(strength)[:, None], sig)
        for line in opts.get("trajectory_reads", []):
            i = np.flatnonzero(o.track.frame == line["frame"])
            if len(i) != 1 or int(o.track.pts[i[0]]) != line["pts"]:
                raise ValueError("Unmatched material observation")
            k = "LR".index(line["foot"])
            # Index only within the independently reviewed points.
            choices = np.flatnonzero(
                (row.cpu().numpy() == i[0]) & (foot.cpu().numpy() == k) & (np.arange(len(row)) >= start)
            )
            if len(choices) == 0:
                raise ValueError("No binding for material read")
            m = choices[np.argmin(np.linalg.norm(uv[choices].cpu().numpy() - line["uv"], axis=1))]
            np.testing.assert_allclose(uv[m].cpu().numpy(), line["uv"], atol=0.01)
            regional.append((int(m), line["sigma_px"]))
        if regional:
            sel = o.index(np.array([g[0] for g in regional]))
            rs = T([g[1] for g in regional])[:, None]
    dt = o.dt[:, None, None]
    dt_mid = 0.5 * (dt[1:] + dt[:-1])
    nominal_dt = float(o.track.motion_rate[1]) / float(o.track.motion_rate[0])
    valid = T((np.diff(o.times) > 0.625 * nominal_dt) & (np.diff(o.times) < 1.50 * nominal_dt))
    # Do not finite-difference across a camera timing overlap or gap.
    mid = (valid[:-1] * valid[1:])[:, None, None]
    focused = np.zeros((o.n, 2))
    for segment in opts.get("continuous_turns", []):
        left, right = np.flatnonzero(o.selected_span(segment))[[0, -1]]
        dist = np.maximum(o.times[left] - o.times, o.times - o.times[right]).clip(0, 0.19)
        side = "LR".index(segment["foot"])
        focused[:, side] = np.maximum(focused[:, side], 0.5 + 0.5 * np.cos(np.pi * dist / 0.19))
    follow = T(focused[1:-1, :, None]) * mid

    def rate(rot):
        delta = rot[1:] @ rot[:-1].transpose(-1, -2)
        skew = (delta - delta.transpose(-1, -2)) * 0.5
        omega = torch.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], -1)
        cos = (delta.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) * 0.5
        sm = omega.square().sum(-1, keepdim=True).add(1.0e-10).sqrt()
        return omega * (torch.atan2(sm, cos) / sm) * (0.04 / dt)

    def accel(v):
        return (v[1:] - v[:-1]) * (0.04 / dt_mid)

    def tri(v):
        return accel((v[1:] - v[:-1]) * (0.04 / dt))

    local_sd = T(
        [
            0.12,
            0.13,
            0.13,
            0.105,
            0.098,
            0.098,
            0.108,
            0.061,
            0.061,
            0.11,
            10,
            10,
            0.12,
            0.12,
            0.12,
            0.165,
            0.17,
            0.17,
            0.18,
            0.18,
            0.23,
            0.23,
        ]
    )[None, :, None]
    prior = T(
        [
            0.115,
            0.095,
            0.095,
            0.085,
            0.093,
            0.093,
            0.084,
            0.155,
            0.155,
            0.083,
            1,
            1,
            0.11,
            0.10,
            0.10,
            0.128,
            0.139,
            0.139,
            0.14,
            0.14,
            0.12,
            0.12,
        ]
    )[None, :, None]
    shift_sd = T(
        [
            0.033,
            0.038,
            0.038,
            0.032,
            0.032,
            0.032,
            0.031,
            0.039,
            0.039,
            0.031,
            0.065,
            0.065,
            0.028,
            0.029,
            0.029,
            0.031,
            0.030,
            0.03,
            0.038,
            0.038,
            0.044,
            0.044,
        ]
    )[None, :, None]
    original_gap = T(np.minimum(0.009, h * 0.45).clip(min=0))
    other = o.index(1 - pivot)

    def objective():
        J, R, U = states()
        costs, palm = o.image_losses(J, R, U, stage=3, update=False)
        mapped = v.cw @ J + torch.einsum("ojk,njdk->nod", v.co, R)
        pixels = v._project(mapped[o.row])
        diff = pixels.gather(1, v.key_id[:, :17, None].expand(-1, -1, 2)) - v.key_uv[:, :17]
        # Redescending weights for detections on a different limb; no new
        # observations are synthesised from the model to improve this score.
        err = (diff / sigma).square().sum(-1)
        r2 = opts.get("radius_px_factor", 3.0) ** 2
        costs["native"] = opts.get("native", 1.5) * (weight * r2 * torch.log1p(err / r2)).sum()
        if regional:
            pred = J[a[sel], 7 + foot[sel]] + (R[a[sel], 7 + foot[sel]] @ local[sel, :, None]).squeeze(-1)
            pp = v.optical(v.cam[row[sel]], v.cam_rot[row[sel]], pred[:, None])[:, 0]
            costs["reviewed"] = (
                opts.get("sequence_weight", 2.0)
                * (torch.sqrt(1.0 + ((pp - uv[sel]) / rs).square()) - 1).sum()
            )
        costs["collar"] = o.collar_loss(J, R, 3)
        blade, sole = bearing_heights(J[:, 7:9], R[:, 7:9] @ v.shoe, v.anchor, o.steel, o.sole)
        drop = torch.minimum(blade, sole)[o.I, other] - original_gap[o.I, other]
        costs["free_floor"] = (drop.clamp_max(0) / 0.0009).square().sum()
        costs["segments"] = o.clearance(J, R, 3)["segments"]
        if o.occlusions is not None:
            costs["occlusion"] = o.occlusion_loss(J, 3)
        if hasattr(o, "skin_planes"):
            planes = o.skin_planes
            strength = opts["skin"]["weight"]
            costs["skin"] = strength * planes(J, R, 3)
            if hasattr(planes, "interval_ids") and len(planes.interval_ids):
                costs["mid_skin"] = strength * planes.interval_loss(J, U, 3, False, leg_rate=o.stance_rates())
        if o.sweep:
            costs["sweep"] = o.sweep_loss(J, U, 3)
        physical = o.physical(J, R, U, v._lowest(J[:, 7:9], R[:, 7:9]), 3)
        costs["anatomy"] = 0.65 * physical["anatomy"] + 0.35 * physical["separation"]
        costs["pose_prior"] = opts.get("pose_prior", 0.48) * (
            (inc * x / prior).square().sum() + ((J - o.J0) / shift_sd).square().sum()
        )
        if opts.get("independent_neck"):
            # Preserve the filmed shoulder/arm clearance through catch and
            # release and avoid single-frame facial keypoint outliers.
            neck_shift = (J[:, 15] - o.J0[:, 15]).norm(dim=1)
            costs["neck"] = (
                (((inc[:, [12, 15]] * x[:, [12, 15]]).norm(dim=2) - 0.257).clamp_min(0) / 0.044)
                .square()
                .sum()
            )
            costs["neck"] += ((neck_shift - 0.019).clamp_min(0) / 0.006).square().sum()
        costs["local_prior"] = 0.18 * ((U - o.U0).square().sum((-1, -2)) / prior[:, :, 0].square()).sum()
        # Curb reversals in the physical boot, including the unconstrained
        # free leg. Penalise acceleration, never angular speed itself.
        u_rate = rate(U)
        u_step = u_rate[:, 1:].norm(dim=-1) * (dt[:, :, 0] / 0.04)
        step_guard = 12.0 * (((u_step - 0.62).clamp_min(0.0) / 0.08).square() * valid[:, None]).sum()
        da = accel(u_rate)
        costs["angular"] = opts.get("angular", 1.0) * (robust(da / local_sd, 3.5) * mid).sum() + step_guard
        dw = accel(rate(R[:, 7:9]))
        # During a fast turn even a real and continuous toe path sweeps a
        # large projected arc. A robust penalty alone lets a single large
        # angular discontinuity evade it. Use the 3-D increments instead.
        costs["turn_continuity"] = (
            opts.get("turn_continuity", 1.0)
            * (
                follow
                * (
                    (dw / 0.144).square()
                    + 1.45 * (da[:, 7:9] / 0.078).square()
                    + 0.65 * (da[:, 4:6] / 0.096).square()
                )
            ).sum()
        )
        costs["swing_rate"] = (
            opts.get("swing_rate", 0.1)
            * (mid * ((dw / 0.205).square() + (da[:, 7:9] / 0.128).square())).sum()
        )
        costs["boot_turn"] = opts.get("boot_turn", 1.0) * (robust(dw / 0.091, 3.5) * mid).sum()
        d = J - o.J0
        costs["path"] = opts.get("path", 0.58) * (robust(tri(d) / 0.014, 3.0) * mid).sum()
        costs["step"] = 0.085 * (mid[1:] * mid[:-1] * robust((da[1:] - da[:-1]) / local_sd, 3.0)).sum()
        costs["foot_path"] = 0.37 * (robust(tri(J[:, 7:9]) / 0.029, 2.8) * mid).sum()
        if o.edge_review is not None:
            from .exposure_action_refiner import reviewed_edge_motion, matvec

            shoe = R[:, 7:9] @ v.shoe
            center = J[:, 7:9] + matvec(shoe, o.runner_ref - v.anchor)
            com = ((J[:, o.mass_id] + matvec(R[:, o.mass_id], o.mass_m)) * o.mass_frac[None, :, None]).sum(1)
            costs["edge_motion"] = reviewed_edge_motion(
                center, shoe, com, o.dt, o.successive, o.edge_review
            ) * opts.get("reviewed_motion_weight", 1.0)
        if glide and len(g_i):
            # Track the same steel vertex through each interval. Use the
            # interpolated pose for its contact identity and normal, not
            # the difference of two independently moving tangencies.
            _, rm = ef.subframe_skeleton(
                J[:, 0], U, o.dt, g_i, g_frac, z["parents"], v.rest_t, joint_count=9, leg_rate=rate_legs
            )
            g_row = torch.arange(len(g_i), device=o.device)
            boot = rm[g_row, 7 + g_f]
            normal = (boot @ v.shoe[g_f])[:, :2, 1]
            normal = torch.nn.functional.normalize(normal, dim=1)
            with torch.no_grad():
                lowest = (g_steel[g_f] @ boot[:, 2, :, None]).squeeze(-1).argmin(1)
                station = g_steel[g_f, lowest]

            def steel_at(sample):
                return J[sample, 7 + g_f] + (R[sample, 7 + g_f] @ station[:, :, None]).squeeze(2)

            g_dt_scale = 0.04 / o.dt[g_i]
            lateral = ((steel_at(g_i + 1) - steel_at(g_i))[:, :2] * normal).sum(1) * g_dt_scale
            adj = adjust()[0][:, :2]
            step_dt_scale = (0.04 / o.dt[:-1]) * (0.04 / o.dt[1:])
            longitudinal = (baseline + (torch.diff(adj, n=2, dim=0) * axes[1:-1, 0]).sum(1)) * step_dt_scale
            costs["glide_speed"] = glide["weight"] * (trip * (longitudinal / 0.012).square()).sum()
            costs["glide_normal"] = glide.get("normal_weight", 1.0) * robust(lateral / 0.00084, 3.4).sum()
            costs["glide_yaw"] = glide.get("yaw_weight", 1.0) * (g_ang * (dw[:, :, 2] / 0.049).square()).sum()
            costs["glide_prior"] = 0.24 * path_x.square().sum()
        costs["drift"] = 0.019 * x.square().sum()
        return costs

    log = []
    with torch.no_grad():
        J, R, U = states()
        if float((J - o.J0).abs().max()) > 1.0e-5:
            raise RuntimeError("Detail FK differs from the reference")
        if o.shape is not None:
            o.shape(J, R, U, True)
        if hasattr(o, "skin_planes"):
            o.skin_planes(J, R, 3, True)
    count = 0
    optimizer = torch.optim.LBFGS(
        params,
        lr=0.83,
        max_iter=opts.get("block", 30),
        tolerance_change=1.0e-10,
        tolerance_grad=1.0e-10,
        history_size=22,
        line_search_fn="strong_wolfe",
    )

    def closure():
        nonlocal count
        optimizer.zero_grad(set_to_none=True)
        costs = objective()
        energy = sum(costs.values())
        if count % 25 == 0:
            terms = {k: round(float(v.detach()) / o.n, 6) for k, v in costs.items()}
            print(
                "detail",
                count,
                round(sum(terms.values()), 4),
                terms.get("native"),
                terms["angular"],
                terms["boot_turn"],
                flush=True,
            )
            log.append(dict(evaluation=count, terms=terms))
        count += 1
        energy.backward()
        return energy

    for _ in range(opts.get("rounds", 5)):
        optimizer.step(closure)
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite detail solution")
        with torch.no_grad():
            if o.shape is not None or hasattr(o, "skin_planes"):
                J, R, U = states()
            if o.shape is not None:
                o.shape(J, R, U, True)
            if hasattr(o, "skin_planes"):
                planes = o.skin_planes
                planes(J, R, 3, True)
                if hasattr(planes, "interval_ids") and len(planes.interval_ids):
                    planes.interval_loss(J, U, 3, True, leg_rate=o.stance_rates())
    displacement, correction = adjust()
    return dict(
        rotvec=correction.detach().cpu().numpy().astype(float),
        slide_m=displacement.detach().cpu().numpy().astype(float),
        pivot=pivot,
        active=act,
        lower=move,
        history=json.dumps(log),
    )


def overlap_scale(time_ns, *, min_step_ns, pad_ns, fade_ns):
    """Keep the parent motion across overlapping camera exposures.

    At closely spaced cuts the per-camera residuals can move consecutive
    observations in opposite directions. Preserve the already constrained
    parent there and blend the correction on the physical time axis.
    """
    t = np.asarray(time_ns, dtype=np.int64)
    if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Expected ordered motion times")
    if min_step_ns <= 0 or pad_ns < 0 or fade_ns <= 0:
        raise ValueError("Invalid overlap profile")
    i = np.flatnonzero(np.diff(t) < min_step_ns)
    if not len(i):
        return np.ones(len(t))
    close = t[np.unique(np.r_[i, i + 1])]
    k = np.searchsorted(close, t)
    dt = np.minimum(abs(t - close[np.maximum(k - 1, 0)]), abs(t - close[np.minimum(k, len(close) - 1)]))
    u = np.clip((dt - pad_ns) / fade_ns, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def apply_detail(track, z, change, *, scale=None):
    """Reconstruct at full precision, with the original additive contact convention."""
    from . import programme_world_motion as wm
    from .programme_skate_assembly import refresh_shin_flex

    motion = wm.ProgrammeMotion.from_exposures(track, z)
    base = motion(motion.times)
    delta = np.array(change["rotvec"], float)
    n = len(motion.times)
    shift = np.asarray(change.get("slide_m", np.zeros((n, 3))), float).copy()
    if shift.shape != (n, 3) or np.any(shift[:, 2] != 0) or not np.isfinite(shift).all():
        raise ValueError("Glide displacement must be finite and in the rink plane")
    if delta.shape != (n, 22, 3):
        raise ValueError("Unexpected angular correction shape")
    if scale is not None:
        if np.shape(scale) != (n,) or not np.all((np.asarray(scale) >= 0) & (np.asarray(scale) <= 1)):
            raise ValueError("Invalid detail blend")
        delta *= np.asarray(scale).reshape(n, 1, 1)
        shift *= np.asarray(scale).reshape(n, 1)
    ids = np.arange(n)
    pivot = np.asarray(change["pivot"], int)
    parent = z["parents"][1:22]
    # The contact curve may contain tiny corrections at its own knots.
    # Edit the underlying rotations, keeping those additive terms intact.
    U = wm.quat_matrices(z["local_quaternion"][:, :22])
    R = U.copy()
    for k, p in enumerate(parent, 1):
        R[:, k] = R[:, p] @ U[:, k]
    R = Rotation.from_rotvec(delta.reshape(-1, 3)).as_matrix().reshape(n, 22, 3, 3) @ R
    R[:, 10:12] = R[:, 7:9] @ U[:, 10:12]
    rot = np.concatenate([R[:, :1], R[:, parent].swapaxes(-1, -2) @ R[:, 1:]], axis=1)
    rel = np.zeros((n, 22, 3))
    bone = z["rest"][1:22] - z["rest"][parent]
    for k, p in enumerate(parent, 1):
        rel[:, k] = rel[:, p] + R[:, p] @ bone[k - 1]
    q = z["local_quaternion"].copy()
    qt = wm.make_quat(rot)
    qt *= np.where((qt * q[:, :22]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    changed = np.any(delta != 0, axis=(1, 2))
    q[changed, :22] = qt[changed]
    root = z["pelvis_world_m"].copy()
    anchored = base["joints"][ids, 7 + pivot] - rel[ids, 7 + pivot]
    lower = np.any(delta[:, [0, 1, 2, 4, 5, 7, 8]] != 0, axis=(1, 2))
    root[lower] = anchored[lower]
    root += shift
    if np.min(np.sum(q[1:] * q[:-1], axis=-1)) <= 0:
        raise ValueError("Angular correction crosses a quaternion chart boundary")
    result = {k: v for k, v in z.items() if not k.startswith("stance_ik_curve_")}
    result = refresh_shin_flex(dict(result, local_quaternion=q, pelvis_world_m=root))
    new = wm.ProgrammeMotion.from_exposures(track, result)
    st = new(new.times)
    yaw = delta[ids, 7 + pivot]
    if np.any(yaw[:, :2] != 0):
        raise ValueError("Loaded boot inclination changed")
    np.testing.assert_allclose(
        st["joints"][ids, 7 + pivot], base["joints"][ids, 7 + pivot] + shift, rtol=0, atol=2.0e-8
    )
    target = Rotation.from_rotvec(yaw).as_matrix() @ base["rotations"][ids, 7 + pivot]
    np.testing.assert_allclose(st["rotations"][ids, 7 + pivot], target, rtol=0, atol=2.0e-8)
    return result


def skin_motion_jacobian(joints, rotation, parents, knees, arms):
    """World tangent axes at fixed hips and fixed skate endpoints, in radians.

    Swivel the hip and shank together about the hip-to-ankle axis. In the
    arms work in the moving chest frame and let the elbow counter-rotate.
    Keep the wrist orientation in the source frame to preserve hand shape.
    """
    n = len(joints)
    c = len(knees) + 9 * len(arms)
    angular = np.zeros((n, 22, c, 3))
    probes, prior, radius = [], [], []
    for i, k in enumerate(knees):
        axis = joints[:, 7 + k] - joints[:, 1 + k]
        axis /= np.maximum(1.0e-9, norm(axis))[:, None]
        angular[:, 1 + k, i] = angular[:, 4 + k, i] = axis
        probes.append(4 + k)
        prior.append(0.075)
        radius.append(0.009)
    for i, k in enumerate(arms):
        for u, j in enumerate((13 + k, 16 + k, 18 + k)):
            start = len(knees) + 9 * i + 3 * u
            angular[:, j, start : start + 3] = rotation[:, 9].transpose(0, 2, 1)
            probes.append(j + 3 if u == 0 else j + 2)
            prior.extend([[0.075, 0.105, 0.135][u]] * 3)
            radius.append([0.014, 0.018, 0.009][u])
    slide = np.zeros_like(angular)
    for j, p in enumerate(parents[1:22], 1):
        slide[:, j] = slide[:, p] + np.cross(angular[:, p], (joints[:, j] - joints[:, p])[:, None, :])
    return angular, slide, np.asarray(probes, int), np.asarray(prior), np.asarray(radius)


def surface_relief(track, packet, evidence, windows, parameter_sha256):
    """Fit a short continuous body correction against measured triangle crossings.

    The fitted material frames of both skates stay fixed. Use linearized
    normal gaps and pixel motion for the trust region. Check and refresh
    on the actual skinned, articulated trajectory after each solve.
    """
    from scipy.optimize import minimize
    from .programme_world_motion import ProgrammeMotion
    from .programme_world_surface_review import interval_ticks

    motion = ProgrammeMotion.from_exposures(track, packet)
    times = motion.times
    for e in evidence:
        if (
            str(e["parameter_sha256"]) != parameter_sha256
            or str(e["camera_sha256"]) != str(packet["camera_sha256"])
            or float(e["interval_fraction"]) not in (0.0, 0.5)
            or not np.array_equal(
                e["motion_ns"], interval_ticks(packet, e["state"], float(e["interval_fraction"]))
            )
        ):
            raise ValueError("Outdated skin witnesses or motion clock")
    primary = ef.primary(track)
    delta = np.zeros((len(times), 22, 3))
    used = np.zeros((len(times), 22), bool)
    history = []
    for spec in windows:
        lo, hi = spec["frame_range"]
        frames = track.frame[primary]
        sel = np.flatnonzero((frames >= lo) & (frames <= hi))
        n = len(sel)
        if (
            n < 7
            or not np.all(np.diff(sel) == 1)
            or not np.allclose(np.diff(times[sel]), np.diff(times[sel])[0])
        ):
            raise ValueError("Use a continuous interval of uniform exposure spacing")
        knees = ["LR".index(k) for k in spec.get("knees", "")]
        arms = ["LR".index(k) for k in spec.get("arms", "")]
        if not (knees or arms) or len(set(knees)) != len(knees) or len(set(arms)) != len(arms):
            raise ValueError("Specify each free limb once")
        schedule = times[sel]

        def geometry(tick):
            pose = motion(tick)
            J, R = pose["joints"], pose["rotations"]
            return J, R, *skin_motion_jacobian(J, R, packet["parents"], knees, arms)

        J, R, A, D, joints, prior, radius = geometry(schedule)
        free = np.any(A != 0, axis=(2, 3))
        if np.any(used[sel] & free):
            raise ValueError("Overlapping edits of one limb")
        used[sel] |= free
        c = len(prior)
        mid = None
        M, Y = [], []
        for e in evidence:
            k = e["state"] - sel[0]
            b = e["bones"]
            keep = ((k >= 1) & (k < n - 2) & (e["winding"] > 0.54)
                    & (e["depth"] < spec.get("max_depth_m", .030)) & (b.max(1) < 22))
            if not keep.any():
                continue
            s = k[keep]
            a, d = b[keep].T
            frac = float(e["interval_fraction"])
            if frac and mid is None:
                mid = geometry((schedule[:-1] + schedule[1:]) * 0.5)
            pos, rot, ang, mov = mid[:4] if frac else (J, R, A, D)
            x = pos[s, a] + np.einsum("nij,nj->ni", rot[s, a], e["local"][keep, 0])
            normal = np.einsum("nij,nj->ni", rot[s, d], e["normal"][keep])

            # Both angular moment arms end at x. This includes the change
            # of the target triangle normal as the target bone rotates.
            def velocity(idx):
                return mov[s, idx] + np.cross(ang[s, idx], (x - pos[s, idx])[:, None, :])

            gap = np.einsum("nci,ni->nc", velocity(a) - velocity(d), normal)
            block = np.zeros((len(s), n, c))
            rows = np.arange(len(s))
            block[rows, s] = gap * (1.0 - frac)
            if frac:
                block[rows, s + 1] = gap * frac
            M.append(block.reshape(len(s), -1))
            Y.append(e["depth"][keep] - spec.get("allow_m", 0.004))

        if not M:
            raise ValueError("No signed witnesses in this window")
        M = np.vstack(M)
        Y = np.concatenate(Y)
        influence = np.linalg.norm(M, axis=1) > 1.0e-6
        sigma = spec.get("sigma_m", 0.002)
        H = M[influence] / sigma
        depth = Y[influence] / sigma
        if not len(depth):
            raise ValueError("Free limb cannot affect these contacts")
        # Project the actual joint changes through the exposure cameras.
        # A second camera on the same motion state adds another image term.
        visible = np.isin(motion.motion_axis.row_to_state, sel) & np.isin(
            np.arange(len(track.frame)), motion.motion_axis.sample_rows
        )
        rows = np.flatnonzero(visible)
        ii = motion.motion_axis.row_to_state[rows] - sel[0]
        x = J[ii[:, None], joints]
        cam = track.c[rows]
        P = np.stack(
            [
                (pf.optical_batch(cam, x + u) - pf.optical_batch(cam, x - u)) / 0.0004
                for u in np.eye(3) * 0.0002
            ],
            axis=-1,
        )
        D3 = D[:, joints]
        uv = np.einsum("nsji,nsdi->nsjd", P, D3[ii])
        pixel = np.zeros((n, c, c))
        np.add.at(pixel, ii, np.einsum("nsja,nsjb->nab", uv, uv))
        physical = D3 / radius[None, :, None, None]
        penalty = np.einsum("nsaj,nsbj->nab", physical, physical)
        penalty += pixel / spec.get("pixel_sigma", 3.0) ** 2
        penalty += np.diag(prior**-2)
        seq = np.eye(n)
        v = np.diff(seq, axis=0)
        acc = np.diff(v, axis=0)
        temporal = (v.T @ v) / 0.65**2 + (acc.T @ acc) / 0.26**2
        Q = np.kron(temporal, np.diag(prior**-2))
        for i in range(n):
            r = slice(i * c, (i + 1) * c)
            Q[r, r] += penalty[i]
        active = slice(2 * c, -2 * c)
        Q = Q[active, active]
        H = H[:, active]

        def energy(x):
            d = np.minimum(H @ x - depth, 0.0)
            y = Q @ x
            return 0.5 * (x @ y + d @ d), y + H.T @ d

        limit = spec.get("radians", 0.155)
        fit = minimize(
            energy,
            np.zeros((n - 4) * c),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-limit, limit)] * ((n - 4) * c),
            options={"maxiter": 450, "ftol": 1.0e-11, "maxcor": 16},
        )
        if not np.isfinite(fit.fun) or fit.fun > energy(np.zeros_like(fit.x))[0] + 1.0e-6:
            raise ValueError("Surface relief did not improve its objective")
        params = np.pad(fit.x.reshape(n - 4, c), ((2, 2), (0, 0)))
        step = np.einsum("nbdi,nd->nbi", A, params)
        delta[sel] += step
        history.append(
            dict(
                frames=[int(frames[sel[0]]), int(frames[sel[-1]])],
                count=len(depth),
                initial=float(energy(np.zeros_like(fit.x))[0]),
                final=float(fit.fun),
                max_radians=float(norm(step).max()),
                iterations=int(fit.nit),
                converged=bool(fit.success),
                projected_motion_px=float(norm(np.einsum("nsjd,nd->nsj", uv, params[ii])).max()),
            )
        )
    return dict(rotvec=delta, pivot=np.zeros(len(delta), dtype=np.int64)), history


def finish_relief(track, packet, change):
    """Change limb poses without moving either ankle or the pelvis at the knots."""
    from .programme_world_motion import ProgrammeMotion

    if set(change) != {"rotvec", "pivot"} or not np.isfinite(change["rotvec"]).all():
        raise ValueError("Unexpected relief parameters")
    before = ProgrammeMotion.from_exposures(track, packet)
    a = before(before.times)
    result = apply_detail(track, packet, change)
    np.testing.assert_allclose(result["pelvis_world_m"], packet["pelvis_world_m"], rtol=0, atol=1.0e-8)
    result["pelvis_world_m"] = packet["pelvis_world_m"].copy()
    after = ProgrammeMotion.from_exposures(track, result)
    b = after(after.times)
    for key in ("joints", "rotations"):
        np.testing.assert_allclose(a[key][:, 7:9], b[key][:, 7:9], rtol=0, atol=1.0e-8)
    return result


def glide_offsets(track, packet, eligible, protected, *, max_mm=6.0, damping=0.22, smooth=0.33,
                  directional_reach=False):
    """Solve small horizontal offsets on travelling support, at fixed blade attitude.

    The displacement of one physical steel point is linear in the two
    endpoint shifts at a fixed midpoint orientation. Evaluate the latter
    with the actual FK interpolator. Keep ineligible feet, cuts, contact
    locks and near-full leg extension out of the solve.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    from .programme_world_motion import ProgrammeMotion

    kin = blade_motion(track, packet, subdivisions=1)
    h = kin["height_mm"]
    if (
        np.shape(eligible) != kin["eligible"].shape or np.shape(protected) != h.shape
        or not np.all(np.isfinite([max_mm, damping, smooth])) or min(max_mm, damping, smooth) <= 0
    ):
        raise ValueError("Invalid glide selection or scales")
    contact = np.abs(h) < 3.0
    live = np.asarray(eligible, bool) & kin["pair"][:, None] & contact[1:] & contact[:-1]
    mo = ProgrammeMotion.from_exposures(track, packet)
    state = mo(mo.times)
    j = state["joints"]
    reach = norm(j[:, 1:3] - j[:, 4:6]) + norm(j[:, 4:6] - j[:, 7:9])
    slack = reach - norm(j[:, 1:3] - j[:, 7:9])
    enabled = np.zeros_like(h, bool)
    same = (kin["pair"][1:] & kin["pair"][:-1])[:, None]
    enabled[1:-1] = (live[1:] | live[:-1]) & same
    enabled &= ~np.asarray(protected, bool) & (slack > 0.0004)
    out = np.zeros_like(j[:, 7:9])
    rows, foot = np.where(live & (enabled[:-1] | enabled[1:]))
    if not rows.size:
        return out
    mid = mo((mo.times[rows] + mo.times[rows + 1]) / 2)
    n = (mid["rotations"][np.arange(len(rows)), 7 + foot] @ packet["shoe_mount_basis"][foot])[:, :2, 1]
    n /= np.maximum(norm(n)[:, None], 1.0e-12)
    # Two horizontal components per free knot. Dampen rapid changes of the
    # correction, with zero boundary displacement outside the editable set.
    ids = np.full(h.shape, -1, int)
    count = int(enabled.sum())
    ids[enabled] = np.arange(count)
    col = np.stack([ids[rows, foot], ids[rows + 1, foot]], 1)
    cols = col[:, :, None] * 2 + np.arange(2)
    ij = [np.broadcast_to(np.arange(len(rows))[:, None, None], cols.shape), cols,
          np.stack([-n, n], 1)]
    row, side = np.where(same & (enabled[:-2] | enabled[1:-1] | enabled[2:]))
    ri = len(rows) + 2 * np.arange(len(row))[:, None, None] + np.arange(2)
    ci = 2 * ids[row[:, None] + np.arange(3), side[:, None], None] + np.arange(2)
    i, k, v = [np.r_[a.ravel(), np.broadcast_to(b, ci.shape).ravel()] for a, b in zip(
        ij, (ri, ci, smooth * np.array([1.0, -2.0, 1.0])[None, :, None]))]
    keep = k >= 0
    mat = coo_matrix((v[keep], (i[keep], k[keep])), shape=(len(rows) + 2 * len(row), 2 * count)).tocsr()
    rhs = np.r_[-kin["side_mm"][rows, foot], np.zeros(2 * len(row))]
    d = lsqr(mat, rhs, damp=damping, atol=1.0e-10, btol=1.0e-10)[0].reshape(-1, 2) * 0.001
    limit = np.minimum(slack[enabled] - 0.0003, max_mm * 0.001)
    if directional_reach:
        # Intersect a horizontal ray with the leg's reach sphere. A nearly
        # straight knee may allow a larger correction towards the hip than
        # the isotropic bound, while keeping the same extension reserve.
        relative = (j[:, 7:9]-j[:, 1:3])[enabled]
        along = (relative[:, :2]*d).sum(-1)/np.maximum(norm(d),1.e-12)
        room = (reach[enabled]-.0003)**2-(relative**2).sum(-1)
        limit = np.minimum(max_mm*.001, np.sqrt(np.maximum(0., along**2+room))-along)
    out[enabled, :2] = d * np.minimum(1.0, limit / np.maximum(norm(d), 1.0e-12))[:, None]
    return out


def glide_tangents(track, packet, eligible, *, samples=8, reg=0.012, limit=0.60, reviewed=None):
    """Adjust only support-leg tangents to reduce lateral velocity within exposures."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    from .programme_world_motion import ProgrammeMotion

    if not isinstance(samples, int) or samples < 2 or reg <= 0 or limit <= 0:
        raise ValueError("Expected positive regularization, rate limit and at least two samples")
    kin = blade_motion(track, packet, subdivisions=samples)
    motion = ProgrammeMotion.from_exposures(track, packet)
    if np.shape(eligible) != kin["eligible"].shape:
        raise ValueError("Reference support must match both feet and the motion clock")
    use = eligible & kin["eligible"]
    if reviewed is not None:
        if np.shape(reviewed) != use.shape:
            raise ValueError("Reviewed contact must be aligned to motion intervals")
        contact = np.abs(kin["height_mm"]) < 3.0
        use |= reviewed & kin["pair"][:, None] & contact[:-1] & contact[1:]
    common = (use[:-1] | use[1:]) & (kin["pair"][1:] & kin["pair"][:-1])[:, None]
    allowed = np.zeros_like(kin["height_mm"], bool)
    allowed[1:-1] = common
    active = np.where(allowed)
    if not len(active[0]):
        return packet
    keys = np.full_like(allowed, -1, int)
    keys[active] = np.arange(len(active[0]))
    base = motion(motion.times)
    J = base["joints"]
    R = base["rotations"]
    path = kin["xyz"][:, :, 2, :2] - kin["xyz"][:, :, 0, :2]
    tangent = path / norm(path)[:, :, None].clip(1.0e-9)
    N = np.stack([-tangent[:, :, 1], tangent[:, :, 0]], -1)
    row, side = np.where(use)
    ii = keys[row, side]
    jj = keys[row + 1, side]
    # The two derivative basis functions of a cubic Hermite segment.
    # Their finite differences convert knot velocities (m/s) into material
    # displacement (mm) over each subdivision. The shape is never refit.
    a = np.linspace(0.0, 1.0, samples + 1)
    m = np.diff(a * (1.0 - a) ** 2)
    n = np.diff(-a * a * (1.0 - a))
    scale = np.diff(kin["motion_ns"])[row] * 1.0e-6
    rr = np.arange(len(row) * samples).reshape(len(row), samples)

    def entry(col, vec):
        good = col >= 0
        return rr[good].ravel(), np.repeat(col[good], samples), (scale[good, None] * vec).ravel()

    I, K, W = [np.r_[u, v] for u, v in zip(entry(ii, m), entry(jj, n))]
    mat = coo_matrix((W, (I, K)), shape=(rr.size, len(active[0]))).tocsr()
    target = -kin["signed_sub_mm"][:, row, side].T.ravel()
    dv = lsqr(mat, target, damp=40.0 * (reg / samples) ** 0.5, atol=1.0e-10, btol=1.0e-10)[0]
    # A horizontal correction at the stationary ankle relative to the pelvis.
    i, k = active
    b = J[i, 4 + k] - J[i, 1 + k]
    c = J[i, 7 + k] - J[i, 4 + k]
    M = np.concatenate([np.cross(np.eye(3)[None, :, :], d[:, None, :]) for d in (b, c)], axis=1).transpose(
        0, 2, 1
    )
    vec = np.c_[N[i, k] * dv[:, None], np.zeros(len(dv))]
    rate = (np.linalg.pinv(M, rcond=1.0e-7) @ vec[..., None]).reshape(-1, 2, 3)
    local = np.stack((rate[:, 0], rate[:, 1] - rate[:, 0], -rate[:, 1]), axis=1)
    # Relative rotations are expressed in the child's axes.
    local = (local[:, :, None, :] @ R[i[:, None], k[:, None] + [1, 4, 7]])[:, :, 0]
    local *= np.minimum(1.0, limit / np.maximum(norm(local).max(axis=1), 1.0e-9))[:, None, None]
    rates = np.array(packet.get("stance_local_rate_rad_s", np.zeros((len(allowed), 6, 3))), copy=True)
    rates[i[:, None], k[:, None] + [0, 2, 4]] += local
    return dict(packet, stance_local_rate_rad_s=rates)


def crossed_arm_ownership(track, owner, switches, frames):
    """Record accepted upper-limb reassignments. Preserve repeated images of the same exposure."""
    if not switches:
        return owner
    result = np.asarray(owner).copy()
    if len(result) != len(track.frame):
        raise ValueError("Arm assignments do not match the source timeline")
    seen = set()
    for mark in switches:
        pick = (track.frame == mark["frame"]) & (track.pts == mark["pts"])
        if not pick.any() or not frames[0] <= mark["frame"] <= frames[-1]:
            raise ValueError("Invalid reviewed arm exposure")
        row = int(np.flatnonzero(pick).item())
        group = track.exposure_frame == track.exposure_frame[row]
        joint = {"shoulder": 5, "elbow": 7, "wrist": 9}[mark["joint"]]
        key = int(track.exposure_frame[row]), joint
        if key in seen:
            raise ValueError("Conflicting arm assignments")
        seen.add(key)
        a = result[group, joint : joint + 2].copy()
        if not np.all(np.sort(a, axis=-1) == np.arange(joint, joint + 2)):
            raise ValueError("Ambiguous arm labels require separate observations")
        result[group, joint : joint + 2] = a[:, ::-1]
    return result


def fit_arm_crossing(track, packet, pose, spec, device="cpu"):
    """Fit both free arms through an occlusion, with visibility and clearance at subframes.

    Source hints are absolute pixels with one standard deviation. The motion prior
    only bridges the interior of a bracket, preserving the surrounding gesture.
    """
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_motion import ProgrammeMotion, quat_matrices

    a, d = ef.support_frame(track, spec)
    ids = np.arange(a, d + 1)
    rows = ef.primary(track)[ids]
    nf = len(ids)
    f = track.frame[rows]
    pts = track.pts[rows]
    m = ProgrammeMotion.from_exposures(track, packet)
    if nf < 9 or not np.allclose(np.diff(m.times[ids]), 0.04):
        raise ValueError("Expected an uninterrupted 25 Hz arm gesture")
    if [int(f[0]), int(f[-1])] != list(spec["frame_range"]):
        raise ValueError("Source frame and PTS brackets disagree")

    def T(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    b = np.array([[13, 16, 18, 20], [14, 17, 19, 21]])
    src = m(m.times[ids])
    J, R = src["joints"], src["rotations"]
    base = quat_matrices(packet["local_quaternion"][ids][:, b])
    seed = base.copy()
    visible = np.ones((nf, 2, 4))

    def index(frame):
        return int(np.flatnonzero(f == frame).item())

    for arm, first, last, *args in spec["brackets"]:
        i, j = index(first), index(last)
        if i >= j:
            raise ValueError("Empty occlusion")
        h = "LR".index(arm)
        visible[i + 1 : j, h, 1:] = args[0] if args else 0.045
        for k in range(1, 4):
            seed[i + 1 : j, h, k] = Slerp([i, j], Rotation.from_matrix(base[[i, j], h, k]))(
                np.arange(i + 1, j)
            ).as_matrix()
    blend = spec.get("bridge", 1.0)
    if not 0.0 <= blend <= 1.0:
        raise ValueError("Invalid occlusion weight")
    if blend != 1.0:
        twist = Rotation.from_matrix((seed @ base.swapaxes(-1, -2)).reshape(-1, 3, 3)).as_rotvec()
        seed = Rotation.from_rotvec(blend * twist).as_matrix().reshape(base.shape) @ base
    start = T(seed)
    prior = T(base)
    axes = T(R[:, 9])[:, None]
    origin = T(J[:, 9])[:, None]
    links = T(packet["rest"][b] - packet["rest"][packet["parents"][b]])
    hand = np.array([[25, 26, 28, 29, 31, 32, 34, 35, 37, 38], [40, 41, 43, 44, 46, 47, 49, 50, 52, 53]])
    palm = T((J[:, hand] - J[:, 20:22, None]) @ R[:, 20:22])
    upper = T(J[:, [6, 9, 12, 15]])
    ray = track.c[rows, :3] - J[:, 9]
    rays = T(ray / norm(ray)[:, None])
    points = J[:, np.r_[16:22, 26, 41]]
    uv = pf.optical_batch(track.c[rows], points)
    jac = T(
        np.stack(
            [
                (pf.optical_batch(track.c[rows], points + h) - pf.optical_batch(track.c[rows], points - h))
                / 0.0004
                for h in np.eye(3) * 0.0002
            ],
            -1,
        )
    )
    np.testing.assert_array_equal(track.frame, pose["frame"])
    np.testing.assert_array_equal(track.pts, pose["pts"])
    switches = spec.get("switches", [])
    assoc = crossed_arm_ownership(track, packet["key_association"], switches, spec["frame_range"])
    perm = assoc[rows, 5:11]
    if not np.all(np.sort(perm, axis=1) == np.arange(5, 11)):
        raise ValueError("Expected distinct upper-limb labels")
    obs = pose["whole"][rows[:, None], np.argsort(perm, axis=1) + 5]
    diff = T(np.nan_to_num(obs[:, :, :2] - uv[:, :6]))
    conf = T(np.nan_to_num(obs[:, :, 2]) ** 2 * visible[:, :, 1:].transpose(0, 2, 1).reshape(nf, 6))
    hint = np.zeros_like(uv)
    precision = np.zeros_like(uv)
    for mark in spec.get("guides", []):
        u = index(mark["frame"])
        if pts[u] != mark["pts"]:
            raise ValueError("Incorrect guide PTS")
        j = int(np.flatnonzero(np.r_[16:22, 26, 41] == mark["bone"]).item())
        hint[u, j] = mark["uv"] - uv[u, j]
        precision[u, j] = 1.0 / np.asarray(mark["sigma_px"])
    guide = T(hint)
    inv = T(precision)
    ref = T(points)
    weights = T(visible)
    taper = np.clip(np.minimum(np.arange(nf), np.arange(nf)[::-1]) / 3, 0, 1)
    taper = T(taper**2 * (3 - 2 * taper))[:, None, None, None]
    x = torch.nn.Parameter(T(np.zeros((nf, 2, 4, 3))))
    frac = T(np.linspace(0.2, 1, 6))[None, None, :, None]
    radii = T(
        [0.037, 0.037, 0.036, 0.035, 0.035, 0.035, 0.034, 0.033, 0.032, 0.031, 0.029, 0.026] + [0.016] * 10
    )
    depth = []
    for h, l, r, gap in spec.get("order", []):
        depth.append(("LR".index(h), slice(index(l), index(r) + 1), gap))

    def states(v):
        return torch.cat(
            [v, (v[1:] + v[:-1]) * 0.5, v[1:] * 0.25 + v[:-1] * 0.75, v[1:] * 0.75 + v[:-1] * 0.25]
        )

    def loss(scale):
        U = axis_angle_to_matrix(x * taper) @ start
        Q = axes
        P = origin
        joints = []
        for k in range(4):
            P = P + (Q @ links[:, k, :, None])[..., 0]
            Q = Q @ U[:, :, k]
            joints.append(P)
        sh, el, wr = joints[1:]
        ha = wr[:, :, None] + palm @ Q.transpose(-1, -2)
        world = torch.cat([sh, el, wr, ha[:, :, 1]], 1)
        delta = (jac @ (world - ref)[..., None]).squeeze(-1)
        de = (delta[:, :6] - diff).square().sum(-1)
        image = (conf * torch.log1p(de / (6 * 6)) * 4.0).sum() * spec.get("source_weight", 1.0) + (
            ((delta - guide) * inv) ** 2
        ).sum()
        amp = ((U - prior).square().sum((-1, -2)) * T([12.0, 1.3, 0.88, 0.65]) * (0.12 + weights)).sum()
        speed = (U[1:] - U[:-1]).square().sum()
        jerk = (U[2:] + U[:-2] - 2 * U[1:-1]).square().sum()
        p = world - origin
        acc = ((p[2:] + p[:-2] - 2 * p[1:-1]) / 0.04).square().sum()
        restraint = (speed * 1.4 + jerk * 9 + acc * 0.9) * spec.get("rate_weight", 1.0) + amp * spec.get(
            "pose_weight", 1.0
        )
        # Adjacent capsules on each arm include the palm and all five digits.
        rods = torch.cat(
            [
                sh[:, :, None] * (1 - frac) + el[:, :, None] * frac,
                el[:, :, None] * (1 - frac) + wr[:, :, None] * frac,
                ha,
            ],
            2,
        )
        both = states(rods)
        inter = (
            torch.cdist(both[:, 0], both[:, 1], compute_mode="donot_use_mm_for_euclid_dist")
            - radii[None, :]
            - radii[:, None]
        )
        trunk = states(upper)
        sep = torch.cdist(both[:, :, 6:].flatten(1, 2), trunk, compute_mode="donot_use_mm_for_euclid_dist")
        sep = sep - T([0.096, 0.102, 0.08, 0.093]) - radii[6:].repeat(2)[:, None]
        guard = (inter.clamp_max(0).square().sum((1, 2)) + sep.clamp_max(0).square().sum((1, 2))).sum() * 0.25
        for h, s, gap in depth:
            vx = world[s, 4 + h] - world[s, 5 - h]
            forward = (vx * rays[s]).sum(-1)
            guard = guard + 0.15 * ((forward - gap).clamp_max(0) ** 2).sum()
        return image + restraint + guard / scale**2, U

    trace = []
    for scale in (0.027, 0.009, 0.002):
        opt = torch.optim.LBFGS([x], lr=0.96, max_iter=145, history_size=24, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            val, _ = loss(scale)
            val.backward()
            return val

        old = opt.step(closure)
        new, U = loss(scale)
        trace.append([float(old.detach()), float(new.detach())])
    rot = U.detach().cpu().numpy() @ base.swapaxes(-1, -2)
    delta = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(nf, 2, 4, 3)
    arcs = []
    for h in [0, 1]:
        arcs.append(
            dict(
                hand="LR"[h],
                chain="shoulder",
                frame_range=spec["frame_range"],
                pts_range=spec["pts_range"],
                center_after_first=np.arange(1, nf - 1).tolist(),
                radius_states=[1.0] * (nf - 2),
                local_rotation_rad=delta[1:-1, h].tolist(),
                source="paired_arm_crossing",
            )
        )
    if switches:
        arcs[0]["switches"] = switches
    return arcs, trace


def hand_passages(track, packet, passages):
    """Replay fitted forearm and wrist arcs outside the registered blade holds.

    The offsets live in the parent bone frames. Support is measured on the
    motion clock, with both source frame and integer PTS checked at either end.
    """
    if not passages:
        return packet
    from .exposure_body_fit import support_frame

    quat = packet["local_quaternion"].copy()
    frames = track.frame[ef.primary(track)]
    for entry in passages:
        first, last = support_frame(track, entry)
        np.testing.assert_array_equal(frames[[first, last]], entry["frame_range"])
        center = np.asarray(entry["center_after_first"], float)
        radius = np.asarray(entry["radius_states"], float)
        delta = np.asarray(entry["local_rotation_rad"], float)
        chain = entry.get("chain", "forearm")
        joint_ids = {"forearm": [18, 20], "arm": [16, 18, 20], "shoulder": [13, 16, 18, 20]}.get(chain)
        if joint_ids is None:
            raise ValueError("Unknown arm chain")
        width = len(joint_ids)
        if center.ndim != 1 or radius.shape != center.shape or delta.shape != (len(center), width, 3):
            raise ValueError("Expected one rotation per arm joint and arc")
        if not np.isfinite(delta).all() or not (radius > 0).all():
            raise ValueError("Invalid arm correction")
        if not ((center >= radius) & (center + radius <= last - first)).all():
            raise ValueError("Incomplete arm arc")
        ii = np.arange(first, last + 1)
        phase = np.clip((ii[:, None] - first - center) / radius, -1, 1)
        weights = 0.5 + 0.5 * np.cos(phase * np.pi)
        change = (weights @ delta.reshape(len(center), 3 * width)).reshape(-1, width, 3)
        use = np.any(change != 0, axis=(1, 2))
        jj = np.array(joint_ids) + "LR".index(entry["hand"])
        original = quat[ii[use, None], jj].reshape(-1, 4)
        correction = Rotation.from_rotvec(change[use].reshape(-1, 3))
        updated = (correction * Rotation.from_quat(original)).as_quat()
        updated *= np.where((original * updated).sum(1, keepdims=True) >= 0, 1, -1)
        quat[ii[use, None], jj] = updated.reshape(-1, width, 4)
    if np.any((quat[1:] * quat[:-1]).sum(-1) <= 0):
        raise ValueError("Discontinuous arm quaternion")
    result = dict(packet, local_quaternion=quat, hand_passages_json=json.dumps(passages))
    for entry in passages:
        if entry.get("switches"):
            result["key_association"] = crossed_arm_ownership(
                track, result["key_association"], entry["switches"], entry["frame_range"]
            )
    return result


def separating_axes(gear):
    """Return separating directions and signed supporting-plane gaps in metres."""
    from scipy.optimize import minimize

    dirs = []
    gaps = []
    for g in gear:
        gap = g[1].mean(0) - g[0].mean(0)
        if norm(gap) < 1.0e-10:
            raise ValueError("Coincident footwear centres require an initial direction")

        def solve(x):
            delta = g[1, (g[1] @ x).argmin()] - g[0, (g[0] @ x).argmax()]
            return -x @ delta, -delta

        x = minimize(
            solve,
            gap / norm(gap),
            jac=True,
            method="SLSQP",
            constraints=[dict(type="eq", fun=lambda x: x @ x - 1, jac=lambda x: 2 * x)],
            options=dict(ftol=1e-9),
        ).x
        dirs.append(x)
        gaps.append(-solve(x)[0])
    return np.asarray(dirs).reshape(-1, 3), np.asarray(gaps)


def visible_rim_vertex(upper_local, basis, anchor, lip, length, view):
    """Select the near leather edge at the filmed quarter-length station.

    The rear seam and tongue end sit below the open upper rim. They are
    useful for constraining the shin, but their midpoint is not a filmed
    lip landmark. Determine the ring on the neutral last, then sample the
    same vertex on the posed leather. The two lip nodes are 3 (+Y), 4 (-Y).
    """
    if lip < 2 or len(upper_local) < 6 * (lip + 1) or length <= 0:
        raise ValueError("Invalid open-boot topology")
    stations = np.arange(1, lip)
    center = 0.5 * (upper_local[6 * stations + 3] + upper_local[6 * stations + 4])
    x = (center @ basis)[:, 0] + anchor[0]
    ring = int(stations[np.argmin(abs(x - 0.27 * length))])
    return 6 * ring + (3 if view @ basis[:, 1] >= 0 else 4)


def offset_ankles(track, packet, delta):
    """Transport knee planes, keeping the root and both rigid blade attitudes.

    Offsets are SI vectors at the actual motion knots. Any correction for
    floor penetration *between* those knots has to be recomputed afterwards.
    """
    from . import programme_world_motion as wm
    from .continuous_skate_mount import move_ankle_endpoints
    from .programme_skate_assembly import refresh_shin_flex

    q = packet["local_quaternion"].copy()
    if delta.shape != (len(q), 2, 3) or not np.all(np.isfinite(delta)):
        raise ValueError("Expected two finite displacements per independent state")
    clean = {k: v for k, v in packet.items() if not k.startswith("stance_ik_curve_")}
    changed = np.flatnonzero(np.any(delta != 0, axis=(1, 2)))
    if not len(changed):
        return clean
    legs = np.array([1, 2, 4, 5, 7, 8])
    bones = (packet["rest"][legs] - packet["rest"][packet["parents"][legs]]).reshape(3, 2, 3)
    a = wm.ProgrammeMotion.from_exposures(track, clean)
    before = a(a.times[changed])
    V = wm.quat_matrices(q)
    move_ankle_endpoints(V, legs, changed, delta[changed], bones)
    qr = wm.make_quat(V[changed][:, legs])
    old = q[changed[:, None], legs]
    qr *= np.where((qr * old).sum(-1, keepdims=True) < 0, -1, 1)
    active = np.tile(np.any(delta[changed] != 0, axis=2), (1, 3))
    q[changed[:, None], legs] = np.where(active[:, :, None], qr, old)
    if np.any((q[1:] * q[:-1]).sum(-1) <= 0):
        raise ValueError("Ankle clearance would cross a rotation discontinuity")
    result = refresh_shin_flex(dict(clean, local_quaternion=q))
    b = wm.ProgrammeMotion.from_exposures(track, result)
    after = b(b.times[changed])
    np.testing.assert_allclose(
        after["joints"][:, 7:9], before["joints"][:, 7:9] + delta[changed], atol=3.0e-7, rtol=0.0
    )
    np.testing.assert_allclose(after["rotations"][:, 7:9], before["rotations"][:, 7:9], atol=3.0e-7, rtol=0.0)
    return result


def clearance_shift(times, joints, boot, height, rays, index, normals, distance, *, bound_mm=45.0):
    """Least-change displacement on a short motion interval, in millimetres.

    Each witness is a signed supporting plane at a fractional motion index.
    Linear interpolation is only a local model. The actual Hermite motion,
    shoe opening, contact patches and triangle intersections are checked
    again by the caller. An on-ice skate keeps its height, and is expensive
    to move across its edge or in the image plane.
    """
    from scipy.optimize import minimize

    n = len(times)
    dt = np.diff(times)
    if n < 3 or np.any(dt <= 0) or not np.all(np.isfinite(dt)):
        raise ValueError("Need a strictly increasing motion interval")
    contact = height < 0.005
    fixed = np.zeros((n, 2, 3), bool)
    fixed[[0, -1]] = True
    fixed[:, :, 2] |= contact
    free = ~fixed.ravel()
    basis = np.eye(n * 6)[:, free].reshape(n, 2, 3, -1)
    cols = int(free.sum())
    rel = (joints[:, 7:9] - joints[:, 1:3]) * 1.0e3
    reach = 1.0e3 * (norm(joints[:, 4:6] - joints[:, 1:3]) + norm(joints[:, 7:9] - joints[:, 4:6]))
    # Work in mm throughout the solver. Avoid pushing shallow knees into
    # the straight singularity and let already straight legs bend inward.
    axis = rel / np.maximum(norm(rel)[:, :, None], 1.0e-6)
    along = (basis * axis[:, :, :, None]).sum(2)
    slack = np.maximum(0.0, reach - norm(rel))
    sigma = np.where(contact, 5.0, 14.0)
    proj = basis - rays[..., None] * np.sum(basis * rays[..., None], axis=2, keepdims=True)
    u = np.diff(basis, axis=0) * (0.04 / dt)[:, None, None, None]
    acc = np.diff(u, axis=0) * (0.08 / (dt[1:] + dt[:-1]))[:, None, None, None]
    side = boot[:-1, :, :2, 1] + boot[1:, :, :2, 1]
    side /= np.maximum(norm(side)[..., None], 1.0e-6)
    constrained = contact[:-1] & contact[1:]
    slide = (side[:, :, :, None] * u[:, :, :2]).sum(2)
    blocks = [
        basis / sigma[:, :, None, None],
        proj / 8.0,
        along / np.clip(1.25 + slack * 0.27, 1.25, 14.0)[:, :, None],
        u / np.where(constrained, 4.0, 8.0)[:, :, None, None],
        acc / np.where(contact[1:-1], 2.1, 4.0)[:, :, None, None],
        slide[constrained] / 1.3,
        u[[0, -1]] / 2.0,
    ]
    matrix = np.concatenate([x.reshape(-1, cols) for x in blocks])
    Q = matrix.T @ matrix
    if np.any(index < 0) or np.any(index > n - 1):
        raise ValueError("Witness is outside the fitted window")
    left = np.minimum(index.astype(int), n - 2)
    part = (index - left)[:, None, None, None]
    first = basis[left] * (1.0 - part) + basis[left + 1] * part
    G = ((first[:, 1] - first[:, 0]) * normals[..., None]).sum(1)
    M = basis[1:-1].reshape(-1, 3, cols)
    start = rel[1:-1].reshape(-1, 3)
    limit = (reach[1:-1] - 0.03 * np.minimum(slack[1:-1], 1.0)).ravel()

    def reach_margin(x):
        v = start + M @ x
        return (limit**2 - (v * v).sum(-1)) / (2.0 * limit)

    def grad(x):
        return -np.einsum("nij,ni->nj", M, start + M @ x) / limit[:, None]

    lower = np.full(fixed.shape, -bound_mm)
    lower[:, :, 2] = np.maximum(-bound_mm, 0.06 - height * 1.0e3)
    lower = np.minimum(lower, 0.0).ravel()[free]
    fit = minimize(
        lambda x: (0.5 * x @ (Q @ x), Q @ x),
        np.zeros(cols),
        jac=True,
        method="SLSQP",
        bounds=list(zip(lower, np.full(cols, bound_mm))),
        constraints=[
            dict(type="ineq", fun=lambda x: G @ x - distance, jac=lambda x: G),
            dict(type="ineq", fun=reach_margin, jac=grad),
        ],
        options=dict(maxiter=160, ftol=1.0e-9),
    )
    if np.min(G @ fit.x - distance) < -1.0e-4 or np.min(reach_margin(fit.x)) < -1.0e-4:
        raise ValueError("Cannot separate both blades within leg reach and displacement limit")
    return basis @ fit.x


def fit_footwear_clearance(
    track, packet, contacts, *, guard_m=0.0015, pad=5, rounds=5, samples=90, bound_mm=45.0
):
    """Separate actual crossing meshes on the motion clock with active planes.

    Return replayable endpoint changes and the trigger records. The full
    final sweep is independent of this proposal and includes bone axes,
    own boot interiors, other body parts and the recomputed floor curve.
    """
    from . import programme_clearance as pc
    from . import programme_world_motion as wm

    if guard_m < 0 or pad < 2 or rounds < 1 or samples < 1 or bound_mm <= 0.0:
        raise ValueError("Invalid clearance settings")
    mo = wm.ProgrammeMotion.from_exposures(track, packet)
    count = len(mo.times)
    dx = np.zeros((count, 2, 3))
    seen = []
    hits = np.unique(np.asarray(contacts, float))
    if not len(hits):
        return dx, seen
    if not np.all(np.isfinite(hits)) or hits.min() < 0 or hits.max() > count - 1:
        raise ValueError("Invalid fractional knot index")
    orig = mo(mo.times)
    j = orig["joints"]
    axes = orig["rotations"][:, 7:9] @ packet["shoe_mount_basis"]
    sight = j[:, 7:9] - track.c[ef.primary(track), None, :3]
    sight /= np.maximum(norm(sight)[..., None], 1.0e-6)
    height = ef.minima(packet, orig, sample_index=np.arange(count))[0][..., 2]
    trial = packet
    for it in range(rounds):
        groups = np.split(hits, np.flatnonzero(np.diff(hits) > 2 * (pad + 1)) + 1)
        windows = []
        for x in groups:
            start = max(0, int(x[0]) - pad)
            stop = min(count - 1, int(np.ceil(x[-1])) + pad)
            windows.append((start, stop))
            # Thin redundant contacts on one continuous surface, retaining
            # both ends and at least one witness per distinct short strike.
            # Retain both edges of *each* encounter, including a newly
            # detected strike inside a previously thinned sampling bin.
            scale = min(18 * 2**it, samples)
            bin_id = np.floor(x * scale)
            edges = np.diff(bin_id) > 0
            take = np.r_[True, edges]
            if it:
                take |= np.r_[edges, True]
            q = np.unique(np.r_[x[take], x[-1]])
            keep = slice(start, stop + 1)
            st = mo(np.interp(q, np.arange(count), mo.times))
            mesh = np.stack(
                [np.broadcast_to(v, (len(q), *v.shape[-2:])) for v, _ in pc.mesh_samples(trial, q)], axis=1
            )
            world = st["joints"][:, 7:9, None] + mesh @ st["rotations"][:, 7:9].swapaxes(-1, -2)
            normal, gap = separating_axes(world)
            v = dx[:, 1] - dx[:, 0]
            at = np.stack([np.interp(q, np.arange(count), col) for col in v.T], axis=1)
            rhs = np.sum(at * normal, axis=1) + guard_m - gap
            seen.append(
                dict(
                    iteration=it,
                    indices=q.tolist(),
                    gaps_m=gap.tolist(),
                    normals=normal.tolist(),
                    window=[start, stop],
                )
            )
            add = clearance_shift(
                mo.times[keep],
                j[keep],
                axes[keep],
                height[keep],
                sight[keep],
                q - start,
                normal,
                rhs * 1000.0,
                bound_mm=bound_mm,
            )
            dx[keep] = add * 0.001
        trial = offset_ankles(track, packet, dx)
        mo = wm.ProgrammeMotion.from_exposures(track, trial)
        active = hits
        hits = []
        for start, stop in windows:
            # Allow two extra knots for Hermite slopes at interval edges.
            report = pc.exposure_checks(
                track, trial, samples, start=max(0, start - 2), stop=min(count - 1, stop + 2)
            )
            hits.extend(report["hits"].get("both", ()))
        if not hits:
            return dx, seen
        # Keep previous planes active as a nearby strike becomes visible.
        # Otherwise the optimum for one end can undo the other in alternation.
        remaining = np.unique(hits)
        hits = np.union1d(active, remaining)
    raise ValueError(f"Residual inter-skate contact at {remaining[:6]}")


def arc_constraints(frames, opts):
    """Reviewed intervals are in source frames, independently for each boot."""
    ground = np.zeros((len(frames), 2), bool)
    for a, b, sides in opts["runs"]:
        if b < a or not sides:
            raise ValueError("Expected ordered contact endpoints and at least one foot")
        for foot in sides:
            ground[:, "LR".index(foot)] |= (frames >= a) & (frames <= b)

    def spans(key):
        flag = np.zeros(len(frames), bool)
        for a, b in opts.get(key, []):
            flag |= (frames >= a) & (frames <= b)
        return flag

    return ground, spans("smooth"), spans("focus"), spans("protected")


def transfer_masks(frames, pair, height, locked, plan):
    """Identify rolling contacts and uncertain lifts for a local two-boot solve.

    A rolling contact only constrains the bottom of the steel. A free endpoint
    may approach the ice again. No state is shared across a shot boundary.
    """
    frames = np.asarray(frames)
    if height.shape != (len(frames), 2) or pair.shape != (len(frames) - 1,):
        raise ValueError("Invalid contact time axis")
    masks = []
    for key in ("windows", "rolling", "release"):
        mask = np.zeros_like(height, dtype=bool)
        for start, end, sides in plan.get(key, ()):
            idx = np.flatnonzero((start <= frames) & (frames <= end))
            if not len(idx) or sides not in ("L", "R", "LR"):
                raise ValueError("Missing transfer interval or foot")
            if not np.all(pair[idx[:-1]]) or np.any(np.diff(idx) != 1):
                raise ValueError("Split the transfer at the camera cut")
            for side in sides:
                mask[idx, "LR".index(side)] = True
        masks.append(mask)
    active, roll, release = masks
    if np.any(roll & release) or np.any((roll | release) & (~active | locked)):
        raise ValueError("Transfer outside an editable window or conflicting contacts")
    if np.any(np.abs(height[roll]) > plan.get("capture_m", 0.065)):
        raise ValueError("Check the height of the proposed rolling contact")
    if np.any(release.any(1) & ~((roll | (height < 0.003)) & ~release).any(1)):
        raise ValueError("A release needs support on the other skate")
    return active & ~locked, roll, release


def combine_steel_profiles(track, packet, first, second, *, weight=0.6):
    """Retain the full search and add a second ridge read from the fitted mounting.

    Only the original search needs association to a physical foot. The second
    is indexed by fitted foot. The same image and station may contribute to
    both, so split their precision instead of counting two independent views.
    """
    if not 0.0 < weight < 1.0:
        raise ValueError("Invalid profile mixing weight")
    for key in ("source_sha256", "camera_sha256", "assembly_sha256"):
        if any(str(s[key]) != str(packet[key]) for s in (first, second)):
            raise ValueError("Stale steel evidence")
    ax = track.motion_axis()
    for s in (first, second):
        rows = s["row"]
        if (
            np.any(rows < 0)
            or np.any(rows >= len(track.pts))
            or not np.array_equal(s["pts"], track.pts[rows])
            or not np.array_equal(s["frame"], track.frame[rows])
            or not np.array_equal(s["motion_ns"], ax.time_ns[ax.row_to_state[rows]])
            or not np.isin(s["foot"], (0, 1)).all()
        ):
            raise ValueError("Unexpected exposure clock or foot")
        if not np.isfinite(s["weight"]).all() or (s["weight"] < 0).any():
            raise ValueError("Invalid steel weight")
    np.testing.assert_allclose(first["position"], second["position"], rtol=0, atol=1e-8)
    fields = ("row", "foot", "normal", "uv", "frame", "pts", "motion_ns")
    merged = {key: np.concatenate((first[key], second[key])) for key in fields}
    merged["position"] = first["position"]
    old, new = first["weight"], second["weight"]
    a, b = [s["row"].astype(np.int64) * 2 + s["foot"] for s in (first, second)]
    present = np.zeros((2 * len(track.pts), old.shape[1]), bool)
    present[b] = new > 0
    scale = np.where(present[a], 1.0 - weight, 1.0)
    merged["weight"] = np.concatenate((old * scale, new * weight))
    return merged


def travelling_edges(kin, active, release, *, speed_m_s=1.0, turn_deg_s=300.0):
    """Test each runner independently, including two-foot glides and the blade taking load.

    Use the same physical steel point and midpoint height as blade_motion. A
    pivot, lifted foot, camera cut or a gap across a flight ends the span.
    """
    height = kin["height_mm"]
    if active.shape != height.shape or release.shape != height.shape or min(speed_m_s, turn_deg_s) <= 0:
        raise ValueError("Invalid contact masks or thresholds")
    dt = np.diff(kin["motion_ns"])[:, None] * 1e-9
    if np.any(dt <= 0):
        raise ValueError("Expected increasing motion times")
    down = (np.abs(height) < 3.0) & ~release
    return (
        kin["pair"][:, None]
        & (active[1:] | active[:-1])
        & down[1:] & down[:-1]
        & (np.abs(kin["mid_height_mm"]) < 3.0)
        & (norm(kin["turn_deg"]) < turn_deg_s * dt)
        & (kin["delta_mm"][:, :, 1] > speed_m_s * dt * 1000.0)
    )


def fit_blade_paths(engine, packet, opts, device="cuda"):
    """Fit two continuous rigid blade paths and transported knee planes on the exposure clock."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_motion import ProgrammeMotion
    from .programme_skate_assembly import exposed_boot_vertices

    t = engine.t
    s = engine.s
    fs = engine.fs
    mo = ProgrammeMotion.from_exposures(t, packet)
    st = mo(mo.times)
    j = st["joints"]
    u = st["rotations"][:, 7:9]
    ankle = j[:, 7:9]
    basis = packet["shoe_mount_basis"]
    edge = packet["skate_edge_local_m"].mean(1)
    loc = edge[:, edge.shape[1] // 2]
    center = ankle + np.einsum("nfij,fj->nfi", u, loc)
    steel_id = np.unique(
        packet["skate_mesh_faces"][np.isin(packet["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])]
    )
    steel = packet["skate_mesh_local_m"][:, steel_id]
    h = ankle[..., 2] + np.einsum("nfi,fvi->nfv", u[:, :, 2], steel).min(2)
    ground, arc, focus, hold = arc_constraints(fs, opts)
    for spec in engine.cfg["grips"]:
        a, b = spec["approach_pts"]
        hold |= (t.pts[s] >= a - 120) & (t.pts[s] <= b + 120)
    landing_lock = np.zeros((len(fs), 2), bool)
    for spec in engine.cfg["flights"]:
        # In a measured landing rollout the first exposure *after* the
        # landing bracket may already be rolling off the toe pick.
        end = spec["landing_pts"][1]
        unlock = np.zeros(len(fs), bool)
        if opts.get("post_landing"):
            for lo, hi, foot, _ in opts.get("rolling_transfers", ()):
                if foot == spec["landing_foot"]:
                    unlock |= (fs >= lo) & (fs <= hi) & (t.pts[s] > end)
        if opts.get("read_landing"):
            touched = set(
                x["pts"] for x in opts.get("blade_endpoints", ()) if x["foot"] == spec["landing_foot"]
            )
            if end in touched:
                active = t.pts[s] == end
                if active.any() and np.max(np.abs(h[active, "LR".index(spec["landing_foot"])])) > 0.002:
                    raise ValueError("Landing read needs an existing ice contact")
                unlock |= active
        bracket = (t.pts[s] >= spec["takeoff_pts"][0] - 50) & (t.pts[s] <= end + 50)
        hold |= bracket & ~unlock
        if unlock.any():
            landing_lock[bracket & unlock, 1 - "LR".index(spec["landing_foot"])] = True
    sole = ef.minima(packet, st, sample_index=np.arange(len(fs)))[0][..., 2]
    good = sole >= h - 0.00001
    n = len(fs)
    nominal_ns = round(1_000_000_000 * float(t.motion_rate[1]) / float(t.motion_rate[0]))
    pair = (np.diff(mo.motion_axis.time_ns) == nominal_ns) & (t.shot[s[:-1]] == t.shot[s[1:]])
    hold[:-1] |= ~pair
    hold[1:] |= ~pair
    transfer = opts.get("transfer")
    flat_ground = ground
    if transfer:
        active, roll, release = transfer_masks(fs, pair, h, hold[:, None] | landing_lock, transfer)
        if np.any(ground & (~active | release)):
            raise ValueError("Conflicting flat and rolling schedules")
        ground = ground | roll
        # A previous excessive lean can put the outsole lower than the
        # runner. Allow an explicit rolling-contact review to correct that
        # pose, with an outsole clearance constraint in the solve below.
        good = good | roll
        active &= good
    if np.any(ground & (~good | hold[:, None] | landing_lock)):
        raise ValueError(
            (
                "Ground contact overlaps locked state",
                fs[(ground & (~good | hold[:, None] | landing_lock)).any(1)],
            )
        )
    ri, foot, points, uv, weight, sigma = engine.materials(packet)
    ki = mo.motion_axis.row_to_state[ri]
    rw = weight[:, 0].copy()
    # Preserve identity-reviewed material reads, including weak or occluded ones, with robust tails.
    cuffs = list(opts.get("cuff_windows", ()))
    if opts.get("focus_cuff"):
        cuffs.append(opts["focus_cuff"])
    mask = np.zeros(len(ri), bool)
    cuff_focus = np.zeros((len(fs), 2))
    for a, b, side0 in cuffs:
        k = "LR".index(side0)
        mask |= (t.frame[ri] >= a) & (t.frame[ri] <= b) & (foot == k)
        cuff_focus[(fs >= a - 3) & (fs <= b + 3), k] = 1.0
    ids = np.unique(packet["skate_mesh_faces"][packet["skate_mesh_parts"] == "upper"])
    lip = int(packet["skate_lip_index"])
    nr = int(packet["skate_upper_rings"])

    def material(k, f):
        v = exposed_boot_vertices(packet, k)[f, ids]
        return np.array(
            [(v[3] + v[6 * lip + 3]) / 2, v[6 * (nr - 2) : 6 * (nr - 1)].mean(0), *edge[f, [0, -1]]]
        )

    for i in np.flatnonzero(mask):
        if norm(material(ki[i], foot[i])[:2] - points[i]).min() < 1.0e-6:
            rw[i] = opts.get("cuff_strength", 13.0)
            sigma[i] = [1.7, 1.9] if norm(material(ki[i], foot[i])[0] - points[i]) < 1.0e-6 else [2, 2]
    added = []
    for point_id, (f, side, *pixel) in enumerate(opts["reads"]):
        r = int(np.flatnonzero(t.frame == f)[0])
        if int(t.pts[r]) != opts["read_pts"][point_id]:
            raise ValueError("Boot read is bound to a different source PTS")
        k = mo.motion_axis.row_to_state[r]
        a = "LR".index(side)
        for local, obs, wt in zip(material(k, a), np.asarray(pixel).reshape(-1, 2), [0.7, 1.6, 1.0, 1.3]):
            added.append((r, k, a, local, obs, wt, [3.0, 3.0]))
    for item in opts.get("blade_endpoints", ()):
        r = int(np.flatnonzero(t.frame == item["frame"])[0])
        if int(t.pts[r]) != item["pts"] or item["sigma_px"] <= 0:
            raise ValueError("Incorrect steel exposure")
        a = "LR".index(item["foot"])
        k = mo.motion_axis.row_to_state[r]
        tip = {"tail": 0, "front": -1}[item["region"]]
        local = edge[a, tip]
        added.append((r, k, a, local, item["uv"], item.get("weight", 1.35), [item["sigma_px"]] * 2))
    if added:
        ri, ki, foot, points, uv, rw, sigma = [
            np.concatenate([x, y]) for x, y in zip((ri, ki, foot, points, uv, rw, sigma), zip(*added))
        ]

    def T(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    def I(x):
        return torch.as_tensor(x, device=device, dtype=torch.long)

    def dot(x, y):
        return (x * y).sum(-1)

    def unit(x):
        return torch.nn.functional.normalize(x, dim=-1)

    def sq(x):
        return x.square().sum(-1)

    def robust(x, b=2.0):
        return 2 * b * b * (torch.sqrt(1.0 + x / (b * b)) - 1)

    def mv(M, v):
        return (M @ v.unsqueeze(-1)).squeeze(-1)

    web = load(engine.source / "web.npz")
    engine.reassign_steel(web)
    if opts.get("reacquired_steel"):
        extra = opts["reacquired_steel"]
        path = (engine.work / extra["file"]).resolve()
        if not path.is_relative_to(engine.work.resolve()) or digest(path) != extra["sha256"]:
            raise ValueError("Changed profile archive")
        second = load(path)
        if str(second["parameter_sha256"]) != extra["parameter_sha256"]:
            raise ValueError("Different ridge-search anchor")
        web = combine_steel_profiles(t, packet, web, second, weight=extra["mix"])
    rows, ii = np.nonzero(web["weight"] > 0)
    wk = web["foot"][rows].astype(int)
    wn = web["row"][rows]
    qr = mo.motion_axis.row_to_state[wn]
    web_loc = (web["position"] - packet["shoe_anchor_local_m"][:, None]) @ basis.transpose(0, 2, 1)
    web_point = T(web_loc[wk, ii])
    web_normal = T(web["normal"][rows, ii])
    web_uv = T(web["uv"][rows, ii])
    web_scale = T(web["weight"][rows, ii])
    wid = I(qr * 2 + wk)
    cam = T(t.c[ri])
    cR = T(Rotation.from_rotvec(t.c[ri, 3:6]).as_matrix())
    wc = T(t.c[wn])
    wr = T(Rotation.from_rotvec(t.c[wn, 3:6]).as_matrix())

    def project(p, cam=cam, cR=cR):
        x, y, w = mv(cR, p - cam[:, :3]).unbind(1)
        x = x / w
        y = y / w
        d = x.square() + y.square()
        m = 1 + d * (cam[:, 7] + d * (cam[:, 8] + d * cam[:, 11]))
        a = x * m + 2 * cam[:, 12] * x * y + cam[:, 13] * (d + 2 * x * x)
        b = y * m + cam[:, 12] * (d + 2 * y * y) + 2 * cam[:, 13] * x * y
        return torch.stack([a + cam[:, 15] * b, (1 + cam[:, 14]) * b], -1) * cam[:, 6:7] + cam[:, 9:11]

    mark = I(ki * 2 + foot)
    local = T(points)
    obs = T(uv)
    sig = T(sigma)
    scale = T(rw)
    observed = np.zeros((n, 2), bool)
    observed[ki, foot] = True
    if opts.get("visible_profiles", False):
        observed[qr, wk] = True
    live = good & ~hold[:, None] & (observed | (focus | arc)[:, None])
    live |= good & ~hold[:, None] & (h < 0.003)
    # In a knee slide the sole and an inclined steel edge can both approach
    # the ice. Keep the observed pitch, roll and height. Only adjust yaw
    # and horizontal trajectory on the explicitly reviewed intervals.
    inclined = None
    if opts.get("inclined_edges"):
        inclined = arc_constraints(fs, dict(runs=opts["inclined_edges"]))[0]
        if np.any(inclined & (ground | hold[:, None] | (h > 0.005) | (sole > 0.003))):
            raise ValueError("Inclined run requires a separate, unlocked ice contact")
        live |= inclined
        angular_axes = T(np.where(inclined[..., None], [0.0, 0.0, 1.0], 1.0))
    live &= ~landing_lock
    if transfer:
        live = active
    # Scale controls before L-BFGS. Work about a local rigid point to avoid coupling yaw and translation.
    focus2 = focus[:, None]
    large = arc[:, None] | focus2
    live_f = T(live)
    shift_scale = T(np.where(large, 0.016, 0.005)) * live_f
    spin_scale = T(np.where(large, 0.064, 0.026)) * live_f
    h0 = T(np.where(ground, 0.00006, h))
    free = T((h > 0.003) & ~ground) * live_f
    if transfer:
        free = T(((h > 0.003) | release) & ~ground) * live_f
    if inclined is not None:
        free *= T(~inclined)
    c = T(center)
    U = T(u)
    A = T(ankle)
    B = T(basis)
    L = T(loc)
    solid = T(steel - loc[:, None])
    if transfer:
        outsole_ids = np.unique(packet["skate_mesh_faces"][packet["skate_mesh_parts"] == "outsole"])
        outsole = T(packet["skate_mesh_local_m"][:, outsole_ids])
        sole_rows = tuple(I(v) for v in np.nonzero(active & (ground | (h < 0.015))))
    feet = I(np.arange(2))
    hip = T(j[:, 1:3])
    upper = T(j[:, 4:6] - j[:, 1:3])
    L1 = upper.norm(dim=-1)
    L2 = T(norm(j[:, 7:9] - j[:, 4:6]))
    axis0 = unit(A - hip)
    pole0 = unit(upper - axis0 * dot(upper, axis0)[..., None])
    reach0 = (L1 + L2 - (A - hip).norm(dim=-1)).clamp_min(0.0)
    beta = T(arc[:, None])
    glide = T(flat_ground)
    hot = T(focus2)
    sharpen = T(mask.tolist() + [False] * len(added)) * T(rw >= opts["cuff_strength"])
    fixed = T(pair[:-1] & pair[1:])[:, None]
    stable = (h < 0.003) & (h[:, ::-1] > 0.02)
    yaw_delta = np.einsum("nfij,nfij->nf", u[1:], u[:-1])
    cruise = (
        pair[:, None]
        & stable[:-1]
        & stable[1:]
        & (yaw_delta > 1 + 2 * np.cos(np.deg2rad(10)))
        & (norm(np.diff(center, axis=0)) > 0.040)
    )
    both = flat_ground[:-1] & flat_ground[1:] & pair[:, None]
    if transfer:
        # A change of load can roll over the toe pick or rotate in place.
        # Preserve the lateral constraint only on travelling, slowly turning blades.
        travel_pair = (yaw_delta > 1 + 2 * np.cos(np.deg2rad(12))) & (
            norm(np.diff(center[:, :, :2], axis=0)) > 0.040
        )
        both |= ground[:-1] & ground[1:] & pair[:, None] & travel_pair
        bridge = T(active[1:-1]) * fixed
    if inclined is not None:
        both |= inclined[:-1] & inclined[1:] & pair[:, None]
    for a, b, side0 in opts.get("pivots", []):
        k = "LR".index(side0)
        use = (fs[:-1] >= a) & (fs[1:] <= b) & pair
        if np.any(use & ((h[:-1, k] > 0.003) | (h[1:, k] > 0.003))):
            raise ValueError("Reviewed pivot lifts off ice")
        both[use, k] = True
    side = T(np.where(both, 1 / opts.get("side_scale", 0.0013), np.where(cruise, 1 / 0.00057, 0.0)))
    road = opts.get("glide_limits")
    reach_sigma = 0.0003
    if road:
        # Preserve entry/exit through a change of support. Both ends
        # must show a flat travelling blade. A pivot, toe pick, knee
        # slide, or shot boundary must be free to change the speed.
        low_edge = (u @ basis)[:, :, 2, 0]
        level = good & (h < 0.003) & (np.abs(low_edge) < 0.087)
        straight = (yaw_delta > 1 + 2 * np.cos(np.deg2rad(11))) & (
            norm(np.diff(center[:, :, :2], axis=0)) > 0.061
        )
        interval = level[1:] & level[:-1] & pair[:, None] & straight
        forward = T(interval[1:] & interval[:-1])
        locked = T(np.where(interval, 1.0, 0.0))
        for key in ("side_m", "reach_m", "step_m", "turn_rad"):
            if not 0.0 < road[key] < 0.2:
                raise ValueError("Invalid sliding contact scale")
    eff = T(np.where(large, 0.020, 0.004))
    aeff = T(np.where(large, 0.10, 0.029))
    keff = T(np.where(large, 0.040, 0.012))
    heff = T(np.where(large, 0.023, 0.005))
    travel = opts.get("travelling_edges")
    if travel:
        if not transfer or not (0 < travel["side_m"] < 0.01):
            raise ValueError("Independent edges require an active transfer window and lateral tolerance")
        initial = blade_motion(t, packet, subdivisions=1)
        moving = travelling_edges(initial, live, release, **travel["limits"])
        both |= moving
        side = torch.maximum(side, T(moving) / travel["side_m"])
        released = release[:-1] | release[1:]
        side *= T(~released)
        if road:
            locked *= T(~released)
            forward *= T(~(released[1:] | released[:-1]))
        steady = T(moving[:-1] & moving[1:]) * fixed
        # Keep a near-ice swing from being pulled down by the reflection
        # of the other boot. Leave explicitly reviewed new contacts free.
        clearance = T(np.where(ground, 0.0, np.clip(h, 0.0, 0.012)))
        release_weight = T(released)
        # A common horizontal displacement along the camera ray is poorly
        # determined from one image. Let the two legs move at different depths.
        relax = T(arc_constraints(fs, dict(runs=travel.get("depth_windows", [])))[0])
        eff = eff * (1 + 5.0 * relax)
        keff = keff * (1 + 2.5 * relax)
        aeff = aeff * (1 + 0.7 * relax)
    lower = T(j[:, 7:9] - j[:, 4:6])
    shin = T(st["rotations"][:, 4:6])
    cue = T(cuff_focus)
    tongue = None
    if opts.get("tongue"):
        limit = np.full((n, 2), np.inf)
        for lo, hi, side0, max_slope in opts["tongue"]:
            take = (fs >= lo) & (fs <= hi)
            if not take.any() or not 0 < max_slope < 1.5:
                raise ValueError("Invalid tongue clearance interval")
            limit[take, "LR".index(side0)] = max_slope
        tongue = T(np.where(np.isfinite(limit), limit, 2.0))
        tongue_active = T(np.isfinite(limit))
    transitions = []
    for start, end, side0, sigma in opts.get("rolling_transfers", ()):
        # Penalize a sudden change in horizontal speed through a reviewed
        # push-off or roll down the blade after a landing. Leave vertical
        # speed, direction, and toe pick rotation unconstrained here.
        idx = np.flatnonzero((fs >= start) & (fs <= end))
        foot_id = "LR".index(side0)
        if (
            not len(idx)
            or idx.min() == 0
            or idx.max() >= n - 1
            or not np.all(pair[idx - 1] & pair[idx])
            or not 0.0 < sigma <= 0.1
        ):
            raise ValueError("Expected a same-shot skating transfer")
        transitions.append((I(idx - 1), foot_id, float(sigma)))
    crossings = []
    for a, b, knee_side, distance in opts.get("knee_passages", ()):
        rows = np.flatnonzero((fs >= a) & (fs <= b))
        k = "LR".index(knee_side)
        if not len(rows) or distance <= 0.0 or distance > 0.20 or not live[rows].any():
            raise ValueError("Invalid crossing clearance")
        cam_centre = t.c[s[rows], None, :3]
        axes = unit(T(ankle[rows] - cam_centre))
        crossings.append((I(rows), k, axes, float(distance)))
    knee_distance = opts.get("keep_knee_spacing_m")
    if knee_distance is not None:
        if not 0 < knee_distance <= 0.25:
            raise ValueError("Invalid knee separation")
        spacing = T(np.minimum(knee_distance, norm(j[:, 4] - j[:, 5])))
    x = torch.zeros((n, 2, 6), device=device, requires_grad=True)

    def path():
        rv = x[:, :, 3:] * spin_scale[..., None]
        if inclined is not None:
            rv = rv * angular_axes
        r = axis_angle_to_matrix(rv) @ U
        xy = x[:, :, :2] * shift_scale[..., None]
        dz = x[:, :, 2] * shift_scale * free
        z = (h0 + dz).clamp_min(0.00006)
        floor = torch.einsum("nfi,fvi->nfv", r[:, :, 2], solid).min(2).values
        ctr = torch.cat((c[:, :, :2] + xy, (z - floor).unsqueeze(-1)), dim=-1)
        p = ctr - mv(r, L)
        return rv, r, ctr, p, dz

    base_mid = mo(0.5 * (mo.times[1:] + mo.times[:-1]))["rotations"][:, 7:9]
    # The Hermite midpoint retains tangents of neighbouring exposures. The mean of
    # endpoint poses alone can point across the actual direction of travel.
    subturn = T((base_mid - 0.5 * (u[:-1] + u[1:])) * (~(arc[:-1] | arc[1:]))[:, None, None, None])
    # Two-foot travel also occurs during a crossover outside the nominated
    # long arcs. Constrain the solid boots while fitting those images.
    paired = live.any(1) if travel else arc
    near = np.flatnonzero(paired & (norm(center[:, 0] - center[:, 1]) < 0.32))
    near_mesh = exposed_boot_vertices(packet, near)
    dirs, gaps = separating_axes(ankle[near, :, None] + near_mesh @ u[near].swapaxes(-1, -2))
    n_id = I(near)
    mesh = T(near_mesh)
    N = T(dirs.reshape(-1, 1, 3)) * T([[[-1.0], [1.0]]])
    margin = T(np.clip(gaps, 0.008, 0.018))
    if travel:
        margin = T(np.clip(gaps, 0.004, 0.012))

    def loss_terms():
        rv, r, ctr, p, dz = path()
        d = ctr - c
        da = p - A
        rboot = r @ B
        length = (p - hip).norm(dim=-1)
        axis = unit(p - hip)
        # Shortest swing parallel transport as in move_ankle_endpoints.
        pole = pole0 - (axis0 + axis) * (dot(axis, pole0) / (1 + dot(axis0, axis)))[..., None]
        along = (L1.square() - L2.square() + length.square()) / (2 * length)
        knee = (
            axis * along[..., None]
            + pole * torch.sqrt((L1.square() - along.square()).clamp_min(1.0e-7))[..., None]
        )
        dk = knee - upper
        reach = (length - L1 - L2 + 0.10 * reach0).clamp_min(0.0)
        regular = (
            sq(d) / eff.square()
            + sq(rv) / aeff.square()
            + sq(dk) / keff.square()
            + sq(da) / (eff * 1.6).square()
            + (dz / heff).square()
        )
        # A free shank can pass through the supporting knee even
        # with both boots and the knee joint centres well separated.
        # Prefer a correction in depth on the same camera rays.
        for idx, k, rays, distance in crossings:
            joint = hip[idx] + knee[idx]
            length_axis = p[idx, 1 - k] - joint[:, 1 - k]
            direction = joint[:, k] - joint[:, 1 - k]
            alpha = (dot(direction, length_axis) / sq(length_axis)).clamp(0.0, 1.0)
            sep = (direction - alpha[:, None] * length_axis).norm(dim=-1)
            need = (distance - sep).clamp_min(0.0)
            motion = da[idx] - dot(da[idx], rays)[..., None] * rays
            drift = dk[idx] - dot(dk[idx], rays)[..., None] * rays
            barrier = 0.5 * (need[:, None] / 0.00155).square()
            regular = regular.index_add(0, idx, barrier + sq(motion / 0.007) + sq(drift / 0.012))
        if tongue is not None:
            shin_local = mv(rboot.transpose(-1, -2), hip + knee - p)
            past = (shin_local[..., 0] - tongue * shin_local[..., 2]).clamp_min(0.0)
            regular = regular + tongue_active * (past / 0.0013).square()
        if knee_distance is not None:
            # Matching a second skate to ice can otherwise straighten one
            # leg through the other as the two ankle endpoints separate.
            knee_delta = (hip + knee)[:, 0] - (hip + knee)[:, 1]
            close = (spacing - knee_delta.norm(dim=1)).clamp_min(0.0)
            regular = regular + 0.5 * (close[:, None] / 0.0017).square()
        regular = regular + cue * ((d.norm(dim=-1) - 0.039).clamp_min(0.0) / 0.004) ** 2
        regular = (
            regular + (reach / reach_sigma).square() + ((h0 + dz - 0.00006).clamp_max(0.0) / 0.0005).square()
        )
        if travel:
            regular = regular + ((clearance - h0 - dz).clamp_min(0.0) / 0.0010).square()
        if transfer and sole_rows[0].numel():
            z_sole = p[sole_rows][:, 2] + torch.einsum(
                "ni,nvi->nv", r[sole_rows][:, 2], outsole[sole_rows[1]]
            ).min(-1).values
            penalty = ((0.0005 - z_sole).clamp_min(0) / 0.00024).square()
            regular = regular.index_put(sole_rows, penalty, accumulate=True)
        world = p.view(-1, 3)[mark] + mv(r.view(-1, 3, 3)[mark], local)
        point_error = sq((project(world) - obs) / sig)
        read = (robust(point_error, 1.55) + 0.32 * sharpen * point_error) * scale * opts.get("marks", 4.0)
        wp = p.view(-1, 3)[wid] + mv(r.view(-1, 3, 3)[wid], web_point)
        webres = dot(project(wp, wc, wr) - web_uv, web_normal)
        profile = robust((webres / 2.1).square(), 1.25) * web_scale * opts.get("web", 0.37)
        # Evaluate one material point at both ends. Re-select only at interval midpoints.
        rm = (r[1:] + r[:-1]) * 0.5 + subturn
        low = torch.einsum("nfi,fvi->nfv", rm[:, :, 2], solid).argmin(-1)
        displacement = ctr[1:] - ctr[:-1] + mv(r[1:] - r[:-1], solid[feet, low])
        lateral = dot(displacement[:, :, :2], unit((rm @ B)[:, :, :2, 1]))
        slip = robust((side * lateral).square(), 3.0)
        if travel:
            # A blade passing beside a loaded foot may skim or lift. Do
            # not allow it to sweep sideways under load, or pin it to ice
            # solely because both soles are near the same image row.
            clearance_z = (h0 + dz).clamp_min(0.0)
            close = torch.maximum(clearance_z[:-1], clearance_z[1:])
            slip = slip + release_weight * torch.exp(-close / .0018) * robust((lateral / .003).square())

        def dd(q):
            return q[2:] + q[:-2] - 2 * q[1:-1]

        angle = dd(rboot).square().sum((-1, -2)) * 0.5
        acc = sq(dd(ctr))
        if road:
            step_length = (ctr[1:, :, :2] - ctr[:-1, :, :2]).norm(dim=-1)
            advance = step_length[1:] - step_length[:-1]
            smooth_step = robust((advance / road["step_m"]).square(), 5.0)
            smooth_angle = robust(angle / road["turn_rad"] ** 2, 4.0)
            # Include this separately from the raw and arc smoothness
            # terms, also at double-support changes.
            compliance = forward * (smooth_step + smooth_angle)
            slip = slip + locked * robust((lateral / road["side_m"]).square(), 4.0)

        continuity = (
            robust(sq(dd(d)) / 0.005**2) + robust(sq(dd(rv)) / 0.031**2) + 0.5 * robust(sq(dd(dk)) / 0.012**2)
        )
        # The observed arc can include a check or foot release. Do not smooth across its ends.
        arc3 = beta[1:-1] * beta[:-2] * beta[2:]
        ac = robust(acc / opts.get("acceleration", 0.005) ** 2, 4.0) + robust(
            angle / opts.get("angular", 0.017) ** 2, 4.0
        )
        ac += 0.7 * robust(sq(dd(p)) / 0.010**2, 3.0) + 0.3 * robust(sq(dd(knee)) / 0.020**2, 3.0)
        arc3 = arc3 * (0.18 + 0.82 * glide[1:-1] * glide[2:] * glide[:-2])
        # Relative ankle rotations in the transported tibia frame. Avoid averaging
        # Euler angles near a blurred foot-on view or penalizing constant speed turns.
        old_axis = unit(lower)
        new_axis = unit(p - hip - knee)
        v = torch.linalg.cross(old_axis, new_axis)
        vx, vy, vz = v.unbind(-1)
        zero = torch.zeros_like(vx)
        W = torch.stack([zero, -vz, vy, vz, zero, -vx, -vy, vx, zero], -1).reshape(n, 2, 3, 3)
        swing = W + (W @ W) / (1.0 + dot(old_axis, new_axis))[:, :, None, None]
        rot_local = (shin + swing @ shin).transpose(-1, -2) @ r
        step = rot_local[1:] @ rot_local[:-1].transpose(-1, -2)
        jump = (step[1:] - step[:-1]).square().sum((-1, -2)) * 0.5
        joint = robust(jump / 0.099**2, 2.0) * 0.92 + jump * (
            cue[1:-1] / opts.get("ankle", 0.030) ** 2 + arc3 / 0.047**2
        )
        joint += (
            cue[1:-1] * sq(dd(rv)) / 0.065**2
            + cue[1:-1] * sq(dd(d)) / 0.009**2
            + cue[1:-1] * (jump - 0.052).clamp_min(0.0).square() / 0.0020**2
        )
        wstep = r[1:] @ r[:-1].transpose(-1, -2)
        global_turn = (wstep[1:] - wstep[:-1]).square().sum((-1, -2)) * 0.5
        if travel:
            # A nearly uniform arc changes heading but has small jerk. Do
            # not fit the difference from the old (possibly jittery) trace.
            accel = dd(ctr)
            jerk = sq(accel[1:] - accel[:-1])
            span = steady[1:] * steady[:-1]
            joint = joint + steady * (
                robust(global_turn / travel["angle_rad"] ** 2, 3.0)
                + robust(jump / travel["ankle_rad"] ** 2, 3.0)
            )
            joint = joint + torch.nn.functional.pad(
                span * robust(jerk / travel["jerk_m"] ** 2, 3.0), (0, 0, 0, 1)
            )
        joint += cue[1:-1] * (
            global_turn / 0.096**2 + (global_turn - 0.206).clamp_min(0.0).square() / 0.018**2
        )
        track = robust(acc / 0.022**2, 2.0) + 0.7 * robust(angle / 0.095**2, 2.0)
        joint += beta[1:-1] * (jump - 0.080).clamp_min(0.0).square() / 0.008**2
        temporal = (
            joint + arc3 * ac + (0.5 + hot[1:-1] + 2 * beta[1:-1]) * track + (1.0 - 0.93 * arc3) * continuity
        ) * fixed
        if road:
            temporal = temporal + compliance
        if transfer:
            # Use world-space points (including the hip translation), so a
            # change of support cannot hide a vertical spike in the other leg.
            accel = dd(ctr)
            temporal = temporal + bridge * (
                robust((accel[..., 2] / transfer["vertical_m"]).square(), 3.0)
                + robust(sq(dd(hip + knee)) / transfer["knee_m"] ** 2)
                + robust(sq(dd(p)) / transfer["ankle_m"] ** 2)
                + robust(jump / transfer["turn_rad"] ** 2)
            )
        if transitions:
            advance = torch.diff((ctr[1:, :, :2] - ctr[:-1, :, :2]).norm(dim=-1), dim=0)
            for idx, k, sigma in transitions:
                add = robust((advance[idx, k] / sigma).square(), 5.0)
                temporal = temporal.index_add(0, idx, add[:, None] * torch.eye(2, device=device)[k])
        flat = glide * (rboot[:, :, 2, 0] / 0.046).square()
        proj = (
            dot(p[n_id], N)
            + torch.einsum("nfvj,nfj->nfv", mesh, mv(r[n_id].transpose(-1, -2), N)).min(2).values
        )
        contact = ((margin - proj.sum(1)).clamp_min(0.0) / 0.0009).square()
        return torch.stack(
            [contact.sum(), regular.sum(), read.sum(), profile.sum(), slip.sum(), temporal.sum(), flat.sum()]
        )

    opt = torch.optim.LBFGS([x], lr=0.85, history_size=24, max_iter=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        v = loss_terms().sum()
        v.backward()
        return v

    rounds = opts["steps"] // 20
    for it in range(rounds):
        if road and it in (rounds // 2, 3 * rounds // 4):
            reach_sigma = np.sqrt(0.0003 * road["reach_m"]) if it == rounds // 2 else road["reach_m"]
            # The quasi-Newton memory belongs to the previous penalty.
            opt.state.clear()
        opt.step(closure)
        if it % 4 == 0:
            print("rigid paths", it, loss_terms().detach().cpu().numpy().round(1), flush=True)
    rv, r, ctr, p, dz = [v.detach().cpu().double().numpy() for v in path()]
    return dict(
        spin=rv,
        shift=ctr[:, :, :2] - c[:, :, :2].cpu().double().numpy(),
        rise=dz,
        ground=ground,
        live=live,
        old_height=h,
        cruise=cruise,
        arcs=both,
    )


def apply_blade_paths(track, packet, change, opts, scale=None):
    """Apply rigid poses with a two-link reach check. Keep the pelvis fixed."""
    from . import programme_world_motion as wm
    from .continuous_skate_mount import move_ankle_endpoints
    from .programme_skate_assembly import refresh_shin_flex

    motion = wm.ProgrammeMotion.from_exposures(track, packet)
    state = motion(motion.times)
    ankle = state["joints"][:, 7:9]
    hip = state["joints"][:, 1:3]
    u = state["rotations"][:, 7:9]
    edge = packet["skate_edge_local_m"].mean(1)
    loc = edge[:, edge.shape[1] // 2]
    center = ankle + np.einsum("nfij,fj->nfi", u, loc)
    n = len(ankle)
    inclined = None
    if opts.get("inclined_edges"):
        inclined = arc_constraints(track.frame[ef.primary(track)], dict(runs=opts["inclined_edges"]))[0]
        if np.any(change["spin"][inclined, :2]) or np.any(change["rise"][inclined]):
            raise ValueError("An inclined scrape can only change heading and horizontal position")
    legs = np.array([1, 2, 4, 5, 7, 8])
    bones = (packet["rest"][legs] - packet["rest"][packet["parents"][legs]]).reshape(3, 2, 3)
    reach = norm(bones[1:]).sum(0)
    strength = change["live"].astype(float)
    if scale is not None:
        strength *= scale
    if not np.all((strength >= 0) & (strength <= 1)):
        raise ValueError("Expected blend in [0,1]")
    mesh = packet["skate_mesh_local_m"]
    height = change["old_height"]
    target = np.where(change["ground"], 0.00006, np.maximum(0.00006, height + change["rise"]))

    def compute(w):
        d = (
            Rotation.from_rotvec((change["spin"] * w[:, :, None]).reshape(-1, 3))
            .as_matrix()
            .reshape(n, 2, 3, 3)
        )
        r = d @ u
        h = height + w * (target - height)
        P = center - np.einsum("nfij,fj->nfi", r, loc)
        P[:, :, :2] += change["shift"] * w[:, :, None]
        P[:, :, 2] = h - np.einsum("nfi,fvi->nfv", r[:, :, 2], mesh).min(2)
        if inclined is not None:
            P[:, :, 2] = np.where(inclined, ankle[:, :, 2], P[:, :, 2])
        P[w == 0] = ankle[w == 0]
        return P, r

    p, r = compute(strength)
    fails = norm(p - hip) > reach - 1.0e-8
    if np.any(fails):
        low = np.where(fails, 0.0, strength)
        high = strength.copy()
        for _ in range(18):
            mid = (low + high) * 0.5
            bad = norm(compute(mid)[0] - hip) > reach - 1.0e-8
            high[bad] = mid[bad]
            low[~bad] = mid[~bad]
        strength = low
        p, r = compute(strength)
    q = packet["local_quaternion"].copy()
    V = wm.quat_matrices(q)
    move_ankle_endpoints(V, legs, np.arange(n), p - ankle, bones)
    V[:, 7:9] = V[:, 7:9] @ u.swapaxes(-1, -2) @ r
    qr = wm.make_quat(V[:, legs])
    qr *= np.where((qr * q[:, legs]).sum(-1, keepdims=True) < 0, -1, 1)
    q[:, legs] = np.where(np.tile(strength > 0, (1, 3))[:, :, None], qr, q[:, legs])
    if np.min(np.sum(q[1:] * q[:-1], axis=-1)) <= 0:
        raise ValueError("Blade correction crosses quaternion chart")
    out = {k: v for k, v in packet.items() if not k.startswith("stance_ik_curve_")}
    rates = out["stance_local_rate_rad_s"].copy()
    arc = arc_constraints(track.frame[ef.primary(track)], opts)[1]
    rates[arc] = 0.0
    out = refresh_shin_flex(dict(out, local_quaternion=q, stance_local_rate_rad_s=rates))
    mo = wm.ProgrammeMotion.from_exposures(track, out)
    np.testing.assert_allclose(mo(mo.times)["joints"][:, 7:9], p, atol=2.0e-7)
    return out, strength


def fit_free_turn(engine, packet, spec, *, reference=None):
    """Refine a foreshortened free foot by FK. Simultaneously fit the flexing lip, toe and runner."""
    from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices
    from .programme_skate_assembly import refresh_shin_flex
    from scipy.optimize import least_squares

    track = engine.t
    f = "LR".index(spec["foot"])
    a, b = spec["frame_range"]
    idx = np.flatnonzero((engine.fs >= a) & (engine.fs <= b))
    if (
        len(idx) < 7
        or np.ptp(np.diff(engine.ax.time_ns[idx]))
        or len(np.unique(track.shot[engine.s[idx]])) != 1
    ):
        raise ValueError("Need a same-shot free pass with uniform exposure cadence")
    ref = reference if reference is not None else packet
    mr = ProgrammeMotion.from_exposures(track, ref)
    mr = mr(mr.times[idx])
    r0 = mr["rotations"][:, 0]
    ankle0 = mr["joints"][:, 7 + f]
    knee0 = mr["joints"][:, 4 + f]
    hip = mr["joints"][:, 1 + f]
    bones = np.array([1, 4, 7]) + f
    init = quat_matrices(packet["local_quaternion"][idx[:, None], bones])
    u = quat_matrices(ref["local_quaternion"][idx[:, None], bones])
    rest = packet["rest"]
    femur, shin = np.diff(rest[bones], axis=0)
    vertices = packet["skate_mesh_local_m"][f]
    ids = np.unique(packet["skate_mesh_faces"][packet["skate_mesh_parts"] == "upper"])
    lip = int(packet["skate_lip_index"])
    n = int(packet["skate_upper_rings"])

    def two(v):
        return np.stack(
            [0.5 * (v[..., 3, :] + v[..., 6 * lip + 3, :]), v[..., 6 * (n - 2) : 6 * (n - 1), :].mean(-2)], -2
        )

    cuff = two(vertices[ids])
    flex = two(packet["skate_upper_basis_local_m"][f])
    blade = packet["skate_edge_local_m"][f].mean(0)
    parts = ["cuff", "toe", "tail", "front"]
    calls = []
    for read0 in spec["measurements"]:
        row = int(np.flatnonzero(track.pts == read0["pts"])[0])
        if int(track.frame[row]) != read0["frame"] or read0["foot"] != spec["foot"]:
            raise ValueError("Inconsistent frame, motion clock or foot")
        i = int(np.flatnonzero(idx == engine.ax.row_to_state[row])[0])
        calls.append((row, i, parts.index(read0["region"]), read0["uv"]))
    rows, observed, k, uv = map(np.asarray, zip(*calls))
    priority = np.where(np.isin(track.frame[rows], spec["foreshortened"]), 1.94, 1.0)
    c = track.c[rows]
    cr = Rotation.from_rotvec(c[:, 3:6]).as_matrix()

    def mv(r, x):
        return (r @ x[..., None])[..., 0]

    def rv(r):
        return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-2] + (3,))

    def rate(r):
        return rv(r[1:] @ r[:-1].swapaxes(-1, -2))

    basis = packet["shoe_mount_basis"][f]
    j0 = packet["skate_shin_slope"][f]
    axis0 = (-shin / norm(shin)) @ (u[:, 2] @ basis)
    slope0 = axis0[:, :2] / np.maximum(axis0[:, 2:], 0.35)

    def evaluate(x, final=False):
        d = np.zeros((len(idx), 3, 3))
        d[2:-2] = x.reshape(-1, 3, 3)
        dR = Rotation.from_rotvec(d.reshape(-1, 3)).as_matrix().reshape(init.shape)
        local = dR @ init
        fem = r0 @ local[:, 0]
        lower = fem @ local[:, 1]
        boot = lower @ local[:, 2]
        knee = hip + fem @ femur
        ankle = knee + lower @ shin
        if final:
            return local
        rel = (-shin / norm(shin)) @ (local[:, 2] @ basis)
        coeff = np.clip(rel[:, :2] / np.maximum(rel[:, 2:], 0.35) - j0, -0.65, 0.65)
        top = cuff + np.einsum("nk,kij->nij", coeff, flex)
        xloc = np.concatenate([top, np.broadcast_to(blade[[0, -1]], top.shape)], 1)
        point = ankle[observed] + mv(boot[observed], xloc[observed, k])
        x, y, w = mv(cr, point - c[:, :3]).T
        x = x / w
        y = y / w
        dist = x * x + y * y
        m = 1 + dist * (c[:, 7] + dist * (c[:, 8] + dist * c[:, 11]))
        lu = x * m + 2 * c[:, 12] * x * y + c[:, 13] * (dist + 2 * x * x)
        lv = y * m + c[:, 12] * (dist + 2 * y * y) + 2 * c[:, 13] * x * y
        pix = np.c_[lu + c[:, 15] * lv, (1 + c[:, 14]) * lv] * c[:, 6:7] + c[:, 9:11]
        speed = rate(boot)
        acc = np.diff(speed, axis=0)
        jerk = np.diff(rate(local), axis=0)
        pose = rv(local @ u.swapaxes(-1, -2))
        slope = rel[:, :2] / np.maximum(rel[:, 2:], 0.35)
        # The shin must go through the opening even when its projection is end-on.
        over = np.maximum(np.abs(slope - slope0) - np.array([0.080, 0.037]), 0.0)
        terms = [
            over / 0.003,
            (slope - slope0) / 0.100,
            (pix - uv) / np.where(k[:, None] == 0, 0.62, 0.73) * priority[:, None],
            pose / np.array([0.07, 0.065, 0.13])[:, None],
            (knee - knee0) / 0.015,
            (ankle - ankle0) / 0.038,
            np.diff(ankle - ankle0, n=2, axis=0) / 0.016,
            np.diff(knee - knee0, n=2, axis=0) / 0.008,
            np.diff(pose, n=2, axis=0) / np.array([0.088, 0.080, 0.160])[:, None],
            jerk / np.array([0.137, 0.112, 0.155])[:, None],
            np.maximum(norm(jerk[:, 2]) - 0.235, 0) / 0.008,
            np.maximum(norm(speed) - 1.205, 0) / 0.017,
            acc / 0.26,
            np.maximum(norm(acc) - 0.73, 0) / 0.031,
        ]
        return np.concatenate([v.ravel() for v in terms])

    x = np.zeros(9 * (len(idx) - 4))
    fit = least_squares(evaluate, x, ftol=1.0e-7, max_nfev=60)
    q = packet["local_quaternion"].copy()
    R = evaluate(fit.x, True)
    quat = make_quat(R)
    quat *= np.where((quat * q[idx[:, None], bones]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    q[idx[2:-2, None], bones] = quat[2:-2]
    out = refresh_shin_flex(dict(packet, local_quaternion=q))
    mo = ProgrammeMotion.from_exposures(track, out)
    if ef.minima(out, mo(mo.times[idx]), sample_index=idx)[0][:, f, 2].min() < 0.02:
        raise ValueError("A free-foot turn cannot edit a loaded foot")
    return out


def fit_paired_grip(track, packet, spec, other, library, grid, options):
    """Optimise a second grip in the physical blade frame against the first palm and moving forearm."""
    from .exposure_body_fit import support_frame
    from .programme_world_motion import ProgrammeMotion

    first, last = support_frame(track, spec)
    h, k = "LR".index(spec["hand"]), "LR".index(spec["side"])
    mo = ProgrammeMotion.from_exposures(track, packet)
    st = mo(mo.times[first : last + 1])
    J = st["joints"]
    B = st["rotations"][:, 7 + k] @ packet["shoe_mount_basis"][k]
    P = (J - J[:, 7 + k, None]) @ B + packet["shoe_anchor_local_m"][k]

    import torch

    torch.set_num_threads(2)
    from . import programme_grasp as gr
    from .body_prior import SMPLX_MODEL
    from pytorch3d.transforms import axis_angle_to_matrix

    with np.load(SMPLX_MODEL) as m:
        hand = gr.MountedHand(m, packet, h)
    T = hand.t
    I = hand.i
    field = gr.BootDistance(grid)
    x0 = np.arange(*options["station_m"])
    steel = T(np.c_[x0, x0 * 0, np.ones_like(x0) * options["height_m"]])
    link = np.arange(15)
    parent = I(np.where(link % 3 == 0, 0, link))
    num = 56
    pick = np.resize(np.array(options["seeds"]), num)
    rng = np.random.default_rng(112)
    tip = T(library["position"][pick])
    R0 = T(library["rotation"][pick])
    L0 = T(library["fingers"][pick])
    H = T(P[::2, 16 + h])
    right = T(P[::2, 21 - h])
    E = T(P[::2, 19 - h])
    arm = E - right
    anchors = right[:, None] + T(np.linspace(0, 0.73, 11))[None, :, None] * arm[:, None]
    radius = T(np.linspace(0.023, 0.036, 11))
    sphere = anchors.reshape(-1, 3)
    radius = radius.repeat(len(E))
    adj = T(other["skin"][0])
    start = T(rng.normal(size=(num, 51)) * 0.14)
    start[:, 0] -= 0.9
    start[:, 2] -= 1.0
    start[:, 3:6] *= 3.6
    start.requires_grad_(True)
    opt = torch.optim.Adam([start], lr=0.055)
    for it in range(611):
        opt.zero_grad(set_to_none=True)
        pos = tip + start[:, :3] * 0.022
        root0 = axis_angle_to_matrix(start[:, 3:6] * 0.44) @ R0
        fingers = axis_angle_to_matrix(start[:, 6:].reshape(-1, 15, 3) * 0.24) @ L0
        raw, sk = hand.skin(fingers)
        JJ = raw @ root0.transpose(1, 2) + pos[:, None]
        vs = sk @ root0.transpose(1, 2) + pos[:, None]
        joints = torch.cat([pos[:, None], JJ], 1)
        S = field(vs)
        p0 = joints[:, parent]
        dn = field(
            torch.lerp(p0[:, :, None], JJ[:, :, None], T(np.linspace(0, 1, 16))[None, None, :, None])
        ).amin(2)
        fdist = (
            torch.cdist(vs[:, hand.finger].flatten(1, 2), steel).reshape(num, 5, -1).amin(2) - 0.0019
        ).clamp_min(0)
        clearance = (torch.cdist(vs[:, ::2], sphere[None]) - radius).amin(2)
        near = torch.cdist(vs[:, ::2], adj[None, ::2]).amin(2)
        tipdist = torch.cdist(vs[:, hand.thumb], vs[:, hand.near]).amin((1, 2))
        body = ((torch.cdist(pos, H) - options["reach_m"]).clamp_min(0) / 0.0012).square().sum(1)
        tipgap = torch.cdist(vs[:, hand.distal].mean(2), vs[:, hand.distal].mean(2)) + torch.eye(
            5, device="cuda"
        )
        guard = ((tipgap - 0.015).clamp_max(0) / 0.002).square().sum((1, 2)) + (
            (tipdist - 0.0015).clamp_max(0) / 0.0009
        ).square()
        guard += ((S + 0.0003).clamp_max(0) / 0.0013).square().sum(1) * 0.32 + (
            (dn - 0.0038).clamp_max(0) / 0.0012
        ).square().sum(1)
        guard += ((clearance - 0.003).clamp_max(0) / 0.002).square().sum(1) * 0.52 + (
            (near - 0.004).clamp_max(0) / 0.0018
        ).square().sum(1) * 0.32
        loss = (
            guard
            + body
            + ((pos - T(library["position"][0])) / 0.031).square().sum(1)
            + ((root0 - T(library["rotation"][0])) / 0.67).square().sum((1, 2)) * 0.55
            + start[:, 6:].square().sum(1) * 0.12
        )
        loss += ((fdist / T([0.0025, 0.003, 0.011, 0.008, 0.0022])) ** 2).sum(1) + (
            S.amin(1).clamp_min(0) / 0.0005
        ).square()
        if it in (220, 405, 545):
            opt.param_groups[0]["lr"] *= 0.42
        if it % 150 == 0:
            i0 = int(loss.detach().argmin())
            print(
                it,
                i0,
                round(loss[i0].item(), 2),
                [round(q[i0].min().item() * 1000, 1) for q in [S, dn, clearance, near]],
                np.round(fdist[i0].detach().cpu().numpy() * 1000, 1),
                flush=True,
            )
        loss.sum().backward()
        opt.step()
    dct = dict(
        position=pos,
        rotation=root0,
        fingers=fingers,
        score=loss,
        skin=vs,
        gap=fdist,
        soft=S.amin(1),
        bones=dn.amin(1),
        armsep=clearance.amin(1),
        other=near.amin(1),
    )

    return dict(index=pick, **{k: v.detach().cpu().numpy() for k, v in dct.items()})


def replace_grip(track, packet, spec, grip, candidate, *, enter=5, leave=5, offsets=()):
    """Transport a wrist and the distal digits with the skate, including between exposures."""
    from . import programme_world_motion as wm
    from .exposure_body_fit import support_frame
    from .programme_held_pose import place_chain
    from scipy.interpolate import CubicSpline

    h, k = "LR".index(spec["hand"]), "LR".index(spec["side"])
    first, last = support_frame(track, spec)
    mo = wm.ProgrammeMotion.from_exposures(track, packet)
    ns = packet["motion_state_ns"]
    clock = packet["contact_curve_ns"]
    a = first - enter
    b = last + leave
    idx = np.flatnonzero((clock >= ns[a - 3]) & (clock <= ns[b + 3]))
    knots = clock[idx]
    tt = knots / 1.0e9
    xx = np.interp(tt, mo.times, np.arange(len(ns)))
    blend = np.clip(np.minimum((xx - a) / enter, (b - xx) / leave), 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    st = mo(tt)
    joints = st["joints"]
    F = st["rotations"][:, 7 + k] @ packet["shoe_mount_basis"][k]
    goal = joints[:, 7 + k] + F @ (grip["position"][candidate] - packet["shoe_anchor_local_m"][k])
    old = mo.rot(tt)
    R = wm.quat_matrices(old)
    arm = np.array([16, 18, 20]) + h
    fingers = np.arange(15) + 25 + 15 * h
    place_chain(packet, mo.xyz(tt), R, arm, goal, F @ grip["rotation"][candidate], joints[:, 18 + h])
    R[:, fingers] = grip["fingers"][candidate]
    bones = np.r_[arm, fingers]
    qold = old[:, bones]
    q = wm.make_quat(R[:, bones])
    q *= np.where(np.sum(q * qold, axis=-1, keepdims=True) < 0, -1, 1)
    target = qold + blend[:, None, None] * (q * np.linalg.norm(qold, axis=-1, keepdims=True) - qold)
    target *= np.linalg.norm(qold, axis=-1, keepdims=True) / np.linalg.norm(target, axis=-1, keepdims=True)
    if offsets:
        from scipy.interpolate import PchipInterpolator

        control = np.asarray(offsets)
        where = np.where(control[:, 0] < 0, first, last) + control[:, 0]
        where = np.r_[a - 1, where[where < first], first, last, where[where > last], b + 1]
        values = np.zeros((len(where), 3))
        values[(where > where[0]) & (where < where[-1]) & ((where < first) | (where > last))] = (
            control[:, 1:] * 0.001
        )
        shift = PchipInterpolator(where, values)(np.clip(xx, where[0], where[-1]))
        active = np.flatnonzero(np.linalg.norm(shift, axis=-1) > 0)
        mix = wm.quat_matrices(old)
        mix[:, bones] = wm.quat_matrices(target)
        from .programme_held_pose import evaluate_fk

        j, r, _, _ = evaluate_fk(mo.xyz(tt), mix, packet, packet["mount_local_m"])
        adj = mix[active].copy()
        command = j[active, 20 + h] + np.einsum("nij,nj->ni", F[active], shift[active])
        place_chain(packet, mo.xyz(tt[active]), adj, arm, command, r[active, 20 + h], j[active, 18 + h])
        qa = wm.make_quat(adj[:, arm])
        current = target[active, :3]
        target[active, :3] = (
            qa
            * np.linalg.norm(current, axis=-1, keepdims=True)
            * np.where((qa * current).sum(-1, keepdims=True) > 0, 1.0, -1.0)
        )
    out = dict(packet)
    samples = packet["local_quaternion"].copy()
    _, states, rows = np.intersect1d(ns, knots, return_indices=True)
    samples[states[:, None], bones] = target[rows]
    out["local_quaternion"] = samples
    ref = wm.ProgrammeMotion.from_exposures(track, out)
    change = target - ref.rot(tt)[:, bones]
    change[rows] = 0
    oldids = packet["contact_curve_joints"]
    extra = np.setdiff1d(bones, oldids)
    joint_ids = out["contact_curve_joints"] = np.r_[oldids, extra]
    slot = np.array([np.flatnonzero(joint_ids == i)[0] for i in bones])
    for key, value in [("delta", change), ("rate", CubicSpline(tt, change, bc_type="clamped")(tt, 1))]:
        name = "contact_curve_quat_" + key
        out[name] = np.pad(packet[name], ((0, 0), (0, len(extra)), (0, 0)))
        out[name][idx[:, None], slot] += value
    return out


def verify_motion_samples(actual, expected):
    """Validate a re-evaluated packet without admitting changed clocks or assignments.

    BLAS and rotation libraries in a CPU-only environment need not produce
    byte-identical floats. Test every value, with an absolute bound on rates.
    Non-numeric fields, IDs and integer time stamps must match exactly.
    """
    if actual.keys() != expected.keys():
        raise ValueError("Different motion fields")
    for key, value in actual.items():
        a, b = np.asarray(value), np.asarray(expected[key])
        # NumPy 1.x and 2.x choose different default integer widths on Windows.
        integers = a.dtype.kind == b.dtype.kind and a.dtype.kind in "iu"
        if a.shape != b.shape or (a.dtype != b.dtype and not integers):
            raise ValueError("Different sample layout for " + key)
        if a.dtype.kind == "f":
            atol = 2.0e-7 if "rate" in key else 1.0e-9
            np.testing.assert_allclose(a, b, atol=atol, rtol=0.0, equal_nan=True, err_msg=key)
        else:
            np.testing.assert_array_equal(a, b, err_msg=key)


def apply_short_flight(track, packet, change):
    """Apply a local FK fit to one transfer, with both neighbouring contacts retained."""
    from .programme_skate_assembly import refresh_shin_flex

    rows = np.asarray(change["rows"])
    ticks = packet["motion_state_ns"]
    if (rows.ndim != 1 or len(rows) < 3 or rows[0] < 0 or rows[-1] >= len(ticks)
            or not np.all(np.diff(rows) == 1)):
        raise ValueError("Expected a consecutive motion span")
    source = ef.primary(track)[rows]
    if (not np.array_equal(track.frame[source], change["frames"])
            or not np.array_equal(track.pts[source], change["pts"])
            or not np.array_equal(ticks[rows], change["motion_ns"])
            or len(np.unique(track.shot[source])) != 1):
        raise ValueError("Different flight exposures or shot boundary")
    air = change["air"]
    if (air.shape != rows.shape or air.dtype != bool or air[0] or air[-1] or not air.any()
            or np.any(np.diff(rows[air]) != 1)):
        raise ValueError("Expected a single bracketed flight")
    bones = change["bones"]
    if not any(np.array_equal(bones, [1 + k, 4 + k, 7 + k]) for k in range(2)):
        raise ValueError("Expected hip, knee and ankle on one side")
    d, q = change["root_m"], change["quats"]
    if (d.shape != (len(rows), 3) or not np.isfinite(d).all() or q.shape != (len(rows), 3, 4)
            or not np.allclose(norm(q), 1., rtol=0, atol=1.e-7)):
        raise ValueError("Invalid root or leg pose")
    out = {k: v for k, v in packet.items() if not k.startswith("stance_ik_curve_")}
    for name in ("pelvis_world_m", "local_quaternion", "air", "event_kind", "fitted_support"):
        out[name] = packet[name].copy()
    out["pelvis_world_m"][rows] += d
    rot = out["local_quaternion"]
    old = rot[np.ix_(rows, bones)]
    rot[np.ix_(rows, bones)] = q * np.where((old * q).sum(-1, keepdims=True) < 0, -1., 1.)
    if np.any((rot[1:, bones] * rot[:-1, bones]).sum(-1) <= 0):
        raise ValueError("Discontinuous short flight")
    middle = rows[air]
    out["air"][middle] = 1
    out["event_kind"][middle] = "flight"
    out["fitted_support"][middle] = 0
    return refresh_shin_flex(out)


def duplicate_wrists(track, owner, observations):
    """Record two measurements of the same wrist without deleting either detector slot."""
    result = owner.copy()
    seen = set()
    for obs in observations:
        row = np.flatnonzero((track.frame == obs["frame"]) & (track.pts == obs["pts"]))
        if len(row) != 1 or obs["hand"] not in ("L", "R"):
            raise ValueError("Expected an identified wrist at one source PTS")
        exposure = track.exposure_frame[row.item()]
        if exposure in seen:
            raise ValueError("Duplicate wrist decision for one exposure")
        seen.add(exposure)
        result[track.exposure_frame == exposure, 9:11] = 9 + "LR".index(obs["hand"])
    return result


def mounted_wrist_correction(track, packet, hand, foot, offsets_m, *, wrist_delta=None,
                             elbow_swivel=None):
    """Transport a fitted wrist displacement with the blade across a grasp or release.

    Offsets are in the mounted skate frame, sampled on the existing contact
    clock. Solve shoulder and elbow with the wrist attitude fixed. Keep the
    skinning skeleton and native-exposure / interstitial split intact.
    """
    from scipy.interpolate import CubicSpline
    from .programme_held_pose import place_chain
    from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat

    knots = packet["contact_curve_ns"]
    delta = np.asarray(offsets_m, float)
    if delta.shape != (len(knots), 3) or not np.isfinite(delta).all():
        raise ValueError("Expected a finite displacement at every contact knot")
    if np.any(delta[[0, -1]]):
        raise ValueError("Correction must end inside the contact span")
    if hand not in ("L", "R") or foot not in ("L", "R"):
        raise ValueError("Unknown hand or skate")
    arm = np.array([16, 18, 20]) + "LR".index(hand)
    slots = [int(np.flatnonzero(packet["contact_curve_joints"] == k).item()) for k in arm]
    side = "LR".index(foot)
    mask = np.any(delta != 0, axis=1)
    if elbow_swivel is not None:
        elbow_swivel = np.asarray(elbow_swivel, float)
        if (elbow_swivel.shape != (len(knots),) or not np.all(np.isfinite(elbow_swivel))
                or np.any(elbow_swivel[[0, -1]])):
            raise ValueError("Invalid elbow swivel on the contact clock")
        mask |= elbow_swivel != 0
    if wrist_delta is not None:
        wrist_delta = np.asarray(wrist_delta, float)
        if (wrist_delta.shape != delta.shape or not np.all(np.isfinite(wrist_delta))
                or np.any(wrist_delta[[0,-1]])):
            raise ValueError("Invalid relative wrist rotations on the contact clock")
        mask |= np.any(wrist_delta != 0, axis=1)
    active = np.flatnonzero(mask)
    if not len(active):
        return packet
    old = ProgrammeMotion.from_exposures(track, packet)
    time = knots / 1e9
    stamp = time[active]
    state = old(stamp)
    j, r = state["joints"], state["rotations"]
    mount = r[:, 7 + side] @ packet["shoe_mount_basis"][side]
    target = j[:, arm[2]] + np.einsum("nij,nj->ni", mount, delta[active])
    length = norm(j[:, arm[0]] - j[:, arm[1]]) + norm(j[:, arm[1]] - j[:, arm[2]])
    if (norm(target - j[:, arm[0]]) > length + 1.e-8).any():
        raise ValueError("Requested grip is beyond arm reach")
    original = old.rot(time)[:, arm]
    local = quat_matrices(old.rot(stamp))
    attitude = r[:, arm[2]]
    if wrist_delta is not None:
        from scipy.spatial.transform import Rotation
        attitude = Rotation.from_rotvec(wrist_delta[active]).as_matrix() @ attitude
    hint = j[:, arm[1]]
    if elbow_swivel is not None:
        from scipy.spatial.transform import Rotation
        shoulder = j[:, arm[0]]
        axis = target - shoulder
        axis /= np.maximum(norm(axis)[:,None], 1.e-12)
        hint = shoulder + Rotation.from_rotvec(axis * elbow_swivel[active, None]).apply(hint-shoulder)
    place_chain(packet, old.xyz(stamp), local, arm, target, attitude, hint)
    fitted = original.copy()
    q = make_quat(local[:, arm])
    q *= np.where((q * original[active]).sum(-1, keepdims=True) < 0, -1., 1.)
    fitted[active] = q * norm(original[active])[..., None]
    native = packet["motion_state_ns"]
    ii = np.flatnonzero((native >= knots[0]) & (native <= knots[-1]))
    pos = np.searchsorted(knots, native[ii])
    changed = mask[pos]
    native_q = packet["local_quaternion"].copy()
    native_q[np.ix_(ii[changed], arm)] = fitted[pos[changed]] / norm(fitted[pos[changed]])[..., None]
    if np.any((native_q[1:, arm] * native_q[:-1, arm]).sum(-1) <= 0):
        raise ValueError("Discontinuous corrected arm")
    out = dict(packet, local_quaternion=native_q)
    updated = ProgrammeMotion.from_exposures(track, out)
    residual = fitted - updated.rot(time)[:, arm]
    residual[pos] = 0.
    rate = CubicSpline(time, residual, bc_type="clamped")(time, 1)
    for key, add in (("contact_curve_quat_delta", residual), ("contact_curve_quat_rate", rate)):
        out[key] = packet[key].copy()
        out[key][:, slots] += add
    actual = ProgrammeMotion.from_exposures(track, out)(stamp)
    np.testing.assert_allclose(actual["joints"][:, arm[2]], target, atol=4.e-7)
    if wrist_delta is not None:
        np.testing.assert_allclose(actual["rotations"][:, arm[2]], attitude, atol=4.e-7)
    return out


def carry_grasp(track, previous, packet, hand, foot, span_ns, elbow_curve=None):
    """Keep the old relative hand pose on a newly tracked rigid skate.

    Include the approach and release in the specified interval. Sample
    both chains on the original dense contact curve, including the wrist
    orientation and the changing hand-to-boot distance before the catch.
    """
    from .programme_world_motion import ProgrammeMotion
    from scipy.spatial.transform import Rotation

    knots = packet["contact_curve_ns"]
    for name in ("contact_curve_ns", "motion_state_ns", "shoe_mount_basis",
                 "shoe_anchor_local_m", "camera_sha256", "source_sha256"):
        np.testing.assert_array_equal(packet[name], previous[name])
    lo, hi = span_ns
    idx = np.flatnonzero((knots >= lo) & (knots <= hi))
    if (lo >= hi or not len(idx) or lo <= knots[0] or hi >= knots[-1]
            or hand not in ("L", "R") or foot not in ("L", "R")):
        raise ValueError("Invalid carried hand interval")
    h, k = 20+"LR".index(hand), 7+"LR".index(foot)
    time = knots[idx] / 1.e9
    x, y = [ProgrammeMotion.from_exposures(track, p)(time) for p in (previous, packet)]
    a, b = x["joints"], y["joints"]
    Q = y["rotations"][:,k] @ x["rotations"][:,k].transpose(0,2,1)
    target = b[:,k] + np.einsum("nij,nj->ni", Q, a[:,h]-a[:,k])
    frame = y["rotations"][:,k] @ packet["shoe_mount_basis"][k-7]
    offsets = np.zeros((len(knots),3))
    offsets[idx] = np.einsum("nji,nj->ni", frame, target-b[:,h])
    turns = np.zeros_like(offsets)
    turns[idx] = Rotation.from_matrix(
        Q @ x["rotations"][:,h] @ y["rotations"][:,h].transpose(0,2,1)
    ).as_rotvec()
    swivel = None
    if elbow_curve is not None:
        from scipy.interpolate import PchipInterpolator
        curve = np.asarray(elbow_curve, float)
        if (curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 3
                or not np.isfinite(curve).all() or np.any(np.diff(curve[:,0]) <= 0)
                or np.any(curve[[0, -1],1]) or curve[0,0] < lo or curve[-1,0] > hi):
            raise ValueError("Expected a clamped contact-clock elbow curve")
        use = (knots >= curve[0,0]) & (knots <= curve[-1,0])
        swivel = np.zeros(len(knots))
        swivel[use] = PchipInterpolator(curve[:,0],curve[:,1])(knots[use])
    return mounted_wrist_correction(track, packet, hand, foot, offsets, wrist_delta=turns,
                                    elbow_swivel=swivel)


def restore_transfer(packet, changes, parent_sha256):
    """Reproduce a solved approach/release with the original boot and support curves."""
    keep = {"transfer_parent_sha256", "grip_substeps", "grasp_motion_json", "arm_quaternion"}
    if str(changes["transfer_parent_sha256"]) != parent_sha256 or not all(
        k.startswith("contact_curve_") or k in keep for k in changes
    ):
        raise ValueError("Unmatched arm transfer")
    base = {k: v for k, v in packet.items() if not k.startswith("contact_curve_")}
    ids = changes["contact_curve_joints"]
    np.testing.assert_array_equal(ids, np.arange(16, 22))
    q = base["local_quaternion"].copy()
    a = changes["arm_quaternion"]
    if a.shape != q[:, ids].shape or not np.isfinite(a).all():
        raise ValueError("Invalid arm rotation records")
    q[:, ids] = a
    base["local_quaternion"] = q
    base.update({k: v for k, v in changes.items() if k != "arm_quaternion"})
    return base


class ExposurePass:
    def __init__(self, binding):
        self.binding = binding
        cfg = self.cfg = read(binding)
        folder = binding.parent.resolve()
        self.root = root = AssetStore(Path.cwd()).data / folder.relative_to(Path.cwd())
        self.work = root / cfg["work"]
        self.source = root / cfg["observations"]
        self.boot_decisions = []
        if "material_sides" in cfg:
            ref = cfg["material_sides"]
            path = self.work / ref["file"]
            if digest(path) != ref["sha256"]:
                raise ValueError("Stale material corrections")
            book = read(path)
            for file, sha in book["observations"].items():
                if digest(self.source / file) != sha:
                    raise ValueError("Material evidence changed")
            self.boot_decisions = book["changes"]
        self.initial = root / cfg["initial"]
        self.events = load(root / cfg["support"])
        _, t = ef.frozen_camera(folder / cfg["lock"])
        self.t = t
        self.ax = ax = t.motion_axis()
        self.s = ef.primary(t)
        self.fs = t.frame[self.s]
        self.surface_root = AssetStore(Path.cwd()).data / "cache" / "body_surfaces"
        if (root / "camera/pts.npy").exists():
            np.testing.assert_array_equal(
                np.load(root / "camera/pts.npy")[t.frame - cfg["first_frame"]], t.pts
            )
        np.testing.assert_array_equal(self.events["motion_ms"] * 1000000, ax.time_ns)
        self.pose = pose = load(root / cfg["pose"])
        pose.update(
            motion_state=ax.row_to_state,
            motion_state_ns=ax.time_ns,
            time_base=t.time_base,
            exposure_frame=t.exposure_frame,
        )
        self.origin = z = load(self.initial)
        for key in ("source_sha256", "camera_sha256"):
            if str(z[key]) != cfg[key] or str(pose[key]) != cfg[key]:
                raise ValueError("Stale take: " + key)
        self.map(z)

    def map(self, z):
        t, pose, cfg = self.t, self.pose, self.cfg
        rows = self.ax.row_to_state
        flip = load(self.root / cfg["flip"])
        swap = track_legs(t, z, pose, flip, self.events, cfg)
        self.swap = swap[rows]
        owner = z["key_association"].copy()
        for i, j in ((13, 14), (15, 16), (17, 20), (18, 21), (19, 22)):
            owner[self.swap, i], owner[self.swap, j] = j, i
        # Preserve the duplicate as a second measurement of the visible foot.
        # Use the independent horizontally flipped pass where the other foot is visible.
        self.extra = []
        for item in cfg.get("duplicate_foot", []):
            k = "LR".index(item["side"])
            row = np.where(t.frame == item["frame"])[0][0]
            use = rows == rows[row]
            owner[use, 15:17] = 15 + k
            owner[use, 17:23] = np.tile(np.arange(17, 20) + 3 * k, 2)
            h = np.searchsorted(flip["frame"], item["frame"])
            fp = flip["whole"][h, flip["permutation23"]]
            if norm(fp[15, :2] - fp[16, :2]) > 28.0:
                self.extra.append(
                    dict(
                        frame=item["frame"],
                        pts=int(t.pts[row]),
                        shot=t.shot[row],
                        landmark="RL"[k] + "A",
                        u=float(fp[item.get("flip_index", 16 - k), 0]),
                        v=float(fp[item.get("flip_index", 16 - k), 1]),
                        sigma_px=8.0,
                    )
                )
        if cfg.get("turn_association"):
            assoc = cfg["turn_association"]
            path = self.work / assoc["evidence"]
            if digest(path) != assoc["sha256"]:
                raise ValueError("Changed turn evidence")
            owner = associate_turns(t, pose, load(path), owner, assoc["windows"])
        # A continued solution can already contain the wrist ownership
        # corrections of an earlier passage fit. Reapply only the reviewed
        # assignments, never the parent's joint rotations a second time.
        parent = cfg.get("continuation")
        if isinstance(parent, dict) and "parameter" in parent:
            path = self.root / parent["parameter"]
            if digest(path) != parent["sha256"]:
                raise ValueError("Changed continuation parameter")
            with np.load(path) as previous:
                for key in ("camera_sha256", "source_sha256"):
                    if str(previous[key]) != cfg[key]:
                        raise ValueError("Different recording for arm assignments")
                np.testing.assert_array_equal(previous["motion_state_ns"], self.ax.time_ns)
                for item in json.loads(str(previous.get("hand_passages_json", "[]"))):
                    if item.get("switches"):
                        owner = crossed_arm_ownership(t, owner, item["switches"], item["frame_range"])
                owner = duplicate_wrists(t, owner, json.loads(str(previous.get("duplicate_wrists_json", "[]"))))
                np.testing.assert_array_equal(owner[:, 5:11], previous["key_association"][:, 5:11])
        self.extra.extend(cfg.get("action_marks", []))
        pose["key_association"] = owner
        self.assigned = owner
        print("label switches", t.frame[self.s[swap]], "supplemental", len(self.extra))

    def evidence(self, z):
        base = self.source
        t = self.t
        a = load(self.work / "boot/verified.npz")
        a.update(load(self.work / "boot/sided.npz"))
        swap = self.assigned[:, 15] == 16
        for k, v in a.items():
            if v.shape[:2] == (len(t.pts), 2):
                v[swap] = v[swap, ::-1]
        # A double detection has no independent second shoe silhouette.
        for foot in range(2):
            missing = ~(self.assigned[:, 15:17] == 15 + foot).any(1)
            for field in ("cover", "empty", "upper_cover", "mask_conf", "mask_mode"):
                a[field][missing, foot] = 0
            a["union_valid"][missing] = False
        web = load(base / "web.npz")
        row = web["row"]
        k = web["foot"].astype(int)
        if str(web["assembly_sha256"]) != str(z["assembly_sha256"]):
            raise ValueError("Shoe assembly has changed")
        np.testing.assert_array_equal(web["pts"], t.pts[row])
        np.testing.assert_array_equal(web["motion_ns"], self.ax.time_ns[self.ax.row_to_state[row]])
        # The scanned web is indexed by the old 3-D prediction, not by detector order.
        # Reassociate with the visible foot on reviewed mistakes only.
        self.reassign_steel(web)
        k = web["foot"].astype(int)
        n = len(t.frame)
        blade = dict(frame=t.frame, pts=t.pts, shot=t.shot)
        xyz = (web["position"] - z["shoe_anchor_local_m"][:, None]) @ z["shoe_mount_basis"].transpose(0, 2, 1)
        # A crossed-leg detection can yield two independent profiles of one
        # runner. Preserve both even if no profile of its neighbour survived.
        _, first, count = np.unique(row * 2 + k, return_index=True, return_counts=True)
        slot = np.ones(len(row), int)
        slot[first] = 0
        copies = int(count.max())
        if copies > 2:
            raise ValueError("Expected at most two runner searches per image")
        stride = web["position"].shape[0]
        xyz = np.tile(xyz, (1, copies, 1))
        for field in ("weight", "uv", "normal"):
            src = web[field]
            blade[field] = np.zeros((n, 2, copies * stride, *src.shape[2:]), np.float32)
            blade[field][row[:, None], k[:, None], slot[:, None] * stride + np.arange(stride)] = src
        blade["local_m"] = np.broadcast_to(xyz, (n, *xyz.shape)).copy()
        return a, blade

    def reassign_steel(self, web):
        apply_boot_associations(self.t, web["row"], web["foot"], "profile", self.boot_decisions)
        for entry in self.cfg.get("recovery_guides", []):
            lo, hi = entry["frame_range"]
            use = np.flatnonzero((web["frame"] > lo) & (web["frame"] < hi))
            self.reassign_points(web["row"][use], web["uv"][use].mean(1), web["foot"], use)
        self.review_points(web["row"], web["uv"].mean(1), web["foot"], "profile")

    def review_points(self, rows, uv, feet, kind):
        for m in self.cfg.get("reviewed_material", []):
            if kind not in m["sources"]:
                continue
            mask = (self.t.frame[rows] == m["frame"]) & (self.t.pts[rows] == m["pts"])
            lo, hi = m["x_range"]
            feet[mask & (uv[:, 0] >= lo) & (uv[:, 0] < hi)] = "LR".index(m["foot"])

    def reassign_points(self, rows, uv, feet, use):
        pts = self.pose["whole"][rows, 15:17, :2]
        d = norm(pts - uv[:, None])
        near = d.argmin(1)
        reliable = np.abs(d[:, 0] - d[:, 1]) > 26.0
        feet[use[reliable]] = self.assigned[rows, 15 + near][reliable] - 15

    def materials(self, z, *, metadata=None):
        base = self.source
        cfg = self.cfg
        geom = json.loads(str(z["assembly_registration_json"]))
        scan = load(base / "search.npz")
        screen = load(base / "screen.npz")
        auto = list(pf.material_records(scan, screen, np.ones(len(scan["row"]), bool), scale=0.60))
        pieces = []
        for recs in [read(base / "source_marks.json"), auto]:
            pts = list(pf.projected_material_rows(self.t, z, recs, geom))
            if metadata is not None:
                _, _, marks = pf.read_filmed_material(self.t, recs)
                _, part = np.where(marks[:, : pf.PROFILE_NAMES.index("fore_min"), 2] > 0)
                metadata.append(
                    (
                        np.full(len(part), "material" if recs is auto else "manual"),
                        np.asarray(pf.PROFILE_NAMES)[part],
                        pts[1].copy(),
                    )
                )
            if recs is not auto and self.boot_decisions:
                ri, k, xx, uv, w, sigma = pts
                old = k.copy()
                apply_boot_associations(self.t, ri, k, "manual", self.boot_decisions)
                ix = np.flatnonzero(old != k)
                local = (
                    np.einsum("nji,nj->ni", z["shoe_mount_basis"][old[ix]], xx[ix])
                    + z["shoe_anchor_local_m"][old[ix]]
                )
                xx[ix] = np.einsum(
                    "nij,nj->ni", z["shoe_mount_basis"][k[ix]], local - z["shoe_anchor_local_m"][k[ix]]
                )
            if recs is auto:
                ri, k, xx, uv, w, sigma = pts
                for entry in cfg["recovery_guides"]:
                    lo, hi = entry["frame_range"]
                    ix = np.flatnonzero((self.t.frame[ri] > lo) & (self.t.frame[ri] < hi))
                    old = k[ix].copy()
                    self.reassign_points(ri[ix], uv[ix], k, ix)
                    local = (
                        np.einsum("nji,nj->ni", z["shoe_mount_basis"][old], xx[ix])
                        + z["shoe_anchor_local_m"][old]
                    )
                    xx[ix] = np.einsum(
                        "nij,nj->ni", z["shoe_mount_basis"][k[ix]], local - z["shoe_anchor_local_m"][k[ix]]
                    )
                old = k.copy()
                apply_boot_associations(self.t, ri, k, "material", self.boot_decisions)
                self.review_points(ri, uv, k, "material")
                ix = np.flatnonzero(old != k)
                local = (
                    np.einsum("nji,nj->ni", z["shoe_mount_basis"][old[ix]], xx[ix])
                    + z["shoe_anchor_local_m"][old[ix]]
                )
                xx[ix] = np.einsum(
                    "nij,nj->ni", z["shoe_mount_basis"][k[ix]], local - z["shoe_anchor_local_m"][k[ix]]
                )
            pieces.append(pts)
        from .exposure_body_review import exposed_boot_vertices

        ids = np.unique(z["skate_mesh_faces"][z["skate_mesh_parts"] == "upper"])
        n = int(z["skate_upper_rings"])
        lip = int(z["skate_lip_index"])
        extra = []
        details = read(base / "free_boot_marks.json") + cfg.get("extra_reads", [])
        rims = read(base / "rim_marks.json")
        if metadata is not None:
            rows = details + rims
            metadata.append(
                (
                    np.asarray(["supplement" if i < len(details) else "rim" for i in range(len(rows))]),
                    np.asarray([m.get("region", "cuff") for m in rows]),
                    np.asarray(["LR".index(m["foot"]) for m in rows], int),
                )
            )
        if rims and self.boot_decisions:
            r = np.array([self.t.rows_at(m["pts"])[0] for m in rims])
            k = np.array(["LR".index(m["foot"]) for m in rims])
            apply_boot_associations(self.t, r, k, "rim", self.boot_decisions)
            for row, new in zip(rims, k):
                row["foot"] = "LR"[new]
        if rims and cfg.get("visible_rim_edge", False):
            from .programme_world_motion import ProgrammeMotion

            mo = ProgrammeMotion.from_exposures(self.t, z)
            rows = np.array([self.t.rows_at(m["pts"])[0] for m in rims])
            now = mo(mo.times[self.ax.row_to_state[rows]])
            for i, rim in enumerate(rims):
                k = "LR".index(rim["foot"])
                ray = self.t.c[rows[i], :3] - now["joints"][i, 7 + k]
                view = ray @ now["rotations"][i, 7 + k]
                rim["rim_index"] = visible_rim_vertex(
                    z["skate_mesh_local_m"][k, ids],
                    z["shoe_mount_basis"][k],
                    z["shoe_anchor_local_m"][k],
                    lip,
                    z["skate_dimensions_m"][0],
                    view,
                )
        for rim in rims:
            details.append(dict(**rim, region="cuff", uv=[rim["u"], rim["v"]]))
        for rec in details:
            k = "LR".index(rec["foot"])
            (r,) = np.where((self.t.pts == rec["pts"]) & (self.t.frame == rec["frame"]))[0]
            v = exposed_boot_vertices(z, self.ax.row_to_state[r])[k, ids]
            pts = dict(
                cuff=(v[3] + v[6 * lip + 3]) * 0.5,
                toe=v[6 * (n - 2) : 6 * (n - 1)].mean(0),
                tail=z["skate_edge_local_m"][k, :, 0].mean(0),
                front=z["skate_edge_local_m"][k, :, -1].mean(0),
            )
            if "rim_index" in rec:
                pts["cuff"] = v[rec["rim_index"]]
            sigma = 5.0 if rec["region"] == "cuff" else 3.6
            boost = cfg.get("reviewed_material_weight", 1.0) if rec["region"] != "cuff" else 1.0
            extra.append(
                (r, k, pts[rec["region"]], rec["uv"], [1.85 * rec["weight"] * boost] * 2, [sigma] * 2)
            )
        pieces.append([np.asarray(q) for q in zip(*extra)])
        return [np.concatenate(x) for x in zip(*pieces)]

    def material_readback(self, packet):
        """Raw pixel residuals for each solved feature and each normal on the steel.

        Keep the motion and presentation indices, the original feet and any
        association decision. Downweighted axes are not reported as exact.
        """
        from .programme_world_motion import ProgrammeMotion

        t = self.t
        mo = ProgrammeMotion.from_exposures(t, packet)
        st = mo(mo.times)
        J, R = st["joints"], st["rotations"]
        meta = []
        row, foot, xyz, uv, weight, sigma = self.materials(packet, metadata=meta)
        source, part, raw = [np.concatenate(x) for x in zip(*meta)]
        if not len(row) == len(part) == len(raw) == len(source):
            raise ValueError("Lost material records")
        index = self.ax.row_to_state[row]
        world = J[index, foot + 7] + np.einsum("nij,nj->ni", R[index, foot + 7], xyz)
        pred = pf.optical_batch(t.c[row], world[:, None])[:, 0]
        delta = pred - uv
        delta[weight <= 0] = 0.0
        active = (weight > 0).any(1)
        error = np.where(active, norm(delta), np.nan)

        steel = load(self.source / "web.npz")
        if str(steel["assembly_sha256"]) != str(packet["assembly_sha256"]):
            # A remounted boot can keep the identical runner. Only reuse
            # measurements in its own material frame, never ankle-local xyz.
            from .programme_source_steel import registered_web

            if (str(steel["assembly_sha256"]) != str(packet.get("parent_assembly_sha256", ""))
                    or any(str(steel[k]) != str(packet[k]) for k in ("camera_sha256", "source_sha256"))):
                raise ValueError("Measured profiles belong to different equipment")
            current = registered_web(packet, steel["frac"])[0]
            np.testing.assert_allclose(current, steel["position"], rtol=0., atol=1.e-5)
        r = steel["row"]
        s = self.ax.row_to_state[r]
        np.testing.assert_array_equal(t.pts[r], steel["pts"])
        np.testing.assert_array_equal(self.ax.time_ns[s], steel["motion_ns"])
        before = steel["foot"].copy()
        self.reassign_steel(steel)
        side = steel["foot"].astype(int)
        base = steel["position"] - packet["shoe_anchor_local_m"][:, None]
        loc = base @ packet["shoe_mount_basis"].transpose(0, 2, 1)
        points = J[s, 7 + side, None] + loc[side] @ R[s, 7 + side].swapaxes(-1, -2)
        normal = steel["normal"]
        d = pf.optical_batch(t.c[r], points) - steel["uv"]
        return dict(
            row=row,
            frame=t.frame[row],
            pts=t.pts[row],
            state=index,
            motion_ns=self.ax.time_ns[index],
            source=source,
            part=part,
            raw_foot=raw,
            foot=foot,
            uv=uv,
            predicted=pred,
            error=error,
            weight=weight,
            sigma=sigma,
            active=active,
            web_row=r,
            web_frame=t.frame[r],
            web_pts=t.pts[r],
            web_raw_foot=before,
            web_foot=side,
            web_signed=(d * normal).sum(-1),
            web_used=steel["weight"] > 0,
        )

    def solver(self, z, steps):
        from .coupled_local_refiner import ExposureLocalRefiner

        masks, steel = self.evidence(z)
        engine = ExposureLocalRefiner(
            self.t,
            z,
            self.pose,
            masks,
            steel,
            config=dict(s1_steps=steps[0], s2_steps=steps[1], material_weight=12.0, w_src_obs_scale=1.18),
        )
        engine.add_material_points(*self.materials(z))
        return engine

    def seed(self):
        from .programme_skate_assembly import refresh_shin_flex

        z = {k: v.copy() for k, v in self.origin.items() if not k.startswith("stance_ik_curve_")}
        z["key_association"] = self.assigned
        for g in self.cfg["recovery_guides"]:
            l, r = [np.argmin(abs(self.fs - i)) for i in g["frame_range"]]
            for k in g["joints"]:
                q = z["local_quaternion"][:, k]
                q[l + 1 : r] = Slerp(self.ax.seconds[[l, r]], Rotation.from_quat(q[[l, r]]))(
                    self.ax.seconds[l + 1 : r]
                ).as_quat()
        self.contacts(z)
        z["recovery_seed"] = np.asarray(json.dumps(self.cfg["recovery_guides"], sort_keys=True))
        return refresh_shin_flex(z)

    def contacts(self, z):
        score = load(self.initial.with_name(self.initial.stem + "_score.npz"))
        low = score["steel_lowest"][:, :, 2]
        support = z["fitted_support"].copy()
        normal = (z["event_kind"] == "glide") & ~z["source_lower_body_inferred"]
        near = (low < 0.004) & (low[:, ::-1] > 0.022) & normal[:, None]
        support[near] = np.maximum(support[near], 0.72)
        support[near[:, ::-1]] = 0.0
        for item in self.cfg["stance_review"]:
            a, b = item["frame_range"]
            support[(self.fs >= a) & (self.fs <= b)] = [float(k in item["support"]) for k in "LR"]
        z["fitted_support"] = support

    def path(self, name):
        return self.initial if name == "base" else self.work / (name + ".npz")

    def output_path(self, name, parent):
        """Reject output aliases of the assembly seed or input trajectory."""
        if not name or Path(name).name != name:
            raise ValueError("Expected a local trajectory name")
        dest = self.path(name)
        for source in (self.initial, self.path(parent)):
            if dest.resolve() == source.resolve() or (
                dest.exists() and source.exists() and dest.samefile(source)
            ):
                raise ValueError("Refusing to overwrite the assembly or parent trajectory")
        return dest

    def fit_grips(self, parent, name, steps=350, count=144, *, retain=None):
        """Fit fingers, wrist and hold station in the moving boot frame."""
        import torch
        from .programme_grasp import BootDistance, MountedHand
        from .exposure_body_fit import support_frame
        from .body_prior import SMPLX_MODEL
        from .programme_world_motion import ProgrammeMotion, quat_matrices
        from .exposure_body_review import surface_batches

        torch.set_num_threads(2)
        z = load(self.path(parent))
        motion = ProgrammeMotion.from_exposures(self.t, z)
        pose = motion(motion.times)
        R, J = pose["rotations"], pose["joints"]
        lib = self.cfg["grips"]
        grid = load(self.work / "field.npz")
        if str(grid["assembly_sha256"]) != str(z["assembly_sha256"]):
            raise ValueError("Shoe field and grip geometry mismatch")
        sdf = BootDistance(grid)
        with np.load(SMPLX_MODEL) as source:
            model = {
                k: source[k]
                for k in ["v_template", "shapedirs", "posedirs", "weights", "hands_meanl", "hands_meanr"]
            }
        hands = [MountedHand(model, z, k) for k in (0, 1)]
        ranges = [support_frame(self.t, spec) for spec in lib]
        work = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in ranges]))
        ix = np.concatenate([hand.ids for hand in hands])
        measured = np.concatenate(
            [v for _, v, _ in surface_batches(motion, z, motion.times[work], selection=ix)]
        )
        local = quat_matrices(z["local_quaternion"])
        out = self.work / name
        out.mkdir(exist_ok=True)
        regions = []
        # A second hand joining a previously solved grip must see that
        # hand's actual surface, not the best-ranked alternative after a refit.
        if retain and not set(retain).issubset(range(len(lib))):
            raise ValueError("Unknown grip to retain")
        for j, (spec, (l, r)) in enumerate(zip(lib, ranges)):
            k = "LR".index(spec["hand"])
            side = "LR".index(spec["side"])
            if retain and j in retain:
                from rinkspace.ptz_storage import link_or_copy

                source = self.work / retain[j] / f"grip{j}.npz"
                target = out / source.name
                item = load(source)
                choice = int(item["choice"])
                if (
                    any(str(z[key]) != str(item[key]) for key in ("assembly_sha256", "source_sha256"))
                    or (int(item["hand"]), int(item["foot"]), str(item["target"]))
                    != (k, side, spec["target"])
                    or choice != int(spec.get("choice", choice))
                ):
                    raise ValueError("Unmatched grip to retain")
                if not target.exists():
                    link_or_copy(source, target)
                if digest(source) != digest(target):
                    raise ValueError("Different preexisting grip")
                regions.append((l, r, side, item["skin"][choice]))
                continue
            output = out / f"grip{j}.npz"
            if output.exists() and (output.is_symlink() or output.stat().st_nlink > 1):
                raise ValueError("Cannot overwrite a shared grip")
            wrist = 20 + k
            rows = np.arange(l, r + 1)
            Q = (R[rows, 7 + side] @ z["shoe_mount_basis"][side]).transpose(0, 2, 1)
            rotation = Q @ R[rows, wrist]
            P = (Q @ (J[rows, wrist] - J[rows, 7 + side])[:, :, None]).squeeze(-1) + z["shoe_anchor_local_m"][
                side
            ]
            sl = slice(None, len(hands[0].ids)) if k == 0 else slice(len(hands[0].ids), None)
            hand = hands[k]
            sample = (measured[np.searchsorted(work, rows), sl] - J[rows, wrist, None]) @ R[rows, wrist]
            base = 25 + 15 * k
            _, neutral = hand.skin(hand.t(local[rows, base : base + 15]))
            hand.correction = (hand.t(sample) - neutral).median(0).values
            other = next((mesh for i, h, f, mesh in regions if i <= r and h >= l and f == side), None)
            chain = [
                P + (Q @ (J[rows, h] - J[rows, wrist])[:, :, None])[:, :, 0] for h in (wrist - 4, wrist - 2)
            ]
            cand = hand.select_grasp(
                sdf,
                z,
                spec["target"],
                P,
                rotation,
                other=other,
                chain=chain,
                seed=j * 79 + 17,
                steps=steps,
                count=count,
                withdrawal=True,
                forearm_margin_m=float(spec.get("forearm_margin_m", 0.0)),
            )
            preferred = 0
            if self.cfg.get("rank_grasp_orbit"):
                from .programme_grasp import grasp_orbit_scores

                cost = grasp_orbit_scores(z, J[rows], R[rows], k, side, cand)
                intrusion = np.minimum(cand["bones"] - 0.002, 0.0) / 0.001
                rank = cost + 0.6 * cand["score"] + intrusion**2
                cand.update(orbit_cost=cost, combined_score=rank)
                preferred = int(rank.argmin())
            choice = spec.get("choice", preferred)
            np.savez_compressed(
                out / f"grip{j}.npz",
                **cand,
                assembly_sha256=z["assembly_sha256"],
                source_sha256=z["source_sha256"],
                hand=k,
                foot=side,
                target=spec["target"],
                action_cfg_sha256=digest(self.binding),
                reference_sha256=digest(self.path(parent)),
                choice=choice,
            )
            regions.append((l, r, side, cand["skin"][choice]))
            print(
                "mounted grasp",
                j,
                spec["target"],
                {
                    f: np.round(cand[f][choice] * 1000, 2)
                    for f in ("position", "gap", "penetration", "bones", "opposition")
                },
                flush=True,
            )

    def action_engine(self, z, solver, rims, grasp, skin):
        from .exposure_action_refiner import ExposureActionRefiner
        from .programme_grasp import BootDistance
        from .exposure_body_review import surface_batches
        from .programme_world_motion import ProgrammeMotion
        from .programme_world_contacts import LayeredContact

        cfg = self.cfg
        marks = self.extra.copy()
        for item in read(self.source / "arms_reread.json")["guides"]:
            marks.append(
                dict(**item, landmark=item["side"] + "W", u=item["uv"][0], v=item["uv"][1], sigma_px=6.0)
            )
        engine = ExposureActionRefiner(
            solver,
            self.t,
            cfg,
            self.pose,
            self.events,
            load(self.work / "subject.npz"),
            marks,
            windows=cfg.get("refine_windows"),
        )
        grid = load(self.work / "field.npz")
        if str(grid["assembly_sha256"]) != str(z["assembly_sha256"]):
            raise ValueError("Contact grid belongs to another shoe")
        engine.boot_field = BootDistance(grid)
        if rims or skin:
            # A seed can differ from the registered parent even at the
            # same hash. Keep the surface of unsaved iterates in memory.
            motion = ProgrammeMotion.from_exposures(self.t, z)
            surface = None
            for i, mesh, _ in surface_batches(motion, z, motion.times):
                if surface is None:
                    surface = np.empty((len(motion.times), *mesh.shape[1:]), np.float32)
                surface[i : i + len(mesh)] = mesh
        if rims:
            with np.load(self.work / (rims + "_rims.npz")) as src:
                data = {k: src[k] for k in src.files if k != "bgr"}
            for rec in cfg.get("rim_order", []):
                use = (data["frame"] >= rec["frame_range"][0]) & (data["frame"] <= rec["frame_range"][1])
                swap = use & np.isin(data["joint"], [7, 8])
                for field in ("v0", "v1"):
                    data[field][swap] += (15 - 2 * data["joint"][swap]) * z["skate_mesh_local_m"].shape[1]
                data["joint"][swap] = 15 - data["joint"][swap]
                # A partial silhouette of overlapping legs is not a reliable
                # measurement of the occluded shin's surface.
                data["quality"][use & np.isin(data["joint"], [1, 2, 4, 5])] *= 0.22
            engine.bind_visible_rims(data, skin=surface)
            del data
        if grasp:
            library = {i: load(self.work / grasp / f"grip{i}.npz") for i in range(len(cfg["grips"]))}
            engine.bind_grasps(library)
        engine.bind_camera_hands(self.pose, self.origin)
        if skin:
            engine.skin_planes = LayeredContact(engine, surface)
            for name in cfg.get("witnesses", []):
                evidence = load(self.work / name)
                engine.skin_planes.bind_witnesses(engine, evidence, self.parent_hash)
        if cfg.get("turn_marks"):
            engine.bind_phase(cfg["turn_marks"])
        if cfg.get("sweep_files"):
            spans = []
            for name in cfg["sweep_files"]:
                spans.extend(read(self.work / name))
            engine.bind_sweep(spans, z if cfg.get("sweep_from_parent") else self.origin)
        return engine

    def detail(self, parent, opts):
        """Continue from a registered take without reinterpreting its source aliases."""
        import torch
        from .exposure_action_refiner import ExposureActionRefiner

        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        if digest(parent) != opts["parameter_sha256"] or digest(self.binding) != opts["binding_sha256"]:
            raise ValueError("Unmatched detail input")
        z = load(parent)
        np.testing.assert_array_equal(self.assigned, z["key_association"])
        solver = self.solver(z, [0, 0])
        marks = self.extra.copy()
        for item in read(self.source / "arms_reread.json")["guides"]:
            marks.append(
                dict(**item, landmark=item["side"] + "W", u=item["uv"][0], v=item["uv"][1], sigma_px=6.0)
            )
        engine = ExposureActionRefiner(
            solver, self.t, self.cfg, self.pose, self.events, load(self.work / "subject.npz"), marks
        )
        from .programme_grasp import BootDistance

        grid = load(self.work / "field.npz")
        if str(grid["assembly_sha256"]) != str(z["assembly_sha256"]):
            raise ValueError("Mismatched boot field")
        engine.boot_field = BootDistance(grid)
        if opts.get("clearance"):
            engine.bind_sweep(opts["clearance"], z)
        engine.bind_camera_hands(self.pose, self.origin)
        if opts.get("skin"):
            from .exposure_body_review import surface_hot_cache
            from .programme_world_contacts import LayeredContact

            cache = surface_hot_cache(self.t, z, parent, self.surface_root)
            engine.skin_planes = LayeredContact(engine, np.load(cache, mmap_mode="r"))
            for name in opts["skin"].get("witnesses", ()):
                evidence = load(self.work / name)
                engine.skin_planes.bind_witnesses(engine, evidence, opts["parameter_sha256"])
        settings = dict(
            opts,
            _free_count=len(read(self.source / "free_boot_marks.json")),
            _rim_count=len(read(self.source / "rim_marks.json")),
        )
        changes = guided_detail(engine, settings)
        return self.finish_detail(z, changes, opts), changes

    def finish_detail(self, z, changes, opts):
        """Replay the angular and glide solution, then check ice between knots."""
        scale = np.ones(len(self.fs))
        if opts.get("overlap"):
            scale = overlap_scale(self.ax.time_ns, **opts["overlap"])
        result = apply_detail(self.t, z, changes, scale=scale)
        if opts.get("interstitial_ice"):
            ice = opts["interstitial_ice"]
            sub = int(ice["subdivisions"])
            result = ef.between_exposure_clearance(self.t, result, sub=sub, margin_m=ice["margin_m"])
            result["clearance_substeps"] = np.asarray(sub)
        result = hand_passages(self.t, dict(result, detail_scale=scale), opts.get("hand_passages"))
        if opts.get("glide_tangents"):
            reference = blade_motion(self.t, z, 1)["eligible"]
            result = self.finish_tangents(result, reference, opts)
        if opts.get("rolling_support"):
            sub = int(opts["interstitial_ice"]["subdivisions"])
            result = rolling_support(self.t, result, opts["rolling_support"], sub)
        return result

    def finish_tangents(self, packet, reference, opts):
        """Rebuild the ice correction whenever the interpolation changes."""
        solved = glide_tangents(self.t, packet, reference, **opts["glide_tangents"])
        clean = {k: v for k, v in solved.items() if not k.startswith("stance_ik_curve_")}
        ice = opts["interstitial_ice"]
        sub = int(ice["subdivisions"])
        result = ef.between_exposure_clearance(self.t, clean, sub=sub, margin_m=ice["margin_m"])
        return dict(result, clearance_substeps=np.asarray(sub))

    def refine_contacts(self, parent, opts, *, change=None, grip=None):
        """Solve or replay the registered two-foot and two-hand refinement against the same observations."""
        if digest(parent) != opts["parameter_sha256"] or digest(self.binding) != opts["binding_sha256"]:
            raise ValueError("Different parent or exposure binding")
        packet = load(parent)
        if (
            str(packet["camera_sha256"]) != opts["camera_sha256"]
            or str(packet["source_sha256"]) != opts["source_sha256"]
        ):
            raise ValueError("Different camera lock or programme source")
        gp = opts.get("paired")
        if gp:
            spec = self.cfg["grips"][gp["index"]]
        elif grip is not None:
            raise ValueError("Grasp replay requires its source and hold binding")
        if gp and grip is None:
            grip = fit_paired_grip(
                self.t,
                packet,
                spec,
                load(self.root / gp["other"]),
                load(self.root / gp["library"]),
                load(self.root / gp["field"]),
                gp,
            )
        if change is None:
            change = fit_blade_paths(self, packet, opts)
        return self.finish_contacts(packet, change, opts, grip=grip)

    def finish_contacts(self, packet, change, opts, *, grip=None):
        """Apply a stored blade path and any coupled grip to exactly this in-memory parent."""
        gp = opts.get("paired")
        if bool(gp) != (grip is not None):
            raise ValueError("Paired grip settings and records disagree")
        improved = packet
        if gp:
            spec = self.cfg["grips"][gp["index"]]
            improved = replace_grip(self.t, packet, spec, grip, gp["candidate"], **gp["transition"])
        improved, strength = apply_blade_paths(self.t, improved, change, opts)
        turns = list(opts.get("free_turns", ()))
        if opts.get("turn"):
            turns.append(opts["turn"])
        for spec in turns:
            improved = fit_free_turn(self, improved, spec, reference=packet)
        improved = glide_tangents(
            self.t, improved, change["cruise"], reviewed=change["arcs"], **opts["glide_tangents"]
        )
        ice = opts["interstitial_ice"]
        result = ef.between_exposure_clearance(
            self.t, improved, sub=ice["subdivisions"], margin_m=ice["margin_m"]
        )
        result["clearance_substeps"] = np.asarray(ice["subdivisions"])
        return result, dict(change, reach_blend=strength), grip

    def replay_solution(self, recipe):
        """Reconstruct from a seated solve and the fitted updates, without a GPU or optimizer.

        Keep the plates, action labels and primary-vs-repeated PTS mapping
        from the source fit. All files are relative to this take's work area.
        """
        from hashlib import sha256
        from io import BytesIO

        if (
            recipe.get("schema") != "rinkspace.exposure_solution.v1"
            or digest(self.binding) != recipe["binding_sha256"]
        ):
            raise ValueError("Different exposure binding")

        def verified(entry):
            path = (self.work / entry["file"]).resolve()
            if not path.is_relative_to(self.work.resolve()) or digest(path) != entry["sha256"]:
                raise ValueError("Changed or misplaced motion input")
            return path

        if recipe.get("arm_checks"):
            ledger = read(verified(recipe["arm_checks"]))
            if (
                ledger["camera_sha256"] != self.cfg["camera_sha256"]
                or ledger["source_sha256"] != self.cfg["source_sha256"]
                or ledger["pose_sha256"] != digest(self.root / self.cfg["pose"])
            ):
                raise ValueError("Arm passage evidence belongs to another take")
        parent = recipe["checkpoint"]
        current = parent["sha256"]
        packet = load(verified(parent))
        for key in ("source_sha256", "camera_sha256"):
            if str(packet[key]) != self.cfg[key] or recipe[key] != self.cfg[key]:
                raise ValueError("Camera or source changed")
        np.testing.assert_array_equal(packet["motion_state_ns"], self.ax.time_ns)
        np.testing.assert_array_equal(packet["key_association"], self.assigned)

        for stage in recipe["stages"]:
            if current != stage["parent_sha256"]:
                raise ValueError("Out-of-order motion update")
            mode = stage["method"]
            if mode in ("detail", "contacts"):
                opts = read(verified(stage["options"]))
                change = load(verified(stage["change"]))
                if (
                    current != opts["parameter_sha256"]
                    or opts["binding_sha256"] != recipe["binding_sha256"]
                    or any(opts[k] != self.cfg[k] for k in ("camera_sha256", "source_sha256"))
                ):
                    raise ValueError("Different source for saved solution")
                if mode == "detail":
                    packet = self.finish_detail(packet, change, opts)
                else:
                    grip = load(verified(stage["grip"])) if stage.get("grip") else None
                    packet, _, _ = self.finish_contacts(packet, change, opts, grip=grip)
            elif mode in ("joint_support", "reacquire_support"):
                from .programme_joint_support import reacquire_support, reconstruct

                previous_support = packet
                change = load(verified(stage["change"]))
                if mode == "reacquire_support":
                    evidence = load(verified(stage["observations"]))
                    if str(evidence["source_parent"]) != current:
                        raise ValueError("Different parent for tracking observations")
                    np.testing.assert_array_equal(evidence["pts"], self.t.pts[ef.primary(self.t)])
                    np.testing.assert_array_equal(change["live"], evidence["control"].max(axis=1) > 0)
                    if "foot_live" in change:
                        np.testing.assert_array_equal(change["foot_live"], evidence["control"] > 0)
                    np.testing.assert_array_equal(change["support"], evidence["support"])
                    packet = reacquire_support(self.t, packet, change)
                else:
                    mounted = load(verified(stage["mounted"]))
                    if (str(mounted["parent_assembly_sha256"]) != str(packet["assembly_sha256"])
                            or str(mounted["assembly_sha256"]) != digest(verified(stage["assembly"]))):
                        raise ValueError("Incompatible remounted skate")
                    verified(stage["observations"])
                    contacts = load(verified(stage["contacts"]))
                    np.testing.assert_array_equal(contacts["pts"], self.t.pts[ef.primary(self.t)])
                    packet = reconstruct(packet, mounted, change)
                    support = packet["fitted_support"].copy()
                    support[contacts["lift_mm"] > 0] = 0.
                    support[contacts["ground"]] = .72
                    packet["fitted_support"] = support
                corrections = load(verified(stage["offsets"]))
                for delta in corrections["delta"]:
                    packet = offset_ankles(self.t, packet, delta)
                if "rates" in corrections:
                    rates = corrections["rates"]
                    if rates.shape != (len(self.ax.time_ns), 6, 3) or not np.isfinite(rates).all():
                        raise ValueError("Invalid stance tangent update")
                    packet["stance_local_rate_rad_s"] = rates
                for item in stage.get("relief", []):
                    correction = load(verified(item))
                    if "ankle_m" in correction:
                        packet = offset_ankles(self.t, packet, correction.pop("ankle_m"))
                    if correction:
                        packet = finish_relief(self.t, packet, correction)
                if stage.get("blade_paths"):
                    revised = load(verified(stage["blade_paths"]))
                    packet, _ = apply_blade_paths(self.t, packet, revised, stage["path_options"])
                    for delta in revised["delta"]:
                        packet = offset_ankles(self.t, packet, delta)
                    packet["stance_local_rate_rad_s"] = revised["rates"]
                n = int(stage["subdivisions"])
                packet = ef.between_exposure_clearance(self.t, packet, sub=n, margin_m=stage["margin_m"])
                packet["clearance_substeps"] = np.asarray(n)
                if stage.get("rolling_support"):
                    packet = rolling_support(self.t, packet, stage["rolling_support"], n)
                for grip in stage.get("carry_grasps", []):
                    packet = carry_grasp(self.t, previous_support, packet, **grip)
                if stage.get("profile_sole"):
                    packet = ef.fit_boot_lining(packet, profile_sole=True)
            elif mode == "short_flight":
                packet = apply_short_flight(self.t, packet, load(verified(stage["change"])))
                n = int(stage["subdivisions"])
                packet = ef.between_exposure_clearance(self.t, packet, sub=n, margin_m=stage["margin_m"])
                packet["clearance_substeps"] = np.asarray(n)
            elif mode == "grip_clearance":
                changes = load(verified(stage["change"]))
                np.testing.assert_array_equal(packet["contact_curve_ns"], changes["motion_ns"])
                packet = mounted_wrist_correction(
                    self.t, packet, stage["hand"], stage["foot"], changes["offsets_m"]
                )
                previous = json.loads(str(packet.get("duplicate_wrists_json", "[]")))
                reviews = previous + stage.get("duplicate_wrists", [])
                packet["key_association"] = duplicate_wrists(self.t, packet["key_association"], reviews)
                packet["duplicate_wrists_json"] = json.dumps(reviews)
            elif mode == "separate":
                delta = load(verified(stage["change"]))["ankle_m"]
                packet = offset_ankles(self.t, packet, delta)
                n = int(stage["subdivisions"])
                packet = ef.between_exposure_clearance(self.t, packet, sub=n, margin_m=stage["margin_m"])
                packet["clearance_substeps"] = np.asarray(n)
            elif mode == "transfer":
                curves = load(verified(stage["change"]))
                packet = restore_transfer(packet, curves, current)
            elif mode == "relief":
                meta = read(verified(stage["options"]))
                fit = read(verified(stage["fit"]))
                if (
                    current != meta["sha256"]
                    or current != fit["parameter_sha256"]
                    or fit["camera_sha256"] != self.cfg["camera_sha256"]
                    or meta["parent"] != fit["parent"]
                ):
                    raise ValueError("Different motion for surface relief")
                packet = finish_relief(self.t, packet, load(verified(stage["change"])))
                if meta["passages"]:
                    packet = hand_passages(self.t, packet, meta["passages"])
                if meta["ankles"]:
                    if stage["ankles"]["file"] != meta["ankles"]:
                        raise ValueError("Different ankle correction")
                    packet = offset_ankles(self.t, packet, load(verified(stage["ankles"]))["ankle_m"])
                n = int(meta["subdivisions"])
                packet = ef.between_exposure_clearance(self.t, packet, sub=n, margin_m=meta["margin_m"])
                packet["clearance_substeps"] = np.asarray(n)
            elif mode == "passage":
                packet = hand_passages(self.t, packet, stage["passages"])
            else:
                raise ValueError("Unknown motion update")
            with BytesIO() as encoded:
                np.savez(encoded, **packet)
                current = sha256(encoded.getbuffer()).hexdigest()
            if current != stage["sha256"]:
                if "reference" not in stage:
                    raise ValueError(f"{mode} replay differs from fitted output ({current})")
                # The reference is only a comparison target. Continue from
                # the newly reconstructed packet, retaining roundoff.
                path = verified(dict(file=stage["reference"], sha256=stage["sha256"]))
                verify_motion_samples(packet, load(path))
                current = stage["sha256"]
        if current != recipe["sha256"]:
            raise ValueError("Incomplete exposure solution")
        return packet

    def bind_review(self, fitted, recipe_path):
        """Bind a replayed solve to the source, equipment and immutable camera lock.

        No kinematic field changes. Keep the original optimizer provenance,
        including any action configuration that preceded the final refinement.
        """
        recipe_path = Path(recipe_path)
        recipe = read(recipe_path)
        if digest(fitted) != recipe["sha256"] or digest(self.binding) != recipe["binding_sha256"]:
            raise ValueError("Unverified fitting inputs")
        if not recipe["stages"] or recipe["stages"][-1]["sha256"] != recipe["sha256"]:
            raise ValueError("Incomplete fitting record")
        path = self.binding.parent / self.cfg["lock"]
        registration, track = ef.frozen_camera(path)
        z = load(fitted)
        lock = digest(path)
        if "lock_sha256" in z and str(z["lock_sha256"]) != lock:
            raise ValueError("Conflicting camera lock")
        for key, regkey in (("camera_sha256", "sha256"), ("source_sha256", "source_sha256")):
            if str(z[key]) != registration[regkey] or recipe[key] != registration[regkey]:
                raise ValueError("The final motion and locked camera disagree")
        np.testing.assert_array_equal(z["motion_state_ns"], track.motion_axis().time_ns)
        np.testing.assert_array_equal(self.t.frame, track.frame)
        np.testing.assert_array_equal(self.t.pts, track.pts)
        for field, name in (("assembly_sha256", "assembly.json"), ("action_subject_sha256", "subject.npz")):
            if str(z[field]) != digest(self.work / name):
                raise ValueError("The subject or the skate fit changed")
        return dict(
            z,
            lock_sha256=lock,
            detail_binding_sha256=recipe["binding_sha256"],
            fitted_sha256=recipe["sha256"],
            solution_recipe_sha256=digest(recipe_path),
        )

    def assess(self, name):
        from rinkspace.programme_report_html import render_report_html

        path = self.path(name)
        z = load(path)
        scores = ef.assess(self.t, z, self.pose, self.events, layers=self.pose)
        np.savez(self.work / (name + "_score.npz"), **scores)
        c = self.cfg
        trajectory = {}
        # Construct the measured steel stations and mounted blade axes in
        # world coordinates before classifying support and edge phases.
        report = ef.exposure_report(
            self.t, z, c, c["rink_geometry_m"], digest(path), trajectory_out=trajectory
        )
        np.savez(self.work / (name + "_traj.npz"), **trajectory)
        (self.work / (name + "_report.json")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), "utf8"
        )
        (self.work / (name + "_report.html")).write_text(render_report_html(report), "utf8")
        print("distance", trajectory["cumulative_active_m"][-1], trajectory["cumulative_m"][-1])
        return trajectory

    def render(self, name, path, *, source=None, dissolve=None, skin_digest=None, motion_pair=None):
        from fractions import Fraction
        from . import exposure_body_review as rev

        z = load(self.path(name))
        if source is None:
            source = AssetStore(Path.cwd()).data / self.cfg["analysis_stream"]
        source = Path(source)
        if digest(source) != self.cfg["source_sha256"]:
            raise ValueError("Mismatched video source")
        if skin_digest is not None and skin_digest != digest(self.path(name)):
            raise ValueError("Mismatched skin parameter digest")
        target = rev.surface_hot_cache(self.t, z, self.path(name), self.surface_root)
        alpha = {}
        if dissolve is not None:
            start, end = [int(np.flatnonzero(self.t.frame == f)[0]) for f in dissolve]
            take = np.stack(
                [
                    img[110:-60:6, 110:-110:6].copy()
                    for img in rev.source_sequence(source, self.t.pts[start : end + 1], self.t.time_base)
                ]
            ).astype(float)
            d = take[-1] - take[0]
            distinct = abs(d) > 128
            if distinct.sum() < 256:
                raise ValueError("Insufficient contrast for the opening dissolve")
            for i, frame in enumerate(take):
                x = np.median((frame[distinct] - take[0][distinct]) / d[distinct])
                alpha[int(self.t.frame[start + i])] = float(np.clip(x, 0, 1))
            (self.work / (name + "_display_mix.json")).write_text(json.dumps(alpha), "utf8")
        rev.render(
            self.t,
            z,
            np.load(target, mmap_mode="r"),
            source,
            path,
            rate=Fraction(*self.cfg["frame_rate"]),
            trajectory=load(self.work / (name + "_traj.npz")),
            overlay_opacity=alpha,
            motion_pair=motion_pair,
        )

    def restore_leg_seed(self, z, rec):
        """Restart an ambiguous leg from a different fit to this same footage."""
        from .programme_held_pose import blend_rotation
        from .programme_world_motion import quat_matrices, align_quaternion_signs

        src = self.path(rec["reference"])
        if digest(src) != rec["sha256"]:
            raise ValueError("New source for the pose seed")
        other = load(src)
        for key in ("assembly_sha256", "motion_state_ns", "camera_sha256", "source_sha256"):
            np.testing.assert_array_equal(z[key], other[key])
        a, b = rec["pts_range"]
        p = self.t.pts[self.s]
        weight = np.interp(p, [a - rec["blend_pts"], a, b, b + rec["blend_pts"]], [0, 1, 1, 0])
        i = np.flatnonzero(weight > 0)
        k = "LR".index(rec["side"])
        levels = [7, 10] if rec.get("ankle_only") else [1, 4, 7]
        index = np.ix_(i, np.array(levels) + k)
        q = z["local_quaternion"]
        old = quat_matrices(q[index])
        new = quat_matrices(other["local_quaternion"][index])
        q[index] = ef.make_quat(blend_rotation(old, new, weight[i, None, None]))
        z["local_quaternion"] = align_quaternion_signs(q)
        if "stance_local_rate_rad_s" in z:
            z["stance_local_rate_rad_s"][i, k::2] *= 1 - weight[i, None, None]
        from .programme_skate_assembly import refresh_shin_flex

        return refresh_shin_flex(z)

    def refine(self, name, parent, steps, *, rims=None, local=False, grasp=None, skin=True):
        import torch
        from .programme_skate_assembly import refresh_shin_flex

        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        dest = self.output_path(name, parent)
        self.parent_hash = digest(self.path(parent))
        z = self.seed() if parent == "base" else load(self.path(parent))
        for rec in self.cfg.get("leg_restart", []):
            if rec["parent"] == parent:
                z = self.restore_leg_seed(z, rec)
        solver = self.solver(z, steps)
        if local:
            record = solver.run_local()
            result = refresh_shin_flex(solver.export_samples())
            log = record["history"]
        else:
            engine = self.action_engine(z, solver, rims, grasp, skin)
            result = engine.run(steps)
            log = engine.log
        result.update(
            action_cfg_sha256=digest(self.binding),
            action_parent_sha256=digest(self.path(parent)),
            action_subject_sha256=digest(self.work / "subject.npz"),
        )
        assert np.isfinite(result["local_quaternion"]).all()
        np.savez(dest, **result)
        meta = dict(
            name=name,
            parent=parent,
            steps=steps,
            rims=rims,
            grasp=grasp,
            skin=skin,
            local=local,
            history=log,
            sha256=digest(self.path(name)),
            config=self.cfg,
        )
        (self.work / (name + "_optim.json")).write_text(
            json.dumps(meta, indent=1, default=lambda x: np.asarray(x).tolist()), "utf8"
        )
        print("saved", name, meta["sha256"], flush=True)

    def settle(self, parent, name, *, floor_sub=48, grip_sub=8):
        """Seat supported knots, then solve interstitial grip and steel clearance.

        This stage cannot change the identity, flight segmentation or mounting
        transform. Keep the vertical adjustment for review on the motion clock.
        """
        from .programme_world_motion import ProgrammeMotion
        from .programme_grasp import contact_motion, BootDistance

        dest = self.output_path(name, parent)
        z = load(self.path(parent))
        mo = ProgrammeMotion.from_exposures(self.t, z)
        now = mo(mo.times)
        low = ef.minima(z, now)[0][:, :, 2].min(1)
        support = (~z["air"].astype(bool)) & (z["event_kind"] != "knee_slide")
        shift = np.where(support & (low < 0.008), 0.00006 - low, np.maximum(0.0, -low))
        if np.max(abs(shift)) > 0.008:
            raise ValueError("Recheck support and ice before seating")
        z["pelvis_world_m"][:, 2] += shift
        z["seated_delta_m"] = shift
        if "contact_curve_ns" in z:
            if not grip_sub:
                raise ValueError("Record the actual steps of the precomputed hand curve")
        elif self.cfg.get("grips") and grip_sub:
            field = load(self.work / "field.npz")
            if str(field["assembly_sha256"]) != str(z["assembly_sha256"]):
                raise ValueError("Unmatched hand distance field")
            z = contact_motion(self.t, z, self.cfg, BootDistance(field), sub=grip_sub)
        z = ef.between_exposure_clearance(self.t, z, sub=floor_sub, margin_m=0.000018)
        z.update(
            seated_parent_sha256=digest(self.path(parent)),
            clearance_substeps=floor_sub,
            grip_substeps=grip_sub,
        )
        np.savez(dest, **z)
        print(name, digest(self.path(name)), np.percentile(shift * 1000, [0, 50, 100]), flush=True)

    def check(self, name, subdivisions=400, workers=1):
        """Run the same registered solid checks on overlapping sample ranges."""
        from . import programme_clearance as pc
        from concurrent.futures import ProcessPoolExecutor

        path = self.path(name)
        if not 1 <= workers < len(self.fs) or subdivisions < 1:
            raise ValueError("Invalid sweep")
        if workers == 1:
            doc = pc.exposure_checks(self.t, load(path), subdivisions)
        else:
            cuts = np.linspace(0, len(self.fs) - 1, workers + 1, dtype=int)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [
                    pool.submit(
                        check_range,
                        self.binding.parent / self.cfg["lock"],
                        path,
                        int(a),
                        int(b),
                        subdivisions,
                    )
                    for a, b in zip(cuts, cuts[1:])
                ]
                out = [job.result() for job in jobs]
            merged = {}
            for piece in out:
                for key, idx in piece["hits"].items():
                    merged.setdefault(key, set()).update(idx)
            doc = dict(
                n=sum(x["n"] - 1 for x in out) + 1,
                low=min(x["low"] for x in out),
                hits={k: sorted(v) for k, v in merged.items() if v},
                subdivisions=subdivisions,
                own_boot=True,
            )
        if doc["n"] != 1 + (len(self.fs) - 1) * subdivisions:
            raise RuntimeError("Missing knot interval")
        doc.update(sha256=digest(path), camera_sha256=self.cfg["camera_sha256"])
        (self.work / f"{name}_x{subdivisions}.json").write_text(
            json.dumps(doc, default=lambda x: np.asarray(x).tolist()), "utf8"
        )
        print(doc["n"], doc["low"], {k: len(v) for k, v in doc["hits"].items()})
        return doc


def check_range(lock, path, first, last, sub):
    from . import programme_clearance as pc

    _, track = ef.frozen_camera(lock)
    return pc.exposure_checks(track, load(path), sub, start=first, stop=last)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("name")
    p.add_argument("parent")
    p.add_argument("steps", nargs="+", type=int)
    p.add_argument("--rims")
    p.add_argument("--local", action="store_true")
    p.add_argument("--no-skin", dest="skin", action="store_false")
    p.add_argument("--grasp")
    args = vars(p.parse_args())
    ExposurePass(args.pop("config")).refine(**args)


if __name__ == "__main__":
    main()
