"""Evidence for movement hypotheses, independent of technical credit."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _lobe(points: np.ndarray) -> tuple[float, float, int, int]:
    """Largest closed lobe between non-adjacent segments of a fitted blade path."""
    steps = np.diff(points, axis=0)
    # Vectorize over later segments without allocating a full pair matrix.
    best = (0., 0., 0, 0)
    for i in range(len(steps) - 3):
        others = steps[i + 3:]
        den = _cross(steps[i], others)
        diff = points[i + 3:-1] - points[i]
        s, u = _cross(diff, others), _cross(diff, steps[i])
        hits = ((np.abs(den) > 1e-10) & (s * den >= 0) & (u * den >= 0)
                & (np.abs(s) <= np.abs(den)) & (np.abs(u) <= np.abs(den)))
        for j in np.flatnonzero(hits):
            k = int(j + i + 3)
            crossing = points[i] + s[j] / den[j] * steps[i]
            loop = points[i + 1:k + 1] - crossing
            length = float(np.linalg.norm(np.diff(np.vstack(([0., 0.], loop, [0., 0.])), axis=0), axis=1).sum())
            area = float(_cross(loop[:-1], loop[1:]).sum() * 0.5)
            if abs(area) > abs(best[1]):
                best = length, area, i, k + 1
    return best


def loop_shape(xy: np.ndarray, dt: float) -> dict[str, Any]:
    """Test topology on both unsmoothed and lightly smoothed reconstructed paths."""
    raw, area, i, j = _lobe(xy)
    sm, sm_area, a, b = _lobe(gaussian_filter1d(xy, 0.035 / dt, axis=0, mode="nearest"))
    # A few millimetres of jitter or a different crossing after smoothing
    # should not qualify. These are screening scales, not an ISU size rule.
    stable = (min(raw, sm) >= 0.18 and min(abs(area), abs(sm_area)) >= 0.0008
              and area * sm_area > 0 and max(i, a) < min(j, b))
    return dict(stable=bool(stable), length_m=round(raw, 3), smoothed_length_m=round(sm, 3),
                signed_area_m2=round(area, 5), smoothed_area_m2=round(sm_area, 5),
                crossing_offsets=[i, j] if raw else [])


def body_motion(kin, phases, start, end, foot, allowed):
    """Follow hip, trunk and free leg on the same uninterrupted support.

    Include the short lead-in and check in the body reading only. Never add
    those degrees to blade rotation. Normalize leg separation by stature.
    """
    a, b = int(start), int(end)
    t = kin.t_phys
    while a > 0 and t[start] - t[a - 1] <= 0.120001 and allowed[a - 1]:
        a -= 1
    while b + 1 < len(t) and t[b + 1] - t[end] <= 0.120001 and allowed[b + 1]:
        b += 1
    hip, shoulder = np.degrees(phases[b] - phases[a])
    phase_ok = bool(kin.phase_ok[a:b + 1].all())
    # A checked upper body may lag the hip considerably during a bracket.
    agrees = (phase_ok and hip * shoulder > 0 and min(abs(hip), abs(shoulder)) >= 25
              and (abs(hip) + abs(shoulder)) / 2 >= 45)
    direction = ("CCW" if hip > 0 else "CW") if agrees else None
    out = dict(hip_deg=round(float(hip), 1), shoulder_deg=round(float(shoulder), 1),
               direction=direction, phase_ok=phase_ok, context_states=[a, b],
               source_pts=[int(kin.pts[a]), int(kin.pts[b])])
    if foot is None:
        return out
    q = slice(start, end + 1)
    ankles = kin.joints[q, 7:9, :2]
    stance = np.linalg.norm(ankles[:, 0] - ankles[:, 1], axis=1) / max(kin.stature, 0.5)
    # Compare sustained postures. A single stretched entry/exit frame
    # cannot split a twizzle. Use transitions for review, not extra counts.
    width = max(2, int(round(0.14 / kin.dt_med)))
    sm = np.convolve(stance, np.ones(width) / width, mode="valid") if len(stance) >= width else stance
    out.update(free_height_cm=round(float(np.max(kin.z_low[q, 1 - foot])) * 100, 1),
               ankle_span_fraction=[round(float(sm.min()), 3), round(float(sm.max()), 3)])
    if sm.max() >= 0.34 and sm.min() <= 0.20 and len(sm) > width * 2:
        # Locate the transition between the most open and most compact poses.
        i, j = sorted((int(sm.argmin()), int(sm.argmax())))
        mid = i + int(np.argmin(abs(sm[i:j + 1] - 0.5 * (sm[i] + sm[j])))) + width // 2
        k = int(start + mid)
        out.update(transition="close" if sm[i] > sm[j] else "open",
                   transition_state=k, transition_pts=int(kin.pts[k]),
                   hip_segments_deg=np.round(np.degrees(np.diff(phases[[start, k, end], 0])), 1).tolist())
    return out


def traveling_rotation(kin, phases, start, end, side, support, stop, body):
    """Follow a fast trunk rotation across a clipped blade observation.

    This context may include an entry step or invisible boot. Keep both
    explicitly labelled, apart from the observed support and rotation.
    """
    sign = np.sign(phases[end, 0] - phases[start, 0])
    a, b = int(start), int(end)
    for step, anchor in ((-1, a), (1, b)):
        j = anchor
        while 0 <= j + step < kin.n:
            k = j + step
            if stop[k] or not kin.phase_ok[k] or abs(kin.t_phys[k] - kin.t_phys[anchor]) > .55:
                break
            speed = np.degrees((phases[k] - phases[j]) / (kin.t_phys[k] - kin.t_phys[j]))
            if min(sign * speed) < 150 or np.mean(sign * speed) < 260:
                break
            j = k
        if step < 0:
            a = j
        else:
            b = j
    if a == start and b == end:
        return
    delta = np.degrees(phases[b] - phases[a])
    body["traveling_rotation"] = dict(
        hip_deg=round(float(delta[0]), 1), shoulder_deg=round(float(delta[1]), 1),
        source_pts=[int(kin.pts[a]), int(kin.pts[b])],
        inferred_samples=int(kin.leg_unknown[a:b + 1].sum()),
        includes_transfer=bool((support[a:b + 1] != side).any()))


def rotation_boundary(t, yaw, omega, start, end, body, shape):
    """Find a speed valley between a traveling rotation and a separate lobe.

    Never cut across the lobe itself. Both children still have to pass
    their own tests. A velocity dip or change of pose alone cannot split.
    """
    if not shape["stable"] or not body.get("transition"):
        return None
    opening = body["transition"] == "open"
    x, y = (start + j for j in shape["crossing_offsets"])
    speed = np.abs(omega)
    choices = []
    for k in range(start + 2, end - 1):
        if abs(t[k] - t[body["transition_state"]]) > .45:
            continue
        if speed[k] > 320 or speed[k] > speed[k - 2:k + 3].min():
            continue
        if (opening and k >= x) or (not opening and k <= y):
            continue
        before, after = abs(np.degrees(np.diff(yaw[[start, k, end]])))
        fast, lobe = (before, after) if opening else (after, before)
        if fast >= 720 and 300 <= lobe <= 520 and speed[k] < .65 * min(
                speed[start:k].max(), speed[k + 1:end + 1].max()):
            choices.append((speed[k], k))
    return min(choices)[1] if choices else None


def turn_name(entry, exit_, direction):
    if not entry or not exit_:
        return None
    if entry == exit_:
        return "three_turn" if entry == direction else "bracket"
    return "rocker" if entry == direction else "counter"


def arc_reading(primary, near, evidence, contiguous):
    """Keep execution evidence separate from a plausible shallow-edge reading."""
    sign = primary[3]
    problems = []
    if not contiguous or evidence["samples"] < 3:
        problems.append("short_arc")
    if abs(evidence["forward_dot"]) < 0.35:
        problems.append("direction_unclear")
    if near and near[3] and sign and near[3] != sign:
        problems.append("window_conflict")
    body, boot = evidence["body_deg"], evidence["boot_deg"]
    blade, com = evidence["blade_k"], evidence["com_k"]
    # Body displacement and boot roll are correlated. Keep the two
    # trajectory channels separate from inclination, and never count a
    # missing boot measurement as a second independent observation.
    signals = [int(np.sign(value)) for value, limit in
               ((body, 2.0), (boot, 2.0), (blade, .07), (com, .07))
               if value is not None and abs(value) >= limit]
    if sign and ((abs(blade) >= .10 and blade * sign < 0)
                 or (boot is not None and min(abs(body), abs(boot)) >= 5
                     and body * sign < 0 and boot * sign < 0)):
        problems.append("signal_conflict")
    vote = int(np.sign(sum(signals))) if abs(sum(signals)) >= 2 else 0
    if not sign:
        problems.append("unclear_edge")
    if evidence["method"] in ("com_path", "smoothed_com", "inclination_fallback"):
        problems.append("indirect_edge")
    # A short or flat exit can suggest a family. It cannot supply a
    # missing technical edge or overwrite the original estimate.
    possible = set()
    if contiguous:
        if sign:
            possible.add(sign)
        if near and near[3]:
            possible.add(near[3])
        if vote:
            possible.add(vote)
        if "signal_conflict" in problems:
            possible.update((-1, 1))
    evidence.update(quality=primary[6], edge=primary[0], sign=sign, contiguous=bool(contiguous),
                    near_edge=near[0] if near else None, possible_signs=sorted(possible),
                    issues=problems)
    return evidence


def interpret(event, entry, exit_, body, shape=None):
    """Suggest a movement family. Never infer a missing execution edge from intent."""
    ev = event
    reasons = list(dict.fromkeys(entry["issues"] + exit_["issues"]))
    ev.update(edge_evidence={"entry": entry, "exit": exit_}, body_motion=body)
    kind = ev["kind"]
    if body["direction"] is None:
        reasons.append("body_unclear")
    elif body["direction"] != ev["direction"]:
        reasons.append("body_opposes")
    direction = 1 if (body["direction"] or ev["direction"]) == "CCW" else -1
    possible = []
    if shape is not None:
        ev["loop_shape"] = shape
        travel = body.get("traveling_rotation")
        if travel and travel["inferred_samples"]:
            reasons.append("inferred_legs")
        if travel and travel["includes_transfer"]:
            reasons.append("rotation_transfer")
        if shape["length_m"] and not shape["stable"]:
            reasons.append("unstable_crossing")
        if kind == "loop":
            possible = ["loop"]
        elif shape["stable"] and ev["turn_deg"] < 560:
            possible = ["loop"]
            reasons.append("loop_edge")
        else:
            # Hip/shoulder phase can complete a clipped two-revolution
            # pattern. This affects the hypothesis only.
            fast = ev["peak_dps"] >= 650 and ev["speed_kmh"] >= 5
            body_turn = min(abs(body["hip_deg"]), abs(body["shoulder_deg"]))
            continuation = min(abs(travel["hip_deg"]), abs(travel["shoulder_deg"])) if travel else 0
            compact = body["ankle_span_fraction"][0] <= .20
            if (fast and ev["turn_deg"] >= 450 and ev["mean_dps"] >= 420
                    and (max(continuation, body_turn) >= 690 or (compact and body_turn >= 420))
                    and body["direction"] == ev["direction"]):
                possible = ["twizzle"]
                if kind != "twizzle":
                    reasons.append("rotation_window")
            if kind == "twizzle" and (body_turn < 600 or body["direction"] != ev["direction"]):
                reasons.append("rotation_mismatch")
            if shape["stable"] and ev["turn_deg"] >= 560:
                ev["kind"] = "compound_turn"
                reasons.append("mixed_rotation")
                possible = ["mixed_turns"]
                if body.get("transition"):
                    possible = ["open_then_rotate" if body["transition"] == "close" else "rotate_then_open"]
    elif ev["foot_mode"] == "foot_change" or ev["entry_edge"][1:2] != ev["exit_edge"][1:2]:
        for i in entry["possible_signs"] or [-1, 1]:
            for j in exit_["possible_signs"] or [-1, 1]:
                if ev["foot_mode"] == "foot_change":
                    name = "mohawk" if i == j else "choctaw"
                else:
                    name = turn_name(i, j, direction)
                if name not in possible:
                    possible.append(name)
    # If neither edge is readable there is no basis for naming four alternatives.
    if len(possible) > 2:
        possible = []
    ev["movement_hypotheses"] = possible or [kind]
    ev["review_reasons"] = reasons


def transfer_arc(kin, support, turn_ground, omega, k_sw, foot, step):
    t, t_sw = kin.t, kin.t[k_sw]
    # Start at the support change and walk out past the rotating
    # blade. Do not concatenate earlier/later runs across a gap.
    ids = []
    k = int(k_sw - 1 if step < 0 else k_sw)
    while 0 <= k < kin.n and abs(t[k] - t_sw) <= .380001:
        if not turn_ground[k] or support[k] != foot or kin.z_low[k, foot] > .025:
            break
        ids.append(k)
        k += step
    ids = np.asarray(ids, dtype=int)
    slow = np.abs(omega[ids, foot]) < 320
    # A short arc may never fall below the angular threshold.
    # Preserve it for context and record the limited support.
    lo = np.flatnonzero(slow & (np.abs(t[ids] - t_sw) >= .079))
    if len(lo) and lo[0] < len(ids) - 1:
        k = lo[0]
        stop = np.flatnonzero(~slow[k:])
        if not len(stop) or stop[0] >= 2:
            ids = ids[k:k + stop[0]] if len(stop) else ids[k:]
    elif len(ids) > 4:
        ids = ids[2:]
    return ids[::-1] if step < 0 else ids


def assess_transfer(kin, sup_foot_all, turn_ground, k_sw, fc_ev):
    """Record support and pelvis transfer separately from the nominal edge pair."""
    dt_node, z_low, be = kin.dt_node, kin.z_low, kin.be
    f_pre, f_post = int(sup_foot_all[k_sw - 1]), int(sup_foot_all[k_sw])
    # A real transfer has a sustained support on either side. A switch
    # in relative blade height during a two-foot lunge need not be one.
    time_core = np.flatnonzero(np.abs(kin.t - kin.t[k_sw]) <= 0.24)

    def support_s(ids, foot):
        ok = ((z_low[ids, foot] < .020) & (z_low[ids, 1 - foot] >= .018)
              & (sup_foot_all[ids] == foot) & turn_ground[ids])
        return round(float(dt_node[ids][ok].sum()), 4)

    before = support_s(time_core[time_core < k_sw], f_pre)
    after = support_s(time_core[time_core >= k_sw], f_post)
    swaps = int(np.count_nonzero(np.diff(sup_foot_all[time_core])))
    both = float(dt_node[time_core][(z_low[time_core] <= .006).all(axis=1)].sum())
    fc_ev["both_near_ice_s"] = round(both, 4)
    fc_ev["transfer"] = dict(before_s=before, after_s=after, swaps=swaps, both_near_ice_s=round(both, 4))
    # In a low transfer the free skate may skim the ice. Compare
    # where the pelvis travels between the two feet, only when the
    # stance is wide enough to resolve that projection.
    sep = be[time_core, f_post, 1, :2] - be[time_core, f_pre, 1, :2]
    width2 = (sep * sep).sum(axis=1)
    lean = kin.joints[time_core, 0, :2] - be[time_core, f_pre, 1, :2]
    along = (lean * sep).sum(axis=1) / np.maximum(width2, 1e-6)
    left = along[(width2 > .22 ** 2) & (time_core < k_sw)]
    right = along[(width2 > .22 ** 2) & (time_core >= k_sw)]
    shift = None
    if len(left) >= 2 and len(right) >= 2:
        shift = round(float(np.median(right) - np.median(left)), 3)
    fc_ev["transfer"]["pelvis_shift_fraction"] = shift
    if (both >= .24 or max(before, after) < .06) and not (shift is not None and shift > .40):
        fc_ev["review_reasons"].append("bilateral_transfer")
        fc_ev["kind"] = "two_foot_transition"
        fc_ev["foot_mode"] = "both_near_ice" if both >= .24 else "uncertain_support"
    elif both >= .24 or min(before, after) < .06 or swaps > 1 or not turn_ground[time_core].all():
        fc_ev["review_reasons"].append("transfer_unclear")


def transfer_context(kin, se, phases, k, blocked):
    """Check settled support on either side of a brief switch or occlusion.

    A gap may interrupt the blade fit, but cannot supply a new support foot.
    Use the observed ends for direction, load and curve. No concatenation of
    blade samples across the gap and no new execution credit.
    """
    t = kin.t_phys
    old, new = se.sup_foot_all[k - 1:k + 1]
    if old == new:
        return None
    sides = []
    for step, foot in ((-1, old), (1, new)):
        ids = []
        for j in range(k + step, kin.n if step > 0 else -1, step):
            elapsed = abs(t[j] - t[k])
            if elapsed > .52 or blocked[j]:
                break
            if elapsed < .14:
                continue
            if kin.leg_unknown[j] or se.sup_foot_all[j] != foot or kin.z_low[j, foot] > .025:
                if ids:
                    break
                continue
            ids.append(j)
        if len(ids) < 3 or kin.dt_node[ids].sum() < .10:
            return None
        sides.append(np.asarray(sorted(ids)))
    left, right = sides
    a, b = left[0], right[-1]
    q = slice(a, b + 1)
    if blocked[q].any() or not kin.phase_ok[q].all() or se.sustained_both[q].all():
        return None
    hip, shoulder = np.degrees(phases[b] - phases[a])
    if not (85 <= abs(hip) <= 270 and np.sign(hip) * shoulder >= 55):
        return None
    for ids, foot in zip(sides, (old, new)):
        if np.any(np.abs(np.degrees(se.b_yaw[ids, foot] - se.b_yaw[ids[0], foot])) > 90):
            return None
    dots = [np.median((se.b_fwd_xy_u[ids, foot] * se.v_xy_u[ids]).sum(axis=-1))
            for ids, foot in zip(sides, (old, new))]
    if dots[0] * dots[1] >= 0 or min(abs(x) for x in dots) < .55:
        return None
    # At least one side must unload the other foot, and the other end
    # must establish a sustained new support, not a height swap alone.
    clear = [(kin.z_low[ids, 1 - foot] >= .018).mean() for ids, foot in zip(sides, (old, new))]
    if max(clear) < .5 or se.sustained_both[right].all() or se.sustained_both[left].all():
        return None
    return left, right
