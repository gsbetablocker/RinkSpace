"""Contextual movement decisions on native clocks, separate from difficulty credit."""
from __future__ import annotations

from itertools import product

import numpy as np

from .footwork_terms import NAMES, TECHNICAL, evidence, named_hop
from .step_sequence import _shared_arc
from .turn_evidence import loop_shape, turn_name


def _curvature(points):
    """Signed circumcircle curvature across one side of a turn."""
    if len(points) < 3:
        return 0.
    u, v = points[len(points) // 2] - points[0], points[-1] - points[0]
    scale = np.linalg.norm(u) * np.linalg.norm(v) * np.linalg.norm(v - u)
    if scale < .001 or np.linalg.norm(v) < .18:
        return 0.
    return float(2 * (u[0] * v[1] - u[1] * v[0]) / scale)


def _context(kin, se, anchor, foot, step, stop, blocked, omega):
    # Body motion may bridge a short observation gap, never a flight or
    # another turn. The blade trace stops at the first break in support.
    t = kin.t_phys
    blade, body, missing = [], [], 0.
    continuous = True
    for i in range(anchor + step, stop, step):
        elapsed = abs(t[i] - t[anchor])
        if elapsed > .650001 or blocked[i]:
            break
        if kin.leg_unknown[i]:
            missing += kin.dt_node[i]
            if missing > .12:
                break
        if (kin.leg_unknown[i] or se.sup_foot_all[i] != foot or kin.z_low[i, foot] > .025
                or (elapsed > .12 and abs(omega[i, foot]) > 380)):
            continuous = False
        if elapsed >= .079:
            body.append(i)
            if continuous:
                blade.append(i)
    blade.sort()
    body.sort()
    # The windows overlap. Their agreement measures stability, not votes.
    bends = [_curvature(kin.com_sm[[i for i in body if abs(t[i] - t[anchor]) <= width], :2])
             for width in (.450001, .550001, .650001)]
    k = _curvature(kin.be[blade, foot, 1, :2])
    return dict(blade_k=round(k, 4), com_k=np.round(bends, 4).tolist(),
                blade_pts=kin.pts[[blade[0], blade[-1]]].tolist() if blade else [],
                samples=len(blade), inferred=bool(missing))


def _arc_score(arc, context):
    """Positive favours a left-curving path, negative a right-curving path."""
    measured = arc["sign"]
    direct = arc["contiguous"] and not set(arc["issues"]) & {"signal_conflict", "window_conflict"}
    local = measured * (2.5 if direct else 1.)
    signs = arc["possible_signs"]
    if not measured and len(signs) == 1:
        local = .95 * signs[0]
    # Boot and body inclination are already fused in the local reading.
    blade = np.clip(context["blade_k"] / .16, -1, 1)
    com = np.asarray(context["com_k"])
    stable = np.all(com > .07) or np.all(com < -.07)
    trend = np.clip(np.median(com) / .14, -1, 1) * (.65 if stable else .2)
    return float(local + .55 * blade + trend)


def _support(kin, se, event):
    """Test transfer of load independently of how high the other blade lifts."""
    k = event["frame"]
    if "transfer" not in event:
        a, b = event["core_states"]
        bilateral = se.sustained_both[a:b + 1].all()
        # Near ice alone is not evidence of weight on both feet. Require
        # the same low pair throughout and no clear single support.
        fixed_pair = (event["clear_support_fraction"] == 0
                      and event["both_near_ice_s"] >= max(.18, .90 * event["duration_s"])
                      and (kin.z_low[a:b + 1] <= .006).all())
        return bool(not (bilateral or fixed_pair)), event["clear_support_fraction"]
    transfer = event["transfer"]
    old, new = [int(f == "R") for f in event["foot"].split("→")]
    before, after = transfer["before_s"], transfer["after_s"]
    shift = transfer["pelvis_shift_fraction"]
    ids = np.flatnonzero(abs(kin.t_phys - kin.t_phys[k]) <= .24)
    # Relative knee flexion and COM projection supplement the pelvis
    # reading. Ignore projections with a tiny stance baseline.
    knees = kin.joints[ids, 4:6, 2] - kin.joints[ids, 7:9, 2]
    flex = knees[:, old] - knees[:, new]
    stance = kin.be[ids, new, 1, :2] - kin.be[ids, old, 1, :2]
    length2 = np.sum(stance ** 2, axis=1)
    offset = kin.com[ids, :2] - kin.be[ids, old, 1, :2]
    ratio = np.sum(stance * offset, axis=1) / np.maximum(length2, .01)

    def change(values, valid):
        left, right = values[valid & (ids < k)], values[valid & (ids >= k)]
        return float(np.median(right) - np.median(left)) if min(len(left), len(right)) >= 2 else None

    lateral = change(ratio, length2 > .22 ** 2)
    bend = change(flex, np.ones(len(ids), bool))
    transfer.update(com_shift=None if lateral is None else round(lateral, 3),
                    knee_height_change_m=None if bend is None else round(bend, 3))
    shift = shift if shift is not None else lateral
    moving = (shift or 0) > .25 or (lateral or 0) > .25
    opposing = shift is not None and shift < -.1 and not moving
    both = transfer["both_near_ice_s"]
    stuck = (se.sustained_both[ids].all() or
             (both >= .39 and max(before, after) < .06 and not moving))
    # A sustained exit on the new foot plus coherent entry/exit readings
    # can resolve a low transfer even when the pelvis projection is poor.
    directed = all(arc["sign"] and arc["contiguous"] for arc in event["edge_evidence"].values())
    support = (min(before, after) >= .06 or moving or (both < .24 and directed and max(before, after) >= .1) or
               (transfer["swaps"] == 1 and not opposing and both < .39))
    valid = (old != new and se.sup_foot_all[k - 1] == old and se.sup_foot_all[k] == new
             and not stuck and (support or event.get("settled_support", False)))
    if event.get("extended_transfer"):
        # With only a weak local rotation require agreement, not either
        # projection alone. A tiny stance cannot establish that agreement.
        valid = valid and (transfer["pelvis_shift_fraction"] or 0) > .25 and (lateral or 0) > .25
    return bool(valid), float(.5 * moving + .35 * (min(before, after) >= .06) + .15 * ((bend or 0) > .02))


def _transition(kin, event):
    """Positive evidence of shared support outside a registered sequence.

    A low free skate or an uncertain edge alone is insufficient. Measure the
    contiguous stance around the turn, in physical time, excluding hidden legs.
    """
    if event["in_registered_step_sequence"]:
        return None
    k = event["frame"]
    transfer = event.get("transfer")
    if transfer is None:
        if (not event["central_both_near_ice"] or event["clear_support_fraction"] >= .5
                or event["both_near_ice_s"] < .12):
            return None
        a, b = event["core_states"]
        ids = np.arange(a, b + 1)
    else:
        ids = np.flatnonzero(abs(kin.t_phys - kin.t_phys[k]) <= .18)
    centre = np.searchsorted(ids, k)
    if centre == len(ids) or ids[centre] != k or kin.leg_unknown[k]:
        return None
    pair = np.max(kin.z_low[ids], axis=1)
    stance = kin.be[ids, 1, 1, :2] - kin.be[ids, 0, 1, :2]
    width2 = np.sum(stance**2, axis=1)
    offset = kin.com[ids, :2] - kin.be[ids, 0, 1, :2]
    ratio = np.sum(offset * stance, axis=1) / np.maximum(width2, .01)

    def sustained(mask, seconds):
        # Exclude isolated brushes, time outside the turn and occlusion gaps.
        ok = mask & ~kin.leg_unknown[ids]
        if not ok[centre]:
            return False
        lo = hi = centre
        while lo and ok[lo - 1]:
            lo -= 1
        while hi + 1 < len(ids) and ok[hi + 1]:
            hi += 1
        return hi > lo and kin.t_phys[ids[hi]] - kin.t_phys[ids[lo]] >= seconds - 1e-6

    shared = (width2 > .22**2) & (ratio >= .20) & (ratio <= .80)
    if transfer is None:
        if sustained(shared & (pair <= .006), .12):
            return "two_foot_turn"
        return None

    # An open stance is also common in a genuine Mohawk. Only classify a
    # lunge when a deeply bent leg opposes a stretched leg under a low pelvis
    # while BOTH blades stay down. Normalize distances by fitted leg length.
    hips, knees, ankles = (kin.joints[ids, i:i+2] for i in (1, 4, 7))
    thigh, shin = hips - knees, ankles - knees
    u, v = np.linalg.norm(thigh, axis=2), np.linalg.norm(shin, axis=2)
    cosine = (thigh * shin).sum(axis=2) / np.maximum(u*v, 1e-6)
    leg = (u + v).mean(axis=1)
    low = np.max(hips[:, :, 2] - ankles[:, :, 2], axis=1) < .70 * leg
    opposed = (cosine.max(axis=1) > np.cos(np.radians(95))) & (cosine.min(axis=1) < np.cos(np.radians(140)))
    if sustained(low & opposed & (width2 > (.85*leg)**2) & (pair <= .02), .10):
        return "lunge_transfer"

    # Repeated support flips without a corresponding pelvis OR COM shift
    # suggest a pivot on two skates, or a delayed release into a new glide.
    shifts = transfer["pelvis_shift_fraction"], transfer["com_shift"]
    arcs = event["edge_evidence"].values()
    uncertain = any(not a["sign"] or "indirect_edge" in a["issues"] for a in arcs)
    if uncertain and transfer["swaps"] >= 3 and all(x is not None and abs(x) < .25 for x in shifts):
        if (not any(a["sign"] for a in arcs) and .20 <= np.median(ratio) <= .80
                and sustained((width2 > .22**2) & (pair <= .02), .20)):
            return "two_foot_turn"
        if transfer["both_near_ice_s"] >= .12 and min(transfer["before_s"], transfer["after_s"]) < .06:
            return "change_foot_turn"
    return None


def _rotation(kin, event, omega, phases):
    shape = event["loop_shape"]
    a, b = event["state_range"]
    foot = int(event["foot"] == "R")
    sense = 1 if event["direction"] == "CCW" else -1
    body = event["body_motion"]
    distance = np.linalg.norm(kin.be[b, foot, 1, :2] - kin.be[a, foot, 1, :2])
    if shape["stable"] and shape["signed_area_m2"] * sense > 0 and event["turn_deg"] < 560:
        # A closed, stable travelled lobe is stronger than the entry speed.
        if distance >= .20 and event["speed_kmh"] >= 2.5 and body["direction"] == event["direction"]:
            return "loop"
    if shape["stable"]:
        return "continuous_rotation"
    # A sequence of checked turns repeatedly settles into gliding. Exclude it
    # even if the sum of the blade angles would qualify for two revolutions.
    speed = sense * omega[a:b + 1, foot]
    torso = np.degrees(np.gradient(phases[a:b + 1], kin.t_phys[a:b + 1], axis=0)) * sense
    checks = (speed < 340) & (torso.mean(axis=1) < 230)
    pauses = np.diff(checks.astype(int), prepend=0, append=0)
    stopped = any(lo > 0 and hi < len(checks) and kin.dt_node[a + lo:a + hi].sum() >= .10
                  for lo, hi in zip(np.flatnonzero(pauses == 1), np.flatnonzero(pauses == -1)))
    if ("twizzle" in event["movement_hypotheses"] and not stopped
            and "rotation_mismatch" not in event["review_reasons"]
            and body["direction"] == event["direction"] and distance >= .50
            and event["speed_kmh"] >= 5 and event["mean_dps"] >= 420):
        return "twizzle"
    if distance < .35 and event["speed_kmh"] < 4.5:
        return "turn_in_place"
    return "continuous_rotation" if event["turn_deg"] >= 540 else "one_foot_turn"


def _options(kin, se, event, context, omega, phases):
    """Score identity, leaving local signs, issues and credit untouched."""
    valid, support = _support(kin, se, event)
    change = "transfer" in event
    body = event["body_motion"]
    direction = 1 if event["direction"] == "CCW" else -1
    a, b = body["context_states"]
    hip, shoulder = np.degrees(np.diff(phases[a:b + 1], axis=0)).T * direction
    # Trunk braking at exit is common in a bracket. Do not require the
    # shoulder to continue turning until the blade is on the exit edge.
    pose = float(np.clip(hip.sum() / 100, -1, 1) + .5 * np.clip(shoulder.sum() / 90, -1, 1))
    context.update(support=round(support, 3), pose=round(pose, 3),
                   shoulder_check=bool(len(shoulder) and shoulder[-max(1, len(shoulder)//4):].sum() < -5))
    arcs = event["edge_evidence"]
    scores = [_arc_score(arcs[key], context[key]) for key in ("entry", "exit")]
    context["curve_scores"] = np.round(scores, 3).tolist()
    options = {}

    def offer(name, score, signs=(0, 0)):
        if name not in options or score > options[name][0]:
            options[name] = (float(score), signs)

    fallback = "change_foot_turn" if change else "one_foot_turn"
    if not valid:
        context["guard"] = "transfer_unclear" if change else "support_unclear"
        if event["both_near_ice_s"] >= .39:
            fallback = "two_foot_turn"
        else:
            fallback = "change_foot" if change else "turn"
        offer(fallback, 1.)
        return options
    if "loop_shape" in event:
        name = _rotation(kin, event, omega, phases)
        offer(name, 3 + support + pose)
        if name in TECHNICAL:
            offer(fallback, 0.)
        return options
    first, last = arcs["entry"], arcs["exit"]
    if first["forward_dot"] * last["forward_dot"] >= 0:
        context["guard"] = "direction_unclear"
        offer("change_foot" if change else fallback, 1.)
        return options
    # Enumerate both possible signs on an unreadable side. One uniquely
    # supported local hypothesis is preferred over a guess from the COM.
    priors = [h for h in event["movement_hypotheses"] if h in TECHNICAL]
    strength = min(abs(x) for x in scores)
    offer(fallback, sum(map(abs, scores)) + 1.65)
    for i, j in product((-1, 1), repeat=2):
        name = ("mohawk" if i == j else "choctaw") if change else turn_name(i, j, direction)
        arc_fit = i * scores[0] + j * scores[1]
        prior = 3.5 if name == event["kind"] else 2.5 if priors == [name] else 0.
        travel = min(abs(first["forward_dot"]), abs(last["forward_dot"]))
        quality = support * .55 + pose * .55 + travel * .5 + min(strength, 1.2)
        # A rocker/counter needs some evidence for a reversal of the blade
        # arc. When the missing side has only a COM reading, a checked
        # three on one continuous path competes with the inferred reversal.
        if not change and not prior and any(not a["possible_signs"] for a in (first, last)):
            if name in ("rocker", "counter"):
                quality -= 1.
            if name == "three_turn" and support > .5 and pose > 0 and any(
                    a["possible_signs"] == [direction] for a in (first, last)):
                quality += .65
        if change and not prior and not all(
                abs(np.median(context[key]["com_k"])) >= .07 for key in ("entry", "exit")):
            # A lone extended blade reading cannot resolve a missing side.
            quality -= 1.
        if change and not prior and any(not arc["possible_signs"] for arc in (first, last)):
            quality -= .8
        if change and event["transfer"]["swaps"] > 1 and min(
                event["transfer"]["before_s"], event["transfer"]["after_s"]) < .06:
            quality -= 1.
        if not change and support == 0 and event["foot_mode"] != "one_foot":
            quality -= 1. if not prior else .5
        if name == "mohawk" and event["both_near_ice_s"] >= .24:
            # Parallel blades on the same bend can turn together. Require
            # evidence of release when the measured load never changes.
            transfer = event["transfer"]
            if max(transfer["before_s"], transfer["after_s"]) < .06 and support < .5:
                continue
        if name == "bracket" and context["shoulder_check"]:
            quality += .3
        offer(name, arc_fit + prior + quality, (i, j))
    return options


def _rank(events, options, links):
    """Max-sum chain, including a neutral transition for ordinary skating.

    Max-marginals keep a runner-up conditioned on both neighbours. Traceback
    selects a coherent path even when two complete paths tie.
    """
    def link(i, x, y):
        if (events[i]["source_pts"], events[i + 1]["source_pts"]) not in links:
            return 0.
        left = options[i][x][1][1]
        right = options[i + 1][y][1][0]
        return .85 * left * right

    if not events:
        return []
    prefix, back = [], []
    for i, row in enumerate(options):
        scores, pointers = {}, {}
        for name, (score, _) in row.items():
            best, prev = max((s + link(i - 1, k, name), k) for k, s in prefix[-1].items()) if i else (0., None)
            scores[name], pointers[name] = best + score, prev
        prefix.append(scores)
        back.append(pointers)
    chosen = max(prefix[-1], key=prefix[-1].get)
    suffix = dict.fromkeys(options[-1], 0.)
    result = []
    for i in reversed(range(len(events))):
        total = {k: score + suffix[k] for k, score in prefix[i].items()}
        names = sorted(total, key=lambda k: (k == chosen, total[k]), reverse=True)
        result.append([dict(identity=k, gap=round(total[chosen] - total[k], 3)) for k in names[:2]])
        if i:
            suffix = {k: max(link(i - 1, k, n) + score + suffix[n]
                             for n, (score, _) in options[i].items()) for k in options[i - 1]}
            chosen = back[i][chosen]
    return result[::-1]


def _split(kin, event, phases, yaw, omega):
    """Compare an uninterrupted rotation with a lobe plus another turn.

    A boundary must be outside the entire closed lobe. Recheck the child
    on its own raw and smoothed path. The other child needs independent
    blade and trunk rotation on the same support, not a pose change alone.
    """
    a, b = event["state_range"]
    foot = int(event["foot"] == "R")
    shape = event["loop_shape"]
    sense = 1 if event["direction"] == "CCW" else -1
    if not shape["stable"] or sense * shape["signed_area_m2"] <= 0:
        return None
    x, y = (a + k for k in shape["crossing_offsets"])
    speed = abs(omega[:, foot])
    choices = []
    for k in range(a + 3, b - 2):
        if x <= k <= y:
            continue
        valley = speed[k] <= speed[k - 2:k + 3].min()
        # Test lobe margins too: the velocity minimum can lie inside the lobe.
        if not valley and k not in (x - 1, y + 1):
            continue
        left = k > y
        i, j, m, n = (a, k, k, b) if left else (k, b, a, k)
        loop, other = sense * np.degrees([yaw[j, foot] - yaw[i, foot], yaw[n, foot] - yaw[m, foot]])
        if not (275 <= loop <= 555 and other >= 140):
            continue
        turns = sense * np.degrees([phases[j] - phases[i], phases[n] - phases[m]])
        if turns[0].min() < 200 or turns[1].min() < 90:
            continue
        if np.linalg.norm(kin.be[n, foot, 1, :2] - kin.be[m, foot, 1, :2]) < .20:
            continue
        child = loop_shape(kin.be[i:j + 1, foot, 1, :2], kin.dt_med)
        if not child["stable"] or sense * child["signed_area_m2"] <= 0:
            continue
        transition = event["body_motion"].get("transition")
        pose = 0. if transition is None else .35 if left == (transition == "close") else -.35
        dip = 1 - speed[k] / max(1., min(speed[a:k].max(), speed[k + 1:b + 1].max()))
        gain = min(1., (other - 120) / 160) + dip + pose - abs(loop - 380) / 240
        choices.append((gain, k, left, round(float(loop)), round(float(other))))
    if not choices or max(choices)[0] <= 0:
        return None
    gain, k, left, loop, other = max(choices)
    opposite = [item for item in choices if item[2] != left]
    alternative = {"identities": ["continuous_rotation"], "gain": 0.}
    if opposite and max(opposite)[0] > 0:
        score, other_k, *_ = max(opposite)
        alternative = dict(identities=["one_foot_turn", "loop"] if left else ["loop", "one_foot_turn"],
                           boundary_pts=int(kin.pts[other_k]), gain=round(float(score), 3))
    return dict(boundary_pts=int(kin.pts[k]), state=k, gain=round(float(gain), 3), alternative=alternative,
                identities=["loop", "one_foot_turn"] if left else ["one_foot_turn", "loop"],
                loop_deg=loop, other_deg=other)


def _transfer_bounds(kin, event):
    """Use the observed unload and settlement, never the ±0.36 s scoring window."""
    k = event["frame"]
    old, new = (int(x == "R") for x in event["foot"].split("→"))
    a, b = k - 1, k
    while a > 0 and kin.t_phys[k] - kin.t_phys[a] < .24 and kin.z_low[a, new] < .025:
        a -= 1
    while b + 1 < kin.n and kin.t_phys[b] - kin.t_phys[k] < .24 and kin.z_low[b, old] < .025:
        b += 1
    return a, b


def _source_intervals(kin):
    """Convert inclusive state spans to half-open native PTS, including repeated exposures."""
    cam = kin.exposure_camera
    if cam is None:
        raw, states = kin.pts, np.arange(kin.n)
    else:
        raw, states = cam.pts, cam.motion_axis().row_to_state
    unique = np.unique(raw)

    def bounds(a, b):
        seen = raw[(states >= a) & (states <= b)]
        if not len(seen):
            return None
        after = np.searchsorted(unique, seen.max(), side="right")
        end = int(unique[after]) if after < len(unique) else int(unique[-1]) + 1
        return int(seen.min()), end
    return bounds


def resolve_actions(kin, se, events, hops, phases, yaw, omega, blocked, contact, reject):
    """Final names and subtitle intervals. Diagnostics stay on source events."""
    blocked = blocked | contact | kin.spin_guard_mask | kin.jump_guard_mask
    links = _shared_arc(kin, se, blocked, events)
    options = []
    for i, ev in enumerate(events):
        k = ev["frame"]
        a, b = ev.get("core_states", [k, k])
        start = events[i - 1].get("core_states", [events[i - 1]["frame"]])[-1] if i else -1
        stop = events[i + 1].get("core_states", [events[i + 1]["frame"]])[0] if i + 1 < len(events) else kin.n
        first, last = int(ev["foot"][0] == "R"), int(ev["foot"][-1] == "R")
        context = dict(entry=_context(kin, se, a, first, -1, max(-1, start), blocked, omega),
                       exit=_context(kin, se, b, last, 1, min(kin.n, stop), blocked, omega))
        ev["context"] = context
        options.append(_options(kin, se, ev, context, omega, phases))

    bounds = _source_intervals(kin)
    actions = []

    def emit(ev, name, begin, end, *, child=False):
        zh, en = NAMES[name]
        row = dict(source_pts=ev["source_pts"], start_pts=begin, end_pts=end, identity=name,
                   label_zh=zh, label_en=en, execution=ev["execution"], foot=ev["foot"],
                   direction=ev["direction"], in_registered_step_sequence=ev["in_registered_step_sequence"],
                   is_difficult_candidate=bool(ev.get("is_difficult_candidate") and name == ev["kind"]))
        if ev.get("context", {}).get("transition") == "two_foot_turn":
            row["foot"] = "both"
        if child:
            row["parent_pts"] = row["source_pts"]
            row["source_pts"] = begin
        actions.append(row)

    for ev, ranking in zip(events, _rank(events, options, links)):
        k, pts = ev["frame"], ev["source_pts"]
        name = ranking[0]["identity"]
        ev["alternatives"] = ranking
        issues = []
        if name in ("counter", "rocker", "bracket", "three_turn", "mohawk", "choctaw"):
            transition = _transition(kin, ev)
            if transition:
                # Keep the arc ranking and measured side on the raw event.
                # Only the public action follows the observed support pattern.
                ev["context"]["transition"] = transition
                issues.append("bilateral_transfer")
                name = transition
        if "guard" in ev["context"]:
            issues.append(ev["context"]["guard"])
            reject(k, issues[-1], "turn", hypotheses=ev["movement_hypotheses"])
        if name not in TECHNICAL or (len(ranking) > 1 and ranking[1]["gap"] < .45):
            issues.append("ambiguous")
        if any(ev["context"][key]["inferred"] for key in ("entry", "exit")):
            issues.append("inferred_legs")
        if name in TECHNICAL and name != "twizzle" and any(not arc["sign"] for arc in ev["edge_evidence"].values()):
            issues.append("indirect_edge")
        ev["execution"] = evidence(ev, issues)
        ev["disagreements"] = list(dict.fromkeys(ev["execution"]["reasons"] +
            (["identity_changed"] if ev["kind"] != name else [])))
        a, b = _transfer_bounds(kin, ev) if "transfer" in ev else ev["core_states"]
        a, b = min(a, k), max(b, k)
        if ev.get("context_only") and name not in TECHNICAL and "transition" not in ev["context"]:
            reject(k, "no_resolved_transfer", hypotheses=ev["movement_hypotheses"])
            continue
        if blocked[k]:
            reject(k, "non_blade" if contact[k] else "excluded_phase", "turn", a, b, ev["movement_hypotheses"])
            continue
        while a < k and blocked[a:k].any():
            a += 1
        while b > k and blocked[k + 1:b + 1].any():
            b -= 1
        span = bounds(a, b)
        if span is None:
            reject(k, "no_exposure", "turn")
            continue
        begin, end = span
        if "segmentation" in ev:
            cut = ev["segmentation"]["boundary_pts"]
            if pts < cut:
                end = cut
            else:
                begin = cut
        if ev["kind"] == "compound_turn" and "guard" not in ev["context"]:
            split = _split(kin, ev, phases, yaw, omega)
            if split and begin < split["boundary_pts"] < end:
                ev["identity_split"] = split
                cut = split["boundary_pts"]
                emit(ev, split["identities"][0], begin, cut, child=True)
                emit(ev, split["identities"][1], cut, end, child=True)
                continue
            reject(k, "no_independent_children", "split", a, b, ev["movement_hypotheses"])
        ev["identity"] = name
        emit(ev, name, begin, end)

    for hop in hops:
        a, b = hop["frame_range"]
        name = hop["kind"]
        specified = {named_hop(x) for x in hop.get("registered_names", [])} - {None, "hop_step"}
        if len(specified) == 1 and name in ("split_or_stag_leap", "hop_step", "choreo_leap"):
            name = specified.pop()
        if hop["air_status"] == "review":
            reject(hop["frame"], "weak_air", "hop", a, b, [name])
            if not hop["foot_change"]:
                continue
            name = "quick_transfer"
        span = bounds(a, b)
        if span:
            hop.update(identity=name, execution=evidence(hop))
            emit(hop, name, *span)

    # Keep proposal anchors intact. A change of camera can put two physical
    # states on one exposure. No minimum hold and no simultaneous parent.
    result = []
    for row in sorted(actions, key=lambda x: x["source_pts"]):
        if result and result[-1]["end_pts"] > row["start_pts"]:
            prev = result[-1]
            if prev["source_pts"] == row["source_pts"]:
                k = int(np.argmin(abs(kin.pts - row["source_pts"])))
                reject(k, "duplicate_exposure", "turn", hypotheses=[row["identity"]])
                continue
            cut = row["start_pts"]
            if cut <= prev["source_pts"]:
                cut = min(row["source_pts"], prev["end_pts"])
            prev["end_pts"] = row["start_pts"] = cut
        result.append(row)
    return result
