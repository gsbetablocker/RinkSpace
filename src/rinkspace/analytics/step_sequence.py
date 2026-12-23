"""Registered step-sequence diagnostics. No inference of a panel's level."""
from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np


TURNS = ("rocker", "counter", "bracket", "loop", "twizzle")


def coverage(events):
    """Limit repetitions by type, using the body for rotation direction."""
    candidates = [ev for ev in events if ev["is_difficult_candidate"]]
    counts = Counter(ev["kind"] for ev in candidates)
    by_type = {}
    for kind in (*TURNS, "choctaw"):
        directions = Counter(ev["body_motion"]["direction"] for ev in candidates if ev["kind"] == kind)
        by_type[kind] = dict(count=counts[kind], capped=min(2, counts[kind]), cw=directions["CW"],
                             ccw=directions["CCW"], unresolved=directions[None])
    both = [k for k, x in by_type.items() if x["cw"] and x["ccw"]]
    return dict(by_type=by_type, candidate_count=len(candidates), both_directions=both,
                capped_count=sum(x["capped"] for x in by_type.values()))


def _links(kin, se, air, prev, nxt, events):
    """Return reasons a link is interrupted or cannot be confirmed."""
    a, b = prev["core_states"][1], nxt["core_states"][0]
    side = int(prev["foot"] == "R")
    issues = []
    if any(prev["frame"] < e["frame"] < nxt["frame"] for e in events):
        issues.append("intervening_turn")
    if prev["exit_edge"] != nxt["entry_edge"]:
        issues.append("edge_mismatch")
    elif prev["exit_edge"][-1] not in "IO":
        issues.append("edge_unknown")
    if kin.t[b] - kin.t[a] > 3.5 or kin.t[b] - kin.t[a] < -.1:
        issues.append("spacing")
    if b > a + 1:
        q = slice(a + 1, b)
        if air[q].any():
            issues.append("air")
        if (kin.spin_mask[q] | kin.slides[q] | ~kin.active_mask[q]).any():
            issues.append("flow_break")
        if kin.leg_unknown[q].any():
            issues.append("support_unseen")
        if (se.sup_foot_all[q] != side).any():
            issues.append("foot_change")
        if (kin.z_low[q, 1 - side] <= .006).any():
            issues.append("possible_touch")
        # Matching endpoint labels can conceal a sustained reversal
        # in the middle. Use the projection only as a review flag.
        sign = prev["edge_evidence"]["exit"]["sign"]
        offset = kin.com[q] - kin.be[q, side, 1]
        opposite = (offset * se.v_left[q]).sum(axis=1) * sign < -.09
        runs = np.diff(opposite.astype(int), prepend=0, append=0)
        if any(kin.dt_node[q][lo:hi].sum() >= .14
               for lo, hi in zip(np.flatnonzero(runs == 1), np.flatnonzero(runs == -1))):
            issues.append("curve_reversal")
    return issues


def _shared_arc(kin, se, air, events):
    """Offer a continuity reading when adjacent turns share the same support.

    Keep the local edge and the combination test unchanged. Without a
    visible trace we cannot exclude a real, short change of edge.
    """
    links = set()
    for prev, nxt in zip(events, events[1:]):
        if prev["foot"] != nxt["foot"] or not all(x["foot_mode"] == "one_foot" for x in (prev, nxt)):
            continue
        if prev["exit_edge"][:2] != nxt["entry_edge"][:2]:
            continue
        a, b = prev["core_states"][1], nxt["core_states"][0]
        if b <= a or kin.t[b] - kin.t[a] > 1.0:
            continue
        if set(_links(kin, se, air, prev, nxt, events)) - {"edge_mismatch", "edge_unknown"}:
            continue
        links.add((prev["source_pts"], nxt["source_pts"]))
        left, right = prev["edge_evidence"]["exit"], nxt["edge_evidence"]["entry"]
        for weak, strong, neighbor in ((left, right, nxt), (right, left, prev)):
            if not weak["issues"] or strong["issues"] or not strong["sign"]:
                continue
            if strong["sign"] in weak["possible_signs"]:
                weak["continuity_hint"] = dict(edge=strong["edge"], neighbor_pts=neighbor["source_pts"])
    return links


def combinations(kin, se, air, events):
    """Review first potential attempts, including failed links.

    Keep the screening of a three-turn window separate from pairing it
    with another foot. A run of four has two possible consecutive triples.
    """
    attempts, accepted = [], []
    first = {}
    for foot in ("L", "R"):
        turns = [e for e in events if e["foot"] == foot and "state_range" in e and
                 (e["kind"] in TURNS or set(e["movement_hypotheses"]).intersection(TURNS))]
        previous = None
        run_start = None
        for i in range(len(turns) - 2):
            triple = turns[i:i + 3]
            a, b = triple[0]["state_range"][0], triple[-1]["state_range"][1]
            if any(kin.t[y["state_range"][0]] - kin.t[x["state_range"][1]] > 3.5
                   for x, y in zip(triple, triple[1:])):
                continue
            # A real change of feet separates attempts. Retain a diagnostic
            # for rejected triples without hiding subsequent first attempts.
            issues = []
            for x, y in zip(triple, triple[1:]):
                issues.extend(_links(kin, se, air, x, y, events))
            if any(not e["is_difficult_candidate"] for e in triple):
                issues.append("unresolved_turn")
            # Ignore acquisition/exit padding outside the first and last
            # core. Record when the free skate first approaches the ice.
            lo, hi = triple[0]["core_states"][0], triple[-1]["core_states"][1]
            other = int(foot == "L")
            near = np.flatnonzero(kin.z_low[lo:hi + 1, other] <= .006) + lo
            if len(near):
                issues.append("possible_touch")
            release = np.flatnonzero(kin.z_low[hi + 1:b + 1, other] <= .006) + hi + 1
            kinds = [e["kind"] for e in triple]
            if len(set(kinds)) < 2:
                issues.append("repetition")
            if previous != i - 1:
                run_start = i
            # An intervening step breaks the attempt, even if a later
            # difficult event on the original foot happens to follow soon.
            broken = bool(set(issues).intersection(("foot_change", "intervening_turn", "flow_break", "air")))
            if not broken:
                first.setdefault(foot, run_start)
            first_run = not broken and first[foot] == run_start
            previous = None if broken else i
            attempts.append(dict(foot=foot, frames=[e["frame"] for e in triple], kinds=kinds,
                                 possible_touch_pts=[int(kin.pts[k]) for k in near],
                                 exit_contact_pts=int(kin.pts[release[0]]) if len(release) else None,
                                 issues=list(dict.fromkeys(issues)), first_detected_run=first_run))
            if not issues:
                accepted.append(dict(
                    foot=foot, frame_range=[a, b],
                    t_prog_range=[round(float(kin.t_prog[k]), 2) for k in (a, b)],
                    duration_s=round(float(kin.t[b] - kin.t[a]), 2), count=3,
                    distinct_types=sorted(set(kinds)), first_detected_run=first_run,
                    sequence=[f"{e['entry_edge']} {e['kind']}" for e in triple],
                    mean_kmh=round(float(kin.spd_xy[a:b + 1].mean() * 3.6), 1)))
    eligible = {side: [x for x in attempts if x["foot"] == side and not x["issues"]
                       and x["first_detected_run"]] for side in ("L", "R")}
    pairs = [dict(left=x["frames"], right=y["frames"]) for x, y in product(eligible["L"], eligible["R"])
             if len(set(x["kinds"] + y["kinds"])) == 5]
    return sorted(accepted, key=lambda v: v["frame_range"]), attempts, pairs


def review_sequences(kin, se, hop_mask, events):
    clusters, reviews = [], []
    air = kin.flight_mask | hop_mask
    for step in kin.events.get("step_sequences", []):
        a, b = step["range"]
        inside = [e for e in events if a <= kin.t[e["frame"]] <= b]
        nearby = [e["source_pts"] for e in events if not e["in_registered_step_sequence"]
                  and a - 4 <= kin.t[e["frame"]] <= b + 4]
        matches, attempts, pairs = combinations(kin, se, air, inside)
        clusters.extend(matches)
        reviews.append(dict(**coverage(inside), attempts=attempts, pairs=pairs, nearby_pts=nearby))
    return clusters, reviews
