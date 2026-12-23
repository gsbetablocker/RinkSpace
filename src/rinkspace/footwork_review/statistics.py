"""Re-evaluate strict links on the final action set without changing registration."""
from __future__ import annotations

import numpy as np

from rinkspace.analytics import compute_support_and_edgework
from rinkspace.analytics.footwork_terms import FIELD_MOVES, HOPS
from rinkspace.analytics.step_sequence import _links, review_sequences

from .decisions import edge_sign
from .source import kinematics, require


def recompute(doc, actions):
    _, kin = kinematics(doc["case"])
    se = compute_support_and_edgework(kin)
    camera = kin.exposure_camera
    if camera is None:
        ticks, states = kin.pts, np.arange(kin.n)
    else:
        ticks, states = camera.pts, camera.motion_axis().row_to_state
    require(np.array_equal(np.unique(ticks), [row[0] for row in doc["frames"]]), "Changed programme clock")
    original = {e["source_pts"]: e for e in doc["stream"]["events"]}
    hops = np.zeros(kin.n, dtype=bool)
    turns = []
    for a in actions:
        p, kind = a["source_pts"], a["identity"]
        samples = states[(ticks >= a["start_pts"]) & (ticks < a["end_pts"])]
        lo, hi = int(samples.min()), int(samples.max())
        rows = np.flatnonzero(ticks == p)
        primary = rows[np.argmax(camera.weight[rows])] if camera is not None else rows[0]
        k = int(states[primary])
        e = original.get(p, {})
        if e and e["frame"] in states[rows]:
            k = e["frame"]
        a["in_registered_step_sequence"] = any(
            s["range"][0] <= kin.t[k] <= s["range"][1] for s in kin.events.get("step_sequences", []))
        a["is_difficult_candidate"] = False
        if kind in HOPS:
            hops[samples] = True
            continue
        facts = a["observed"]
        # Preserve a strict reading only on the same measured action. A new
        # name, split or inferred edge alone cannot supply missing measurements.
        same = (e.get("kind") == kind and e["foot"] == a["foot"] and e["direction"] == a["direction"]
                and p in a["parent_ids"] and a["operation"] in ("keep", "rename")
                and all(not facts[f] or facts[f] == e[f] for f in ("entry_edge", "exit_edge")))
        a["is_difficult_candidate"] = bool(same and e["is_difficult_candidate"])
        entry, exit_ = [facts[f] or (e[f] if same else "?") for f in ("entry_edge", "exit_edge")]
        sign = edge_sign(facts["exit_edge"]) if facts["exit_edge"] else (
            e["edge_evidence"]["exit"]["sign"] if same else 0)
        body = e["body_motion"]["direction"] if same else None
        if facts["direction"] != "unknown":
            body = facts["direction"]
        turns.append(dict(source_pts=p, frame=k, kind=kind, foot=a["foot"], core_states=[lo, hi],
                          state_range=[lo, hi], entry_edge=entry, exit_edge=exit_,
                          edge_evidence={"exit": {"sign": sign}}, movement_hypotheses=[],
                          body_motion=dict(direction=body), is_difficult_candidate=a["is_difficult_candidate"],
                          in_registered_step_sequence=a["in_registered_step_sequence"]))
    turns.sort(key=lambda t: t["frame"])
    neighbors = []
    indexed = {e["source_pts"]: e for e in turns}
    air = kin.flight_mask | hops
    for left, right in zip(actions, actions[1:]):
        if left["identity"] in HOPS or right["identity"] in HOPS:
            issues = ["air"]
        elif left["foot"] == right["foot"] and left["foot"] in ("L", "R"):
            issues = _links(kin, se, air, indexed[left["source_pts"]], indexed[right["source_pts"]], turns)
        else:
            issues = ["foot_change"]
        neighbors.append(dict(left_pts=left["source_pts"], right_pts=right["source_pts"], issues=issues))
    # Poses have real neighbors, but must not introduce a technical turn
    # or an artificial intervening turn into the combination review.
    steps = [turn for turn in turns if turn["kind"] not in FIELD_MOVES]
    combinations, reviews = review_sequences(kin, se, hops, steps)
    return dict(neighbors=neighbors, combinations=combinations, sequences=reviews)
