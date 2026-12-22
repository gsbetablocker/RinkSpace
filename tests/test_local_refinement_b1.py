"""Independent-side composition, challenge-only evidence, and grip replay."""

import numpy as np
import pytest

from calibration.program_tracking.body_tracking import local_refinement_candidates as ca
from rinkspace.local_refinement.competition import check_vetoes, claim_intervals
from rinkspace.local_refinement.execution import conflict_change, grip_keys, grip_summary
from scripts.verify_local_refinement_phase2b import SOLVER, transfer_options
from test_local_refinement_phase2b import rig


@pytest.mark.parametrize("side", ["L", "R"])
def test_separate_support_mask_keeps_other_leg_out(monkeypatch, side):
    p, s, camera, obs, ids = rig()

    def mock_motion(*_):
        return lambda time: dict(joints=s["joint"].copy(), rotations=s["rotation"].copy())

    monkeypatch.setattr(ca.ProgrammeMotion, "from_exposures", mock_motion)
    cfg = transfer_options("04", ids)[0]["profile"]
    cfg[side].update(height=[[2, 10], [3, 25], [4, 12]])
    obs = {side: obs[side]}
    delta, stats = ca.contact_transfer(
        p, s, camera, ids, obs, cfg, dict(SOLVER, iterations=4), side_mask=side
    )
    np.testing.assert_array_equal(delta["k"], ids[1:-1])
    assert np.all(delta["b"] == "LR".index(side))
    assert len(stats["sides"]) == 1 and np.isfinite(delta["quat"]).all()
    with pytest.raises(ValueError, match="contact side"):
        ca.contact_transfer(p, s, camera, ids, obs, cfg, SOLVER, side_mask="unknown")


def test_joint_claims_cover_both_end_intervals():
    occupied = set()
    item = dict(mode="free_leg", footprint=[2, 3, 4])
    claim_intervals(occupied, item, dict(b=[0]))
    claim_intervals(occupied, dict(item, mode="contact_transfer"), dict(b=[1]))
    for mode, chunk in [("interval_only", {"cols": [1]}), ("free_leg", {"b": [0]}), ("coupled", {})]:
        with pytest.raises(ValueError, match="overlap"):
            claim_intervals(occupied, dict(mode=mode, footprint=[4, 5]), chunk)
    claim_intervals(occupied, dict(mode="coupled", footprint=[5]), {})


def test_veto_does_not_promote_or_replace_parent():
    groups = {"a": [dict(parent=True, id="p"), dict(parent=False, id="a.new")]}
    row = dict(candidate_id="a.new", reason="unsupported", evidence_ids=["clip"])
    raw = dict(parent_sha256="base", trials_sha256="round", reject=[row])
    assert check_vetoes(raw, "base", "round", groups) == {"a.new": "unsupported"}
    for x in [
        dict(raw, parent_sha256="foreign"),
        dict(raw, trials_sha256="next"),
        dict(raw, reject=[row, row]),
        dict(raw, reject=[dict(row, candidate_id="p")]),
        dict(raw, reject=[dict(row, evidence_ids=[])]),
    ]:
        with pytest.raises(ValueError):
            check_vetoes(x, "base", "round", groups)


def test_replay_detects_new_conflicts_even_at_equal_count():
    assert conflict_change([2, 3, 3], [3, 4]) == dict(inherited=[3], introduced=[4], resolved=[2])


def test_hand_evidence_grid_labels_and_penetration():
    spans = [(1, 2), (1, 2)]
    row = dict(
        denominator=2,
        hand="L",
        foot="R",
        target="toe_web",
        phase="hold",
        frame=1,
        pts=3,
        finger_bone_hit=0,
        forearm_hit=0,
        vertices_beyond_3mm=0,
        steel_gap_mm=1,
        hand_vertex_distance_mm=100,
        solid_clearance_mm=2,
        thumb_mm=1,
        index_mm=2,
        middle_mm=3,
        ring_mm=4,
        little_mm=5,
        palm_mm=6,
    )
    rows = [dict(row, grip=g, state=i // 2, numerator=i % 2) for g in range(2) for i in range(2, 5)]
    good = grip_summary(rows, rows[::-1], spans, 2)
    assert good["samples"] == 6 and not good["failed"]
    for field in ("finger_bone_hit", "forearm_hit", "vertices_beyond_3mm"):
        assert grip_summary([dict(rows[0], **{field: 1}), *rows[1:]], rows, spans, 2)["failed"]
    for bad in [rows[:-1], rows + [rows[-1]], [dict(rows[0], numerator=2), *rows[1:]]]:
        with pytest.raises(ValueError):
            grip_keys(bad, spans, 2)
    with pytest.raises(ValueError, match="correspondence"):
        grip_summary(rows, [dict(rows[0], pts=7), *rows[1:]], spans, 2)
    with pytest.raises(ValueError, match="invalid grip"):
        grip_summary([dict(rows[0], palm_mm=np.nan), *rows[1:]], rows, spans, 2)


def test_combined_recheck_rejects_collision_between_independently_eligible_legs(monkeypatch):
    from types import SimpleNamespace
    from rinkspace.local_refinement import competition as co
    from rinkspace.local_refinement.proposals import physics

    jobs = [
        dict(side=side, mode="contact_transfer", objective="blade", raw=[{"side": b}])
        for b, side in enumerate("LR")
    ]

    def entry(b, p):
        return dict(
            id=str(b) + str(int(p)),
            parent=p,
            footprint=[2, 3],
            parent_sha256="p",
            observations_sha256="s",
            measurement={"direct": [10 if p else 2]},
        )

    pools = [[entry(i, True), entry(i, False)] for i in range(2)]
    run = dict(binding={"parent_sha256": "p"}, policy={"device": "cpu"}, protected_states=[])
    writer = SimpleNamespace(root=None, put=lambda k, v: k)
    monkeypatch.setattr(co, "observation_hash", lambda r: "s")
    monkeypatch.setattr(co, "chunk_for", lambda root, r: {"b": [int(r["id"][0])]})
    monkeypatch.setattr(co, "build", lambda *a: ({}, {"affected_intervals": [dict(start=1, end=3)]}, None))

    def screen(t, z, shared, *args):
        assert shared == {1, 2, 3}
        return {"failures": ["midpoint"], "surface": dict(exposure={"max_mm": 1}, midpoint={"max_mm": 15})}

    monkeypatch.setattr(physics, "screening", screen)
    trials = co.paired_legs(run, writer, (None, None, None, {}), jobs, pools, {"00", "10"})
    assert len(trials) == 4 and trials[-1]["flags"] == ["midpoint"]
    assert min(r["score"] for r in trials if not r["flags"]) == 6
    pools[0][0]["parent_sha256"] = "wrong"
    with pytest.raises(ValueError, match="foreign"):
        co.paired_legs(run, writer, (None, None, None, {}), jobs, pools, {"00", "10"})
