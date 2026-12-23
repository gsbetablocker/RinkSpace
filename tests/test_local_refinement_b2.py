"""Continuation integrity, independent images and tightly restricted root/hip compensation."""

import json
import numpy as np
import pytest

from calibration.program_tracking.body_tracking import local_refinement_candidates as ca
from calibration.program_tracking.body_tracking import local_refinement_splice as sp
from calibration.program_tracking.body_tracking.local_refinement_verify import verify_packet
from rinkspace.local_refinement import ledger, lineage, materials, proposals
from rinkspace.local_refinement.competition import paired_scores
from rinkspace.io import sha256
from test_local_refinement_phase2b import rig


def test_profile_keeps_missing_normals_unknown():
    image = np.full((11, 13), 20, np.uint8)
    image[1, :] = 80
    values = materials.profile(image, [[1, 1], [10, 1]], 3)
    assert values["valid_px"][:2] == [0, 0]
    assert values["median"][:4] == [None, None, 20, 80]
    assert materials.profile(image, [[3, 3]], 2) is None


def test_material_revision_preserves_raw_and_refuses_recycled_edge():
    a = dict(id="a", material="blade", uv=[[2, 5], [8, 8]], physical_edge_id="shared", ordered=True)
    b = dict(a, id="b")
    rows = [dict(pts=3, crop=dict(sha256="a"), raw=[a, b])]
    change = dict(
        raw_id="a", side="L", basis="image", source_ids=["a"], reason="specular return", material="reflection"
    )
    entry = materials.resolve(rows, [change], 5)[0]
    assert not entry["active"][0]["segment"] and entry["active"][0]["original"] == a
    assert entry["untouched"] == [b]
    assert materials.resolve(rows, [dict(change, material="blade")], 5)[0]["active"][0]["segment"] is True
    with pytest.raises(ValueError, match="image"):
        materials.resolve(rows, [dict(change, source_ids=["unrelated"])], 5)
    with pytest.raises(ValueError, match="already assigned"):
        materials.resolve(rows, [change, dict(change, raw_id="b", side="R")], 5)
    with pytest.raises(ValueError, match="independent"):
        materials.resolve(rows, [dict(change, basis="prediction")], 5)


def test_archived_does_not_disable_normal_resume_or_input_checks(tmp_path):
    p = tmp_path / "run.json"
    f = tmp_path / "raw"
    f.write_bytes(b"clock")
    body = dict(inputs={str(f): sha256(f)}, root=str(tmp_path.resolve()), stages={}, implementation="other")
    p.write_text(json.dumps(dict(body, checksum=ledger.digest(body))), encoding="utf8")
    proof = dict(sha256=sha256(p), implementation="other")
    with pytest.raises(ValueError, match="implementation changed"):
        ledger.open_run(p)
    assert ledger.open_run(p, archived=proof) == body
    with pytest.raises(ValueError, match="stamp"):
        ledger.open_run(p, archived=dict(proof, implementation="new"))
    f.write_bytes(b"new")
    with pytest.raises(ValueError, match="input"):
        ledger.open_run(p, archived=proof)
    with pytest.raises(ValueError, match="registration"):
        lineage.attach(
            dict(replay_allowed=True, parent_sha256="other"), dict(base_sha256="expected"), tmp_path
        )


def test_no_coupling_for_pixel_only_or_generic_solver_failures():
    option = dict(locked="k")
    row = dict(id="k", mode="contact_transfer", state="fit_failed", failures=["generation"])
    assert proposals.coupling_trigger([row], option) is None
    assert not proposals.coupling_trigger([dict(row, state="eligible", failures=[])], option)
    assert proposals.coupling_trigger(
        [dict(row, state="infeasible", failure_reason="unreachable leg")], option
    )
    assert proposals.coupling_trigger([dict(row, state="rejected", failures=["ice"])], option) == "ice"
    with pytest.raises(ValueError, match="locked"):
        proposals.coupling_trigger([dict(row, mode="coupled")], option)


@pytest.mark.parametrize("side", ["L", "R"])
def test_swivel_is_bounded_and_compensates_opposite_hip_and_spine(side):
    p, s, t, obs, ids = rig(11)
    s["joint"][:, 3] = [0, 0, 1.26]
    p["pelvis_world_m"] = s["joint"][:, 0].copy()
    opt = dict(degrees=1.0, max_mm=0.9, angle_limit_deg=1.2)
    seed, d = ca.proximal_seed(p, s, ids, side, opt)
    k = d["prox_k"]
    b = "LR".index(side)
    assert np.array_equal(ids[2:-2], k)
    assert 0 < np.max(np.linalg.norm(d["prox_pos"] - p["pelvis_world_m"][k], axis=1)) * 1000 <= opt["max_mm"]
    mat = ca.quat_matrices(seed[sp.Q][k])
    for j in (2 - b, 3):
        anchor = d["prox_pos"] + ca.mv(mat[:, 0], s["joint"][k, j] - s["joint"][k, 0])
        np.testing.assert_allclose(anchor, s["joint"][k, j], atol=1e-12)
        np.testing.assert_allclose(mat[:, 0] @ mat[:, j], s["rotation"][k, j], atol=1e-12)
    chunk = dict(
        d, k=k, b=np.full(len(k), b), quat=seed[sp.Q][k][:, [1 + b, 4 + b, 7 + b]], mode="contact_transfer"
    )
    target, allowed, _ = sp.apply_pose(p, [chunk])
    assert np.array_equal(target[sp.Q], seed[sp.Q])
    assert np.array_equal(target["pelvis_world_m"], seed["pelvis_world_m"])
    kwargs = dict(value_tol=1e-12, rate_tol=1e-9, pelvis_limits=dict.fromkeys(k, opt["max_mm"]))
    proof = verify_packet(p, target, allowed, **kwargs)
    assert proof["pose_states"] == k.tolist()
    assert not allowed[:2].any() and not allowed[-2:].any()
    with pytest.raises(ValueError, match="pelvis"):
        verify_packet(p, target, allowed, **dict(kwargs, pelvis_limits=None))
    with pytest.raises(ValueError, match="pelvis"):
        verify_packet(p, target, allowed, protected=[k[0]], **kwargs)
    target["pelvis_world_m"][0, 0] += 1e-12
    with pytest.raises(ValueError, match="envelope"):
        verify_packet(p, target, allowed, **kwargs)
    with pytest.raises(ValueError, match="envelope"):
        ca.proximal_seed(p, s, ids, side, dict(opt, degrees=2.0))
    with pytest.raises(ValueError, match="overlapping"):
        sp.apply_pose(p, [chunk, chunk])


def test_tail_decision_uses_paired_observations_and_bounds_centre():
    job = dict(raw=[{}] * 10, objective="blade", decision_stat="p95", max_mean_increase_px=0.1)
    policy = dict(uncertainty=0.2)

    def make(x, base):
        return dict(
            parent=base,
            state="baseline" if base else "eligible",
            failures=[],
            measurement=dict(n=len(x), direct=x, paired=x, score=float(np.median(x))),
        )

    parent = make([1] * 9 + [30], True)
    a, b = paired_scores(job, [parent, make([8] * 10, False)], policy)
    assert a["measurement"]["score"] > b["measurement"]["score"] and b["failures"] == ["centre_regression"]
    assert parent["measurement"]["score"] == 1
    with pytest.raises(ValueError, match="paired cohort"):
        paired_scores(job, [parent, make([1] * 9, False)], policy)
    with pytest.raises(ValueError, match="budget"):
        paired_scores(dict(job, max_mean_increase_px=0.5), [parent], policy)


def test_guard_rejects_new_air_or_large_turn_instead_of_trading_for_pixels():
    old = dict(air_ms=[3.0, 0], turn_deg=[7.0, 8.0])
    budget = dict(air_ms=0.0, turn_deg=2.0)
    assert proposals.dynamic_failures(old, old, budget) == []
    assert proposals.dynamic_failures(old, dict(old, air_ms=[0.0, 2.0]), budget) == ["unsupported"]
    bad = dict(old, turn_deg=[11.0, 6.0])
    assert proposals.dynamic_failures(old, bad, budget) == ["angular_step"]
    assert proposals.coupling_trigger(
        [dict(id="a", mode="contact_transfer", state="rejected", failures=["angular_step"])], dict(locked="a")
    )
    with pytest.raises(ValueError, match="invalid"):
        proposals.dynamic_failures(old, dict(old, air_ms=[float("nan"), 0.0]), budget)
