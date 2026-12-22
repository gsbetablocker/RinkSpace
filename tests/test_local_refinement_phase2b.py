"""Small deterministic rigs exercise the CPU proposal, physical and storage paths."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from calibration.program_tracking.body_tracking import local_refinement_candidates as ca
from calibration.program_tracking.body_tracking import local_refinement_physics as ph
from calibration.program_tracking.body_tracking import local_refinement_splice as sp
from calibration.program_tracking.body_tracking import local_refinement_verify as verify
from calibration.program_tracking.body_tracking import programme_clearance
from rinkspace.local_refinement import ledger
from rinkspace.local_refinement.proposals import association_measurement, generate, check_delta
from rinkspace.local_refinement.competition import qualified
from rinkspace.local_refinement.review import union_bbox
from scripts.verify_local_refinement_phase2b import SOLVER, free_profile, transfer_options


def rig(n=7):
    rest = np.zeros((55, 3))
    parents = np.zeros(55, int)
    for b, sign in enumerate([1, -1]):
        rest[[1 + b, 4 + b, 7 + b]] = [[0.1 * sign, 0, 1.0], [0.1 * sign, 0.1, 0.55], [0.1 * sign, 0, 0.1]]
        parents[[4 + b, 7 + b]] = [1 + b, 4 + b]
        rest[[13 + b, 16 + b, 18 + b, 20 + b]] = [
            [0, 0, 1.4],
            [0.15 * sign, 0, 1.4],
            [0.42 * sign, 0.12, 1.4],
            [0.65 * sign, 0, 1.4],
        ]
    rest[0] = [0, 0, 1.1]
    ns = np.arange(n, dtype=np.int64) * 40_000_000
    Q = np.zeros((n, 55, 4))
    Q[..., 3] = 1
    points = np.array(
        [
            [-0.01, -0.11, -0.1],
            [0.01, -0.11, -0.1],
            [0, 0.11, -0.1],
            [0, 0.08, -0.075],
            [0.015, 0.1, 0.0],
            [-0.015, 0.1, 0.0],
            [0, -0.1, 0.0],
        ]
    )
    p = dict(
        rest=rest,
        parents=parents,
        motion_state_ns=ns,
        skate_mesh_local_m=np.stack([points] * 2),
        skate_mesh_faces=np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6]]),
        skate_mesh_parts=np.array(["steel_runner", "toe_pick_head", "upper"]),
        skate_edge_local_m=np.tile(points[[0, 2]], (2, 2, 1, 1)),
        shoe_mount_basis=np.tile(np.eye(3), (2, 1, 1)),
        mount_local_m=np.zeros((2, 3)),
    )
    p[sp.Q] = Q
    p[sp.RATE] = np.zeros((n, 6, 3))
    score = dict(joint=np.tile(rest, (n, 1, 1)), rotation=np.tile(np.eye(3), (n, 55, 1, 1)))
    c = np.zeros((n, 16))
    c[:, 6] = 1200
    c[:, 2] = -3
    t = SimpleNamespace(c=c, frame=np.arange(n))
    obs = {}
    for b, side in enumerate("LR"):
        pts = ca.points(
            score["joint"][:, 4 + b] * 1000,
            score["joint"][:, 7 + b] * 1000,
            score["rotation"][:, 7 + b],
            ca.equipment(p)[1][b],
        )
        image = ca.project(c, pts)
        target = np.full_like(image, np.nan)
        target[:, 2] = image[:, 2]
        target[1:-1, 2, 1] += 4
        obs[side] = dict(
            target=target,
            sigma=np.where(np.isfinite(target), 3.0, np.nan),
            rows=list(range(n)),
            allow_axis=[False] * n,
        )
    return p, score, t, obs, np.arange(n)


def test_assignment_competition_and_reversal():
    dots = [
        dict(id="a", physical_edge_id=1, material="unknown", uv=[[0, 0], [1, 0]]),
        dict(id="b", physical_edge_id=1, material="blade", uv=[[0, 1], [15, 1]], ordered=True),
    ]
    a = dict(side="L", raw_id="a", material="blade", basis="image", source_ids=["ref"], reason="image")
    b = dict(a, raw_id="b", side="R")
    short, long = ca.association_only(dots, [[a], [b]], 2)
    assert short["active"][0]["original"] == dots[0] and short["active"][0]["uv"] == [[0.5, 0]]
    assert not short["active"][0]["segment"] and long["active"][0]["ordered"]
    assert long["untouched"] == dots[:1]
    checks = [dict(b, uv=[5, 1])]
    assert association_measurement(dict(identity_checks=checks), long)["score"] == 2.5
    for change in [[a, b], [dict(b, basis="model")]]:
        with pytest.raises(ValueError):
            ca.association_only(dots, [change], 2)
    with pytest.raises(ValueError, match="steel"):
        ca.association_only([dict(dots[0], material="shoe")], [[a]], 2)


@pytest.mark.parametrize("b", [0, 1])
def test_one_leg_lm_locked_without_axis(b):
    p, s, t, o, ids = rig()
    prof = free_profile(ids, np.isin(ids, [0, 3, 6]), [])
    obs = o["LR"[b]]
    delta, log = ca.free_leg(p, s, t, ids, b, obs, prof, SOLVER)
    packet, area, _ = sp.apply_pose(p, [dict(delta, mode="free_leg")])
    q = packet[sp.Q]
    assert log["iterations"] > 0 and delta["quat"].shape == (5, 3, 4)
    assert np.array_equal(q[~area], p[sp.Q][~area]) and np.max(abs(q - p[sp.Q])) > 0
    assert not area[[0, -1]].any() and area[:, [1 + b, 4 + b, 7 + b]].sum() == 15
    obs["allow_axis"][1] = True
    with pytest.raises(ValueError, match="axis"):
        ca.free_leg(p, s, t, ids, b, obs, prof, SOLVER)


def test_transfer_lift_knee_tooth(monkeypatch):
    p, s, t, obs, ids = rig()
    ref = lambda time: dict(joints=s["joint"].copy(), rotations=s["rotation"].copy())
    monkeypatch.setattr(ca.ProgrammeMotion, "from_exposures", lambda *_: ref)
    cfg = transfer_options("04", ids)[0]["profile"]
    cfg["L"].update(height=[[2, 10], [3, 25], [4, 12]], toe_height_mm=0.0, toe_weight=0.01)
    cfg["R"].update(height=[[i, 0] for i in range(len(ids))])
    d, stats = ca.contact_transfer(p, s, t, ids, obs, cfg, dict(SOLVER, iterations=4))
    assert np.isclose(d["height"][2], 25) and np.all(d["height"][5:] == 0)
    assert len(stats["sides"]) == 2 and np.isfinite(d["quat"]).all()
    cfg["L"].update(height=[[3, -2300]])
    with pytest.raises(ValueError, match="unreachable"):
        ca.contact_transfer(p, s, t, ids, obs, cfg, dict(SOLVER, iterations=1))


def test_interval_generated_height_preserves_end_derivatives(monkeypatch):
    from calibration.program_tracking.body_tracking import programme_world_motion as wm

    p, s, t, obs, ids = rig()
    ns = p["motion_state_ns"]
    for key in ("delta", "rate"):
        p[sp.IK + key] = np.zeros((len(ids), 6, 4))
    p[sp.IK + "ns"] = ns
    p[sp.IK + "rate"][[1, 4], 1, 0] = 0.001
    source = ca.CubicHermiteSpline(ns / 1.0e9, p[sp.IK + "delta"], p[sp.IK + "rate"])

    class Motion:
        def rot(self, ts):
            q = np.tile(p[sp.Q][0], (len(ts), 1, 1))
            q[:, sp.LEGS] += source(ts)
            return q

        def xyz(self, ts):
            return np.stack([ts, ts * 0, 0.005 * np.sin(ts * np.pi / 0.04) ** 2], -1)

    monkeypatch.setattr(ca.ProgrammeMotion, "from_exposures", lambda *_: Motion())

    def fk(x, r, *_):
        j = np.tile(s["joint"][0], (len(x), 1, 1))
        j[:, 8, 2] += x[:, 2]
        return j, r

    monkeypatch.setattr(wm, "evaluate_fk", fk)
    control = ca.interval_only(
        p, t, 1, 4, 1, dict(step_ns=1000000, transition_ns=40000000, max_offset_m=0.02)
    )
    assert np.array_equal(control["cols"], [1, 3, 5])
    assert np.max(abs(control["delta"])) > 0
    assert np.array_equal(control["rate"][[0, -1]], p[sp.IK + "rate"][[1, 4], 1::2])
    assert not control["delta"][control["ns"].searchsorted(ns[1:5])].any()


@pytest.mark.parametrize("b", [0, 1])
def test_arm_roll_and_declared_unlock(b):
    p, s, t, obs, ids = rig()
    cfg = dict(roll_degrees=np.ones((5, 3)))
    arm = ca.upper_chain(p, s, ids, b, cfg)
    target, audit, _ = ca.assemble(
        p, t, s, [dict(arm, mode="upper_chain")], {}, value_tol=1e-12, rate_tol=1e-10
    )
    assert np.array_equal(target[ca.Q][:, ca.LEGS], p[ca.Q][:, ca.LEGS])
    other = np.array([14, 17, 19, 21]) - b
    assert np.array_equal(target[ca.Q][:, other], p[ca.Q][:, other])
    assert audit["affected_intervals"] == [dict(start=0, end=5)]
    with pytest.raises(ValueError, match="pelvis frozen"):
        ca.upper_chain(p, s, ids, b, dict(cfg, pelvis_degrees=[0, 0, 0]))
    with pytest.raises(ValueError, match="fingers"):
        ca.upper_chain(p, s, ids, b, dict(cfg, finger_degrees={"25": [1, 0, 0]}))
    with pytest.raises(ValueError, match="reach"):
        ca.upper_chain(
            p,
            s,
            ids,
            b,
            dict(unlock_reason="unreachable", wrist_m=np.ones((5, 3)) * 3, orbit_degrees=np.zeros((5, 6))),
        )
    wr = s["joint"][1:-1, 20 + b]
    coupled = ca.upper_chain(
        p,
        s,
        ids,
        b,
        dict(
            unlock_reason="unreachable",
            counterexample_ids=["w"],
            pelvis_unlocked=True,
            pelvis_degrees=np.ones((5, 3)),
            orbit_degrees=np.zeros((5, 6)),
            wrist_m=wr,
        ),
    )
    assert 0 in coupled["joints"] and np.isfinite(coupled["quat"]).all()


def test_dag_joint_same_seed_and_incompatible_selections():
    jobs = [dict(id="a"), dict(id="b"), dict(id="e", after=["a", "b"])]

    def fit(task, deps):
        rng = np.random.default_rng(10 + ord(task["id"]))
        return rng.normal() + sum(deps.values())

    assert ca.schedule(jobs, fit, 1) == ca.schedule(jobs, fit, 2)
    with pytest.raises(ValueError, match="cyclic"):
        ca.schedule([dict(id="e", after=["e"])], fit, 2)

    def pool(label, interval):
        return [
            dict(
                id=label + str(i),
                parent=i == 0,
                parent_sha256="p",
                observations_sha256="o",
                footprint=[] if i == 0 else [interval],
            )
            for i in range(2)
        ]

    a, b = pool("a", 1), pool("b", 2)
    pairs = ca.compare_combinations([a, b], lambda pair: {})
    assert [x["members"] for x in pairs] == [["a0", "b0"], ["a0", "b1"], ["a1", "b0"], ["a1", "b1"]]
    b[1]["footprint"] = [1]
    with pytest.raises(ValueError, match="coupled"):
        ca.compare_combinations([a, b], lambda pair: {})
    b[1]["parent_sha256"] = "foreign"
    with pytest.raises(ValueError, match="provenance"):
        ca.compare_combinations([a, b], lambda pair: {})


def test_mixed_lattice_last_endpoint_cross_batch_hard_hit(monkeypatch):
    ns = np.array([0, 40, 160, 200]) * 1_000_000
    seen = []

    class Motion:
        times = ns * 1.0e-9

        def __call__(self, t):
            seen.extend(t.tolist())
            return dict(joints=np.zeros((len(t), 22, 3)), rotations=np.tile(np.eye(3), (len(t), 22, 1, 1)))

    monkeypatch.setattr(ph.ProgrammeMotion, "from_exposures", lambda *_: Motion())
    called = []

    def registered(j, ank, r, mesh):
        called.append(len(j))
        return {}

    def mesh(p, x):
        z = np.where(x == 3, -0.004, 0.0)
        vertices = np.zeros((len(x), 1, 3))
        vertices[:, 0, 2] = z
        return [(vertices, None)]

    monkeypatch.setattr(programme_clearance, "mesh_samples", mesh)
    monkeypatch.setattr(programme_clearance, "crossing_intervals", lambda *_: {})
    monkeypatch.setattr(programme_clearance, "hardware_hits", lambda *_: {})
    monkeypatch.setattr(programme_clearance, "registered_leg_hits", registered)
    monkeypatch.setattr(programme_clearance, "footwear_hits", lambda *_: [])
    result = ph.rigid_sweep(None, {"motion_state_ns": ns}, batch=137)
    assert len(seen) == 2001 == sum(called) == result["unique_samples"]
    assert np.allclose(np.diff(seen), 0.0001) and result["subdivision_runs"][1]["steps"] == 1200
    assert result["minimum_solid_height_mm"] == -4 and result["hard_hit_count"] == 1
    assert result["hits"][0]["first"] == dict(left_state=2, right_state=3, numerator=400, denominator=400)
    with pytest.raises(ValueError):
        verify.check_grid(ns.tolist(), result)


def test_soft_and_exposure_veto():
    soft = dict(exposure=dict(max_mm=4), midpoint=dict(max_mm=7))
    assert ph.surface_gate(soft, dict(soft_mm=6)) == ["midpoint"]
    parent = dict(measurement=dict(conflicts=[], n=2, score=3))
    new = dict(state="eligible", measurement=dict(conflicts=[], n=2, score=2.95))
    policy = dict(min_gain=0.04, uncertainty=0.1)
    assert not qualified(new, parent, policy)
    new["measurement"]["score"] = 0.2
    assert qualified(new, parent, policy)
    assert not qualified(dict(new, failures=["rigid"]), parent, policy)
    new["measurement"]["conflicts"] = [6]
    assert not qualified(new, parent, policy)


def test_budget_protected_arm_and_pure_interval():
    window = dict(
        variable_masks=[dict(chain_ids=["arm.L"], states=[dict(start=1, end=3)])],
        frozen_chain_ids=["fingers.L"],
        changed_interval_budget=[dict(start=0, end=4)],
        derivative_halo=[],
    )
    proof = dict(affected_intervals=[dict(start=0, end=4)], compensation_states=[], pose_states=[2])
    chunk = dict(joints=[13, 16, 18, 20], k=[2])
    job = dict(mode="upper_chain", side="L")
    check_delta(window, job, chunk, proof)
    with pytest.raises(ValueError, match="frozen"):
        check_delta(window, job, dict(chunk, joints=[20, 25]), proof)
    with pytest.raises(ValueError, match="interval pose"):
        check_delta(window, dict(job, mode="interval_only"), chunk, proof)
    with pytest.raises(ValueError, match="outside interval"):
        check_delta(window, job, chunk, dict(proof, affected_intervals=[dict(start=0, end=5)]))


@pytest.mark.parametrize("free,warn,block", [(151, False, False), (149, True, False), (79, True, True)])
def test_storage_quotas_and_interrupted_asset(tmp_path, monkeypatch, free, warn, block):
    gib = 1024**3
    for key in ("DISK_WARN", "DISK_BLOCK", "RUN_GROWTH"):
        monkeypatch.delenv("RINKSPACE_" + key + "_GIB", raising=False)
    monkeypatch.setattr(ledger.shutil, "disk_usage", lambda p: SimpleNamespace(free=free * gib))
    if block:
        with pytest.raises(OSError, match="disk gate"):
            ledger.Writer(tmp_path, {})
        return
    writer = ledger.Writer(tmp_path, {})
    assert bool(writer.disk["warnings"]) == warn
    writer.check(5 * gib - 1)
    with pytest.raises(OSError, match="strict"):
        writer.check(5 * gib)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "rename", interrupt)
    with pytest.raises(KeyboardInterrupt):
        writer.binary("Compare", b"page", ".html")
    assert not writer.files and not list(tmp_path.iterdir())


def test_one_box_all_hypotheses():
    assert union_bbox(150, 100, [np.array([[75, 55]]), np.array([[2, 48], [83, 44]]), [[128, 60]]], 8) == [
        0,
        36,
        137,
        33,
    ]
    with pytest.raises(ValueError):
        union_bbox(100, 100, [[np.nan, np.nan]], 2)


def test_sampling_uses_cpu_and_separate_cache_keys(tmp_path, monkeypatch):
    from calibration.program_tracking.body_tracking import exposure_body_review as review

    marker = tmp_path / "identity"
    marker.write_bytes(b"one motion")
    slots = tmp_path / "hot"
    calls = []

    def batches(m, packet, times, batch=64, *, device):
        assert device == "cpu"
        calls.append(times)
        yield 0, np.tile(times[:, None, None], (1, 3, 3)), {}

    monkeypatch.setattr(review, "surface_batches", batches)
    monkeypatch.setattr(
        review.ProgrammeMotion, "from_exposures", lambda *_: SimpleNamespace(times=[0, 0.04, 0.08])
    )

    def get(ticks):
        return review.surface_hot_cache(
            None, {}, marker, slots, device="cpu", sample_ns=np.array(ticks), max_slots=2
        )

    a = get([0, 40000000])
    assert get([0, 40000000]) == a
    b = get([20000000, 60000000])
    assert a != b and len(calls) == 2 and np.allclose(calls[1], [0.02, 0.06])
    assert len(list(slots.glob("*.npy"))) == 2
    with pytest.raises(ValueError):
        get([0.25, 0.5])


def test_real_fit_determinism():
    p, s, t, o, ids = rig()
    prof = free_profile(ids, np.isin(ids, [0, 3, 6]), [])

    def fit(task, deps):
        side = task["id"]
        j = dict(mode="free_leg", ids=ids.tolist(), side=side, obs=o, solver=SOLVER)
        return generate(p, s, t, j, dict(profile=prof), {})[0]["quat"]

    jobs = [dict(id=key) for key in "RL"]
    serial = ca.schedule(jobs, fit, 1)
    assert all(np.array_equal(a, b) for a, b in zip(serial, ca.schedule(jobs, fit, 2), strict=True))
