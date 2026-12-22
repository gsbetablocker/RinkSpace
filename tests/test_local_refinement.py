"""Deterministic, CPU-only contract fixtures. No source footage, evaluation or fitting."""

import json
from pathlib import Path

import numpy as np
import pytest

from rinkspace.local_refinement.contracts import (
    SPEC,
    TYPES,
    audit_ledger,
    check_clock,
    check_tables,
    envelope,
    spans,
    validate,
)
from rinkspace.local_refinement.scan import coverage, plan, rank_pair_views, scan
from rinkspace.local_refinement.ledger import Writer, open_run
from calibration.program_tracking.body_tracking.local_refinement_splice import (
    Q,
    RATE,
    IK,
    apply_pose,
    bound_rates,
    splice,
)
from calibration.program_tracking.body_tracking.local_refinement_verify import (
    check_grid,
    compare,
    curve_difference,
    grid_plan,
    verify_packet,
)

DG = "a" * 64
ASSET = dict(root="data", path="controls.npz", sha256=DG)
ST = dict(row_id="r0", frame=0, pts=0, shot_id="s", exposure_id="e0", state_id=0, motion_ns=0)
POLICY = dict(
    contact_mm=3,
    direct_gt_px=20,
    leak_p90_px=20,
    unsupported_outline_px=20,
    across_mm=20,
    both_mm=10,
    air_phases=["flight"],
    scan_steps=80,
    fine_steps=400,
    near_mm=1,
    union=["leak_p90_px"],
)
TOL = dict(value_tol=1.0e-12, rate_tol=1.0e-10)


def clock():
    return [
        dict(
            adapter="native_pts",
            stamp=dict(
                ST,
                row_id=f"r{i}",
                frame=i,
                pts=40 * i,
                exposure_id=f"e{i}",
                motion_ns=i * 40000000,
                state_id=i,
            ),
            layer_id=f"l{i}",
            layer_weight=1.0,
            representative_frame=i,
            is_repeat=False,
            primary=True,
            axis_source="native_pts",
            next_interval="last" if i == 2 else "regular",
            dt_to_next_ns=None if i == 2 else 40000000,
            drop_multiplier=1,
            drop_source_ids=[],
        )
        for i in range(3)
    ]


def examples():
    a, d = ASSET, DG
    loss = dict(
        metric_id="err",
        role="target",
        direction="lower",
        unit="px",
        min_gain=1,
        max_regression=0,
        measurement_uncertainty=1,
        cohort_id="common",
    )
    policy = dict(
        scan_profile=a,
        signal_policy=a,
        losses=[loss],
        holdout=0,
        max_final_step_ns=100000,
        collision_floor_mm=-1,
        soft_tissue_review_mm=8,
        outside_regression_budget=0,
        position_epsilon_mm=0,
        rotation_entry_epsilon=0,
        velocity_epsilon_m_s=0,
        angular_velocity_epsilon_rad_s=0,
        require_own_boot=True,
        require_full_sweep=True,
        require_review=True,
    )
    storage = dict(
        warn_free_gib=3,
        block_high_cache_below_gib=2,
        growth_warning_gib=1,
        allow_low_space=False,
        high_cache=False,
        task_quota_bytes=10,
        planned_peak_bytes=1,
        free_before_bytes=50,
        concurrency=1,
        full_frame_dumps=0,
        per_trial_skin_files=0,
        full_review_videos=0,
        surface_hot_slots=1,
    )
    binding = dict(
        adapter="native_pts",
        base_role="working",
        source=a,
        camera=a,
        camera_binding=a,
        scene=a,
        parent=a,
        registration=a,
        rig=a,
        skate_mount=a,
        actions=a,
        raw_observations=[a],
        source_size_px=[2, 2],
        time_base=[1, 1000],
        first_pts=0,
        last_pts=80,
        nominal_rate=[25, 1],
        packet_axis="pts",
        packet_has_source_pts=True,
        protected_domain=a,
        drop_evidence=[],
        bundle=a,
        counts=dict(
            presentations=3, layers=3, independent_exposures=3, states=3, intervals=2, within_shot_pairs=2
        ),
    )
    metric = dict(
        metric_id="err",
        unit="px",
        cohort_id="test",
        side="L",
        stat="max",
        value=1,
        n=1,
        missing=0,
        evidence_ids=["a"],
    )
    check = dict(
        grid_plan([0, 40000000, 80000000]),
        curve="native",
        grid="bounded_time",
        unique_samples=801,
        own_boot=True,
        hard_hit_count=0,
        hit_evidence=[],
        soft_at_exposures_mm=0,
        soft_between_mm=0,
        grip_required=False,
        grip_evidence=None,
        minimum_solid_height_mm=0,
    )
    exterior = dict(
        unchanged_state_count=2,
        unchanged_interval_count=0,
        method="coefficient_equality",
        frozen_field_changes=0,
        undeclared_writes=0,
        missing_intervals=0,
        position_max_mm=0,
        rotation_entry_max=0,
        velocity_max_m_s=0,
        angular_velocity_max_rad_s=0,
        seams_checked=[0],
        frozen_chain_checks=[],
        proof=a,
        regressions=0,
    )
    qa = dict(
        scope="local",
        parent_sha256=d,
        candidate_sha256=d,
        clock_sha256=d,
        observations_sha256=d,
        holdout=0,
        coverage=dict(
            layers=3,
            exposures=3,
            states=3,
            intervals=2,
            raw_valid=1,
            fit_valid=1,
            missing=0,
            unexplained_drops=0,
        ),
        exterior=exterior,
        sweeps=[check],
        comparisons=[],
        reconstruction=dict(level="assembly_only", exact=True, fields_checked=1, evidence=a),
        gates=[
            dict(gate_id=g, status="pending", reason="test", evidence_ids=["e"])
            for g in SPEC["$defs"]["GateId"]["enum"]
        ],
        residual_ids=[],
        storage=dict(
            task_net_bytes=0,
            volume_net_bytes=0,
            peak_task_bytes=0,
            free_after_bytes=1,
            warnings=[],
            blocked=False,
            external_growth_possible=True,
        ),
        result="needs_evidence",
    )
    windows = plan(
        clock(),
        [],
        dict(
            cases=[
                dict(
                    id="one",
                    first=1,
                    last=1,
                    anchor=1,
                    kind="exposure_side",
                    side="L",
                    queue="primary",
                    reason="read",
                    reasons=["err"],
                )
            ]
        ),
    )
    return {
        "Run": dict(
            implementation=a,
            policy=policy,
            storage=storage,
            input_manifest=a,
            output_root="task",
            seed=0,
            mode="read_only",
            registration_write=False,
            publish=False,
        ),
        "Binding": binding,
        "Clock": clock()[0],
        "Observation": dict(
            stamp=ST,
            side="L",
            material="steel",
            kind="blade_segment",
            origin="direct_image",
            origin_code=1,
            visibility="clear",
            ordered=False,
            uv_px=[[1, 1], [2, 2]],
            sigma_px=1,
            confidence=None,
            association="assigned",
            source_ref=a,
            raw_id="raw",
            predecessor_ids=[],
            usage="fit",
            reason="fixture",
            review="none",
        ),
        "Scan": scan(clock(), [], [], [], POLICY)[0][0],
        "Probe": dict(
            at=ST,
            side="L",
            seed="start",
            perturbation=a,
            rejections=[],
            metrics=[metric],
            feasible=True,
            screen_only=True,
            eligible_for_splice=False,
        ),
        "Window": windows[0],
        "Candidate": dict(
            window_id="one",
            parent_sha256=d,
            strategy="parent",
            variant="base",
            seed_ids=[],
            recipe=a,
            delta=None,
            solver=dict(
                implementation="fixture", iterations=0, termination="saved", tolerance=0, seed=0, device="cpu"
            ),
            observations_sha256=d,
            protected_sha256=d,
            stance_hypothesis_ids=[],
            metrics=[metric],
            failures=[],
            witnesses=[],
            state="baseline",
            time_ms=0,
            peak_bytes=0,
        ),
        "Decision": dict(
            window_id="one",
            parent_id="base",
            rivals=[
                dict(
                    candidate_id="base",
                    verdict="retain",
                    reason="test",
                    failing_gate_ids=[],
                    evidence_ids=["e"],
                )
            ],
            outcome="keep_parent",
            selected_id="base",
            comparison=[],
            reason="tie",
            uncertainties=[],
            reviewer="analyst",
            review="pending",
            evidence_ids=["e"],
        ),
        "Patch": dict(
            parent_sha256=d,
            candidate_sha256=d,
            observations_sha256=d,
            selection_ids=["id"],
            application_order=["id"],
            chain_mask=windows[0]["variable_masks"],
            pose_states=spans([1]),
            affected_intervals=spans([0, 1]),
            compensation_states=[0, 2],
            held_side="R",
            changed_fields=[Q],
            removed_metadata=[],
            added_metadata=[],
            curve_clock="pts",
            interpolation="hermite",
            continuity="C1",
            quaternion_signs_aligned=True,
            merge_strategy="disjoint",
            delta_manifest=a,
            reconstruction=a,
            output=a,
            registration_change=False,
        ),
        "QA": qa,
        "Review": dict(
            qa_id="qa",
            candidate_sha256=d,
            source_sha256=d,
            index=a,
            items=[
                dict(
                    window_id="one",
                    at=ST,
                    source_crop=a,
                    baseline_overlay=a,
                    selected_overlay=a,
                    rival_overlays=[],
                    crop_xywh=[0, 0, 1, 1],
                    curve_ref=a,
                    evidence_ids=["ev"],
                    role="core",
                    notes=[],
                )
            ],
            residuals=[],
            decision="pending",
            user_record=None,
            registration_change=False,
        ),
        "Manifest": dict(
            run_id="local",
            stage="inspect",
            input_hashes=[d],
            result="complete",
            files=[dict(record_type="Clock", asset=a, rows=1)],
            record_counts={"Clock": 1},
            warnings=[],
            rollback=a,
            registration_change=False,
        ),
    }


@pytest.mark.parametrize("kind", TYPES)
def test_types(kind):
    payload = examples()[kind]
    validate(envelope(kind, payload, "p"))
    payload.pop(SPEC["$defs"][kind]["required"][0])
    with pytest.raises(ValueError):
        validate(envelope(kind, payload, "p"))


@pytest.mark.parametrize("error", ["pts", "duplicate", "delay", "tail"])
def test_bad_clock(error):
    data = clock()
    binding = examples()["Binding"]
    check_clock(data, binding)
    if error == "pts":
        data[1]["stamp"]["pts"] += 1
    if error == "duplicate":
        data.append(data[0])
    if error == "tail":
        data[-1]["dt_to_next_ns"] = 1000
    if error == "delay":
        binding["adapter"] = "layered_exposure"
        for i, r in enumerate(data):
            r.update(adapter="layered_exposure", tick=i, delay_ms=int(i == 1))
    with pytest.raises(ValueError):
        check_clock(data, binding)


def test_metric_unknown_not_zero():
    s = examples()["Scan"]
    s["metrics"][0]["value"] = 0
    with pytest.raises(ValueError):
        validate(envelope("Scan", s, "m"))


def test_grid():
    t = [0, 40000000, 160000000, 200000000]
    g = grid_plan(t)
    assert g["expected_samples"] == 2001
    sweep = dict(g, unique_samples=2001, own_boot=True, hard_hit_count=0, hit_evidence=[])
    check_grid(t, sweep)
    for item in [
        dict(sweep, own_boot=False),
        dict(sweep, ranges=spans([0, 1])),
        dict(sweep, subdivision_runs=sweep["subdivision_runs"][:-1]),
        dict(sweep, unique_samples=2002),
    ]:
        with pytest.raises(ValueError):
            check_grid(t, item)
    sweep["subdivision_runs"][1]["steps"] = 400
    with pytest.raises(ValueError):
        check_grid(t, sweep)


def test_bidirectional_low_confidence():
    x = np.eye(3, dtype=bool)
    r = coverage(x, ~x, np.ones_like(x))
    assert r["union"]["p90_px"] == 0 and r["reverse"]["p90_px"] > 0 and r["forward"]["p90_px"] > 0
    rows, alerts, s = scan(
        clock(),
        [dict(frame="1", pts=40, state=1, foot="L", confidence=0)],
        [],
        [],
        POLICY,
        [dict(frame="1", pts=40, p90_distance_px=40)],
    )
    assert len(rows) == 10 and s["missing_feet"] == 5 and s["union_exposures"] == 1
    assert any("leak_p90_px" in a["trigger_ids"] for a in alerts)


def packet():
    q = np.zeros((8, 9, 4))
    q[:, :, 3] = 1
    ns = np.arange(8, dtype=np.int64) * 40000000
    r = np.zeros((8, 6, 4))
    return {
        Q: q,
        RATE: r[:, :, :3].copy(),
        IK + "ns": ns,
        IK + "delta": r,
        IK + "rate": r.copy(),
        "motion_state_ns": ns,
        "pelvis_world_m": np.zeros((8, 3)),
    }


def changed():
    p = packet()
    e = dict(k=np.array([3]), b=np.array([0]), quat=-p[Q][[3], 1:4].copy(), mode="pose")
    e["quat"][0, 0, 0] = 0.03
    z, k, h = splice(p, [e])
    return p, z, k, h


@pytest.mark.parametrize(
    "fault", ["pose", "mid", "speed", "foot", "metadata", "root", "rate", "frozen_curve", "protected"]
)
def test_exact_exterior(fault):
    p, z, k, h = changed()
    assert z[Q][3, 1, 3] > 0
    verify_packet(p, z, k, **TOL)
    protect = []
    if fault == "pose":
        z[Q][5, 1, 0] += 1.0e-13
    if fault == "foot":
        z[Q][3, 2, 0] += 1.0e-13
    if fault == "mid":
        for key in ("ns", "delta", "rate"):
            z[IK + key] = np.insert(z[IK + key], 6, 220000000 if key == "ns" else 0, axis=0)
        z[IK + "delta"][6, 0, 0] = 1.0e-3
    if fault == "speed":
        z[RATE][2, 0, 0] += 1.0e-5
    if fault == "metadata":
        z["spoof"] = np.array(1)
    if fault == "root":
        z["pelvis_world_m"] = z["pelvis_world_m"] + 1.0e-14
    if fault == "rate":
        z[IK + "rate"][6, 0, 0] = 2.0e-3
    if fault == "frozen_curve":
        z[IK + "rate"][3, 1, 0] = 2.0e-3
    if fault == "protected":
        protect = [3]
    with pytest.raises(ValueError):
        verify_packet(p, z, k, protected=protect, **TOL)


def test_no_wrap():
    p = packet()
    for i, opposite in [(0, -1), (-1, 0), (2, -1)]:
        q = p[Q].copy()
        q[i, 1, 0] = 0.1
        _, h = bound_rates(p[Q], q, p["motion_state_ns"] / 1e9, np.zeros((8, 9, 3)))
        assert not h[opposite].any()
        if i == 2:
            assert h[0, 1]


def test_subdivision_and_derivative():
    t = np.array([0, 1000000000], dtype=np.int64)
    x = np.array([0, 500000000, 1000000000])
    curve = lambda v: np.array(v, dtype=float)[:, None, None]
    a = (t, curve([0, 1]), curve([0, 3]))
    b = (x, curve([0, 0.125, 1]), curve([0, 0.75, 3]))
    assert curve_difference(t, a, b, **TOL)["only_refined"] == {0}
    b[2][1] += 0.01
    assert curve_difference(t, a, b, **TOL)["changed"] == {0}


@pytest.mark.parametrize(
    "bad",
    [
        dict(soft_max_mm=14),
        dict(hard_hits=1),
        dict(shoe_min_mm=-9),
        dict(exposure_tie=True),
        dict(protected_regressions=1),
    ],
)
def test_physical_veto(bad):
    row = dict(
        soft_max_mm=0, hard_hits=0, shoe_min_mm=0, paired_gain=100, uncertainty=1, protected_regressions=0
    )
    p = dict(floor_mm=-2, soft_mm=12, min_gain=1)
    assert compare(row, p)["verdict"] == "retain"
    assert compare({**row, **bad}, p)["verdict"] == "reject"


def test_wrong_hash(tmp_path):
    (tmp_path / "controls.npz").write_bytes(b"test")
    with pytest.raises(ValueError, match="asset hash"):
        check_tables([envelope("Observation", examples()["Observation"], "o")], dict(data=tmp_path))


def test_rank_pair_views():
    rows = [
        dict(pts=n, pairs=[["a", "b"]], direction=x, selection_score=10 - n)
        for n, x in enumerate(["front", "front", "side"])
    ]
    assert [x["pts"] for x in rank_pair_views(rows)] == [0, 2, 1]


def test_accounting():
    with pytest.raises(ValueError):
        audit_ledger(
            dict(baseline=1, generated=4, infeasible=0, duplicates=0, pre_score_failures=0, scored=3)
        )


def test_disk_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("RINKSPACE_DISK_BLOCK_GIB", "999999999")
    with pytest.raises(OSError):
        Writer(tmp_path, {})
    assert not list(tmp_path.iterdir())


def test_pure_interval_and_seams():
    from calibration.program_tracking.body_tracking.local_refinement_splice import interval_columns

    p = packet()
    x = np.array([40000000, 60000000, 80000000], dtype=np.int64)
    d = np.zeros((3, 1, 4))
    d[1, 0, 1] = 0.1
    r = dict(mode="interval_only", ns=x, cols=np.array([0]), delta=d, rate=np.zeros_like(d))
    z, k, h = splice(p, [r])
    assert not k.any() and not h.any()
    proof = verify_packet(p, z, k, extra_intervals=interval_columns(p, r), **TOL)
    assert proof["affected_intervals"] == spans([1]) and not proof["pose_states"]
    with pytest.raises(ValueError):
        verify_packet(p, z, k, **TOL)
    with pytest.raises(ValueError):
        splice(p, [r, r])
    r["rate"][0, 0, 0] = 0.1
    with pytest.raises(ValueError, match="seam"):
        splice(p, [r])


def test_independent_observations_at_same_frame():
    rows = clock()
    second = dict(
        rows[1],
        primary=False,
        layer_id="cross",
        stamp=dict(rows[1]["stamp"], shot_id="s2", row_id="mirror", exposure_id="alt"),
    )
    rows.insert(2, second)
    feet = [dict(frame="1", foot="L", pts="40", state="1", shot=shot, contact=0) for shot in ("s", "s2")]
    rows_out, _, summary = scan(rows, feet, [], [], POLICY)
    assert summary["feet"] == 8 and summary["missing_feet"] == 6
    assert rows_out[2]["contact"]["hint"] == 0
    feet[0].pop("shot")
    with pytest.raises(ValueError, match="ambiguous"):
        scan(rows, feet, [], [], POLICY)


def test_integer_transport_and_catalog():
    from rinkspace.local_refinement.contracts import int64

    assert int64("9007199254740993") == 9007199254740993
    with pytest.raises(ValueError):
        int64(str(1 << 63))
    bundle = [envelope("Binding", examples()["Binding"], "b")]
    bundle += [envelope("Clock", r, str(i), ["b"]) for i, r in enumerate(clock())]
    assert check_tables(bundle) == 4
    with pytest.raises(ValueError):
        check_tables(bundle + [bundle[0]])
    with pytest.raises(ValueError):
        check_tables([envelope("Probe", examples()["Probe"], "p", ["unknown"])])


def test_exposure_tie_and_action_veto():
    p = dict(floor_mm=-2, soft_mm=12, min_gain=1)
    row = dict(
        soft_max_mm=0, hard_hits=0, shoe_min_mm=0, paired_gain=100, uncertainty=1, protected_regressions=0
    )
    assert compare(dict(row, action_guards=[dict(verdict="regressed")]), p)["verdict"] == "reject"
    assert (
        compare(dict(row, exposure_tie=True, physical_counterexample_ids=["w"]), p)["verdict"] == "unresolved"
    )
    for failure in ("own_boot_hit", "same_side_failure", "seam_failure", "shoe_shell_hit"):
        assert compare(dict(row, **{failure: True}), p)["verdict"] == "reject"
    with pytest.raises(ValueError):
        compare(dict(row, uncertainty=-0.1), p)


def test_publication_and_resume(tmp_path, monkeypatch):
    from rinkspace.io import sha256
    from rinkspace.local_refinement import workflow
    from rinkspace.cli import main

    root = tmp_path / "out"
    root.mkdir()
    parent = tmp_path / "binding.json"
    parent.write_bytes(b"{}")
    binding = dict(
        parent=str(parent),
        parent_sha256=sha256(parent),
        inputs={str(parent): sha256(parent)},
        conflicts=[],
        warnings=[],
        replay_allowed=True,
    )
    monkeypatch.setattr(workflow, "inspect_binding", lambda *_: (binding, clock()))
    inspect = ["local-refine", "inspect", "--binding", str(parent), "--read-only"]
    assert main(inspect) == 0 and not list(root.iterdir())
    assert main(inspect + ["--out", str(root / "absent")]) == 3 and not list(root.iterdir())
    inspect.extend(["--out", str(root)])
    assert main(inspect) == 0 and main(inspect + ["--resume"]) == 0
    path = root / "run.json"
    before = path.read_bytes()
    parent.write_bytes(b"[]")
    assert main(inspect + ["--resume"]) == 2 and path.read_bytes() == before
    parent.write_bytes(b"{}")
    manifest = open_run(path)
    manifest["prior_hash"] = sha256(path)
    writer = Writer(root, {})
    writer.put("Extra", [])

    def stop(*args):
        raise OSError("interrupted")

    monkeypatch.setattr("rinkspace.local_refinement.ledger.os.replace", stop)
    with pytest.raises(OSError):
        writer.publish(manifest, "plan", "plan", 0, {}, DG, [])
    assert path.read_bytes() == before and open_run(path)["stages"].keys() == {"inspect"}
    next(root.glob("Clock-*.jsonl")).write_bytes(b"bad")
    assert main(inspect + ["--resume"]) == 2


def test_quota_and_exit(tmp_path):
    from rinkspace.cli import main

    with pytest.raises(OSError):
        Writer(tmp_path, dict(planned_peak_bytes=2, task_quota_bytes=1))
    assert main(["local-refine", "inspect", "--binding", str(tmp_path / "absent"), "--read-only"]) == 3
    assert not list(tmp_path.iterdir())


def test_exposure_tie_decision():
    objects = examples()
    base = objects["Candidate"]
    rival = dict(base, state="eligible", strategy="interval_only", variant="new", delta=ASSET)
    decision = dict(objects["Decision"], outcome="select", selected_id="new", basis="exposure_tie")
    decision["rivals"].append(dict(decision["rivals"][0], candidate_id="new"))
    metric = base["metrics"][0]
    decision["comparison"] = [
        dict(before=metric, after=metric, delta=0, added=0, lost=0, comparison="paired", regression=False)
    ]
    with pytest.raises(ValueError, match="outcome|independent basis"):
        check_tables(
            [
                envelope("Candidate", base, "base"),
                envelope("Candidate", rival, "new"),
                envelope("Decision", decision, "d"),
            ]
        )


def test_quota_exit_and_directory_hygiene(monkeypatch, tmp_path):
    from rinkspace.cli import main
    from rinkspace.io import sha256
    from rinkspace.local_refinement import workflow

    root = tmp_path / "out"
    root.mkdir()
    p = tmp_path / "in.json"
    p.write_text('{"storage":{"task_quota_bytes":1,"planned_peak_bytes":2}}')
    info = dict(parent=str(p), parent_sha256=sha256(p), inputs={str(p): sha256(p)}, warnings=[], conflicts=[])
    monkeypatch.setattr(workflow, "inspect_binding", lambda *_: (info, clock()))
    assert main(["local-refine", "inspect", "--binding", str(p), "--out", str(root), "--read-only"]) == 4
    assert not list(root.iterdir())


def test_same_foot_cannot_hide_behind_union():
    row = dict(frame="1", foot="R", pts=40, state=1, union_gap_px=0, same_foot_px=100)
    _, alerts, stats = scan(clock(), [row], [], [], POLICY)
    assert any("same_foot_px" in entry["trigger_ids"] for entry in alerts)
    assert stats["metric_counts"]["same_foot_px"] == dict(valid=1, missing=5)
    wrong = dict(row, union_gap_px=100, same_foot_px=0)
    with pytest.raises(ValueError):
        scan(clock(), [wrong], [], [], POLICY)


def test_ledger_rounds_and_missing_qualification():
    from rinkspace.local_refinement.contracts import check_ledgers

    item = dict(
        unit="proposal",
        scope_id="window",
        round_ids=["one"],
        baseline=1,
        generated=4,
        infeasible=1,
        duplicates=1,
        pre_score_failures=0,
        scored=3,
        scored_with_flags=1,
        eligible_new=1,
        selected_new=1,
        kept_parent=0,
        deferred=0,
        reject_all=0,
        source_ref=ASSET,
    )
    check_ledgers([item])
    with pytest.raises(ValueError, match="duplicate trial round"):
        check_ledgers([item, item])
    item.pop("eligible_new")
    with pytest.raises(ValueError):
        check_ledgers([item])


def test_qa_gate_refuses_coverage_and_surface_counterexamples():
    from rinkspace.local_refinement.contracts import audit_qa

    obj = examples()
    qa = obj["QA"]
    counts = obj["Binding"]["counts"]
    policy = dict(floor_mm=-1, soft_mm=1)
    qa["coverage"].update(raw_valid=1, fit_valid=0)
    with pytest.raises(ValueError, match="coverage"):
        audit_qa(qa, policy, counts)
    qa["coverage"].update(fit_valid=1)
    qa["scope"] = "local"
    qa["exterior"]["method"] = "endpoint_and_tangent"
    qa["sweeps"][0]["soft_between_mm"] = 20
    with pytest.raises(ValueError, match="surface"):
        audit_qa(qa, policy, counts)
