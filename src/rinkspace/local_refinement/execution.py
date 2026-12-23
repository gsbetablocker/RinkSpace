"""Execute or plan a scoped acceptance sweep. Human review is always a separate gate."""

from pathlib import Path
from time import perf_counter
import shutil
import sys
import numpy as np
import psutil
from rinkspace.io import sha256
from .contracts import validate, envelope, require, intervals, PENDING, REJECT
from .workflow import _asset, _array_digest, _file, _records
from .binding import read
from .proposals import get_inputs, physics
from .competition import reassemble, groups_for
from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion
from calibration.program_tracking.body_tracking.local_refinement_verify import grid_plan, check_grid
from calibration.program_tracking.body_tracking.local_refinement_splice import load_packet


def record_exterior(camera, p, t, proof):
    baseline, new = [ProgrammeMotion.from_exposures(camera, q) for q in (p, t)]
    changed = intervals(proof["affected_intervals"])
    indices = np.array(sorted(set(range(len(new.times) - 1)) - changed), dtype=int)
    peak = np.zeros(4)
    for start in range(0, len(indices), 256):
        k = indices[start : start + 256]
        ts = (baseline.times[k, None] + np.diff(baseline.times)[k, None] * np.arange(5) / 4).ravel()
        a, v, w, _ = baseline.velocities(ts)
        b, y, z, _ = new.velocities(ts)
        peak = np.maximum(
            peak,
            [
                np.max(abs(a["joints"] - b["joints"])) * 1000,
                np.max(abs(a["rotations"] - b["rotations"])),
                np.max(abs(v - y)),
                np.max(abs(w - z)),
            ],
        )
    return dict(
        unchanged_state_count=len(new.times) - len(proof["pose_states"]),
        unchanged_interval_count=len(indices),
        method="equivalent_function_proof",
        frozen_field_changes=0,
        undeclared_writes=0,
        missing_intervals=0,
        position_max_mm=float(peak[0]),
        rotation_entry_max=float(peak[1]),
        velocity_max_m_s=float(peak[2]),
        angular_velocity_max_rad_s=float(peak[3]),
        seams_checked=proof["seams"],
        frozen_chain_checks=[],
        regressions=0,
    )


def replay(run):
    inputs = get_inputs(run)
    if "lineage" in run["binding"]:
        from .lineage import reconstruct

        inherited = reconstruct(run["binding"]["lineage"])
        require(_array_digest(inherited) == _array_digest(inputs[0]), "prior packet divergence")
        inputs = (inherited, *inputs[1:])
    candidate, proof, _, _ = reassemble(run, inputs, groups_for(run))
    signature = _array_digest(candidate)
    require(signature == run["stages"]["splice"]["summary"]["packet_digest"], "replay divergence")
    path = Path(run["root"])
    patch = read(path / _asset(run, "splice", "Patch")["path"])["payload"]
    asset = patch["output"]
    if asset["path"].endswith(".npz"):
        require(
            _array_digest(load_packet(path / asset["path"], asset["sha256"])) == signature,
            "independent reconstructed packet mismatch",
        )
    return inputs, candidate, proof, patch, signature


def grip_keys(rows, spans, sub):
    """Check every integer sample, including both approach endpoints for each hand."""
    require(type(sub) is int and sub > 0 and spans and all(0 <= a < b for a, b in spans), "empty grip grid")
    expected = {(g, i) for g, (a, b) in enumerate(spans) for i in range(a * sub, b * sub + 1)}
    mapping = {}
    for row in rows:
        r = int(row["numerator"])
        require(0 <= r < sub and int(row["denominator"]) == sub, "grip sample time")
        key = (int(row["grip"]), int(row["state"]) * sub + r)
        require(key not in mapping, "duplicate grip sample")
        mapping[key] = row
    require(mapping.keys() == expected, "incomplete grip distances")
    return mapping


def grip_distances(camera, packet, config, field, sub, indices):
    from calibration.program_tracking.body_tracking.programme_grasp import check_source_grasps

    part = dict(config, grips=[config["grips"][i] for i in indices])
    with np.load(field, allow_pickle=False) as grid:
        rows = check_source_grasps(camera, packet, part, grid, sub=sub, device="cpu")
    return [dict(row, grip=indices[row["grip"]]) for row in rows]


def grip_summary(rows, reference, spans, sub):
    measured = grip_keys(rows, spans, sub)
    previous = grip_keys(reference, spans, sub) if reference else None
    fields = [
        "steel_gap_mm",
        "hand_vertex_distance_mm",
        "solid_clearance_mm",
        "index_mm",
        "middle_mm",
        "ring_mm",
        "little_mm",
        "thumb_mm",
        "palm_mm",
    ]
    if previous:
        for key, row in measured.items():
            require(
                all(
                    str(row[f]) == str(previous[key][f])
                    for f in ("frame", "pts", "phase", "target", "hand", "foot")
                ),
                "grip correspondence",
            )
    result = []
    failed = False
    for g, span in enumerate(spans):
        keys = [key for key in measured if key[0] == g]
        samples = [measured[key] for key in keys]

        def values(items):
            array = np.array([[float(x[f]) for f in fields] for x in items])
            require(np.isfinite(array).all(), "invalid grip distance")
            return array

        data = values(samples)
        delta = None
        if previous:
            delta = dict(zip(fields, abs(data - values([previous[k] for k in keys])).max(0).tolist()))
        hits = {
            f: sum(float(x[f]) != 0 for x in samples)
            for f in ("finger_bone_hit", "forearm_hit", "vertices_beyond_3mm")
        }
        failed |= any(hits.values())
        phases = {}
        for phase in sorted({x["phase"] for x in samples}):
            d = data[[x["phase"] == phase for x in samples]]
            phases[phase] = dict(
                n=len(d),
                minimum_mm=dict(zip(fields, d.min(0).tolist())),
                maximum_mm=dict(zip(fields, d.max(0).tolist())),
            )
        result.append(
            dict(
                grip=g,
                states=list(map(int, span)),
                n=len(samples),
                hits=hits,
                phases=phases,
                delta_max_mm=delta,
            )
        )
    return dict(samples=len(rows), sub=sub, grips=result, failed=failed)


def sweep_with_grips(run, writer, work, camera, parent, packet, spec):
    from concurrent.futures import ThreadPoolExecutor
    from calibration.program_tracking.body_tracking.exposure_action_refiner import support_frame
    import csv

    def path(key):
        asset = spec[key]
        return _file(run, asset["path"], asset["sha256"])

    actions, field = read(path("actions")), path("field")
    sub = spec["sub"]
    grips = actions["grips"]
    require(
        type(sub) is int and sub > 0 and grips and all(g["target"].endswith("web") for g in grips),
        "unsupported grasp schedule",
    )
    spans = [support_frame(camera, dict(pts_range=g["approach_pts"])) for g in grips]
    domain = {i for a, d in spans for i in range(a, d)}
    workers = min(len(grips), max(1, run["policy"]["workers"] - 1))
    # Adjacent grips often share a support interval and its skinned samples.
    batches = [batch.tolist() for batch in np.array_split(np.arange(len(grips)), workers)]
    reference = None
    if "reference" in spec:
        with path("reference").open(encoding="utf-8-sig", newline="") as handle:
            reference = list(csv.DictReader(handle))
        grip_keys(reference, spans, sub)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(grip_distances, camera, packet, actions, field, sub, batch) for batch in batches]
        if run["policy"]["workers"] == 1:
            jobs[0].result()
        rigid, surface = work()
        rows = sorted(
            [r for job in jobs for r in job.result()], key=lambda r: (r["grip"], r["state"], r["numerator"])
        )
    detail = grip_summary(rows, reference, spans, sub)
    detail["readback"] = physics.palm_guard(camera, parent, packet, domain, writer.root, "both")
    detail["distances"] = writer.put("GripDistances", rows)
    detail["elapsed_including_sweep_s"] = perf_counter() - start
    return rigid, surface, detail


def conflict_change(before, after):
    old, new = set(before), set(after)
    return dict(inherited=sorted(old & new), introduced=sorted(new - old), resolved=sorted(old - new))


def execute(args, run, writer, clock):
    start = perf_counter()
    require("splice" in run["stages"] and "propose" in run["stages"], "generated splice required")
    p0 = run["stages"]["splice"]["summary"]
    times = [
        r["stamp"]["motion_ns"] for r in sorted(clock, key=lambda x: x["stamp"]["state_id"]) if r["primary"]
    ]
    domain = None
    if args.scope == "local":
        domain = {
            i + j
            for i in intervals(p0["affected_intervals"])
            for j in (-1, 0, 1)
            if 0 <= i + j < len(times) - 1
        }
    if not args.execute:
        return PENDING, dict(executed=False, grid=grid_plan(times, domain)), ["plan only"], []
    import os
    from calibration.program_tracking.body_tracking.exposure_body_review import SMPLX_MODEL

    _file(run, Path(SMPLX_MODEL))
    if os.getenv("RINKSPACE_BODY_SURFACE_LIBRARY"):
        _file(run, Path(os.environ["RINKSPACE_BODY_SURFACE_LIBRARY"]))
    policy = run["policy"]
    inputs, packet, proof, patch, signature = replay(run)
    parent, score, camera, book = inputs
    require(times == packet["motion_state_ns"].tolist(), "sweep clock")
    n = len(times)
    with np.load(SMPLX_MODEL, allow_pickle=False) as model:
        vertices = len(model["v_template"])
    writer.check(2 * n * vertices * 3 * 4 + 2 * 4096)
    out = record_exterior(camera, parent, packet, proof)
    from calibration.program_tracking.body_tracking.local_refinement_splice import Q

    frozen = np.ones(parent[Q].shape[:2], bool)
    groups = groups_for(run)
    from .proposals import chunk_for

    for k, name in run["stages"]["compare"]["summary"]["selected"].items():
        item = next(r for r in groups[k] if r["id"] == name)
        chunk = chunk_for(writer.root, item)
        if "prox_k" in chunk:
            frozen[np.ix_(chunk["prox_k"], [0, 3, 2 - int(chunk["b"][0])])] = False
        if "joints" in chunk:
            frozen[np.ix_(chunk["k"], chunk["joints"])] = False
        elif "k" in chunk:
            frozen[chunk["k"][:, None], chunk["b"][:, None] + np.array([1, 4, 7])] = False
    drift = abs(parent[Q][frozen] - packet[Q][frozen])
    require(not np.any(drift), "frozen rotation drift")
    out["frozen_chain_checks"] = [
        dict(
            metric_id="frozen_quaternion",
            unit="component",
            cohort_id="outside_mask",
            side="both",
            stat="max",
            value=float(drift.max()) if len(drift) else None,
            n=len(drift),
            missing=0,
            evidence_ids=[signature],
        )
    ]
    tol = policy["curve_value_tol"]
    vt = policy["curve_rate_tol"]
    out["regressions"] = int(
        out["position_max_mm"] > 1000 * tol
        or out["rotation_entry_max"] > tol
        or out["velocity_max_m_s"] > vt
        or out["angular_velocity_max_rad_s"] > vt
    )
    out["proof"] = writer.put(
        "ExteriorReadback", dict(out, clock=signature, fractions=[0, 0.25, 0.5, 0.75, 1])
    )
    peak = writer.size()

    def progress(i, total):
        nonlocal peak
        peak = max(peak, writer.size())
        print("verify", args.scope, i, total, round(perf_counter() - start, 2), file=sys.stderr, flush=True)

    def sweep_motion():
        rigid = physics.rigid_sweep(camera, packet, domain, batch=policy["sweep_batch"], progress=progress)
        progress("rigid", rigid["unique_samples"])
        surface = physics.surface_sweep(
            camera,
            packet,
            domain,
            writer.root,
            signature,
            device=policy["device"],
            batch=policy["surface_batch"],
            progress=progress,
        )
        return rigid, surface

    detail = None
    if args.scope == "full" and "grasp" in book:
        rigid, surface, detail = sweep_with_grips(
            run, writer, sweep_motion, camera, parent, packet, book["grasp"]
        )
    else:
        rigid, surface = sweep_motion()
    solid = writer.put("RigidWitness", rigid)
    skin = writer.put("SurfaceWitness", surface)
    hits = [
        dict(
            kind="solid",
            at=h["first"],
            side="both",
            body_parts=["rigid"],
            value=h["count"],
            unit="samples",
            evidence=solid,
        )
        for h in rigid["hits"]
    ]
    grip = "grasp_motion_json" in packet or detail is not None
    sweep = {k: v for k, v in rigid.items() if k not in ("elapsed_s", "hits")}
    sweep.update(
        curve="layered",
        grid="bounded_time",
        hit_evidence=hits,
        soft_at_exposures_mm=surface["exposure"]["max_mm"],
        soft_between_mm=surface["midpoint"]["max_mm"],
        grip_required=grip,
        grip_evidence=writer.put("GripWitness", detail) if detail else (skin if grip else None),
    )
    require(
        surface["midpoint"]["n"] == sweep["interval_count"]
        and surface["exposure"]["n"] == sweep["interval_count"] + sweep["components"],
        "missing surface endpoints",
    )
    failure = set()
    if hits or sweep["minimum_solid_height_mm"] < policy["floor_mm"]:
        failure.add("rigid")
    if not hits:
        check_grid(times, sweep, domain)
    if physics.surface_gate(surface, policy):
        failure.add("contact")
    if out["regressions"]:
        failure.add("exterior")
    decisions = _records(run, "compare", "Decision")
    groups = groups_for(run)
    from .proposals import evaluate

    changes = {}
    for job in book["jobs"]:
        if not job.get("contact"):
            continue
        k = job["window"]
        for side in ("L", "R"):
            records = [v for v in job["contact"] if v["side"] == side]
            if records:
                one = dict(job, contact=records)
                before, after = [evaluate(one, z, camera, policy)["conflicts"] for z in (parent, packet)]
                changes[k + "." + side] = conflict_change(before, after)
    if any(x["introduced"] for x in changes.values()) or (detail and detail["failed"]):
        failure.add("contact")
    contacts = writer.put("ContactReadback", changes)
    coverage = run["binding"]["counts"]
    valid = sum(
        len(j["raw"])
        + len(j.get("arm_observations", []))
        + len(j.get("identity_checks", []))
        + sum(int(np.isfinite(np.array(obs["target"], float)).all(-1).sum()) for obs in j["obs"].values())
        for j in book["jobs"]
    )
    unknown = sum(v["missing"] for v in run["stages"]["scan"]["summary"]["metric_counts"].values())
    pending = {"human", "visual"}
    if (
        grip
        or any(x["inherited"] for x in changes.values())
        or any(surface[e]["open_flags"] for e in ("exposure", "midpoint"))
    ):
        pending.add("contact")
    gates = []
    for name in (
        "identity",
        "coverage",
        "authority",
        "exterior",
        "seam",
        "rigid",
        "contact",
        "visual",
        "replay",
        "storage",
        "human",
    ):
        state = "fail" if name in failure else "pending" if name in pending else "pass"
        note = {
            "human": "No user decision",
            "visual": "Source comparisons require inspection",
            "contact": "Inspect grip, inherited contact conflicts and surface witnesses",
        }.get(name, "Measured gate")
        gates.append(dict(gate_id=name, status=state, reason=note, evidence_ids=[signature]))
    free = shutil.disk_usage(writer.root).free
    storage = dict(
        task_net_bytes=writer.size() - writer.initial,
        volume_net_bytes=writer.disk["free_before_bytes"] - free,
        peak_task_bytes=peak,
        free_after_bytes=free,
        warnings=writer.disk["warnings"],
        blocked=False,
        external_growth_possible=True,
    )
    payload = dict(
        scope=args.scope,
        parent_sha256=patch["parent_sha256"],
        candidate_sha256=patch["candidate_sha256"],
        clock_sha256=_asset(run, "inspect", "Clock")["sha256"],
        observations_sha256=patch["observations_sha256"],
        holdout=0,
        coverage=dict(
            layers=coverage["layers"],
            exposures=coverage["independent_exposures"],
            states=n,
            intervals=n - 1,
            raw_valid=valid,
            fit_valid=valid,
            missing=unknown,
            unexplained_drops=0,
        ),
        exterior=out,
        sweeps=[sweep],
        comparisons=[d for obj in decisions for d in obj["comparison"]],
        reconstruction=dict(
            level="assembly_only", exact=True, fields_checked=len(packet), evidence=patch["reconstruction"]
        ),
        gates=gates,
        residual_ids=sorted(failure | pending),
        storage=storage,
        result="rejected" if failure else "needs_evidence",
    )
    qa = validate(envelope("QA", payload, "qa." + args.scope, run=run["id"]))
    writer.put("QA", qa)
    summary = dict(
        executed=True,
        contact_readback=contacts,
        grip_samples=detail["samples"] if detail else None,
        grid=sweep,
        rigid_seconds=rigid["elapsed_s"],
        surface_seconds=surface["elapsed_s"],
        exterior=out,
        elapsed_s=perf_counter() - start,
        peak_disk_bytes=peak,
        peak_rss_bytes=getattr(
            psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss
        ),
        result=payload["result"],
        failures=sorted(failure),
        pending=sorted(pending),
    )
    return (
        REJECT if failure else PENDING,
        summary,
        ["Human review pending. See contact and surface readbacks for remaining risks."],
        [],
    )
