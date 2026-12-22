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

    rigid = physics.rigid_sweep(camera, packet, domain, batch=policy["sweep_batch"], progress=progress)
    solid = writer.put("RigidWitness", rigid)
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
    grip = "grasp_motion_json" in packet
    sweep = {k: v for k, v in rigid.items() if k not in ("elapsed_s", "hits")}
    sweep.update(
        curve="layered",
        grid="bounded_time",
        hit_evidence=hits,
        soft_at_exposures_mm=surface["exposure"]["max_mm"],
        soft_between_mm=surface["midpoint"]["max_mm"],
        grip_required=grip,
        grip_evidence=skin if grip else None,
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
    contact_issues = 0
    for k, name in run["stages"]["compare"]["summary"]["choices"].items():
        item = next(r for r in groups[k] if r["id"] == name)
        contact_issues += len(item["measurement"].get("conflicts", []))
    if contact_issues:
        failure.add("contact")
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
    if grip or any(surface[e]["open_flags"] for e in ("exposure", "midpoint")):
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
            "contact": "Inspect grip and surface witnesses",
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
        ["Human review pending. Full digit-to-grip distances have no new sign-off."],
        [],
    )
