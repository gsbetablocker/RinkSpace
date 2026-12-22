"""Bound comparison and reconstruction of the exact deltas that entered competition."""

from pathlib import Path
import numpy as np
from .contracts import require, envelope, validate, digest, intervals, spans, OK, PENDING
from .workflow import _asset, _records, _array_digest
from .proposals import get_inputs, chunk_for, build, metric, check_delta, ledger, observation_hash
from .binding import read
from calibration.program_tracking.body_tracking.local_refinement_verify import curve_audits
from calibration.program_tracking.body_tracking.local_refinement_candidates import (
    compare_combinations,
    equipment,
    unit,
)
from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion


def groups_for(run):
    return read(Path(run["root"]) / _asset(run, "propose", "Trials")["path"])


def guard_interval(packet, camera, job, policy):
    """Independent physical readback of the actual steel material, with the opposite support."""
    indices = np.array(job["ids"])
    motion = ProgrammeMotion.from_exposures(camera, packet)
    side = "LR".index(job["side"])
    steel = equipment(packet)[0]
    basis = packet["shoe_mount_basis"][side]
    evidence = []
    for i in indices[:-1]:
        n = policy["fine_steps"]
        ts = np.linspace(*motion.times[i : i + 2], 2 * n + 1)
        state = motion(ts)
        pos = state["joints"][:, 7:9] * 1000
        rot = state["rotations"][:, 7:9]
        height = pos[..., 2] + (steel @ rot[:, :, 2, :, None])[..., 0].min(2)
        middle = rot[1::2, side]
        contact = steel[side][(middle[:, 2] @ steel[side].T).argmin(-1)]
        disp = np.diff(pos[::2, side], axis=0) + np.einsum(
            "nij,nj->ni", np.diff(rot[::2, side], axis=0), contact
        )
        transverse = (disp[:, :2] * unit((middle @ basis)[:, :2, 1])).sum(1)
        near = height[1::2, side] <= policy["near_mm"]
        evidence.append(
            dict(
                left=int(i),
                across_mm=float(abs(transverse[near]).sum()),
                duration_ms=float(near.mean() * (ts[-1] - ts[0]) * 1000),
                opposite_high_mm=float(height[:, 1 - side].max()),
                minimum_mm=float(height[:, side].min()),
                endpoints_mm=height[[0, -1], side].tolist(),
            )
        )
    return evidence


def bridge(groups, parent, score, root, policy):
    """Compare the entire pose path between the two outer fixed endpoints."""
    domain = sorted({k for g in groups for r in g for k in r["footprint"]})
    require(domain, "no bridge")
    a, b = domain[0], domain[-1] + 1
    from .proposals import Q

    ctrl = {r["id"]: chunk_for(root, r) for g in groups for r in g if r["delta"] is not None}
    reference = parent[Q][a : b + 1]

    def evaluate(members):
        q = reference.copy()
        touched = set()
        flags = []
        for item in members:
            if item["state"] not in ("baseline", "eligible"):
                flags.append("not_eligible")
            if item["state"] != "eligible" or item["parent"] or item["id"] not in ctrl:
                continue
            row = ctrl[item["id"]]
            if "k" not in row:
                continue
            if "joints" in row:
                joint = row["joints"]
                sel = np.ix_(row["k"] - a, joint)
                v = row["quat"]
                q[sel] = v * np.where((q[sel] * v).sum(-1, keepdims=True) < 0, -1.0, 1.0)
                touched.update(joint)
                continue
            for k, side, v in zip(row["k"], row["b"], row["quat"], strict=True):
                joints = np.array([1, 4, 7]) + int(side)
                touched.update(joints)
                local = q[k - a, joints]
                q[k - a, joints] = v * np.where((local * v).sum(1, keepdims=True) < 0, -1.0, 1.0)
        angle = np.rad2deg(2 * np.arccos(abs((q[1:] * q[:-1]).sum(2)).clip(0, 1)))
        peak = float(angle.max())
        if peak > policy["bridge_limit_deg"]:
            flags.append("bridge_rotation")
        frozen = all(np.array_equal(q[:, j], reference[:, j]) for j in set(range(q.shape[1])) - touched)
        if not frozen:
            flags.append("stance_change")
        if any(r.get("measurement", {}).get("score") is None for r in members):
            return dict(flags=flags, peak_deg=peak, score=None)
        return dict(
            score=sum(r["measurement"]["score"] for r in members),
            flags=flags,
            peak_deg=peak,
            bridge=[a, b],
            frozen=frozen,
        )

    return compare_combinations(groups, evaluate)


def qualified(row, before, policy):
    if row["state"] != "eligible" or row.get("failures"):
        return False
    a, b = before["measurement"], row["measurement"]
    require(b["n"] == a["n"] and b["n"] > 0, "mismatched objective")
    return (
        not set(b["conflicts"]) - set(a["conflicts"])
        and a["score"] - b["score"] >= policy["min_gain"]
        and a["score"] - b["score"] > policy["uncertainty"]
    )


def assess(run, writer, inputs, groups):
    p, s, t, book = inputs
    windows = {w["case_id"]: w for w in _records(run, "plan", "Window")}
    policy = run["policy"]
    guards = read(writer.root / _asset(run, "plan", "ActionGuards")["path"])
    blocked = any(row["verdict"] in ("ambiguous", "regressed") for row in guards)
    jobs = {j["window"]: j for j in book["jobs"]}
    choices = {}
    joint = []
    ledgers = []
    witnesses = {}
    notes = []
    admissible = set()
    for key, rows in groups.items():
        parent = rows[0]
        job = jobs[key]
        valid = [x for x in rows[1:] if qualified(x, parent, policy)]
        if job["mode"] == "interval_only":
            before = guard_interval(p, t, job, policy)
            winners = []
            for row in valid:
                chunk = chunk_for(writer.root, row)
                target, audit, _ = build(p, t, s, [chunk], book, policy, run["protected_states"])
                after = guard_interval(target, t, job, policy)
                require(not audit["pose_states"], "interval moved states")
                physical = any(
                    x["across_mm"] > policy["across_mm"]
                    and min(x["endpoints_mm"]) > policy["near_mm"]
                    and x["opposite_high_mm"] <= policy["contact_mm"]
                    and y["across_mm"] <= policy["across_mm"]
                    and x["endpoints_mm"] == y["endpoints_mm"]
                    for x, y in zip(before, after, strict=True)
                )
                witnesses[row["id"]] = dict(
                    before=before,
                    after=after,
                    physical_counterexample=physical,
                    seams=audit["seams"],
                    pose=audit["pose_states"],
                    affected=audit["affected_intervals"],
                )
                if physical:
                    winners.append(row)
            valid = winners
        best = (
            min(
                valid,
                key=lambda x: (
                    x["measurement"]["score"],
                    (
                        max(x["screen"]["surface"][k]["max_mm"] for k in ("exposure", "midpoint"))
                        if "screen" in x
                        else 0
                    ),
                    x["id"],
                ),
            )
            if valid and not blocked
            else parent
        )
        choices[key] = best["id"]
        if not blocked:
            admissible.update(r["id"] for r in valid)
    used = set()
    for i, members in enumerate(book.get("joint", [])):
        require(len(members) == len(set(members)) and used.isdisjoint(members), "duplicate joint group")
        used.update(members)
        require(len({jobs[k]["objective"] for k in members}) == 1, "incomparable objectives")
        competition = [groups[k] for k in members]
        trials = bridge(competition, p, s, writer.root, policy)
        acceptable = {g[0]["id"] for g in competition}
        acceptable.update(admissible)
        finalists = [
            r
            for r in trials
            if not r["flags"] and r["score"] is not None and set(r["members"]) <= acceptable
        ]
        best = (
            min(finalists, key=lambda x: (x["score"], x["peak_deg"], x["members"]))
            if finalists
            else trials[0]
        )
        choices.update(dict(zip(members, best["members"], strict=True)))
        output = writer.put("CombinationGrid", trials)
        win = dict(
            members=[
                dict(window_id=k, candidate_id=v) for k, v in zip(members, best["members"], strict=True)
            ],
            common_parent_sha256=run["binding"]["parent_sha256"],
            joint_metrics=[metric(jobs[members[0]], best["score"], len(members), "grid")],
            joint_checks=["identity", "seam", "exterior"],
            overlap_policy="disjoint_union",
            compatibility_ref=output,
        )
        from .contracts import check_part

        check_part("Combination", win)
        joint.append(dict(best=best, all_pairs=len(trials), eligible=len(finalists), combination=win))
        ledger_rows = [
            dict(state="baseline" if r is trials[0] else "eligible" if r in finalists else "rejected")
            for r in trials
        ]
        ledgers.append(
            ledger("grid." + str(i), ledger_rows, output, "compare", best is not trials[0], "combination")
        )
    decisions = []
    suggestions = writer.put("PhysicalEvidence", witnesses)
    for key, pool in groups.items():
        job = jobs[key]
        best = next(r for r in pool if r["id"] == choices[key])
        baseline = pool[0]
        members = []
        for row in pool:
            code = row["id"]
            keep = code == best["id"]
            reason = (
                "selected"
                if keep
                else row.get("failure_reason")
                or ", ".join(row["failures"])
                or "margin, guard or joint comparison"
            )
            members.append(
                dict(
                    candidate_id=code,
                    verdict="retain" if keep else "reject" if row["failures"] else "unresolved",
                    reason=reason,
                    failing_gate_ids=row["failures"],
                    evidence_ids=[code],
                )
            )
        selected = not best["parent"]
        d = dict(
            window_id=key,
            parent_id=baseline["id"],
            rivals=members,
            outcome="select" if selected else "keep_parent",
            selected_id=best["id"],
            comparison=[],
            basis="insufficient",
            reason="Preserve the measured parent",
            uncertainties=[],
            reviewer="algorithm",
            review="pending",
            evidence_ids=[best["id"]],
        )
        if selected:
            a, b = [row["measurement"] for row in (baseline, best)]
            difference = dict(
                before=metric(job, a["score"], a["n"], baseline["id"]),
                after=metric(job, b["score"], b["n"], best["id"]),
                delta=b["score"] - a["score"],
                added=0,
                lost=0,
                comparison="paired",
                regression=False,
            )
            d.update(comparison=[difference], reason="Matched objective improved after physical screening")
            anchor = windows[key]["anchor"]
            if job["mode"] == "interval_only":
                d.update(
                    basis="physical_counterexample",
                    reason="Unsupported transverse travel at ice level",
                    action_guards=[
                        dict(
                            feature="interval_shape",
                            at=anchor,
                            baseline_assumption="No secondary support",
                            evidence_ids=[suggestions["sha256"]],
                            verdict="supported_change",
                            reason="Both endpoints and stance held",
                            comparisons=[difference],
                        )
                    ],
                )
            else:
                d.update(
                    basis="source_margin",
                    pair_evidence=[
                        dict(
                            pair=[baseline["id"], best["id"]],
                            at=anchor,
                            side=job["side"],
                            material=job["objective"],
                            origin="direct_image" if job["objective"] == "blade" else "manual_estimate",
                            valid_rows=a["n"],
                            selection_score=None,
                            selector_ref=_asset(run, "propose", "Trials"),
                            review_pick=False,
                            common_set_sha256=digest([job["raw"], job["obs"]]),
                            observed_delta_px=a["score"] - b["score"],
                            sigma_px=policy["uncertainty"],
                            support="favors_second",
                            evidence_ids=[best["id"]],
                            reason=d["reason"],
                        )
                    ],
                )
        elif job["mode"] == "interval_only":
            d["basis"] = "exposure_tie"
        if guards:
            d["action_guards"] = d.get("action_guards", []) + guards
        decisions.append(validate(envelope("Decision", d, "decision." + key, run=run["id"])))
        ledgers.append(ledger(key, pool, _asset(run, "propose", "Trials"), "compare", selected))
    writer.put("Decision", decisions, ".jsonl")
    selected = {k: v for k, v in choices.items() if v != groups[k][0]["id"]}
    if len(selected) < len(groups):
        notes.append("Parent retained where objective, independent evidence or protection was insufficient")
    return (
        PENDING if notes else OK,
        dict(selected=selected, choices=choices, joint=joint, physical=witnesses),
        notes,
        ledgers,
    )


def reassemble(run, inputs, groups):
    p, s, t, book = inputs
    selected = run["stages"]["compare"]["summary"]["selected"]
    windows = {w["case_id"]: w for w in _records(run, "plan", "Window")}
    jobs = {j["window"]: j for j in book["jobs"]}
    masks, chunks = [], []
    footprint = set()
    for key, name in selected.items():
        item = next(r for r in groups[key] if r["id"] == name)
        require(
            item["state"] == "eligible"
            and not item["failures"]
            and item["parent_sha256"] == run["binding"]["parent_sha256"]
            and item["observations_sha256"] == observation_hash(run),
            "unbound candidate",
        )
        require(footprint.isdisjoint(item["footprint"]), "overlapping selection")
        footprint.update(item["footprint"])
        chunk = chunk_for(Path(run["root"]), item)
        if item["mode"] == "association_only":
            require(str(chunk["association"]) == digest(item["stats"]["changes"]), "association evidence")
            continue
        check_delta(windows[key], jobs[key], chunk, item["audit"])
        chunks.append(chunk)
        masks.extend(windows[key]["variable_masks"])
    require(selected, "no non-parent selection")
    packet, proof, remove = build(p, t, s, chunks, book, run["policy"], run["protected_states"])
    require(intervals(proof["affected_intervals"]) == footprint, "unexpected composition domain")
    return packet, proof, remove, masks


def execute(args, run, writer, clock):
    groups = groups_for(run)
    inputs = get_inputs(run)
    if args.stage == "compare":
        return assess(run, writer, inputs, groups)
    target, audit, removed, masks = reassemble(run, inputs, groups)
    selected = run["stages"]["compare"]["summary"]["selected"]
    summary = {k: v for k, v in audit.items() if k not in ("curve", "adjacency", "budget")}
    summary["packet_digest"] = _array_digest(target)
    summary["selected"] = selected
    recipe = writer.put(
        "Reconstruction",
        dict(
            choices=selected, trial_file=_asset(run, "propose", "Trials"), digest=summary["packet_digest"]
        ),
    )
    proof = writer.put("Exterior", summary)
    packet = writer.put("Packet", target, ".npz") if args.write_packet else recipe
    payload = dict(
        parent_sha256=run["binding"]["parent_sha256"],
        candidate_sha256=packet["sha256"],
        observations_sha256=observation_hash(run),
        selection_ids=list(selected.values()),
        application_order=list(selected.values()),
        chain_mask=masks,
        pose_states=spans(audit["pose_states"]),
        affected_intervals=audit["affected_intervals"],
        compensation_states=audit["compensation_states"],
        held_side=None,
        changed_fields=audit["changed_fields"],
        removed_metadata=removed,
        added_metadata=[],
        curve_clock=run["binding"]["packet_axis"],
        interpolation="hermite",
        continuity="C1",
        quaternion_signs_aligned=True,
        merge_strategy="disjoint",
        delta_manifest=recipe,
        reconstruction=recipe,
        output=packet,
        registration_change=False,
    )
    if audit["curve"] is not None:
        policy = writer.put("CurvePolicy", run["policy"])
        payload["curve_audits"] = list(
            curve_audits(audit["curve"], audit["adjacency"], audit["budget"], policy, proof)
        )
    writer.put("Patch", validate(envelope("Patch", payload, "patch", run=run["id"])))
    return OK, summary, [], []
