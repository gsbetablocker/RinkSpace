"""Build deterministic candidate increments, then screen each one against its immutable parent."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import numpy as np
from rinkspace.exposure_camera import ExposureCamera
from .workflow import _file, _control, _records, _asset, _array_digest
from .binding import read
from .contracts import require, validate, envelope, intervals, digest, spans, PENDING, OK
from calibration.program_tracking.body_tracking import local_refinement_candidates as solve
from calibration.program_tracking.body_tracking import local_refinement_physics as physics
from calibration.program_tracking.body_tracking.local_refinement_splice import load_packet, Q
from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion


def get_inputs(run):
    b = run["binding"]
    require(b["replay_allowed"] and b["adapter"] == "layered_exposure", "unresolved clock or recipe")
    f = Path(run["request_file"])
    book = read(f)
    for asset in book["assets"]:
        _control(run, f.parent, asset)
    t = ExposureCamera.load(Path(b["camera"]))
    p = load_packet(b["parent"], b["parent_sha256"])
    score = load_packet(
        _control(run, f.parent, book["score"]),
        keys=["frame", "pts", "motion_ns", "joint", "rotation", "steel_lowest"],
    )
    require(np.array_equal(score["motion_ns"], p["motion_state_ns"]), "FK clock")
    if b.get("lineage"):
        require(book["score"] == b["lineage"]["fk"], "unregistered continuation FK")
    return p, score, t, book


def observation_hash(run):
    return digest([_asset(run, "scan", "Scan")["sha256"], run["inputs"][run["request_file"]]])


def metric(job, value, n, evidence):
    return dict(
        metric_id=job["objective"],
        unit="states" if job["objective"] == "contact" else ("mm" if job["objective"] == "height" else "px"),
        cohort_id="paired." + job["window"],
        side=job["side"],
        stat=(
            "count"
            if job["objective"] == "contact"
            else ("median" if job["objective"] != "height" else "max")
        ),
        value=value,
        n=n,
        missing=int(n == 0),
        evidence_ids=[evidence],
    )


def evaluate(job, packet, camera, policy):
    ids = np.asarray(job["ids"])
    motion = ProgrammeMotion.from_exposures(camera, packet)
    state = motion(motion.times[ids])
    j = state["joints"] * 1000
    r = state["rotations"]
    steel, marks = solve.equipment(packet)
    low = j[:, 7:9, 2] + (steel @ r[:, 7:9, 2, :, None])[:, :, :, 0].min(-1)
    coords = {}
    for side, rec in job["obs"].items():
        b = "LR".index(side)
        coords[b] = solve.project(
            camera.c[rec["rows"]], solve.points(j[:, 4 + b], j[:, 7 + b], r[:, 7 + b], marks[b])
        )
    direct = []
    for item in job["raw"]:
        v = coords[item["side"]][item["i"], 3:]
        dst = np.array(item["target"])
        direct.append(float(min(np.linalg.norm(v - y, axis=1).mean() for y in [dst, dst[::-1]])))
    contacts = job.get("contact", [])
    conflicts = set()
    if contacts:
        ck = np.array(sorted({v["state"] for v in contacts}))
        st = motion(motion.times[ck])
        levels = st["joints"][:, 7:9, 2] * 1000 + (steel @ st["rotations"][:, 7:9, 2, :, None])[
            :, :, :, 0
        ].min(-1)
        conflicts = {
            v["state"]
            for v in contacts
            if v["hint"] >= 0
            and (levels[ck.searchsorted(v["state"]), "LR".index(v["side"])] <= policy["contact_mm"])
            != bool(v["hint"])
        }
    kind = job["objective"]
    evidence = direct
    if kind == "shoe":
        b = "LR".index(job["side"])
        pts = np.array(job["obs"][job["side"]]["target"], float)[:, 2]
        valid = np.isfinite(pts).all(1)
        evidence = np.linalg.norm(coords[b][valid, 2] - pts[valid], axis=1).tolist()
    if kind == "height":
        b = "LR".index(job["side"])
        x = np.linspace(ids[0], ids[-1], 1 + (len(ids) - 1) * policy["screen_steps"])
        pose = motion(np.interp(x, ids, motion.times[ids]))
        track = pose["joints"][:, 7 + b, 2] * 1000 + (pose["rotations"][:, 7 + b, 2] @ steel[b].T).min(-1)
        bracket = low[:, b]
        excursions = []
        for i, row in enumerate(track[:-1].reshape(len(ids) - 1, -1)):
            a, z = sorted(bracket[i : i + 2])
            excursions.append(float(max(a - row.min(), row.max() - z, 0)))
        evidence = excursions
    if kind == "contact":
        known = sorted({v["state"] for v in contacts if v["hint"] >= 0})
        evidence = [int(i in conflicts) for i in known]
        score = float(sum(evidence)) if known else None
    else:
        score = float((max if kind == "height" else np.median)(evidence)) if evidence else None
    return dict(
        score=score,
        n=len(evidence),
        direct=direct,
        conflicts=sorted(map(int, conflicts)),
        paired=evidence,
        low_mm=low.tolist(),
    )


def dynamics(camera, packet, ids, side, policy):
    """Measure unsupported duration and shoe attitude steps on the same time base."""
    motion = ProgrammeMotion.from_exposures(camera, packet)
    steel, _ = solve.equipment(packet)
    time = motion.times[ids]
    count = policy["screen_steps"]
    mid = (time[:-1, None] + np.diff(time)[:, None] * (np.arange(count) + 0.5) / count).ravel()
    pose = motion(mid)
    heights = pose["joints"][:, 7:9, 2] * 1000 + (steel @ pose["rotations"][:, 7:9, 2, :, None])[
        :, :, :, 0
    ].min(-1)
    unsupported = (heights.min(1) > policy["contact_mm"]).reshape(-1, count)
    air = unsupported.mean(1) * np.diff(time) * 1000
    rots = motion(time)["rotations"][:, 7 + "LR".index(side)]
    angles = np.rad2deg(np.arccos(np.clip(((rots[:-1] * rots[1:]).sum((1, 2)) - 1) * 0.5, -1, 1)))
    return dict(air_ms=air.tolist(), turn_deg=angles.tolist())


def dynamic_failures(old, new, budget):
    require(set(budget) == set(old) == set(new) == {"air_ms", "turn_deg"}, "motion budgets")
    failed = []
    for k, limit in budget.items():
        a, b = np.asarray(old[k]), np.asarray(new[k])
        require(
            a.shape == b.shape
            and np.isfinite(a).all()
            and np.isfinite(b).all()
            and np.isfinite(limit)
            and limit >= 0,
            "invalid dynamic comparison",
        )
        if k == "air_ms":
            if b.sum() > a.sum() + limit or (b > a + limit).any():
                failed.append("unsupported")
        elif b.max() > a.max() + limit:
            failed.append("angular_step")
    return failed


def coupling_trigger(pool, variant):
    """A projection miss or a numerical failure alone is insufficient."""
    name = variant["locked"]
    locked = next((x for x in pool if x["id"] == name), None)
    require(locked and locked["mode"] == "contact_transfer", "missing locked control")
    physical = set(locked["failures"]) & {
        "rigid",
        "ice",
        "exposure",
        "midpoint",
        "stance",
        "unsupported",
        "angular_step",
    }
    if locked["state"] == "infeasible" and locked.get("failure_reason", "").startswith("unreachable "):
        return locked["failure_reason"]
    if physical:
        return ", ".join(sorted(physical))
    return None


def generate(parent, score, camera, job, variant, policy):
    mode = job["mode"]
    settings = variant["profile"]
    ids = np.array(job["ids"])
    stats = dict(iterations=0, tolerance=0.0, termination="analytic")
    if mode == "association_only":
        changes = solve.association_only(
            job["detections"], [settings["assignments"]], settings["min_axis_px"]
        )
        return dict(association=np.asarray(digest(changes))), dict(stats, changes=changes)
    if mode == "free_leg":
        return solve.free_leg(
            parent,
            score,
            camera,
            ids,
            "LR".index(job["side"]),
            job["obs"][job["side"]],
            settings,
            job["solver"],
        )
    if mode == "contact_transfer":
        side = variant.get("side", job["side"])
        require(
            job["side"] in (side, "both")
            and all(side in ("both", entry["foot"]) for entry in variant.get("rolling", [])),
            "rolling outside the requested side",
        )
        seed, extra = None, {}
        if "swivel_degrees" in variant:
            cfg = dict(policy["proximal_limits"], degrees=variant["swivel_degrees"])
            require("separate" not in settings, "unlocked stance")
            seed, extra = solve.proximal_seed(parent, score, ids, side, cfg)
        delta, stats = solve.contact_transfer(
            parent, score, camera, ids, job["obs"], settings, job["solver"], seed=seed, side_mask=side
        )
        delta.update(extra)
        delta["support"] = (delta["height"] <= policy["support_mm"]).astype(parent["fitted_support"].dtype)
        return delta, stats
    if mode == "interval_only":
        return (
            solve.interval_only(parent, camera, ids[0], ids[-1], "LR".index(job["side"]), settings),
            stats,
        )
    require(mode in ("upper_chain", "coupled"), "unsupported proposal")
    require(mode == "coupled" or "pelvis_degrees" not in settings, "undeclared pelvis coupling")
    return solve.upper_chain(parent, score, ids, "LR".index(job["side"]), settings), stats


def association_measurement(job, changes):
    """Only source-to-source distances at a fixed set of independently labelled points."""
    checks = job.get("identity_checks", [])
    active = {(r["side"], r["material"]): r for r in changes["active"]}
    distances = []
    for check in checks:
        require(
            check["source_ids"] and check["basis"] in ("image", "manual", "adjacent_image"),
            "identity source",
        )
        row = active.get((check["side"], check["material"]))
        if row is None:
            return dict(score=None, n=0)
        center = np.asarray(row["uv"], float).mean(0)
        distances.append(float(np.linalg.norm(center - check["uv"])))
    require(np.isfinite(distances).all(), "nonfinite association")
    return dict(
        score=float(np.median(distances)) if distances else None,
        n=len(distances),
        paired=distances,
        conflicts=[],
        active=changes,
    )


def upper_measurement(job, target, camera):
    readings = job.get("arm_observations", [])
    if not readings:
        return dict(score=None, n=0)
    rows = np.array([r["row"] for r in readings])
    states = np.array([job["ids"][r["i"]] for r in readings])
    joints = np.array([r["joint"] for r in readings])
    xy = np.array([r["uv"] for r in readings])
    require(
        xy.shape == (len(rows), 2)
        and np.isfinite(xy).all()
        and all(r["basis"] in ("manual", "image") and r["source_ids"] for r in readings),
        "arm source",
    )
    side = "LR".index(job["side"])
    legal = {v + side for v in (13, 16, 18, 20)} | set(range(25 + 15 * side, 40 + 15 * side))
    require(
        set(joints) <= legal
        and np.array_equal(camera.motion_axis().row_to_state[rows], states)
        and np.array_equal(camera.pts[rows], [r["pts"] for r in readings]),
        "arm identity",
    )
    motion = ProgrammeMotion.from_exposures(camera, target)
    xyz = motion(motion.times[states])["joints"][np.arange(len(states)), joints]
    uv = solve.project(camera.c[rows], xyz[:, None] * 1000)[:, 0]
    distances = np.linalg.norm(xy - uv, axis=1)
    require(np.isfinite(distances).all(), "arm projection")
    return dict(score=float(np.median(distances)), n=len(rows), paired=distances.tolist(), conflicts=[])


def checked(job, window, score, t):
    require(window["readiness"] == "propose" and job["mode"] in window["strategies"], "unauthorized strategy")
    ids = np.array(job["ids"])
    require(
        ids.dtype.kind in "iu"
        and len(ids) >= 2
        and ids[0] >= 0
        and ids[-1] < len(score["frame"])
        and np.all(np.diff(ids) == 1),
        "discontinuous state window",
    )
    require(np.array_equal(score["frame"][ids], job["frames"]), "foreign frame")
    for obs in job["obs"].values():
        rows = obs["rows"]
        require(
            np.array_equal(t.frame[rows], score["frame"][ids])
            and np.array_equal(t.pts[rows], score["pts"][ids]),
            "observation stamp mismatch",
        )
    for r in job["raw"]:
        require(0 <= r["i"] < len(ids) and r["side"] in (0, 1), "raw index")
        i = ids[r["i"]]
        require(r["frame"] == score["frame"][i] and r["pts"] == score["pts"][i], "foreign evidence")
    return ids


def check_delta(window, job, chunk, proof):
    allowed = window["variable_masks"]
    budget = intervals(window["changed_interval_budget"])
    require(intervals(proof["affected_intervals"]) <= budget, "outside interval budget")
    require(
        set(proof["compensation_states"])
        <= set(window["derivative_halo"]) | {k for m in allowed for k in intervals(m["states"])},
        "undeclared derivative halo",
    )
    if "prox_k" in chunk:
        require("coupled" in window["strategies"] and chunk["mode"] == "coupled", "undeclared coupling")
        for chain in ("pelvis", "spine", "leg.both"):
            require(
                chain not in window["frozen_chain_ids"]
                and any(
                    chain in m["chain_ids"] and set(chunk["prox_k"]) <= intervals(m["states"])
                    for m in allowed
                ),
                "undeclared proximal chain",
            )
        require(not set(window["frozen_chain_ids"]) & {"leg.L", "leg.R"}, "frozen support joint")
    mode = job["mode"]
    if mode == "interval_only":
        require(not proof["pose_states"], "interval pose drift")
        sides = {"LR"[int(col) % 2] for col in chunk["cols"]}
        require(sides <= {job["side"]}, "interval side")
    else:
        for i, k in enumerate(chunk["k"]):
            if mode in ("upper_chain", "coupled"):
                chains = ["arm." + job["side"]]
                if 0 in chunk["joints"]:
                    chains.append("pelvis")
                if max(chunk["joints"]) >= 25:
                    chains.append("fingers." + job["side"])
            else:
                chains = ["leg." + "LR"[int(chunk["b"][i])]]
            for chain in chains:
                both = chain.split(".")[0] + ".both"
                require(
                    not {chain, both} & set(window["frozen_chain_ids"])
                    and any(
                        int(k) in intervals(m["states"]) and {chain, both} & set(m["chain_ids"])
                        for m in allowed
                    ),
                    "frozen or undeclared joint",
                )


def chunk_for(root, item):
    asset = item["delta"]
    values = load_packet(root / asset["path"], asset["sha256"])
    return dict(values, mode=item["mode"], rolling=item["rolling"], subdivisions=item["subdivisions"])


def build(p, t, s, chunks, book, policy, protected):
    return solve.assemble(
        p,
        t,
        s,
        chunks,
        book["settings"],
        protected=protected,
        value_tol=policy["curve_value_tol"],
        rate_tol=policy["curve_rate_tol"],
    )


def ledger(scope, rows, asset, round_id, selected=None, unit="proposal"):
    fail = sum(r["state"] in ("fit_failed", "infeasible") for r in rows)
    return dict(
        scope_id=scope,
        unit=unit,
        round_ids=[round_id],
        baseline=1,
        generated=len(rows) - 1,
        infeasible=sum(r["state"] == "infeasible" for r in rows),
        duplicates=0,
        pre_score_failures=sum(r["state"] == "fit_failed" for r in rows),
        scored=len(rows) - fail,
        scored_with_flags=sum(r["state"] == "rejected" for r in rows),
        eligible_new=sum(r["state"] == "eligible" for r in rows),
        selected_new=int(bool(selected)),
        kept_parent=int(selected is False),
        deferred=int(selected is None),
        reject_all=0,
        source_ref=asset,
    )


def execute(args, run, writer, clock):
    import psutil

    require("plan" in run["stages"], "plan required")
    run["request_file"] = str(args.requests.resolve())
    policy = run["policy"]
    require(1 <= args.workers <= policy["workers"], "worker limit")
    from calibration.program_tracking.body_tracking.exposure_body_review import SMPLX_MODEL
    from os import getenv

    _file(run, Path(SMPLX_MODEL))
    if getenv("RINKSPACE_BODY_SURFACE_LIBRARY"):
        _file(run, Path(getenv("RINKSPACE_BODY_SURFACE_LIBRARY")))
    for module in (solve, physics):
        _file(run, Path(module.__file__))
    for stem in (
        "exposure_programme_refinement",
        "programme_clearance",
        "programme_world_contacts",
        "exposure_body_review",
        "programme_world_surface_review",
        "exposure_body_fit",
        "exposure_action_trial",
        "programme_grasp",
        "exposure_arm_roll",
        "exposure_arm_brace",
        "exposure_action_refiner",
    ):
        _file(run, Path(solve.__file__).with_name(stem + ".py"))
    p, s, t, book = get_inputs(run)
    windows = {w["case_id"]: w for w in _records(run, "plan", "Window")}
    protected = sorted(
        {
            k
            for w in windows.values()
            if w["readiness"] == "protect"
            for k in range(w["review_first"]["state_id"], w["review_last"]["state_id"] + 1)
        }
    )
    run["protected_states"] = protected
    parent = run["binding"]["parent_sha256"]
    jobs = {j["window"]: j for j in book["jobs"]}
    require(jobs and len(jobs) == len(book["jobs"]), "duplicate problem")
    with np.load(SMPLX_MODEL, allow_pickle=False) as body:
        max_count = max(len(job["ids"]) + 4 for job in jobs.values())
        writer.check(4 * max_count * len(body["v_template"]) * 3 * 4 + 4 * 4096)
    tasks = []
    for key, job in jobs.items():
        checked(job, windows[key], s, t)
        if job["mode"] == "association_only":
            require(
                job["variants"] and len({v["profile"]["min_axis_px"] for v in job["variants"]}) == 1,
                "association scales",
            )
        for option in job["variants"]:
            if "swivel_degrees" in option:
                require(
                    job["mode"] == "contact_transfer" and "coupled" in windows[key]["strategies"],
                    "undeclared swivel",
                )
                locked = next((x for x in job["variants"] if key + "." + x["name"] == option["locked"]), None)
                require(
                    locked
                    and "swivel_degrees" not in locked
                    and all(
                        option.get(k) == locked.get(k) for k in ("profile", "rolling", "subdivisions", "side")
                    )
                    and option.get("after") == [option["locked"]],
                    "unmatched control",
                )
            tasks.append(
                dict(id=key + "." + option["name"], window=key, option=option, after=option.get("after", []))
            )

    def fit(task, deps, *, activated=False):
        if "swivel_degrees" in task["option"] and not activated:
            return dict(deferred=True, cost=0.0)
        start = perf_counter()
        try:
            require(all("error" not in d for d in deps.values()), "failed prerequisite")
            delta, trace = generate(p, s, t, jobs[task["window"]], task["option"], policy)
            require(
                all(np.isfinite(a).all() for a in delta.values() if a.dtype.kind in "fc"),
                "invalid increment",
            )
            return dict(delta=delta, trace=trace, cost=perf_counter() - start)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            return dict(error=str(e), cost=perf_counter() - start)

    require(not set(j["id"] for j in tasks) & {k + ".parent" for k in jobs}, "reserved variant name")
    solved = solve.schedule(tasks, fit, args.workers)
    answers = {task["id"]: result for task, result in zip(tasks, solved, strict=True)}
    if args.workers > 1 and book.get("crosscheck_serial"):
        serial = solve.schedule(tasks, fit, 1)
        for a, b in zip(serial, solved, strict=True):
            require(
                a.get("error") == b.get("error")
                and _array_digest(a.get("delta", {})) == _array_digest(b.get("delta", {})),
                "concurrency changed solution",
            )
    groups, records, ledgers = {}, [], []
    for key, job in jobs.items():
        window = windows[key]
        pool = []
        for option in [None, *job["variants"]]:
            name = key + "." + ("parent" if option is None else option["name"])
            base = option is None
            output = {} if base else answers[name]
            mode = "parent" if base else job["mode"]
            params = option or {}
            trigger = None
            if output.get("deferred"):
                mode = "coupled"
                trigger = coupling_trigger(pool, params)
                if trigger:
                    output = fit(dict(window=key, option=params), {}, activated=True)
                else:
                    output = dict(cost=0.0, trace=dict(termination="not_triggered"))

            recipe = writer.put(
                "Recipe",
                dict(
                    window=key,
                    mode=mode,
                    settings=params,
                    dependencies=window["dependencies"],
                    request_sha256=run["inputs"][run["request_file"]],
                    solver=job.get("solver"),
                    parent_sha256=parent,
                ),
            )
            stats = output.get("trace", {})
            item = dict(
                id=name,
                window=key,
                mode=mode,
                parent=base,
                parent_sha256=parent,
                observations_sha256=observation_hash(run),
                state="baseline" if base else "inconclusive",
                failures=[],
                footprint=[],
                delta=None,
                rolling=params.get("rolling", []),
                subdivisions=params.get("subdivisions"),
                stats=stats,
            )
            if "swivel_degrees" in params:
                item["activation"] = dict(locked=params["locked"], physical_witness=trigger)
            payload = output.get("delta")
            allocated = 0
            if payload is not None:
                item["delta"] = writer.put("Increment", payload, ".npz")
                allocated = sum(x.nbytes for x in payload.values())
            failure = output.get("error")
            started = perf_counter()
            if not failure and ("swivel_degrees" not in params or trigger):
                try:
                    target = p
                    if not base and mode != "association_only":
                        chunk = dict(
                            payload, mode=mode, rolling=item["rolling"], subdivisions=item["subdivisions"]
                        )
                        target, proof, _ = build(p, t, s, [chunk], book, policy, protected)
                        check_delta(window, job, chunk, proof)
                        item["footprint"] = sorted(intervals(proof["affected_intervals"]))
                        require(item["footprint"], "no motion update")
                        item["audit"] = {
                            k: proof[k] for k in ("pose_states", "compensation_states", "affected_intervals")
                        }
                    if job["mode"] == "association_only":
                        origin = (
                            solve.association_only(
                                job["detections"],
                                [job.get("baseline", [])],
                                job.get("min_axis_px", job["variants"][0]["profile"]["min_axis_px"]),
                            )[0]
                            if base
                            else stats["changes"][0]
                        )
                        item["measurement"] = association_measurement(job, origin)
                        if not base and item["measurement"]["n"] and pool[0]["measurement"]["n"]:
                            item["state"] = "eligible"
                    elif job["mode"] in ("upper_chain", "coupled"):
                        item["measurement"] = upper_measurement(job, target, t)
                    else:
                        item["measurement"] = evaluate(job, target, t, policy)
                    if not base and mode != "association_only":
                        domain = sorted(set(range(job["ids"][0], job["ids"][-1])) | set(item["footprint"]))
                        item["screen"] = physics.screening(
                            t, target, domain, policy, writer.root, _array_digest(target), policy["device"]
                        )
                        item["failures"] = item["screen"]["failures"].copy()
                        if job["mode"] == "contact_transfer" and job.get("contact"):
                            if set(item["measurement"]["conflicts"]) - set(
                                pool[0]["measurement"]["conflicts"]
                            ):
                                item["failures"].append("stance")
                        if "dynamic_budget" in job:
                            require(job["mode"] == "contact_transfer", "contact control required")
                            for limb in "LR":
                                if params.get("side", job["side"]) not in ("both", limb):
                                    continue
                                old, new = [
                                    dynamics(t, x, np.array(job["ids"]), limb, policy) for x in (p, target)
                                ]
                                faults = dynamic_failures(old, new, job["dynamic_budget"])
                                item["screen"].setdefault("dynamics", {})[limb] = dict(
                                    parent=old, trial=new, failures=faults
                                )
                                item["failures"].extend(k for k in faults if k not in item["failures"])
                        if "swivel_degrees" in params:
                            audit = solve.proximal_audit(
                                t, p, target, np.array(job["ids"]), params["side"], policy["proximal_limits"]
                            )
                            item["screen"]["proximal"] = audit
                            if audit["exceeded"]:
                                item["failures"].append("proximal_envelope")
                        elif mode in ("upper_chain", "coupled"):
                            hand = physics.palm_guard(
                                t, p, target, domain, writer.root, job["side"], device=policy["device"]
                            )
                            item["screen"]["hand"] = hand
                            guard = job.get("hand_guard")
                            if not guard or not guard.get("source_ids"):
                                item["failures"].append("unconfirmed_grip")
                            elif any(
                                hand[b][m] > guard[b][m] for b in "LR" for m in ("palm_mm", "fingers_mm")
                            ):
                                item["failures"].append("hand_surface")
                            if "pelvis_degrees" in params.get("profile", {}) and not job.get("contact"):
                                item["failures"].append("unconfirmed_stance")
                        item["state"] = (
                            "rejected"
                            if item["failures"]
                            else ("eligible" if item["measurement"]["n"] else "inconclusive")
                        )
                    del target
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    failure = str(exc)
            if failure:
                item.update(
                    state="infeasible" if "reach" in failure else "fit_failed",
                    failure_reason=failure,
                    failures=["geometry" if "reach" in failure else "generation"],
                )
            evidence = writer.put("CandidateEvidence", item)
            m = item.get("measurement", dict(score=None, n=0))
            record = dict(
                window_id=key,
                parent_sha256=parent,
                strategy=mode,
                variant=name,
                seed_ids=params.get("after", []),
                recipe=recipe,
                delta=item["delta"],
                observations_sha256=item["observations_sha256"],
                protected_sha256=digest([protected, window["frozen_chain_ids"]]),
                solver=dict(
                    implementation="restricted.v1",
                    iterations=stats.get("iterations", 0),
                    termination=stats.get("termination", "baseline" if base else "failed"),
                    tolerance=stats.get("tolerance", 0),
                    seed=book["seed"],
                    device="cpu",
                ),
                stance_hypothesis_ids=[name] if job["mode"] == "contact_transfer" and not base else [],
                metrics=[metric(job, m["score"], m["n"], name)],
                failures=item["failures"],
                witnesses=[evidence],
                state=item["state"],
                time_ms=1000 * (output.get("cost", 0) + perf_counter() - started),
                peak_bytes=max(allocated, getattr(psutil.Process().memory_info(), "peak_wset", 0)),
            )
            records.append(validate(envelope("Candidate", record, name, run=run["id"])))
            pool.append(item)
        groups[key] = pool
        ledgers.append(ledger(key, pool, writer.put("TrialIndex", pool), "propose"))
    writer.put("Candidate", records, ".jsonl")
    writer.put("Trials", groups)
    counts = {k: {r["id"]: r["state"] for r in rows} for k, rows in groups.items()}
    return (
        PENDING,
        dict(groups=counts, serial_checked=bool(args.workers > 1 and book.get("crosscheck_serial"))),
        [],
        ledgers,
    )
