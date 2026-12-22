"""Wire contracts and invariants shared by CLI stages and offline importers."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from rinkspace.io import sha256

SCHEMA = Path(__file__).with_name("local_refinement_spec.json")
SPEC = json.loads(SCHEMA.read_bytes())
TYPES = SPEC["properties"]["record_type"]["enum"]
OK, PENDING, REJECT, MISSING, RESOURCE = range(5)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def envelope(kind, payload, name, inputs=(), run="local"):
    return dict(
        schema_version=SPEC["properties"]["schema_version"]["const"],
        run_id=run,
        record_type=kind,
        record_id=name,
        input_ids=list(inputs),
        payload=payload,
    )


@lru_cache
def validator():
    from jsonschema import Draft202012Validator

    Draft202012Validator.check_schema(SPEC)
    return Draft202012Validator(SPEC)


def validate(record):
    json.dumps(record, allow_nan=False)
    error = next(validator().iter_errors(record), None)
    if error:
        kind = record.get("record_type") if isinstance(record, dict) else None
        if kind in TYPES and "payload" in record:
            sub = validator().evolve(schema=SPEC["$defs"][kind])
            error = next(sub.iter_errors(record["payload"]), error)
        raise ValueError(f"{kind} {error.json_path}: {error.message[:240]}")
    return record


def intervals(spans):
    out = set()
    for item in spans:
        a, b = item["start"], item["end"]
        require(0 <= a <= b and not any(k in out for k in range(a, b + 1)), "bad or repeated span")
        out.update(range(a, b + 1))
    return out


def spans(indices):
    out = []
    for k in sorted(set(map(int, indices))):
        if out and out[-1]["end"] + 1 == k:
            out[-1]["end"] = k
        else:
            out.append(dict(start=k, end=k))
    return out


def audit_ledger(row):
    total = row["baseline"] + row["generated"]
    require(
        total == sum(row[k] for k in ("infeasible", "duplicates", "pre_score_failures", "scored")),
        "trial balance",
    )
    require(
        row["scored_with_flags"] <= row["scored"]
        and row["selected_new"] <= row["eligible_new"] <= min(row["scored"], row["generated"]),
        "trial eligibility",
    )


def check_curve_audit(a, domain):
    require(a["new_knots"] == a["old_knots"] + a["inserted_knots"] - a["removed_knots"], "curve knot count")
    refined, changed, unknown, grid, pose = [
        intervals(a[k + "_intervals"])
        for k in ("only_refined", "curve_change", "unresolved", "grid_changed", "pose_neighbor")
    ]
    require(
        not (refined & changed or refined & unknown or unknown & changed)
        and refined <= grid
        and grid <= refined | changed | unknown,
        "curve classification",
    )
    require((changed | pose) <= domain and a["status"] != "changed_outside", "curve outside mask")
    require(not unknown and a["status"] == "verified", "unresolved curve")


def stamp_ns(tick, rate, delay):
    return round(Fraction(int(tick) * 10**9 * int(rate[1]), int(rate[0]))) - int(delay) * 10**6


def check_clock(rows, binding):
    axis, primary, identities, observations = {}, {}, set(), set()
    for row in rows:
        s = row["stamp"]
        k = s["state_id"]
        key = (int64(s["pts"]), s["shot_id"], row["layer_id"])
        require(key not in identities, "duplicate layer")
        identities.add(key)
        if not row["is_repeat"]:
            require(s["exposure_id"] not in observations, "duplicate exposure")
            observations.add(s["exposure_id"])
        if row["primary"]:
            require(k not in primary and not row["is_repeat"], "duplicate primary")
            primary[k] = row
        require(binding["adapter"] == row["adapter"], "clock adapter")
        if row["adapter"] == "native_pts":
            expected = round(int64(s["pts"]) * Fraction(*binding["time_base"]) * 10**9)
        else:
            expected = stamp_ns(row["tick"], binding["nominal_rate"], row["delay_ms"])
        require(
            expected == int64(s["motion_ns"]) == axis.setdefault(k, expected), "PTS, tick or delay mismatch"
        )
    require(set(axis) == set(primary) == set(range(len(axis))), "clock coverage")
    require(len(rows) == len({r["stamp"]["row_id"] for r in rows}), "duplicate row")
    for r in rows:
        k = r["stamp"]["state_id"]
        dt = axis[k + 1] - axis[k] if k + 1 in axis else None
        require(
            r["stamp"]["exposure_id"] in observations
            and (dt is None or dt > 0)
            and (int64(r["dt_to_next_ns"]) if r["dt_to_next_ns"] is not None else None) == dt
            and (dt is None) == (r["next_interval"] == "last"),
            "missing interval",
        )
    if "counts" in binding:
        expected = binding["counts"]
        require(
            (expected["layers"], expected["states"], expected["intervals"], expected["independent_exposures"])
            == (len(rows), len(axis), len(axis) - 1, len(observations)),
            "clock counts",
        )
        pts = [int64(r["stamp"]["pts"]) for r in rows]
        require(
            min(pts) == int64(binding["first_pts"]) and max(pts) == int64(binding["last_pts"]), "PTS range"
        )
    return [axis[k] for k in range(len(axis))]


def check_part(kind, value):
    sub = validator().evolve(schema=SPEC["$defs"][kind])
    error = next(sub.iter_errors(value), None)
    if error:
        raise ValueError(f"{kind} {error.json_path}: {error.message[:160]}")


def check_ledgers(rows):
    seen = set()
    for row in rows:
        check_part("TrialLedger", row)
        audit_ledger(row)
        for key in row["round_ids"]:
            triple = (row["scope_id"], row["unit"], key)
            require(triple not in seen, "duplicate trial round")
            seen.add(triple)


def int64(x):
    require(
        type(x) in (str, int) and str(int(x)) == str(x) and -(1 << 63) <= int(x) < (1 << 63),
        "invalid Integer64",
    )
    return int(x)


def audit_qa(body, policy, counts):
    coverage = body["coverage"]
    require(
        coverage["raw_valid"] == coverage["fit_valid"]
        and not body["holdout"]
        and not coverage["unexplained_drops"],
        "QA coverage",
    )
    if body["scope"] == "full":
        for key in ("layers", "states", "intervals", "exposures"):
            require(
                coverage[key] == counts["independent_exposures" if key == "exposures" else key],
                "incomplete QA comparison",
            )
    outside = body["exterior"]
    require(
        outside["method"] != "samples_only"
        and not any(
            outside[k]
            for k in ("frozen_field_changes", "undeclared_writes", "missing_intervals", "regressions")
        ),
        "QA exterior",
    )
    for measurement, budget in (
        ("position_max_mm", "position_epsilon_mm"),
        ("rotation_entry_max", "rotation_entry_epsilon"),
        ("velocity_max_m_s", "velocity_epsilon_m_s"),
        ("angular_velocity_max_rad_s", "angular_velocity_epsilon_rad_s"),
    ):
        require(outside[measurement] <= policy.get(budget, 0), "QA exterior tolerance")
    for sweep in body["sweeps"]:
        require(sweep["minimum_solid_height_mm"] >= policy["floor_mm"], "solid penetration")
        require(
            max(sweep["soft_at_exposures_mm"], sweep["soft_between_mm"]) <= policy["soft_mm"],
            "surface penetration",
        )
        require(not sweep["grip_required"] or sweep["grip_evidence"], "missing grip evidence")
    gates = {g["gate_id"]: g["status"] for g in body["gates"]}
    require(len(gates) == len(body["gates"]) and "fail" not in gates.values(), "QA hard gate")
    require(body["result"] not in ("blocked", "rejected"), "QA failed")
    if body["result"] in ("local_pass", "reviewed_candidate", "pending_review"):
        require(
            body["sweeps"]
            and all(gates.get(k) == "pass" for k in SPEC["$defs"]["GateId"]["enum"] if k != "human"),
            "missing gate evidence",
        )
        if body["result"] == "reviewed_candidate":
            require(gates.get("human") == "pass" and body["scope"] == "full", "review gate")


def _semantics(obj):
    if isinstance(obj, list):
        for value in obj:
            _semantics(value)
    if not isinstance(obj, dict):
        return
    for key in (
        "pts",
        "motion_ns",
        "first_pts",
        "last_pts",
        "dt_to_next_ns",
        "tick",
        "dt_ns",
        "persistence_ns",
    ):
        if key in obj and obj[key] is not None:
            int64(obj[key])
    if "left_state" in obj:
        require(
            obj["right_state"] == obj["left_state"] + 1 and obj["numerator"] <= obj["denominator"],
            "invalid subtime",
        )
    if {"metric_id", "n", "value"} <= obj.keys():
        require((obj["value"] is None) == (obj["n"] == 0), "missing metric")
    if obj.get("comparison") == "paired":
        a, b = obj["before"], obj["after"]
        require(
            all(a[k] == b[k] for k in ("metric_id", "unit", "cohort_id", "side", "stat", "n")),
            "different paired cohort",
        )
    for value in obj.values():
        _semantics(value)


def _window_bounds(w, n):
    a, b = w["review_first"]["state_id"], w["review_last"]["state_id"]
    require(0 <= a <= w["anchor"]["state_id"] <= b < n, "window order")
    context = intervals(w["context_states"])
    budget = intervals(w["changed_interval_budget"])
    require(
        context <= set(range(n)) and budget <= set(range(n - 1)) and set(range(a, b + 1)) <= context,
        "window range",
    )
    require(set(w["derivative_halo"]) <= context, "halo outside context")
    for mask in w["variable_masks"]:
        require(
            w["readiness"] == "propose"
            and intervals(mask["states"]) <= context
            and intervals(mask["intervals"]) <= budget
            and not set(mask["chain_ids"]) & set(w["frozen_chain_ids"]),
            "write permissions",
        )


def _chosen(d, pool):
    choice = d["selected_id"]
    require(
        choice in pool and pool[choice]["state"] == "eligible" and not pool[choice]["failures"],
        "ineligible candidate",
    )
    require(
        not any(v["verdict"] in ("regressed", "ambiguous") for v in d.get("action_guards", [])),
        "action guard",
    )
    require(
        d.get("basis") in ("physical_counterexample", "joint_comparison", "source_margin"),
        "no independent basis",
    )
    if d["basis"] == "physical_counterexample":
        require(pool[choice]["witnesses"] and d["comparison"] and d["evidence_ids"], "no physical witness")
    elif d["basis"] == "joint_comparison":
        require(pool[choice].get("combination"), "no combination")
    else:
        wins = 0
        for e in d.get("pair_evidence", []):
            pair = e["pair"]
            require(set(pair) <= pool.keys(), "foreign pair")
            if choice not in pair:
                continue
            require(e["support"] != "conflict", "conflicting pair")
            if e["support"] in ("favors_first", "favors_second"):
                first = e["support"] == "favors_first"
                margin = e["observed_delta_px"]
                require(
                    e["valid_rows"]
                    and e["common_set_sha256"]
                    and e["sigma_px"] is not None
                    and margin is not None
                    and pair[0 if first else 1] == choice
                    and margin * (-1 if first else 1) > e["sigma_px"],
                    "insufficient pair evidence",
                )
                wins += 1
        require(wins, "no paired win")


def check_tables(records, roots=None):
    """Validate a topologically ordered bundle. No implicit references to absent records."""
    by_id, group = {}, defaultdict(list)
    run = None
    for record in records:
        validate(record)
        _semantics(record["payload"])
        run = run or record["run_id"]
        rid, kind, body = record["record_id"], record["record_type"], record["payload"]
        require(
            run == record["run_id"] and rid not in by_id and set(record["input_ids"]) <= by_id.keys(),
            "run, reference or duplicate record",
        )
        by_id[rid] = record
        group[kind].append((rid, body))
        if roots:
            for asset in assets(body):
                root = Path(roots[asset["root"]]).resolve()
                path = (root / asset["path"]).resolve()
                require(path.is_relative_to(root) and sha256(path) == asset["sha256"], "asset hash")
        if kind == "Manifest":
            require(body["run_id"] == run, "manifest run")
            check_ledgers(body.get("trial_ledgers", []))
        if kind == "Patch":
            domain = intervals(body["affected_intervals"])
            require(set(body["application_order"]) == set(body["selection_ids"]), "patch application")
            if any("curve_" in k for k in body["changed_fields"]):
                require(body.get("curve_audits"), "missing curve audit")
            for audit in body.get("curve_audits", []):
                check_curve_audit(audit, domain)
        if kind == "Scan":
            for m in body["metrics"]:
                require((m["value"] is None) == (m["n"] == 0), "missing measure")
            if "end" in body:
                require(
                    body["end"]["state_id"] == body["at"]["state_id"] + 1
                    and int64(body["end"]["motion_ns"]) - int64(body["at"]["motion_ns"])
                    == int64(body["dt_ns"]),
                    "interval stamp",
                )
    if group["Clock"]:
        require(len(group["Binding"]) == 1, "clock binding")
        rows = [p for _, p in group["Clock"]]
        times = check_clock(rows, group["Binding"][0][1])
        stamps = {r["stamp"]["row_id"]: r["stamp"] for r in rows}
        for kind, keys in (
            ("Scan", ("at", "end")),
            ("Observation", ("stamp",)),
            ("Window", ("anchor", "review_first", "review_last")),
            ("Probe", ("at",)),
        ):
            for _, p in group[kind]:
                for key in keys:
                    if key in p:
                        require(stamps.get(p[key]["row_id"]) == p[key], "foreign stamp")
        for _, w in group["Window"]:
            _window_bounds(w, len(times))
        for _, p in group["Patch"]:
            require(
                intervals(p["pose_states"]) <= set(range(len(times)))
                and intervals(p["affected_intervals"]) <= set(range(len(times) - 1))
                and set(p["compensation_states"]) <= set(range(len(times))),
                "patch range",
            )
        for _, s in group["Scan"]:
            if s.get("direct_segment_px") is not None:
                o = by_id.get(s["direct_read_id"], {})
                require(o.get("record_type") == "Observation", "missing direct observation")
                obs = o["payload"]
                require(
                    obs["origin"] == "direct_image"
                    and obs["stamp"] == s["at"]
                    and obs["side"] == s["side"]
                    and obs["kind"] == "blade_segment"
                    and obs["association"] == "assigned"
                    and obs["usage"] not in ("inactive_invalid", "missing"),
                    "wrong direct observation",
                )
        for _, qa in group["QA"]:
            from calibration.program_tracking.body_tracking.local_refinement_verify import check_grid

            require(qa["coverage"]["raw_valid"] == qa["coverage"]["fit_valid"], "fit coverage")
            domain = None
            if qa["scope"] == "local":
                patch = [x for _, x in group["Patch"] if x["candidate_sha256"] == qa["candidate_sha256"]]
                require(len(patch) == 1, "local QA patch")
                domain = {
                    i + j
                    for i in intervals(patch[0]["affected_intervals"])
                    for j in (-1, 0, 1)
                    if 0 <= i + j < len(times) - 1
                }
            for sweep in qa["sweeps"]:
                check_grid(times, sweep, domain)
    candidates = defaultdict(dict)
    for rid, c in group["Candidate"]:
        candidates[c["window_id"]][rid] = c
    for window, pool in candidates.items():
        require(
            sum(c["state"] == "baseline" and c["strategy"] == "parent" for c in pool.values()) == 1,
            "one parent per window",
        )
    winners = set()
    require(
        len({d["window_id"] for _, d in group["Decision"]}) == len(group["Decision"]), "duplicate decision"
    )
    for _, d in group["Decision"]:
        pool = candidates[d["window_id"]]
        require([k for k, c in pool.items() if c["state"] == "baseline"] == [d["parent_id"]], "baseline")
        require(
            len(
                {(c["parent_sha256"], c["observations_sha256"], c["protected_sha256"]) for c in pool.values()}
            )
            == 1,
            "candidate provenance",
        )
        require({x["candidate_id"] for x in d["rivals"]} | {d["parent_id"]} == pool.keys(), "rival coverage")
        if d["outcome"] == "select":
            _chosen(d, pool)
            winners.add(d["selected_id"])
        elif d["outcome"] == "keep_parent":
            require(d["selected_id"] == d["parent_id"], "parent decision")
        else:
            require(d["selected_id"] is None, "unresolved decision has selection")
    for _, p in group["Patch"]:
        require(set(p["selection_ids"]) <= winners, "patch contains unselected candidate")
        for selected in p["selection_ids"]:
            c = by_id[selected]["payload"]
            require(all(c[k] == p[k] for k in ("parent_sha256", "observations_sha256")), "stale patch")
    return len(by_id)


def assets(obj):
    if isinstance(obj, list):
        for item in obj:
            yield from assets(item)
    if isinstance(obj, dict):
        if {"path", "root", "sha256"} <= obj.keys():
            yield obj
        else:
            for item in obj.values():
                yield from assets(item)
