"""Transactional entry points. All external controls are data, never executable recipes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from rinkspace.io import sha256
from .binding import inspect_binding, read
from .contracts import (
    OK,
    PENDING,
    check_tables,
    digest,
    envelope,
    intervals,
    require,
    spans,
    validate,
    check_part,
    audit_qa,
    check_ledgers,
)
from .ledger import Writer, implementation, open_run
from .scan import plan, rank_pair_views, scan, table


def _asset(run, stage, kind):
    return next(
        f["asset"] for f in run["stages"][stage]["manifest"]["payload"]["files"] if f["record_type"] == kind
    )


def _records(run, stage, kind):
    path = Path(run["root"]) / _asset(run, stage, kind)["path"]
    with path.open(encoding="utf8") as stream:
        return [json.loads(line)["payload"] for line in stream]


def _file(run, path, expected=None):
    path = Path(path).resolve()
    actual = sha256(path)
    if expected is not None:
        require(actual == expected, "asset digest: " + path.name)
    require(run["inputs"].setdefault(str(path), actual) == actual, "changed asset")
    return path


def _control(run, folder, ref):
    return _file(run, folder / ref["path"], ref["sha256"])


def _array_digest(packet):
    values = {}
    for name, arr in packet.items():
        values[name] = (arr.dtype.str, arr.shape, hashlib.sha256(np.ascontiguousarray(arr)).hexdigest())
    return digest(values)


def _replay(run, selection, folder):
    from calibration.program_tracking.body_tracking.local_refinement_splice import (
        interval_columns,
        load_packet,
        splice,
    )
    from calibration.program_tracking.body_tracking.local_refinement_verify import verify_packet
    from rinkspace.exposure_camera import ExposureCamera

    binding = run["binding"]
    require(binding["replay_allowed"], "parent is inspect-only")
    require(selection["parent_sha256"] == binding["parent_sha256"], "wrong parent")
    decisions = run["stages"]["compare"]["summary"]["selected"]
    windows = {w["case_id"]: w for w in _records(run, "plan", "Window")}
    parent = load_packet(binding["parent"], binding["parent_sha256"])
    chunks, masks, ids = [], [], []
    allowed = np.zeros(parent["local_quaternion"].shape[:2], bool)
    extra, footprint, guards = set(), set(), set(selection.get("protected", []))
    for case in windows.values():
        if case["readiness"] == "protect":
            guards.update(range(case["review_first"]["state_id"], case["review_last"]["state_id"] + 1))
    for ref in selection["controls"]:
        name = ref["id"]
        w = windows[ref["window"]]
        require(decisions.get(ref["window"]) == name and w["readiness"] == "propose", "unselected control")
        require(ref["sha256"] == run["stages"]["compare"]["summary"]["digests"][name], "changed selection")
        data = load_packet(_control(run, folder, ref))
        budget = intervals(w["changed_interval_budget"])
        require(ref["mode"] in w["strategies"], "undeclared strategy")

        def chain(side):
            leg = "leg." + "LR"[int(side)]
            require(
                leg not in w["frozen_chain_ids"] and "leg.both" not in w["frozen_chain_ids"], "frozen chain"
            )
            return leg

        if ref["mode"] == "interval_only":
            updates = set(interval_columns(parent, data))
            for k, col in updates:
                leg = chain(col % 2)
                require(
                    k in budget
                    and any(
                        k in intervals(m["intervals"]) and set(m["chain_ids"]) & {"leg.both", leg}
                        for m in w["variable_masks"]
                    ),
                    "interval outside mask",
                )
            extra.update(updates)
            cells = {(k, col % 2) for k, col in updates}
            pairs = ()
        else:
            cells = set()
            pairs = zip(data["k"], data["b"], strict=True)
        for k, side in pairs:
            require(side in (0, 1) and 0 <= k < len(allowed), "control index")
            chain(side)
            cells.update((i, int(side)) for i in (int(k) - 1, int(k)) if 0 <= i < len(allowed) - 1)
            require(
                any(
                    int(k) in intervals(mask["states"])
                    and ("leg.both" in mask["chain_ids"] or "leg." + "LR"[int(side)] in mask["chain_ids"])
                    for mask in w["variable_masks"]
                ),
                "outside K",
            )
            require({int(k) - 1, int(k)}.intersection(range(len(allowed) - 1)) <= budget, "outside I")
            allowed[k, np.array([1, 4, 7]) + side] = True
        require(footprint.isdisjoint(cells), "overlapping curve footprints")
        footprint |= cells
        chunks.append(dict(data, mode=ref["mode"]))
        ids.append(name)
        masks.extend(w["variable_masks"])
    require(len(set(ids)) == len(ids) == len(decisions), "incomplete selected controls")
    settings = selection.get("settings", {})
    score = support = camera = None
    if any(c["mode"] == "contact_transfer" for c in chunks):
        camera = ExposureCamera.load(Path(binding["camera"]))
        score = load_packet(_control(run, folder, selection["score"]), keys=["steel_lowest", "motion_ns"])
        require(np.array_equal(score["motion_ns"], parent["motion_state_ns"]), "score axis")
        probe = load_packet(
            _control(run, folder, selection["support"]),
            keys=["fitted_support", "trial_source_sha256", "motion_state_ns"],
        )
        require(
            str(probe["trial_source_sha256"]) == binding["parent_sha256"]
            and np.array_equal(probe["motion_state_ns"], parent["motion_state_ns"]),
            "probe source",
        )
        support = probe["fitted_support"]
    rolling = []
    for part in selection.get("rolling", []):
        require(
            all((i, part["side"]) in footprint for i in range(part["start"], part["end"])),
            "rolling outside controls",
        )
        rolling.append(
            dict(
                load_packet(_control(run, folder, part), keys=["ns", "delta", "rate"]),
                start=part["start"],
                end=part["end"],
                side=part["side"],
            )
        )
    lineage, remove = selection.get("lineage", {}), selection.get("remove", [])
    if "repair_parent_sha256" in lineage:
        require(lineage["repair_parent_sha256"] == binding["parent_sha256"], "parent lineage")
    result, area, _ = splice(
        parent,
        chunks,
        camera=camera,
        score=score,
        settings=settings,
        support=support,
        rolling=rolling,
        lineage=lineage,
        remove=remove,
    )
    require(np.array_equal(area, allowed), "control mask drift")
    metadata = {k: None for k in remove}
    metadata.update(
        {k: np.asarray(json.dumps(v) if k == "repair_choices_json" else v) for k, v in lineage.items()}
    )
    policy = run["policy"]
    audit = verify_packet(
        parent,
        result,
        allowed,
        value_tol=policy["curve_value_tol"],
        rate_tol=policy["curve_rate_tol"],
        protected=guards,
        extra_intervals=extra,
        metadata=metadata,
    )
    return result, audit, masks, ids


def _lines(kind, bodies, run):
    for i, body in enumerate(bodies):
        yield envelope(kind, body, f"{kind}.{i}", run=run["id"])


def execute(args):
    from calibration.program_tracking.body_tracking.local_refinement_verify import (
        compare,
        grid_plan,
        check_grid,
    )

    stage = args.stage
    if stage == "materials":
        from .materials import collect

        return PENDING, collect(args.requests, args.out)
    if stage == "validate":
        roots = read(args.roots) if args.roots else None
        with args.records.open(encoding="utf-8-sig") as stream:
            return OK, dict(
                records=check_tables((json.loads(line) for line in stream if line.strip()), roots)
            )
    key = stage + ("." + args.scope if stage == "verify" else "")
    signature = digest(
        {
            name: [str(val.resolve()), sha256(val)] if isinstance(val, Path) else val
            for name, val in vars(args).items()
            if name not in ("run", "resume", "out") and val is not None
        }
    )
    if stage == "inspect" and not args.out:
        require(not args.resume, "resume needs an existing run")
        b, _ = inspect_binding(args.binding)
        return (PENDING if b["conflicts"] or b["warnings"] else OK), b
    filename = (args.out / "run.json" if stage == "inspect" else args.run).absolute()
    root = filename.parent.resolve()
    if stage == "inspect" and not args.resume:
        require(not filename.exists(), "run already exists; use --resume or another directory")
        binding, clock = inspect_binding(args.binding)
        cfg = read(args.binding)
        rollback_path = binding.get("data_path", Path(binding["parent"]).name)
        run = dict(
            id=digest(binding)[:24],
            root=str(root),
            implementation=implementation(),
            inputs=binding["inputs"].copy(),
            stages={},
            binding=binding,
            storage=cfg.get("storage", {}),
            rollback=dict(root="data", path=rollback_path, sha256=binding["parent_sha256"]),
        )
    else:
        run = open_run(filename)
        if stage == "verify" and "propose" in run["stages"] and not args.execute:
            key += ".plan"
        run["prior_hash"] = sha256(filename)
        if args.resume:
            require(
                key in run["stages"] and run["stages"][key]["signature"] == signature,
                "resume digest mismatch",
            )
            info = run["stages"][key]
            return info["status"], dict(resumed=key, summary=info["summary"])
        require(key not in run["stages"], "stage exists; use --resume or fork")
        for val in vars(args).values():
            if isinstance(val, Path) and val.absolute() != filename:
                _file(run, val)
        binding = run["binding"]
        clock = _records(run, "inspect", "Clock")
    require(not Path(binding["parent"]).resolve().is_relative_to(root), "output overlaps motion input")
    require(
        all(root != Path(p).parent for p in binding["inputs"] if p != str(getattr(args, "binding", ""))),
        "output overlaps registered asset directory",
    )
    writer = Writer(root, run["storage"])
    warnings = list(binding["warnings"])
    status, ledgers = OK, []
    generated = "propose" in run["stages"]
    if getattr(args, "vetoes", None):
        require(generated, "vetoes require generated trials")
    if (
        stage in ("propose", "review")
        or (generated and stage in ("compare", "splice", "verify"))
        or getattr(args, "execute", False)
    ):
        from importlib import import_module

        require(
            not getattr(args, "evidence", None)
            and not getattr(args, "selection", None)
            and not getattr(args, "decisions", None),
            "generated stages cannot take legacy controls or verdicts",
        )
        module = {
            "propose": "proposals",
            "compare": "competition",
            "splice": "competition",
            "verify": "execution",
            "review": "review",
        }[stage]
        handler = import_module("." + module, __package__)
        _file(run, Path(handler.__file__))
        status, summary, notes, ledgers = handler.execute(args, run, writer, clock)
        check_ledgers(ledgers)
        return writer.publish(run, stage, key, status, summary, signature, warnings + notes, ledgers)
    if stage in ("compare", "splice"):
        require(
            getattr(args, "decisions", None) or getattr(args, "selection", None),
            "missing proposal or historical input",
        )
    if stage == "inspect":
        if binding["conflicts"]:
            warnings.append("hash conflict: read-only location only")
        status = PENDING if warnings else OK
        summary = binding
        writer.put("Inventory", binding)
        writer.put("Clock", [validate(x) for x in _lines("Clock", clock, run)], ".jsonl")
    elif stage == "scan":
        run["policy"] = read(args.policy)
        catalog = read(args.observations)

        def rows(name):
            if not catalog.get(name):
                warnings.append("missing table: " + name)
                return []
            ref = catalog[name]
            file = args.observations.parent / (ref if isinstance(ref, str) else ref["path"])
            if not file.exists():
                warnings.append("missing historical table: " + str(file))
                return []
            return table(_file(run, file, None if isinstance(ref, str) else ref["sha256"]))

        records, alerts, summary = scan(
            clock, rows("feet"), rows("intervals"), rows("detail"), run["policy"], rows("foreground")
        )
        writer.put("Scan", [validate(x) for x in _lines("Scan", records, run)], ".jsonl")
        writer.put("Alerts", alerts)
        if summary["missing_feet"] or summary["missing_intervals"] or warnings:
            status = PENDING
    elif stage == "plan":
        cases = read(args.review_input)
        require("scan" in run["stages"], "scan required")
        alerts = read(root / _asset(run, "scan", "Alerts")["path"])
        windows = plan(clock, alerts, cases)
        require(len({w["case_id"] for w in windows}) == len(windows), "duplicate case id")
        writer.put("Window", [validate(x) for x in _lines("Window", windows, run)], ".jsonl")
        writer.put("PairRanking", rank_pair_views(cases.get("views", [])))
        guards = cases.get("action_guards", [])
        for guard in guards:
            check_part("ActionGuard", guard)
        writer.put("ActionGuards", guards)
        ledgers = cases.get("trial_ledgers", [])
        check_ledgers(ledgers)
        summary = dict(windows=len(windows), review_only=sum(w["readiness"] != "propose" for w in windows))
        if summary["review_only"]:
            status = PENDING
    elif stage == "compare":
        require("plan" in run["stages"], "plan required")
        summary = dict(selected={}, digests={}, assessments={})
        decision_input = read(args.decisions)
        windows = {w["case_id"]: w for w in _records(run, "plan", "Window")}
        guards = read(root / _asset(run, "plan", "ActionGuards")["path"])
        ledgers = decision_input.get("trial_ledgers", [])
        check_ledgers(ledgers)
        if not ledgers:
            warnings.append("historical import: eligibility ledger unavailable")
        for row in decision_input["candidates"]:
            require(row["window"] in windows, "unknown window")
            for guard in row.get("action_guards", []):
                check_part("ActionGuard", guard)
            row["action_guards"] = guards + row.get("action_guards", [])
            name = row["id"]
            require(name not in summary["assessments"], "duplicate candidate")
            outcome = compare(row, run["policy"])
            summary["assessments"][name] = outcome
            if row.get("select"):
                require(
                    binding["replay_allowed"] and windows[row["window"]]["readiness"] == "propose",
                    "selection blocked",
                )
                require(
                    outcome["verdict"] == "retain" and row["window"] not in summary["selected"],
                    "bad candidate selected: " + name,
                )
                summary["selected"][row["window"]] = name
                summary["digests"][name] = row["sha256"]
            if outcome["verdict"] == "unresolved":
                status = PENDING
        if not ledgers:
            status = PENDING
        writer.put("Assessment", summary)
    else:
        require("compare" in run["stages"], "compare required")
        if stage == "splice":
            run["selection"] = str(args.selection.resolve())
        else:
            require("splice" in run["stages"], "splice required")
        file = Path(run["selection"])
        selection = read(file)
        packet, audit, masks, ids = _replay(run, selection, file.parent)
        packet_hash = _array_digest(packet)
        summary = {k: v for k, v in audit.items() if k not in ("curve", "adjacency", "budget")}
        summary["packet_digest"] = packet_hash
        if stage == "splice":
            from calibration.program_tracking.body_tracking.local_refinement_verify import curve_audits

            recipe = writer.put("Reconstruction", dict(selection=selection, files=run["inputs"]))
            proof = writer.put("Exterior", summary)
            output = writer.put("Packet", packet, ".npz") if args.write_packet else recipe
            payload = dict(
                parent_sha256=binding["parent_sha256"],
                candidate_sha256=output["sha256"],
                observations_sha256=_asset(run, "scan", "Scan")["sha256"],
                selection_ids=ids,
                application_order=ids,
                chain_mask=masks,
                pose_states=spans(audit["pose_states"]),
                affected_intervals=audit["affected_intervals"],
                compensation_states=audit["compensation_states"],
                held_side=None,
                changed_fields=audit["changed_fields"],
                removed_metadata=selection.get("remove", []),
                added_metadata=list(selection.get("lineage", {})),
                curve_clock=binding["packet_axis"],
                interpolation="hermite",
                continuity="C1",
                quaternion_signs_aligned=True,
                merge_strategy="disjoint",
                delta_manifest=recipe,
                reconstruction=recipe,
                output=output,
                registration_change=False,
            )
            if audit["curve"] is not None:
                policy = writer.put("CurvePolicy", run["policy"])
                payload["curve_audits"] = list(
                    curve_audits(audit["curve"], audit["adjacency"], audit["budget"], policy, proof)
                )
            writer.put("Patch", validate(envelope("Patch", payload, "patch", run=run["id"])))
        else:
            require(
                packet_hash == run["stages"]["splice"]["summary"]["packet_digest"],
                "non-reproducible splice",
            )
            times = [
                r["stamp"]["motion_ns"]
                for r in sorted(clock, key=lambda x: x["stamp"]["state_id"])
                if r["primary"]
            ]
            domain = None
            if args.scope == "local":
                domain = {
                    k + j
                    for k in intervals(audit["affected_intervals"])
                    for j in (-1, 0, 1)
                    if 0 <= k + j < len(times) - 1
                }
            summary["grid"] = grid_plan(times, domain)
            if args.evidence:
                qa = validate(read(args.evidence))
                require(qa["record_type"] == "QA" and qa["payload"]["scope"] == args.scope, "QA scope")
                body = qa["payload"]
                patch = read(root / _asset(run, "splice", "Patch")["path"])["payload"]
                for field in ("parent_sha256", "candidate_sha256", "observations_sha256"):
                    require(body[field] == patch[field], "stale QA")
                require(body["clock_sha256"] == _asset(run, "inspect", "Clock")["sha256"], "stale QA clock")
                require(qa["run_id"] == run["id"], "wrong QA run")
                audit_qa(body, run["policy"], binding["counts"])
                outside = body["exterior"]
                require(
                    outside["unchanged_interval_count"] == audit["unchanged_intervals"]
                    and outside["unchanged_state_count"] == len(times) - len(audit["pose_states"])
                    and set(audit["seams"]) <= set(outside["seams_checked"]),
                    "QA exterior count or seam",
                )
                require(body["sweeps"], "no sweep")
                for sweep in body["sweeps"]:
                    check_grid(times, sweep, domain)
                require(all(g["status"] != "fail" for g in body["gates"]), "QA hard gate")
                writer.put("QA", qa)
            else:
                warnings.append("grid plan only; no matched physical sweep or human acceptance")
            status = (
                OK
                if (
                    args.evidence
                    and body["result"] == "local_pass"
                    and args.scope == "local"
                    and not warnings
                )
                else PENDING
            )
            writer.put("Verification", summary)
    return writer.publish(run, stage, key, status, summary, signature, warnings, ledgers)
