"""Historical, CPU-only acceptance fixtures. No private scripts imported or executed."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
import scipy

from rinkspace.cli import main
from rinkspace.io import sha256
from rinkspace.local_refinement.binding import inspect_binding, read
from rinkspace.local_refinement.contracts import intervals, require
from rinkspace.local_refinement.scan import scan, table, plan
from rinkspace.local_refinement.ledger import open_run
from rinkspace.local_refinement.workflow import _replay
from calibration.program_tracking.body_tracking.local_refinement_splice import (
    Q,
    RATE,
    IK,
    load_packet,
    splice,
    interval_columns,
)
from calibration.program_tracking.body_tracking.local_refinement_verify import (
    compare,
    curve_difference,
    grid_plan,
    same,
    verify_packet,
)

POLICY = dict(
    contact_mm=3,
    direct_gt_px=20,
    leak_p90_px=20,
    unsupported_outline_px=20,
    across_mm=20,
    both_mm=10,
    air_phases=["flight", "knee_slide"],
    scan_steps=80,
    fine_steps=400,
    near_mm=1,
    floor_mm=-3,
    soft_mm=12,
    min_gain=0,
    curve_value_tol=1.0e-12,
    curve_rate_tol=1.0e-10,
    union=[
        "direct_segment_px",
        "contact_gap",
        "false_low",
        "reach_excess_mm",
        "near_abs_mm",
        "hump",
        "simultaneous_low_peak_mm",
    ],
)


def save(file, data):
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return file


def ref(path):
    return dict(path=str(path), sha256=sha256(path))


def invoke(*args):
    base = (
        args[args.index("--out") + 1] / "run.json"
        if "--out" in args
        else (args[args.index("--run") + 1] if "--run" in args else None)
    )
    stage = args[0] + ("." + args[args.index("--scope") + 1] if "--scope" in args else "")
    if base and base.exists() and stage in read(base)["stages"] and "--resume" not in args:
        args = (*args, "--resume")
    output = io.StringIO()
    with redirect_stdout(output):
        code = main(["local-refine", *map(str, args)])
    require(code in (0, 1), f"CLI returned {code}: {args[0]}")
    return json.loads(output.getvalue())


def packet_path(root, n):
    return root / f"body/trajectory_v{n}/body_v{n}.npz"


def controls(w, out, authority):
    """Import only the saved post-roll Hermite slices. Do not refit rolling offsets."""
    x = w / "body/trajectory_v7/check/repair"
    m, trials = read(x / "mapping.json"), read(x / "trials.json")
    parent = packet_path(w, 6)
    require(sha256(parent) == m["parent"] == authority["parent_sha256"], "historical parent")
    new = packet_path(w, 7)
    require(sha256(new) == authority["sha256"] == authority["sweep"]["sha256"], "historical child")
    score = parent.with_name("body_v6_score.npz")
    sc = load_packet(score, keys=["motion_ns", "frame"])
    probe = w / "body/action_contact/body_contact_probe.npz"
    require(sha256(probe) == m["prior_probe"], "historical probe")
    entries = {o["file"]: o["sha256"] for o in trials["options"]}
    require(m["selected"] == trials["selection"] == authority["plan"], "selection mismatch")
    parts = []
    for g, name in m["selected"].items():
        source = x / f"{g}_{name}.npz"
        require(sha256(source) == entries[source.name], "trial hash")
        parts.append(
            dict(
                ref(source),
                id=g + "." + name,
                window=g,
                mode="free_leg" if g in ("01", "02") else "contact_transfer",
            )
        )
    prior = load_packet(new, keys=[IK + k for k in ("ns", "delta", "rate")])
    axis = prior[IK + "ns"]
    saved = []
    for group, ranges in m["rolling"].items():
        for (left, right), foot in ranges:
            i, j = [int(np.flatnonzero(sc["frame"] == f).item()) for f in (left, right)]
            side = "LR".index(foot)
            ix = np.flatnonzero((axis >= sc["motion_ns"][i]) & (axis <= sc["motion_ns"][j]))
            sel = np.ix_(ix, np.arange(side, 6, 2))
            path = out / f"roll-{group}-{foot}-{left}.npz"
            np.savez_compressed(
                path, ns=axis[ix], delta=prior[IK + "delta"][sel], rate=prior[IK + "rate"][sel]
            )
            saved.append(dict(ref(path), start=i, end=j, side=side, source_sha256=authority["sha256"]))
    return dict(
        parent_sha256=m["parent"],
        controls=parts,
        rolling=saved,
        score=ref(score),
        support=ref(probe),
        settings=dict(grid_step_ns=400000, blend_duration_s=0.04, tail_gain=6.0, reach_margin_m=0.00016),
        lineage=dict(
            repair_parent_sha256=m["parent"],
            repair_variant="v7",
            repair_windows=list(m["windows"].values()),
            repair_choices_json=m["selected"],
        ),
        remove=["detail_binding_sha256", "fitted_sha256", "solution_recipe_sha256"],
    )


def wang(repo, data, out):
    rel = Path("events/chongqing_gpf_2026/programmes/wang_yihan_sp")
    w = data / rel
    f, x, v = (
        w / "review/body_v6/fullscan",
        w / "body/trajectory_v7/check/repair",
        w / "review/body_v7/repair",
    )
    qa = read(v / "qa.json")
    run = out / "run.json"
    binding = repo / rel / "body_v6.json"
    info = invoke("inspect", "--binding", binding, "--read-only", "--out", out)["summary"]
    require(info["replay_allowed"] and info["parent_sha256"] == qa["parent_sha256"], "binding")
    require(
        invoke("inspect", "--binding", binding, "--read-only", "--out", out, "--resume")["resumed"]
        == "inspect",
        "resume",
    )
    policy = save(out / "policy.json", POLICY)
    sources = save(
        out / "observations.json",
        dict(
            feet=ref(f / "full_feet.csv"),
            intervals=ref(f / "intervals.csv"),
            detail=ref(f / "contact_detail.csv"),
        ),
    )
    summary = invoke("scan", "--run", run, "--policy", policy, "--observations", sources)["summary"]
    assert summary["feet"] == 8424 and summary["exposures"] == 4212 and summary["primary_feet"] == 8416
    counts = info["counts"]
    assert counts == dict(
        presentations=5054,
        layers=5054,
        independent_exposures=4212,
        states=4208,
        intervals=4207,
        within_shot_pairs=4205,
    )
    assert summary["intervals"] == 8414 and len(table(f / "contact_detail.csv")) == 218
    full = table(f / "full_feet.csv")
    raw = read(f / "summary.json")
    assert raw["parameter_sha256"] == info["parent_sha256"] and raw["camera_sha256"] == qa["camera"]
    quantiles = (
        np.percentile([float(r["direct_px"]) for r in full if r["direct_px"]], [50, 95]).round(2).tolist()
    )
    assert quantiles == [6.60, 25.29] and len(table(f / "evidence.csv")) == 303 and raw["unique_pairs"] == 755
    assert (
        summary["unknown_contact"] == 1482 and summary["metric_counts"]["direct_segment_px"]["valid"] == 2587
    )
    assert summary["signals"] == dict(
        direct_segment_px=226,
        contact_gap=290,
        false_low=137,
        load_reverse=144,
        reach_excess_mm=41,
        near_abs_mm=42,
        hump=9,
        simultaneous_low_peak_mm=16,
    )
    alerts = read(next(out.glob("Alerts-*.json")))
    computed = {(r["at"]["frame"], r["side"]) for r in alerts if set(r["trigger_ids"]) & set(POLICY["union"])}
    expected = {(int(r["frame"]), r["foot"]) for r in table(f / "flags.csv")}
    assert computed == expected and len(computed) == 690 and summary["union_exposures"] == 620
    assert summary["conflict_states"] == 373
    sensitivity = {
        str(h): sum(
            r["primary"] == "True" and r["load"] == r["foot"] and float(r["z"]) > h >= float(r["other_z"])
            for r in full
        )
        for h in (1, 3, 5, 10, 20)
    }
    assert list(sensitivity.values()) == [175, 144, 120, 79, 32]
    probes = valid = 0
    with (w / "body/trajectory_v6/check/fullscan/probe_all.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["variant"] != "v6":
                probes += 1
                valid += int(row["valid"] == "1" and float(row["in_frame"]) > 0.94)
    assert (probes, valid) == (277992, 232872)
    remaining = table(f / "remaining.csv")
    assert len(remaining) == 103 and sum(int(r["触发曝光"]) for r in remaining) == 271
    historical = []
    for row in table(f / "priority.csv"):
        ident, queue = row["编号"], row["队列"]
        kind = (
            "protected"
            if queue.startswith("保护")
            else (
                "upper"
                if queue.startswith("上肢")
                else "needs_evidence" if queue.startswith("先复核") else "primary"
            )
        )
        historical.append(
            dict(
                id=ident,
                queue=kind,
                first=int(row["起帧"]),
                last=int(row["止帧"]),
                anchor=int(row["关键帧"]),
                pts=int(row["关键PTS"]),
                side="L" if ident in ("01", "02") else "both",
                frozen=["leg.R"] if ident in ("01", "02") else [],
                kind="exposure_side",
                reasons=["review"],
                reason=row["观察"],
            )
        )
    casebook = save(out / "cases.json", dict(cases=historical))
    window_result = invoke("plan", "--run", run, "--review-input", casebook)["summary"]
    windows = [
        json.loads(line)["payload"]
        for line in next(out.glob("Window-*.jsonl")).read_text(encoding="utf8").splitlines()
    ]
    manual = sorted(
        [r for r in windows if not r["case_id"].startswith("auto.")], key=lambda r: r["rank"]["final"]
    )
    assert len(manual) == 41 and [r["case_id"] for r in manual] == [r["id"] for r in historical]
    assert "A1" in {r["case_id"] for r in manual} and 50390 not in {f for f, _ in computed}
    selection = controls(w, out, qa)
    rows = table(v / "candidates.csv")
    decisions = read(x / "decisions.json")
    chosen = []
    for item in selection["controls"]:
        g = item["window"]
        metric = "upper_median" if g == "02" else "median_px"
        before, after = [
            float(next(r[metric] for r in rows if r["case"] == g and r["candidate"] == name))
            for name in ("v6", qa["plan"][g])
        ]
        chosen.append(
            dict(
                id=item["id"],
                window=g,
                sha256=item["sha256"],
                select=True,
                paired_gain=before - after,
                uncertainty=0,
                hard_hits=sum(qa["sweep"]["hits"].values()),
                shoe_min_mm=qa["sweep"]["low"] * 1000,
                soft_max_mm=qa["changed_windows_skin_max_mm"],
                protected_regressions=int(bool(qa["upper_position_mm"] or qa["fixed_right_leg_mm"])),
            )
        )
    for g in ["01", "03", "04"]:
        variant = "close" if g == "04" else decisions["variants"][g]["reject"]
        require(variant in decisions["variants"][g]["reject"], "historical rejection")
        item = {"id": g + "." + variant, "window": g}
        if g == "03":
            item["hard_hits"] = decisions["early03_hard_hits"]["both"]["n"]
        else:
            item["soft_max_mm"] = decisions["soft_max_mm"][g]["maximum_mm"]
        chosen.append(item)
    assessment = invoke(
        "compare", "--run", run, "--decisions", save(out / "decisions.json", dict(candidates=chosen))
    )["summary"]
    rejected = {k: x["reasons"] for k, x in assessment["assessments"].items() if x["verdict"] == "reject"}
    assert rejected == {"01.fine": ["surface"], "03.early": ["hard_hits"], "04.close": ["surface"]}
    stage = invoke("splice", "--run", run, "--selection", save(out / "selection.json", selection))["summary"]
    assert (
        len(stage["pose_states"]),
        len(intervals(stage["affected_intervals"])),
        len(stage["compensation_states"]),
    ) == (119, 123, 8)
    result, audit, _, _ = _replay(open_run(run), selection, out)
    with np.load(packet_path(w, 7), allow_pickle=False) as refpack:
        assert set(result) == set(refpack.files) and len(result) == 97
        require(all(same(result[k], refpack[k]) for k in result), "not equal to archived package")
    metrics = {}
    for version in ("v6", "v7"):
        data_rows = [r for r in table(v / "frame_scores.csv") if r["version"] == version]
        d = [float(r["direct_px"]) for r in data_rows if r["direct_px"]]
        conflicts = {
            r["motion_ns"]
            for r in data_rows
            if int(r["contact_hint"]) in [0, 1]
            and (float(r["low_mm"]) <= POLICY["contact_mm"]) != bool(int(r["contact_hint"]))
        }
        peak = max((r for r in data_rows if r["direct_px"]), key=lambda r: float(r["direct_px"]))
        metrics[version] = dict(
            peak_frame=int(peak["frame"]),
            peak_side=peak["foot"],
            peak_px=max(d),
            n=len(d),
            over20=sum(x > 20 for x in d),
            median=float(np.median(d)),
            conflicts=len(conflicts),
        )
    assert [(v["n"], v["over20"], v["conflicts"]) for v in metrics.values()] == [(102, 39, 18), (102, 12, 0)]
    sc = load_packet(packet_path(w, 6).with_name("body_v6_score.npz"), keys=["frame", "motion_ns"])
    seams = [[int(sc["frame"][k]), int(sc["frame"][k + 1])] for k in stage["seams"]]
    assert [47357, 47358] in seams and [47376, 47377] in seams
    plans = {
        scope: invoke("verify", "--run", run, "--scope", scope)["summary"]["grid"]
        for scope in ("local", "full")
    }
    assert plans["full"]["expected_samples"] == 1683601
    assert max(b["steps"] for b in plans["full"]["subdivision_runs"]) == 1200
    return dict(
        counts=info["counts"],
        scanned=summary,
        direct_p50_p95=quantiles,
        load_sensitivity=sensitivity,
        sources=[
            ref(f / "summary.json"),
            ref(v / "qa.json"),
            ref(v / "frame_scores.csv"),
            ref(x / "decisions.json"),
            ref(x / "trials.json"),
            ref(f / "priority.csv"),
        ],
        raw_counts=dict(
            repeats=842,
            dual=4,
            refined_intervals=109,
            selected=303,
            archived_pairs=raw["unique_pairs"],
            remaining_exposures=271,
        ),
        run=ref(run),
        archived_child=ref(packet_path(w, 7)),
        vetoes=chosen[-3:],
        working_soft_max_mm=qa["changed_windows_skin_max_mm"],
        flag_key_difference=len(expected ^ computed),
        archived_probes=probes,
        valid_visible=valid,
        remaining=len(remaining),
        manual=len(manual),
        planning=window_result,
        metrics=metrics,
        rejected=rejected,
        fields_equal=len(result),
        rolling_imports=len(selection["rolling"]),
        seams=seams,
        intervals=stage["affected_intervals"],
        pose_count=len(stage["pose_states"]),
        halo=stage["compensation_states"],
        historical_grid=qa["sweep"]["n"],
        plans=plans,
        old_max_dt_ns=int(max(np.diff(sc["motion_ns"])) // qa["sweep"]["subdivisions"]),
    )


def descriptor(out, name, repo, data, registration, **extra):
    config = dict(repo=str(repo), data=str(data), registration=str(registration), **extra)
    return save(out / (name + ".json"), config)


def ankara(repo, data, out):
    records = {}
    for name, n, drops, prefix in (
        ("inga_gurgenidze_sp", 8401, 5, "53193c60e8"),
        ("jessica_jurka_sp", 8495, 8, "b7841cbac0"),
    ):
        rel = Path("events/ankara_2026/programmes") / name
        runs = data / rel / "runs"
        (bundle,) = (runs / "v5_clean_mainline/inputs").glob("s*_bundle.npz")
        native = descriptor(
            out, name + "5", repo, data, repo / rel / "body_provisional_final_1218.json", bundle=str(bundle)
        )
        folder = runs / "v6_exposure_mainline"
        world = folder / "world_fit.npz"
        layers = descriptor(
            out,
            name + "6",
            repo,
            data,
            folder / "frozen_exposure_camera.json",
            packet=str(world),
            packet_sha256=sha256(world),
        )
        files = set(out.iterdir())
        original = invoke("inspect", "--binding", native, "--read-only")
        layered = invoke("inspect", "--binding", layers, "--read-only")
        assert set(out.iterdir()) == files
        assert (original["adapter"], layered["adapter"]) == ("native_pts", "layered_exposure")
        assert original["time_base"] == layered["time_base"] == [1, 12800]
        assert original["counts"]["states"] == layered["counts"]["states"] == n
        assert layered["nominal_rate"] == [50, 1] and layered["parent_sha256"].startswith(prefix)
        with np.load(original["parent"], allow_pickle=False) as f:
            assert (np.diff(f["pts"]) == 256).all()
        with np.load(folder / "coupled_motion.npz", allow_pickle=False) as f:
            assert "pts" in f and "time_base" in f and "motion_state_ns" not in f
        evidence = original["drop_evidence"]
        assert len(evidence["bundle"]) == drops and not original["replay_allowed"]
        if name.startswith("inga"):
            (conflict,) = original["conflicts"]
            assert conflict["expected"].startswith("980c50cd64dc") and conflict["actual"].startswith(
                "79bb6f594d81"
            )
            assert conflict["role"] == "recipe" and evidence["unresolved"] == [521984]
        else:
            assert (
                not original["conflicts"]
                and not evidence["recipe"]
                and evidence["unresolved"] == evidence["bundle"]
            )
        with np.load(original["parent"], allow_pickle=False) as f:
            ns = [int(p) * 10**9 // 12800 for p in f["pts"]]
            count = grid_plan(ns)["expected_samples"]
            assert count == 1 + (n - 1) * 200
        records[name] = dict(
            native=original, layered=layered, step_pts=256, coupled_axis="pts", grid_plan=count
        )
    return records


def liu(repo, data, out):
    rel = Path("events/chongqing_gpf_2026/programmes/liu_yuxuan_sp")
    body = data / rel / "body"
    checks = body / "check"
    full = checks / "glide20/fullscan"
    b = descriptor(
        out,
        "liu",
        repo,
        data,
        repo / rel / "frozen_camera_v4.json",
        packet=str(body / "glide20.npz"),
        packet_sha256=read(full / "checks.json")["version"],
    )
    info, clock = inspect_binding(b)
    assert info["counts"]["independent_exposures"] == 4398 and info["counts"]["states"] == 4394
    parts = table(full / "parts.csv")
    assert len(parts) == len(clock) == 5278
    feet = []
    stamps = set()
    for source, row in zip(parts, clock, strict=True):
        at = row["stamp"]
        assert (int(source["frame"]), int(source["pts"]), source["shot"], int(source["state"])) == (
            at["frame"],
            at["pts"],
            at["shot_id"],
            at["state_id"],
        )
        if row["is_repeat"]:
            continue
        stamps.add((at["frame"], at["shot_id"]))
        for side in "LR":
            feet.append(
                dict(
                    frame=source["frame"],
                    foot=side,
                    pts=source["pts"],
                    shot=source["shot"],
                    state=source["state"],
                    motion_ns=source["ns"],
                    confidence=source[side + "_ankle_c"],
                )
            )
    patch = checks / "glide20/pts1251633/S058.csv"
    reverse = [dict(r, shot="S058") for r in table(patch) if (int(r["frame"]), "S058") in stamps]
    _, alerts, counts = scan(clock, feet, [], [], POLICY, reverse)
    (target,) = [
        r for r in alerts if r["at"]["pts"] == 1251633 and r["kind"] == "exposure_side" and r["side"] == "R"
    ]
    assert "leak_p90_px" in target["trigger_ids"] and target["contact"]["confidence"] == 0.282
    windows = plan(clock, alerts, {})
    assert any(
        w["queue"] == "primary"
        and "leak_p90_px" in w["classification"]
        and w["review_first"]["frame"] <= 37549 <= w["review_last"]["frame"]
        for w in windows
    )
    (row,) = [r for r in reverse if r["frame"] == "37549"]
    assert float(row["p90_distance_px"]) == 120.4 and int(row["patch_area_px"]) == 3381
    comparison = body / "review/glide21"
    markers = table(comparison / "landmarks.csv")
    (pair,) = [r for r in markers if r["frame"] == "37549"]
    gaps = [[float(pair[ver + "_" + key + "_px"]) for key in ("gap", "same_foot")] for ver in ("old", "new")]
    assert gaps == [[117.3, 117.3], [0.0, 0.0]]
    visible = {
        r["version"]: float(r["visible_gap_px"])
        for r in table(comparison / "visibility.csv")
        if r["frame"] == "37549"
    }
    assert visible == dict(glide20=118.07, glide21=0.0)
    pairs = [
        [float(r[ver + "_gap_px"]), float(r[ver + "_same_foot_px"])]
        for ver in ("old", "new")
        for r in markers
        if r[ver + "_gap_px"] and r[ver + "_same_foot_px"]
    ]
    assert pairs and all(x <= y for x, y in pairs)
    proof = {}
    branches = {s: sha256(body / (s + ".npz")) for s in ("lift17", "depth18")}
    prior = "rate15"
    score_keys = ["obs", "frame", "layer_state", "layer_pts", "key_association", "motion_ns"]
    for v, expected in zip(
        ("roll16", "glide19", "glide20", "glide21", "glide22"),
        [(65, 0), (8, 4), (3, 8), (27, 22), (26, 25)],
        strict=True,
    ):
        folder = checks / v
        pf, cf = [body / (s + ".npz") for s in (prior, v)]
        if v == "roll16":
            m = read(folder / "manifest.json")
            assert m["parent"] == prior and all(sha256(p) == m["sha256"][str(p)] for p in (pf, cf))
            windows = [m["outer_frames"]]
        else:
            edits = read(folder / "edits.json")
            if v in ("glide19", "glide20"):
                assert edits[prior] == sha256(pf) and edits[prior] not in branches.values()
                check = read(folder / "verify.json")
                windows = [[w["start_frame"], w["end_frame"]] for w in check["windows"].values()]
            else:
                check = edits
                if v == "glide21":
                    windows = []
                    for audit in read(folder / "acceptance.json")["audit"].values():
                        assert sha256(body / audit["file"]) == audit["sha256"]
                        windows.append(list(map(int, re.search(r"_f(\d+)-(\d+)", audit["file"]).groups())))
                else:
                    windows = list(edits["windows"].values())
                    assert edits["selection"]["09"] == "base"
            assert check["parent_sha256"] == sha256(pf) and check["sha256"] == sha256(cf)
        p, t = [load_packet(f) for f in (pf, cf)]
        if v != "roll16":
            assert p.keys() == t.keys()
        else:
            assert str(t["arm_roll_parent_sha256"]) == sha256(pf)
            assert all(k.startswith(("arm_roll_", "contact_curve_")) for k in t.keys() - p.keys())
        assert all(same(p[k], t[k]) for k in p if k not in (Q, RATE))
        a, b = [load_packet(body / (s + "_score.npz"), keys=score_keys) for s in (prior, v)]
        assert all(same(a[k], b[k]) for k in score_keys)
        domain = np.zeros(len(a["frame"]), bool)
        for lo, hi in windows:
            domain |= (a["frame"] >= lo) & (a["frame"] <= hi)
        changed = []
        for k in (Q, RATE):
            assert same(p[k][~domain], t[k][~domain])
            changed.append(int(np.any(p[k] != t[k], axis=(1, 2)).sum()))
        assert tuple(changed) == expected
        allowed = set(sum(m["arm_joint_ids"], []) if v == "roll16" else [1, 2, 4, 5, 7, 8])
        assert set(np.where((p[Q] != t[Q]).any((0, 2)))[0]) <= allowed
        proof[v] = dict(
            parent=prior,
            parent_sha256=sha256(pf),
            sha256=sha256(cf),
            changed=changed,
            exterior_states=int((~domain).sum()),
            window_bounds=windows,
            exterior_max=0,
        )
        prior = v
    return dict(
        counts=info["counts"],
        scan=counts,
        source=ref(patch),
        target=row,
        confidence=target["contact"]["confidence"],
        union_same_side=gaps,
        visible=visible,
        paired_rows=len(pairs),
        different_gaps=sum(x != y for x, y in pairs),
        alternate_branches=branches,
        transitions=proof,
    )


def difference(root, version):
    pf, cf = packet_path(root, version - 1), packet_path(root, version)
    p, t = [load_packet(f) for f in (pf, cf)]
    axes = p["motion_state_ns"]
    assert same(axes, t["motion_state_ns"])
    changed = (p[Q] != t[Q]).any((1, 2))
    adjacent = set(np.flatnonzero(changed[:-1] | changed[1:]).tolist())
    diff = curve_difference(
        axes,
        *[[a[IK + k] for k in ("ns", "delta", "rate")] for a in (p, t)],
        value_tol=POLICY["curve_value_tol"],
        rate_tol=POLICY["curve_rate_tol"],
    )
    extra = diff["grid_changed"] - adjacent
    genuine = diff["changed"] - adjacent
    frames = load_packet(cf.with_name(cf.stem + "_score.npz"), keys=["frame"])["frame"]
    return dict(
        parent=ref(pf),
        candidate=ref(cf),
        poses=int(changed.sum()),
        adjacent=len(adjacent),
        extra=sorted(extra),
        equivalent_extra=sorted(extra & diff["only_refined"]),
        genuine_extra=sorted(genuine),
        frame_pairs=[[int(frames[k]), int(frames[k + 1])] for k in sorted(genuine)],
        extra_abs=float(diff["value"][sorted(extra)].max(initial=0)),
        extra_rate=float(diff["rate"][sorted(extra)].max(initial=0)),
    )


def okada(data):
    root = data / "events/chongqing_gpf_2026/programmes/okada_mei_sp"
    a, b = [difference(root, n) for n in (7, 8)]
    assert a["extra"] == a["genuine_extra"] == [1875, 1876, 1877] and not b["genuine_extra"]
    assert a["frame_pairs"] == [[f, f + 1] for f in range(70463, 70466)]
    # Isolate only the archived bridge, preserving every other part of the parent.
    p, t = [load_packet(packet_path(root, n)) for n in (6, 7)]
    axis = t[IK + "ns"]
    lo, hi = t["motion_state_ns"][[1875, 1878]]
    mask = (axis >= lo) & (axis <= hi)
    chunk = dict(
        mode="interval_only",
        ns=axis[mask],
        cols=np.arange(6),
        delta=t[IK + "delta"][mask],
        rate=t[IK + "rate"][mask],
    )
    s, k, h = splice(p, [chunk])
    audit = verify_packet(
        p,
        s,
        k,
        value_tol=POLICY["curve_value_tol"],
        rate_tol=POLICY["curve_rate_tol"],
        extra_intervals=interval_columns(p, chunk),
    )
    assert (
        intervals(audit["affected_intervals"]) == set(a["extra"]) and not audit["pose_states"] and not h.any()
    )
    a["bridge_only"] = dict(poses=0, intervals=audit["affected_intervals"])
    grid = table(root / "comparison_v7/fcsp_pairs.csv")
    assert len(grid) == len({(r["entry"], r["camel"]) for r in grid}) == 50
    best = [(r["entry"], r["camel"]) for r in grid if r["selected"] == "True"]
    assert best == [("pace", "guard")]
    kept = [r for r in table(root / "comparison_v8/selection.csv") if r["selected"] == "v7"]
    assert [r["group"] for r in kept] == list(map(str, range(10, 15)))
    assert compare(dict(exposure_tie=True), POLICY)["reasons"] == ["exposure_tie"]
    return dict(v7=a, v8=b, joint_pairs=len(grid), joint_choice=best, retained=kept)


def bath(repo, data, out):
    rel = Path("events/chongqing_gpf_2026/programmes/bath_hana_sp")
    root = data / rel
    a, b = [difference(root, n) for n in (4, 5)]
    for rec, n in ((a, 7), (b, 12)):
        assert len(rec["extra"]) == n and rec["extra"] == rec["equivalent_extra"] and not rec["genuine_extra"]
        assert rec["extra_abs"] < 1.0e-18 and rec["extra_rate"] < 1.0e-14
    file = descriptor(
        out, "bath", repo, data, repo / rel / "body_v5.json", optional=[str(root / "review/body_v5/repair")]
    )
    inventory = invoke("inspect", "--binding", file, "--read-only")
    assert any("historical evidence missing" in s for s in inventory["warnings"])
    folder = root / "body/trajectory_v5/check/repair"
    qa = read(folder / "qa_base.json")
    assert len(qa["protected_windows"]) == 22 and qa["sha256"] == b["candidate"]["sha256"]
    rounds = []
    for i, trial in enumerate(read(folder / "all_trials.json"), 1):
        generated = {g + n for g, choices in trial.items() for n in choices}
        failed = set(read(folder / f"round{i}_infeasible.json"))
        rows = table(folder / f"round{i}_summary.csv")
        scored = [r["group"] + r["trial"] for r in rows if r["trial"] != "v4"]
        assert len(scored) == len(set(scored)) and set(scored) == generated - failed and failed <= generated
        rounds.append(
            dict(
                generated=len(generated),
                infeasible=len(failed),
                scored=len(rows),
                baseline=len(rows) - len(scored),
            )
        )
    assert [r["generated"] for r in rounds] == [70, 37, 30, 25, 10]
    totals = {k: sum(r[k] for r in rounds) for k in rounds[0]}
    assert totals == dict(generated=172, infeasible=6, baseline=11, scored=177)
    return dict(
        v4=a,
        v5=b,
        rounds=rounds,
        totals=totals,
        protected=len(qa["protected_windows"]),
        selected=qa["plan"],
        warnings=inventory["warnings"],
    )


def render(result):
    w, l, k, b, a = [result[key] for key in ("wang", "liu", "okada", "bath", "ankara")]
    counts, s = w["counts"], w["scanned"]
    m0, m1 = w["metrics"].values()
    c = next(iter(a.values()))["native"]["conflicts"][0]
    alt = "，".join(
        f'{name} 改 {x["changed"][0]}/{x["changed"][1]}，域外 {x["exterior_states"]} 状态'
        for name, x in l["transitions"].items()
    )
    lines = [
        "# 20b 阶段 I 与阶段 II 前半验算",
        "",
        f'基于 `{result["baseline"]}`。Schema 为 `{result["schema_sha256"]}`。运行环境为 Python {result["python"]}、NumPy {np.__version__}、SciPy {scipy.__version__}。只读输入，CPU 数组计算，无训练、优化求解、视频读写或节目登记变化。',
        "",
        "**五组历史断言通过。物理全扫和人工审阅仍待补。** "
        "报告中的重建指已有控制量的确定性重放。存档的测量对照、拒绝见证和新网格计划分别列出。",
        "",
        "## 1　王一涵 SP",
        "",
        f'- {counts["presentations"]:,} 次呈现含 842 重复，{counts["independent_exposures"]:,} 次机位曝光，4 个共享时刻，{counts["states"]:,} 状态，{counts["intervals"]:,} 间隔，{counts["within_shot_pairs"]:,} 镜内曝光对。{s["feet"]:,} 曝光脚、{s["primary_feet"]:,} 主状态脚、{s["intervals"]:,} 区间脚，精扫表覆盖 109 对。直接刀段 2,587，缺 5,837，P50/P95 为 6.60/25.29 px。接触待定 1,482。',
        "- 直接超差 226、接触过高 290、误低 137、不可达 41，近冰横移 42、帧间上拱 9、双刀同时高 16。冲突共 373 个状态。反侧主撑独立统计，1/3/5/10/20 mm 下分别为 175/144/120/79/32。七类并集为 690 行、620 次曝光，逐键与 flags.csv 对称差为 0。",
        f'- {w["archived_probes"]:,} 个历史替代探针，{w["valid_visible"]:,} 个有效可见。保留人工 41 项、303 选帧，旧汇总登记 755 组图像。余 271 曝光分 103 组。当前规则与人工项共 {w["planning"]["windows"]} 窗，其中 {w["planning"]["review_only"]} 窗仅供复核或保护。人工项保留覆盖理由。F50390 依赖人工锚点。',
        f'- 从 v6、四份候选控制、支撑探针和 {w["rolling_imports"]} 份历史滚动曲线切片重建。切片仅含经摘要确认的 v7 对应时段和侧别的 ns/delta/rate。本次未独立拟合滚动曲线。{w["fields_equal"]} 字段名称、形状、dtype 和值等同存档，NaN 在原位。{w["pose_count"]} 个姿态、123 个间隔、8 个固定导数承接点。其余 4,084 个间隔通过域外核验。04 两缝为 F47357–47358、F47376–47377。',
        f'- 从两版 frame_scores.csv 逐行复核，同一窗口各 {m0["n"]} 个有效直接段，冲突状态 {m0["conflicts"]}→{m1["conflicts"]}，>20 px 为 {m0["over20"]}→{m1["over20"]}，中位 {m0["median"]:.3f}→{m1["median"]:.3f} px。峰值由 F{m0["peak_frame"]}{m0["peak_side"]} 的 {m0["peak_px"]:.3f} 降到 F{m1["peak_frame"]}{m1["peak_side"]} 的 {m1["peak_px"]:.3f} px。',
        "- 门禁重放拒绝 01 fine 和 04 close 的 14.52、16.42 mm 软组织反例，拒绝 03 early 的 298 个硬命中。04 close 的像素中位优于 width，仍淘汰。历史筛选使用夹具 12 mm 软阈与零不确定度占位，02 读鞋帮列。旧表缺完整资格台账和独立前景表，保留 warnings。旧选中方案为重建输入，未重新裁定优胜者。",
        f'- 局部含缝外各一段，{w["plans"]["local"]["expected_samples"]:,} 计划点。全片 {w["plans"]["full"]["expected_samples"]:,} 计划点。F48495–48497 为 120 ms，需 1,200 步。旧固定 400 步的最长间距 0.3 ms，旧实扫 {w["historical_grid"]:,} 点。两种 verify 均返回待审，尚无与新网格匹配的实扫证据。',
        "",
        "## 2　刘雨萱 SP",
        "",
        f'- {l["counts"]["layers"]:,} 层、5,273 PTS、4,398 次独立曝光、4,394 状态。读取全层 parts.csv，以 S058 的存档前景表核验反向入队。F37549，PTS 1251633，右踝置信度 {l["confidence"]}，漏区 3,381 px，P90 为 120.4 px。该处双鞋并集和同脚间隙都从 117.3 降到 0 px，可见间隙 118.07→0 px。逐一检查 {l["paired_rows"]} 组并集与同侧值，其中 {l["different_gaps"]} 组不同。另用合成反例检查并集为零而同侧失配。历史缺测区域不填零。',
        f"- rate15→roll16 后，glide19 的父摘要锁在 roll16，排除了 lift17 和 depth18。随后逐代至 glide22。按姿态/速度计，{alt}。按各版清单独立定界，域外两字段精确相等，既有其他共同字段和六项观测时钟字段保持。glide22 的 09 留父版。",
        "",
        "## 3　冈田芽衣 SP",
        "",
        f'- v6→v7 的 04 在姿态邻段外出现 {len(k["v7"]["genuine_extra"])} 段真实 Hermite 差分。单独将 F70463–70466 的存档桥段拼回 v6，姿态变动 0，受影响左索引 1875–1877。v8 未发现新的邻段外变化。',
        f'- 09+01 共 {k["joint_pairs"]} 个不同组合，存档唯一选择为 pace + guard。10–14 均留 v7。13 在各次曝光完全重合，其他还涉及穿冰、双刀同时离冰及支撑证据不足。无独立物理反证时禁止靠曝光等价强选。具体原始理由见 JSON。',
        "",
        "## 4　BATH SP",
        "",
        f'- v3→v4、v4→v5 在姿态邻段外分别多 {len(b["v4"]["extra"])}、{len(b["v5"]["extra"])} 段。全部为等价细分。共同网格端值差上限 {max(t["extra_abs"] for t in (b["v4"],b["v5"])):.3g}，一阶导数差分别为 {b["v4"]["extra_rate"]:.3g}、{b["v5"]["extra_rate"]:.3g} /s。夹具容差 1e-12 和 1e-10 /s。',
        "- 五轮按组和候选名核销，70+37+30+25+10=172，减 6 个不可行，另有 11 个父解，合计 177 行。qa_base 保存 22 个保护窗。TR5 旧审阅目录缺失，已记 warning。未补造最终审阅结论或缺失的候选资格数。",
        "",
        "## 5　安卡拉输入对照",
        "",
        f"- Inga 与 Jessica 原生包均为 1/12800，步长 256 PTS，分别 8,401、8,495 状态。验收网格规划分别为 1,680,001 和 1,698,801 点。两套 v6_exposure_mainline 的 world_fit 走分层运动时钟，coupled_motion 保留原生 PTS。",
        f'- Inga local_refinement_v4.json 登记 {c["expected"][:12]}，实物 {c["actual"][:12]}。配方 6 个掉帧点、观测包 5 个，多出 PTS 521984。Jessica 配方 0 个、观测包 8 个。两案原生父包均能按摘要定位，存在争议的旧重放被阻断。未改时钟或登记。',
        "",
        "## 复核入口与后续",
        "",
        f"- 阶段清单见 [run.json](replay/wang/run.json)。CLI 清单记录命令签名、输入和产物摘要、磁盘门禁、警告及回退父版。结构化实测见 [同名 JSON](phase1_2a_verification.json)。",
        "- 工作树内 docs/local_refinement.md 说明调用方式。下一步以 Window、候选增量、ActionGuard 和 TrialLedger 为边界接入关联、自由腿、接触、纯帧间、上肢及耦合五类生成器。补齐真实物理扫查、人工复核与有独立证据的比较后再讨论节目接管。",
    ]
    if result.get("checks"):
        lines.append("- " + result["checks"])
    return "\n".join(lines) + "\n"


def run_suite():
    if not __debug__:
        raise RuntimeError("Regression assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--checks", help="Optional text from separate checks on this exact worktree")
    args = parser.parse_args()
    repo, data, out = [p.resolve() for p in (args.repo, args.data, args.out)]
    require(
        out.is_relative_to(data / "workbench/tasks") and out.name == "out" and not out.is_relative_to(repo),
        "use a separate workbench output",
    )
    history = out / "replay"
    w = history / "wang"
    w.mkdir(parents=True, exist_ok=True)
    from rinkspace.local_refinement.contracts import SCHEMA

    spec = sha256(SCHEMA)
    require(
        spec == sha256(data / "workbench/tasks/20a/out/local_refinement_spec.json")
        and spec.startswith("7dcdbb482d02"),
        "20a schema",
    )
    report = dict(
        baseline="1e731724",
        schema_sha256=spec,
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
        checks=args.checks,
        fixture=ref(Path(__file__).resolve()),
        physical_sweep="pending",
        registration_change=False,
        wang=wang(repo, data, w),
        liu=liu(repo, data, history),
        okada=okada(data),
        bath=bath(repo, data, history),
        ankara=ankara(repo, data, history),
    )
    report["stages"] = {
        k: dict(exit=v["status"], warnings=v["manifest"]["payload"]["warnings"])
        for k, v in read(w / "run.json")["stages"].items()
    }
    target = out / "phase1_2a_verification"
    markdown = render(report)
    save(target.with_suffix(".json"), report)
    target.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    run_suite()
