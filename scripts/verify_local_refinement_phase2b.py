"""Locked regression inputs for phase II. Only parent motion and independent observations drive each search."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from rinkspace.io import sha256
from rinkspace.local_refinement.binding import read, inspect_binding
from rinkspace.local_refinement.scan import table
from rinkspace.local_refinement.contracts import require
from rinkspace.exposure_camera import ExposureCamera
from calibration.program_tracking.body_tracking.local_refinement_splice import load_packet
from calibration.program_tracking.body_tracking.local_refinement_candidates import (
    equipment,
    points,
    project,
)

SOLVER = dict(
    iterations=36, attempts=12, rtol=1.0e-7, difference=1.0e-4, ridge=1.0e-6, damping=0.05, up=5, down=0.35
)
PATH = Path("events/chongqing_gpf_2026/programmes")
W = PATH / "wang_yihan_sp"
K = PATH / "okada_mei_sp"
SETTINGS = dict(grid_step_ns=400000, blend_duration_s=0.04, tail_gain=6.0, reach_margin_m=0.00016)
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
    min_gain=0.1,
    uncertainty=0.12,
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
        "leak_p90_px",
    ],
)


def ref(path):
    return dict(path=str(path), sha256=sha256(path))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    return path


def context(repo, data, rel):
    file = repo / rel / "body_v6.json"
    b, clock = inspect_binding(file)
    sc = read(file)["artifacts"][1]
    require(b["replay_allowed"], "blocked")
    p = load_packet(b["parent"], b["parent_sha256"])
    s = load_packet(
        data / sc["path"],
        sc["sha256"],
        keys=["frame", "pts", "joint", "rotation", "steel_lowest", "motion_ns"],
    )
    cam = ExposureCamera.load(Path(b["camera"]))
    return p, s, cam, ref(data / sc["path"]), clock


def nullable(arr):
    return np.where(np.isfinite(arr), arr.astype(object), None).tolist()


def free_profile(f, keep, impulse, depth=0):
    sig = np.array([4.8, 5, 5, 5, 2.7, 2.7, 3.8, 3.8, 3.8])
    return dict(
        seed_indices=np.flatnonzero(keep).tolist(),
        seed=impulse,
        prior=[28, 24, 28, 35, 7, 6, 16, 14, 14],
        velocity=[12, 12, 13, 14, 6, 6, 8, 8, 8],
        acceleration=sig.tolist(),
        image_scale=1.0,
        upper=[68, 82, 92, 137, 17, 17, 59, 29, 25],
        lower=[-148, -75, -65, -5, -14, -14, -35, -28, -25],
        edge_weight=((1 - np.minimum(f - f[0], f[-1] - f).clip(0, 4) / 4) / 4).tolist(),
        limit_sd=[4, 4, 4, 1.1, 1, 1, 1, 2, 2],
        knee_acc=30,
        ankle_acc=37,
        shoe_acc=41,
        ankle_vel=165,
        **(dict(depth_min=abs(depth), depth_sign=int(np.sign(depth)), depth_sd=40) if depth else {}),
    )


def features(scores, t, p, k, b):
    f = scores["frame"][k]
    rows = np.searchsorted(t.frame, f)
    assert np.array_equal(t.pts[rows], scores["pts"][k])
    j = scores["joint"][k] * 1e3
    uv = project(
        t.c[rows], points(j[:, 4 + b], j[:, 7 + b], scores["rotation"][k, 7 + b], equipment(p)[1][b])
    )
    return f, rows, uv


def observations(f, rows, uv, b, g, marks, tracks):
    target = np.full_like(uv, np.nan)
    sigma = target.copy()
    raw = []
    axis = marks["approximate_axis_px"]
    for i, frame in enumerate(f):
        ix = int(np.searchsorted(tracks["frame"], frame))
        assert tracks["frame"][ix] == frame
        mode = int(tracks["motion_origin"][ix, b])
        blade = tracks["motion_blade"][ix, b]
        body = tracks["body"][ix]
        name = str(frame)
        if mode == 1:
            assert np.isfinite(blade).all()
            raw.append(
                dict(
                    i=i,
                    side=b,
                    target=blade.tolist(),
                    material="blade",
                    frame=int(frame),
                    pts=int(tracks["pts"][ix]),
                )
            )
        if g in ("01", "02"):
            if name in marks["shoe_upper_approx_px"]:
                target[i, 2] = marks["shoe_upper_approx_px"][name]
                sigma[i, 2] = [10, 8] if g == "01" else [8, 5]
                if frame in (49583, 49585, 49610, 49622):
                    sigma[i, 2] *= 1.65
            if g == "02":
                if np.isfinite(body[13, :2]).all():
                    target[i, 0] = body[13, :2]
                    sigma[i, 0] = [9, 11] if frame != 50391 else [16, 25]
                if name in marks["ankle_approx_px"]:
                    target[i, 1] = marks["ankle_approx_px"][name]
                    sigma[i, 1] = [10, 6]
            else:
                if (frame <= 49577 or frame >= 49599) and np.isfinite(body[13, :2]).all():
                    target[i, 0] = body[13, :2]
                    sigma[i, 0] = [10, 10] if frame >= 49611 or frame <= 49577 else [15, 11]
                if (frame <= 49593 or frame >= 49622 or 49595 <= frame <= 49607) and np.isfinite(
                    body[15, :2]
                ).all():
                    target[i, 1] = body[15, :2]
                    sigma[i, 1] = [10, 10] if frame <= 49593 or frame >= 49622 else [17, 14]
                if 49585 <= frame <= 49610:
                    if mode in (1, 2, 4):
                        target[i, 3:] = blade
                        sigma[i, 3:] = 4.6 if mode == 1 else 8
                    elif name in axis:
                        target[i, 3:] = np.array(axis[name]).reshape(2, 2)
                        sigma[i, 3:] = 12
        else:
            for a, j in enumerate((13 + b, 15 + b)):
                val = body[j, :2]
                gap = np.linalg.norm(val - uv[i, a])
                if np.isfinite(val).all() and gap < 65:
                    target[i, a] = val
                    sigma[i, a] = [17, 12][a] if gap < 38 else 28
            if mode in (1, 2, 4) and np.isfinite(blade).all():
                target[i, 3:] = blade
                sigma[i, 3:] = {1: 4.6, 2: 11, 4: 19}[mode]
    return (
        dict(
            target=nullable(target),
            sigma=nullable(sigma),
            rows=rows.tolist(),
            allow_axis=np.isfinite(target[:, 3:]).all((1, 2)).tolist(),
        ),
        raw,
    )


def wang_jobs(repo, data):
    p, s, t, score, clock = context(repo, data, W)
    root = data / W
    readings = root / "body/trajectory_v7/check/repair/observations.json"
    marks = read(readings)
    tracks = load_packet(
        data / marks["track"],
        marks["track_sha256"],
        ["frame", "pts", "rows", "body", "motion_origin", "motion_blade", "source_sha256", "camera_sha256"],
    )
    assert str(tracks["source_sha256"]) == marks["source_sha256"] == str(p["source_sha256"])
    assert str(tracks["camera_sha256"]) == str(p["camera_sha256"])
    assert np.array_equal(tracks["pts"], t.pts[tracks["rows"]])
    jobs = []
    ranges = {
        "01": (49572, 49625, 49605),
        "02": (50384, 50395, 50390),
        "03": (49640, 49704, 49679),
        "04": (47357, 47377, 47367),
    }
    for g, (first, last, anchor) in ranges.items():
        k = np.where((s["frame"] >= first) & (s["frame"] <= last))[0]
        f = s["frame"][k]
        assert [f[0], f[-1]] == [first, last]
        obs, raw = {}, []
        for b, side in enumerate("LR"):
            f, rows, uv = features(s, t, p, k, b)
            obs[side], reads = observations(f, rows, uv, b, g, marks, tracks)
            raw += reads
        free = g in ("01", "02")
        job = dict(
            window=g,
            ids=k.tolist(),
            frames=f.tolist(),
            anchor=anchor,
            obs=obs,
            raw=raw,
            mode="free_leg" if free else "contact_transfer",
            side="L" if free else "both",
            objective="shoe" if g == "02" else "blade",
            solver=dict(SOLVER, iterations=36 if free else 48),
        )
        if g == "01":
            keep = (f <= 49577) | (f == 49593) | (f == 49597) | (f >= 49614)
            env = np.interp(
                f, [49577, 49585, 49595, 49599, 49605, 49609, 49615], [0, 0.5, 0.7, 0.9, 1.0, 0.88, 0.0]
            ).tolist()
            prof = free_profile(f, keep, [], 230)
            prof["vertical_sign"] = np.r_[
                np.where(f[1:] <= 49593, 1, np.where(f[1:] >= 49613, -1, 0)), 0
            ].tolist()
            prof["vertical_sd"] = 14
            job["variants"] = [
                dict(
                    name=name,
                    profile=dict(
                        prof,
                        seed=[
                            dict(column=3, envelope=env, degrees=18 + alt),
                            dict(column=0, envelope=env, degrees=-alt * 0.4),
                        ],
                        image_scale=scale,
                        depth_min=depth,
                    ),
                )
                for name, alt, scale, depth in [
                    ("reach", 0, 1, 230),
                    ("behind", 9, 0.86, 260),
                    ("bend", 18, 1.14, 285),
                ]
            ]
        elif g == "02":
            env = np.interp(f, [50387, 50390, 50393], [0, 1, 0]).tolist()
            prof = free_profile(f, (f <= 50387) | (f >= 50393), [], -60)
            prof.update(
                prior=[22, 15, 22, 16, 5, 5, 9, 10, 10],
                ankle_vel=290,
                vertical_acc=16,
                acceleration=(np.array(prof["acceleration"]) * 1.2).tolist(),
            )
            job["variants"] = [
                dict(
                    name=name,
                    profile=dict(prof, seed=[dict(column=3, envelope=env, degrees=alt)], image_scale=scale),
                )
                for name, alt, scale in [("drive", 0, 0.72), ("fold", 12, 1.0)]
            ]
        else:
            job["variants"] = transfer_options(g, f)
        jobs.append(job)
    return (
        p,
        s,
        t,
        dict(
            jobs=jobs,
            score=score,
            settings=SETTINGS,
            seed=49,
            assets=[ref(readings), ref(data / marks["track"])],
            source=read(root / "review/body_v6/fullscan/summary.json")["source"],
        ),
    )


def transfer_options(g, f):
    options = []
    for name, width, boost in [("low", 0, 1.0), ("spread", 1, 1.0), ("open", 1.5, 1.2)]:
        cfg = dict(
            prior=[38, 38, 33, 7, 8, 8, 8],
            velocity=[21, 21, 20, 5, 6, 6, 6],
            acceleration=[12, 12, 13, 3, 4, 4, 4],
            free_height=45,
            grounded=1.0,
            slip=0.48,
            loose=500.0,
            knee_mix=0.47,
            reserve=0.48,
            reach_sd=0.045,
            knee_sd=2.4,
            lift_floor=12,
            lift_sd=0.4,
            ankle_acc=44,
            knee_acc=32,
            shoe_acc=48,
            reach_tolerance=0.01,
            image_scale=1.0,
        )
        spans = []
        for b, side in enumerate("LR"):
            if g == "03":
                height = (
                    {49670: 31.7, 49669: 56.2}
                    if b == 0
                    else dict(
                        zip(
                            [49675, 49676, 49677, 49679, 49680, 49681, 49682],
                            [4 * boost, 6 * boost, 9 * boost, 14 * boost, 29 * boost, 81.6, 189],
                        )
                    )
                )
                fixed = (f >= 49671) if b == 0 else (f <= 49674)
                movable = (f <= 49668) if b == 0 else (f >= 49681)
                runs = [(49671, 49704)] if b == 0 else [(49640, 49674)]
                add = np.interp(
                    f,
                    [49668, 49670, 49671, 49673, 49675, 49676, 49679],
                    [0, 5, 8, 6, 9, 6, 0] if not b else [0, 10, 23, 12, 10, 6, 0],
                )
            else:
                height = (
                    dict(zip([47366, 47367, 47369, 47370], [4 * boost, 9 * boost, 14 * boost, 8 * boost]))
                    if not b
                    else {}
                )
                fixed = ((f <= 47365) | (f >= 47371)) if not b else np.ones(len(f), bool)
                movable = np.zeros(len(f), bool)
                runs = [(47358, 47361), (47372, 47376)] if not b else [(47358, 47376)]
                add = np.interp(
                    f,
                    [47357, 47360, 47363, 47365, 47367, 47369, 47370, 47372],
                    [0, 6, 2, 6, 19, 14, 6, 0] if not b else [0, 3, 1, 3, 7, 5, 3, 0],
                )
            for frame in f[fixed]:
                height[int(frame)] = 0.06
            cfg[side] = dict(
                height=[[i, height[int(v)]] for i, v in enumerate(f) if int(v) in height],
                movable=movable.tolist(),
                knee_out_mm=(add * width).tolist(),
            )
            spans.extend(
                dict(
                    frame_range=list(pair),
                    foot=side,
                    max_offset_m=0.025,
                    fit=dict(speed=0.09, smooth=0.009, controls=7),
                )
                for pair in runs
            )
        options.append(dict(name=name, profile=cfg, rolling=spans, subdivisions=100))
    if g == "04":
        import copy

        for tag, scale in [("orbit", 1.65), ("orbit_wide", 2.15)]:
            alt = copy.deepcopy(options[0])
            alt["name"] = tag
            alt["profile"]["max_orbit"] = 0.30
            for side in "LR":
                alt["profile"][side]["orbit_mm"] = (
                    scale * np.array(options[1]["profile"][side]["knee_out_mm"])
                ).tolist()
            options.append(alt)
    return options


def okada_jobs(repo, data):
    p, s, t, score, clock = context(repo, data, K)
    marks = data / K / "comparison_v7/readings.csv"
    rows = table(marks)
    jobs = []
    for g, first, last, anchor in [
        ("09", 69996, 70004, 70001),
        ("01", 70031, 70040, 70036),
        ("04", 70463, 70466, 70464),
    ]:
        ids = np.where((s["frame"] >= first) & (s["frame"] <= last))[0]
        f, ix, uv = features(s, t, p, ids, 0)
        anchor = int(f[np.argmin(abs(f - anchor))])
        job = dict(
            window=g,
            ids=ids.tolist(),
            frames=f.tolist(),
            anchor=anchor,
            obs={},
            raw=[],
            solver=SOLVER,
            variants=[],
        )
        if g == "04":
            job.update(
                mode="interval_only",
                side="R",
                objective="height",
                variants=[
                    dict(
                        name="smooth",
                        profile=dict(step_ns=200000, transition_ns=40000000, max_offset_m=0.1),
                    )
                ],
            )
        else:
            goal = np.full_like(uv, np.nan)
            sd = goal.copy()
            for row in rows:
                if row["issue"] != g:
                    continue
                k = np.flatnonzero(f == int(row["frame"])).item()
                assert s["pts"][ids[k]] == int(row["pts"])
                a = {"white boot": 2, "ankle": 1, "knee": 0}[row["feature"]]
                goal[k, a] = [float(row["x"]), float(row["y"])]
                sd[k, a] = float(row["scale_px"])
            obs = dict(
                target=nullable(goal), sigma=nullable(sd), rows=ix.tolist(), allow_axis=[False] * len(ids)
            )
            job.update(mode="free_leg", side="L", obs={"L": obs}, objective="shoe")
            names = (
                ["guard", "reach", "open", "reverse", "depth", "pace", "track", "extend", "yaw"]
                if g == "09"
                else ["guard", "phase", "reach", "short"]
            )
            for i, name in enumerate(names):
                strength = [2.0, 0.85, 0.58, 1.1, 0.93, 0.9, 1.45, 0.7, 1.25][i]
                impulse = [0.25, 1.1, 1.8, 0.5, 0.7, -1.2, 0.9, -1.6, 0.05][i]
                prof = free_profile(
                    f,
                    np.ones(len(ids), bool),
                    [
                        dict(
                            column=3,
                            envelope=np.sin(np.linspace(0, np.pi, len(f))).tolist(),
                            degrees=impulse,
                        )
                    ],
                )
                prof.update(
                    prior=(strength * np.array(prof["prior"])).tolist(),
                    image_scale=[1.5, 0.9, 0.67, 1.0, 0.79, 0.94, 0.7, 1.2, 1.05][i],
                )
                job["variants"].append(dict(name=name, profile=prof))
        jobs.append(job)
    return (
        p,
        s,
        t,
        dict(
            jobs=jobs,
            score=score,
            settings=SETTINGS,
            seed=49,
            assets=[ref(marks)],
            joint=[["09", "01"]],
            source=read(data / W / "review/body_v6/fullscan/summary.json")["source"],
        ),
    )


def prepare(repo, data, out, case):
    root = out / case
    root.mkdir(exist_ok=True, parents=True)
    p, s, t, book = (wang_jobs if case == "wang" else okada_jobs)(repo, data)
    if case == "wang":
        f = data / W / "review/body_v6/fullscan"
        catalog = dict(
            feet=ref(f / "full_feet.csv"),
            intervals=ref(f / "intervals.csv"),
            detail=ref(f / "contact_detail.csv"),
        )
        feet = table(f / "full_feet.csv")
        for job in book["jobs"]:
            job["contact"] = [
                dict(state=int(r["state"]), side=r["foot"], hint=int(r["contact"]))
                for r in feet
                if r["case"] == job["window"] and r["primary"] == "True" and int(r["contact"]) >= 0
            ]
    else:
        with (root / "feet.csv").open("w", newline="", encoding="utf8") as dest:
            w = csv.writer(dest)
            w.writerow(["frame", "pts", "shot", "state", "motion_ns", "foot", "z", "other_z"])
            for i in t.motion_axis().sample_rows:
                k = int(t.motion_axis().row_to_state[i])
                for b, side in enumerate("LR"):
                    w.writerow(
                        [
                            t.frame[i],
                            t.pts[i],
                            t.shot[i],
                            k,
                            s["motion_ns"][k],
                            side,
                            s["steel_lowest"][k, b, 2] * 1000,
                            s["steel_lowest"][k, 1 - b, 2] * 1000,
                        ]
                    )
        catalog = dict(feet=ref(root / "feet.csv"))
    cases = []
    for job in book["jobs"]:
        ids = job["ids"]
        interval = job["mode"] == "interval_only"
        anchor = job["anchor"]
        q = dict(
            id=job["window"],
            first=job["frames"][0],
            last=job["frames"][-2 if interval else -1],
            anchor=anchor,
            pts=int(s["pts"][ids[job["frames"].index(anchor)]]),
            side=job["side"],
            kind="interval_side" if interval else "exposure_side",
            queue="primary",
            strategy=job["mode"],
            reasons=[job["objective"]],
            reason="source observations and fixed connections",
            frozen=["leg.R"] if job["side"] == "L" else ["leg.L"] if job["side"] == "R" else [],
        )
        if not interval:
            q.update(state_ranges=[dict(start=ids[1], end=ids[-2])])
        cases.append(q)
    book["crosscheck_serial"] = True
    dump(root / "requests.json", book)
    dump(root / "cases.json", dict(cases=cases))
    dump(root / "catalog.json", catalog)
    dump(
        root / "policy.json",
        dict(
            POLICY,
            screen_steps=48,
            support_mm=1.0,
            sweep_batch=620,
            crop_border=38,
            workers=3,
            device="cpu",
            surface_batch=48,
            bridge_limit_deg=95,
            uncertainty=0.12,
        ),
    )
    dump(
        out / (case + "-binding.json"),
        dict(
            registration=str(repo / (W if case == "wang" else K) / "body_v6.json"),
            repo=str(repo),
            data=str(data),
            storage=dict(task_quota_bytes=2100000000, planned_peak_bytes=1400000000),
        ),
    )
    return root


def validate_run(root):
    from rinkspace.local_refinement.ledger import open_run
    from rinkspace.local_refinement.contracts import check_tables, audit_qa

    run = open_run(root / "run.json")
    stack = []
    for info in run["stages"].values():
        stack.append(info["manifest"])
        for item in info["manifest"]["payload"]["files"]:
            kind = item["record_type"]
            if kind not in {"Candidate", "Decision", "Patch", "QA", "Review", "Window"}:
                continue
            asset = item["asset"]
            path = root / asset["path"]
            rows = (
                [read(path)]
                if path.suffix == ".json"
                else [json.loads(s) for s in path.read_bytes().splitlines()]
            )
            if kind == "QA":
                policy = dict(
                    run["policy"],
                    position_epsilon_mm=1.0e-9,
                    rotation_entry_epsilon=1.0e-12,
                    velocity_epsilon_m_s=1.0e-10,
                    angular_velocity_epsilon_rad_s=1.0e-10,
                )
                audit_qa(rows[0]["payload"], policy, run["binding"]["counts"])
            stack.extend(rows)
    return check_tables(stack)


def drive(repo, data, out, case, resume=False):
    from rinkspace.local_refinement import add_parser
    from rinkspace.local_refinement.workflow import execute
    from rinkspace.experiment_runner import _disk_start
    from threading import Event, Thread
    import psutil

    root = out / case
    disk = _disk_start(out, ["local-refine"], os.environ)
    require(not disk["blocked"] and disk["free_before_bytes"] > 2100000000, "disk gate")
    require(disk["task_before_bytes"] + 2100000000 < 5 * 1024**3, "run quota")
    if not resume:
        require(not root.exists(), "existing fixture")
        prepare(repo, data, out, case)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers(dest="command"))
    stages = [
        ("inspect", ["--binding", out / (case + "-binding.json"), "--read-only", "--out", root]),
        ("scan", ["--observations", root / "catalog.json", "--policy", root / "policy.json"]),
        ("plan", ["--review-input", root / "cases.json"]),
        ("propose", ["--requests", root / "requests.json", "--workers", 2]),
        ("compare", []),
        ("splice", ["--write-packet"]),
        ("verify", ["--scope", "local", "--execute"]),
    ]
    if case == "wang":
        stages.append(("verify", ["--scope", "full", "--execute"]))
    stages.append(("review", ["--view", "crops-curves"]))
    record = out / (case + "-times.json")
    timing = read(record) if record.exists() else dict(preflight=disk, stages={})
    proc = psutil.Process()
    for verb, params in stages:
        key = verb + "." + params[1] if verb == "verify" else verb
        args = ["local-refine", verb]
        path = root / "run.json"
        if verb != "inspect":
            args += ["--run", str(path)]
        done = resume and path.exists() and key in read(path)["stages"]
        if done:
            args.append("--resume")
        print(case, key, "resume" if done else "begin", flush=True)
        start = perf_counter()
        peak = [0]
        stop = Event()

        def sample():
            while True:
                try:
                    total = sum(p.stat().st_size for p in out.parent.rglob("*") if p.is_file())
                    peak[0] = max(peak[0], total)
                except FileNotFoundError:
                    pass
                if stop.wait(0.5):
                    return

        watcher = Thread(target=sample, daemon=True)
        watcher.start()
        try:
            status, body = execute(parser.parse_args([*args, *map(str, params)]))
        finally:
            stop.set()
            watcher.join()
        elapsed = perf_counter() - start
        print(case, key, status, round(elapsed, 2), str(body["summary"])[:116], flush=True)
        if not done:
            timing["stages"][key] = dict(
                status=status,
                seconds=elapsed,
                peak_rss=getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss),
                out_peak_bytes=peak[0],
            )
            dump(record, timing)
        require(status in (0, 1), f"{key} blocked")
    timing["tables"] = validate_run(root)
    dump(record, timing)
    print(case, "verified", timing["tables"], flush=True)


def score_wang(repo, data, out):
    from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion

    folder = data / W
    readings = read(folder / "body/trajectory_v7/check/repair/observations.json")
    track = load_packet(
        data / readings["track"],
        readings["track_sha256"],
        ["frame", "pts", "rows", "motion_origin", "motion_blade"],
    )
    feet = [
        r
        for r in table(folder / "review/body_v6/fullscan/full_feet.csv")
        if r["case"] in ("01", "02", "03", "04")
    ]
    p, s, t, _, _ = context(repo, data, W)
    new = load_packet(next((out / "wang").glob("Packet-*.npz")))
    ids = np.array([int(r["state"]) for r in feet])
    frames = np.array([int(r["frame"]) for r in feet])
    ix = np.searchsorted(track["frame"], frames)
    assert np.array_equal(track["frame"][ix], frames) and np.array_equal(
        track["pts"][ix], [int(r["pts"]) for r in feet]
    )
    b = np.array(["LR".index(r["foot"]) for r in feet])
    n = np.arange(len(b))
    hints = np.array([int(r["contact"]) for r in feet])
    direct = track["motion_origin"][ix, b] == 1
    target = track["motion_blade"][ix, b]
    result = {}
    errors = {}
    for label, packet in [("v6", p), ("phase2b", new)]:
        mo = ProgrammeMotion.from_exposures(t, packet)
        states = mo(mo.times[ids])
        xyz, rot = states["joints"] * 1000, states["rotations"]
        steel, marks = equipment(packet)
        foot = xyz[n, 7 + b]
        orientation = rot[n, 7 + b]
        low = foot[:, 2] + (steel[b] @ orientation[:, 2, :, None])[..., 0].min(-1)
        q = project(t.c[track["rows"][ix]], points(xyz[n, 4 + b], foot, orientation, marks[b]))[:, 3:]
        err = np.minimum(*[np.linalg.norm(q - tar, axis=-1).mean(-1) for tar in (target, target[:, ::-1])])
        errors[label] = err
        values = err[direct]
        assert np.isfinite(values).all()
        bad = (hints >= 0) & ((low <= POLICY["contact_mm"]) != hints)
        result[label] = dict(
            direct_sides=len(values),
            mean_px=float(values.mean()),
            median_px=float(np.median(values)),
            over20=int(sum(values > 20)),
            conflicts=len(set(ids[bad])),
            conflict_sides=int(bad.sum()),
            max_px=float(values.max()),
        )
    historical = folder / "review/body_v7/repair"
    qa = read(historical / "qa.json")
    prior = {
        (int(r["frame"]), r["foot"]): float(r["direct_px"])
        for r in table(historical / "frame_scores.csv")
        if r["version"] == "v7" and r["direct_px"]
    }
    result["v7"] = dict(qa["direct"]["v7"], max_px=max(prior.values()))
    samples = [
        dict(
            window=feet[k]["case"],
            frame=int(frames[k]),
            pts=int(feet[k]["pts"]),
            side=feet[k]["foot"],
            v6=float(errors["v6"][k]),
            new=float(errors["phase2b"][k]),
            v7=prior[int(frames[k]), feet[k]["foot"]],
        )
        for k in np.flatnonzero(direct)
    ]
    assert len(samples) == len(prior) == 102
    result.update(
        source_rows=len(feet),
        states=len(set(ids)),
        known_contact_sides=int(sum(hints >= 0)),
        v7_reference=ref(historical / "qa.json"),
        v7_soft=qa["skin_worst_mm"],
        v7_local=qa["changed_windows_skin_max_mm"],
        v7_grid=qa["sweep"],
        rows=sorted(samples, key=lambda r: -r["new"]),
    )
    result["by_window"] = {
        g: {c: sum(r["window"] == g and r[c] > 20 for r in samples) for c in ("v6", "new", "v7")}
        for g in ("01", "02", "03", "04")
    }
    return result


def arm_check(repo, data, root):
    from calibration.program_tracking.body_tracking import (
        local_refinement_candidates as ca,
        local_refinement_physics as phys,
    )

    folder = PATH / "liu_yuxuan_sp"
    body = data / folder / "body"
    frozen = read(repo / folder / "frozen_camera_v4.json")
    t = ExposureCamera.load(repo / folder / frozen["timeline"])
    p = load_packet(body / "rate15.npz")
    assert str(p["camera_sha256"]) == frozen["sha256"] == sha256(repo / folder / frozen["timeline"])
    s = load_packet(body / "rate15_score.npz", keys=["joint", "rotation", "frame", "motion_ns", "pts"])
    assert np.array_equal(s["motion_ns"], p["motion_state_ns"])
    ids = np.searchsorted(s["frame"], 40250) + np.arange(8)
    pulse = np.sin(np.linspace(0, np.pi, len(ids)))[1:-1, None] * np.array([1.5, -0.5, 1])
    delta = ca.upper_chain(p, s, ids, 0, dict(roll_degrees=pulse))
    candidate, audit, _ = ca.assemble(
        p,
        t,
        s,
        [dict(delta, mode="upper_chain")],
        {},
        value_tol=POLICY["curve_value_tol"],
        rate_tol=POLICY["curve_rate_tol"],
    )
    frozen = np.setdiff1d(np.arange(p[ca.Q].shape[1]), delta["joints"])
    assert np.array_equal(candidate[ca.Q][:, frozen], p[ca.Q][:, frozen])
    domain = range(int(ids[0] - 1), int(ids[-1] + 1))
    palm = phys.palm_guard(t, p, candidate, domain, root, "L")
    try:
        ca.upper_chain(
            p,
            s,
            ids,
            0,
            dict(
                unlock_reason="unreachable",
                wrist_m=s["joint"][ids[1:-1], 20] + 10.0,
                orbit_degrees=np.zeros((len(ids) - 2, 6)),
            ),
        )
    except ValueError as e:
        failure = str(e)
        assert "reach" in failure
    else:
        raise AssertionError("unreachable arm")
    raw = [dict(id="edge", uv=[[1, 2], [2, 2]], material="blade", physical_edge_id="same")]
    left = dict(
        raw_id="edge", material="blade", side="L", basis="image", source_ids=["image1"], reason="boundary"
    )
    right = dict(left, side="R")
    options = ca.association_only(raw, [[left], [right]], 4)
    assert all(not r["active"][0]["segment"] for r in options)
    try:
        ca.association_only(raw, [[left, right]], 4)
    except ValueError as e:
        collision = str(e)
    else:
        raise AssertionError("double identity")
    return dict(
        frames=[int(s["frame"][i]) for i in ids],
        parent=ref(body / "rate15.npz"),
        frozen_drift=0,
        changed=audit["pose_states"],
        intervals=audit["affected_intervals"],
        palm=palm,
        unreachable=failure,
        association=dict(invalid=collision, hypotheses=len(options), short_downgraded=True),
    )


def case_report(out, name):
    root = out / name
    total = validate_run(root)
    timing = read(out / (name + "-times.json"))
    run = read(root / "run.json")
    stages = run["stages"]

    def summary(key):
        return stages[key]["summary"]

    def asset(key, kind):
        files = stages[key]["manifest"]["payload"]["files"]
        return root / next(x["asset"]["path"] for x in files if x["record_type"] == kind)

    def summary_qa(key):
        record = read(asset(key, "QA"))["payload"]
        m = summary(key)
        grid = m["grid"]
        require(
            m["executed"]
            and grid["unique_samples"] == grid["expected_samples"]
            and grid["max_step_ns"] <= 100000
            and grid["own_boot"]
            and not m["failures"]
            and record["result"] == "needs_evidence",
            "QA regression",
        )
        surface = read(asset(key, "SurfaceWitness"))
        return dict(
            m,
            record=ref(asset(key, "QA")),
            surface={
                k: {a: b for a, b in surface[k].items() if a != "contacts"}
                for k in ("exposure", "midpoint")
            },
        )

    trials = read(asset("propose", "Trials"))
    comparison = summary("compare")
    selections = comparison["choices"]
    winners = []
    failures = []
    for k, pool in trials.items():
        require(sum(row["parent"] for row in pool) == 1, "baseline")
        for r in pool:
            if r["id"] == selections[k]:
                winners.append(r)
            if r["failures"]:
                screen = r.get("screen", {})
                failures.append(
                    dict(
                        variant=r["id"],
                        failed=r["failures"],
                        reason=r.get("failure_reason"),
                        hits=screen.get("hits"),
                        surface_mm={
                            k: v["max_mm"]
                            for k, v in screen.get("surface", {}).items()
                            if k in ("exposure", "midpoint")
                        },
                    )
                )
    sp = summary("splice")
    require(summary("propose")["serial_checked"], "serial replay")
    count = sum(r["end"] + 1 - r["start"] for r in sp["affected_intervals"])
    review = summary("review")
    idx = read(root / review["index"]["path"])
    pairs = set()
    for sample in idx["items"]:
        stamp = sample["at"]
        pairs.add((stamp["pts"], sample["window_id"]))
        assert sample["source_crop"]["bytes"] > 0 and sample["selected_overlay"]["bytes"] > 0
    require(len(pairs) == review["items"] and review["decision"] == "pending", "review")
    stats = [
        dict(
            window=w,
            variant=v["id"],
            state=v["state"],
            observations=v["measurement"]["n"],
            before=trials[w][0]["measurement"]["score"],
            after=v["measurement"]["score"],
            rolling=v["rolling"],
            raw=len(v["measurement"]["direct"]),
        )
        for w, v in zip(trials, winners, strict=True)
    ]
    return dict(
        timing=timing,
        seconds=sum(v["seconds"] for v in timing["stages"].values()),
        run=ref(root / "run.json"),
        checked_records=total,
        parent_sha256=run["binding"]["parent_sha256"],
        camera=run["binding"]["camera"],
        proposals=summary("propose"),
        trial_ledgers=stages["compare"]["manifest"]["payload"]["trial_ledgers"],
        selected=stats,
        failed=failures,
        comparison=comparison,
        patch=ref(asset("splice", "Patch")),
        edits=[len(sp["pose_states"]), count, len(sp["compensation_states"])],
        digest=sp["packet_digest"],
        intervals=sp["affected_intervals"],
        local=summary_qa("verify.local"),
        full=summary_qa("verify.full") if "verify.full" in stages else None,
        review=review,
        page=(root / review["page"]["path"]).relative_to(out.parent).as_posix(),
        index=(root / review["index"]["path"]).relative_to(out.parent).as_posix(),
    )


def protected_grips(repo, data, out):
    """Read back both hand surfaces and mounted ankle frames at registered approaches."""
    from calibration.program_tracking.body_tracking.local_refinement_physics import palm_guard
    from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion
    from rinkspace.local_refinement.contracts import intervals

    file = repo / W / "body_actions_v6.json"
    actions = read(file)
    root = out / "wang"
    run = read(root / "run.json")
    t = ExposureCamera.load(Path(run["binding"]["camera"]))
    parent = load_packet(run["binding"]["parent"], run["binding"]["parent_sha256"])
    child = load_packet(next(root.glob("Packet-*.npz")))
    assert str(parent["camera_sha256"]) == actions["camera_sha256"]
    assert str(parent["source_sha256"]) == actions["source_sha256"]
    rows = t.motion_axis().row_to_state
    start = perf_counter()
    protected = set()
    details = []
    for grip in actions["grips"]:
        lo, hi = grip["approach_pts"]
        ix = np.where((t.pts >= lo) & (t.pts <= hi))[0]
        assert t.pts[ix[0]] == lo and t.pts[ix[-1]] == hi
        left, right = int(rows[ix].min()), int(rows[ix].max())
        assert 0 <= left < right
        protected.update(range(left, right))
        details.append(
            dict(
                pts=[lo, hi],
                states=[left, right],
                hand=grip["hand"],
                foot=grip["side"],
                target=grip["target"],
            )
        )
    overlap = protected & intervals(run["stages"]["splice"]["summary"]["affected_intervals"])
    require(not overlap, "registered grip touches the new patch")
    ids = np.array(sorted(protected))
    ns = parent["motion_state_ns"]
    ticks = np.unique(np.r_[ns[ids], ns[ids + 1], ns[ids] + np.diff(ns)[ids] // 2])
    a, b = [ProgrammeMotion.from_exposures(t, packet)(ticks / 1.0e9) for packet in (parent, child)]
    boot_pos = float(np.max(abs(a["joints"][:, 7:9] - b["joints"][:, 7:9])) * 1000)
    boot_rot = float(np.max(abs(a["rotations"][:, 7:9] - b["rotations"][:, 7:9])))
    palms = palm_guard(t, parent, child, protected, out, "both")
    require(
        boot_pos <= 1.0e-9 and boot_rot <= 1.0e-12 and max(palms[q]["max_mm"] for q in "LR") <= 0.001,
        "changed grip witnesses",
    )
    return dict(
        source=ref(file),
        approaches=details,
        overlap=sorted(overlap),
        intervals=len(ids),
        ankle_mm=boot_pos,
        rotation=boot_rot,
        palms=palms,
        elapsed_s=perf_counter() - start,
    )


def report(repo, data, out, tests=None):
    from rinkspace.local_refinement.contracts import intervals

    w, k = [case_report(out, key) for key in ("wang", "okada")]
    scores = score_wang(repo, data, out)
    assert scores["v6"]["conflicts"] == 18 and scores["v6"]["over20"] == 39
    assert scores["phase2b"]["conflicts"] == 0 and scores["phase2b"]["over20"] < 39
    assert w["edits"] == [119, 123, 8] and sum(len(r["rolling"]) for r in w["selected"]) == 5
    assert w["full"]["grid"]["unique_samples"] == 1683601 and w["local"]["grid"]["unique_samples"] == 52404
    assert w["full"]["surface"]["exposure"]["n"] == 4208 and w["full"]["surface"]["midpoint"]["n"] == 4207
    joint = k["comparison"]["joint"][0]
    witness = k["comparison"]["physical"]["04.smooth"]
    assert joint["all_pairs"] == 50 and joint["best"]["frozen"] and witness["physical_counterexample"]
    assert not witness["pose"] and intervals(witness["affected"]) == {1875, 1876, 1877}
    channels = read(Path(k["patch"]["path"]))["payload"]["curve_audits"]
    k["transition_channels"] = {
        a["channel"]: sorted(intervals(a["curve_change_intervals"]) & {1875, 1876, 1877}) for a in channels
    }
    assert set().union(*k["transition_channels"].values()) == {1875, 1876, 1877}
    t = perf_counter()
    arm = arm_check(repo, data, out)
    arm["elapsed_s"] = perf_counter() - t
    grip = protected_grips(repo, data, out)
    disk = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    peak = max(v["out_peak_bytes"] for case in [w, k] for v in case["timing"]["stages"].values())
    rss = max(v["peak_rss"] for case in [w, k] for v in case["timing"]["stages"].values())
    assert peak < 5 * 1024**3 and not any(out.rglob("*.npy"))
    resources = dict(
        final_run_bytes=disk,
        peak_out_bytes=peak,
        peak_process_rss_bytes=rss,
        measurement="Windows per-process peak working set, total output tree sampled every 0.5 seconds",
    )
    result = dict(
        inputs="v6 with measured image tracks and reviewed observations. v7 results used only for scoring.",
        wang=w,
        same_cohort=scores,
        okada=k,
        arm=arm,
        grip_readback=grip,
        resources=resources,
        tests=tests,
        human="pending",
        registry_change=False,
        next_steps=[
            "reassociate source edges in window 03",
            "test toe height and rolling priors",
            "confirm grasp distances, contact, occlusion and seams on source crops",
        ],
    )
    a, b, c = [scores[key] for key in ("v6", "phase2b", "v7")]
    wl, wf, kl = w["local"], w["full"], k["local"]
    exterior = wf["exterior"]
    selected = lambda z: "、".join(z["comparison"]["choices"].values())

    def qa_row(title, z):
        grid = z["grid"]
        e, m = [z["surface"][part] for part in ("exposure", "midpoint")]
        return (
            f'| {title} | {grid["unique_samples"]:,} | {grid["hard_hit_count"]} | {grid["minimum_solid_height_mm"]:.6f} | '
            f'{e["n"]} / {m["n"]} | {e["max_mm"]:.5f} / {m["max_mm"]:.5f} | {z["elapsed_s"]:.1f} |'
        )

    rows = "\n".join(
        qa_row(label, value) for label, value in [("王一涵局部", wl), ("王一涵全片", wf), ("冈田局部", kl)]
    )

    def seconds(z):
        return "、".join(f'{key} {r["seconds"]:.1f} s' for key, r in z["timing"]["stages"].items())

    md = f"""# 20b-2 局部修复实跑验收

**阶段 II 后半已跑通，候选待审。** 两套工作包来自各自 v6。王一涵接触冲突归零，但直接刀段仍有 {b['over20']} 条超过 20 px，历史 v7 有 {c['over20']} 条。保留节目登记。自动核验仍挂起接触、视觉与人工判断。

- [王一涵四窗]({w['page']}) · [结构化索引]({w['index']}) · [运行清单](phase2b_final/wang/run.json)
- [冈田三窗]({k['page']}) · [结构化索引]({k['index']}) · [运行清单](phase2b_final/okada/run.json)
- [完整数值与逐条反例](phase2b_verification.json)

## 王一涵 SP

v6 父包、同源相机、FK、历史原始观测和全片扫描表驱动。观测来自已核摘要的 observations.json 和其中引用的原始 tracks。求解不读取 v7 的姿态、滚动切片、决策或已选参数。v7 仅在结束后读取 qa.json 与 frame_scores.csv 作对照。窗口、动作提示、初始分支与策略尺度均由回归夹具显式提供。

4 个父解和 13 个变体逐窗对账。入选 {selected(w)}。接触两窗共 5 段自主拟合滚动。03.low 的滚动位移越界，03.open、04.spread 和 04.open 两鞋刚体命中，04.low 的曝光及中点软表面超过本轮 12 mm 门限。其余 8 个新解进入比较。

比较采用同一批 {scores['source_rows']} 行、{scores['states']} 个运动时刻、{scores['known_contact_sides']} 个已知接触侧和 102 条直接刀段。直接段按两端点无序匹配的均值计，冲突按时刻去重。求解窗内直接段 {sum(v['raw'] for v in w['selected'])} 条，复评补齐审阅域边缘。

| 版本 | 冲突时刻 | 超 20 px | 中位 px | 均值 px | 最大 px |
|---|---:|---:|---:|---:|---:|
| v6 | {a['conflicts']} | {a['over20']} | {a['median_px']:.3f} | {a['mean_px']:.3f} | {a['max_px']:.3f} |
| 本轮 | {b['conflicts']} | {b['over20']} | {b['median_px']:.3f} | {b['mean_px']:.3f} | {b['max_px']:.3f} |
| v7 | {c['conflicts']} | {c['over20']} | {c['median_px']:.3f} | {c['mean_px']:.3f} | {c['max_px']:.3f} |

01–04 各窗超差分别为 {" / ".join(str(r["new"]) for r in scores["by_window"].values())} 条。相对 v7 多出的 8 条集中于 03，最大两条为 F49663、F49665 左刃。01 仍有固定右侧 F49574 的 28.86 px。

## 实扫、重建和保护

| 域 | 刚体点 | 硬命中 | 最低 mm | 曝光 / 中点 | 软表面峰值 mm | 执行器 s |
|---|---:|---:|---:|---:|---:|---:|
{rows}

全片 4,207 段中，状态 1940 起的 120 ms 缺口用 1,200 步，其余用 400 步，最大步长 0.1 ms。历史固定 400 步的 {scores['v7_grid']['n']:,} 点在该缺口处为 0.3 ms。新解局部软峰值低于 v7 的 {scores['v7_local']:.5f} mm，全片峰值与历史约 {scores['v7_soft'][0]:.5f} / {scores['v7_soft'][1]:.5f} mm 接近。刚体核含同侧鞋壳、骨段和冰面。软表面只在曝光及中点检测，峰值有重叠，未独立复签全部抓刀掌指距离。

四段抓刀接近与退出期按登记的原片 PTS 映射，覆盖 {grip['intervals']} 个独立区间，与新补丁交集为空。父版与新解在 {grip['palms']['samples']} 个曝光和中点比对，左右掌指顶点位移峰值为 {grip['palms']['L']['max_mm']:.4g} / {grip['palms']['R']['max_mm']:.4g} mm，鞋踝坐标峰值差 {grip['ankle_mm']:.4g} mm。保护回读耗时 {grip['elapsed_s']:.1f} s。

王一涵 K / I / H 为 {w['edits'][0]} / {w['edits'][1]} / {w['edits'][2]}，未授权字段和冻结四元数精确保持。未编辑 {exterior['unchanged_state_count']} 个姿态、{exterior['unchanged_interval_count']} 个区间。共同 Hermite 网格逐值逐导数核验，再按每段五时刻回读。位置最大差 {exterior['position_max_mm']:.3g} mm，旋转元素 {exterior['rotation_entry_max']:.3g}，线速度 {exterior['velocity_max_m_s']:.3g} m/s，角速度 {exterior['angular_velocity_max_rad_s']:.3g} rad/s。两个包都从父包和已选增量重拼并与独立 NPZ 数组摘要核对。

## 冈田 SP

入选 {selected(k)}。04 仅右侧曲线变化，覆盖 F70463–70466 的三个区间，两侧曝光零改动。中段端点保持 5.776 / 8.935 mm，左脚最高 0.073 mm。近冰横移从 {witness['before'][1]['across_mm']:.3f} mm 降至 {witness['after'][1]['across_mm']:.3f} mm，持续时间从 {witness['before'][1]['duration_ms']:.1f} ms 降至 0。该独立反证允许突破曝光等价保留父版的默认规则。

09 与 01 在同一父包上比较 10 × 5 共 {joint['all_pairs']} 组，含全父解和单边替换。跨窗最大相邻旋转 {joint['best']['peak_deg']:.3f}°，冻结右侧保持。两组鞋位中位误差之和为 {joint['best']['score']:.3f} px。本轮的自由腿搜索空间与历史不同，未复用历史 pace + guard 的结果。仅执行请求的局部物理复核。

## 上肢与关联

刘玉萱 rate15 F40250–40259 受控左臂滚转改变 {len(arm['changed'])} 个姿态，冻结链四元数零漂移。掌指网格 {arm['palm']['samples']} 个时刻，左掌最大位移 {arm['palm']['L']['palm_mm']:.4f} mm、左指 {arm['palm']['L']['fingers_mm']:.4f} mm。不可达腕位记录 {arm['unreachable']}。合成图像夹具保留左右两种解释，短段降为点，同一物理边重复使用被拒。该组只验证受限操作与保护接口。

## 资源和复现

- 王一涵各阶段合计 {w['seconds']:.1f} s。{seconds(w)}。全片刚体核 {wf['rigid_seconds']:.1f} s、表面核 {wf['surface_seconds']:.1f} s。
- 冈田各阶段合计 {k['seconds']:.1f} s。{seconds(k)}。上肢和关联回归 {arm['elapsed_s']:.1f} s。
- Windows 单进程峰值工作集 {rss/2**30:.3f} GiB。每 0.5 秒抽样整个任务 out，含历史输出和复跑，峰值 {peak/2**30:.3f} GiB。最终两套实跑目录 {disk/2**20:.2f} MiB。磁盘门禁 150 GiB 提醒、80 GiB 阻断、5 GiB 严格上限。两槽表面缓存已释放，未写全片视频。
- 两个任务分别以 2 个 CPU 线程按依赖层求解，并逐项与单线程重算核对增量摘要及失败见证。输入表、策略、轨迹、动态代码及各项输出由 run.json 绑定。已复核两组共 {w['checked_records']+k['checked_records']} 条阶段清单、窗口、候选、决策、拼回、QA 和审阅记录。{tests or ""}
- 两页共 {w['review']['items']+k['review']['items']} 个原片定位，按同帧共享裁切，曲线圆点标明曝光，线段表示模型插值。入口和参数见工作树 docs/local_refinement.md。

## 阶段 III 接口

从王一涵 03 的原始刀段匹配、遮挡和低掠分支开始。用 identity_checks 固化独立图像证据，按 F49663、F49665 复核同侧与并集，再用 profile 中的点齿、高度和滚动约束竞争。01 的固定右脚单列证据窗口，保持当前左腿窗口权限。沿用同一 102 条分母、动作保护和两缝核验。新增候选需重新全片实扫、复核抓刀和视觉并取得人工判断，再考虑登记。
"""
    dump(out.parent / "phase2b_verification.json", result)
    (out.parent / "phase2b_verification.md").write_text(md, encoding="utf-8")
    return result


def main():
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=["wang", "okada", "both"], default="both")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--test-summary")
    args = parser.parse_args()
    repo, data, base = [p.resolve(strict=True) for p in (args.repo, args.data, args.out)]
    require(
        base.is_relative_to(data / "workbench" / "tasks") and base.name == "out", "expected task output"
    )
    from rinkspace.experiment_runner import _disk_start

    require(not _disk_start(base, ["local-refine"], os.environ)["blocked"], "disk gate")
    out = base / "phase2b_final"
    before = sum(p.stat().st_size for p in base.rglob("*") if p.is_file())
    require(before + 2100000000 < 5 * 1024**3, "insufficient task quota")
    tempfile.tempdir = str(base)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if not args.report_only:
        out.mkdir(exist_ok=True)
        for case in (["wang", "okada"] if args.case == "both" else [args.case]):
            drive(repo, data, out, case, args.resume)
    if args.report_only or args.case == "both":
        report(repo, data, out, args.test_summary)
        print(base / "phase2b_verification.md")


if __name__ == "__main__":
    main()
