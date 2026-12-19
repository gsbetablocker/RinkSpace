"""Frozen same-address regression gates and source-space explanations of ring conflicts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from . import ptz_ring_check as ring, ptz_visual_check as visual
from .ptz_pixels import people
from .ptz_inputs import digest, frames, read, require
from .ptz_report import csv_file
from .ptz_acceptance import table
from .ptz_audit import save_json
from ..session import ptz_autofit as auto


def inspect_bands(w, f, before, after, rows):
    """Fit the very same raw luma with both initialisations and a common neutral grid.

    Separate a changed sampling footprint/shape prior from real displacement
    of the projected contour. A clipped tip is never promoted to direct evidence.
    """
    require(np.array_equal(before.pts, after.pts), "ring comparison clock")
    wanted = {}
    for row in rows:
        if row["reason"] == "ring_contour":
            for t in range(int(row["first_pts"]), int(row["last_pts"]) + 1, w["step"]):
                wanted[t, row["material"]] = int(row["peak_pts"])
    if not wanted:
        return []
    houses = sorted({name.split(":")[0] for t, name in wanted})
    locations = []
    for c in (before, after):
        grid = ring.contour_grid(f, c, houses)
        locations.append(
            {
                (int(c.pts[i]), f.paths[f.keys[p]]["label"]): (outer, small, big)
                for i, seq in grid.items()
                for p, outer, small, big in seq
            }
        )
    stamps = after.pts
    boxes, clock = people(w, stamps)
    require(np.array_equal(stamps, clock), "ring mask address")
    cfg = visual.policy(w)
    hud = cfg["hud"] if cfg else w["hud"]
    gates = {g["pts"]: g["xy_bounds"] for g in w["gates"]}
    times = sorted({t for t, name in wanted})
    start, last = np.searchsorted(stamps, [times[0], times[-1]])
    results = []
    for offset, planes, _ in frames(w, stamps[start : last + 1]):
        i = start + offset
        t = int(stamps[i])
        hide = [*hud, *boxes[i]] + ([gates[t]] if t in gates else [])
        for key in sorted(k for k in wanted if k[0] == t):
            record = dict(pts=t, material=key[1], peak_pts=wanted[key], cause="insufficient")
            results.append(record)
            if any(key not in m for m in locations) or not boxes[i]:
                continue
            (outer, a, b), (_, x, y) = [m[key] for m in locations]
            sources = []
            for name, small, big in [
                ("prior", a, b),
                ("local", x, y),
                ("shared", (a + x) * 0.5, (b + y) * 0.5),
            ]:
                r = ring.measure_band(planes[0], hide, outer, small, big)
                values = dict(zip(ring.BAND_COLUMNS[2:], r))
                record[name + "_status"] = ring.BAND_REASONS[int(r[0])]
                record[name + "_cx"] = float(big[0])
                record[name + "_clipped"] = bool(big[0] - big[2] < 4 or big[0] + big[2] >= 1916)
                if r[0] != 0:
                    continue
                for field in ("dx", "dy", "arc_dx", "diameter_x", "blur_x", "contrast", "mad"):
                    record[name + "_" + field] = float(values[field])
                sources.append(float(big[0] + values["dx"]))
            record["projection_change"] = float(y[0] - b[0])
            if len(sources) != 3:
                continue
            record.update(
                sampling_change=sources[1] - sources[0],
                common_prior=sources[2] - float(b[0]),
                common_local=sources[2] - float(y[0]),
                scatter=float(np.ptp(sources)),
            )
            require(
                abs(
                    record["local_dx"]
                    - record["prior_dx"]
                    - record["sampling_change"]
                    + record["projection_change"]
                )
                < 1.0e-6,
                "centre decomposition",
            )
            # The original alarm and thresholds stay untouched. Explain its origin separately.
            if record["scatter"] > 3.0:
                record["cause"] = "sampling_sensitive"
            elif abs(record["local_dx"] - record["local_arc_dx"]) > 3.0:
                record["cause"] = "arc_band_disagreement"
            else:
                record["cause"] = "projection_conflict"
    require(len(results) == len(wanted), "incomplete contour investigation")
    return results


def all_columns(path, rows):
    csv_file(path, rows, fields=list(dict.fromkeys(k for r in rows for k in r)) or ["pts"])


def policy(path, dest):
    cfg = read(path.with_name("ptz_protection.json"))
    require(cfg["schema"] == "rinkspace.ptz-protection/1", "protection schema")
    root = dest.parent / cfg["control"]
    for name, sha in cfg["inputs"].items():
        require(digest(root / (name + ".csv")) == sha, "modified frozen comparison " + name)
    return cfg, root


def verify_navigation(cfg, jobs):
    result = []
    for case in cfg["navigation"]:
        w = jobs[case["programme"]][0]
        with np.load(w["out"] / (case["shot"] + "_seed.npz")) as z:
            actual = z.get(case["key"], np.array([], int))
            result.append(dict(case, passed=bool(np.isin(case["pts"], actual)), actual=actual.tolist()))
    return result


def adjudicate_gate(spec, checks):
    """Fail closed on missing exposures, unexplained alarms or a split physical installation."""
    tests = dict(
        complete=checks["complete"],
        same_mount=checks["shared"],
        peak=checks["peak"] <= spec["peak"],
        stable=checks["sustained"] == 0,
        continuous=checks["margin"] >= spec["margin"],
        outside=checks["outside"] == 0 and checks["outside_checked"] == spec["outside_windows"],
        old_readings=checks["restored"] == spec["lost"] and not checks["new_lost"],
        known=all(r["passed"] for r in checks["navigation"]),
        local_veto=all(r["passed"] for r in checks.get("local_replay", ())),
        protected=checks["trusted_worse"] == 0,
        no_new=checks["additional"] == 0,
        addressed=checks["explained"] == spec["wide_windows"],
    )
    return dict(
        tests=tests,
        passed=all(tests.values()),
        release=all(tests.values())
        and not checks["wide"]
        and not checks["all_worse"]
        and not checks["all_new_severe"],
    )


def verify(path, dest, jobs, shots, regressions, repairs, stats):
    from .ptz_comparison import stage_values, replace_camera
    from ..session.ptz_local_zoom import safety, focal_bounds

    cfg, root = policy(path, dest)
    spec = cfg["installation"]
    name, subject = spec["programme"], spec["shot"]
    w, now, _, _ = jobs[name]
    channel = [k for k, r in w["shots"].items() if r["mount"] == spec["mount"]]
    require(len(channel) == spec["shots"] and subject in channel, "changed installation scope")
    legacy = table(root / "severe_origin.csv")
    old = table(root / "unmatched_previous.csv")
    require(
        len(old) == spec["lost"] and all(r["programme"] == name and r["shot"] in channel for r in old + legacy),
        "changed protection controls",
    )
    folder = w["out"] / "upstream" / "protected" / spec["mount"]
    report = read(folder / "comparison.json")
    active = report["affected"][subject]
    source = w["out"] / "automatic"
    series = {}
    rig = None
    bounds = []
    for k in channel:
        series[k] = stage_values(source, k, now["shots"][k], w["print_groups"]["alarm_px"], "final")
        c = replace_camera(w["out"] / "solution" / (k + ".npz"))
        if rig is None:
            rig = c.rig
        require(np.array_equal(rig, c.rig) and len(c.rig) == 57, "inconsistent installed zoom")
        bounds.extend(focal_bounds(c))
    lost = []
    for r in old:
        key = r["reason"], r["material"], int(r["pts"])
        item = series[r["shot"]].get(key)
        if item is not None:
            require(float(r["limit"]) == item[1], "changed reading threshold")
        lost.append(dict(r, restored=item is not None, value=item[0] if item else None))
    csv_file(dest / "protected_readings.csv", lost)
    prior = replace_camera(folder / "original/solution" / (subject + ".npz"))
    final = replace_camera(w["out"] / "solution" / (subject + ".npz"))
    prev = [r for r in regressions if r["comparison"] == "previous_to_final"]
    present = [r for r in prev if r["programme"] == name and r["shot"] in channel]
    fresh = [r for r in present if r["shot"] == subject]
    known = [r for r in legacy if r["shot"] == subject]
    f = auto.field(w)
    details = inspect_bands(w, f, prior, final, known + fresh)
    all_columns(dest / "wide_contours.csv", details)
    history = []
    for r in legacy:

        def intersects(x):
            return (
                all(r[h] == x[h] for h in ("shot", "reason", "material"))
                and int(r["first_pts"]) <= x["last_pts"]
                and x["first_pts"] <= int(r["last_pts"])
            )

        remaining = any(intersects(x) for x in present)
        addr = r["reason"], r["material"], int(r["peak_pts"])
        row = series[r["shot"]].get(addr)
        detail = [d for d in details if d["material"] == addr[1] and d["pts"] == addr[2]]
        cause = detail[0]["cause"] if detail else ""
        history.append(
            dict(
                r,
                remaining=remaining,
                current=None if row is None else row[0],
                cause=cause,
                explained=row is not None and (not remaining or cause not in ("", "insufficient")),
            )
        )
    csv_file(dest / "protected_windows.csv", history)
    shot = next(x for x in shots if x["programme"] == name and x["shot"] == subject)
    require(shot["final_flow_max"] is not None, "no motion readings")
    groups = []
    for case in cfg["windows"]:
        matching = [r for r in repairs if all(r[k] == v for k, v in case.items())]
        require(matching, "missing spatial control")
        groups.append(dict(case, windows=len(matching), status=dict(Counter(r["status"] for r in matching))))
    cross = frozen_pixels(cfg, w, subject, f, final, dest)
    checks = dict(
        peak=shot["final_flow_max"],
        sustained=shot["final_sustained"],
        margin=safety(rig, min(bounds), max(bounds)),
        shared=True,
        outside=len(present) - len(fresh),
        wide=len(fresh),
        outside_checked=sum(x["explained"] for x in history if x["shot"] != subject),
        explained=sum(x["explained"] for x in history if x["shot"] == subject),
        restored=sum(x["restored"] for x in lost),
        new_lost=sum(
            x["previous_to_final_lost"] for x in shots if x["programme"] == name and x["shot"] in channel
        ),
        trusted_worse=active["replay"]["protected_worse"] + cross["worse"],
        all_worse=active["replay"]["all_worse"],
        frozen_pixels=cross,
        response=collect_response(jobs, dest),
        additional=sum(
            not any(
                x["reason"] == r["reason"]
                and x["material"] == r["material"]
                and int(x["first_pts"]) <= r["last_pts"]
                and int(x["last_pts"]) >= r["first_pts"]
                for x in known
            )
            for r in fresh
        ),
        all_new_severe=len(prev),
        navigation=verify_navigation(cfg, jobs),
        local_replay=replay_local_veto(cfg, jobs),
        spatial=groups,
        complete=stats["unattended"]
        and len(jobs) == len(stats["scope"])
        and stats["shots"] == len(table(root / "three_cameras.csv")),
    )
    outcome = dict(checks, **adjudicate_gate(spec, checks))
    save_json(dest / "protection.json", outcome)
    return outcome


def frozen_pixels(cfg, w, k, f, c, dest):
    """Cross-version guard independent of the in-run packets, on all original stations."""
    from ..session.ptz_local_zoom import station_replay
    from . import ptz_replay

    root = w["out"].parent / cfg["control"]
    for key, sha in cfg["subject_proof"].items():
        require(digest(root / key) == sha, "changed prior wide pixels")
    prior = dict(w, out=root, mask=root / "people.npz", solution="solution")
    a, _, base = ptz_replay.packet(prior, k)
    z = ptz_replay.arrays(auto.camera_path(prior, k))
    ptz_replay.reproject(f, a, base, z)
    require(np.array_equal(c.pts, base.pts) and np.array_equal(c.pts[a["frame"]], a["pts"]), "input clock")
    replay = station_replay(f, a, c, z["station"])
    good = abs(z["err"]) < 2.0
    hot = good & (abs(replay["err"]) >= 4.0)
    fields = ["pts", "row", "material", "prior", "after"]
    csv_file(
        dest / "protected_pixels.csv",
        [
            dict(
                pts=int(a["pts"][j]),
                row=int(j),
                material=f.paths[f.keys[a["path"][j]]]["label"],
                prior=float(z["err"][j]),
                after=float(replay["err"][j]),
            )
            for j in np.flatnonzero(hot)
        ],
        fields=fields,
    )
    return dict(total=len(good), trusted=int(good.sum()), worse=int(hot.sum()))


def collect_response(jobs, dest):
    result = []
    for programme, (w, *_) in jobs.items():
        for k in w["shots"]:
            file = w["out"] / "automatic/response" / (k + ".directions.csv")
            if not file.exists():
                continue
            for r in table(file):
                result.append(dict(programme=programme, shot=k, **r))
    csv_file(dest / "projection_conflicts.csv", result, fields=None if result else ["programme", "shot"])
    return dict(Counter(r["outcome"] for r in result))

def replay_local_veto(cfg, jobs):
    """Replay the exact rejected step at its original parent, only after cold reconstruction."""
    from . import ptz_replay as replay
    from .ptz_comparison import replace_camera
    from ..session import ptz_recovery as recovery
    from ..session.ptz_local_zoom import station_replay

    results = []
    for case in cfg.get("window_cases", ()):
        name, k = case["programme"], case["shot"]
        current = jobs[name][0]
        out = current["out"].parent / cfg["window_reference"]
        w = dict(current, out=out, mask=out / "people.npz", closed=True)
        root = out / "automatic"
        f = auto.field(w)
        it = read(root / (k + ".json"))
        a, _, c = replay.packet(dict(w, solution=root / "initial"), k)
        z = replay.arrays(root / "initial" / (k + ".npz"))
        file = root / "windows" / (k + ".units.npz")
        require(digest(file) == case["step"], "changed frozen local step")
        step = replay.arrays(file)
        parent_file = root / it["units"]["incumbent"] / (k + ".npz")
        require(digest(parent_file) == str(step["parent"]) and np.array_equal(step["pts"], c.pts),
                "changed local parent")
        parent = replace_camera(parent_file)
        idx, pairs, _ = auto.shot_flow(w, k, c)
        step["hold"] = recovery.curve.plateaus(recovery.curve.reconstruction_tracks(idx, pairs, c))
        before = dict(r=dict(pts=c.pts), directions=table(root / "response" / (k + ".directions.csv")))
        opposed = recovery.disputed_stations(f, a, before)
        risks = it["trials"]["windows"]["attempts"][-1]["risk_pts"]
        expected = it["trials"]["windows_isolated"]["attempts"][-1]["risk_pts"]
        mask = recovery.maximum_filter1d(np.isin(c.pts, risks), 7)
        cam = recovery.combine_local(c, parent, step, .25 * (1. - recovery.taper(mask, 5)))
        old, new = [station_replay(f, a, v, z["station"])["err"] for v in (parent, cam)]
        cap = np.minimum(abs(z["err"]), abs(old)) + .25
        legacy = (opposed & (abs(new) > cap)) | ((abs(z["err"]) < 2.) & (abs(new) >= 4.))
        pts = c.pts[np.unique(a["frame"][legacy])]
        added = recovery.window_guard(z["err"], old, new, opposed)
        # A tiny real worsening of each existing hazard must still trip the same guard.
        stress = new + np.sign(new) * legacy * .001
        blocked = recovery.window_guard(z["err"], old, stress, opposed)
        change = float(abs(new - old)[legacy].max(initial=0.))
        ok = (len(pts) == case["old_risks"] and np.array_equal(pts, expected)
              and int(legacy.sum()) == case["rows"] and change <= 1.e-8
              and not added.any() and np.array_equal(blocked, legacy))
        results.append(dict(programme=name, shot=k, old_risks=len(pts), rows=int(legacy.sum()),
                            maximum_change=change, introduced=int(added.sum()),
                            worsened_blocked=int(blocked.sum()), passed=bool(ok)))
    return results
