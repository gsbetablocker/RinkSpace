"""In-run witness projections. Historical programme solutions are never solver inputs."""

from __future__ import annotations

from collections import Counter
import numpy as np

from .. import ptz_storage
from ..review import ptz_replay as replay, ptz_visual_check as visual
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file


def fixed_values(state):
    from .ptz_autofit import signals

    return {a: v for a, v in signals(state).items() if a[0] != "row_p95"}


def additional_harm(reference, start, proposal):
    """Protect either branch without counting a pre-existing failure as a repair.

    Distinguish a new loss, new excursion at a previously good address,
    and a further deterioration in a window already worse than the witness.
    """
    issues = []
    for addr, (x, limit) in reference.items():
        if addr not in start:
            continue
        value, old_limit = start[addr]
        require(old_limit == limit, "witness threshold")
        if addr not in proposal:
            if abs(x) >= limit or abs(value) >= limit:
                issues.append((*addr, "lost"))
            continue
        y, new_limit = proposal[addr]
        require(limit == new_limit, "candidate threshold")
        tol = 0.25 if addr[0] in ("flow", "reversal", "drift") else 1.0
        if abs(y) >= limit and abs(y) > abs(value) + 1.e-6:
            if abs(value) < limit and abs(x) < limit:
                issues.append((*addr, "new"))
            elif abs(y) > abs(x) + tol and abs(y) > abs(value) + tol * 0.25:
                issues.append((*addr, "worse"))
    return issues


def witness_rows(f, a, z, c, reliable):
    """Linear factors and exact final guards at the *other* branch's material stations."""
    from .ptz_autofit import anchors

    m = anchors(f, a, z)
    index = np.r_[np.arange(len(a["frame"])), np.flatnonzero(a["fixed"])]
    good = (abs(z["err"][index]) < 2.) & reliable[m["frame"]]
    m = {key: v[good] for key, v in m.items()}
    p = c.project(f.core, m["frame"], m["xyz"])
    use = p["status"] == 0
    # Audit unsupported projections separately, without inventing a target.
    err = np.einsum("ij,ij->i", p["uv"][use] - m["uv"][use], m["n"][use])
    require(np.isfinite(err).all(), "invalid witness")
    m = {key: v[use] for key, v in m.items()}
    m["base"] = err
    return m, int((~use).sum())


def screen_limits(m, cam, f):
    """Nonlinear check on the native readout. Keep the old error if already outside."""
    if not len(m["frame"]):
        return np.empty(0, int)
    p = cam.project(f.core, m["frame"], m["xyz"])
    e = np.einsum("ij,ij->i", p["uv"] - m["uv"], m["n"])
    cap = np.maximum(4., abs(m["base"]) + 1.e-6)
    bad = (p["status"] != 0) | ~np.isfinite(e) | (abs(e) >= cap)
    return m["frame"][bad]


def attach(w, k, f, c, before, result):
    """Use only both fits made by this same cold run, on the same PTS and pixels."""
    from . import ptz_autofit as auto
    from ..review.ptz_comparison import replace_camera

    mount = w["shots"][k]["mount"]
    root = w["out"] / "upstream" / "protected" / mount
    if len(c.rig) != 57:
        return
    journal = read(root / "comparison.json")
    names = ["global"]
    if k in journal["affected"]:
        names.append("original")
    sources = []
    stages = {}
    target = auto.variant(w, "witness")["solution"]
    current = fixed_values(before)
    for name in names:
        folder = root / name
        camera = folder / "solution" / (k + ".npz")
        packet = folder / (k + "_final_data.npz")
        z, a = replay.arrays(camera), replay.arrays(packet)
        other = replace_camera(camera)
        require(
            str(z["data_sha256"]) == digest(packet) and str(a["source_sha256"]) == w["source_sha256"]
            and np.array_equal(other.pts, c.pts) and np.array_equal(c.pts[a["frame"]], a["pts"])
            and np.all(a["keep"]) and np.all(a["weight"] > 0), "invalid dual packet",
        )
        # A failed extrapolation can be a pixel witness, never a motion witness across a loss.
        motion = replay.motion(w, k, other, f)
        reliable = np.r_[True, motion["flow_median"] <= 3.] & np.r_[motion["flow_median"] <= 3., True]
        rows, skipped = witness_rows(f, a, z, c, reliable)
        q, rail = visual.source_scan(w, k, f, other, visual.policy(w))
        m = auto.model_samples(other, f)
        r = dict(before["r"], **motion, mid=m["midpoint_px"], status=m["pose_status"])
        _, tables = visual.assess(w, k, f, a, q, rail, r, [])
        words = auto.ink.scan(w, k, other) if w.get("print_groups") else ()
        raw = fixed_values(dict(q=q, r=r, extra=dict(words=words), tables=tables, alarm_px=before["alarm_px"]))
        readings = {a: v for a, v in raw.items() if reliable[np.searchsorted(c.pts, a[2])]}
        delta = auto.compare_values(readings, current)
        out = target / (k + "." + name + ".csv")
        csv_file(out, [dict(reason=h, material=label, pts=t, value=x, limit=limit,
                            reliable=addr in readings, cold=current.get(addr, (None,))[0])
                       for addr, (x, limit) in sorted(raw.items()) for h, label, t in [addr]])
        pixels = out.with_suffix(".pixels.npz")
        visual.save_scan(pixels, q, rail, reliable_motion=reliable, witness_camera=digest(camera),
                         source_sha256=w["source_sha256"], witness_words=words)
        stages[name] = dict(camera=digest(camera), packet=digest(packet), evidence=digest(out), pixels=digest(pixels),
                            guard_rows=len(rows["frame"]), unsupported=skipped, reliable=len(readings),
                            cold_lost=len(delta["missing"]), cold_new=len(delta["new"]),
                            cold_worse=len(delta["regressions"]))
        sources.append(dict(name=name, rows=rows, values=readings, camera=other, q=q))
    before["witnesses"] = sources
    result["witnesses"] = stages


def guard_frames(before, c, f):
    ix = [screen_limits(z["rows"], c, f) for z in before.get("witnesses", [])]
    return np.unique(np.concatenate(ix)) if ix else np.empty(0, int)


def active_limits(before, c, f, mag):
    """Both packets constrain a step before it is solved, in original image units."""
    from .ptz_curve_repair import absolute_rows

    rows = [(z["name"], z["rows"]) for z in before.get("witnesses", [])]
    for _, A, e, mass, base in absolute_rows(c, c, f, mag, rows):
        cap = np.maximum(np.abs(base), np.minimum(3.65, np.abs(base) + 0.70))
        yield A, e, cap, np.maximum(mass * 4.0, 0.08)


def lineage_guard(before, current):
    if not before.get("witnesses"):
        return []
    initial = fixed_values(before)
    return [(v["name"], *event) for v in before["witnesses"]
            for event in additional_harm(v["values"], initial, current)]


def publish_guards(before, selected, result, root, k, limit):
    from ..review.ptz_batch import raw_values

    if not before.get("witnesses"):
        return
    current = raw_values(root, k, selected, result["final"], limit)
    changes = []
    for src in before["witnesses"]:
        report = result["witnesses"][src["name"]]
        from .ptz_autofit import compare_values

        d = compare_values(src["values"], current)
        report.update(final_lost=len(d["missing"]), final_new=len(d["new"]), final_worse=len(d["regressions"]))
        for flag, seq in (("lost", d["missing"]), ("new", d["new"]),
                          ("worse", [v["address"] for v in d["regressions"]])):
            for h, m, t in seq:
                changes.append(dict(branch=src["name"], flag=flag, reason=h, material=m, pts=t,
                                    prior=src["values"][h, m, t][0], now=current.get((h, m, t), (None,))[0]))
    suffix = ("." + selected if selected in ("guarded", "trim") or selected.startswith("joint") else "") + ".changes.csv"
    csv_file(root / "witness" / (k + suffix), changes, fields=None if changes else ["pts"])



def grid_consensus(reads):
    """Require two distinct native footprints. A single successful retry stays provisional."""
    if len(reads) < 2:
        return None, "single" if reads else "unread"
    z = np.asarray(reads, float)
    if not np.isfinite(z).all() or np.ptp(z[:, 0]) > 2. or np.ptp(z[:, 1]) > 1.5:
        return None, "disagreement"
    # A good fit of the entire colour band alone does not pin its endpoints.
    if np.any(abs(z[:, 0] - z[:, 2]) > 5.):
        return None, "arc_disagreement"
    return float(np.median(z[:, 0])), "confirmed"


def ring_phases(small, big, alternate):
    """Predeclare locations, independent of image response and of alarm direction."""
    if alternate is not None:
        u, v = alternate
        yield "middle", (small + u) * .5, (big + v) * .5
        yield "witness", u, v
    dx, dy = max(1., np.floor(big[2] / 128)), max(1., np.floor(big[3] / 48))
    for i, (x, y) in enumerate(((dx, 0.), (0., dy), (-dx, -dy))):
        d = np.array([x, y, 0., 0., 0.])
        yield "phase" + str(i), small + d, big + d


def footprint_key(big):
    cx, cy, rx, ry, shear = big
    return (
        max(int(cx - rx * 1.37), 3), max(2, int(rx / 64)),
        max(int(cy - 1.55 * ry - abs(shear) - 5), 3), max(1, int(ry / 24)),
        min(int(cx + rx * 1.37), 1917), min(int(cy + 1.55 * ry + abs(shear) + 5), 1077),
    )


def independent_scan(w, k, f, c, before, result):
    """Retain primary failures. A second ledger is evaluated independently on every proposal."""
    from . import ptz_autofit as auto
    from ..review import ptz_ring_check as ring, ptz_rail_profiles as rail
    from ..review.ptz_pixels import people
    from .ptz_experiment import save_arrays

    q = before["q"]
    stamps = c.pts
    boxes, clock = people(w, stamps)
    require(np.array_equal(clock, stamps), "secondary clock")
    cfg = visual.policy(w)
    hud = cfg["hud"] if cfg else w["hud"]
    gates = {x["pts"]: x["xy_bounds"] for x in w["gates"]}
    houses, _ = visual.house_policy(w)
    control = next((r for r in before.get("witnesses", ()) if r["name"] == "global"), None)
    grids = ring.contour_grid(f, c, houses) if houses else {}
    compare = {}
    if control is not None and houses:
        compare = {(i, pid): (s, b) for i, seq in ring.contour_grid(f, control["camera"], houses).items()
                   for pid, outer, s, b in seq}
    raw = {(int(row[0]), int(row[1])): row for row in q.get("bands", ())}
    retry, summary, recovered = [], [], []
    base = fixed_values(before)
    needed = {a for r in before.get("witnesses", ()) for a, (v, lim) in r["values"].items()
              if a not in base and abs(v) >= lim}

    disputed = {a for r in before.get("witnesses", ()) for a, (v, lim) in r["values"].items()
                if a in base and max(abs(v), abs(base[a][0])) >= lim and abs(v-base[a][0]) > 1.}

    def collect(i, planes):
        if not boxes[i]:
            return
        hide = [*hud, *boxes[i]] + ([gates[stamps[i]]] if stamps[i] in gates else [])
        for pid, outer, small, big in grids.get(i, ()):
            row = raw[i, pid]
            name = q["band_labels"][pid]
            addr = ("ring_contour", name, int(stamps[i]))
            # Keep every primary search. Retry failures near coverage, convergence
            # or identity limits, plus all missing witness alarms regardless of coverage.
            if addr not in disputed and (not row[2] or (addr not in needed and row[2] == 1 and row[3] < 14)):
                continue
            reads = []
            seen = {footprint_key(big)}
            for label, a, b in ring_phases(small, big, compare.get((i, pid))):
                identity = footprint_key(b)
                if identity in seen:
                    continue
                seen.add(identity)
                fit = np.asarray(ring.measure_band(planes[0], hide, outer, a, b), float)
                dx, dy, arc = fit[10] + b[0] - big[0], fit[11] + b[1] - big[1], fit[-1] + b[0] - big[0]
                retry.append([i, pid, ("phase0", "phase1", "phase2", "middle", "witness").index(label),
                              *a, *fit, dx, dy, arc])
                if fit[0] == 0:
                    reads.append((dx, dy, arc))
            dx, decision = grid_consensus(reads)
            summary.append(dict(pts=int(stamps[i]), material=name, primary=ring.BAND_REASONS[int(row[2])],
                                attempts=len(seen)-1, reads=len(reads), decision=decision, dx=dx,
                                witness=addr in needed, disputed=addr in disputed))
            if dx is not None:
                recovered.append((i, pid, big[0] + dx))

    # Different station spacing and image cells, identical colour detector and occlusion rules.
    dense = rail.scan(w, f, c, boxes, hud, visit=collect, spacing=.089, cell=53)
    dense.update(rail.detect_rows(dense))
    del dense["raw"]
    path = auto.camera_path(auto.variant(w, "supplement"), k)
    csv_file(path.with_suffix(".retry.csv"), summary, fields=None if summary else ["pts"])
    # Freeze measured positions, not residuals. Retain all rejected searches with their reason codes.
    ii = np.flatnonzero(dense["valid"])
    loc, sides = np.divmod(dense["use"][ii], 2)
    xy = dense["uv"][loc, sides].copy()
    xy[:, 1] += rail.SIGNS[sides] * dense["values"][ii, 0]
    frozen = dict(rings=np.asarray(recovered, float).reshape(-1, 3), frame=dense["frame"][loc],
                  pid=dense["path"][sides], station=dense["station"][loc], uv=xy, side=sides)
    supplements = {}
    if control is not None:
        supplements = supplemental_branches(f, c, control, needed, base)
        before["branch_targets"] = needed
        before["branch_replay"] = supplements
    save_arrays(path, **frozen, **{"dense_"+key: value for key, value in dense.items()},
                grid_trials=np.asarray(retry, float).reshape(-1, 32),
                columns=["frame", "path", "phase", "small_cx", "small_cy", "small_rx", "small_ry", "small_shear",
                         *ring.BAND_COLUMNS[2:], "dx_local", "dy_local", "arc_local"],
                phase=["phase0", "phase1", "phase2", "middle", "witness"],
                pts=stamps, tb=w["tb"], camera=before["info"]["camera"], primary=before["info"]["ledger"],
                source=w["source_sha256"], mask=digest(w["mask"]))
    before["supplement"] = frozen
    before["secondary"] = replay_supplement(w, f, c, frozen)
    out = [dict(reason=h, material=label, pts=t, value=x, limit=lim,
                source="independent_grid", primary=base.get((h, label, t), (None,))[0])
           for (h, label, t), (x, lim) in before["secondary"].items()]
    out.extend(dict(reason=h, material=label, pts=t, value=x, limit=lim,
                    source="other_branch", primary=None) for (h, label, t), (x, lim) in supplements.items())
    csv_file(path.with_suffix(".readings.csv"), out, fields=None if out else ["pts"])
    result["supplement"] = dict(sha256=digest(path), rings=dict(Counter(r["decision"] for r in summary)),
                                reads=digest(path.with_suffix(".readings.csv")),
                                attempts=digest(path.with_suffix(".retry.csv")),
                                rail_sites=len(ii), extra=len(before["secondary"].keys()-base.keys()),
                                witness_missing=len(needed), branch_replays=len(supplements))



def supplemental_branches(f, c, control, needed, base):
    """Cross-check missing tips and grazing columns on the other branch's native stations."""
    from ..review import ptz_grazing as gr

    q = control["q"]
    extra = {}
    tips = q.get("tips", np.empty((0, 16)))
    names = q.get("band_labels", ())
    for i, pid, *v in q.get("tip_pairs", ()):
        i, pid = int(i), int(pid)
        addr = "ring_tips", names[pid], int(c.pts[i])
        if addr not in needed:
            continue
        rows = tips[(tips[:, 0] == i) & (tips[:, 9] == pid) & (np.asarray(q["tip_reason"]) == "direct")]
        if len(rows) != 2 or len(np.unique(rows[:, 1])) != 2:
            continue
        trace = f.exact(f.keys[pid], np.arange(512) / 512.)
        p = c.project(f.core, np.full(512, i), trace)
        if not p["status"].any():
            xs = p["uv"][:, 0]
            extra[addr] = (float(np.mean(rows[:, 3] + rows[:, 10]) - .5*(xs.min()+xs.max())), 8.)
    columns = gr.readings(q)
    if columns is not None:
        e, _, _ = gr.replay(f, c, q, columns)
        for h, m, t in needed:
            if h not in ("ice_offset", "ice_vs_blue"):
                continue
            name, side = m.rsplit("/", 1)
            use = ((np.asarray(q["labels"])[columns["pid"]] == name) &
                   (columns["branch"] == ("centre", "far", "near").index(side)) &
                   (c.pts[columns["frame"]] == t) & np.isfinite(e))
            if use.sum() >= 3:
                y = float(np.median(e[use]))
                if h == "ice_vs_blue":
                    ref = base.get(("rail_offset", "top", t))
                    if ref is None:
                        continue
                    y -= ref[0]
                extra[h, m, t] = (y, 4.)
    return extra


def replay_supplement(w, f, c, frozen):
    from ..review import ptz_ring_check as ring, ptz_rail_profiles as rail, ptz_grazing as gr

    result = {}
    if len(frozen["rings"]):
        labels = [p["label"] for p in f.paths.values()]
        houses = sorted({labels[int(p)].split(":")[0] for i, p, x in frozen["rings"]})
        grid = {(i, pid): b[0] for i, seq in ring.contour_grid(f, c, houses).items() for pid, _, a, b in seq}
        for i, pid, x in frozen["rings"]:
            i, pid = int(i), int(pid)
            if (i, pid) in grid:
                result["ring_contour", labels[pid], int(c.pts[i])] = (float(x - grid[i, pid]), 8.)
    if len(frozen["frame"]):
        e = rail.rail_projection(f, c, frozen["frame"], frozen["pid"], frozen["station"], frozen["uv"],
                                 0., w["metres"])[-1]
        for j, name in enumerate(("top", "bottom")):
            pick = frozen["side"] == j
            _, val = gr.grouped(frozen["frame"][pick], e[pick], len(c.pts))
            for i in np.flatnonzero(np.isfinite(val)):
                result["rail_offset", name, int(c.pts[i])] = (float(val[i]), 4.)
    return result



def audit_secondary(w, k, f, before, item, root, name):
    """No benefit from lost primary alarms. New readings have their own veto and ledger."""
    from ..review.ptz_comparison import replace_camera, severe_local
    from . import ptz_autofit as auto

    if "secondary" not in before:
        return True
    old = before["secondary"]
    c = replace_camera(root / name / (k + ".npz"))
    new = replay_supplement(w, f, c, before["supplement"])
    if before.get("branch_replay"):
        from ..review.ptz_batch import raw_values

        main = raw_values(root, k, name, item["verification"], before["alarm_px"])
        replayed = supplemental_branches(f, c, before["witnesses"][0], before["branch_targets"], main)
        compare = auto.compare_values(before["branch_replay"], replayed)
        item["branch_check"] = dict(lost=compare["missing"], regressions=compare["regressions"])
        if compare["missing"] or compare["regressions"]:
            item["decision"] = "branch_regression"
            return False
    changes = auto.compare_values(old, new)
    severe = severe_local(old, new, w["step"])
    item["secondary"] = dict(
        matched=len(old.keys() & new.keys()), lost=changes["missing"], severe=severe,
        recovered=len(changes["recovered"]), new=len(changes["new"]),
        regressions=len(changes["regressions"]),
    )
    # Previously accepted source windows have already passed all original limits.
    # Retain a stronger veto on the independent raw addresses.
    if changes["missing"] or changes["regressions"] or severe:
        item["decision"] = "secondary_regression"
        return False
    return True


def final_secondary(w, k, f, before, root, result):
    from ..review.ptz_comparison import replace_camera

    c = replace_camera(root / result["selected"] / (k + ".npz"))
    values = replay_supplement(w, f, c, before["supplement"])
    primary = fixed_values(before)
    rows = [dict(pts=addr[2], reason=addr[0], material=addr[1], limit=lim, initial=x,
                 primary=primary.get(addr, (None,))[0], final=values.get(addr, (None,))[0])
            for addr, (x, lim) in before["secondary"].items()]
    if before.get("branch_replay"):
        from ..review.ptz_batch import raw_values

        main = raw_values(root, k, result["selected"], result["final"], before["alarm_px"])
        replayed = supplemental_branches(f, c, before["witnesses"][0], before["branch_targets"], main)
        rows.extend(dict(pts=t, reason=h, material=m, initial=x, limit=lim, primary=None,
                         final=replayed.get((h, m, t), (None,))[0], branch=True)
                    for (h, m, t), (x, lim) in before["branch_replay"].items())
    suffix = selection_suffix(result["selected"])
    target = root / "supplement" / (k + suffix)
    result["supplement"].update(version=result["selected"], camera=result["final"]["camera"])
    csv_file(target, rows, fields=None if rows else ["pts"])
    result["supplement"]["selected"] = digest(target)



def restore(w, k, f, c, before, result):
    """Replay the *same* signed guards for late control-taper attempts, without resampling."""
    from ..review.ptz_acceptance import table

    root = w.get("automatic_path", w["out"] / "automatic")
    path = root / "supplement" / (k + ".npz")
    require(digest(path) == result["supplement"]["sha256"], "changed secondary evidence")
    with np.load(path) as z:
        require(str(z["camera"]) == result["initial"]["camera"] and np.array_equal(z["pts"], c.pts)
                and str(z["mask"]) == digest(w["mask"]), "secondary input mismatch")
        frozen = {name: z[name] for name in ("rings", "frame", "pid", "station", "uv", "side")}
    before["supplement"] = frozen
    before["secondary"] = replay_supplement(w, f, c, frozen)
    witnesses = []
    for name in ("global", "original"):
        meta = result.get("witnesses", {}).get(name)
        if meta is None:
            continue
        out = root / "witness" / (k + "." + name + ".csv")
        pixels = out.with_suffix(".pixels.npz")
        other = w["out"] / "upstream" / "protected" / w["shots"][k]["mount"] / name
        packet = other / (k + "_final_data.npz")
        camera = other / "solution" / (k + ".npz")
        require(digest(packet) == meta["packet"] and digest(camera) == meta["camera"]
                and digest(pixels) == meta["pixels"] and digest(out) == meta["evidence"], "changed witness")
        q = replay.arrays(pixels)
        rows, _ = witness_rows(f, replay.arrays(packet), replay.arrays(camera), c, q["reliable_motion"])
        values = {(r["reason"], r["material"], int(r["pts"])): (float(r["value"]), float(r["limit"]))
                  for r in table(out) if r["reliable"] == "True"}
        require(len(values) == meta["reliable"], "missing witness rows")
        witnesses.append(dict(name=name, rows=rows, values=values, q=q))
    if witnesses:
        before["witnesses"] = witnesses
        base = fixed_values(before)
        needed = {a for r in witnesses for a, (x, lim) in r["values"].items() if a not in base and abs(x) >= lim}
        before["branch_targets"] = needed
        before["branch_replay"] = supplemental_branches(f, c, witnesses[0], needed, base)



def verify_print_units(w, k, f, c, before, physical, result):
    """A print may steer a local adjustment only after an independent temporal reread."""
    from . import ptz_autofit as auto
    from ..review import ptz_verification as verification

    if not w.get("print_groups"):
        return
    ix = np.flatnonzero((physical["mass"] > 0.) & physical["paired"]
                        & (abs(physical["signal"]) >= before["alarm_px"] - .7))
    candidates = []
    for r in before["tables"][2]:
        if r["level"] != "check" or r["reason"] != "print":
            continue
        label, _, axis = verification.print_parts(r["material"])
        if axis not in ("dx", "dy"):
            continue
        t = c.pts[physical["frame"][ix]]
        match = ((physical["name"][ix] == label) & (physical["axis"][ix] == int(axis == "dy"))
                 & (r["first_pts"] <= t) & (t <= r["last_pts"]))
        if len(np.unique(t[match])) >= 2:
            candidates.append(r)
    if not candidates:
        return
    lookback = max(1, round(.2 * w["tb"][1] / (w["step"] * w["tb"][0])))
    ledger, counts = verification.read_intervals(w, k, c, f, candidates, lookback)
    value = verification.direct_reads(ledger, before["extra"]["words"], before["extra"]["regions"], c.pts, lookback)
    verified = {}
    report = []
    for r in candidates:
        v = verification.adjudicate(r, c.pts, value, w["print_groups"])
        label, zone, axis = verification.print_parts(r["material"])
        if zone < 0:
            label = r["material"].rsplit("/", 1)[0]
        ok = verified.setdefault(r["material"], set())
        for i in np.flatnonzero((c.pts >= r["first_pts"]) & (c.pts <= r["last_pts"])):
            dx, group, word = value(i, label, zone, axis)
            report.append(dict(pts=int(c.pts[i]), material=r["material"], local=dx, part=group, pattern=word,
                               first_pts=r["first_pts"], last_pts=r["last_pts"], verdict=v["state"]))
            if (v["state"] == "confirmed_open" and None not in (dx, group, word)
                    and np.sign(r["peak_px"])*dx >= before["alarm_px"]
                    and max(abs(group-dx), abs(word-dx)) <= 1.5):
                ok.add(int(c.pts[i]))
    path = auto.camera_path(auto.variant(w, "windows"), k).with_suffix(".print.csv")
    csv_file(path, report)
    result["print_retry"] = dict(probed=len(candidates), supported=sum(map(len, verified.values())),
                                 counts=dict(counts), digest=digest(path))
    before["confirmed_print"] = verified



def selection_suffix(version):
    return "." + (version if version in ("guarded", "trim") or version.startswith("joint") else "selected") + ".csv"


def secondary_targets(root, k, item):
    """New crossings only. Existing alarms stay in the original registry."""
    if "supplement" not in item:
        return []
    from ..review.ptz_acceptance import table

    path = root / "supplement" / (k + selection_suffix(item["selected"]))
    meta = item["supplement"]
    require(meta["version"] == item["selected"] and meta["camera"] == item["final"]["camera"]
            and digest(path) == meta["selected"], "wrong supplemental baseline")
    addresses = []
    for r in table(path):
        if r["final"] and abs(float(r["initial"])) < float(r["limit"]) <= abs(float(r["final"])):
            addresses.append((r["reason"], r["material"], int(r["pts"])))
    return addresses


def nontrading(old, new):
    """Require identical support or better, with no new crossings, including weak material coverage."""
    from .ptz_autofit import compare_values

    if old.keys() - new.keys() or any(new[a][1] != v[1] for a, v in old.items()):
        return False
    if any(abs(new[a][0]) >= new[a][1] for a in new.keys() - old.keys()):
        return False
    change = compare_values(old, new)
    return not (change["regressions"] or change["new"]) and change["excess_gain"] >= -1.e-9


def trim_secondary(w, k, item, bad, *, output=None):
    """One compact rollback after the primary guard, tested against both parent and cold fit."""
    from copy import deepcopy
    import shutil
    import tempfile
    from pathlib import Path
    from . import ptz_autofit as auto
    from .ptz_reconstruct import damped_step, guarded_choice
    from ..review.ptz_comparison import replace_camera
    from ..review.ptz_batch import raw_values

    item = deepcopy(item)
    prior = item["selected"]
    root = w["out"] / "automatic"
    require(bad and prior not in ("initial", "trim") and bad == secondary_targets(root, k, item),
            "invalid secondary taper scope")
    dest = root if output is None else output
    initial, selected = auto.variant(w, "initial"), auto.variant(w, prior)
    trial = auto.variant(dict(w, automatic_path=dest), "trim")
    a, seed, c = replay.packet(initial, k)
    f = auto.field(w)
    f.core.motion_projection_threads = 1
    limit = (w.get("print_groups") or {}).get("alarm_px", 4.)
    old = raw_values(root, k, "initial", item["initial"], limit)
    active = raw_values(root, k, prior, item["final"], limit)
    require(digest(auto.camera_path(selected, k)) == item["final"]["camera"]
            and digest(auto.camera_path(initial, k)) == item["initial"]["camera"], "changed parent camera")
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = dict(w, solution=Path(folder))
        ptz_storage.link_or_copy(auto.camera_path(initial, k), auto.camera_path(tmp, k), replace=True)
        before = auto.inspect(tmp, k, f, a, seed, c)
        require(auto.signals(before) == old, "secondary cold comparison not repeatable")
        restore(w, k, f, c, before, item)
        t = damped_step(w, k, f, a, c, initial, selected, trial, before, bad)
        t.update(parent=prior, bad=bad, source=item["final"]["camera"], policy_sha256=digest(Path(__file__)))
        if t["decision"] == "candidate":
            t, after = auto.check_trial(initial, k, f, a, seed, c, before, trial, t)
        item["trials"]["trim"] = t
        if t["decision"] != "accept":
            return item
        values = auto.signals(after)
        gained = set(auto.compare_values(old, active)["recovered"])
        removed = sorted(gained - set(auto.compare_values(old, values)["recovered"]))
        t["removed_gains"] = removed
        t["decision"] = guarded_choice(t, item["trials"][prior], removed)
        if t["decision"] != "accept" or not audit_secondary(w, k, f, before, t, dest, "trim"):
            return item
        def at(view):
            cam = replace_camera(auto.camera_path(view, k))
            return replay_supplement(w, f, cam, before["supplement"])
        parent, updated = at(selected), at(trial)
        if before.get("branch_replay"):
            for series, view, readings in ((parent, selected, active), (updated, trial, values)):
                cam = replace_camera(auto.camera_path(view, k))
                series.update(supplemental_branches(f, cam, before["witnesses"][0],
                                                   before["branch_targets"], readings))
        if not nontrading(active, values) or not nontrading(parent, updated):
            t["decision"] = "secondary_tradeoff"
        elif any(addr not in updated or abs(updated[addr][0]) >= updated[addr][1] for addr in bad):
            t["decision"] = "secondary_still_above"
        if t["decision"] == "accept":
            item["supplement"]["before_trim"] = item["supplement"]["selected"]
            item.update(selected="trim", final=t["verification"])
            for folder in ("witness", "supplement"):
                (dest / folder).mkdir(exist_ok=True)
            publish_guards(before, "trim", item, dest, k, limit)
            final_secondary(w, k, f, before, dest, item)
    return item
