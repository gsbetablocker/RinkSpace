"""Constrained corrections on a continuous shot. No historical camera enters the solve."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from . import (
    ptz_autofit as auto,
    ptz_candidate as policy,
    ptz_curve_repair as curve,
    ptz_recovery as recovery,
)
from .ptz_local_zoom import station_replay
from ..review import ptz_replay as replay
from ..review.ptz_inputs import require, digest


def intervals(before):
    """Return actual primary windows, before splitting on availability of local anchors."""
    return [r for r in before["tables"][2] if r["level"] == "check"]


def rail_groups(before, current, second, pts):
    """Require both physical samplings, adjacency and directional support on other layers."""
    index = {(r["material"], int(r["pts"])): r for r in before.get("directions", ()) if int(r["axis"]) == 1}
    groups = []
    for r in intervals(before):
        if r["reason"] != "rail_offset":
            continue
        label = r["material"]
        lo, hi = np.searchsorted(pts, [r["first_pts"], r["last_pts"]])
        ids = np.arange(lo, hi + 1)
        sig = np.sign(r["peak_px"])
        keys = [("rail_offset", label, int(pts[i])) for i in ids]
        y = np.array([current.get(a, (np.nan,))[0] for a in keys])
        z = np.array([second.get(a, (np.nan,))[0] for a in keys])
        support, conflicts = [], []
        for i in ids:
            test = index.get((label, int(pts[i])), {})
            support.append(
                bool(test.get("support") or test.get("paired") in (True, "True"))
                and sig * float(test.get("signal", 0)) > 0.0
            )
            conflicts.append(test.get("outcome") == "projection_conflict")
        outcome = "supported"
        if not (np.isfinite(y).all() and np.isfinite(z).all()) or np.min(sig * z) < 3.0:
            outcome = "coverage"
        elif np.max(abs(y)) < 4.0 or np.min(sig * y) < 2.0:
            outcome = "already_below_or_opposed"
        elif any(conflicts):
            outcome = "projection_conflict"
        elif not np.any(np.asarray(support)[1:] & support[:-1]):
            outcome = "single_material"
        elif np.max(abs(y)) > 6.0:
            outcome = "outside_local_domain"
        groups.append(
            dict(
                reason=r["reason"],
                material=label,
                axis=1,
                ids=ids,
                sign=sig,
                value=y,
                confirmation=z,
                support=int(sum(support)),
                outcome=outcome,
                limit=4.0,
            )
        )
    return groups


def constraints_qp(H, g, jac, low, high, target, demand, *, penalty=80.):
    """Bound the original projections. Penalise shortfall independently at every measured exposure."""
    import clarabel

    n, k = len(g), len(demand)
    require(
        H.shape == (n, n)
        and len(low) == len(high) == jac.shape[0]
        and np.all(low <= 0.0)
        and np.all(high >= 0.0),
        "nonzero guard origin",
    )
    # Select potentially binding rows and repeat with the actual violated faces.
    # All original observations contribute to H, including non-binding rows.
    cost = sparse.block_diag([sparse.triu(H), sparse.eye(k) * penalty], format="csc")
    linear = np.r_[g, np.full(k, 2.0)]
    identity = sparse.eye(k)
    A = sparse.bmat([[-target, -identity], [None, -identity]], format="csr")
    b = np.r_[-demand, np.zeros(k)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    incidence = np.zeros(len(low), bool)
    for _ in range(12):
        sub = jac[incidence]
        sides = sparse.vstack([sub, -sub], format="csr")
        B = sparse.vstack([A, sparse.hstack([sides, sparse.csr_matrix((sides.shape[0], k))])], format="csc")
        h = np.r_[b, high[incidence], -low[incidence]]
        sol = clarabel.DefaultSolver(
            cost, linear, B, h, [clarabel.NonnegativeConeT(len(h))], settings
        ).solve()
        if str(sol.status) not in ("Solved", "AlmostSolved"):
            return None
        delta = np.asarray(sol.x[:n])
        r = jac @ delta
        bad = (r > high + 1.0e-6) | (r < low - 1.0e-6)
        if not bad.any() and np.isfinite(delta).all():
            return delta
        if not (bad & ~incidence).any():
            break
        incidence |= bad
    return None


def matrix(cam, c, f, mag, rows):
    _, A, err, weight, _ = next(curve.absolute_rows(cam, c, f, mag, [("local", rows)]))
    return A.tocsr(), err, weight


def target_matrix(cam, c, f, mag, physical, groups, margin):
    """Use actual material stations near the median, not the pixel count as the bias."""
    ids = []
    weights = []
    row = []
    demand = []
    lookup = {}
    tick = []
    frame = physical["frame"]
    for g in groups:
        g["rows"] = []
        valid = (physical["name"] == g["material"]) & (physical["axis"] == g["axis"])
        for i, val in zip(g["ids"], g["value"]):
            m = np.flatnonzero(valid & (frame == i))
            if not len(m):
                continue
            key = g["material"], int(i), g["axis"], g["sign"]
            wanted = max(0.0, abs(val) - g["limit"] + margin)
            if key in lookup:
                # A contour and its two endpoints share one displacement at this PTS.
                ix = lookup[key]
                demand[ix] = max(demand[ix], wanted)
                g["rows"].append(ix)
                continue
            ix = len(demand)
            lookup[key] = ix
            g["rows"].append(ix)
            # A rolled rail has a small horizontal component in the image.
            norm = np.maximum(abs(physical["n"][m, g["axis"]]), 0.65)
            w = np.ones(len(m)) / len(m)
            ids.extend(m)
            weights.extend(w * g["sign"] / norm)
            row.extend([ix] * len(m))
            demand.append(wanted)
            tick.append(i)
    if not ids:
        return None
    sel = {k: v[ids] for k, v in physical.items()}
    sel["mass"] = np.ones(len(ids))
    T = matrix(cam, c, f, mag, sel)[0]
    Q = sparse.csr_matrix((weights, (row, np.arange(len(ids)))), shape=(len(demand), len(ids)))
    return (Q @ T).tocsr(), np.asarray(demand), np.asarray(tick)


def local_domain(groups, n, shoulder=10):
    live = np.zeros(n, bool)
    for group in groups:
        live[group["ids"]] = True
    reach = np.pad(recovery.taper(live, shoulder), (2, 2), mode="edge")
    return reach


def solve_system(w, k, f, a, c, cam, z, before, groups, physical, *, steady=False, margin=0.055, coupled=None):
    n = len(c.pts)
    reach = local_domain(groups, n, coupled.shoulder if coupled else 10)
    where = np.flatnonzero(np.repeat(reach > 0, 3))
    idx, pairs, cadence = auto.shot_flow(w, k, c)
    record = curve.reconstruction_tracks(idx, pairs, c)
    if not record["visible"].any():
        return None
    H, g, mag = curve.drift_system(cam, c, f, record, weight=0.45)
    if coupled and steady:
        H *= 6.
        g *= 6.
    elif steady:
        g *= 0.25
        H += sparse.diags(np.tile([0.35, 0.07, 0.4], len(c.ctrl)))
    if coupled is None:
        q = target_matrix(cam, c, f, mag, physical, groups, margin)
    else:
        q = coupled.build(w, f, a, c, cam, mag, groups, reach, idx, pairs, cadence, margin)
    if q is None:
        return None
    target, demand, tick = q
    D = recovery.nav.difference(len(c.ctrl))
    D2 = recovery.nav.difference(len(c.ctrl) - 1) @ D
    if coupled and steady:
        H = H + 8. * (D.T @ D) + 4. * (D2.T @ D2)
    else:
        H = H + 0.12 * (D.T @ D) + 0.08 * (D2.T @ D2)
    H += sparse.diags(np.repeat(0.004 + 0.05 * (1.0 - reach) ** 2, 3))
    H = H.tocsr()[where][:, where]
    g = g[where]
    bounds = []
    labels = []

    def add(A, low, high, key=None):
        if coupled:
            labels.append((A.shape[0], key))
        bounds.append((A, np.minimum(low, 0.0), np.maximum(high, 0.0)))

    live = maximum_filter1d(reach[2:-2] > 0, 9)
    parent = station_replay(f, a, cam, z["station"])
    orig = auto.anchors(f, a, dict(z, normal=parent["normal"]))
    opp = recovery.disputed_stations(f, a, before)
    restricted = np.r_[opp, opp[a["fixed"]]]
    mask = live[orig["frame"]]
    cut = {h: x[mask] for h, x in orig.items()}
    B, error, mass = matrix(cam, c, f, mag, cut)
    B = B[:, where]
    weight = 0.025 * mass / (1.0 + (error / 3.0) ** 2)
    H += B.T.multiply(weight) @ B
    g += B.T @ (weight * np.clip(error, -2.0, 2.0) * 0.15)
    old = abs(cut["base"])
    cap = np.where(old < 2.0, 3.97, old + 0.965)
    if any(g["reason"] != "rail_offset" for g in groups):
        cap = np.minimum(cap, old + 0.965)
    cap = np.where(restricted[mask], np.minimum(old, abs(error)) + 0.243, cap)
    add(B, -cap - error, cap - error, ("station", np.flatnonzero(mask)))
    for witness in before.get("witnesses", ()):
        anchors = witness["rows"]
        keep = live[anchors["frame"]]
        if keep.any():
            B, e, _ = matrix(cam, c, f, mag, {key: v[keep] for key, v in anchors.items()})
            cap = np.maximum(3.90, abs(anchors["base"][keep]) - 0.01)
            add(B[:, where], -cap - e, cap - e, ("witness", anchors["frame"][keep]))
    # Physical time shoulders, including sparsely observed and held plates.
    size = np.repeat(reach, 3)[where] * 2.25
    add(sparse.eye(len(where), format="csr"), -size, size, ("control", where))
    if coupled:
        for A, low, high, keys in coupled.bounds:
            add(A[:, where], low, high, keys)
    limits = sparse.vstack([x[0] for x in bounds], format="csr")
    low, high = [np.concatenate([x[i] for x in bounds]) for i in (1, 2)]
    sub = target[:, where]
    x = constraints_qp(H, g, limits, low, high, sub, demand, penalty=1200. if coupled else 80.)
    if x is None:
        return None
    predicted = sub @ x
    for group in groups:
        ids = group["rows"]
        group["shortfall"] = float((demand - predicted)[ids].max(initial=0.0))
        group["predicted"] = predicted[ids].tolist()
    if coupled:
        coupled.assess(c, f, a, limits, low, high, labels, sub, demand, groups, margin)
    full = np.zeros(c.ctrl.size)
    full[where] = x
    return dict(
        delta=full.reshape(-1, 3) / mag,
        hold=curve.plateaus(record),
        parent=parent,
        opposed=opp,
        active=reach[2:-2],
        predicted=predicted,
        frame=tick,
        demand=demand,
    )


def components(groups, ticks):
    """Connected physical supports for independent retries. Never split a window in scoring."""
    output = []
    end = -1
    for g in sorted(groups, key=lambda v: v["ids"][0]):
        if not output or g["ids"][0] > end + ticks:
            output.append([])
        output[-1].append(g)
        end = max(end, g["ids"][-1])
    return sorted(
        output, key=lambda seq: (max(abs(v["value"]).max() - v["limit"] for v in seq), seq[0]["ids"][0])
    )


def compare_parent(old, new):
    change = auto.compare_values(old, new)
    if change["missing"] or change["new"] or change["regressions"] or change["excess_gain"] < 0.0:
        return "incumbent_regression"
    return "accept" if change["recovered"] else "no_local_recovery"


def solve_windows(w, k, f, a, seed, c, before, result, consider, *, cross=False):
    """Select full-window attempts against the preceding winner as well as the cold camera."""
    from ..review.ptz_batch import raw_values, resolved_windows
    from ..review.ptz_comparison import replace_camera

    materials = {"print", "ring_tips", "ring_contour"} if cross else {"rail_offset"}
    if not any(r["reason"] in materials for r in intervals(before)):
        return
    start = auto.variant(w, "initial")
    root = start["solution"].parent
    name = result["selected"]
    info = result["initial"] if name == "initial" else result["trials"][name]["verification"]
    path = root / name / (k + ".npz")
    require(digest(path) == info["camera"], "changed parent")
    parent = replace_camera(path)
    cold = auto.signals(before)
    values = raw_values(root, k, name, info, before["alarm_px"])
    second = policy.replay_supplement(w, f, parent, before["supplement"])
    z = replay.arrays(auto.camera_path(start, k))
    records = []
    if cross:
        log = dict(parent=name, units=records)
        result["corroborated"] = log
        with np.load(path.with_suffix(".pixels.npz")) as pixels:
            regions = direct_print(pixels, c.pts, before["alarm_px"])
        selected, physical = material_groups(w, k, f, a, c, z, before, cold, {**values, **regions}, log)
        for g in selected:
            records.append(
                dict(
                    material=g["material"],
                    reason=g["reason"],
                    first_pts=int(c.pts[g["ids"][0]]),
                    last_pts=int(c.pts[g["ids"][-1]]),
                    alarm_first=g["first_pts"],
                    alarm_last=g["last_pts"],
                    support=g["support"],
                    exposures=len(g["ids"]),
                    outcome="candidate",
                    attempted=[],
                )
            )
    else:
        groups = rail_groups(before, values, second, c.pts)
        if not groups:
            return
        selected = [g for g in groups if g["outcome"] == "supported"]
        state = None
        if selected:
            physical = recovery.material_evidence(f, a, before)[0]
            if physical is not None:
                state = solve_system(w, k, f, a, c, parent, z, before, selected, physical)
        for g in groups:
            ids = g["ids"]
            outcome = g["outcome"]
            if outcome == "supported":
                if state is None:
                    outcome = "unsolved"
                elif len(g["rows"]) != len(ids):
                    outcome = "incomplete_station"
                elif g["shortfall"] > 0.08:
                    outcome = "projection_limited"
                else:
                    outcome = "candidate"
            g["outcome"] = outcome
            records.append(
                dict(
                    material=g["material"],
                    reason=g["reason"],
                    first_pts=int(c.pts[ids[0]]),
                    last_pts=int(c.pts[ids[-1]]),
                    outcome=outcome,
                    support=g["support"],
                    exposures=len(ids),
                    shortfall=g.get("shortfall"),
                    attempted=[],
                )
            )
        result["constrained"] = dict(parent=name, units=records)
        selected = [g for g in selected if g["outcome"] == "candidate"]
    if not selected:
        return

    def count(new):
        return sum(
            r["status"] == "resolved" for r in resolved_windows(before["tables"][2], cold, new, w["step"])
        )

    baseline = count(values)

    def try_step(label, subset, step, scale):
        if step is None:
            result["trials"][label] = dict(parent=name, decision="unsolved")
            return False
        item = dict(
            parent=name,
            targets=[int(c.pts[t["ids"][0]]) for t in subset],
            max_shortfall=max(g["shortfall"] for g in subset),
        )
        for r in records:
            if r["outcome"] == "candidate" and any(
                r["first_pts"] == c.pts[g["ids"][0]]
                and r["reason"] == g["reason"]
                and r["material"] == g["material"]
                for g in subset
            ):
                r["attempted"].append(label)
        result["trials"][label] = item
        cam = recovery.combine_local(c, parent, step, scale)
        if auto.model_samples(cam, f)["invalid"].any():
            item["decision"] = "invalid"
            return False
        new = station_replay(f, a, cam, z["station"])
        risk = recovery.window_guard(z["err"], step["parent"]["err"], new["err"], step["opposed"])
        if risk.any():
            item.update(decision="window_precheck", risk_pts=c.pts[np.unique(a["frame"][risk])].tolist())
            return False
        dest = auto.variant(w, label)
        change = step["delta"] * np.pad(scale, (2, 2), mode="edge")[:, None]
        obj = dict(z, **new)
        obj.update(
            ctrl=cam.ctrl,
            first=cam.first,
            dt=cam.dt,
            parent_camera=info["camera"],
            adjusted_indices=np.flatnonzero(np.any(change != 0.0, axis=1)),
            adjustment=change,
        )
        auto.save_arrays(auto.camera_path(dest, k), **obj)
        item, after = auto.check_trial(w, k, f, a, seed, c, before, dest, item)
        result["trials"][label] = item
        if after is None:
            return False
        measured = auto.signals(after)
        diff = auto.compare_values(values, measured)
        item.update(
            parent_lost=diff["missing"],
            parent_new=diff["new"],
            parent_regressions=diff["regressions"],
            parent_recovered=len(diff["recovered"]),
            complete_delta=count(measured) - baseline,
        )
        if item["decision"] == "accept":
            item["decision"] = compare_parent(values, measured)
        if cross:
            fresh = direct_print(after["extra"], c.pts, before["alarm_px"])
            regional = auto.compare_values(regions, fresh)
            prior = {**values, **regions}
            final = {**measured, **fresh}
            keys = {(g["reason"], g["material"], int(c.pts[i])) for g in subset for i in g["ids"]}
            item["target_count"] = len(keys)
            item["target_recovered"] = sum(b in final and abs(final[b][0]) < prior[b][1] for b in keys)
            item["target_gain"] = sum(abs(prior[b][0]) - abs(final[b][0]) for b in keys if b in final)
            if item["decision"] == "accept":
                if regional["new"] or regional["regressions"] or regional["missing"]:
                    item["decision"] = "zone_regression"
                elif keys - final.keys() or item["target_gain"] <= 0.0:
                    item["decision"] = "no_target_gain"
        if item["decision"] == "accept":
            replayed = policy.replay_supplement(w, f, cam, before["supplement"])
            if not policy.nontrading(second, replayed):
                item["decision"] = "supplement_trade"
            else:
                consider(label, item, measured)
        print(k, label, item["decision"], item["complete_delta"], flush=True)
        return item["decision"] == "accept" and item["complete_delta"] > 0

    if cross:
        from . import ptz_joint_repair as joint

        q = replay.arrays(path.with_suffix(".pixels.npz"))
        for index, branch, step in joint.dispatch(
            w, k, f, a, c, parent, z, before, q, selected, physical, values, second, log
        ):
            try_step("corroborated" + str(index), branch, step, np.ones(len(c.pts)))
        for row in records:
            if not row["attempted"]:
                row["outcome"] = next(
                    route["route"] for route in log["routes"]
                    if row["material"] in route["materials"]
                    and route["first_pts"] <= row["first_pts"] <= route["last_pts"]
                )
        return
    # The first solution estimates feasibility on all windows. Retry the connected
    # domains from the original parent, without shrinking every knot for one veto.
    feasible = [g for g in selected if g["shortfall"] <= 0.06]
    if feasible and try_step("constrained", feasible, state, local_domain(feasible, len(c.pts), 9)[2:-2]):
        return
    spacing = 20 + int(before["r"].get("slow_steps", 5))
    for index, branch in enumerate(components(selected, spacing)):
        for steady in (False, True):
            label = ("stable" if steady else "compact") + str(index)
            step = solve_system(
                w,
                k,
                f,
                a,
                c,
                parent,
                z,
                before,
                branch,
                physical,
                steady=steady,
                margin=0.145 if steady else 0.055,
            )
            if try_step(label, branch, step, np.ones(len(c.pts))):
                break


def material_support(f, a, z):
    """Get a signed, distributed vote from another layer and actual local stations."""
    frame = a["frame"]
    names = np.asarray([v["label"].split(":")[0] for v in f.paths.values()])
    layer = np.where(np.isin(a["family"], [3, 4]), "board", names[a["path"]])
    order = np.argsort(frame, kind="stable")
    start = np.r_[0, np.bincount(frame, minlength=len(z["pts"])).cumsum()]

    def votes(i, label, axis, sign):
        ids = order[start[i] : start[i + 1]]
        here = ids[layer[ids] == label]
        other = ids[(layer[ids] != label) & ~a["fixed"][ids]]
        positive, negative = recovery.row_votes(a, z, layer, other, axis, sign)
        return positive, negative, here

    return votes


def read_print(w, k, c, f, requests, extra):
    """Jointly reread the word, region and stroke at the same native ticks."""
    from ..review import ptz_verification as verification

    back = max(1, round(0.2 * w["tb"][1] / (w["step"] * w["tb"][0])))
    ledger, _ = verification.read_intervals(w, k, c, f, requests, back)
    value = verification.direct_reads(ledger, extra["words"], extra["regions"], c.pts, back)
    confirmed = {}
    for r in requests:
        name, zone, axis = verification.print_parts(r["material"])
        if zone < 0:
            name = r["material"].rsplit("/", 1)[0]
        lo, hi = np.searchsorted(c.pts, [r["first_pts"], r["last_pts"]])
        for i in range(lo, hi + 1):
            dx, part, whole = value(i, name, zone, axis)
            neighbors = [value(i + t, name, zone, axis)[0] for t in (-1, 1)]
            if None in (dx, part, whole, *neighbors):
                continue
            limit = w["print_groups"]["alarm_px"]
            sign = np.sign(r["peak_px"])
            if (
                min(sign * dx, sign * whole) >= limit
                and max(abs(part - dx), abs(whole - dx)) <= 1.5
                and max(abs(v - dx) for v in neighbors) < 2.0
            ):
                confirmed[r["material"], i] = float(dx)
    return confirmed


def direct_print(extra, pts, limit):
    """Zone displacement is independent from the named word, and never a temporal difference."""
    result = {}
    for row in extra.get("regions", ()):
        for axis in ("dx", "dy"):
            if np.isfinite(row[axis]):
                label = f'{row["label"]}/{row["zone"]}/{axis}'
                result["print", label, int(pts[row["frame"]])] = (float(row[axis]), limit)
    return result


def print_rows(w, k, c, f, a, z, before, votes, log):
    """Use the independent physical support first so expensive reads are confined to possible repairs."""
    from ..review.ptz_verification import print_parts

    if not w.get("print_groups") or "regions" not in before["extra"]:
        return {}
    sites = {}
    requests = []
    for r in intervals(before):
        if r["reason"] != "print":
            continue
        material = r["material"]
        label, zone, comp = print_parts(material)
        if comp not in ("dx", "dy"):
            continue
        lo, hi = np.searchsorted(c.pts, [r["first_pts"], r["last_pts"]])
        available = []
        for i in range(lo, hi + 1):
            support, opposed, ids = votes(i, label, int(comp == "dy"), np.sign(r["peak_px"]))
            if not support or opposed:
                continue
            if zone >= 0:
                ids = ids[
                    (np.clip(a["uv"][ids, 0] // 480, 0, 3).astype(int) == zone)
                    & (a["family"][ids] == 5)
                    & ~a["fixed"][ids]
                    & (abs(a["normal"][ids, int(comp == "dy")]) > 0.76)
                ]
                if len(ids) < 3:
                    continue
            if len(ids):
                sites[material, i] = ids
                available.append(i)
        if len(available):
            requests.append(r)
    log["print_probed"] = len(requests)
    if not requests:
        return {}
    confirmed = read_print(w, k, c, f, requests, before["extra"])
    log["print_confirmed"] = len(confirmed)
    validated = {}
    # Use the actual image support of the region, never a guessed station at its centre.
    for (material, i), val in confirmed.items():
        if (material, i) not in sites:
            continue
        ids = sites[material, i]
        axis = int(material.endswith("/dy"))
        if len(material.split("/")) == 4:
            words = before["extra"]["words"]
            word = [
                r
                for r in words[words["frame"] == i]
                if r["status"] == "ok"
                and "/".join([r["label"], r["word"], r["part"]]) == material.rsplit("/", 1)[0]
            ]
            if len(word) != 1:
                continue
            row = word[0]
            ids = ids[
                (abs(a["uv"][ids, 0] - row["x"]) <= row["width"] / 2)
                & (abs(a["uv"][ids, 1] - row["y"]) <= row["height"] / 2)
            ]
            if not len(ids):
                continue
        validated[material, i] = (val, a["path"][ids], z["station"][ids], a["uv"][ids], axis)
    log["print_supported"] = len(validated)
    return validated


def ring_rows(c, q, cold, second, votes, log):
    """A second grid can supply the contour, never a missing physical endpoint."""
    found = {}
    direct = defaultdict(list)
    for row, reason in zip(q.get("tips", ()), q.get("tip_reason", ())):
        if reason == "direct":
            direct[int(row[0]), int(row[9])].append(row)
    for i, p, left, right, x, y in q.get("tip_pairs", ()):
        i, p = int(i), int(p)
        name = str(q["band_labels"][p])
        key = ("ring_contour", name, int(c.pts[i]))
        band = cold.get(key, second.get(key, (None,)))[0]
        if auto.ring_disagreement(left, right, x, y, band):
            continue
        support, opposed, _ = votes(i, name.split(":")[0], 0, band)
        if opposed or not support:
            continue
        tips = np.asarray(direct[i, p])
        require(len(tips) == 2, "incomplete physical pair")
        found[name, i] = ((left + right) / 2.0, np.full(2, p), tips[:, 2], tips[:, 3:5] + tips[:, 10:12], 0)
    log["ring_supported"] = len(found)
    return found


def repeated(sites, material, i, sign, limit):
    """Both exposures need their own independent vote, including singleton alarm neighbours."""

    def valid(t):
        return (material, t) in sites and sign * sites[material, t][0] >= limit

    return valid(i) and (valid(i - 1) or valid(i + 1))


def material_groups(w, k, f, a, c, z, before, cold, parent, log):
    """Build directional supports without pooling unrelated labels or inventing missing ticks."""
    votes = material_support(f, a, z)
    sites = ring_rows(c, before["q"], cold, before["secondary"], votes, log)
    sites.update(print_rows(w, k, c, f, a, z, before, votes, log))
    groups, rows, added = [], [], set()
    for r in intervals(before):
        kind, name = r["reason"], r["material"]
        if kind not in ("print", "ring_tips", "ring_contour"):
            continue
        limit = before["alarm_px"] if kind == "print" else 8.0
        sign = np.sign(r["peak_px"])
        lo, hi = np.searchsorted(c.pts, [r["first_pts"], r["last_pts"]])
        mask = np.zeros(len(c.pts), bool)
        for i in range(lo, hi + 1):
            key = kind, name, int(c.pts[i])
            if not repeated(sites, name, i, sign, limit if kind == "print" else 4.0):
                continue
            if key not in parent or sign * parent[key][0] < limit or sign * sites[name, i][0] < limit - 0.7:
                continue
            val, pid, station, uv, axis = sites[name, i]
            mask[i] = True
            if (name, i) in added:
                continue
            added.add((name, i))
            row = auto.physical_rows(
                f,
                np.full(len(pid), i),
                pid,
                station,
                uv,
                np.broadcast_to(np.eye(2)[axis], (len(pid), 2)),
                np.ones(len(pid)) / len(pid),
                np.full(len(pid), val),
            )
            row.update(name=np.repeat(name, len(pid)), axis=np.full(len(pid), axis))
            rows.append(row)
        for run in recovery.runs(mask):
            delta = np.array([parent[kind, name, int(c.pts[i])][0] for i in run])
            groups.append(
                dict(
                    reason=kind,
                    material=name,
                    ids=run,
                    axis=sites[name, run[0]][4],
                    value=delta,
                    sign=sign,
                    limit=limit,
                    first_pts=int(c.pts[lo]),
                    last_pts=int(c.pts[hi]),
                    support=len(run),
                )
            )
    return groups, {h: np.concatenate([r[h] for r in rows]) for h in rows[0]} if rows else None
