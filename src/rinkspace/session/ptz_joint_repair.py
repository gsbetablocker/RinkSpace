"""Joint native-address repair. Only measurements from this reconstruction generate a step."""

from __future__ import annotations

from collections import defaultdict, Counter

import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d
from scipy.optimize import linprog

from . import ptz_autofit as auto, ptz_local_fit as fit, ptz_candidate as policy, ptz_recovery as recovery
from .ptz_bundle import relative_motion
from .ptz_local_zoom import station_replay
from ..review import ptz_dual_grid as dual, ptz_ice as ice, ptz_rail_profiles as rail, ptz_replay as replay
from ..review.ptz_inputs import digest, require
from ..review.ptz_report import csv_file


def by_median(group, y, size, *, band=0.0):
    """Sparse generalized derivative of each sample median, sharing ties."""
    order = np.lexsort((y, group))
    n = np.bincount(group, minlength=size)
    take = np.flatnonzero(n)
    pos = n.cumsum()[take] - 1
    med = np.full(size, np.nan)
    med[take] = 0.5 * (y[order[pos - n[take] // 2]] + y[order[pos - (n[take] - 1) // 2]])
    first = np.maximum(band, abs(med[take] - y[order[pos - n[take] // 2]]) + 1.0e-7)
    width = np.zeros(size)
    width[take] = first
    sel = np.flatnonzero(abs(y - med[group]) <= width[group])
    ids = group[sel]
    alpha = 1.0 / np.bincount(ids, minlength=size)[ids]
    return sparse.csr_matrix((alpha, (ids, sel)), shape=(size, len(group))), med


def physical_columns(f, a, q, *, legacy_grid=False):
    # Pre-correction audit only. Those reads classified overlap at the original
    # column but evaluated residuals at the interleaved column.
    source = {k: q[k] for k in q if k != "x"} if legacy_grid else q
    v, why = ice.select_columns(source, a)
    if v is None:
        return None
    path = {r["label"]: i for i, r in enumerate(f.paths.values())}
    labels = np.asarray(q["labels"])
    v["code"] = np.array([path[x] for x in labels])[v["pid"]]
    if "x" in q:
        v["x"] = q["x"][q["col"][v["index"]]]
    v["unique"] = np.isin(why, (0, 2))
    v["label"] = np.array([x + "/" + branch for x in labels for branch in ("centre", "far", "near")])[
        3 * v["pid"] + v["branch"]
    ]
    return v


def unique_columns(v, pts):
    if v is None:
        return set()
    found = set()
    for label in np.unique(v["label"]):
        pick = (v["label"] == label) & v["unique"]
        n = np.bincount(v["frame"][pick], minlength=len(pts))
        for i in np.flatnonzero(n >= 3):
            found.add((label, int(pts[i])))
    return found


def surface(w, f, c, cam, mag, q, extra, v, live, alternate=None):
    """Both lattices keep their own median, row time and physical station."""
    size = len(c.pts)
    cols = []
    names = []

    def add(grid, label, frame, pid, s, xy, normal):
        if not len(frame):
            return
        z = auto.physical_rows(f, frame, pid, s, xy, normal, np.ones(len(frame)), np.zeros(len(frame)))
        B, err, _ = fit.matrix(cam, c, f, mag, z)
        S, med = by_median(frame, err, size, band=0.30)
        ids = np.flatnonzero(np.isfinite(med))
        cols.append(S[ids] @ B)
        names.extend((grid, label, int(c.pts[i])) for i in ids)

    loc, side = np.divmod(q["rail_use"], 2)
    for j, label in enumerate(("top", "bottom")):
        m = (side == j) & q["rail_valid"] & live[q["rail_frame"][loc]]
        x = loc[m]
        xy = q["rail_uv"][x, j].copy()
        xy[:, 1] += rail.SIGNS[j] * q["rail_values"][m, 0]
        add(
            "rail_offset",
            label,
            q["rail_frame"][x],
            np.full(len(x), q["rail_path"][j]),
            q["rail_station"][x],
            xy,
            np.c_[-q["rail_slope"][x, j], np.ones(len(x))],
        )
        hit = (extra["side"] == j) & live[extra["frame"]]
        if hit.any():
            args = [extra[h][hit] for h in ("frame", "pid", "station", "uv")]
            normal = rail.rail_projection(f, cam, *args, 0.0, w["metres"])[1]
            add("dense", label, *args, normal)
    if v is not None:
        for label in np.unique(v["label"][live[v["frame"]]]):
            use = (v["label"] == label) & live[v["frame"]]
            add(
                "ice_offset",
                str(label),
                v["frame"][use],
                v["code"][use],
                v["station"][use],
                np.c_[v["x"][use], v["y"][use]],
                np.c_[-v["slope"][use], np.ones(use.sum())],
            )
    if alternate is not None:
        for label in np.unique(alternate["label"][live[alternate["frame"]]]):
            use = (alternate["label"] == label) & live[alternate["frame"]] & alternate["unique"]
            add(
                "dense",
                str(label),
                alternate["frame"][use],
                alternate["code"][use],
                alternate["station"][use],
                np.c_[alternate["x"][use], alternate["y"][use]],
                np.c_[-alternate["slope"][use], np.ones(use.sum())],
            )
    if not cols:
        return {}, sparse.csr_matrix((0, c.ctrl.size))
    mat = sparse.vstack(cols, format="csr")
    lookup = {key: i for i, key in enumerate(names)}
    rel = [
        (i, lookup["rail_offset", "top", t], name, t)
        for i, (h, name, t) in enumerate(names)
        if h == "ice_offset" and ("rail_offset", "top", t) in lookup
    ]
    if rel:
        mat = sparse.vstack(
            [mat, mat[[i for i, _, _, _ in rel]] - mat[[j for _, j, _, _ in rel]]], format="csr"
        )
        lookup.update({("ice_vs_blue", name, t): len(names) + i for i, (_, _, name, t) in enumerate(rel)})
    return lookup, mat


def motion_limits(f, c, cam, mag, idx, pairs, cadence, live):
    """Individual pair medians plus the actual overlapping 100 ms sector sums."""
    n = len(cadence)
    steps = max(1, round(0.1 / (c.time[1] - c.time[0])))
    m = maximum_filter1d(live, 2 * steps + 3)[idx]
    if not m.any():
        return
    i, uv = idx[m], pairs[m]
    err, jac, valid = recovery.nav.flow_error(f, cam, i, uv)
    i, uv, err = i[valid], uv[valid], err[valid]
    if not len(i):
        return
    M = relative_motion(c, i, uv, jac[valid]) @ sparse.diags(1.0 / mag.ravel())
    norm = np.linalg.norm(err, axis=1)
    A, B = M[0::2], M[1::2]
    T, flow = by_median(i, norm, n, band=0.07)
    valid = np.flatnonzero(np.isfinite(flow))
    delta = err / np.maximum(norm[:, None], 1.0e-8)
    D = T[valid] @ (A.multiply(delta[:, :1]) + B.multiply(delta[:, 1:]))
    y = flow[valid]
    cap = np.where(y < 1.5, 1.47, y + 0.19)
    yield D.tocsr(), -cap - y, cap - y, [("flow", "", int(c.pts[j])) for j in valid]
    if n < steps:
        return
    _, sector, count = recovery.nav.slow_sectors(i, uv, cadence, c.time[1] - c.time[0])
    keys = 3 * i + sector
    start = np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(count >= 8, steps, axis=0).all(-1).ravel()
    )
    if not len(start):
        return
    ix = (start[:, None] + 3 * np.arange(steps)).ravel()
    U = sparse.csr_matrix(
        (np.ones(len(ix)), ix, np.arange(len(start) + 1) * steps), shape=(len(start), 3 * n)
    )
    J = []
    d = []
    for h, P in enumerate((A, B)):
        T, bias = by_median(keys, err[:, h], 3 * n, band=0.08)
        J.append((U @ T) @ P)
        d.append(U @ bias)
    y = np.stack(d, axis=1)
    radius = np.linalg.norm(y, axis=1)
    cap = np.where(radius < 1.0, 0.96, radius + 0.18)
    # Inscribed polygon. Preserve the current origin even at a pre-existing limit.
    for theta in np.arange(8) * np.pi / 8:
        v = np.array([np.cos(theta), np.sin(theta)])
        width = cap * np.cos(np.pi / 16)
        z = y @ v
        yield (v[0] * J[0] + v[1] * J[1]).tocsr(), -width - z, width - z, [
            ("drift", str(j % 3), int(c.pts[j // 3])) for j in start
        ]


def capacity(A, low, high, T, need):
    """Minimax deficit with a verifiable dual lower bound, on a fixed linearization."""
    # Keep all relevant columns, including time links outside the target window.
    if not len(need):
        return None
    # Dropping distant inequalities relaxes the problem. A positive dual bound
    # still proves conflict. A zero bound alone never establishes feasibility.
    touched = np.unique(T.indices)
    active = np.flatnonzero(np.diff(A[:, touched].indptr) > 0)
    block = A[active]
    cols = np.union1d(block.indices, touched)
    C = sparse.vstack([block, -block, -T], format="csr")[:, cols]
    b = np.r_[high[active], -low[active], -need]
    C = sparse.hstack(
        [C, sparse.csr_matrix(np.r_[np.zeros(2 * len(active)), -np.ones(len(need))][:, None])], format="csr"
    )
    cost = np.zeros(C.shape[1])
    cost[-1] = 1.0
    sol = linprog(
        cost,
        A_ub=C,
        b_ub=b,
        bounds=[(None, None)] * (len(cost) - 1) + [(0.0, None)],
        method="highs",
        options={"presolve": False},
    )
    if not sol.success:
        return None
    dual = sol.ineqlin.marginals
    stationarity = C.T @ dual + sol.lower.marginals - cost
    if np.max(abs(stationarity)) > 1.0e-6 or np.max(dual) > 1.0e-7 or abs(sol.fun - b @ dual) > 1.0e-5:
        return None
    return (
        float(sol.fun),
        [
            (int(active[j % len(active)]), float(-dual[j]), "upper" if j < len(active) else "lower")
            for j in np.flatnonzero(dual[: 2 * len(active)] < -1.0e-7)
        ],
        (-dual[2 * len(active) :]).tolist(),
    )


def describe(labels, c, f, a, index):
    for length, kind in labels:
        if index >= length:
            index -= length
            continue
        if isinstance(kind, list):
            return kind[index]
        key, indices = kind
        i = indices[index]
        if key == "control":
            return (key, "ptz"[i % 3], int(c.pts[np.clip(i // 3 - 2, 0, len(c.pts) - 1)]))
        if key == "witness":
            return (key, "", int(c.pts[i]))
        if i >= len(a["path"]):
            i = np.flatnonzero(a["fixed"])[i - len(a["path"])]
        return (key, f.paths[f.keys[a["path"][i]]]["label"], int(c.pts[a["frame"][i]]))
    raise IndexError(index)


class Joint:
    def __init__(
        self, q, extra, v, primary, secondary, shoulder=14, *, proof=True, physical=None, alternate=None
    ):
        self.alternate = alternate
        self.q = q
        self.extra = extra
        self.v = v
        self.values = dict(primary)
        self.values.update(
            {("dense", m, t): x for (h, m, t), x in secondary.items() if h in ("rail_offset", "ice_offset")}
        )
        self.bounds = []
        self.shoulder = shoulder
        self.proof = proof
        self.physical = physical

    def build(self, w, f, a, c, cam, mag, groups, reach, idx, pairs, cadence, margin):
        live = maximum_filter1d(reach[2:-2] > 0, 9)
        lookup, B = surface(w, f, c, cam, mag, self.q, self.extra, self.v, live, self.alternate)
        keys = [key for key in lookup if key in self.values]
        if keys:
            m = B[[lookup[key] for key in keys]]
            y = np.array([self.values[key][0] for key in keys])
            cap = np.where(abs(y) < 4.0, 3.96, abs(y) + 0.72)
            self.bounds.append((m, y - cap, y + cap, keys))
        self.bounds.extend(motion_limits(f, c, cam, mag, idx, pairs, cadence, live))
        if self.physical is not None:
            return fit.target_matrix(cam, c, f, mag, self.physical, groups, margin)
        ids = []
        demand = []
        ticks = []
        sign = []
        for g in groups:
            g["rows"] = []
            for i in g["ids"]:
                for typ in g["grids"]:
                    addr = (typ, g["material"], int(c.pts[i]))
                    if addr not in lookup or addr not in self.values:
                        return None
                    y, lim = self.values[addr]
                    g["rows"].append(len(ids))
                    ids.append(lookup[addr])
                    demand.append(max(0.0, g["sign"] * y - lim + margin))
                    ticks.append(i)
                    sign.append(g["sign"])
        return (sparse.diags(sign) @ B[ids]).tocsr(), np.asarray(demand), np.asarray(ticks)

    def assess(self, c, f, a, limits, low, high, labels, sub, demand, groups, margin):
        if not self.proof:
            return
        for g in groups:
            if g["shortfall"] <= margin or not g["rows"]:
                continue
            ids = np.asarray(g["rows"])
            need = demand[ids] - margin
            peak = int(np.argmax(need))
            # Certify a single binding tick first. Keep the full solve for prediction.
            test = capacity(limits, low, high, sub[ids[peak : peak + 1]], need[peak : peak + 1])
            if (not test or test[0] <= 1.0e-6) and len(ids) <= 32:
                test = capacity(limits, low, high, sub[ids], need)
            elif test:
                test = (*test[:2], (np.arange(len(ids)) == peak).astype(float).tolist())
            if test is None:
                continue
            gap, binding, weights = test
            contributors = []
            for j, price, side in sorted(binding, key=lambda b: -b[1])[:12]:
                kind, label, t = describe(labels, c, f, a, j)
                contributors.append(
                    dict(
                        reason=kind,
                        material=str(label),
                        pts=t,
                        price=price,
                        side=side,
                        bound=float(high[j] if side == "upper" else low[j]),
                    )
                )
            g["capacity"] = dict(
                gap=gap,
                needed=float(need.max()),
                active=len(binding),
                binding=contributors,
                target_weights=weights,
                shoulder=self.shoulder,
            )
            if gap > 1.0e-6:
                # Drop ALL knot, flow, witness and grid bounds. Widen the original
                # per-station tolerances by at least the padding used in the QP.
                n = labels[0][0]
                require(labels[0][1][0] == "station", "incorrect guard order")
                free = capacity(
                    limits[:n],
                    low[:n] - 0.036,
                    high[:n] + 0.036,
                    sub[ids[peak : peak + 1]],
                    need[peak : peak + 1],
                )
                if free:
                    binding = []
                    for j, price, side in free[1]:
                        kind, label, t = describe(labels, c, f, a, j)
                        binding.append(
                            dict(
                                reason=kind,
                                material=str(label),
                                pts=t,
                                price=price,
                                side=side,
                                bound=float(high[j] + 0.036 if side == "upper" else low[j] - 0.036),
                            )
                        )
                    g["capacity"].update(station_gap=free[0], station_binding=binding)


def disputes(primary, second, pts):
    wanted = {}
    for key in primary.keys() | second.keys():
        if key[0] != "rail_offset":
            continue
        x, y = [r.get(key, (None,))[0] for r in (primary, second)]
        if max(abs(x or 0.0), abs(y or 0.0)) >= 4.0 and (
            x is None or y is None or abs(x - y) > 1.5 or (abs(x) < 4.0) != (abs(y) < 4.0)
        ):
            wanted[int(np.searchsorted(pts, key[2])), key[1]] = x, y
    return wanted


def proposals(before, c, f, a, z, v, primary, second, review, step):
    """Original complete windows and sustained second-only runs. Never split for scoring."""
    evidence = {(r["pts"], r["material"]): r for r in review}
    votes = fit.material_support(f, a, z)
    dirs = {(x["material"], int(x["pts"])): x for x in before.get("directions", ()) if int(x["axis"]) == 1}
    unique = unique_columns(v, c.pts)
    windows = [r for r in fit.intervals(before) if r["reason"] in ("rail_offset", "ice_offset")]
    more = [
        dict(programme="", shot="", mount="", reason=h, material=m, pts=t, final=y, limit=lim)
        for (h, m, t), (y, lim) in second.items()
        if h in ("rail_offset", "ice_offset")
    ]
    windows += list(dual.runs(more, step))
    seen = set()
    for r in windows:
        h, name = r["reason"], r["material"]
        key = h, name, r["first_pts"], r["last_pts"]
        if key in seen:
            continue
        seen.add(key)
        start, end = np.searchsorted(c.pts, key[-2:])
        ids = np.arange(start, end + 1)
        sign = float(np.sign(r["peak_px"]))
        rail_target = h == "rail_offset"
        grids = [h, "dense"] if rail_target or all((h, name, int(c.pts[i])) in second for i in ids) else [h]
        readings = np.array(
            [
                [table.get((h, name, int(c.pts[i])), (np.nan,))[0] for i in ids]
                for table in ([primary, second] if len(grids) == 2 else [primary])
            ]
        )
        if not np.any(abs(readings) >= 4.0):
            continue
        values = sign * np.max(sign * readings, axis=0)
        data = dict(
            material=str(name),
            reason=h,
            first_pts=int(c.pts[start]),
            last_pts=int(c.pts[end]),
            support=0,
            grid_count=len(grids),
            source=r.get("source", "primary"),
            peak=float(np.nanmax(abs(readings))),
        )
        g = dict(
            reason=h,
            material=name,
            sign=sign,
            ids=ids,
            value=values,
            axis=1,
            grids=grids,
            limit=4.0,
            record=data,
        )
        outcome = "joint"
        if not np.isfinite(readings).all() or np.min(sign * readings) < 1.5:
            outcome = "remeasure_identity"
        elif np.max(np.ptp(readings, axis=0)) > 1.5:
            outcome = "grid_conflict"
        elif not rail_target and any((name, int(c.pts[i])) not in unique for i in ids):
            outcome = "mixed_or_sparse_columns"
        else:
            support = []
            for i in ids:
                t = int(c.pts[i])
                d = dirs.get((name, t), {})
                other, against, _ = votes(i, "board" if rail_target else name.split(":")[0], 1, sign)
                ok = bool(
                    other
                    or (
                        float(d.get("signal", 0)) * sign > 0
                        and (d.get("support") or d.get("paired") in (True, "True"))
                    )
                )
                support.append(ok)
            data["support"] = int(sum(support))
            if not np.any(np.array(support)[1:] & support[:-1]):
                outcome = "single_layer"
            elif data["peak"] > 6.25:
                outcome = "capacity_first" if len(grids) == 2 else "remeasure_identity"
        data["route"] = outcome
        states = Counter(evidence[t, name]["state"] for t in c.pts[ids] if (t, name) in evidence)
        if states:
            data["reread"] = dict(states)
        yield g


def harm(prior, measured):
    change = auto.compare_values(prior, measured)
    bad = change["new"] + change["missing"] + [x["address"] for x in change["regressions"]]
    return change, {int(addr[2]) for addr in bad}


def completed(groups, pts, primary, second):
    out = []
    for g in groups:
        m = g["material"]
        if all(
            (r := (second if h == "dense" else primary).get((g["reason"], m, int(pts[i])))) is not None
            and abs(r[0]) < r[1]
            for h in g["grids"]
            for i in g["ids"]
        ):
            out.append(int(pts[g["ids"][0]]))
    return out


def blocked_intervals(before, after, pts):
    times = set()
    for row in fit.intervals(after):
        if row["exposures"] < 3 and row["reason"] != "reversal":
            continue
        if not any(
            r["material"] == row["material"]
            and r["reason"] == row["reason"]
            and r["first_pts"] <= row["last_pts"]
            and r["last_pts"] >= row["first_pts"]
            for r in fit.intervals(before)
        ):
            times.update(pts[(pts >= row["first_pts"]) & (pts <= row["last_pts"])].tolist())
    return times


def scale_support(groups, pts, bad):
    """Quarantine actual veto ticks with both sides of their cubic support."""
    scale = np.zeros(len(pts))
    unsafe = maximum_filter1d(np.isin(pts, sorted(bad)), 7)
    good = []
    for g in groups:
        if not unsafe[g["ids"]].any():
            scale[g["ids"]] = 1.0
            good.append(g)
    return np.minimum(recovery.taper(scale > 0, 8), 1.0 - recovery.taper(unsafe, 6)), good



def isolate_update(pts, groups, hits):
    """Protect both adjacent cubics of an observed veto while retaining full target support."""
    from scipy.ndimage import distance_transform_edt
    bad = np.isin(pts, list(hits))
    mask = np.zeros(len(pts),bool)
    for g in groups:
        mask[g["ids"]] = True
    if not bad.any() or not mask.any():
        return None
    distance = distance_transform_edt(~bad)
    if distance[mask].min()<5:
        return None
    width = max(3, min(14,int(distance[mask].min())-2))
    fade = recovery.taper(mask,width)
    fade[distance<=2] = 0.
    return np.pad(fade,(2,2),mode="edge")


def probe_windows(windows, primary, secondary, pts):
    """Keep the full native interval, including a missing edge and both sides of a threshold."""
    chosen = []
    for r in windows:
        h, m = r["reason"], r["material"]
        if h not in ("rail_offset", "ice_offset"):
            continue
        lo, hi = np.searchsorted(pts, [int(r["first_pts"]), int(r["last_pts"])])
        keys = [(h, m, int(pts[i])) for i in range(lo, hi+1)]
        readable = [primary.get(addr, (np.inf,))[0] for addr in keys]
        # Probe every nominal closure and any partially successful interval on either grid.
        if not any(abs(x)<4.0 for x in readable) and not any(abs(secondary.get(key,(np.inf,))[0])<4.0 for key in keys):
            continue
        chosen.append(keys)
    return chosen


def probe_native(w, f, a, cam, q, fixed, windows):
    """No propagation. Rebuild both the station set and the colours under the proposed camera."""
    keys = {key for window in windows for key in window}
    values, details = {}, {}
    ids = sorted({int(np.searchsorted(cam.pts,t)) for h,m,t in keys if h=="rail_offset"})
    scans = dual.native_rails(w,f,cam,ids)
    if scans is not None:
        values.update(policy.replay_supplement(w,f,cam,dual.valid_rails(scans)))
        for (i,j), row in dual.station_changes(fixed,scans).items():
            details["rail_offset",("top","bottom")[j],int(cam.pts[i])] = row
    if any(h=="ice_offset" for h,m,t in keys):
        grid = dual.offset_strips(w, f, cam, q)
        v = physical_columns(f, a, grid) if grid is not None else None
        values.update(dual.ice_values(f,cam,grid,v))
        support = unique_columns(v,cam.pts)
        for h,m,t in keys:
            if h=="ice_offset":
                details[h,m,t] = dict(identity="unique_columns" if (m,t) in support else "mixed_or_sparse")
    return {k:values[k] for k in keys if k in values}, details, scans


def confirmation(windows, primary, secondary, actual):
    """No success through moving, dropping, or substituting an address."""
    def passes(keys, tables):
        return all(key in table and abs(table[key][0]) < table[key][1] for key in keys for table in tables)
    return [{tuple(keys) for keys in windows if passes(keys, tables)}
            for tables in ((primary,), (primary,secondary), (primary,secondary,actual))]


def identities(windows, primary, fixed, fresh, details):
    for key in sorted({k for keys in windows for k in keys}):
        h,m,t = key
        x,y,z = [tab.get(key,(None,))[0] for tab in (primary,fixed,fresh)]
        detail = details.get(key,{})
        if None in (x,y,z):
            decision = "missing"
        elif detail.get("identity") not in ("same_stations","membership_change","unique_columns"):
            decision = "uncertain_identity"
        elif max(x,y,z)-min(x,y,z) > 1.5 or min(x,y,z)<0<max(x,y,z):
            decision = "inconsistent"
        else:
            decision = "supported"
        yield dict(reason=h,material=m,pts=int(t),primary=x,fixed=y,fresh=z,state=decision,**detail)


class MeasuredJoint(Joint):
    """Add a separate response at the actual stations selected after motion, keeping both older rows."""
    def __init__(self, *args, live_grid, live_values, **kwargs):
        super().__init__(*args, **kwargs)
        self.live_grid = live_grid
        self.live_values = live_values

    def build(self,w,f,a,c,cam,mag,groups,reach,idx,pairs,cadence,margin):
        fixed = super().build(w,f,a,c,cam,mag,groups,reach,idx,pairs,cadence,margin)
        if fixed is None:
            return None
        target,demand,ticks = fixed
        if not self.live_grid:
            return fixed
        live = maximum_filter1d(reach[2:-2]>0,9)
        lookup,B = surface(w,f,c,cam,mag,self.q,self.live_grid,None,live)
        ids, need, t, sign = [],[],[],[]
        for g in groups:
            if g["reason"]!="rail_offset":
                continue
            for i in g["ids"]:
                key = (g["reason"],g["material"],int(c.pts[i]))
                addr = ("dense",key[1],key[2])
                if addr not in lookup or key not in self.live_values:
                    return None
                y,lim = self.live_values[key]
                g["rows"].append(len(demand)+len(ids))
                ids.append(lookup[addr])
                need.append(max(0.,g["sign"]*y-lim+margin))
                sign.append(g["sign"])
                t.append(i)
        if not ids:
            return fixed
        return (sparse.vstack([target,sparse.diags(sign)@B[ids]],format="csr"),
                np.r_[demand,need],np.r_[ticks,t])


def joint_shot(w, k, f, a, seed, c, before, result, *, source=None):
    """Preserve the preceding winner, including source readings absent from the cold alarm list."""
    from ..review.ptz_batch import raw_values, resolved_windows, repair_counts
    from ..review.ptz_comparison import replace_camera

    if "supplement" not in before:
        return
    root = source if source is not None else auto.variant(w, "initial")["solution"].parent
    parent = result["selected"]
    info = result["initial"] if parent == "initial" else result["trials"][parent]["verification"]
    path = root / parent / (k + ".npz")
    require(digest(path) == info["camera"], "joint parent changed")
    cam = replace_camera(path)
    cold = auto.signals(before)
    primary = raw_values(root, k, parent, info, before["alarm_px"])
    secondary = policy.replay_supplement(w, f, cam, before["supplement"])
    wanted = disputes(primary, secondary, c.pts)
    review = dual.review_rails(w, cam, f, wanted)
    file = auto.variant(w, "supplement")["solution"] / (k + ".disagreement.csv")
    csv_file(file, review, fields=None if review else ["pts", "material", "state"])
    log = dict(parent=parent, reread=digest(file), states=dict(Counter(r["state"] for r in review)), units=[])
    result["joint"] = log
    z = replay.arrays(root / "initial" / (k + ".npz"))
    require(digest(path.with_suffix(".pixels.npz")) == info["ledger"], "joint measurements changed")
    q = replay.arrays(path.with_suffix(".pixels.npz"))
    v = physical_columns(f, a, q)
    grid = dual.offset_strips(w, f, cam, q)
    alternate = physical_columns(f, a, grid) if grid is not None else None
    ice_secondary = dual.ice_values(f, cam, grid, alternate)
    secondary.update(ice_secondary)
    former = physical_columns(f, a, grid, legacy_grid=True) if grid is not None else None
    prior_ice = dual.ice_values(f, cam, grid, former)
    if former is not None:
        log["identity_changed"] = int(np.sum(former["unique"] != alternate["unique"]))
    if grid is not None:
        raw = file.with_suffix(".ice.npz")
        auto.save_arrays(raw, **grid, camera=info["camera"], source=w["source_sha256"], tb=w["tb"])
        log["grid"] = digest(raw)

    def write_ice(final, selected):
        target = file.with_suffix(".ice.csv")
        if prior_ice:
            projected = replace_camera(auto.camera_path(auto.variant(w, selected), k) if selected != parent
                                       else path)
            legacy = dual.ice_values(f, projected, grid, former)
            old_file = file.with_suffix(".legacy.csv")
            csv_file(old_file, [dict(reason=h, material=m, pts=t, initial=x, limit=lim,
                                     final=legacy.get((h,m,t),(None,))[0],
                                     corrected=final.get((h,m,t),(None,))[0]) for (h,m,t),(x,lim) in prior_ice.items()])
            log["legacy"] = digest(old_file)
        if not ice_secondary:
            return
        csv_file(
            target,
            [
                dict(
                    reason=h,
                    material=m,
                    pts=t,
                    limit=limit,
                    primary=primary.get((h, m, t), (None,))[0],
                    initial=x,
                    final=final.get((h, m, t), (None,))[0],
                )
                for (h, m, t), (x, limit) in ice_secondary.items()
            ],
        )
        log.update(ice=digest(target), ice_version=selected)

    write_ice(ice_secondary, parent)
    all_groups = list(proposals(before, c, f, a, z, v, primary, secondary, review, w["step"]))
    log["units"] = [g["record"] for g in all_groups]
    # A full contour without two direct endpoints never supplies a PTZ correction.
    # Repeat its peak on other footprints and retain the result for the identity queue.
    direct = {(str(q["band_labels"][int(pid)]), int(i)) for i, pid, *_ in q.get("tip_pairs", ())}
    requests = []
    for r in fit.intervals(before):
        if r["reason"] != "ring_contour":
            continue
        name = r["material"]
        lo, hi = np.searchsorted(c.pts, [r["first_pts"], r["last_pts"]])
        if any((name, i) in direct for i in range(lo, hi + 1)):
            continue
        addresses = [
            (primary[("ring_contour", name, int(c.pts[i]))][0], i)
            for i in range(lo, hi + 1)
            if ("ring_contour", name, int(c.pts[i])) in primary
        ]
        if not addresses:
            continue
        y, i = max(addresses, key=lambda pair: abs(pair[0]))
        if abs(y) >= 8.0:
            requests.append(
                dict(
                    reason="ring_contour",
                    material=name,
                    ids=[i],
                    value=y,
                    first_pts=int(c.pts[lo]),
                    last_pts=int(c.pts[hi]),
                )
            )
    reviewed = ring_repeat(w, f, cam, dict(q=q), requests)
    for r in requests:
        i = r["ids"][0]
        again = reviewed.get((r["material"], i), {})
        log["units"].append(
            dict(
                reason=r["reason"],
                material=r["material"],
                route="unpaired_contour",
                first_pts=r["first_pts"],
                last_pts=r["last_pts"],
                peak_pts=int(c.pts[i]),
                support=0,
                peak=r["value"],
                reread=again.get("state", "occluded_or_outside"),
                repeated=again.get("measured"),
                reads=again.get("reads", []),
            )
        )
    gs = [g for g in all_groups if g["record"]["route"] == "joint"]
    large = [g for g in all_groups if g["record"]["route"] == "capacity_first"]

    def solve(branch, wide=False, proof=False):
        joint = Joint(
            q,
            before["supplement"],
            v,
            primary,
            secondary,
            shoulder=24 if wide else 14,
            proof=proof,
            alternate=alternate,
        )
        return fit.solve_system(
            w, k, f, a, c, cam, z, before, branch, None, coupled=joint, margin=0.10, steady=wide
        )

    if large:
        # A positive deficit for just one exposure rules out completion of
        # that whole interval. Retain all of it in the original denominator.
        peaks = [dict(g, ids=g["ids"][[np.argmax(abs(g["value"]))]]) for g in large]
        screened = solve(peaks, proof=True)
        for g, h in zip(large, peaks):
            cap = h.get("capacity", {})
            data = g["record"]
            data.update(capacity=cap, peak_pts=int(c.pts[h["ids"][0]]), shortfall=h.get("shortfall"))
            if screened is None:
                data["route"] = "incomplete_system"
            elif cap.get("station_gap", 0.0) > 1.0e-6:
                data["route"] = "projection_conflict"
            else:
                data["route"] = "expanded_time"
                gs.append(g)
    if not gs and not probe_windows(fit.intervals(before), primary, secondary, c.pts):
        return
    expanded = any(g["record"]["route"] == "expanded_time" for g in gs)
    state = solve(gs, wide=expanded, proof=True) if gs else None
    eligible = []
    for g in gs:
        r = g["record"]
        if state is None:
            r.update(route="missing_station_or_infeasible")
            continue
        r.update(shortfall=g["shortfall"])
        if "capacity" in g:
            r["capacity"] = g["capacity"]
        if g.get("capacity", {}).get("gap", 0.0) > 1.0e-6:
            r["route"] = "projection_conflict"
        elif g["shortfall"] <= 0.12:
            eligible.append(g)
        else:
            r["route"] = "temporal_capacity"
    if not eligible and not probe_windows(fit.intervals(before), primary, secondary, c.pts):
        return
    if eligible and len(eligible) != len(gs):
        state = solve(eligible, wide=any(g["record"]["route"] == "expanded_time" for g in eligible))
    prior_count = repair_counts(resolved_windows(before["tables"][2], cold, primary, w["step"]))["resolved"]
    prior_regions = fit.direct_print(q, c.pts, before["alarm_px"])
    winners = []

    def candidate(label, subset, state, scale):
        item = dict(parent=parent, targets=[int(c.pts[g["ids"][0]]) for g in subset])
        result["trials"][label] = item
        bad = set()
        if state is None:
            item["decision"] = "unsolved"
            return bad
        trial = recovery.combine_local(c, cam, state, scale)
        if auto.model_samples(trial, f)["invalid"].any():
            item["decision"] = "invalid"
            return bad
        new = station_replay(f, a, trial, z["station"])
        risk = recovery.window_guard(z["err"], state["parent"]["err"], new["err"], state["opposed"])
        if risk.any():
            bad.update(c.pts[a["frame"][risk]].tolist())
        extra = policy.replay_supplement(w, f, trial, before["supplement"])
        extra.update(dual.ice_values(f, trial, grid, alternate))
        diff, hits = harm(secondary, extra)
        bad.update(hits)
        item["secondary_recovered"] = len(diff["recovered"])
        veto = False
        for is_ice in (False, True):
            left, right = [
                {key: val for key, val in entries.items() if (key[0] == "ice_offset") == is_ice}
                for entries in (secondary, extra)
            ]
            if not policy.nontrading(left, right):
                veto = True
                # A negative aggregate identifies bad local domains even if
                # no individual crossing occurred. Do not let one grid pay
                # for another grid's regression.
                for block in fit.components(subset, 6):
                    t0 = min(int(c.pts[g["ids"][0]]) for g in block)
                    t1 = max(int(c.pts[g["ids"][-1]]) for g in block)
                    local = {key: val for key, val in left.items() if t0 <= key[2] <= t1}
                    if auto.compare_values(local, right)["excess_gain"] < -1.0e-9:
                        bad.update(int(c.pts[g["ids"][0]]) for g in block)
        if prior_ice and not policy.nontrading(prior_ice, dual.ice_values(f, trial, grid, former)):
            item["legacy_trade"] = True
            veto = True
        if bad or veto:
            item.update(
                decision="window_precheck" if risk.any() else "supplement_trade", risk_pts=sorted(bad)
            )
            return bad
        # Verify the complete shot. The proposal cannot substitute its own sampling for the publication detector.
        dest = auto.variant(w, label)
        changes = state["delta"] * np.pad(scale, (2, 2), mode="edge")[:, None]
        obj = dict(z, **new)
        obj.update(
            ctrl=trial.ctrl,
            dt=trial.dt,
            first=trial.first,
            parent_camera=info["camera"],
            adjusted_indices=np.flatnonzero(np.any(changes != 0.0, axis=1)),
            adjustment=changes,
        )
        auto.save_arrays(auto.camera_path(dest, k), **obj)
        item, after = auto.check_trial(w, k, f, a, seed, c, before, dest, item)
        result["trials"][label] = item
        if after is None:
            bad.update(item.get("risk_pts", ()))
            for r in item.get("regressions", ()):
                if r.get("reason") == "local":
                    bad.update(range(int(r["first_pts"]), int(r["last_pts"]) + 1, w["step"]))
            item["risk_pts"] = sorted(bad)
            return bad
        measured = auto.signals(after)
        change, hits = harm(primary, measured)
        bad.update(hits)
        bad.update(harm(cold, measured)[1])
        regions = fit.direct_print(after["extra"], c.pts, before["alarm_px"])
        bad.update(harm(prior_regions, regions)[1])
        bad.update(blocked_intervals(before, after, c.pts))
        # Keep previously completed primary windows intact even at subthreshold ticks.
        for r in fit.intervals(before):
            if r["reason"] not in ("rail_offset", "ice_offset", "ice_vs_blue", "ring_tips", "ring_contour"):
                continue
            keys = [
                (r["reason"], r["material"], t) for t in range(r["first_pts"], r["last_pts"] + 1, w["step"])
            ]
            if all(a in primary and abs(primary[a][0]) < primary[a][1] for a in keys):
                bad.update(a[2] for a in keys if a not in measured)
        closed = completed(subset, c.pts, measured, extra)
        counts = repair_counts(resolved_windows(before["tables"][2], cold, measured, w["step"]))
        item.update(
            parent_recovered=len(change["recovered"]),
            parent_lost=change["missing"],
            parent_new=change["new"],
            parent_regressions=change["regressions"],
            risk_pts=sorted(bad),
            repair_counts=counts,
            complete_delta=counts["resolved"] - prior_count,
            completed_targets=closed,
        )
        if item["decision"] == "accept":
            if bad or change["excess_gain"] < 0.0 or item["complete_delta"] < 0:
                item["decision"] = "joint_trade"
            elif not closed and item["complete_delta"] == 0:
                item["decision"] = "no_complete_target"
            elif policy.audit_secondary(w, k, f, before, item, dest["solution"].parent, label):
                winners.append(
                    (counts["resolved"], len(closed), len(diff["recovered"]), item["excess_gain"], label)
                )
        print(k, label, item["decision"], "completed", len(closed), "risk", len(bad), flush=True)
        return bad

    bad = candidate("joint", eligible, state, np.ones(len(c.pts))) if eligible else set()
    if (
        eligible and not bad
        and not winners
        and not expanded
        and result["trials"]["joint"]["decision"] in ("motion_tail", "supplement_trade")
    ):
        state = solve(eligible, wide=True)
        if state is not None:
            bad = candidate("joint_wide", eligible, state, np.ones(len(c.pts)))
    previous = eligible
    depth = 0
    while state is not None and bad and not winners:
        scale, keep = scale_support(previous, c.pts, bad)
        if not keep or not np.any(scale > 0.0) or (depth and len(keep) >= len(previous)):
            break
        label = "joint_safe" + (str(depth) if depth else "")
        hits = candidate(label, keep, state, scale)
        if not hits - bad:
            break
        bad.update(hits)
        previous = keep
        depth += 1
    # Compare with the previous optimum, never the cold camera alone. A new station
    # can supply a repair constraint only after the old residual has been replayed.
    baseline = max(winners)[-1] if winners else parent
    if baseline == parent:
        current, second, point, packet = primary, secondary, cam, q
    else:
        dest = auto.variant(w,baseline)["solution"]
        point = replace_camera(dest/(k+".npz"))
        packet = replay.arrays(dest/(k+".pixels.npz"))
        current = raw_values(dest.parent,k,baseline,result["trials"][baseline]["verification"],before["alarm_px"])
        second = policy.replay_supplement(w,f,point,before["supplement"])
        second.update(dual.ice_values(f,point,grid,alternate))
    windows = probe_windows(fit.intervals(before),current,second,c.pts)
    data = dict(parent=baseline, windows=len(windows), actions=[])
    log["footprint"] = data
    if windows:
        from ..review.ptz_protection import all_columns
        fresh, details, raw_sites = probe_native(w,f,a,point,packet,before["supplement"],windows)
        review = list(identities(windows,current,second,fresh,details))
        path0 = file.with_suffix(".footprint.csv")
        all_columns(path0,review)
        data["review"] = digest(path0)
        if raw_sites is not None:
            auto.save_arrays(path0.with_suffix(".npz"), **raw_sites, pts=c.pts, tb=w["tb"], source=w["source_sha256"])
            data["sites"] = digest(path0.with_suffix(".npz"))
        by_addr = {(r["reason"],r["material"],r["pts"]):r for r in review}
        done = confirmation(windows,current,second,fresh)
        data["before"] = list(map(len,done))
        # Solve about the same original parent as the first trial. Old and
        # current stations then have independent Jacobians in a common chart.
        live_grid = dual.valid_rails(raw_sites) if raw_sites is not None else None
        measured = policy.replay_supplement(w,f,cam,live_grid) if live_grid else {}
        retry = []
        by_span = {(g["reason"],g["material"],int(c.pts[g["ids"][0]]),int(c.pts[g["ids"][-1]])):g for g in all_groups}
        for window in windows:
            h,m,t = window[0]
            entry = dict(reason=h,material=m,first_pts=t,last_pts=window[-1][2])
            data["actions"].append(entry)
            g = by_span.get((h,m,t,window[-1][2]))
            if tuple(window) in done[2]:
                entry["route"] = "passed"
            elif any(by_addr[key]["state"]!="supported" for key in window):
                entry["route"] = "identity_review"
            elif g is None or g["record"]["support"] < 2 or len(g["grids"])<2:
                entry["route"] = "insufficient_support"
            elif g.get("capacity",{}).get("station_gap",0.) > 1.e-6:
                entry["route"] = "upstream"
            else:
                entry["route"] = "solve"
                retry.append(dict(g,entry=entry))
        if retry:
            extension = MeasuredJoint(q,before["supplement"],v,primary,secondary,shoulder=26,
                                      alternate=alternate,live_grid=live_grid,live_values=measured)
            state = fit.solve_system(w,k,f,a,c,cam,z,before,retry,None,coupled=extension,margin=.13,steady=True)
            if state is not None:
                for g in retry:
                    g["entry"]["shortfall"] = g["shortfall"]
                viable = [g for g in retry if g["shortfall"] < .13]
                if viable:
                    if len(viable)!=len(retry):
                        extension.bounds.clear()
                        state = fit.solve_system(w,k,f,a,c,cam,z,before,viable,None,coupled=extension,
                                                 margin=.13,steady=True)
                    if state is not None:
                        trial = recovery.combine_local(c,cam,state,np.ones(len(c.pts)))
                        # Expensive whole-shot scan is still required before publication.
                        label = "joint_native"
                        start = len(winners)
                        hits = candidate(label,viable,state,np.ones(len(c.pts)))
                        if hits and len(winners)==start:
                            # Restrict only the additional correction. Keep the earlier winner
                            # exactly outside the support of the changed control points.
                            base_delta = np.zeros_like(state["delta"])
                            if baseline!=parent:
                                with np.load(dest/(k+".npz")) as saved:
                                    base_delta = saved["adjustment"]
                            blend = isolate_update(c.pts,viable,hits)
                            if blend is not None:
                                change = base_delta+blend[:,None]*(state["delta"]-base_delta)
                                label = "joint_isolated"
                                compact = dict(state,delta=change)
                                trial = recovery.combine_local(c,cam,compact,np.ones(len(c.pts)))
                                candidate(label,viable,compact,np.ones(len(c.pts)))
                        if len(winners)>start:
                            entry = result["trials"][label]
                            out = auto.variant(w,label)["solution"]
                            new = raw_values(out.parent,k,label,entry["verification"],before["alarm_px"])
                            new_secondary = policy.replay_supplement(w,f,trial,before["supplement"])
                            new_secondary.update(dual.ice_values(f,trial,grid,alternate))
                            native, dd, _ = probe_native(w,f,a,trial,replay.arrays(out/(k+".pixels.npz")),
                                                         before["supplement"],windows)
                            check = confirmation(windows,new,new_secondary,native)
                            path1 = file.with_suffix(".proposal.csv")
                            all_columns(path1,list(identities(windows,new,new_secondary,native,dd)))
                            data.update(proposal=digest(path1),after=list(map(len,check)))
                            if (any(x-y for x,y in zip(done,check)) or not check[2]-done[2]
                                    or harm(current,new)[1] or not policy.nontrading(second,new_secondary)
                                    or not policy.nontrading(fresh,native)):
                                entry["decision"]="footprint_trade"
                                winners.pop()
                            else:
                                winners[:] = winners[-1:]
    if winners:
        result["selected"] = max(winners)[-1]
        winner = replace_camera(auto.camera_path(auto.variant(w, result["selected"]), k))
        write_ice(dual.ice_values(f, winner, grid, alternate), result["selected"])


def ring_repeat(w, f, c, before, groups):
    """Re-read shifted whole contours at the same tips, without changing the primary footprint."""
    from ..review import ptz_ring_check as ring, ptz_visual_check as visual
    from ..review.ptz_pixels import people
    from ..review.ptz_inputs import frames

    requested = {(g["material"], int(i)) for g in groups if g["reason"].startswith("ring_") for i in g["ids"]}
    if not requested:
        return {}
    boxes, clock = people(w, c.pts)
    require(np.array_equal(clock, c.pts), "ring repeat clock")
    cfg = visual.policy(w)
    hud = cfg["hud"] if cfg else w["hud"]
    gates = {x["pts"]: x["xy_bounds"] for x in w["gates"]}
    labels = before["q"]["band_labels"]
    grids = ring.contour_grid(f, c, sorted({m.split(":")[0] for m, i in requested}))
    ids = np.unique([i for m, i in requested])
    readings = {}
    for ii, planes, _ in frames(w, c.pts[ids[0] : ids[-1] + 1]):
        i = int(ids[0] + ii)
        if i not in ids:
            continue
        if not boxes[i]:
            continue
        hide = [*hud, *boxes[i]] + ([gates[c.pts[i]]] if c.pts[i] in gates else [])
        for pid, outer, small, big in grids.get(i, ()):
            name = str(labels[pid])
            if (name, i) not in requested:
                continue
            seen = {policy.footprint_key(big)}
            tries = []
            values = []
            for phase, s, b in policy.ring_phases(small, big, None):
                key = policy.footprint_key(b)
                if key in seen:
                    continue
                seen.add(key)
                v = np.asarray(ring.measure_band(planes[0], hide, outer, s, b), float)
                tries.append(dict(phase=phase, code=int(v[0])))
                if v[0] == 0:
                    delta = (v[10] + b[0] - big[0], v[11] + b[1] - big[1], v[-1] + b[0] - big[0])
                    values.append(delta)
                    tries[-1].update(dx=delta[0], dy=delta[1], arc=delta[2])
            dx, verdict = policy.grid_consensus(values)
            readings[name, i] = dict(
                pts=int(c.pts[i]), material=name, measured=dx, state=verdict, reads=tries
            )
    return readings


def dispatch(w, k, f, a, c, cam, z, before, q, groups, physical, primary, secondary, log):
    """Separate inadequate time support from conflicts that persist with free control amplitudes."""
    v = physical_columns(f, a, q)
    retry = ring_repeat(w, f, c, before, groups)
    log["reread"] = list(retry.values())
    routes = log["routes"] = []
    for index, branch in enumerate(fit.components(groups, 20)):
        row = dict(
            first_pts=int(c.pts[min(g["ids"][0] for g in branch)]),
            last_pts=int(c.pts[max(g["ids"][-1] for g in branch)]),
            materials=sorted({str(g["material"]) for g in branch}),
            needed=max(float(abs(g["value"]).max() - g["limit"]) for g in branch),
            domains=[],
        )
        routes.append(row)
        conflict = False
        for g in branch:
            if not g["reason"].startswith("ring_"):
                continue
            for j, (i, y) in enumerate(zip(g["ids"], g["value"])):
                r = retry.get((g["material"], i), {})
                if (
                    r.get("measured") is not None
                    and y * r["measured"] > 0.0
                    and abs(y - r["measured"]) <= 5.0
                ):
                    g["value"][j] = g["sign"] * max(abs(y), abs(r["measured"]))
                conflict |= r.get("state") in ("disagreement", "arc_disagreement") or (
                    r.get("measured") is not None and abs(y - r["measured"]) > 5.0
                )
        # First test all simultaneous guards, then examine the relaxed station-only
        # dual. A time extension cannot fix a strict station-only contradiction.
        for width in (10, 32):
            joint = Joint(q, before["supplement"], v, primary, secondary, shoulder=width, physical=physical)
            for g in branch:
                g.pop("capacity", None)
            step = fit.solve_system(
                w, k, f, a, c, cam, z, before, branch, physical, steady=True, coupled=joint
            )
            if step is None:
                row.update(route="incomplete_system")
                break
            worst = max(branch, key=lambda g: g["shortfall"])
            cap = max((g.get("capacity", {}) for g in branch), key=lambda r: r.get("station_gap", 0.0))
            row["domains"].append(dict(shoulder=width, shortfall=worst["shortfall"], capacity=cap))
            if conflict:
                row.update(route="remeasure_identity")
                break
            if cap.get("station_gap", 0.0) > 1.0e-5:
                row.update(route="projection_conflict")
                break
            if worst["shortfall"] <= 0.055:
                row.update(route="local_ptz" if width == 10 else "expanded_time")
                yield index, branch, step
                break
        else:
            row.update(route="temporal_or_control_limit")


def cold_context(w, k, item):
    """Resume after both upstream tapers, using only this shot's frozen observations."""
    import cv2
    from ..review.ptz_acceptance import table
    from ..review.ptz_batch import raw_values
    from .ptz_resection import lens_domain

    cv2.setNumThreads(1)
    root = w["out"] / "automatic"
    start = auto.variant(w, "initial")
    require(digest(auto.camera_path(start, k)) == item["initial"]["camera"], "changed initial camera")
    a, seed, c = replay.packet(start, k)
    f = auto.field(w)
    f.core.motion_projection_threads = 1
    limit = (w.get("print_groups") or {}).get("alarm_px", 4.0)
    before = raw_values(root, k, "initial", item["initial"], limit, restore=True)
    r = before["r"]
    r.update(replay.motion(w, k, c, f))
    with np.load(auto.camera_path(start, k)) as z:
        r.update(final=z["err"], protected_zoom=len(c.rig) == 57)
    if len(c.rig) in (43, 57):
        zoom = np.exp(auto.model_samples(c, f)["ptz"][:, :, 2])
        r["lens_margin"] = lens_domain(c.rig, zoom.ravel())[0].reshape(zoom.shape)
    require(np.array_equal(r["pts"], c.pts), "cold replay clock")
    policy.restore(w, k, f, c, before, item)
    path = root / "response" / (k + ".directions.csv")
    before["directions"] = table(path) if path.exists() else []
    return f,a,seed,c,before


def finish_shot(w,k,item):
    f,a,seed,c,before = cold_context(w,k,item)
    root = w["out"]/"automatic"
    limit = before["alarm_px"]
    prior = item["selected"]
    joint_shot(w, k, f, a, seed, c, before, item)
    name = item["selected"]
    if name != prior:
        item["final"] = item["trials"][name]["verification"]
        policy.publish_guards(before, name, item, root, k, limit)
        policy.final_secondary(w, k, f, before, root, item)
    return item


def finish(w, info, workers):
    """Make repeated calls idempotent. Keep every upstream winner and its ledger."""
    from concurrent.futures import ProcessPoolExecutor
    from ..review.ptz_audit import save_json

    root = w["out"] / "automatic"
    pending = [k for k, it in info["shots"].items() if "supplement" in it and "joint" not in it]
    if not pending:
        return info
    require(info["binding"] == auto.signatures(w), "changed inputs before joint review")
    with ProcessPoolExecutor(min(workers, len(pending))) as pool:
        jobs = {
            k: pool.submit(finish_shot, w, k, info["shots"][k])
            for k in sorted(pending, key=lambda k: -len(w["shots"][k]["pts"]))
        }
        updated = {k: j.result() for k, j in jobs.items()}
    if not (root / "before_joint.json").exists():
        save_json(root / "before_joint.json", info)
    from . import ptz_rebundle
    combined = dict(info["shots"], **updated)
    ptz_rebundle.retry(w,combined)
    result = auto.summarize(w, combined, info["binding"])
    for k, item in updated.items():
        save_json(root / (k + ".json"), item)
    return result
