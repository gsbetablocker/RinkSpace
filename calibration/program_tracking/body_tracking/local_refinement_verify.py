"""Exact exterior audit and bounded-time sampling plan; planning never counts as a sweep."""

from fractions import Fraction
from itertools import groupby

import numpy as np

from rinkspace.local_refinement.contracts import intervals, require, spans
from .local_refinement_splice import IK, LEGS, LINEAGE, OLD_BINDINGS, Q, RATE, bound_rates, seconds


def grid_plan(times, domain=None, max_step_ns=100_000):
    require(0 < max_step_ns <= 100_000 and len(times) >= 2, "invalid sweep step")
    use = sorted(range(len(times) - 1) if domain is None else set(domain))
    require(use and use[0] >= 0 and use[-1] < len(times) - 1, "empty or out-of-range sweep")
    counts, peak = {}, 0
    for i in use:
        width = Fraction(times[i + 1]) - Fraction(times[i])
        require(width > 0, "non-positive interval")
        counts[i] = -(-width // max_step_ns)
        peak = max(peak, width / counts[i])
    ranges = spans(use)
    blocks = []
    for steps, keys in groupby(use, counts.get):
        blocks.extend(dict(intervals=s, steps=steps) for s in spans(keys))
    return dict(
        ranges=ranges,
        interval_count=len(use),
        components=len(ranges),
        subdivision_runs=blocks,
        expected_samples=sum(counts.values()) + len(ranges),
        max_step_ns=float(peak),
    )


def check_grid(times, actual, domain=None):
    expected = grid_plan(times, domain)
    require(intervals(actual["ranges"]) == intervals(expected["ranges"]), "missing sweep interval")
    wanted = intervals(expected["ranges"])
    seen = {}
    for run in actual["subdivision_runs"]:
        for k in intervals([run["intervals"]]):
            require(k not in seen and k in wanted, "overlap or invalid run")
            n = run["steps"]
            require(
                type(n) is int and n > 0 and Fraction(times[k + 1]) - Fraction(times[k]) <= n * 100_000,
                "under-sampled interval",
            )
            seen[k] = n
    require(
        seen.keys() == intervals(expected["ranges"])
        and len(seen) == actual["interval_count"]
        and actual["components"] == expected["components"],
        "incomplete sweep",
    )
    require(
        sum(seen.values()) + expected["components"] == actual["unique_samples"] == actual["expected_samples"]
        and max(float((Fraction(times[k + 1]) - Fraction(times[k])) / steps) for k, steps in seen.items())
        <= actual["max_step_ns"]
        <= 100_000,
        "sweep cardinality",
    )
    require(
        actual["own_boot"] and not actual["hard_hit_count"] and not actual["hit_evidence"],
        "rigid collision",
    )


def _values(x, y, r, target, scale):
    """Use stored values at original knots. Only inserted knots need algebraic subdivision."""
    idx = x.searchsorted(target)
    out, slope = y[idx].copy(), r[idx].copy()
    new = x[idx] != target
    if new.any():
        left = idx[new] - 1
        a, b = x[left] / 1_000_000_000, x[left + 1] / 1_000_000_000
        if scale != 1.0e-9:
            a, b = x[left] * scale, x[left + 1] * scale
        dt = (b - a)[:, None, None]
        seconds = target[new] / 1_000_000_000 if scale == 1.0e-9 else target[new] * scale
        u = (seconds - a)[:, None, None] / dt
        c0, v0, v1 = y[left], r[left], r[left + 1]
        c1 = dt * v0
        c2 = 3 * (y[left + 1] - c0) - dt * (2 * v0 + v1)
        c3 = 2 * (c0 - y[left + 1]) + dt * (v0 + v1)
        out[new] = c0 + u * (c1 + u * (c2 + u * c3))
        slope[new] = (c1 + u * (2 * c2 + u * 3 * c3)) / dt
    return out, slope


def curve_difference(axis, before, after, *, value_tol, rate_tol, scale=1.0e-9):
    """Compare Hermite polynomials by their endpoint data on the common partition.

    Keep joint channels separate: an edited left chain never grants right-chain writes.
    Both intervals incident to a changed boundary derivative are affected.
    """
    require(
        np.isfinite([value_tol, rate_tol, scale]).all()
        and value_tol >= 0
        and rate_tol >= 0
        and scale > 0
        and np.all(np.diff(axis) > 0),
        "curve policy",
    )
    for x, d, r in (before, after):
        require(
            x.dtype.kind in "iu"
            and x.ndim == 1
            and x[0] == axis[0]
            and x[-1] == axis[-1]
            and np.all(np.diff(x) > 0)
            and np.isin(axis, x).all(),
            "curve coverage",
        )
        require(
            d.shape == r.shape
            and d.ndim == 3
            and len(d) == len(x)
            and np.isfinite(d).all()
            and np.isfinite(r).all(),
            "curve data",
        )
    require(before[1].shape[1:] == after[1].shape[1:], "changed channels")
    grid = np.union1d(before[0], after[0])
    changed_grid = np.setxor1d(before[0], after[0], assume_unique=True)
    inserted = set((np.searchsorted(axis, changed_grid) - 1).tolist())
    val = np.zeros((len(axis) - 1, before[1].shape[1]))
    rate = np.zeros_like(val)
    for start in range(0, len(grid), 8192):
        t = grid[start : start + 8192]
        v0, d0 = _values(*before, t, scale)
        v1, d1 = _values(*after, t, scale)
        for side in ("left", "right"):
            interval = np.searchsorted(axis, t, side=side) - 1
            valid = (interval >= 0) & (interval < len(axis) - 1)
            for accum, a, b in [(val, v0, v1), (rate, d0, d1)]:
                np.maximum.at(accum, interval[valid], np.max(abs(a[valid] - b[valid]), axis=2))
    changed = (val > value_tol) | (rate > rate_tol)
    actual = set(np.flatnonzero(changed.any(axis=1)).tolist())
    pure = inserted - actual
    return dict(
        grid_changed=inserted,
        changed=actual,
        only_refined=pure,
        mask=changed,
        value=val,
        rate=rate,
        old_knots=len(before[0]),
        new_knots=len(after[0]),
        inserted_knots=len(grid) - len(before[0]),
        removed_knots=len(grid) - len(after[0]),
    )


def curve_audits(diff, pose, permitted, policy, proof):
    for col in range(diff["mask"].shape[1]):
        affected = set(np.flatnonzero(diff["mask"][:, col]).tolist())
        grid = diff["grid_changed"]
        outside = ~permitted[:, col]
        yield dict(
            channel=f"stance.{col}",
            pose_neighbor_intervals=spans(np.flatnonzero(pose[:, col])),
            grid_changed_intervals=spans(grid),
            only_refined_intervals=spans(grid - affected),
            curve_change_intervals=spans(affected),
            unresolved_intervals=[],
            **{key: diff[key] for key in ("old_knots", "new_knots", "inserted_knots", "removed_knots")},
            comparison="common_hermite_pieces",
            exterior_max_abs_value=float(diff["value"][outside, col].max(initial=0)),
            exterior_max_abs_rate=float(diff["rate"][outside, col].max(initial=0)),
            value_unit="quaternion",
            rate_unit="quaternion_per_s",
            policy=policy,
            proof=proof,
            status="changed_outside" if (diff["mask"][:, col] & outside).any() else "verified",
        )


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def verify_packet(
    parent,
    target,
    allowed,
    *,
    value_tol,
    rate_tol,
    extra_intervals=(),
    protected=(),
    metadata=None,
    support=None,
    allowed_grid=None,
    pelvis_limits=None,
):
    """K is an explicit states × joints boolean array. Return a proof summary, not physical acceptance."""
    changed = set(parent) ^ set(target)
    require(changed == set(metadata or {}) and changed <= LINEAGE | OLD_BINDINGS, "metadata whitelist")
    for key, expected in (metadata or {}).items():
        require(
            (key in LINEAGE and key in target and same(target[key], np.asarray(expected)))
            or (key in OLD_BINDINGS and key in parent and expected is None),
            "metadata provenance",
        )
    axis_key = "motion_state_ns" if "motion_state_ns" in parent else "pts"
    curve_tick = IK + ("ns" if axis_key == "motion_state_ns" else "pts")
    curve_keys = [curve_tick, IK + "delta", IK + "rate"]
    permitted = {Q, RATE, "fitted_support", "skate_upper_coefficients", *curve_keys}
    if pelvis_limits:
        name = "pelvis_world_m"
        a, b = parent[name], target[name]
        require(a.dtype == b.dtype and a.shape == b.shape == (len(allowed), 3), "pelvis packet")
        bound = np.zeros(len(a))
        for i, mm in pelvis_limits.items():
            require(
                0 <= i < len(a)
                and i not in protected
                and allowed[i, 0]
                and allowed[i, 3]
                and np.isfinite(mm)
                and mm > 0,
                "pelvis permission",
            )
            bound[i] = mm
        require(
            same(a[bound == 0], b[bound == 0]) and np.all(np.linalg.norm(b - a, axis=1) * 1000 <= bound),
            "pelvis envelope",
        )
        require(
            set(np.flatnonzero(np.any(a != b, axis=1)))
            <= set(np.flatnonzero(np.any(parent[Q][:, 0] != target[Q][:, 0], axis=1))),
            "unpaired pelvis translation",
        )
        permitted.add(name)
    for key in parent.keys() & target.keys():
        if key not in permitted:
            require(same(parent[key], target[key]), "undeclared field: " + key)
    require(
        allowed.dtype == bool
        and parent[Q].shape[:2] == allowed.shape
        and target[Q].shape == parent[Q].shape
        and parent[Q].dtype == target[Q].dtype,
        "pose mask",
    )
    n = len(allowed)
    guard = set(protected)
    permitted_pose = allowed.copy()
    if guard:
        require(min(guard) >= 0 and max(guard) < n, "protected range")
        permitted_pose[sorted(guard)] = False
    modified = np.any(parent[Q] != target[Q], axis=-1)
    require(not np.any(modified & ~permitted_pose), "K exterior or frozen chain changed")
    require(
        np.isfinite(target[Q]).all()
        and np.all(abs(np.linalg.norm(target[Q], axis=2) - 1) <= 8 * np.finfo(target[Q].dtype).eps)
        and np.all((target[Q][1:] * target[Q][:-1]).sum(-1) >= 0),
        "quaternion sign",
    )
    pose = modified[:, LEGS]
    leg = permitted_pose[:, LEGS]
    adjacency = pose[:-1] | pose[1:]
    budget = leg[:-1] | leg[1:]
    for i, col in extra_intervals:
        require(0 <= i < n - 1 and 0 <= col < len(LEGS), "curve permission index")
        budget[i, col] = True
    for k in guard:
        budget[max(0, k - 1) : k + 1] = False
    require(not np.any(adjacency & ~budget), "protected interval")
    times = seconds(parent)
    halo = np.zeros_like(pose)
    if RATE in parent:
        ref, halo = bound_rates(parent[Q][:, LEGS], target[Q][:, LEGS], times, parent[RATE])
        require(target[RATE].shape == ref.shape and np.isfinite(target[RATE]).all(), "rates shape")
        require(same(parent[RATE][~(pose | halo)], target[RATE][~(pose | halo)]), "rate outside halo")
        require(np.allclose(target[RATE][halo], ref[halo], atol=rate_tol, rtol=0), "boundary velocity")
    for key in ("fitted_support", "skate_upper_coefficients"):
        if key in parent:
            side = leg.reshape(n, 3, 2).any(1)
            require(
                target[key].shape == parent[key].shape and np.isfinite(target[key]).all(),
                "invalid equipment or support",
            )
            require(same(parent[key][~side], target[key][~side]), "fixed equipment or support drift")
    if support is not None:
        require(same(support, target["fitted_support"]), "support selection")
    affected = adjacency.copy()
    diff = None
    if curve_tick in parent:
        scale = 1.0e-9 if axis_key != "pts" else float(Fraction(*parent["time_base"]))
        diff = curve_difference(
            parent[axis_key],
            [parent[k] for k in curve_keys],
            [target[k] for k in curve_keys],
            value_tol=value_tol,
            rate_tol=rate_tol,
            scale=scale,
        )
        require(
            diff["mask"].shape == budget.shape and not (diff["mask"] & ~budget).any(),
            "curve changed outside declared interval or frozen chain",
        )
        grid_budget = set(np.where(budget.any(1))[0]) if allowed_grid is None else set(allowed_grid)
        require(diff["grid_changed"] <= grid_budget, "undeclared grid change")
        affected |= diff["mask"]
    else:
        require(not any(key in parent for key in curve_keys), "incomplete curve fields")
    domain = set(np.where(affected.any(1))[0].tolist())
    # Non-stance quaternion rates use a centred stencil with one-sided boundary formulas.
    upper = modified.copy()
    upper[:, LEGS] = False
    nodes = set(np.flatnonzero(upper.any(1)).tolist())
    if nodes:
        extra = {j for i in nodes for j in range(i - 2, i + 2) if 0 <= j < n - 1}
        require(not any({k - 1, k} & extra for k in guard), "arm affects protected states")
        domain |= extra
    return dict(
        pose_states=np.where(modified.any(1))[0].tolist(),
        affected_intervals=spans(domain),
        compensation_states=np.where(halo.any(1))[0].tolist(),
        unchanged_intervals=n - 1 - len(domain),
        changed_fields=sorted(k for k in parent.keys() & target.keys() if not same(parent[k], target[k])),
        seams=sorted({i for span in spans(domain) for i in (span["start"], span["end"])}),
        curve=diff,
        adjacency=adjacency,
        budget=budget,
    )


def compare(candidate, policy):
    """Evaluate hard gates before consulting image evidence. Missing checks cannot win."""
    reasons, missing = [], []
    for key in ("hard_hits", "shoe_min_mm", "soft_max_mm", "protected_regressions"):
        if candidate.get(key) is None:
            missing.append(key)
        elif not np.isfinite(candidate[key]):
            raise ValueError("non-finite gate evidence")
    for key in ("hard_hits", "protected_regressions"):
        if candidate.get(key):
            reasons.append(key)
    if candidate.get("shoe_min_mm") is not None and candidate["shoe_min_mm"] < policy["floor_mm"]:
        reasons.append("shoe_floor")
    if candidate.get("soft_max_mm") is not None and candidate["soft_max_mm"] > policy["soft_mm"]:
        reasons.append("surface")
    counter = candidate.get("physical_counterexample_ids", [])
    if counter:
        require(
            isinstance(counter, list) and all(isinstance(x, str) and x for x in counter),
            "invalid physical witness",
        )
        proof = candidate.get("physical_checks", {})
        if not all(proof.get(key) is True for key in ("independent", "both_feet", "seams", "pose")):
            missing.append("independent physical checks")
    if candidate.get("exposure_tie") and not counter:
        reasons.append("exposure_tie")
    for name in ("hard_hits", "protected_regressions"):
        count = candidate.get(name)
        require(count is None or (type(count) is int and count >= 0), "invalid count")
    if candidate.get("soft_max_mm") is not None:
        require(candidate["soft_max_mm"] >= 0, "negative penetration")
    for key in ("shoe_shell_hit", "own_boot_hit", "same_side_failure", "seam_failure", "frozen_change"):
        if candidate.get(key):
            reasons.append(key)
    for g in candidate.get("action_guards", []):
        require(g["verdict"] in ("preserved", "supported_change", "regressed", "ambiguous"), "guard verdict")
        if g["verdict"] == "regressed":
            reasons.append("protected_action")
        if g["verdict"] == "ambiguous":
            missing.append("action")
    if reasons:
        return dict(verdict="reject", reasons=reasons, missing=missing)
    if not candidate.get("physical_counterexample_ids"):
        if candidate.get("paired_gain") is None or candidate.get("uncertainty") is None:
            missing.append("paired_margin")
        elif (
            not np.isfinite([candidate["paired_gain"], candidate["uncertainty"]]).all()
            or candidate["uncertainty"] < 0
        ):
            raise ValueError("invalid paired evidence")
        elif (
            candidate["paired_gain"] <= candidate["uncertainty"]
            or candidate["paired_gain"] < policy["min_gain"]
        ):
            missing.append("insufficient_margin")
    return dict(verdict="unresolved" if missing else "retain", reasons=[], missing=missing)
