"""CPU scans over measured tables or already available segmentation arrays."""

from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import re

import numpy as np

from .contracts import audit_ledger, intervals, require, spans


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(x):
    if x is None or str(x).strip().lower() in ("", "nan", "na", "none", "null", "?"):
        return None
    result = float(x)
    require(math.isfinite(result), "non-finite measurement")
    return result


def coverage(source, visible, both=None):
    """Both directions in original pixels. Empty targets have no finite distance."""
    from scipy.ndimage import distance_transform_edt

    src, dst = (np.asarray(m, bool) for m in (source, visible))
    require(src.ndim == 2 and src.shape == dst.shape, "mask shape")

    def distance(a, b):
        require(a.shape == b.shape, "union mask shape")
        n = int(a.sum())
        missing = n if not b.any() else 0
        p90 = float(np.percentile(distance_transform_edt(~b)[a], 90)) if n and not missing else None
        return dict(p90_px=p90, exposed_pixels=int((a & ~b).sum()), valid=n - missing, missing=missing)

    out = dict(reverse=distance(src, dst), forward=distance(dst, src))
    if both is not None:
        union = np.asarray(both, bool)
        require(union.shape == dst.shape and not (dst & ~union).any(), "same-side outside union")
        out["union"] = distance(src, union)
    return out


def _metric(key, value, side, evidence, unit="px"):
    return dict(
        metric_id=key,
        unit=unit,
        cohort_id="source",
        side=side,
        stat="sample",
        value=value,
        n=int(value is not None),
        missing=int(value is None),
        evidence_ids=evidence,
    )


def _index(samples):
    index = defaultdict(list)
    for row in samples:
        at = row["stamp"]
        index[at["frame"]].append(at)

    def locate(frame, shot=None):
        rows = [a for a in index[int(frame)] if shot is None or a["shot_id"] == shot]
        require(len(rows) == 1, f"unknown or ambiguous optical layer {frame}/{shot}")
        return rows[0]

    return locate


def _unique(rows, locate, sided=True):
    result = {}
    for i, row in enumerate(rows, 1):
        at = locate(row["frame"], row.get("shot"))
        key = (at["row_id"], row["foot"]) if sided else at["row_id"]
        require(key not in result, f"duplicate historical row {key}")
        if "state" in row:
            require(int(row["state"]) == at["state_id"], "measurement state")
        result[key] = (i, row)
    return result


def scan(clock, feet, intervals, detail, policy, reverse=()):
    """Join by exposure and side, never by row offset. Keep pointers to immutable source rows."""
    threshold = policy["contact_mm"]
    sample = [r for r in clock if not r["is_repeat"]]
    locate = _index(sample)
    primary = _index([r for r in sample if r["primary"]])
    feet = _unique(feet, locate)
    it = _unique(intervals, primary)
    finer = _unique(detail, primary)
    leaks = _unique(reverse, locate, False)
    main = {r["stamp"]["state_id"]: r for r in sample if r["primary"]}
    results, references, alerts = [], {}, []
    flags, stats, conflicts = Counter(), defaultdict(Counter), set()
    used = set()
    for info in sample:
        at = info["stamp"]
        key = at["row_id"]
        row_number, extra = leaks.get(key, (None, {}))
        if extra:
            require(int(extra["pts"]) == at["pts"], "foreground PTS mismatch")
        for side in ("L", "R"):
            pair = (key, side)
            used.add(pair)
            idx, raw = feet.get(pair, (None, {}))
            if raw:
                require(
                    int(raw["pts"]) == at["pts"]
                    and int(raw["state"]) == at["state_id"]
                    and raw.get("shot", at["shot_id"]) == at["shot_id"]
                    and int(raw.get("motion_ns", at["motion_ns"])) == at["motion_ns"],
                    "bad exposure join",
                )
                if "primary" in raw:
                    require((raw["primary"] in ("1", "True")) == info["primary"], "wrong primary")
            origin = [f"feet.{idx}"] if idx else []
            if row_number:
                origin.append(f"foreground.{row_number}")
            hint = int(raw["contact"]) if raw.get("contact") not in ("", None) else -1
            require(hint in (-1, 0, 1), "illegal contact")
            z, opposite = (number(raw.get(k)) for k in ("z", "other_z"))
            load = raw.get("load", "unknown")
            if load not in ("L", "R", "both", "none"):
                load = "unknown"
            source = raw.get("source", "unknown")
            source = {"air": "flight", "unclear": "unknown"}.get(source, source)
            if source not in ("sequence", "review", "grasp", "knee", "flight", "unknown"):
                source = "other"
            evidence = dict(
                hint=hint,
                load=load,
                confidence=number(raw.get("confidence")),
                model_weight=number(raw.get("weight")),
                evidence=source,
                user_confirmed=False,
            )
            direct = number(raw.get("direct_px"))
            if direct is not None:
                require(raw.get("blade", "direct") == "direct" and direct >= 0, "false direct evidence")
            leak = number(extra.get("p90_distance_px", raw.get("leak_p90_px")))
            if number(extra.get("patch_area_px")) == 0:
                require(leak in (None, 0), "empty foreground with distance")
                leak = None
            edge = number(raw.get("unsupported_outline_px"))
            reach = number(raw.get("reach5_mm", raw.get("reach_excess_mm")))
            triggered, unknown = [], []
            if direct is not None and direct > policy["direct_gt_px"]:
                triggered.append("direct_segment_px")
            if reach is not None and reach > 0:
                triggered.append("reach_excess_mm")
            if info["primary"]:
                if hint < 0:
                    unknown.append("unknown_contact")
                if z is not None:
                    if hint == 1 and z > threshold:
                        triggered.append("contact_gap")
                    if hint == 0 and z <= threshold:
                        triggered.append("false_low")
                    if "contact_gap" in triggered or "false_low" in triggered:
                        conflicts.add(at["state_id"])
                    if load == side and z > threshold and opposite is not None and opposite <= threshold:
                        triggered.append("load_reverse")
            any_shoe, same_shoe = number(raw.get("union_gap_px")), number(raw.get("same_foot_px"))
            if same_shoe is not None and any_shoe is not None:
                require(same_shoe >= any_shoe >= 0, "invalid same-foot distance")
                if same_shoe > policy.get("same_foot_px", policy["leak_p90_px"]):
                    triggered.append("same_foot_px")
            if any_shoe is not None and same_shoe is None:
                unknown.append("missing_same_foot")
            for name, val in (("leak_p90_px", leak), ("unsupported_outline_px", edge)):
                if val is not None and val > policy[name]:
                    triggered.append(name)
            for field in ("hard_hit", "upper", "protect", "false_positive"):
                if raw.get(field) in ("1", "True", True):
                    triggered.append(field)
            metrics = [
                _metric(k, val, side, origin, units)
                for k, val, units in (
                    ("direct_segment_px", direct, "px"),
                    ("weak_px", number(raw.get("weak_px")), "px"),
                    ("reach_excess_mm", reach, "mm"),
                    ("leak_p90_px", leak, "px"),
                    ("unsupported_outline_px", edge, "px"),
                    ("height_mm", z, "mm"),
                    ("union_gap_px", any_shoe, "px"),
                    ("same_foot_px", same_shoe, "px"),
                    ("knee_px", number(raw.get("knee_px")), "px"),
                    ("ankle_px", number(raw.get("ank_px")), "px"),
                )
            ]
            for metric in metrics:
                stats[metric["metric_id"]].update(valid=metric["n"], missing=metric["missing"])
            if not raw:
                unknown.append("missing_row")
            if direct is None:
                unknown.append("no_direct")
            phase = raw.get("phase") or "unknown"
            common = dict(at=at, side=side, phase=phase, action="source." + str(idx or "missing"))
            exposure = dict(
                **common,
                kind="exposure_side",
                contact=evidence,
                metrics=metrics,
                source_ids=origin,
                trigger_ids=triggered,
                unresolved_ids=unknown,
                direct_segment_px=direct,
                direct_read_id=origin[0] if direct is not None else None,
                height_mm=z,
                opposite_height_mm=opposite,
                is_primary=info["primary"],
            )
            results.append(exposure)
            references[pair] = exposure
    require(feet.keys() <= used and leaks.keys() <= {k[0] for k in used}, "unknown exposure")
    known = set()
    for k in range(len(main) - 1):
        start, stop = main[k], main[k + 1]
        at, end = start["stamp"], stop["stamp"]
        for side in ("L", "R"):
            pair = (at["row_id"], side)
            known.add(pair)
            idx, row = it.get(pair, (None, {}))
            fine_id, refined = finer.get(pair, (None, {}))
            for record, follow in ((row, "next_frame"), (refined, "following")):
                if record:
                    if "duration_ms" in record:
                        dt = end["motion_ns"] - at["motion_ns"]
                        require(round(float(record["duration_ms"]) * 1.0e6) == dt, "wrong interval duration")
                    require(
                        int(record["pts"]) == at["pts"] and int(record[follow]) == end["frame"],
                        "wrong interval endpoints",
                    )
            prev, nxt = references[pair], references[(end["row_id"], side)]
            sources = [f"interval.{idx}"] if idx else []
            near = number(refined.get("1mm_across_mm"))
            if near is None:
                near = number(row.get("near1_mm"))
            if fine_id:
                sources.append(f"detail.{fine_id}")
            peak, high = number(row.get("min_both_peak_mm")), number(row.get("max_mm"))
            regular = start["next_interval"] == "regular"
            trig = []
            if regular:
                if near is not None and near > policy["across_mm"]:
                    trig.append("near_abs_mm")
                heights = [prev["height_mm"], number(row.get("end_mm"))]
                if (
                    prev["contact"]["hint"] == nxt["contact"]["hint"] == 1
                    and None not in heights
                    and max(heights) <= threshold
                    and high is not None
                    and high > threshold
                ):
                    trig.append("hump")
                if (
                    side == "L"
                    and peak is not None
                    and peak > policy["both_mm"]
                    and not {prev["phase"], nxt["phase"]}.intersection(policy["air_phases"])
                ):
                    trig.append("simultaneous_low_peak_mm")
            stats["near_abs_mm"].update(valid=int(near is not None), missing=int(near is None))
            results.append(
                dict(
                    kind="interval_side",
                    at=at,
                    end=end,
                    phase=prev["phase"],
                    action=prev["action"],
                    side=side,
                    source_ids=sources,
                    trigger_ids=trig,
                    unresolved_ids=[] if row else ["missing_interval"],
                    metrics=[_metric("near_abs_mm", near, side, sources, "mm")],
                    regular=regular,
                    dt_ns=end["motion_ns"] - at["motion_ns"],
                    subdivisions=policy["fine_steps" if refined else "scan_steps"],
                    near_threshold_mm=policy["near_mm"],
                    near_abs_mm=near,
                    near_time_ms=number(refined.get("1mm_duration_ms", row.get("near1_ms"))),
                    total_abs_mm=number(refined.get("across_mm", row.get("across_mm"))),
                    net_mm=number(refined.get("across_signed_mm", row.get("signed_mm"))),
                    min_mm=number(row.get("min_mm")),
                    max_mm=high,
                    simultaneous_low_peak_mm=peak,
                )
            )
    require(it.keys() <= known and finer.keys() <= known, "interval outside axis")
    union = set()
    for row in results:
        flags.update(row["trigger_ids"])
        if row["trigger_ids"] or {"missing_row", "missing_interval"} & set(row["unresolved_ids"]):
            alerts.append(row)
        if set(row["trigger_ids"]).intersection(policy["union"]):
            union.add((row["at"]["row_id"], row["side"]))
    summary = dict(
        exposures=len(sample),
        feet=len(references),
        intervals=len(known),
        primary_feet=len(main) * 2,
        unknown_contact=sum("unknown_contact" in r["unresolved_ids"] for r in results),
        signals=dict(flags),
        conflict_states=len(conflicts),
        metric_counts=dict(stats),
        union_rows=len(union),
        union_exposures=len({f for f, _ in union}),
        missing_feet=len(used - feet.keys()),
        missing_intervals=len(known - it.keys()),
    )
    return results, alerts, summary


def rank_pair_views(views):
    """Greedy complementary directions and pair coverage. Prediction cannot vote on a winner."""
    pool, result, seen, directions = list(views), [], set(), set()
    while pool:

        def order(v):
            pairs = {tuple(sorted(p)) for p in v["pairs"]}
            return (
                -len(pairs - seen),
                -(v["direction"] not in directions),
                -v["selection_score"],
                v["pts"],
            )

        best = min(pool, key=order)
        pool.remove(best)
        result.append(dict(best, support="order_only", observed_delta_px=None))
        seen.update(tuple(sorted(p)) for p in best["pairs"])
        directions.add(best["direction"])
    return result


def _queue(event):
    flags = set(event["trigger_ids"])
    for flag, queue in (
        ("hard_hit", "hard"),
        ("protect", "protected"),
        ("false_positive", "false_positive"),
    ):
        if flag in flags:
            return queue
    if not flags:
        return "needs_evidence"
    return "upper" if "upper" in flags else "primary"


def plan(clock, alerts, casebook):
    """Merge related triggers only inside the same continuity component."""
    states = {r["stamp"]["state_id"]: r for r in clock if r["primary"]}
    locate = _index(clock)
    groups, windows = defaultdict(list), []
    for e in alerts:
        at = e["at"]
        groups[_queue(e), e["kind"], e["side"], at["shot_id"]].append(e)
    proposals = []
    for (queue, kind, side, _), items in groups.items():
        current = None
        for e in sorted(items, key=lambda t: t["at"]["state_id"]):
            k = e["at"]["state_id"]
            if (
                not current
                or k - current["end"] > casebook.get("merge_states", 1)
                or any(states[i]["next_interval"] != "regular" for i in range(current["end"], k))
            ):
                current = dict(queue=queue, kind=kind, side=side, start=k, end=k, anchor=e["at"], reasons=[])
                proposals.append(current)
            current["end"] = k
            current["reasons"].extend(e["trigger_ids"] or e["unresolved_ids"])
    for i, c in enumerate(casebook.get("cases", [])):
        anchor = locate(c["anchor"], c.get("shot"))
        require(c.get("pts", anchor["pts"]) == anchor["pts"], "review PTS")
        proposals.append(
            dict(
                c,
                start=locate(c["first"], c.get("first_shot", c.get("shot")))["state_id"],
                end=locate(c["last"], c.get("last_shot", c.get("shot")))["state_id"],
                anchor=anchor,
                manual=i + 1,
            )
        )
    protected = [p for p in proposals if p["queue"] in ("protected", "false_positive")]
    n = len(states)
    for idx, item in enumerate(proposals):
        a, b = item["start"], item["end"]
        queue, anchor = item["queue"], item["anchor"]
        require(0 <= a <= anchor["state_id"] <= b < n, "case bounds")
        only = item["kind"] == "interval_side"
        cuts = [k for k in range(max(0, a - 1), min(b + 1, n - 1)) if states[k]["next_interval"] != "regular"]
        person = item["side"]
        chains = item.get("chains", ["arm." + person] if queue == "upper" else ["leg." + person])
        blocked = queue in ("protected", "false_positive")
        hits = [
            p.get("id", "protected")
            for p in protected
            if p["start"] <= b + 1 and p["end"] >= a - 1 and p is not item
        ]
        editable = not blocked and not hits and not cuts and queue not in ("hard", "needs_evidence")
        if only and b == n - 1:
            editable = False
        ids = set(range(a, b + 1)) if editable and not only else set()
        affected = set(range(a if only else max(0, a - 1), min(b + 1, n - 1))) if editable else set()
        if editable and "state_ranges" in item:
            requested = intervals(item["state_ranges"])
            require(requested and requested <= ids, "K outside review window")
            ids = requested
            affected = {i for k in ids for i in (k - 1, k) if 0 <= i < n - 1}
        if editable and "interval_ranges" in item:
            requested = intervals(item["interval_ranges"])
            require(only and requested and requested <= affected, "I outside interval review window")
            affected = requested
        if editable and (
            item.get("strategy") in ("upper_chain", "coupled")
            or queue == "upper"
            or item.get("allow_proximal")
        ):
            # A changed rotation affects the centred velocities at its two neighbours.
            affected |= {i for k in ids for i in range(k - 2, k + 2) if 0 <= i < n - 1}
        halo = {x for k in affected for x in (k, k + 1)} - ids if not only else set()
        if n >= 3:
            if 2 in ids and 0 not in ids:
                halo.add(0)
            if n - 3 in ids and n - 1 not in ids:
                halo.add(n - 1)
        halo = sorted(halo)
        limit = item.get(
            "strategy",
            (
                "upper_chain"
                if queue == "upper"
                else "interval_only" if only else "contact_transfer" if person == "both" else "free_leg"
            ),
        )
        strategy = ["parent", limit] if editable else ["parent"]
        if editable and item.get("allow_proximal"):
            require(
                limit == "contact_transfer" and "pelvis" in chains and "spine" in chains,
                "proximal mask required",
            )
            strategy.append("coupled")
        first, last = states[a]["stamp"], states[b]["stamp"]
        reasons = list(dict.fromkeys(item["reasons"]))
        if blocked:
            reasons = reasons or ["protected"]
        if limit == "interval_only" and editable:
            require(not ids, "interval-only pose write")
        duration = states[min(n - 1, b + int(only))]["stamp"]["motion_ns"] - first["motion_ns"]
        rank = dict(
            impact=item.get("impact", int(queue == "hard")),
            discrimination=item.get("discrimination", 0),
            persistence_ns=duration,
            severity=item.get("severity", len(reasons)),
            automatic=0,
            final=item.get("manual", 0),
            override_reason=item.get("reason"),
        )
        windows.append(
            dict(
                case_id=item.get("id", f"auto.{idx}"),
                queue=queue,
                classification=reasons,
                rank=rank,
                review_first=first,
                review_last=last,
                anchor=anchor,
                context_states=spans(range(max(0, a - 2), min(n, b + 3))),
                variable_masks=(
                    [dict(chain_ids=chains, states=spans(ids), intervals=spans(affected))] if editable else []
                ),
                changed_interval_budget=spans(affected),
                derivative_halo=halo,
                frozen_chain_ids=item.get("frozen", []),
                protected_ids=sorted(set(hits)),
                cuts_or_gaps=cuts,
                strategies=strategy,
                evidence_ids=[anchor["row_id"]],
                dependencies=item.get("dependencies", []),
                hypotheses=[limit],
                readiness="protect" if blocked else "propose" if editable else "review_only",
                reason=item.get("reason") or ", ".join(reasons),
            )
        )
    windows.sort(
        key=lambda w: tuple(-w["rank"][k] for k in ("impact", "discrimination", "persistence_ns", "severity"))
        + (w["review_first"]["pts"], w["case_id"])
    )
    rank_index = len(casebook.get("cases", []))
    for i, w in enumerate(windows, 1):
        w["rank"]["automatic"] = i
        if not w["rank"]["final"]:
            rank_index += 1
            w["rank"]["final"] = rank_index
    for ledger in casebook.get("trial_ledgers", []):
        audit_ledger(ledger)
    return windows
