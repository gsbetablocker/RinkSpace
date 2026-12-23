"""CPU-only regression against a pinned motion/annotation and review manifest.

Run from the task worktree with python -m scripts.evaluate_footwork MANIFEST OUT.
Add --baseline-dir ARCHIVE --final for the eight final reviews plus the pinned pilot.
No media, pose inference, trajectory export or programme registration writes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from rinkspace.programme_analytics import build_programme_report
from rinkspace.footwork_review.inputs import load_motion
from rinkspace.analytics.footwork_terms import FIELD_MOVES, NAMES, TECHNICAL
from rinkspace.analytics.step_sequence import TURNS

SIX = (*TURNS, "choctaw")
WINDOW = "in_registered_step_sequence"
FINAL_CASES = tuple(f"p{i:02}" for i in range(1, 9))
SCOPES = (("all", "全片"), ("inside", "窗内"), ("outside", "窗外"))


def read(path):
    return json.loads(Path(path).read_bytes())


def recompute(case):
    old, packet, events, options = load_motion(case)
    p = old["provenance"]
    new = build_programme_report(packet, events, **options, parameter_sha256=p["parameter_sha256"],
                                 rink_geometry_m=p["rink_geometry_m"])
    for key in ("source_pts_range", "time_base", "lower_body_inferred_count", "suspect_step_end_pts"):
        if new["provenance"][key] != p[key]:
            raise ValueError(f"{case['slug']} differs on {key}")
    result = new["skating_quality"]["footwork_and_turns"]
    raw_pts = set((packet["pts"] if "pts" in packet else options["exposure_camera"].pts).tolist())
    valid_ends = raw_pts | {max(raw_pts) + 1}
    if any(r["start_pts"] not in raw_pts or r["end_pts"] not in valid_ends for r in result["actions"]):
        raise ValueError("Subtitle boundary outside native clock")
    return old["skating_quality"]["footwork_and_turns"], result


def score(refs, predictions, names):
    target = {k: v for k, v in refs.items() if v in names}
    called = {k: v for k, v in predictions.items() if v in names}
    tp = sum(target.get(k) == v for k, v in called.items())
    return dict(hits=tp, reference=len(target), calls=len(called), false_positives=len(called) - tp,
                recall_pct=round(100 * tp / len(target), 2) if target else None)


def metrics(refs, predictions):
    return dict(six=score(refs, predictions, SIX), eight=score(refs, predictions, TECHNICAL),
                by_type={k: score(refs, predictions, (k,)) for k in TECHNICAL})


def visual_score(truth, calls, original, time_base):
    """One-to-one assignment, blind to names, sides and directions.

    The frozen vote determines membership, even after a merge or split.
    Only new nominations may fall back to a temporal match.
    """
    from scipy.optimize import linear_sum_assignment

    weights = np.zeros((len(truth), len(calls)))
    for j, proposal in enumerate(calls):
        parent = proposal.get("parent_pts", proposal["source_pts"])
        for i, action in enumerate(truth):
            if proposal[WINDOW] != action[WINDOW]:
                continue
            same = parent in action["parent_ids"]
            overlap = min(action["end_pts"], proposal["end_pts"]) - max(action["start_pts"], proposal["start_pts"])
            dt = abs(proposal["source_pts"] - action["source_pts"]) * Fraction(*time_base)
            if not same and (parent in original or overlap <= 0 or dt > Fraction(35, 100)):
                continue
            span = max(action["end_pts"], proposal["end_pts"]) - min(action["start_pts"], proposal["start_pts"])
            weights[i, j] = (10 if same else 1) + (dt == 0) + max(0, overlap)/span

    rows, cols = linear_sum_assignment(-weights)
    pairs = {int(j): int(i) for i, j in zip(rows, cols) if weights[i, j]}
    result = {}
    for scope, inside in (("all", None), ("inside", True), ("outside", False)):
        ref = {i: r["identity"] for i, r in enumerate(truth) if inside is None or r[WINDOW] == inside}
        given = {pairs.get(j, -1-j): r["identity"] for j, r in enumerate(calls)
                 if inside is None or r[WINDOW] == inside}
        result[scope] = {k: score(ref, given, kinds) for k, kinds in (("six", SIX), ("eight", TECHNICAL))}
        result[scope]["transfer_errors"] = sum(
            kind in ("counter", "mohawk", "choctaw") and
            ref.get(i) in ("two_foot_turn", "lunge_transfer", "change_foot_turn", "crossed_turn")
            for i, kind in given.items())
        result[scope]["matched_additions"] = dict(Counter(ref[i] for i in ref
            if truth[i]["operation"] == "add" and ref[i] in TECHNICAL and given.get(i) == ref[i]))
    return result


def prediction_baseline(archive, streams):
    import gzip
    from rinkspace.footwork_review.source import require

    pinned = read(archive / "before.json")
    baseline = gzip.decompress((archive / "baseline.json.gz").read_bytes())
    require(sha256(baseline).hexdigest() == pinned["data/footwork_v2.json"], "Wrong pre-change stream")
    previous = json.loads(baseline)
    require(streams.keys() == previous.keys(), "Changed regression cohort")
    for slug, stream in streams.items():
        old = previous[slug]
        require(stream["time_base"] == old["time_base"] and
                [r for r in stream["actions"] if r[WINDOW]] == [r for r in old["actions"] if r[WINDOW]],
                "Registered actions changed")
    return previous, pinned


def visual_review(home, archive, cases, streams):
    """Use immutable pilot results as a second reference, never as model input."""
    from rinkspace.footwork_review.source import file_hash, load, require

    previous, pinned = prediction_baseline(archive, streams)
    results = {}
    for key in cases:
        active = home / "out/a1" / key
        frozen = active.parent / "_baseline_pre_field_moves" / key
        folder = frozen if frozen.is_dir() else active
        sealed = load(home / "data/a1" / key)
        slug = sealed["case"]["slug"]
        for path in (folder / "candidate.json", folder / "merged/decisions.json"):
            original_path = active / path.relative_to(folder)
            require(file_hash(path) == pinned[original_path.relative_to(home).as_posix()], "Changed visual reference")
        candidate = read(folder / "candidate.json")
        gate = candidate["gate"]
        require(candidate["review"] == read(folder / "merged/decisions.json")
                and candidate["review"]["seal"] == sealed["seal"] and not gate["undecided"]
                and gate["resolved"] == gate["union"] and gate["blind_frames"] == len(sealed["frames"])
                and sealed["stream"] == previous[slug], "Stale or incomplete reference")
        original = {r.get("parent_pts", r["source_pts"]) for r in sealed["stream"]["actions"]}
        results[key] = {stage: visual_score(candidate["actions"], stream["actions"], original, stream["time_base"])
                        for stage, stream in (("before", previous[slug]), ("after", streams[slug]))}
    return results


def visual_table(results):
    lines = ["", "## 目视终判对照", "",
             "按裁决父锚点一对一配对，拆分按同锚点和区间交并比择优。仅新提名可用同窗重叠且相差不超过 0.35 秒的终判。"
             "配对不看名称、脚别和转向。统计身份命中 / 终判数 · 误报数，含未配对提名。"
             "末列统计外勾步、莫霍克步或乔克塔步误报在双足、弓步、换足或交叉转身上的次数。",
             "", "| 代号 | 区域 | 六类改前 → 改后 | 八类改前 → 改后 | 指定误报 |", "|---|---|---|---|---|"]
    for key, stats in results.items():
        for region, label in SCOPES:
            def cell(stage, kind):
                item = stats[stage][region][kind]
                if kind == "transfer_errors":
                    return str(item)
                return f"{item['hits']}/{item['reference']} · {item['false_positives']}"
            values = [" → ".join(cell(stage, kind) for stage in ("before", "after"))
                      for kind in ("six", "eight", "transfer_errors")]
            lines.append(f"| {key} | {label} | " + " | ".join(values) + " |")
    return lines


def visual_totals(results):
    """Pool matched counts, never percentages. A child only scores in its own scope."""
    totals = {}
    for stage in ("before", "after"):
        totals[stage] = {}
        for region, _ in SCOPES:
            rows = [case[stage][region] for case in results.values()]
            pooled = dict(transfer_errors=sum(r["transfer_errors"] for r in rows))
            for kind in ("six", "eight"):
                counts = {k: sum(r[kind][k] for r in rows)
                          for k in ("hits", "reference", "calls", "false_positives")}
                ref = counts["reference"]
                pooled[kind] = dict(counts, recall_pct=round(100 * counts["hits"] / ref, 2) if ref else None)
            totals[stage][region] = pooled
    return totals


def sequence_summary(candidate):
    """Count visual identities separately from the stricter measured candidates."""
    inside = [r for r in candidate["actions"] if r[WINDOW] and r["identity"] in TECHNICAL]
    counts = Counter(r["identity"] for r in inside)
    both = [k for k in SIX if {"CW", "CCW"} <= {a["direction"] for a in inside if a["identity"] == k}]
    return dict(six=sum(counts[k] for k in SIX), eight=len(inside), by_type=dict(counts),
                both=both, capped=sum(min(counts[k], 2) for k in SIX),
                combinations=candidate["combinations"],
                strict=[{k: v for k, v in s.items() if k != "nearby_pts"} for s in candidate["sequences"]])


def field_changes(old, new):
    """Retain original parents even when the visible pose starts before the anchor."""
    votes = {tuple(v["ids"]): v for v in old["review"]["decisions"]}
    changes = []
    for row in new["actions"]:
        if row["identity"] in FIELD_MOVES:
            source = votes[tuple(row["parent_ids"])]
            changes.append(dict(row, previous=[r["identity"] for r in source["final"]],
                                previous_operation=source["operation"]))
    return changes


def checked_reference(folder, sealed):
    from rinkspace.footwork_review.source import digest, require
    from rinkspace.footwork_review.track import audit_track, build_track

    candidate = read(folder / "candidate.json")
    track = read(folder / "candidate.track.json")
    gate = candidate["gate"]
    review = candidate["review"]
    require(review == read(folder / "merged/decisions.json") and review["seal"] == sealed["seal"]
            and gate["resolved"] == gate["union"] == gate["adjudicated"] + gate["auto_cleared"]
            and gate["blind_frames"] == len(sealed["frames"])
            and all(gate[k] == 0 for k in ("undecided", "duplicate", "contradictions")),
            f"Stale or incomplete final reference in {folder}")
    actions = candidate["actions"]
    voted = sorted((dict(r, parent_ids=v["ids"], operation=v["operation"])
                    for v in review["decisions"] for r in v["final"]), key=lambda r: r["start_pts"])
    require(len(actions) == len(voted) and
            all(all(r[k] == value for k, value in vote.items()) and
                (r["label_zh"], r["label_en"]) == NAMES[r["identity"]]
                for r, vote in zip(actions, voted)), "Candidate differs from final decisions")
    require(audit_track(sealed, actions, track) == gate["subtitles"], "Stale subtitle audit")
    if candidate["track_hash"] != digest(track):
        require(candidate["track_hash"] == digest(build_track(sealed, actions, version=1)),
                "Wrong signed subtitle digest")
    return candidate


def compare_sequence(key, old, current):
    """Only the single visually rechecked loop is eligible for reclassification."""
    from rinkspace.footwork_review.source import require

    def technical(candidate):
        return [r for r in candidate["actions"] if r["identity"] in TECHNICAL]

    before, after = map(sequence_summary, (old, current))
    changes = field_changes(old, current)
    require(all(not r["is_difficult_candidate"] for r in changes), "Field move counted as difficulty")
    removed = [r for r in technical(old) if r not in current["actions"]]
    if removed:
        require(key == "p04" and len(removed) == 1 and removed[0]["identity"] == "loop"
                and removed[0]["parent_ids"] == [1309167, 1308867]
                and any(m["parent_ids"] == removed[0]["parent_ids"] and m["identity"] == "illusion"
                        for m in changes), "Unapproved technical reclassification")
    require([r for r in technical(old) if r not in removed] == technical(current),
            "Unrelated technical judgement changed")
    require(before["combinations"] == after["combinations"] and (removed or before == after),
            "Unexpected sequence drift")
    return dict(field_moves=changes, removed_technical=removed, before=before, after=after)


def final_review(home, archive, streams):
    """Compare both algorithm revisions against the same eight signed final reviews."""
    from rinkspace.footwork_review.source import digest, file_hash, load, require

    previous, _ = prediction_baseline(archive, streams)
    root = home / "out/a1"
    frozen = root / "_baseline_pre_field_moves"
    hashes = read(frozen / "sha256.json")
    scores, details = {}, {}
    for key in FINAL_CASES:
        sealed = load(home / "data/a1" / key)
        slug = sealed["case"]["slug"]
        require(slug not in {d["slug"] for d in details.values()} and
                sealed["stream"] in (previous[slug], streams[slug]), "Unknown or repeated review stream")
        paths = ("candidate.json", "candidate.track.json", "merged/decisions.json")
        for path in paths:
            require(file_hash(frozen / key / path) == hashes[f"{key}/{path}"], "Changed pre-fill baseline")
        old = checked_reference(frozen / key, sealed)
        current = checked_reference(root / key, sealed)
        require(old["observations_hash"] == current["observations_hash"] ==
                digest(read(root / key / "observations.json")), "Blind observations changed")
        actions = current["actions"]
        original = {r.get("parent_pts", r["source_pts"]) for r in sealed["stream"]["actions"]}
        scores[key] = {stage: visual_score(actions, stream["actions"], original, stream["time_base"])
                       for stage, stream in (("before", previous[slug]), ("after", streams[slug]))}
        details[key] = dict(slug=slug, time_base=sealed["time_base"], gate=current["gate"],
                            sha256={path: file_hash(root / key / path) for path in paths},
                            **compare_sequence(key, old, current))
    require({d["slug"] for d in details.values()} == set(streams), "Incomplete cohort")
    return dict(scores=scores, totals=visual_totals(scores), cases=details,
                fields=dict(Counter(m["identity"] for d in details.values() for m in d["field_moves"])))


def final_table(result):
    lines = ["# 八套目视终判离线回归", "", "同一套回填后终判分别对照算法变更前和本次复算的提名。"
             "全片汇总按命中和分母加总，窗内按登记接续步窗统计。下方另列回填前后的终判差异。",
             *visual_table({**result["scores"], "合计": result["totals"]}),
             "", "## 登记窗内终判变化", "",
             "按动作身份计数，六类每类最多计两次。双向按已判 CW 和 CCW 统计。"
             "组合仅列无问题单足三连转。严格候选与尝试明细见 JSON。", "",
             "| 代号 | 六类 | 限次 | 双向 | 八类 | 组合 | 新增造型 |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for key, d in result["cases"].items():
        def delta(k):
            x, y = d["before"][k], d["after"][k]
            if k == "both":
                x, y = len(x), len(y)
            return str(x) if x == y else f"{x}→{y}"
        combos = "、".join(x["foot"] for x in d["after"]["combinations"]) or "—"
        lines.append(f"| {key} | {delta('six')} | {delta('capped')} | {delta('both')} | "
                     f"{delta('eight')} | {combos} | {len(d['field_moves'])} |")
    lines += ["", "## 滑行造型", "", "按原片整数 PTS 列出左闭右开区间。原判列保留同一包内的其他动作。",
              "", "| 代号 | 父锚点 | 原判 | 新增字幕 | 起止 PTS | 支撑 |", "|---|---|---|---|---|---|"]
    for key, d in result["cases"].items():
        for m in d["field_moves"]:
            old = "、".join(NAMES[k][0] for k in m["previous"]) or "删除"
            name = " / ".join(dict.fromkeys(NAMES[m["identity"]]))
            lines.append(f"| {key} | {', '.join(map(str, m['parent_ids']))} | {old} | {name} | "
                         f"[{m['start_pts']}, {m['end_pts']}) | {m['foot']} |")
    return "\n".join(lines) + "\n\n---\n\n"


def align(ref, test, window):
    """Time-only monotone matching, blind to names/feet/directions."""
    def pick(item):
        d, old, new, names = item
        start, end = map(lambda v: Fraction(str(v)), window)
        times = {e["source_pts"]: Fraction(e["source_pts"] - d["full"][0], d["hz"]) for e in old["events"]}
        final = {}
        for row in new["actions"]:
            key = row.get("parent_pts", row["source_pts"])
            final.setdefault(key, []).append(row["identity"])
        return [(times[k], k, e, tuple(final.get(k, ())), names[k]) for e in old["events"]
                for k in [e["source_pts"]] if start <= times[k] <= end]

    a, b = pick(ref), pick(test)

    def match(offset):
        @lru_cache(None)
        def dp(i, j):
            if i == len(a) or j == len(b):
                return 0, Fraction(0), []
            delta = abs(a[i][0] - b[j][0] - offset)
            choices = [dp(i + 1, j), dp(i, j + 1)]
            if delta <= Fraction(1, 2):
                n, cost, pairs = dp(i + 1, j + 1)
                choices.append((n + 1, cost - delta, [(i, j)] + pairs))
            return max(choices)
        return [(a[i], b[j]) for i, j in dp(0, 0)[2]]

    offset = median(x[0] - y[0] for x, y in match(0))
    pairs = match(offset)
    return dict(window_s=window, offset_s=round(float(offset), 4), pairs=len(pairs),
                turns=[len(a), len(b)], strict=[sum(t[2]["is_difficult_candidate"] for t in group)
                                               for group in (a, b)],
                same_raw=sum(x[2]["kind"] == y[2]["kind"] for x, y in pairs),
                same_review=sum(x[4] == y[4] for x, y in pairs),
                same_final=sum(bool(x[3]) and x[3] == y[3] for x, y in pairs),
                same_technical=sum(x[3] == y[3] and any(k in TECHNICAL for k in x[3]) for x, y in pairs),
                same_foot=sum(x[2]["foot"] == y[2]["foot"] for x, y in pairs),
                same_direction=sum(x[2]["direction"] == y[2]["direction"] for x, y in pairs))


def check_case(new, pts, test):
    actions = new["actions"]
    covers = [a for a in actions if a["start_pts"] <= pts < a["end_pts"]]
    if test == "no_turn":
        return not covers
    if test == "no_loop":
        return bool(covers) and not any(a["identity"] in ("loop", "twizzle") for a in covers)
    if test == "weak_air":
        return (any(e["source_pts"] == pts and e["reason"] == "weak_air" for e in new["rejected_candidates"])
                and [r["identity"] for r in covers] == ["quick_transfer"])
    if test == "split":
        return (any(r["identity"] == "twizzle" and r["end_pts"] == pts for r in actions)
                and any(r["identity"] == "loop" and r["start_pts"] == pts for r in actions))
    if test == "compound":
        children = [r for r in actions if r.get("parent_pts") == pts]
        return (len(children) == 2 and children[0]["end_pts"] == children[1]["start_pts"]
                and sum(r["identity"] == "loop" for r in children) == 1)
    return [r["identity"] for r in actions if r["source_pts"] == pts] == [test]


def evaluate(config, reports):
    for key, digest in config["inputs_sha256"].items():
        if sha256(Path(config[key]).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed {key}")
    summary = {x["slug"]: x for x in read(config["review"])["summary"]}
    decisions = {x["slug"]: x for x in read(config["decisions"])}
    key_for = {zh: k for k, (zh, _) in TECHNICAL.items()}
    key_for.update(乔克塔="choctaw", 莫霍克="mohawk")
    cases, checks, inputs = [], [], {}
    totals = {k: {} for k in ("reference", "old", "strict", "proposal_a", "v2")}
    outside = {k: {} for k in ("reference", "old", "v2")}
    grades, rejects, split_names, extra = Counter(), Counter(), Counter(), Counter()
    boundary_count = 0
    for case, (old, new) in zip(config["cases"], reports, strict=True):
        slug = case["slug"]
        s, d = summary[slug], decisions[slug]
        review = [x for x in d["items"] if x["type"] == "步法与编排"]
        old_keys = {(e["source_pts"], e["kind"], e[WINDOW]) for e in old["events"] + old["hops_and_leaps"]}
        review_keys = {(x["pts"], x["input_kind"], x["registered"]) for x in review if x["origin"] == "重算"}
        if old_keys != review_keys:
            raise ValueError(f"Wrong review revision for {slug}")
        names = {x["pts"]: x["name"] for x in review if x["origin"] == "重算"}
        inputs[slug] = d, old, new, names
        actions = new["actions"]
        for r in actions:
            if (not r["start_pts"] <= r["source_pts"] < r["end_pts"]
                    or (r["label_zh"], r["label_en"]) != NAMES[r["identity"]]):
                raise ValueError(f"Invalid subtitle in {slug}")
        if any(x["end_pts"] > y["start_pts"] for x, y in zip(actions, actions[1:])):
            raise ValueError(f"Overlapping subtitles in {slug}")
        boundary_count += len(actions)
        grades.update(r["execution"]["grade"] for r in actions)
        rejects.update(r["reason"] for r in new["rejected_candidates"])
        for inside, acc in ((True, totals), (False, outside)):
            def index(e):
                return slug, e["source_pts"]
            target = {(slug, x["pts"]): key_for.get(x["name"]) for x in review if x["registered"] == inside}
            raw = [e for e in old["events"] if e[WINDOW] == inside]
            labels = {index(e): e["kind"] for e in raw}
            acc["reference"].update(target)
            acc["old"].update(labels)
            final = {index(r): r["identity"] for r in actions if r[WINDOW] == inside and "parent_pts" not in r}
            acc["v2"].update(final)
            if not inside:
                continue
            for r in actions:
                if not r[WINDOW]:
                    continue
                if "parent_pts" in r:
                    split_names[r["identity"]] += 1
                elif index(r) not in target:
                    extra[r["identity"]] += 1
            strict = {index(e): e["kind"] for e in new["events"] if e[WINDOW] and e["is_difficult_candidate"]}
            acc["strict"].update(strict)
            for e in raw:
                h = e["movement_hypotheses"]
                acc["proposal_a"][index(e)] = e["kind"] if e["kind"] in TECHNICAL else h[0] if len(h) == 1 else None
            seq = new["step_sequence_reviews"]
            strict_before = {(slug, e["source_pts"]): e["kind"] for e in raw if e["is_difficult_candidate"]}
            before, after = metrics(target, labels), metrics(target, final)
            cases.append(dict(slug=slug, programme=s["programme"], official=s["official"], turns=len(raw),
                              strict=len(strict), capped=sum(r["capped_count"] for r in seq),
                              both=sum(len(r["both_directions"]) for r in seq),
                              pairs=sum(len(r["pairs"]) for r in seq),
                              strict_unchanged=strict_before == strict and seq == old["step_sequence_reviews"],
                              old={g: before[g] for g in ("six", "eight")}, v2={g: after[g] for g in ("six", "eight")},
                              choctaw=after["by_type"]["choctaw"], old_choctaw=before["by_type"]["choctaw"]))
        print(slug, "strict", cases[-1]["strict"], "actions", len(actions), flush=True)
    alignment = align(*(inputs[x] for x in config["align"]), config["window"])
    for slug, pts, test in config["checks"]:
        new = inputs[slug][2]
        outcome = dict(programme=summary[slug]["programme"], pts=pts, test=test, passed=check_case(new, pts, test))
        if test == "compound":
            children = [r for r in new["actions"] if r.get("parent_pts") == pts]
            outcome.update(order=[r["label_zh"] for r in children],
                           boundary_pts=children[0]["end_pts"] if children else None)
        checks.append(outcome)

    def aggregate(acc):
        ref = acc["reference"]
        matched = {k: v for k, v in acc["v2"].items() if k in ref}
        return dict({k: metrics(ref, v) for k, v in acc.items() if k != "reference"},
                    matched=metrics(ref, matched))

    return dict(registered=aggregate(totals), outside=aggregate(outside), programmes=cases,
                study_b=config["study_b"], inputs_sha256=config["inputs_sha256"],
                alignment=alignment, checks=checks, action_count=boundary_count, grades=grades,
                rejected=rejects, registered_splits=split_names, new_unmatched=extra,
                convention="Exact programme and native anchor PTS. Split children assessed separately. "
                           "Other unpaired technical calls count as false positives.",
                hashes={c["slug"]: c["sha256"] for c in config["cases"]})


def markdown(result):
    reg, outside = result["registered"], result["outside"]
    cases, align_data = result["programmes"], result["alignment"]
    probes = result["checks"]

    def cell(x):
        return f"{x['hits']}/{x['reference']}（{x['recall_pct']}%） · {x['false_positives']}"

    def row(title, group):
        return f"| {title} | {cell(group['six'])} | {cell(group['eight'])} |"

    def total(key):
        return sum(p[key] for p in cases)

    def cho(key):
        return reg[key]["by_type"]["choctaw"]["hits"]

    def checked(test):
        selected = [c for c in probes if c["test"] == test]
        return f"{sum(c['passed'] for c in selected)}/{len(selected)}"

    lines = [
        "# 步法识别 · 八套轻量回归",
        "",
        "按节目与原片整数 PTS 对齐 12 月 22 日复判，三段连续转体的子段单列。"
        "同一批样本中，六类和八类分别多认出 "
        f"{reg['matched']['six']['hits']-reg['old']['six']['hits']}、"
        f"{reg['matched']['eight']['hits']-reg['old']['eight']['hits']} 个。"
        f"乔克塔步从 {cho('old')} 补到 {cho('v2')}/{reg['v2']['by_type']['choctaw']['reference']}，严格候选仍为 {cho('strict')}。",
        "",
        "## 登记接续步",
        "",
        "每格为命中数 / 复判数（召回率） · 误报数。八类在六类上增加转三和莫霍克步。"
        "同一 PTS 报错组内名称计一次误报。未匹配的新提名全部作误报时，见保守行。未被旧索引覆盖的漏步无法计入分母。",
        "",
        "| 口径 | 六类 | 八类 |",
        "|---|---:|---:|",
        row("旧主分类", reg["old"]), row("4c 模拟 A · 唯一假设", reg["proposal_a"]),
        row("4c 模拟 B · 加质心弧", {
            k: dict(hits=h, reference=reg['old'][k]['reference'], false_positives=f,
                    recall_pct=round(100 * h / reg['old'][k]['reference'], 2))
            for k, (h, f) in result["study_b"].items()}),
        row("新版 · 同样本", reg["matched"]), row("新版 · 保守", reg["v2"]),
        "",
        f"新提名中有 {sum(result['new_unmatched'].values())} 个没有旧记录。"
        "4c 的 A 用旧报告重新计算，B 取已批准方案中的模拟值。复判曾参考轨迹，以下为离线一致性结果。",
        "",
        "| 节目 | 官方 | 六类旧→新 / 参考 | 八类旧→新 / 参考 | 乔克塔步旧→新 | 严格 / 限次 | 双向类别 / 组合配对 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for p in cases:
        def delta(g):
            return f"{p['old'][g]['hits']}→{p['v2'][g]['hits']} / {p['v2'][g]['reference']}"
        lines.append(f"| {p['programme']} | StSq{p['official']} | {delta('six')} | {delta('eight')} | "
                     f"{p['old_choctaw']['hits']}→{p['choctaw']['hits']} | {p['strict']} / {p['capped']} | "
                     f"{p['both']} / {p['pairs']} |")
    lines += [
        "",
        f"严格候选 {total('strict')}，限次后 {total('capped')}。"
        f"{total('strict_unchanged')}/{len(cases)} 套候选 PTS、类型、双向、限次和组合结果与基线完全一致。登记窗保持原样。",
        "",
        "## 同一编排与防错检查",
        "",
        f"两站取相对首个 PTS 的 {align_data['window_s'][0]}–{align_data['window_s'][1]} s，"
        f"转体 {align_data['turns'][0]} 对 {align_data['turns'][1]}，严格候选 "
        f"{align_data['strict'][0]} 对 {align_data['strict'][1]}。只按时间顺序一对一配对，容差 0.50 s，"
        f"用初配中位差 {align_data['offset_s']} s 校正一次。固定 {align_data['pairs']} 对，原分类同名 "
        f"{align_data['same_raw']}，新版同名 {align_data['same_final']}，复判同名 {align_data['same_review']}，"
        f"原转向相同 {align_data['same_direction']}，脚别相同 {align_data['same_foot']}。拆分按有序子段比较。"
        "两站差异保留，不以另一站改名。",
        "",
        f"登记窗内未拆连转已分段 {checked('compound')}。子段共享同一分界，父段退出主表。"
        "下表仅核对分界和运动顺序。",
        "",
        "| 节目 | 原锚点 PTS | 分界 PTS | 新顺序 | 与旧复判顺序 |",
        "|---|---:|---:|---|---|",
    ]
    for c in probes:
        if c["test"] == "compound":
            verdict = "相符" if c["order"][:1] == ["结环步"] else "有分歧，交 AI 盲看"
            lines.append(f"| {c['programme']} | {c['pts']} | {c['boundary_pts']} | {' → '.join(c['order'])} | {verdict} |")
    titles = {"no_turn": "手撑、跪滑不重复计步", "no_loop": "开放弧不标结环步或捻转步",
              "weak_air": "短腾空改为快速换足", "split": "捻转步与结环步保留原分界"}
    lines.append("")
    for c in probes:
        if c["test"] in titles:
            lines.append(f"- {c['programme']} · {c['pts']}　{titles[c['test']]}　{'通过' if c['passed'] else '未通过'}")
    paired = [c for c in probes if c["test"] in TECHNICAL]
    lines += [
        f"- 两站关键动作 {sum(c['passed'] for c in paired)}/{len(paired)}，含结环步、乔克塔步、"
        "括弧步接外勾步与捻转步，以及约 121 s 的不同执行。",
        "",
        "## 窗外与交接",
        "",
        "| 窗外口径 | 六类 | 八类 |",
        "|---|---:|---:|", row("旧主分类", outside["old"]), row("新版 · 同样本", outside["matched"]),
        row("新版 · 保守", outside["v2"]), "",
        "窗外包含沿用原分类和旧报告补录，重点防双足转身误叫莫霍克步、低速转身误叫结环步。"
        "新节目先盲看全片，再用轨迹和被拦截候选查漏，按实际承重与小环顺序裁决。",
        "",
        f"全片共 {result['action_count']} 个动作区间，清晰 {result['grades']['clear']}，"
        f"浅刃或短弧 {result['grades']['shallow_or_short']}，证据有限 {result['grades']['limited']}。"
        "原片整数 PTS 区间含起点、不含终点，已查原生时间、顺序、重叠和中英文标签。"
        "本轮只读参数和标注，未进行画面复核或字幕渲染。",
    ]
    if "visual" in result:
        lines += visual_table(result["visual"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--internal", type=Path, help="Machine-readable input for subsequent blind review")
    parser.add_argument("--visual-cases", nargs="+", help="Completed anonymous review IDs under OUT/a1")
    parser.add_argument("--baseline-dir", type=Path, help="Directory with before.json and baseline.json.gz")
    parser.add_argument("--final", action="store_true", help="Score all eight final reviews and the frozen pilot")
    args = parser.parse_args()
    if args.final:
        if args.visual_cases:
            parser.error("--final includes the frozen pilot and all final cases")
        args.visual_cases = FINAL_CASES[:3]
    if args.visual_cases and not args.baseline_dir:
        parser.error("--visual-cases requires --baseline-dir")
    config = read(args.manifest)
    reports = [recompute(case) for case in config["cases"]]
    result = evaluate(config, reports)
    if not all(c["passed"] for c in result["checks"]):
        raise SystemExit("Regression check failed")
    if not all(p["strict_unchanged"] for p in result["programmes"]):
        raise SystemExit("Strict comparison layer changed")
    if args.internal or args.visual_cases:
        # Keep review references and annotations out of the prediction stream.
        streams = {c["slug"]: dict(time_base=read(c["paths"]["baseline"])["provenance"]["time_base"],
                                   **{k: new[k] for k in ("actions", "events", "context_candidates",
                                                         "hops_and_leaps", "rejected_candidates")})
                   for c, (_, new) in zip(config["cases"], reports)}
    if args.visual_cases:
        result["visual"] = visual_review(args.out.parent, args.baseline_dir, args.visual_cases, streams)
    if args.final:
        result["final"] = final_review(args.out.parent, args.baseline_dir, streams)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "footwork_v2_final_eval" if args.final else "footwork_v2_eval"
    prefix = final_table(result["final"]) if args.final else ""
    (args.out / f"{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")
    (args.out / f"{stem}.md").write_text(prefix + markdown(result), "utf8")
    if args.internal:
        args.internal.write_text(json.dumps(streams, ensure_ascii=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    main()
