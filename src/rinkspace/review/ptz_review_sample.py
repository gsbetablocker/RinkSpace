"""Two offline passes over disjoint matched tasks from frozen review queues."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote

from . import ptz_review_audit as audit, ptz_review_desk as desk
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file


def matched(pairs, pool, *, post=False):
    """Keep the two sets disjoint, including their playback shoulders."""
    windows = defaultdict(list)
    first = []
    require(pairs, "empty sample")
    for index, pair in enumerate(pairs, 1):
        require(len(pair) == 2 and all(uid in pool for uid in pair), "unknown sample task")
        a, b = (pool[uid] for uid in pair)
        require(a["programme"] == b["programme"] and a["alarm_types"] == b["alarm_types"],
                "unmatched programme or material")
        for row in (a, b):
            require(row["kind"] == "returned" and row.get("cues") and row.get("return_material")
                    and row["action"] == "review", "not an open review")
            lo, hi = row["start_pts"], row["end_pts"]
            require(hi - lo == (row["frames"]-1)*row["step"], "invalid playback range")
            played = windows[row["source"]]
            require(all(hi < start or lo > end for start, end in played), "overlapping sample clips")
            played.append((lo, hi))
        first.append(dict(b if post else a, pair=index))
    return first


def by_material(rows, events):
    """Count each exported answer once, including uncertainty and zero-replay visits."""
    answers = {e["id"]: e for e in events}
    categories = defaultdict(list)
    for row in rows:
        if row["id"] not in answers:
            continue
        event = answers[row["id"]]
        parts = desk.segments(event, row)
        require(parts and all(p["phase"] != "legacy" for p in parts), "missing sample timing")
        require(all(type(event.get(k)) is int and event[k] >= 0 for k in
                    ("resumes", "toggles", "replays", "autoReplays"))
                and event["autoReplays"] <= min(event["replays"], event["resumes"]), "bad sample counters")
        ms = Counter()
        for p in parts:
            ms[p["phase"]] += p["ms"]
        ms["locate"] = sum(t for k, t in ms.items() if k.endswith("_seek") and k!="start_seek")
        ms["judgment"] = ms["inspect"] + ms["decision"]
        ms["total"] = sum(p["ms"] for p in parts)
        for key in ("all", row["alarm_types"]):
            categories[key].append((event, ms))
    result = {}
    for key, visits in categories.items():
        groups = {}
        for phase in ("total", "switch", "start_seek", "play", "locate", "inspect", "replay", "decision",
                      "judgment", "step_seek", "auto_seek", "cue_seek"):
            values = [ms[phase] for _, ms in visits]
            groups[phase] = dict(sum_ms=sum(values), median_ms=median(values))
        result[key] = dict(visits=len(visits), replayed=sum(ms["replay"] > 0 for _, ms in visits),
                           manual_replays=sum(e["replays"] - e["autoReplays"] for e, _ in visits),
                           steps=sum(e.get("stepCount",0) for e, _ in visits),
                           pauses=sum(e.get("pauseCount",0) for e, _ in visits),
                           toggles=sum(e["toggles"] for e, _ in visits),
                           resumed=sum(e.get("resumes", 0) > 0 for e, _ in visits),
                           answers=dict(Counter(e["answer"] for e, _ in visits)), times=groups)
    return result


def paired(pairs, pool, baseline, followup):
    """Pair complete answers only. The interrupted subset is determined by both sessions."""
    records = []
    for i,(uid,vid) in enumerate(pairs,1):
        if uid not in baseline or vid not in followup:
            continue
        item = dict(pair=i, programme=pool[uid]["programme"], material=pool[uid]["alarm_types"])
        for group, key, ev in (("A",uid,baseline[uid]),("B",vid,followup[vid])):
            times = by_material([pool[key]],[ev])["all"]["times"]
            item[group+"_id"] = key
            item[group+"_answer"] = ev["answer"]
            item[group+"_resumes"] = ev["resumes"]
            item[group+"_steps"] = ev.get("stepCount",0)
            for phase in ("total","play","judgment","replay","locate","step_seek","auto_seek"):
                item[group+"_"+phase+"_ms"] = times[phase]["sum_ms"]
        item["saved_ms"] = item["A_total_ms"]-item["B_total_ms"]
        records.append(item)
    def stats(items):
        if not items:
            return None
        out = dict(pairs=len(items), median_saved_ms=median(a["saved_ms"] for a in items))
        for group in ("A","B"):
            out[group] = {k:sum(a[group+"_"+k+"_ms"] for a in items)/1000
                          for k in ("total","judgment","replay","locate","step_seek","auto_seek")}
            out[group]["answers"] = dict(Counter(a[group+"_answer"] for a in items))
        out["reduction"] = 1-out["B"]["total"]/out["A"]["total"]
        return out
    clean = [r for r in records if not (r["A_resumes"] or r["B_resumes"])]
    return records,dict(planned=len(pairs), all_pairs=stats(records), uninterrupted=stats(clean),
                        by_material={k:stats([r for r in records if r["material"]==k])
                                     for k in sorted({a["material"] for a in records})})


def run(args):
    root = audit.root(args.job, args.output)
    require(args.stage in ("desk", "timing") and Path(args.sample).name == args.sample
            and args.sample not in (".", "..", "existing", "fresh"), "invalid sample")
    work = root / args.sample
    plan = read(work/"plan.json")
    require(plan["schema"] == "ptz-matched/1" and set(plan["arms"]) <= {"existing", "fresh"},
            "invalid sample plan")
    names = read(work/"names.json")
    pool, reports = {}, {}
    for arm, stamp in plan["arms"].items():
        directory = root/arm
        require(digest(directory/"results.json") == stamp, "changed sample inputs")
        modes, reports[arm] = desk.catalog(directory)
        for row in modes["after"]:
            require(row["id"] not in pool, "ambiguous task")
            pool[row["id"]] = dict(row, queue=arm)
    post = getattr(args,"post",False)
    rows = matched(plan["pairs"], pool, post=post)
    for row in rows:
        hint = plan.get("targets", {}).get(row["id"])
        if hint:
            require(hint["pts"] == row["focus_pts"], "wrong sample prompt time")
            row.update(region=hint["region"], suffix=hint.get("suffix", False))
    modes = dict(after=rows, before=[])
    signature = sha256(("baseline/1/"+digest(work/"plan.json")+digest(work/"names.json")).encode()).hexdigest()
    first = signature
    if post:
        require(read(work/"study.json")["study"] == signature, "wrong baseline")
        signature = sha256(("step/1/"+signature).encode()).hexdigest()
        work = work/"B"
        work.mkdir(exist_ok=True)
    if args.stage == "timing":
        events = desk.collect(work, args.sessions, modes, signature, sample_report=by_material)
        if post and events and (work.parent/"session-A.json").exists():
            log = read(work.parent/"session-A.json")
            require(log["schema"]=="ptz-review-time/1" and log["study"]==first,"wrong baseline log")
            desk.summarize(dict(after=matched(plan["pairs"],pool),before=[]),log["events"])
            records, result = paired(plan["pairs"],pool,{x["id"]:x for x in log["events"]},
                                     {x["id"]:x for x in events})
            if records:
                csv_file(work/"paired.csv",records)
                save_json(work/"paired.json",result)
        return 0
    sources = {}
    for arm, report in reports.items():
        items = [r for r in rows if r["queue"] == arm]
        guides = desk.guide_folder(root/arm, report, items)
        for row in items:
            source = row["source"]
            if source not in sources:
                sources[source] = digest(source)
            require(sources[source] == report["programmes"][row["programme"]]["source"],
                    "changed sample footage")
            row["guideBase"] = quote(Path(os.path.relpath(guides, work)).as_posix())
            row["url"] = quote(Path(os.path.relpath(source, work)).as_posix())
            row["title"] = names.get(row["programme"], row["programme"])
    if post:
        from .ptz_review_detail import build
        build(args.job, work, rows, reports)
    desk.write_page(work, modes, signature, sample=True, post=post)
    return 0
