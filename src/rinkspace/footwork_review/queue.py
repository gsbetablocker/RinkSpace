"""Plan review work in original exposure time, independently of final action identity."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from fractions import Fraction
from math import ceil, floor

from rinkspace.analytics.footwork_terms import HOPS
from . import decisions as d
from .media import selection
from .source import digest, file_hash, read, require, write


def registered_ranges(doc):
    """Use only the signed annotation on its native clock, never an expanded jump guard."""
    case = doc["case"]
    path = case.get("paths", {}).get("annotation")
    if not path:
        return None
    require(file_hash(path) == case["sha256"]["annotation"], "Changed registration")
    ann = read(path)
    require(ann.get("time_base", doc["time_base"]) == doc["time_base"], "Annotation clock mismatch")
    tick = Fraction(*doc["time_base"])

    def limits(row):
        if "pts_range" in row:
            return tuple(row["pts_range"])
        if "takeoff_pts" in row:
            return min(row["takeoff_pts"]), max(row["landing_pts"])
        a, b = row["range"] if "range" in row else (min(row["takeoff"]), max(row["landing"]))
        return ceil(Fraction(str(a))/tick), floor(Fraction(str(b))/tick)

    windows = {"step": [limits(r) for r in ann["step_sequences"]],
               "jump": [limits(r) for r in ann.get("flights", [])], "spin": []}
    for row in ann.get("rotations", []):
        if row["kind"] in ("jump", "spin"):
            windows[row["kind"]].append(limits(row))
    return windows


def protected(item):
    return any(item[k] for k in ("actions", "sources", "previous", "legacy"))


def clearance(item, registered, blind_intervals, tick):
    """All origins must qualify. Partial evidence or missing registration always goes to detail."""
    if not registered or protected(item) or item["blind"] or not item["rejected"]:
        return None
    p = item["id"]
    evidence = []
    for row in item["rejected"]:
        reason = row["reason"]
        if reason == "no_travel_reversal" and row["family"] == "transfer":
            evidence.append(dict(reason=reason))
        elif reason in ("jump", "spin", "air", "off_ice"):
            kinds = [reason] if reason in ("jump", "spin") else ["jump", "spin"]
            match = next((dict(reason=reason, kind=k, pts_range=[a, b])
                          for k in kinds for a, b in registered[k] if a <= p <= b), None)
            if not match:
                return None
            evidence.append(match)
        else:
            return None
        lo, hi = row.get("span_pts", [p, p])
        if any(a <= max(hi, p) and b >= min(lo, p) for a, b in registered["step"]):
            return None
    radius = Fraction(1, 2) / tick
    if any(a <= p+radius and b > p-radius for a, b in blind_intervals):
        return None
    return dict(id=p, rejected=item["rejected"], evidence=evidence, outside_step=True,
                blind_clear_seconds=.5)


def motion(item, pts, tick):
    """Separate the movement and critical instants from context-only arc and neighbor samples."""
    p = item["id"]
    points = {p}
    intervals = [(p, p+1)]

    def duration(seconds):
        half = Fraction(str(seconds))/(2*tick)
        intervals.append((ceil(p-half), floor(p+half)+1))

    for row in item["blind"]:
        intervals.append((row["start_pts"], row["end_pts"]))
        points.update(row.get("key_pts", []))
    for row in item["actions"]:
        intervals.append((row["start_pts"], row["end_pts"]))
        points.add(row["source_pts"])
        if row["identity"] in HOPS:
            points.add(row["start_pts"])
            points.add(min(row["end_pts"], pts[-1]))
    for row in item["sources"]:
        if not item["actions"]:
            duration(row.get("duration_s", 0))
        for field in ("identity_split", "segmentation"):
            if field in row:
                points.add(row[field]["boundary_pts"])
    for row in item["previous"]:
        duration(row["duration"])
    for row in item["legacy"]:
        for label in ("old", "new"):
            if row.get(label):
                duration(row[label].get("duration_s", 0))
    for row in item["rejected"]:
        if "span_pts" in row:
            lo, hi = row["span_pts"]
            intervals.append((lo, hi+1))
            if row["family"] == "hop":
                points.update((lo, hi))
    lo, hi = min(a for a, _ in intervals), max(b for _, b in intervals)
    left, right = bisect_left(pts, lo), bisect_left(pts, hi)
    return (pts[left], pts[right] if right < len(pts) else pts[-1]+1), sorted(points)


def clusters(rows, bounds, tick):
    """Never join two distinct nominations via a bridging observation or a chain of near misses."""
    fixed = {p: [p] for p, item in rows.items() if protected(item)}
    groups = dict(fixed)
    radius = Fraction(7, 20) / tick

    def overlaps(p, q):
        a, b = bounds[p][0]
        c, e = bounds[q][0]
        return a < e and c < b

    # Establish blind anchors before attaching point-like rejections.
    for p in sorted(rows, key=lambda n: (not rows[n]["blind"], n)):
        if p in fixed:
            continue
        candidates = []
        for q, ids in groups.items():
            if not (q in fixed or rows[q]["blind"]):
                continue
            if abs(q-p) > radius or not overlaps(p, q):
                continue
            if any(abs(p-i) > radius or not overlaps(p, i) for i in ids if rows[i]["blind"]):
                continue
            # A packet may have several rejected timestamps on either side
            # of the same nomination. Never use one as a bridge to another.
            candidates.append((abs(p-q), q not in fixed, q))
        target = min(candidates)[2] if candidates else p
        groups.setdefault(target, []).append(p)
    return dict(sorted(groups.items()))


def packet_spec(packet):
    return {k: packet[k] for k in ("id", "ids", "start_pts", "end_pts", "motion_pts", "key_pts",
                                     "rotation", "transfer")}


def schedule(doc, items, observed, locked=()):
    """Called after blind_coverage. Prior signed decisions have precedence over automatic exclusions."""
    pts = [r[0] for r in doc["frames"]]
    tick = Fraction(*doc["time_base"])
    windows = registered_ranges(doc)
    blind = [(e["start_pts"], e["end_pts"]) for row in items.values() for e in row["blind"]]
    done = [p for vote in locked for p in vote["ids"]]
    pending, cleared = {}, []
    bounds = {p: motion(row, pts, tick) for p, row in items.items()}
    old_pages = 0
    for p, row in items.items():
        old_pages += ceil((bisect_left(pts, row["end_pts"])-bisect_left(pts, row["start_pts"]))/8)
        if p in done:
            continue
        excluded = clearance(row, windows, blind, tick)
        if excluded:
            cleared.append(excluded)
        else:
            pending[p] = row

    packets = []
    for p, ids in clusters(pending, bounds, tick).items():
        rows = [items[i] for i in ids]
        lo = min(bounds[i][0][0] for i in ids)
        hi = max(bounds[i][0][1] for i in ids)
        keys = sorted({v for i in ids for v in bounds[i][1]})
        transfer = any(r["transfer"] for r in rows)
        rotation = any(r["rotation"] for r in rows)
        pad = (1 if transfer else Fraction(4, 5))/tick
        first = min(min(r["start_pts"] for r in rows), pts[max(0, bisect_right(pts, lo-pad)-1)])
        right = bisect_left(pts, hi+pad)
        end = max(max(r["end_pts"] for r in rows), pts[right] if right < len(pts) else pts[-1]+1)
        spec = dict(id=p, ids=ids, start_pts=first, end_pts=end, motion_pts=[lo, hi],
                    key_pts=keys, rotation=rotation, transfer=transfer)
        full, core = selection(pts, doc["time_base"], spec)
        packets.append(dict(**spec, frames=len(full), sheet_frames=len(core), pages=ceil(len(core)/8)))
    review_ids = [i for packet in packets for i in packet["ids"]]
    require(Counter(done + review_ids + [r["id"] for r in cleared]) == Counter(items.keys()),
            "Review schedule lost or duplicated a source")
    counts = dict(sources=len(items), previous_pages=old_pages, packets=len(packets),
                  pending_ids=len(review_ids), auto_cleared=len(cleared), migrated_votes=len(locked),
                  migrated_ids=len(done), pages=sum(p["pages"] for p in packets),
                  sheet_frames=sum(p["sheet_frames"] for p in packets))
    return dict(version=2, seal=doc["seal"], union_hash=digest(items), observations_hash=digest(observed),
                migrated_hash=digest(locked), counts=counts, packets=packets, auto_cleared=cleared)


def import_votes(doc, items, private, saved):
    """Verify unaltered A1-1 answers and old full-window proof files on every reuse."""
    require(saved["version"] == 1 and saved["union_hash"] == digest(items), "Wrong original decision ledger")
    selected = {i: items[i] for vote in saved["decisions"] for i in vote["ids"]}
    d.merge(doc, selected, dict(saved, union_hash=digest(selected)), private)
    return saved["decisions"]


def read_locked(doc, items, private):
    path = private / "imported.json"
    return import_votes(doc, items, private, read(path)) if path.exists() else []


def migrate(doc, items, private, paths):
    """Append verified A1-1 fragments transactionally. Never rewrite an input or an old proof."""
    original = read_locked(doc, items, private)
    index = {p: v for v in original for p in v["ids"]}
    combined = list(original)
    for source in paths:
        if not source.is_dir():
            files = [source]
        else:
            # A batch root can contain inputs, blind ledgers and templates, too.
            files = sorted({p for pattern in ("output_*.json", "decisions.a1-1.partial.json", "decisions.json")
                            for p in source.rglob(pattern) if p.parent.name != "merged"})
            if not files:
                # Accept an export directory with arbitrary fragment names.
                for p in sorted(source.glob("*.json")):
                    if "template" in p.name:
                        continue
                    obj = read(p)
                    rows = obj.get("decisions", [obj]) if isinstance(obj, dict) else obj
                    if isinstance(rows, list) and rows and all(isinstance(r, dict) and "ids" in r for r in rows):
                        files.append(p)
            require(files, "No A1-1 decision fragments found")
        for path in files:
            obj = read(path)
            if isinstance(obj, dict) and "ids" not in obj:
                require(obj.get("version", 1) == 1 and obj.get("seal", doc["seal"]) == doc["seal"]
                        and obj.get("union_hash", digest(items)) == digest(items), "Foreign decision file")
                records = obj["decisions"]
            else:
                records = obj if isinstance(obj, list) else [obj]
            for vote in records:
                if vote.get("operation") == "" and not any(vote.get(k) for k in (
                        "receipts", "visible", "inferred", "counterevidence")):
                    # Only an untouched A1-1 placeholder may be ignored.
                    subset = {p: items[p] for p in vote["ids"]}
                    require(d.template(doc, subset)["decisions"] == [vote], "Partially edited blank vote")
                    continue
                prior = [index[p] for p in vote["ids"] if p in index]
                if prior:
                    require(all(vote == v for v in prior), f"Conflicting prior judgements: {vote['ids']}")
                    continue
                combined.append(vote)
                for p in vote["ids"]:
                    index[p] = vote
    saved = dict(version=1, seal=doc["seal"], union_hash=digest(items), decisions=combined)
    import_votes(doc, items, private, saved)
    if len(combined) != len(original):
        write(private / "imported.json", saved)
    return combined


def form(items, plan, locked, packets=None):
    """Prefill signed rows only in the global form. Each shard owns just its new packets."""
    votes = list(locked) if packets is None else []
    for packet in plan["packets"] if packets is None else packets:
        ids = packet["ids"]
        original = d.original(items, ids)
        final = [dict(a, observed=dict(foot="unknown", direction="unknown", entry_edge="", exit_edge=""))
                 for a in original]
        votes.append(dict(ids=ids, operation="", original=original, visible="", inferred="",
                          counterevidence="", receipts=[], final=final))
    return dict(version=2, seal=plan["seal"], union_hash=plan["union_hash"], queue_hash=digest(plan),
                decisions=votes)


def publish(doc, out, items, observed, plan, locked):
    """Keep the lossless raw index beside the operational queue and its audit trail."""
    template = form(items, plan, locked)
    # Keep the original single-anchor layout available for conversations
    # exporting more legacy votes. It must not be confused with the new queue.
    legacy = out / "decisions.a1-1.template.json"
    if not legacy.exists():
        write(legacy, d.template(doc, items))
    write(out / "union.json", items)
    write(out / "queue.json", plan)
    write(out / "auto_cleared.json", plan["auto_cleared"])
    write(out / "decisions.template.json", template)
    write(out.parent / "decision.schema.json", d.schema())
    write(out.parent / "decision.a1-1.schema.json", d.schema(version=1))
    if locked:
        require(read(out / "decisions.template.json")["decisions"][:len(locked)] == locked,
                "Migration readback failed")
        write(out / "migration.json", dict(seal=plan["seal"], queue_hash=digest(plan),
              votes=len(locked), ids=sum(len(v["ids"]) for v in locked), migrated_hash=digest(locked),
              operations=dict(Counter(v["operation"] for v in locked)), missing=0, modified=0,
              receipt_checks=sum(len(v["receipts"]) for v in locked)))
    # Comparable estimates with no earlier review, alongside actual remaining work.
    fresh = schedule(doc, items, observed) if locked else plan
    summary = dict(covered=len(doc["frames"]), union=len(items), queue_hash=digest(plan),
                   from_scratch=fresh["counts"], remaining=plan["counts"])
    write(out / "workload.json", summary)
    return summary


def divide(plan, count):
    """Contiguous, page-balanced shards. Never cut through even one packet's source IDs."""
    packets = plan["packets"]
    require(1 <= count <= len(packets), "Invalid shard count")
    prefix = [0]
    right = []
    for p in packets:
        prefix.append(prefix[-1]+p["pages"])
        right.append(max(max(p["ids"]), right[-1] if right else p["id"]))
    left = [min(p["ids"]) for p in packets]
    for i in range(len(packets)-2, -1, -1):
        left[i] = min(left[i], left[i+1])
    cuts = [i for i in range(1, len(packets)) if right[i-1] < left[i]]
    require(len(cuts) >= count-1, "No non-overlapping time partition for that shard count")
    borders = [0]
    for k in range(1, count):
        choices = cuts[:len(cuts)-(count-1-k)]
        cut = min(choices, key=lambda i: abs(prefix[i]*count - prefix[-1]*k))
        borders.append(cut)
        cuts = [i for i in cuts if i > cut]
    borders.append(len(packets))
    return [packets[a:b] for a, b in zip(borders, borders[1:])]


def shard(out, items, plan, count):
    folder = out / "shards" / f"{digest(plan)[:12]}-{count}"
    parts = []
    for number, packets in enumerate(divide(plan, count), 1):
        template = form(items, plan, [], packets)
        ids = [p for packet in packets for p in packet["ids"]]
        template["shard"] = dict(number=number, count=count)
        path = folder / f"part-{number}.template.json"
        if path.exists():
            require(read(path) == template, "Edited shard template exists. Save it as a separate answer file")
        else:
            write(path, template)
        parts.append(dict(number=number, anchor_pts=[min(ids), max(ids)], packets=len(packets),
                          sources=len(ids), pages=sum(r["pages"] for r in packets)))
    write(folder / "index.json", dict(queue_hash=digest(plan), parts=parts))
    return dict(folder=str(folder), parts=parts)


def combine(doc, items, plan, locked, private, paths):
    parts = {}
    assignments = divide(plan, len(paths))
    header = form(items, plan, [], [])
    for path in paths:
        part = read(path)
        tag = part.pop("shard")
        i = tag["number"]
        votes = part.pop("decisions")
        require(type(i) is int and 1 <= i <= len(paths) and tag["count"] == len(paths) and i not in parts,
                "Missing, duplicate or unexpected shard")
        require(dict(part, decisions=[]) == header, "Stale or foreign shard")
        allowed = [p for packet in assignments[i-1] for p in packet["ids"]]
        require(Counter(p for v in votes for p in v["ids"]) == Counter(allowed), "Wrong shard membership")
        parts[i] = votes
    header["decisions"] = list(locked) + [v for i in sorted(parts) for v in parts[i]]
    d.merge(doc, items, header, private, plan=plan, locked=locked)
    return header
