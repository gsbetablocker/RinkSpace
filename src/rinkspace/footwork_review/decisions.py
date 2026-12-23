"""Independent blind receipts, time-keyed union and explicit decision lineage."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from fractions import Fraction

from rinkspace.analytics.footwork_terms import (
    FIELD_MOVES, GLIDE_FIELD_MOVES, GRADES, NAMES, REASONS, TECHNICAL, TWO_FOOT_FIELD_MOVES,
)
from .source import digest, read, require


def check_receipt(private, seal, kind, spec, receipt, expected=None):
    # A refreshed packet never invalidates a signed A1-1 or full-sheet receipt.
    suffix = "-" + digest(receipt) if kind == "packet" else ""
    path = private / "receipts" / f"{kind}-{spec['id']}{suffix}.json"
    require(path.is_file(), "Missing packet receipt")
    proof = read(path)
    if expected is not None:
        sheets = expected["frames" if proof.get("full_sheet") else "sheet_frames"]
        require(proof["count"] == expected["frames"] and proof.get("sheet_frames") == sheets,
                "Incomplete detail receipt")
    require(proof["seal"] == seal and proof["spec"] == digest(spec)
            and proof["receipt"] == receipt and proof["count"] > 0
            and ("pts" not in spec or proof["count"] == len(spec["pts"])), "Mismatched packet receipt")


def blind_coverage(doc, info, observed, private):
    require(observed["plan_hash"] == digest(info), "Wrong blind plan")
    seen = set()
    reports = {r["id"]: r for r in observed["segments"]}
    require(len(reports) == len(observed["segments"]) == len(info["segments"])
            and set(reports) == {s["id"] for s in info["segments"]}, "Missing or duplicate blind report")
    for spec in info["segments"]:
        review = reports[spec["id"]]
        check_receipt(private, doc["seal"], "blind", spec, review["receipt"])
        require(review["seen_pts"] == spec["pts"] and review["missing_pts"] == []
                and review["visible"].strip(), "Missing blind observation")
        require(all(f["source_pts"] in spec["pts"] for f in review.get("findings", [])),
                "Blind finding belongs to another segment")
        seen.update(review["seen_pts"])
    require(seen == {f[0] for f in doc["frames"]}, "Blind coverage incomplete")
    return len(seen)


def check_finding(e, ticks):
    a, p, b = e["start_pts"], e["source_pts"], e["end_pts"]
    require(all(type(x) is int for x in (a, p, b)) and a in ticks and p in ticks
            and (b in ticks or b == max(ticks)+1) and a <= p < b and isinstance(e["visible"], str)
            and e["visible"].strip() and isinstance(e["inferred"], str), "Invalid blind finding")
    require(all(type(k) is int and k in ticks and a <= k < b for k in e.get("key_pts", []))
            and all(isinstance(e.get(k, False), bool) for k in ("transfer", "rotation")), "Invalid blind anchor")


def union(doc, findings):
    """An anchor can have multiple origins. Keep every piece of evidence."""
    pts = [f[0] for f in doc["frames"]]
    clock = Fraction(*doc["time_base"])
    items = {}

    def native(p):
        i = bisect_left(pts, p)
        return min(pts[max(i-1, 0):i+1], key=lambda v: abs(v-p))

    stream = doc["stream"]

    def at(p):
        require(type(p) is int and pts[0] <= p <= pts[-1], f"Anchor outside clock: {p}")
        return items.setdefault(p, dict(id=p, actions=[], blind=[], previous=[], rejected=[],
                                       legacy=[], sources=[], key_pts=[p], transfer=False, rotation=False))

    for e in stream["actions"]:
        q = at(e.get("parent_pts", e["source_pts"]))
        q["actions"].append(e)
        q["transfer"] |= "→" in e["foot"]
        q["rotation"] |= "parent_pts" in e
        q["key_pts"].extend([e["start_pts"], e["source_pts"], e["end_pts"]])
    for group in ("events", "context_candidates", "hops_and_leaps"):
        for e in stream[group]:
            q = at(e["source_pts"])
            q["sources"].append(e)
            q["transfer"] |= "transfer" in e or "→" in e.get("foot", "")
            half = round(Fraction(str(e.get("duration_s", 0))) / (2*clock))
            q["key_pts"].extend([q["id"]-half, q["id"]+half])
            for side in ("entry", "exit"):
                q["key_pts"].extend(e.get("edge_evidence", {}).get(side, {}).get("source_pts", []))
            for label in ("identity_split", "segmentation"):
                if label in e:
                    q["rotation"] = True
                    q["key_pts"].append(e[label]["boundary_pts"])
    for e in stream["rejected_candidates"]:
        q = at(e["source_pts"])
        q["rejected"].append(e)
        q["transfer"] |= e["family"] == "transfer"
        q["key_pts"].extend(e.get("span_pts", []))
    for e in doc["previous"]:
        q = at(e["pts"])
        q["previous"].append(e)
        q["transfer"] |= "→" in e["foot"]
        q["rotation"] |= bool(e.get("boundary"))
        # The old subtitle hold was padded. Use the recorded movement duration.
        half = round(Fraction(str(e["duration"])) / (2 * clock))
        q["key_pts"].extend([q["id"] - half, q["id"] + half])
    for e in doc["legacy"]:
        q = at(e["pts"])
        q["legacy"].append(e)
        for old in (e.get("old"), e.get("new")):
            if old:
                q["transfer"] |= "→" in old.get("foot", "")
                half = round(Fraction(str(old.get("duration_s", 0))) / (2*clock))
                q["key_pts"].extend([q["id"]-half, q["id"]+half])
    ticks = set(pts)
    for e in findings:
        check_finding(e, ticks)
        q = at(e["source_pts"])
        a, b = e["start_pts"], e["end_pts"]
        q["blind"].append(e)
        q["key_pts"].extend([a, b, *e.get("key_pts", [])])
        q["transfer"] |= e.get("transfer", False)
        q["rotation"] |= e.get("rotation", False)
    for p, q in sorted(items.items()):
        points = q["key_pts"]
        if q["rotation"]:
            # Include the preceding entry and following exit, not just the
            # immediately adjacent rejected proposal.
            before = [a for a in stream["actions"] if a["end_pts"] <= min(points)]
            after = [a for a in stream["actions"] if a["start_pts"] >= max(points)]
            if before:
                points.append(before[-1]["start_pts"])
            if after:
                points.append(after[0]["end_pts"])
        # Durations in older reviews are rounded to centiseconds. The
        # manifest must still refer only to real, integer source exposures.
        q["key_pts"] = sorted({native(v) for v in points if pts[0] <= v <= pts[-1]})
        pad = (1 if q["transfer"] else Fraction(4, 5)) / clock
        a = max(0, bisect_right(pts, min(points) - pad) - 1)
        b = bisect_left(pts, max(points) + pad)
        q.update(start_pts=pts[a], end_pts=pts[b] if b < len(pts) else pts[-1]+1)
    return dict(sorted(items.items()))


def detail_spec(item):
    # Only extraction coordinates leave the private union.
    return {k: item[k] for k in ("id", "start_pts", "end_pts", "key_pts")}


FEET = ["L", "R", "both", "L→R", "R→L", "both→L", "both→R", "L→both", "R→both", "unknown"]
DIRECTIONS = ["CW", "CCW", "unknown"]
OPERATIONS = ["keep", "rename", "add", "delete", "split", "merge"]


def schema(version=2):
    def obj(**fields):
        return dict(type="object", required=list(fields), properties=fields, additionalProperties=False)

    def array(items, n=0):
        return dict(type="array", items=items, minItems=n)

    text = dict(type="string", minLength=1)
    pts = dict(type="integer")
    orientation = dict(foot=dict(enum=FEET), direction=dict(enum=DIRECTIONS))
    facts = obj(**orientation, entry_edge=dict(type="string"), exit_edge=dict(type="string"))
    final = obj(identity=dict(enum=list(NAMES)), start_pts=pts, end_pts=pts, source_pts=pts,
                **orientation, observed=facts,
                execution=obj(grade=dict(enum=list(GRADES)), reasons=array(dict(enum=list(REASONS)))))
    # Constrain only the final reading. The original remains a verbatim record.
    def when(names, **fields):
        return {"if": {"properties": {"identity": {"enum": sorted(names)}}},
                "then": {"properties": fields}}

    final["allOf"] = [
        when(TWO_FOOT_FIELD_MOVES, foot=dict(enum=["both"]),
             observed=dict(properties=dict(entry_edge=dict(enum=[""]), exit_edge=dict(enum=[""])))),
        when(FIELD_MOVES.keys() - TWO_FOOT_FIELD_MOVES, foot=dict(enum=["L", "R"])),
        when(FIELD_MOVES.keys() - GLIDE_FIELD_MOVES, direction=dict(enum=["CW", "CCW"])),
    ]
    original = obj(identity=dict(enum=list(NAMES)), start_pts=pts, end_pts=pts, source_pts=pts,
                   foot=orientation["foot"], direction=dict(enum=[*DIRECTIONS, "—"]),
                   execution=final["properties"]["execution"])
    vote = obj(ids=array(pts, 1), operation=dict(enum=OPERATIONS), original=array(original),
               visible=text, inferred=dict(type="string"), counterevidence=text,
               receipts=array(text, 1), final=array(final))
    fields = dict(version=dict(enum=[version]), seal=text, union_hash=text,
                  decisions=array(vote, 1 if version == 1 else 0))
    if version == 2:
        fields["queue_hash"] = text
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": f"Footwork review v{version}",
            **obj(**fields)}


def validate(value, spec):
    """Check the exact JSON Schema subset emitted above, without an optional runtime dependency."""
    if "enum" in spec:
        require(value in spec["enum"] and type(value) is type(spec["enum"][0]), "Unknown decision value")
        return
    kind = spec.get("type", "object")
    require(type(value) is {"array": list, "object": dict, "integer": int, "string": str}[kind],
            f"Expected {kind}")
    if kind == "object":
        if "required" in spec:
            require(set(value) == set(spec["properties"]), "Incomplete or unexpected decision fields")
        for key, sub in spec["properties"].items():
            validate(value[key], sub)
        for rule in spec.get("allOf", []):
            if value["identity"] in rule["if"]["properties"]["identity"]["enum"]:
                validate(value, rule["then"])
    elif kind == "array":
        require(len(value) >= spec["minItems"], "Missing items")
        for v in value:
            validate(v, spec["items"])
    elif kind == "string":
        require(len(value.strip()) >= spec.get("minLength", 0), "Missing evidence")


def original(items, ids):
    fields = ("identity", "start_pts", "end_pts", "source_pts", "foot", "direction", "execution")
    return [{k: a[k] for k in fields} for p in ids for a in items[p]["actions"]]


def template(doc, items):
    decisions = []
    for p in items:
        old = original(items, [p])
        final = [dict(a, observed=dict(foot="unknown", direction="unknown", entry_edge="", exit_edge=""))
                 for a in old]
        decisions.append(dict(ids=[p], operation="", original=old, visible="", inferred="",
                              counterevidence="", receipts=[], final=final))
    return dict(version=1, seal=doc["seal"], union_hash=digest(items), decisions=decisions)


def simulated(doc, items):
    """In-memory transport fixture. No valid visual receipt or production write."""
    result = template(doc, items)
    for v in result["decisions"]:
        v.update(operation="keep" if v["final"] else "delete", visible="SIMULATION",
                 counterevidence="SIMULATION", receipts=["SIMULATION"])
    return result


def edge_sign(edge):
    """Sign of the skating arc, positive CCW, for a known edge."""
    if not edge:
        return 0
    return (1 if edge[0] == "L" else -1) * (1 if edge[1] == "F" else -1) * (1 if edge[2] == "O" else -1)


def check_action(a, ticks, end_sentinel):
    import re
    from rinkspace.analytics.turn_evidence import turn_name

    p, lo, hi = a["source_pts"], a["start_pts"], a["end_pts"]
    require(lo in ticks and p in ticks and (hi in ticks or hi == end_sentinel) and lo <= p < hi,
            "Non-native or empty final interval")
    identity, foot, direction = a["identity"], a["foot"], a["direction"]
    obs, evidence = a["observed"], a["execution"]
    for field in ("foot", "direction"):
        require(obs[field] == "unknown" or a[field] == obs[field], "Contradictory foot or direction")
    require((evidence["grade"] == "clear") == (not evidence["reasons"]), "Missing or conflicting evidence grade")
    # A straight push has no clockwise/counterclockwise turn to observe.
    # A visible change from two skates to one is a generic support change.
    straight = identity == "change_foot" and obs["foot"] == foot and obs["direction"] == "unknown"
    oriented = direction != "unknown" or straight or identity in GLIDE_FIELD_MOVES
    require((foot != "unknown" and oriented) or evidence["grade"] == "limited",
            "Unresolved orientation needs a reason")
    if identity in FIELD_MOVES:
        sides = ("both",) if identity in TWO_FOOT_FIELD_MOVES else ("L", "R")
        require(foot in sides, "Incompatible field move support")
        require(identity in GLIDE_FIELD_MOVES or direction in ("CW", "CCW"), "Missing field move rotation")
    elif identity in ("mohawk", "choctaw"):
        require(foot in ("L→R", "R→L"), "No change of foot")
    elif identity in ("change_foot", "change_foot_turn"):
        require(foot in ("L→R", "R→L") or
                (foot in ("both→L", "both→R", "L→both", "R→both") and obs["foot"] == foot),
                "No observed support change")
    elif identity in TECHNICAL or identity in ("one_foot_turn", "full_turn"):
        require(foot in ("L", "R"), "Not single-foot support")
    entry, exit_ = obs["entry_edge"], obs["exit_edge"]
    for edge, side in ((entry, foot.split("→")[0]), (exit_, foot.split("→")[-1])):
        if edge:
            require(re.fullmatch("[LR][FB][IO]", edge) and edge[0] == side, "Observed edge disagrees with foot")
    if entry and exit_:
        if identity in ("mohawk", "choctaw"):
            require(entry[1] != exit_[1] and (entry[2] == exit_[2]) == (identity == "mohawk"),
                    "Contradictory transfer direction or edge")
        elif identity in ("bracket", "rocker", "counter", "three_turn"):
            require(entry[1] != exit_[1] and direction != "unknown" and
                    identity == turn_name(edge_sign(entry), edge_sign(exit_), 1 if direction == "CCW" else -1),
                    "Contradictory turn direction or edge")


def merge(doc, items, result, private, *, simulation=False, plan=None, locked=()):
    """Validate the complete edit script before emitting any candidate result."""
    validate(result, schema(version=2 if plan is not None else 1))
    require(result["seal"] == doc["seal"] and result["union_hash"] == digest(items), "Stale decision file")
    votes = result["decisions"]
    packets, carried, cleared = {}, {}, []
    if plan is not None:
        from .queue import packet_spec
        require(result["queue_hash"] == digest(plan) and plan["union_hash"] == digest(items)
                and plan["migrated_hash"] == digest(locked), "Stale queue or imported decisions")
        packets = {p["id"]: p for p in plan["packets"]}
        carried = {v["ids"][0]: v for v in locked}
        cleared = [r["id"] for r in plan["auto_cleared"]]
        expected = [i for r in plan["packets"] for i in r["ids"]] + [i for v in locked for i in v["ids"]]
        require(Counter(expected + cleared) == Counter(items.keys()), "Invalid schedule coverage")
    claimed = [p for v in votes for p in v["ids"]]
    require(Counter(claimed + cleared) == Counter(items.keys()), "Unresolved, unknown or repeated parent")
    ticks = {f[0] for f in doc["frames"]}
    sentinel = max(ticks)+1
    actions = []

    def names(seq):
        return [x["identity"] for x in seq]

    for vote in votes:
        ids, op = vote["ids"], vote["operation"]
        old, final = vote["original"], vote["final"]
        require(old == original(items, ids), "Changed original judgement")
        require(simulation or "SIMULATION" not in (vote["visible"], vote["counterevidence"]),
                "Synthetic judgement")
        if plan is None or ids[0] in carried:
            if plan is not None:
                require(carried[ids[0]] == vote, "An imported judgement was changed")
            require(len(vote["receipts"]) == len(ids), "Missing detail receipt")
            if not simulation:
                for p, token in zip(ids, vote["receipts"]):
                    check_receipt(private, doc["seal"], "detail", detail_spec(items[p]), token)
            group = [items[p] for p in ids]
        else:
            # One receipt covers the complete ordered list of anchors in a packet.
            group = []
            offset = 0
            for token in vote["receipts"]:
                require(offset < len(ids) and ids[offset] in packets, "Unknown or repeated review packet")
                packet = packets[ids[offset]]
                end = offset + len(packet["ids"])
                require(ids[offset:end] == packet["ids"], "Packet anchors must stay together")
                if not simulation:
                    check_receipt(private, doc["seal"], "packet", packet_spec(packet), token, packet)
                group.append(packet)
                offset = end
            require(offset == len(ids), "Missing packet receipt")
        if op == "merge":
            # A previously split turn has one parent ID and multiple
            # original children. Reuniting them needs one receipt, not two.
            require((len(ids) >= 2 or len(old) >= 2) and len(final) == 1,
                    "Merge requires multiple actions or sources and a single result")
        else:
            require(len(group) == 1, "Multiple packets require merge")
            if op == "keep":
                require(final and names(old) == names(final), "Keep must preserve names and count")
            elif op == "rename":
                require(len(old) == len(final) and names(old) != names(final), "Invalid rename")
            elif op == "add":
                require(not old and len(final) == 1, "Addition already present or not singular")
            elif op == "delete":
                require(not final, "Deletion still has a caption")
            else:
                require(len(final) >= 2, "A split must produce multiple children")
        spans = sorted((p["start_pts"], p["end_pts"]) for p in group)
        high = spans[0][1]
        for start, end in spans[1:]:
            require(start <= high, "Unreviewed gap between merged sources")
            high = max(high, end)
        for a in final:
            check_action(a, ticks, sentinel)
            require(spans[0][0] <= a["start_pts"] and a["end_pts"] <= high, "Action outside detail coverage")
            zh, en = NAMES[a["identity"]]
            actions.append(dict(a, label_zh=zh, label_en=en, parent_ids=ids, operation=op))
    actions.sort(key=lambda a: a["start_pts"])
    require(all(a["end_pts"] <= b["start_pts"] for a, b in zip(actions, actions[1:])),
            "Overlapping actions or duplicated parent and child")
    return actions, dict(union=len(items), resolved=len(items), adjudicated=len(claimed),
                         auto_cleared=len(cleared), undecided=0, duplicate=0,
                         contradictions=0, operations=dict(Counter(v["operation"] for v in votes)))
