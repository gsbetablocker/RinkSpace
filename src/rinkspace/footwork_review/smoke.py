"""Non-publishing checks for a pinned programme. Smoke data is never a review."""
from __future__ import annotations

from .decisions import detail_spec, merge, simulated, union
from .media import packet
from .source import digest, read, require, write
from .statistics import recompute
from .track import audit_track, build_track


def exercise(doc, info, private, out, tmp):
    scan = read(private / "transport.json")
    require(scan["transport_only"] and scan["seal"] == doc["seal"] and scan["plan_hash"] == digest(info)
            and scan["geometry"] == doc["geometry_hash"] and scan["layers"] == info["exposure_count"]
            and scan["frame_count"] == info["frame_count"], "Missing or stale programme scan")
    require([(r["id"], r["count"]) for r in scan["segments"] if r["receipt"]] ==
            [(s["id"], len(s["pts"])) for s in info["segments"]], "Failed transport coverage")
    require(not tmp.exists() or not any(tmp.iterdir()), "Close review packets before smoke test")
    sample = packet(doc, tmp, "blind", info["segments"][0], discard=True)
    require(sample["pts"] == info["segments"][0]["pts"] and not sample["missing_pts"], "Short blind packet")
    items = union(doc, [])
    outside = [e for e in doc["stream"]["events"] if not e["in_registered_step_sequence"]]
    probes = {}
    if outside:
        probes["slow_outside"] = min(outside, key=lambda e: e["speed_kmh"])["source_pts"]
    for category, predicate in (
        ("two_foot_outside", lambda a: a["identity"] == "two_foot_turn" and not a["in_registered_step_sequence"]),
        ("transfer", lambda a: a["identity"] in ("choctaw", "mohawk")),
        ("rotation", lambda a: "parent_pts" in a),
    ):
        row = next((a for a in doc["stream"]["actions"] if predicate(a)), None)
        if row:
            probes[category] = row.get("parent_pts", row["source_pts"])
    checked = {}
    for category, p in probes.items():
        spec = detail_spec(items[p])
        record = packet(doc, tmp, "detail", spec, discard=True)
        expected = [f[0] for f in doc["frames"] if spec["start_pts"] <= f[0] < spec["end_pts"]]
        require(record["pts"] == expected and p in expected and not record["missing_pts"], "Short detail packet")
        checked[category] = dict(id=p, frames=len(expected), pages=len(record["pages"]),
                                 fallback=len(record["fallback_full_image_pts"]))
    require(not tmp.exists(), "Review media remains")
    actions, gate = merge(doc, items, simulated(doc, items), None, simulation=True)
    stats = recompute(doc, actions)
    require(len(stats["neighbors"]) == max(0, len(actions)-1), "Missing neighbor")
    for before, after in zip(doc["stream"]["actions"], actions, strict=True):
        require(all(before[k] == after[k] for k in ("source_pts", "is_difficult_candidate",
                                                   "in_registered_step_sequence")), "No-op changed strict layer")
    track = build_track(doc, doc["stream"]["actions"])
    checks = audit_track(doc, actions, track)
    result = dict(simulation_only=True, seal=doc["seal"], transport=dict(
        segments=len(scan["segments"]), frames=scan["frame_count"], exposures=scan["layers"],
        peak_packet_bytes=scan["peak_packet_bytes"], cuts=scan["cuts"], missing=0,
        full_frame_fallback=sum(not f[3] for f in doc["frames"])),
        detail=checked, mock_gate=gate, neighbors=len(stats["neighbors"]),
        strict=[s["candidate_count"] for s in stats["sequences"]], combinations=len(stats["combinations"]),
        subtitles=checks, track_hash=digest(track), remaining_packets=0)
    write(out / "subtitles.json", track)
    write(out / "smoke.json", result)
    return result
