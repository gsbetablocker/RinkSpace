"""Task-local CLI for streamed footwork review and subtitle export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from rinkspace.storage import configured_data_root
from . import media
from .source import digest, load, read, require, seal, write


def execute(args):
    home = Path(configured_data_root(Path.cwd())).resolve().parent
    require((home / "start.json").is_file() and home.parent.name == "tasks", "Run inside a task workspace")
    key = args.case
    require(re.fullmatch(r"[a-z][a-z0-9]{1,11}", key), "Use an anonymous alphanumeric case ID")
    private, out, tmp = (home / folder / "a1" / key for folder in ("data", "out", "tmp"))
    cmd = args.command
    if cmd == "clean":
        name = f"{args.kind}-{args.id}" if args.id is not None else None
        media.clean(tmp, name)
        return dict(cleaned=name or key)
    if cmd == "seal":
        doc = seal(args.inputs, args.predictions, args.slug, private)
    else:
        doc = load(private)
    if cmd in ("refresh-track", "verify") and args.inputs:
        # Relocate only byte-identical inputs. The original paths remain
        # part of the sealed digest, including in legacy task workspaces.
        case = doc["case"]
        local = next(c for c in read(args.inputs)["cases"] if c["slug"] == case["slug"])
        require(dict(local, paths=case["paths"]) == case and
                local["paths"].keys() == case["paths"].keys(), "Review manifest differs from seal")
        doc = dict(doc, case=local)
    info = media.plan(doc)
    if cmd in ("seal", "plan"):
        write(out / "blind_plan.json", info)
        return dict(plan=str(out / "blind_plan.json"), segments=len(info["segments"]), frames=info["frame_count"])
    if cmd == "audit-seal":
        from .source import audit_seal
        return audit_seal(doc, info, out, args.predictions)
    if cmd == "scan":
        result = media.scan(doc, tmp, private / "transport.json")
        return dict(frames=result["frame_count"], segments=len(result["segments"]), peak=result["peak_packet_bytes"])
    if cmd == "blind":
        require(1 <= args.id <= len(info["segments"]), "Segment number outside plan")
        spec = info["segments"][args.id - 1]
        return issue(doc, tmp, private, "blind", spec)
    return review(args, doc, info, private, out, tmp)


def issue(doc, tmp, private, kind, spec, *, full_sheet=False):
    result = media.packet(doc, tmp, kind, spec, full_sheet=full_sheet)
    path = tmp / f"{kind}-{spec['id']}"
    proof = dict(seal=doc["seal"], spec=digest(spec), receipt=result["receipt"], count=result["count"])
    name = path.name
    if kind == "detail":
        name = f"packet-{spec['id']}-{digest(result['receipt'])}"
        proof.update(sheet_frames=len(result["sheet_pts"]), full_sheet=full_sheet)
    target = private / "receipts" / (name + ".json")
    if not target.exists():
        write(target, proof)
    else:
        require(read(target) == proof, "A different receipt is already on file")
    return dict(packet=str(path), id=spec["id"], count=result["count"], pages=len(result["pages"]),
                receipt=result["receipt"])


def seen(args, doc, info, private, out):
    """Record the reviewer's explicit full-segment attestation, never a scan."""
    from .decisions import check_receipt
    require(1 <= args.id <= len(info["segments"]), "Unknown segment")
    spec = info["segments"][args.id - 1]
    check_receipt(private, doc["seal"], "blind", spec, args.receipt)
    path = out / "observations.json"
    observed = read(path) if path.exists() else dict(plan_hash=digest(info), segments=[])
    require(observed["plan_hash"] == digest(info) and args.visible.strip(), "Missing observation or wrong plan")
    require(len(observed["segments"]) < len(info["segments"]), "Completed blind records are read-only")
    findings = read(args.findings) if args.findings else []
    require(isinstance(findings, list), "Findings must be an array")
    from .decisions import check_finding
    pts = {f[0] for f in doc["frames"]}
    for row in findings:
        check_finding(row, pts)
        require(row["source_pts"] in spec["pts"], "Finding belongs to another packet")
    observed["segments"] = [s for s in observed["segments"] if s["id"] != args.id]
    observed["segments"].append(dict(id=args.id, receipt=args.receipt, visible=args.visible,
                                     seen_pts=spec["pts"], missing_pts=[], findings=findings))
    write(path, observed)
    return dict(segments=len(observed["segments"]), total=len(info["segments"]))


def review(args, doc, info, private, out, tmp):
    from .decisions import blind_coverage, detail_spec, merge, schema, union
    from .track import audit_track, build_track
    cmd = args.command
    if cmd == "seen":
        return seen(args, doc, info, private, out)
    if cmd == "schema":
        path = out.parent / "decision.schema.json"
        write(path, schema())
        return dict(schema=str(path))
    if cmd == "track":
        actions = doc["stream"]["actions"]
        track = build_track(doc, actions)
        checks = audit_track(doc, actions, track)
        write(out / "subtitles.json", track)
        return checks
    if cmd == "smoke":
        from .smoke import exercise
        return exercise(doc, info, private, out, tmp)
    from . import queue
    from .source import file_hash

    if cmd == "detail" and args.probe and not (out / "queue.json").exists():
        # A preflight never issues a visual receipt.
        spec = detail_spec(union(doc, [])[args.id])
        sample = media.packet(doc, tmp, "detail", spec, full_sheet=True)
        return dict(packet=str(tmp / f"detail-{args.id}"), count=sample["count"], probe=True)
    signed = out / "observations.json"
    if args.observations and signed.exists():
        require(file_hash(args.observations) == file_hash(signed), "Different signed observation file")
    observed = read(args.observations or signed)
    count = blind_coverage(doc, info, observed, private)
    findings = [f for r in observed["segments"] for f in r.get("findings", [])] + observed.get("findings", [])
    items = union(doc, findings)
    if cmd == "migrate-decisions":
        locked = queue.migrate(doc, items, private, args.sources)
    else:
        locked = queue.read_locked(doc, items, private)
    plan = queue.schedule(doc, items, observed, locked)
    if cmd in ("union", "migrate-decisions"):
        return queue.publish(doc, out, items, observed, plan, locked)
    require(read(out / "queue.json") == plan and read(out / "union.json") == {str(p): v for p, v in items.items()}
            and read(out / "auto_cleared.json") == plan["auto_cleared"], "Stale or changed review ledger")
    if cmd == "shard":
        return queue.shard(out, items, plan, args.count)
    if cmd == "detail":
        packet = next((r for r in plan["packets"] if args.id in r["ids"]), None)
        require(packet is not None, "No pending packet for this anchor")
        spec = queue.packet_spec(packet)
        if args.probe:
            sample = media.packet(doc, tmp, "detail", spec, full_sheet=args.full_sheet)
            return dict(packet=str(tmp / f"detail-{spec['id']}"), id=spec["id"], count=sample["count"],
                        pages=len(sample["pages"]), probe=True)
        return issue(doc, tmp, private, "detail", spec, full_sheet=args.full_sheet)
    if cmd == "merge-decisions":
        merged = queue.combine(doc, items, plan, locked, private, args.parts)
        dest = out / "merged" / "decisions.json"
        write(dest, merged)
        return dict(decisions=str(dest), votes=len(merged["decisions"]), **plan["counts"])
    votes = read(args.decisions)
    actions, gate = merge(doc, items, votes, private, plan=plan, locked=locked)
    from .statistics import recompute
    stats = recompute(doc, actions)
    track = build_track(doc, actions)
    gate.update(blind_frames=count, migrated_votes=len(locked), packets=len(plan["packets"]),
                subtitles=audit_track(doc, actions, track))
    result = dict(review=votes, observations_hash=digest(observed), auto_cleared=plan["auto_cleared"],
                  actions=actions, **stats,
                  gate=gate, track_hash=digest(track))
    if cmd in ("verify", "refresh-track"):
        candidate = read(out / "candidate.json")
        published = read(out / "candidate.track.json")
        expected = track
        if candidate["track_hash"] != result["track_hash"]:
            # Frozen v1 decisions sign the unlayered projection. Reproduce
            # that exact digest as well as every field of the stored track.
            legacy = build_track(doc, actions, version=1)
            result["track_hash"] = digest(legacy)
            if published.get("version") == 1:
                expected = legacy
        require(candidate == result and digest(published) == digest(expected),
                "Published candidate or track has changed")
        if cmd == "refresh-track" and expected is not track:
            write(out / "candidate.track.json", track)
    else:
        write(out / "candidate.track.json", track)
        write(out / "candidate.json", result)
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("seal")
    init.add_argument("--inputs", type=Path, required=True)
    init.add_argument("--slug", required=True)
    init.add_argument("--predictions", type=Path, required=True)
    for cmd in ("plan", "scan", "schema", "track"):
        commands.add_parser(cmd)
    audit = commands.add_parser("audit-seal", help="Check private binding and anonymous PTS plan before review")
    audit.add_argument("--predictions", type=Path, required=True)
    commands.add_parser("blind").add_argument("id", type=int)
    seen_cmd = commands.add_parser("seen", help="Attest all exposures were viewed, replacing this segment's record")
    seen_cmd.add_argument("id", type=int)
    seen_cmd.add_argument("--receipt", required=True)
    seen_cmd.add_argument("--visible", required=True)
    seen_cmd.add_argument("--complete", action="store_true", required=True)
    seen_cmd.add_argument("--findings", type=Path)
    for name in ("union", "detail", "migrate-decisions", "shard", "merge-decisions", "apply",
                 "refresh-track", "verify"):
        sub = commands.add_parser(name)
        sub.add_argument("--observations", type=Path)
        if name == "union":
            sub.add_argument("--also", nargs="*", default=[])
        if name == "detail":
            sub.add_argument("id", type=int)
            sub.add_argument("--probe", action="store_true", help="Preflight only, no review credit")
            sub.add_argument("--full-sheet", action="store_true", help="All context exposures on contact sheets")
        if name == "migrate-decisions":
            sub.add_argument("--from", dest="sources", action="append", type=Path, required=True)
        if name == "shard":
            sub.add_argument("--count", type=int, required=True)
        if name == "merge-decisions":
            sub.add_argument("parts", type=Path, nargs="+")
        if name in ("refresh-track", "verify"):
            sub.add_argument("--inputs", type=Path, help="Relocate sealed inputs by identical digests")
        if name in ("apply", "refresh-track", "verify"):
            sub.add_argument("--decisions", type=Path, required=True)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--also", nargs="*", default=[])
    cleaner = commands.add_parser("clean")
    cleaner.add_argument("--kind", choices=("blind", "detail"), default="blind")
    cleaner.add_argument("--id", type=int)
    args = parser.parse_args()
    if args.command == "union" and args.also and args.observations:
        parser.error("Multiple cases must use their own signed observations")
    try:
        for key in (args.case, *getattr(args, "also", [])):
            args.case = key
            print(json.dumps(execute(args), ensure_ascii=False), flush=True)
    except (ValueError, OSError, KeyError, TypeError, StopIteration) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
