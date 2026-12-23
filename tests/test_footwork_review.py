"""Blind and adjudicated paths never require a persistent media cache or a GUI."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.footwork_review import decisions as d, media, queue
from rinkspace.footwork_review.__main__ import review, seen
from rinkspace.footwork_review.source import digest, read, write
from rinkspace.footwork_review.track import audit_track, build_track, overlaps
from rinkspace.viewer3d.footwork_overlay import FootworkOverlay


def action(p, lo, hi, identity="three_turn"):
    return dict(source_pts=p, identity=identity, start_pts=lo, end_pts=hi, foot="L", direction="CCW",
                execution=dict(grade="clear", reasons=[]))


def observation(foot="L", direction="CCW", entry="LFO", exit_="LBI"):
    return dict(foot=foot, direction=direction, entry_edge=entry, exit_edge=exit_)


def doc():
    seq = [[p, "a" if p < 120 else "b", 1, [400, 150, 600, 490], [410, 450, 590, 512], 500]
           for p in range(0, 801, 10)]
    seq[12][2] = 2
    stream = dict(actions=[action(110, 100, 150), action(200, 190, 220)],
                  events=[], context_candidates=[], hops_and_leaps=[],
                  rejected_candidates=[dict(source_pts=400, family="transfer", span_pts=[380, 420])])
    return dict(seal="frozen", source_hash="original", time_base=[1, 100], size=[960, 540],
                case=dict(sha256=dict(motion="fit", camera="view")), frames=seq, previous=[], legacy=[], stream=stream)


def finding():
    return dict(source_pts=590, start_pts=580, end_pts=610, key_pts=[600], transfer=True,
                visible="The weight moved to the other leg", inferred="Exit edge hidden")


def receipt(base, spec, kind="blind"):
    token = digest([kind, spec])
    suffix = "-" + digest(token) if kind == "packet" else ""
    fields = dict(seal="frozen", spec=digest(spec), receipt=token, count=len(spec.get("pts", [0])))
    if kind == "packet":
        ticks = [f[0] for f in doc()["frames"]]
        frames, core = media.selection(ticks, doc()["time_base"], spec)
        fields.update(count=len(frames), sheet_frames=len(core))
    write(base / "receipts" / f"{kind}-{spec['id']}{suffix}.json", fields)
    return token


def attest(case, folder):
    info = media.plan(case)
    for spec in info["segments"]:
        f = folder / "findings.json"
        write(f, [finding()] if spec["id"] == 2 else [])
        seen(SimpleNamespace(id=spec["id"], receipt=receipt(folder, spec), visible="Full segment", findings=f),
             case, info, folder, folder)
    return info, read(folder / "observations.json")


def test_blind_cuts_overlap_receipt_and_lost_frames(tmp_path):
    case = doc()
    info, observed = attest(case, tmp_path)
    assert info["frame_count"] == 81 and info["exposure_count"] == 82
    first, second, last = info["segments"]
    assert "identity" not in str(info) and "seal" not in info
    assert len(first["pts"]) == 40 and first["pts"][-10:] == second["pts"][:10]
    assert last["pts"][-1] == 800 and last["end_pts"] == 801
    assert {110, 120} <= set(first["timeline_pts"])
    assert d.blind_coverage(case, info, observed, tmp_path) == 81
    for key, bad in (("receipt", "old"), ("missing_pts", [310]), ("seen_pts", second["pts"][1:]), ("visible", " ")):
        copy = deepcopy(observed)
        copy["segments"][1][key] = bad
        with pytest.raises(ValueError):
            d.blind_coverage(case, info, copy, tmp_path)
    observed["segments"].pop()
    with pytest.raises(ValueError):
        d.blind_coverage(case, info, observed, tmp_path)


def test_detail_padding_and_union_sources():
    case = doc()
    case["stream"]["actions"][0]["parent_pts"] = 110
    case["stream"]["events"].append(dict(source_pts=110, identity_split=dict(boundary_pts=120)))
    case["previous"] = [dict(pts=400, duration=.3, foot="L→R")]
    case["legacy"] = [dict(pts=400, old=None, new=None)]
    items = d.union(case, [finding(), finding()])
    assert list(items) == [110, 200, 400, 590]
    assert items[110]["end_pts"] == 300  # next action's exit + 0.8 s
    assert {120, 220} <= set(items[110]["key_pts"])
    assert items[400]["start_pts"] == 280 and items[400]["end_pts"] == 520
    assert all(items[400][k] for k in ("previous", "legacy", "rejected"))
    assert items[590]["end_pts"] == 710 and len(items[590]["blind"]) == 2
    assert set(d.detail_spec(items[590])) == {"id", "start_pts", "end_pts", "key_pts"}
    with pytest.raises(ValueError):
        d.union(case, [dict(finding(), source_pts=591)])


def test_temporary_packets_and_missing_decoder_frames(tmp_path, monkeypatch):
    folder = tmp_path / "a"
    q = media.prepare(folder, "blind-2")
    (q / "original.mp4").write_bytes(b"test")
    sibling = media.prepare(folder, "detail-3")
    media.clean(folder, "blind-2")
    assert not q.exists() and sibling.exists()
    unknown = folder / "blind-1"
    unknown.mkdir()
    with pytest.raises(ValueError):
        media.clean(folder, unknown.name)
    assert unknown.exists()
    monkeypatch.setattr(media, "iter_video_frames", lambda *a, **kw: iter([(0, None), (20, None)]))
    with pytest.raises(ValueError):
        list(media.frames_for(dict(source="test"), [0, 10, 20]))
    with pytest.raises(ValueError):
        list(media.frames_for(dict(source="test"), [0, 20, 30]))


def test_full_vote_path_rejects_missing_receipt_and_stale_candidate(tmp_path, monkeypatch):
    case = doc()
    args = SimpleNamespace(command="union", observations=None, decisions=tmp_path / "votes.json")
    info, _ = attest(case, tmp_path)
    run = lambda: review(args, case, info, tmp_path, tmp_path, tmp_path / "tmp")
    assert run()["union"] == 4
    packets = read(tmp_path / "queue.json")["packets"]
    script = read(tmp_path / "decisions.template.json")
    for v, packet in zip(script["decisions"], packets):
        spec = queue.packet_spec(packet)
        v.update(operation="keep" if v["original"] else "delete", visible="Looked at foot",
                 counterevidence="No extra entry", receipts=[receipt(tmp_path, spec, "packet")])
    write(args.decisions, script)
    args.command = "apply"
    from rinkspace.footwork_review import statistics
    monkeypatch.setattr(statistics, "recompute", lambda case, actions: dict(neighbors=[], sequences=[]))
    assert run()["resolved"] == 4
    args.command = "verify"
    assert run()["blind_frames"] == 81
    track = read(tmp_path / "candidate.track.json")
    # A signed v1 candidate can be replayed and upgraded without rewriting it.
    saved = read(tmp_path / "candidate.json")
    legacy = build_track(case, saved["actions"], version=1)
    saved["track_hash"] = digest(legacy)
    write(tmp_path / "candidate.json", saved)
    write(tmp_path / "candidate.track.json", legacy)
    assert run()["blind_frames"] == 81
    args.command = "refresh-track"
    assert run()["blind_frames"] == 81
    assert read(tmp_path / "candidate.track.json") == track
    assert read(tmp_path / "candidate.json") == saved
    args.command = "verify"
    assert run()["blind_frames"] == 81
    track["cues"][0]["zh"] = "step_turn_flat"
    write(tmp_path / "candidate.track.json", track)
    with pytest.raises(ValueError, match="changed"):
        run()
    script["decisions"][0]["receipts"] = ["mismatch"]
    write(args.decisions, script)
    with pytest.raises(ValueError, match="receipt"):
        run()


def test_edits_add_rename_split_delete_and_merge():
    case = doc()
    items = d.union(case, [finding()])
    script = d.simulated(case, items)
    run = lambda: d.merge(case, items, script, None, simulation=True)
    a, b, c, f = script["decisions"]
    a["operation"] = "rename"
    a["final"][0]["identity"] = "bracket"
    b.update(operation="split", final=[dict(action(190, 190, 200), observed=observation()),
                                       dict(action(210, 200, 220), observed=observation())])
    f.update(operation="add", final=[dict(action(590, 580, 610), observed=observation())])
    actions, gate = run()
    assert len(actions) == 4 and gate["undecided"] == 0
    assert actions[0]["label_zh"] == "括弧步" and actions[1]["parent_ids"] == actions[2]["parent_ids"]
    a.update(operation="merge", ids=[110, 200], original=a["original"]+b["original"], receipts=["x", "y"])
    script["decisions"].remove(b)
    assert len(run()[0]) == 2
    script["decisions"].append(b)
    with pytest.raises(ValueError, match="parent"):
        run()


@pytest.mark.parametrize("fault", ["unknown", "side", "edge", "turn", "time", "integer", "zero", "collision",
                                   "receipt", "omission", "fake", "parent", "wrong_seal", "evidence", "leg"])
def test_fail_closed(fault):
    case = doc()
    items = d.union(case, [])
    script = d.simulated(case, items)
    vote = script["decisions"][0]
    a = vote["final"][0]
    if fault == "unknown":
        a["identity"] = "step_turn_flat"
    elif fault == "side":
        a["observed"] = observation(foot="R")
    elif fault == "edge":
        a["observed"] = observation(exit_="RBI")
    elif fault == "turn":
        a["observed"] = observation(entry="LFI", exit_="LBO")
    elif fault == "time":
        a["end_pts"] = 149
    elif fault == "integer":
        a["source_pts"] = 110.0
    elif fault == "zero":
        a["end_pts"] = a["start_pts"]
    elif fault == "collision":
        a["end_pts"] = 200
    elif fault == "receipt":
        vote["receipts"] = []
    elif fault == "omission":
        script["decisions"].pop()
    elif fault == "parent":
        vote["original"] = []
    elif fault == "wrong_seal":
        script["seal"] = "old"
    elif fault == "evidence":
        a["execution"] = dict(grade="limited", reasons=[])
    elif fault == "leg":
        a["foot"] = "both"
    with pytest.raises(ValueError):
        d.merge(case, items, script, None, simulation=fault != "fake")


def test_straight_hop_dash_direction_only_allowed_in_original():
    hop = dict(action(10, 0, 20, "hop_step"), direction="—")
    script = d.simulated(doc(), {10: {"actions": [hop]}})
    script.update(version=2, queue_hash="test")
    final = script["decisions"][0]["final"][0]
    final["direction"] = "unknown"
    spec = d.schema()
    d.validate(script, spec)
    for row in (final, final["observed"]):
        row["direction"] = "—"
        with pytest.raises(ValueError, match="Unknown decision value"):
            d.validate(script, spec)
        row["direction"] = "unknown"


def test_choctaw_must_change_foot_direction_and_edge():
    row = dict(action(10, 0, 20, "choctaw"), foot="L→R", observed=observation("L→R", exit_="RBI"))
    ticks = {0, 10, 20}
    d.check_action(row, ticks, 21)
    for bad in ("RFI", "RBO", "LBI"):
        with pytest.raises(ValueError):
            d.check_action(dict(row, observed=observation("L→R", exit_=bad)), ticks, 21)


def test_subtitle_half_open_cut_hide_clear_and_side():
    case = doc()
    actions = case["stream"]["actions"]
    frames = case["frames"]
    frames[12][3] = [50, 10, 230, 490]
    frames[12][-1] = 120
    frames[13][3:6] = [None, None, None]
    track = build_track(case, actions)
    samples = {r["pts"]: r for r in track["rows"]}
    assert 90 not in samples and 100 in samples and 140 in samples and 150 not in samples
    assert samples[120]["reset"] and samples[120]["side"] == "right"
    assert 130 not in samples and samples[140]["reset"]
    assert all(not overlaps(r["rect"], frames[p//10][4]) for p, r in samples.items())
    assert audit_track(case, actions, track)["hidden"] == 1
    for k, bad in (("zh", "step_turn_flat"), ("en", "unclassified_turn"), ("end_pts", 160)):
        changed = deepcopy(track)
        changed["cues"][0][k] = bad
        with pytest.raises(ValueError):
            audit_track(case, actions, changed)
    frames[10][3] = None
    with pytest.raises(ValueError, match="boundary"):
        audit_track(case, actions, build_track(case, actions))


def test_viewer_controls_seek_end_and_wrong_binding():
    case = doc()
    actions = case["stream"]["actions"]
    track = build_track(case, actions)
    variant = dict(parameter_sha256="fit")
    catalog = SimpleNamespace(time_base=(1, 100), pts=np.arange(0, 820, 10), config={}, source_video="src")
    overlay = FootworkOverlay(track, catalog, variant)
    output = []
    ui = SimpleNamespace(calc_text_size=lambda text: (len(text)*9, 18), get_color_u32_rgba=lambda *args: 0,
                         same_line=lambda: None, checkbox=lambda label, v: (True, True))
    draw = SimpleNamespace(add_text=lambda x, y, color, text: output.append(text), add_rect_filled=lambda *a: None)
    def play(pts, selected=variant):
        overlay.draw(ui, draw, pts, selected, (960, 540), 0, 0, .6)
    for p in [90, 100, 140, 150, 810, 130]:
        play(p)
    overlay.controls(ui)
    play(100)
    play(100, {})
    overlay.enabled = False
    play(100)
    assert output == ["转三", "转三", "转三", "Three-turn"]
    for k, v in (("time_base", [1, 30]), ("parameter_sha256", "other")):
        with pytest.raises(ValueError):
            FootworkOverlay(dict(track, **{k: v}), catalog, variant)
    track["rows"][0]["pts"] = 150
    with pytest.raises(ValueError):
        FootworkOverlay(track, catalog, variant)
    track["cues"][0]["zh"] = "unclassified_turn"
    with pytest.raises(ValueError, match="label"):
        FootworkOverlay(track, catalog, variant)


def test_reunite_previously_split_siblings_with_one_parent_receipt():
    case = doc()
    a, b = case["stream"]["actions"]
    a["parent_pts"] = b["parent_pts"] = 160
    items = d.union(case, [])
    script = d.simulated(case, items)
    vote = script["decisions"][0]
    assert len(vote["original"]) == 2 and vote["ids"] == [160]
    vote.update(operation="merge", final=[dict(action(160, 100, 220), observed=observation())])
    actions, gate = d.merge(case, items, script, None, simulation=True)
    assert gate["resolved"] == 2 and len(actions) == 1 and actions[0]["parent_ids"] == [160]


def test_one_exposure_and_adjacent_cues_are_not_extended():
    case = doc()
    actions = [action(100, 100, 110), action(110, 110, 120, "loop"), action(800, 800, 801)]
    track = build_track(case, actions)
    assert [(r["pts"], r["cue"]) for r in track["rows"]] == [(100, 0), (110, 1), (800, 2)]
    assert audit_track(case, actions, track)["overrun"] == 0


def registration(case, tmp_path):
    from rinkspace.footwork_review.source import file_hash
    path = tmp_path / "annotation.json"
    write(path, dict(time_base=case["time_base"], step_sequences=[dict(pts_range=[180, 250])],
                     flights=[dict(takeoff_pts=[305, 310], landing_pts=[345, 350])],
                     rotations=[dict(kind="spin", range=[7.25, 7.7])]))
    case["case"]["paths"] = dict(annotation=str(path))
    case["case"]["sha256"]["annotation"] = file_hash(path)
    return queue.registered_ranges(case)


def test_distinct_nominations_survive_blind_bridge_and_no_padding_overlap():
    case = doc()
    case["previous"] = [dict(pts=140, duration=.30, foot="L")]
    case["stream"]["rejected_candidates"].extend([
        dict(source_pts=100, family="transfer", reason="near_one_foot_turn"),
        dict(source_pts=170, family="transfer", reason="missing_arc")])
    f = dict(finding(), source_pts=120, start_pts=90, end_pts=160, key_pts=[100, 130])
    items = d.union(case, [f])
    plan = queue.schedule(case, items, {})
    packets = {p["id"]: p for p in plan["packets"]}
    assert set(packets[110]["ids"]) == {100, 110, 120}
    assert packets[140]["ids"] == [140] and packets[170]["ids"] == [170]
    assert {100, 110, 120, 130} <= set(packets[110]["key_pts"])
    assert packets[110]["transfer"] and packets[110]["end_pts"] >= 260
    assert plan["counts"]["pending_ids"] == len(items)
    assert not plan["auto_cleared"]


def test_radius_is_inclusive_but_never_transitive():
    def row(p):
        return dict(actions=[1] if p == 100 else [], sources=[], previous=[], legacy=[], blind=[1])
    rows = {p: row(p) for p in (100, 135, 136, 175)}
    bounds = {p: ((50, 190), [p]) for p in rows}
    from fractions import Fraction
    assert queue.clusters(rows, bounds, Fraction(1, 100)) == {100: [100, 135], 136: [136], 175: [175]}


@pytest.mark.parametrize("reason", ["partial_rotation", "missing_arc", "support_unseen", "ambiguous",
                                     "support_unclear", "near_one_foot_turn", "weak_rotation"])
def test_double_clearance_requires_every_source_to_be_eligible(tmp_path, reason):
    from fractions import Fraction
    windows = registration(doc(), tmp_path)
    row = dict(id=400, actions=[], sources=[], previous=[], legacy=[], blind=[],
               rejected=[dict(reason="no_travel_reversal", family="transfer", source_pts=400)])

    def clear(record, blind=()):
        return queue.clearance(record, windows, blind, Fraction(1, 100))

    assert clear(row)["rejected"] == row["rejected"]
    assert clear(row, [(450, 550)]) is None  # exactly +0.50, even if the apex is farther away
    assert clear(row, [(200, 351)]) is None
    assert clear(row, [(200, 350)])  # blind observation is half-open
    assert clear(dict(row, id=250)) is None
    assert clear(dict(row, rejected=row["rejected"] + [dict(reason=reason, family="turn")])) is None
    for origin in ("actions", "previous", "legacy", "blind", "sources"):
        assert clear(dict(row, **{origin: [{}]})) is None
    for why, anchor in (("jump", 310), ("spin", 770), ("air", 330), ("off_ice", 740)):
        item = dict(row, id=anchor, rejected=[dict(reason=why, family="turn")])
        assert clear(item)
        assert clear(dict(item, id=400)) is None
    assert clear(dict(row, id=310, rejected=[dict(reason="spin", family="turn")])) is None
    assert queue.clearance(row, None, [], Fraction(1, 100)) is None


def test_native_core_is_inclusive_and_dense_rotation_is_complete():
    pts = list(range(101))
    event = dict(id=30, start_pts=0, end_pts=101, key_pts=[30, 90], rotation=False)
    window, selected = media.selection(pts, [1, 100], event)
    assert window == pts and selected == pts[6:55]+pts[66:]
    dense = dict(event, rotation=True, motion_pts=[20, 91])
    assert media.selection(pts, [1, 100], dense)[1] == pts[6:]
    assert media.selection(pts, [1, 100], dense, full_sheet=True)[1] == pts
    # Uneven PTS: measured in source time, never by rounded frame count.
    clocks = [0, 33, 67, 100, 200, 240, 300, 333, 340, 341, 400]
    short = dict(event, id=100, key_pts=[100], end_pts=401)
    assert media.selection(clocks, [1, 1000], short)[1] == clocks[:-2]


def test_dual_video_and_sheet_membership_without_media_residue(tmp_path, monkeypatch):
    case = doc()
    monkeypatch.setattr(media, "frames_for", lambda doc, ticks: (
        (p, np.full((540, 960, 3), p % 250, dtype=np.uint8)) for p in ticks))
    event = dict(id=110, start_pts=10, end_pts=300, key_pts=[110], rotation=False)
    result = media.packet(case, tmp_path / "media", "detail", event, discard=True)
    assert [v["pts_multiplier"] for v in result["videos"]] == [1, 2]
    assert all(v["frames"] == 29 for v in result["videos"])
    assert result["sheet_pts"] == [90, 100, 110, 120, 130]
    assert not (tmp_path / "media").exists()


def approved(case, items, tmp_path, ids):
    selected = {i: items[i] for i in ids}
    script = d.template(case, selected)
    script["union_hash"] = digest(items)
    for vote in script["decisions"]:
        spec = d.detail_spec(items[vote["ids"][0]])
        vote.update(visible="Both edges visible", counterevidence="No transfer", operation="keep",
                    receipts=[receipt(tmp_path, spec, "detail")])
    return script


def test_migration_is_lossless_incremental_and_conflict_safe(tmp_path):
    case = doc()
    items = d.union(case, [finding()])
    batch = tmp_path / "old"
    v1, v2 = (approved(case, items, tmp_path, [i]) for i in (110, 200))
    write(batch / "output_01.json", dict(batch_index=1, decisions=v1["decisions"]))
    write(tmp_path / "second.json", v2)
    source = (batch / "output_01.json").read_bytes()
    assert queue.migrate(case, items, tmp_path, [batch]) == v1["decisions"]
    locked = queue.migrate(case, items, tmp_path, [batch, tmp_path / "second.json"])
    assert locked == v1["decisions"] + v2["decisions"]
    assert queue.read_locked(case, items, tmp_path) == locked
    assert source == (batch / "output_01.json").read_bytes()
    prior = (tmp_path / "imported.json").read_bytes()
    v2["decisions"][0]["visible"] = "different"
    write(tmp_path / "different.json", v2["decisions"])
    with pytest.raises(ValueError, match="Conflicting"):
        queue.migrate(case, items, tmp_path, [tmp_path / "different.json"])
    assert prior == (tmp_path / "imported.json").read_bytes()
    plan = queue.schedule(case, items, {}, locked)
    assert not {110, 200}.intersection(i for p in plan["packets"] for i in p["ids"])
    assert queue.form(items, plan, locked)["decisions"][:2] == locked


def test_shard_combine_with_auto_import_and_one_receipt_per_packet(tmp_path, monkeypatch):
    case = doc()
    registration(case, tmp_path)
    case["stream"]["rejected_candidates"] = [
        dict(source_pts=400, family="transfer", reason="no_travel_reversal"),
        dict(source_pts=120, family="transfer", reason="near_one_foot_turn")]
    info, seen_data = attest(case, tmp_path)
    items = d.union(case, [finding()])
    old = approved(case, items, tmp_path, [200])
    write(tmp_path / "old.json", old)
    args = SimpleNamespace(command="migrate-decisions", observations=None, sources=[tmp_path / "old.json"])
    run = lambda: review(args, case, info, tmp_path, tmp_path, tmp_path / "tmp")
    assert run()["remaining"]["auto_cleared"] == 1
    plan = read(tmp_path / "queue.json")
    assert [r["ids"] for r in plan["packets"]] == [[110, 120], [590]]
    assert plan["auto_cleared"][0]["id"] == 400
    args.command = "shard"
    args.count = 2
    parts = run()
    assert parts["parts"][0]["anchor_pts"][1] < parts["parts"][1]["anchor_pts"][0]
    from pathlib import Path
    folder = Path(parts["folder"])
    answers = []
    for n, packet in enumerate(plan["packets"], 1):
        part = read(folder / f"part-{n}.template.json")
        vote, = part["decisions"]
        token = receipt(tmp_path, queue.packet_spec(packet), "packet")
        vote.update(operation="keep" if n == 1 else "delete", receipts=[token],
                    visible="Reviewed the critical instants", counterevidence="No extra rotation")
        path = folder / f"answer-{n}.json"
        write(path, part)
        answers.append(path)
    args.command = "merge-decisions"
    for bad in (answers[:1], [answers[0], answers[0]]):
        args.parts = bad
        with pytest.raises(ValueError, match="shard"):
            run()
    args.parts = answers[::-1]
    args.decisions = Path(run()["decisions"])
    assert read(args.decisions)["decisions"][0] == old["decisions"][0]
    from rinkspace.footwork_review import statistics
    monkeypatch.setattr(statistics, "recompute", lambda case, actions: dict(neighbors=[], sequences=[]))
    args.command = "apply"
    gate = run()
    assert gate["adjudicated"] == 4 and gate["auto_cleared"] == 1 and gate["resolved"] == 5
    args.command = "verify"
    assert run() == gate
    script = read(args.decisions)
    for kind in ("ids", "carried", "queue", "receipt"):
        altered = deepcopy(script)
        if kind == "ids":
            altered["decisions"][1]["ids"].pop()
        if kind == "carried":
            altered["decisions"][0]["inferred"] = "Overwritten"
        if kind == "queue":
            altered["queue_hash"] = "foreign"
        if kind == "receipt":
            altered["decisions"][1]["receipts"] = ["changed"]
        write(args.decisions, altered)
        with pytest.raises(ValueError):
            run()
    write(args.decisions, script)
    write(tmp_path / "auto_cleared.json", [])
    with pytest.raises(ValueError, match="ledger"):
        run()
    assert read(tmp_path / "observations.json") == seen_data


@pytest.mark.parametrize("name,zh,en,foot", [
    ("hydroblade", "Hydroblade", "Hydroblade", "R"),
    ("ina_bauer", "鲍步", "Ina Bauer", "both"),
    ("spread_eagle", "大一字", "Spread eagle", "both"),
    ("spiral", "燕式滑行", "Spiral", "L"),
    ("lunge", "弓步滑行", "Lunge", "both"),
    ("illusion", "Illusion", "Illusion", "L"),
    ("cantilever", "Cantilever", "Cantilever", "both"),
    ("shoot_the_duck", "Shoot-the-duck", "Shoot-the-duck", "R"),
])
def test_field_move_support_orientation_and_public_labels(name, zh, en, foot):
    from rinkspace.analytics.footwork_terms import (
        BASIC_STEPS, FIELD_MOVES, GLIDE_FIELD_MOVES, HOPS, NAMES, TECHNICAL, subtitle_layer,
    )
    from rinkspace.programme_report_html import _public_footwork

    assert len(FIELD_MOVES) == 8
    assert NAMES[name] == FIELD_MOVES[name] == (zh, en)
    assert name not in BASIC_STEPS | HOPS.keys() | TECHNICAL.keys()
    assert GLIDE_FIELD_MOVES == FIELD_MOVES.keys() - {"illusion"}
    assert subtitle_layer(name) == "main"
    edge = "" if foot == "both" else foot + "BI"
    spec = d.schema()["properties"]["decisions"]["items"]["properties"]["final"]["items"]
    for direction in ("CW", "CCW", "unknown"):
        row = dict(action(110, 100, 150, name), foot=foot, direction=direction,
                   observed=observation(foot, direction, edge, edge))
        if direction == "unknown" and name == "illusion":
            row.update(execution=dict(grade="limited", reasons=["body_unclear"]))
            with pytest.raises(ValueError):
                d.validate(row, spec)
            with pytest.raises(ValueError):
                d.check_action(row, {100, 110, 150}, 151)
            continue
        d.validate(row, spec)
        d.check_action(row, {100, 110, 150}, 151)
        bad = "L" if foot == "both" else "both"
        wrong = dict(row, foot=bad, observed=observation(bad, direction, "", ""))
        with pytest.raises(ValueError):
            d.validate(wrong, spec)
        with pytest.raises(ValueError):
            d.check_action(wrong, {100, 110, 150}, 151)
        wrong = dict(row, observed=observation(foot, direction, "RFI" if foot == "L" else "LFI", ""))
        with pytest.raises(ValueError):
            d.check_action(wrong, {100, 110, 150}, 151)
    case = doc()
    if name == "illusion":
        row.update(direction="CCW", observed=observation(foot, "CCW", edge, edge),
                   execution=dict(grade="clear", reasons=[]))
    report = _public_footwork(dict(actions=[row]))["rows"][0]
    assert report["name"] == (zh, en) and not any(report[k] for k in ("technical", "difficult", "hop"))
    track = build_track(case, [row])
    assert track["cues"][0]["layer"] == "main"
    assert audit_track(case, [row], track)["hidden"] == 0
    catalog = SimpleNamespace(time_base=(1, 100), pts=np.arange(0, 810, 10), config={}, source_video="src")
    variant = dict(parameter_sha256="fit")
    ui = SimpleNamespace(calc_text_size=lambda text: (32, 18), get_color_u32_rgba=lambda *a: 0)
    draw = SimpleNamespace(add_text=lambda *a: None, add_rect_filled=lambda *a: None)
    for language, text in (("zh", zh), ("en", en)):
        player = FootworkOverlay(track, catalog, variant, language)
        assert player.all_count == player.default_count == 1
        for player.show_basic in (False, True):
            assert player.draw(ui, draw, 110, variant, (960, 540), 0, 0, .6) == text


def test_visual_eight_case_scopes_and_totals():
    from scripts.evaluate_footwork import (
        FINAL_CASES, WINDOW, field_changes, sequence_summary, visual_score, visual_totals,
    )

    assert FINAL_CASES == tuple("p0" + str(i) for i in range(1, 9))

    def sample(p, kind, inside=True):
        return dict(action(p, p-1, p+1, kind), parent_ids=[p], operation="add",
                    is_difficult_candidate=False, **{WINDOW: inside})

    truth = [sample(10, "rocker"), sample(20, "two_foot_turn"), sample(30, "spiral"),
             sample(40, "three_turn", False), sample(50, "ina_bauer", False)]
    calls = [sample(10, "rocker"), sample(20, "choctaw"), sample(30, "loop"),
             sample(40, "three_turn", False)]
    scores = visual_score(truth, calls, {10, 20, 30, 40}, [1, 100])
    cases = {key: dict(before=scores, after=scores) for key in FINAL_CASES}
    summary = visual_totals(cases)["after"]
    assert summary["all"]["six"] == dict(hits=8, reference=8, calls=24, false_positives=16, recall_pct=100)
    assert summary["inside"]["transfer_errors"] == 8
    assert summary["all"]["eight"]["hits"] == 16
    assert summary["outside"]["eight"]["hits"] == 8
    assert summary["outside"]["six"]["recall_pct"] is None
    candidate = dict(actions=truth, sequences=[], combinations=[])
    assert sequence_summary(candidate)["by_type"] == {"rocker": 1}
    old = dict(review=dict(decisions=[dict(ids=[p], operation="delete", final=[]) for p in (30, 50)]))
    assert [r["identity"] for r in field_changes(old, candidate)] == ["spiral", "ina_bauer"]


def test_visual_sequence_guard_keeps_unrelated_technical_turns():
    from scripts.evaluate_footwork import compare_sequence

    ids = [1309167, 1308867]
    loop = dict(action(ids[0], 1308433, 1309634, "loop"), parent_ids=ids,
                in_registered_step_sequence=True, is_difficult_candidate=False)
    old = dict(actions=[loop], sequences=[], combinations=[],
               review=dict(decisions=[dict(ids=ids, final=[loop], operation="keep")]))
    current = dict(old, actions=[dict(loop, identity="illusion")])
    result = compare_sequence("p04", old, current)
    assert result["before"]["six"] == 1 and result["after"]["six"] == 0
    with pytest.raises(ValueError, match="reclassification"):
        compare_sequence("p01", old, current)
    with pytest.raises(ValueError, match="difficulty"):
        compare_sequence("p04", old, dict(old, actions=[dict(loop, identity="spiral", is_difficult_candidate=True)]))
    with pytest.raises(ValueError, match="drift"):
        compare_sequence("p04", old, dict(current, combinations=[{}]))


def test_nonrotating_observed_push_and_generic_two_to_one_support():
    ticks = {0, 10, 20}
    for foot in ("L→R", "R→L", "both→L", "both→R"):
        row = dict(action(10, 0, 20, "change_foot"), foot=foot, direction="unknown",
                   observed=observation(foot, "unknown", "", ""))
        d.check_action(row, ticks, 21)
        with pytest.raises(ValueError, match="orientation"):
            d.check_action(dict(row, identity="change_foot_turn"), ticks, 21)
        turn = dict(row, identity="change_foot_turn", direction="CW", observed=observation(foot, "CW", "", ""))
        d.check_action(turn, ticks, 21)
        if foot.startswith("both"):
            for name in ("mohawk", "choctaw"):
                with pytest.raises(ValueError, match="foot"):
                    d.check_action(dict(turn, identity=name), ticks, 21)
            with pytest.raises(ValueError, match="support"):
                d.check_action(dict(turn, observed=observation("unknown", "CW", "", "")), ticks, 21)


@pytest.mark.parametrize("version", [1, 2])
def test_basic_steps_opt_in_both_languages_and_legacy_tracks(version):
    from rinkspace.analytics.footwork_terms import BASIC_STEPS, NAMES, subtitle_layer

    assert {k for k in NAMES if subtitle_layer(k) == "basic"} == BASIC_STEPS == {"change_foot", "crossover"}
    case = doc()
    kinds = ["change_foot", "crossover", "change_foot_turn", "quick_transfer", "crossed_turn", "hop_step"]
    actions = [action(p, p, p+10, kind) for kind, p in zip(kinds, range(100, 160, 10))]
    track = build_track(case, actions, version=version)
    assert audit_track(case, actions, track)["actions"] == len(actions)
    assert all(("layer" in c) == (version == 2) for c in track["cues"])
    catalog = SimpleNamespace(time_base=(1, 100), pts=np.arange(0, 810, 10), config={}, source_video="src")
    variant = dict(parameter_sha256="fit")
    player = FootworkOverlay(track, catalog, variant)
    assert not player.show_basic and (player.default_count, player.all_count) == (4, 6)
    titles = []
    ui = SimpleNamespace(calc_text_size=lambda text: (32, 18), get_color_u32_rgba=lambda *a: 0,
                         same_line=lambda: None, checkbox=lambda title, value: (titles.append(title), True))
    draw = SimpleNamespace(add_text=lambda *a: None, add_rect_filled=lambda *a: None)

    def show(tick):
        return player.draw(ui, draw, tick, variant, (960, 540), 0, 0, .6)

    assert [show(t) for t in (90, 100, 110, 120, 130, 140, 150, 160)] == [
        None, None, None, "换足转身", "快速换足", "交叉转身", "小跳", None]
    player.controls(ui)
    assert "Show basic steps" in titles
    assert [show(t) for t in (110, 100, 90)] == ["Crossover", "Change of foot", None]
    player.language = "zh"
    assert show(100) == "换足"

    def click_basic(label, value):
        return (True, False) if label == "显示基础换足/压步" else (False, value)

    ui.checkbox = click_basic
    player.controls(ui)
    assert not player.show_basic
    assert show(100) is None
    track["cues"][0]["layer"] = "main"
    with pytest.raises(ValueError, match="layer"):
        FootworkOverlay(track, catalog, variant)
    with pytest.raises(ValueError):
        audit_track(case, actions, track)


def test_pre_review_seal_audit_never_decodes_or_accepts_disclosure(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from fractions import Fraction
    from rinkspace.footwork_review import source

    case = doc()
    case["case"]["slug"] = "synthetic"
    case["source"] = str(tmp_path / "source")
    (tmp_path / "source").write_bytes(b"source")
    case["source_hash"] = source.file_hash(case["source"])
    predicted = tmp_path / "stream.json"
    write(predicted, {"synthetic": case["stream"]})
    case["predictions_sha256"] = source.file_hash(predicted)
    out = tmp_path / "public"
    plan = media.plan(case)
    write(out / "blind_plan.json", plan)
    packets = [SimpleNamespace(pts=t) for t in range(800, -1, -10)]
    stream = SimpleNamespace(time_base=Fraction(1, 100), width=960, height=540)
    video = SimpleNamespace(streams=SimpleNamespace(video=[stream]), demux=lambda _: iter(packets))
    monkeypatch.setattr(source.av, "open", lambda path: nullcontext(video))

    def run():
        return source.audit_seal(case, plan, out, predicted)

    assert run()["frames"] == 81 and run()["exposures"] == 82
    packets[2].pts = packets[3].pts
    with pytest.raises(ValueError, match="packet"):
        run()
    packets[2].pts = 780
    plan["layers"].append({"private": 1})
    write(out / "blind_plan.json", plan)
    with pytest.raises(ValueError, match="numeric"):
        run()
    plan["layers"].pop()
    write(out / "blind_plan.json", dict(plan, label="private"))
    with pytest.raises(ValueError, match="public"):
        run()
    write(out / "blind_plan.json", plan)
    write(out / "unexpected.json", {})
    with pytest.raises(ValueError, match="public"):
        run()
