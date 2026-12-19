import pytest

from rinkspace.review import ptz_review_sample as sample, ptz_review_desk as desk


def ticket(uid, start=256, **kwargs):
    values = dict(id=uid, programme="prog", source="recording", kind="returned", action="review",
                  alarm_types="print", return_material="print panel/word/part/dx",
                  cues=[dict(peak=start)], frames=50, step=256, tb_num=1, tb_den=12800,
                  start_pts=start, end_pts=start + 49*256)
    return {**values, **kwargs}


def reply(uid, replay=False):
    steps = [("switch", 14), ("start_seek", 70), ("play", 1000), ("decision", 310)]
    if replay:
        steps += [("cue_seek", 51), ("decision", 40), ("replay_seek", 30),
                  ("replay", 1000), ("decision", 70)]
    return dict(id=uid, mode="after", answer="uncertain", complete_view=True,
                replays=int(replay), toggles=2, resumes=0, autoReplays=0,
                segments=[dict(phase=p, ms=t) for p, t in steps], elapsed_ms=sum(t for _, t in steps))


def test_matched_page_only_contains_first_pass():
    pool = {"a": ticket("a"), "b": ticket("b", start=13056)}
    selected = sample.matched([["a", "b"]], pool)
    assert selected == [dict(pool["a"], pair=1)]
    assert sample.matched([["a","b"]], pool, post=True)==[dict(pool["b"],pair=1)]
    assert "pair" not in pool["a"]
    with pytest.raises(ValueError, match="overlapping"):
        sample.matched([["a", "b"], ["b", "a"]], pool)


@pytest.mark.parametrize("change", [dict(start=12800), dict(programme="other"),
                                     dict(alarm_types="rail_offset"), dict(cues=[]),
                                     dict(action="reject"), dict(frames=7)])
def test_rejects_repeated_footage_and_unmatched_controls(change):
    other = ticket("b", **{"start": 13056, **change})
    with pytest.raises(ValueError):
        sample.matched([["a", "b"]], {"a": ticket("a"), "b": other})


def test_partial_and_repeat_exports_keep_true_durations():
    tasks = [ticket("a"), ticket("b", alarm_types="ring_contour")]
    a, b = reply("a", True), reply("b")
    assert sample.by_material(tasks, []) == {}
    stats = sample.by_material(tasks, [a, a])
    assert stats["all"]["visits"] == 1 and "ring_contour" not in stats
    stats = sample.by_material(tasks, [a, a, b])
    assert stats["all"]["answers"] == {"uncertain": 2}
    assert stats["all"]["manual_replays"] == stats["all"]["replayed"] == 1
    assert stats["print"]["times"]["decision"]["sum_ms"] == 420
    assert stats["print"]["times"]["locate"]["sum_ms"] == 81
    assert stats["all"]["times"]["replay"]["median_ms"] == 500
    assert stats["all"]["times"]["total"]["sum_ms"] == a["elapsed_ms"] + b["elapsed_ms"]
    resumed = sample.by_material(tasks, [dict(a, resumes=1, autoReplays=1)])["all"]
    assert resumed["resumed"] == resumed["replayed"] == 1 and resumed["manual_replays"] == 0


@pytest.mark.parametrize("bad", [dict(segments=None), dict(resumes=-1), dict(autoReplays=1),
                                 dict(toggles=True), dict(replays=0, resumes=1, autoReplays=1)])
def test_no_inferred_times_or_bad_counts(bad):
    with pytest.raises(ValueError):
        sample.by_material([ticket("a")], [dict(reply("a"), **bad)])


def test_sample_cannot_measure_reduction_from_one_arm():
    modes = dict(after=[ticket("a")], before=[])
    stats = desk.summarize(modes, [reply("a")])
    assert stats["measured_reduction"] is None and stats["half_human_time"] is None
    with pytest.raises(ValueError):
        desk.summarize(modes, [reply("b")])


def test_paired_costs_use_completed_pairs_and_report_interruptions():
    pool = {k: ticket(k) for k in ("a", "b", "c", "d")}
    pairs = [["a", "b"], ["c", "d"]]
    a = {"a": dict(reply("a", True), resumes=1), "c": reply("c")}
    b = {"b": reply("b")}
    records, report = sample.paired(pairs, pool, a, b)
    assert len(records) == 1 and report["uninterrupted"] is None
    assert report["all_pairs"]["reduction"] > 0 and report["planned"] == 2
    b["d"] = reply("d")
    records, report = sample.paired(pairs, pool, a, b)
    assert report["by_material"]["print"]["pairs"] == 2
    assert report["uninterrupted"]["pairs"] == 1
    assert report["uninterrupted"]["reduction"] == 0


def test_stepping_and_paused_inspection_have_separate_costs():
    event = reply("a")
    event["segments"][2]["ms"] = 900
    event["stepCount"] = 5
    event["segments"][3:3] = [dict(phase="step_seek",ms=28,pts=256*i) for i in range(2,7)] + [
        dict(phase="inspect",ms=420),dict(phase="auto_seek",ms=32)]
    event["elapsed_ms"] = sum(x["ms"] for x in event["segments"])
    stats = sample.by_material([ticket("a")],[event])["all"]
    assert stats["steps"] == 5 and stats["times"]["judgment"]["sum_ms"]==730
    assert stats["times"]["locate"]["sum_ms"]==172
    with pytest.raises(ValueError):
        desk.segments(dict(event,stepCount=6),ticket("a"))
    with pytest.raises(ValueError):
        desk.segments(dict(event,stepCount=0),ticket("a"))
