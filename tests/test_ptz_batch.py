from rinkspace.review.ptz_batch import geometry_screen, group_issues, conflicts_for_review


def test_programme_votes_do_not_count_dense_exposures_as_another_camera():
    row = dict(shot="s", mount="left", programme="A", material="ring", jx=1.0, jy=0.0, dx=9.0, corroborated=1)
    data = [row] * 100 + [dict(row, programme="B")] * 5
    assert geometry_screen(data, 2)[0]["verdict"] == "insufficient"
    data.extend([dict(row, mount="right", jx=0.0, jy=1.0, dx=-5.0)] * 3)
    result = geometry_screen(data, 2)[0]
    assert result["verdict"] == "joint_test_needed"
    assert result["after_px"] < 1.0e-10
    assert geometry_screen(data, 3)[0]["verdict"] == "partial_coverage"
    data.extend([dict(row, programme="B", mount="right", jx=0.0, jy=1.0, dx=5.0)] * 30)
    assert geometry_screen(data, 2)[0]["verdict"] == "conflict"


def test_conflict_and_support_are_not_combined():
    row = dict(
        shot="s",
        mount="m",
        programme="p",
        material="line",
        reason="ring_contour",
        severity=1.2,
        priority=1.1,
        evidence="measured",
        first_pts=768,
        last_pts=1024,
        peak_pts=768,
        peak_px=9,
    )
    rows = [row, dict(row, programme="q"), dict(row, reason="ring_gap", evidence="gap", severity=0)]
    ranked = group_issues(rows, 256)
    assert [r["action"] for r in ranked] == ["shared_pattern", "coverage"]
    assert ranked[0]["visits"] == 2 and ranked[0]["exposures"] == 4
    cases = conflicts_for_review([dict(row, pts=i, dx=-10, band=10) for i in [256, 512, 1024]], 256)
    assert len(cases) == 2


def test_repair_requires_every_original_measurement_at_the_same_source_address():
    from rinkspace.review.ptz_batch import resolved_windows, repair_counts

    times = [31, 39, 47]
    record = dict(level="check", reason="ring_contour", material="r", first_pts=31, last_pts=47, peak_pts=47)
    before = {("ring_contour", "r", t): (-12.0, 8.0) for t in times}
    other = {("ring_contour", "another", t): (1.0, 8.0) for t in times}

    def score(values):
        return resolved_windows([record], before, values, 8)[0]

    assert score(other)["status"] == "lost"
    assert score(before)["status"] == "open"
    fixed = dict.fromkeys(before, (7.0, 8.0))
    assert score(fixed)["status"] == "resolved"
    partial = dict(fixed)
    partial["ring_contour", "r", 47] = (8.0, 8.0)
    assert score(partial)["status"] == "partial"
    result = repair_counts([score(fixed), score(other), score(before), score(partial)])
    assert result["resolved_rate"] == 0.25 and result["lost"] == 1
    interval = dict(record, reason="flow", material="", peak_pts=31, last_pts=39)
    fit = dict(record, reason="row_p95", material="")
    weak = dict(record, level="weak")
    prev = {("flow", "", 31): (1.6, 1.5)}
    rows = resolved_windows([interval, fit, weak], prev, dict.fromkeys(prev, (1.0, 1.5)), 8)
    assert [r["status"] for r in rows] == ["resolved", "unscored"]


def test_compact_print_records_are_compared_in_same_zone_with_no_jump_across_hole():
    from rinkspace.review.ptz_batch import print_evidence
    from rinkspace.review.ptz_visual_check import print_verdict

    word = dict(selected=True, status="ok", label="panel", word="word", part="a", x=721.0, dx=5.0, dy=0.0)
    region = dict(zone=1, label="panel", nx=12, ny=0, dx=6.0, dy=0.0)
    values = dict(
        pts=[100, 101, 102, 103],
        words=[dict(word, frame=i) for i in (0, 1, 3)],
        regions=[dict(region, frame=i) for i in range(4)],
    )
    row = dict(shot="s", material="panel/1/dx", first_pts=100, last_pts=103, exposures=4)
    words, zones = print_evidence("s", values, 1, 10)
    assert print_verdict(row, 1, words, zones) == "local_word"
    assert ("s", 103, "panel", "change_dx") not in words
    assert ("s", 103, "panel", "change_dx") in zones
    values["words"] = [dict(w, x=42.0) for w in values["words"]]
    assert print_verdict(row, 1, *print_evidence("s", values, 1, 10)) == "brief_stroke"


def test_cross_readers_do_not_award_unmeasured_controls_or_hide_disagreement():
    from rinkspace.review.ptz_batch import cross_readings

    strong = dict(tip_alarm=True, quiet_pair=False, contour_alarm=True, band=12.0, scale_disagreement=False)
    quiet = dict(tip_alarm=False, quiet_pair=True, contour_alarm=False, band=None, scale_disagreement=False)
    records = [
        strong,
        quiet,
        dict(strong, band=3.0, contour_alarm=False, scale_disagreement=True),
        dict(quiet, band=12.0, contour_alarm=True, scale_disagreement=True),
    ]
    c = cross_readings(records)
    assert (c["pairs"], c["strong_pairs"], c["strong_pairs_read"], c["strong_pairs_alarmed"]) == (4, 2, 2, 1)
    assert (c["quiet_pairs"], c["quiet_pairs_read"], c["quiet_pairs_alarmed"]) == (2, 1, 1)
    assert c["scale_disagreements"] == 2


def test_tail_concentration_keeps_signs_and_other_materials():
    import numpy as np
    from rinkspace.review.ptz_batch import tail_by_path

    ids = np.array([0, 1, 1, 1, 0])
    result = tail_by_path(ids, np.array([-10, 14, -16, 17, 10.5]), ["ice", "ad"])
    assert result == dict(over10=4, tail_material="ad", tail_count=3, tail_fraction=0.75)
    assert tail_by_path(ids, np.ones(len(ids)), ["ice", "ad"])["tail_fraction"] is None


def test_common_centre_cannot_be_promoted_by_one_good_band():
    from rinkspace.review.ptz_batch import shared_centres

    rows = []
    for p in ("first", "second"):
        for mount, x, y in (("a", 1.0, 0.0), ("b", 0.0, 1.0)):
            for band in ("outer", "inner"):
                dx = -12.0 if band == "outer" and mount == "a" else 18.0
                row = dict(
                    programme=p,
                    mount=mount,
                    jx=x,
                    jy=y,
                    dx=dx,
                    corroborated=1,
                    material="ice.ring:" + band,
                    shot="one",
                )
                rows.extend([row] * 3)
    result = shared_centres(rows, 2)
    assert len(result) == 4 and all(r["complete"] for r in result)
    assert {r["material"] for r in result if not r["passed"]} == {"ice.ring:outer"}
    assert not any(r["complete"] for r in shared_centres(rows, 3))


def test_final_taper_requires_no_lost_recoveries_or_new_crossings():
    from rinkspace.session.ptz_reconstruct import guarded_choice

    base = dict(excess_gain=2.0, verification=dict(counts=dict(check=20)))
    trial = dict(base, decision="accept", newly_above=0)
    assert guarded_choice(trial, base, []) == "accept"
    assert guarded_choice(trial, base, [("flow", "", 100)]) == "tradeoff"
    assert guarded_choice(dict(trial, newly_above=1), base, []) == "tradeoff"
    assert guarded_choice(dict(trial, excess_gain=1.0), base, []) == "tradeoff"
    assert (
        guarded_choice(dict(trial, verification=dict(counts=dict(check=21))), base, []) == "more_flagged_exposures"
    )
    assert guarded_choice({"decision": "material_regression"}, base, []) == "material_regression"
