"""Regression gates for stationary print repair, with synthetic native timestamps."""
import numpy as np
import pytest

from rinkspace.session import ptz_print_repair as fit
from rinkspace.review import ptz_print_validation as check, ptz_print_results as results


def test_native_history_never_bridges_occlusion_or_a_different_visible_suffix():
    reads = np.zeros(8, dtype=check.ink.READING)
    reads["frame"] = [0, 1, 2, 3, 5, 6, 6, 7]
    reads["label"], reads["word"], reads["part"] = "board", "AB", "B"
    reads["part"][6] = "AB"
    reads["dx"] = [1, 2, 3, 6, -3, 1, 7, 2]
    np.testing.assert_array_equal(fit.clock_links(reads, 2), [-1, 0, 0, 1, -1, 4, -1, 4])
    job = dict(step=256, tb=(1, 2560), print_groups=dict(jump_px=3., alarm_px=5.))
    ticks = 2048 + 256 * np.arange(8)
    addresses = fit.addresses(job, reads, ticks)
    assert addresses["board/AB/B/change_dx", ticks[3], ticks[1]] == (4., 3.)
    assert not any(k.endswith("change_dx") and t == ticks[5] for k, t, _ in addresses)
    clips = check.windows(job, "shot", reads, ticks)
    assert sum(c["count"] for c in clips) == sum(abs(x)>limit for x,limit in addresses.values())
    reads["part"][6] = "B"
    with pytest.raises(ValueError, match="duplicate"):
        fit.clock_links(reads, 2)


def test_preserve_old_addresses_and_under_four_even_below_print_threshold():
    jump = ("part/change_dx", 4560, 2000)
    abs_x = ("part/dx", 4560, -1)
    old = {jump: (3.2, 3.), abs_x: (-3.99, 5.)}
    assert check.print_changes(old, {jump: (2., 3.), abs_x: (-3.5, 5.)}) == ([jump], [])
    new = {(jump[0], jump[1], 2256): (1., 3.), abs_x: (-4., 5.)}
    gains, bad = check.print_changes(old, new)
    assert not gains and {h for h, _, _ in bad} == {"lost_ink", "new_ink"}


def test_fail_closed_on_loss_or_secondary_crossing():
    key = ("ice", "edge", 512)
    old = {key: (-3.98, 4.)}
    assert list(check.risks(old, {})) == [("lost_ice", "edge", 512)]
    assert list(check.risks(old, {key: (-4.01, 4.)})) == [("new_ice", "edge", 512)]
    assert list(check.risks({}, {key: (4., 4.)})) == [("extra_ice", "edge", 512)]


def test_recovered_outliers_cannot_hide_rising_error_on_previously_passing_rows():
    old = np.array([-1., 1., 8.])
    new = np.array([-1.6, .95, .1])
    result = results.projection_cost(old, new)
    assert result["good"] == 2 and result["recovered"] == 1
    assert result["worsened_gt_half"] == 1 and result["improved_gt_half"] == 0
    assert result["good_sse_after"] > result["good_sse_before"]
    with pytest.raises(ValueError, match="crossing"):
        results.projection_cost(old, np.array([-1., -4., .1]))


def test_whole_connected_region_rolls_back_on_conflict_at_other_end_of_jump():
    pts = 10752 + 256*np.arange(32)
    active = np.zeros(len(pts), bool)
    active[[3, 4, 7, 8, 25, 26]] = True
    gains = [("a", pts[4], pts[3]), ("b", pts[26], pts[25])]
    use, spans = check.select(pts, active, gains, [("new_ice", "edge", pts[10])], 2)
    np.testing.assert_array_equal(np.flatnonzero(use), [25, 26])
    assert spans[0]["blocked"] == {"new_ice": 1}


def test_dual_replay_needs_consistent_direction_real_gain_and_no_contradiction():
    prior = {"split": [-6., -5.9]}
    after = {"split": [-4.2, -4.4]}
    assert check.supported(prior, after, 5., -6.)
    assert not check.supported(prior, after, 5., 6.)
    assert not check.supported(prior, {"blur": [-4., -4.]}, 5., -6.)
    assert not check.supported(prior, dict(after, blur=[-4., -5.]), 5., -6.)
    assert not check.supported({"split": [-5.1, -5.1]}, {"split": [-4.9, -4.9]}, 5., -6.)


def test_all_ticks_need_a_second_post_read_and_one_confirmed_previous_error():
    ok = dict(primary_clear=True, second_clear=True, confirmed=True)
    weak = dict(ok, confirmed=False)
    assert check.accepted_window([weak, ok])
    assert not check.accepted_window([weak])
    assert not check.accepted_window([ok, dict(weak, second_clear=False)])
    assert not check.accepted_window([ok, dict(weak, primary_clear=False)])
    assert not check.accepted_window([])


def test_only_fully_resolved_unprotected_cases_leave_the_work_list():
    case = dict(programme="p", shot="s", first_pts=1024, last_pts=1280, step=256,
                kind="returned", action="review", return_state="missing", protected="0",
                confirmed="0", return_confirmed="0", disproved="0", alarms="2")
    rows = [dict(material=x, reason="print", result="border", first_pts=t, last_pts=t)
            for x,t in [("a",1024), ("b",1280)]]
    verified = {("p","s",r["material"],r["first_pts"],r["last_pts"]):
                dict(primary=True, verified=True) for r in rows}
    assert results.case_status(case, rows, verified) == "verified"
    assert results.case_status(case, rows[:1], verified) == "keep"
    assert results.case_status(dict(case, protected="1"), rows, verified) == "keep"
    assert results.case_status(dict(case, last_pts=1536), rows, verified) == "keep"
    assert results.case_status(case, [rows[0], dict(rows[1], reason="rail")], verified) == "keep"
    verified["p","s","b",1280,1280]["verified"] = False
    assert results.case_status(case, rows, verified) == "primary_only"
    del verified["p","s","a",1024,1024]
    assert results.case_status(case, rows, verified) == "keep"
