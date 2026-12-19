"""Registration, visibility, coverage and temporal alarms for print groups."""
import cv2
import numpy as np
import pytest

from rinkspace.review import ptz_print_groups as words


def test_lost_reading_is_not_a_zero_and_changed_span_is_separate():
    before = np.zeros(2, words.READING)
    before["frame"], before["part"], before["selected"] = [0, 1], ["AB", "BCD"], True
    after = before.copy()
    after["frame"], after["part"] = [1, 2], ["CD", "AB"]
    items = list(words.support_rows("k", [100, 103, 106], before, after, [True]*3))
    assert [v["status"] for v in items] == ["lost", "changed", "gained"]
    assert items[0]["dx"] is None and items[1]["dx"] == 0
    assert items[-1]["pts"] == 106


def test_complete_visible_run_does_not_bridge_a_hidden_letter():
    runs = words.visible_runs([True, True, False, True, True, True], 2)
    assert [r.tolist() for r in runs] == [[3, 4, 5], [0, 1]]
    assert words.visible_runs([False, True, False], 2) == []


def test_lone_edge_needs_matching_neighbour_from_same_installation():
    items = np.zeros(6, dtype=words.READING)
    items["label"] = ["L", "L", "R", "L", "L", "L"]
    items["word"] = "ABC"
    items["part"] = ["A", "AB", "A", "A", "A", "ABC"]
    items["frame"] = [1, 2, 2, 13, 4, 20]
    items["status"] = "ok"
    items["selected"] = True
    items["width"] = [28, 80, 28, 28, 28, 12]
    items["dx"] = [0., .2, 0., 0., 9., 1.]
    items["ncc"], items["gap"] = .97, .25
    z = words.qualify(items, 7.)
    assert z["selected"].tolist() == [True, True, False, False, False, False]
    assert z[-1]["status"] == "under_resolved" and z[-1]["dx"] == 1.


def test_partial_connected_print_preserves_holes_and_checks_shifted_mask():
    # Only the right part is in view. Translation is measured against raw luma.
    outer = np.array([[-40, 60], [120, 60], [120, 110], [90, 110], [65, 80], [-40, 80]])
    inner = np.array([[91, 69], [110, 69], [108, 90], [93, 85]])
    uv = np.vstack([outer, inner, [[91, 69]]]).astype(float)
    loops = [("C", 1, .3, slice(0, 6), 0), ("H", 2, .6, slice(6, 10), 10)]
    tail = dict(anchor="H", cuts=[.48, .52])
    y = np.zeros((180, 246), np.uint8)
    cv2.fillPoly(y, [outer+[7, 2], inner+[7, 2]], 230)
    y = cv2.GaussianBlur(y, (7, 7), 1.3)

    def read(mask):
        r = words.candidate(0, "plate", "word", "CD", "outside")
        return words.measure(r, y, uv, loops, mask, True, tail)

    r = read([])
    assert r["status"] == "ok" and r["path"] == 2 and r["station"] == .6
    assert np.allclose([r["dx"], r["dy"]], [7, 2], atol=.7)
    assert read([[84, 75, 90, 90]])["status"] == "occluded"
    assert read([[125, 75, 129, 78]])["status"] == "shift_occluded"


def test_blur_needs_both_direction_and_agreement(monkeypatch):
    args = (None, None, None, [], True)
    raw = (2., 0., .5, .05, 20., False)
    def peak(*args, smear, **kwargs):
        return (2. if smear < 17 else 4., .1, .96 if smear == 13 else .94, .18, 20., True)
    monkeypatch.setattr(words, "locate", peak)
    assert words.blur_pair(*args, [0., 26.], raw) is None
    assert words.blur_pair(*args, [24., 0.], raw) is None
    result = words.blur_pair(*args, [14., 0.], raw)
    assert {v[0] for v in result} == {9, 13}


def test_sparse_flank_and_joint_mass_caps():
    a = dict(frame=np.zeros(41, int), family=np.full(41, 5), fixed=np.zeros(41, bool),
             uv=np.c_[np.linspace(1630, 1800, 41), np.full(41, 500.)],
             normal=np.tile([1., 0.], (41, 1)), weight=np.full(41, .53))
    a["normal"][-1] = [0., 1.]
    a["uv"][-1, 0] = 50.
    support = words.coverage(a, 2, 160.)
    assert support["weak"].all() and support["nx_left"][0] == 0
    extra = np.zeros(4, words.READING)
    extra["x"], extra["gap"], extra["ncc"] = [100, 1500, 1700, 500], .25, .92
    weight = words.allocate(a, np.zeros(41, int), extra, np.array([0, 0, 0, 1]), support)
    assert (weight > 0).all() and weight[-4] > weight[-3]
    assert (weight[:-1]**2).sum() <= 20.0001 and (weight**2).sum() <= 30.0001
    a["fixed"][-1] = True
    a["weight"][-1] = 2.
    assert not words.coverage(a, 2, 160.)["weak"][0]


def test_alerts_break_on_missing_reverse_and_changed_part():
    r = np.zeros(8, words.READING)
    r["frame"] = np.arange(8)
    r["dx"] = [1, 6, -7, np.nan, -8, -8, 2, 6]
    pts = np.arange(8)*256+100
    pts[5:] += 256
    alarms = words.alarms("k", pts, 256, dict(alarm_px=5., jump_px=3.), {
        ("template", "p", "full", "AB"): r[:6],
        ("template", "p", "full", "BC"): r[6:]}, 10)
    assert [z["count"] for z in alarms if z["signal"] == "dx"] == [1, 1, 1, 1, 1]
    assert [z["peak_pts"] for z in alarms if z["signal"] == "change_dx"] == list(pts[[1, 2, 7]])
    with pytest.raises(ValueError, match="repeated print"):
        words.alarms("k", pts, 256, {}, {("template", "p", "full", "AB"): r[[1, 1]]}, 10)
