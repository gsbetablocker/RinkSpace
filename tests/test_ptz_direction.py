"""Direction experiments use fresh native pixels and positive one-row weights."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review.ptz_vertical import DISTANCE, REASONS, classify, transitions
from rinkspace.review.ptz_direction_report import track_errors
from rinkspace.review.ptz_direction_page import extra_alerts, summary
from rinkspace.session.ptz_direction import adjust_tips, extend, loss, measure, prior_cost


def observations(n=5):
    frame = np.repeat(np.arange(n), 4)
    track = np.tile(np.arange(4), n)
    pts = np.arange(n, dtype=np.int64)*256+2**54+1
    grid = np.c_[np.full(len(frame), 400.), 310.+30*track]
    # A dark panel to the right. Its edge moves two native pixels per exposure.
    y = np.where(DISTANCE[None] > 2*frame[:, None], 95, 190).astype(np.uint8)
    a = dict(frame=frame, track=track, pts=pts, path=np.zeros(len(frame), int), base=grid,
             raw=np.tile(y[:, None], (1, 3, 1)), hidden=np.zeros(len(frame), bool),
             normal=np.tile([1., 0.], (len(frame), 1)), blue=np.full((len(frame), 2), 128.))
    e = dict(path=np.zeros(1, int), row=np.array([42]), frame=np.array([0]), uv=np.array([[400.5, 310.]]))
    return a, e


def read(a, e, blue=False):
    return classify(a, e, np.array([True]), np.array([7 if blue else 8]))


def test_transitions_do_not_need_projected_offset():
    a, _ = observations()
    x, contrast, _, ok = transitions(a["raw"])
    assert ok.all() and np.all(contrast < -80)
    np.testing.assert_allclose(x, 2*a["frame"]+.5, atol=.1)
    _, _, _, ok = transitions(a["raw"][:, :, ::-1])
    assert ok.all()
    a["raw"][0, :, :10] = 95
    a["raw"][1, 0] = np.roll(a["raw"][1, 0], 7)
    assert not transitions(a["raw"])[-1][:2].any()


def test_no_interpolation_over_mask_or_cut_and_no_duplicate_source():
    a, e = observations(7)
    a["hidden"][a["frame"] == 3] = True
    z = read(a, e)
    assert z["reason"][0] == REASONS.index("duplicate") and z["seed_row"][0] == 42
    assert z["accepted"].sum() == 11
    assert (z["reason"][z["frame"] == 3] == REASONS.index("masked")).all()
    assert (z["reason"][z["frame"] > 3] == REASONS.index("no_seed")).all()
    assert np.all(z["next_id"][z["frame"] >= 2] == -1)
    a, e = observations(2)
    assert not read(a, e)["accepted"].any()


def test_needs_three_exposures_on_one_physical_path_and_matching_colour():
    a, e = observations()
    assert not read(a, e, True)["accepted"].any()
    a, e = observations()
    a["blue"][:, 1] += 22
    assert read(a, e, True)["accepted"].sum() == 19
    a, e = observations()
    e["path"][:] = 1
    assert not read(a, e)["accepted"].any()
    a, e = observations()
    a["raw"][a["frame"] == 2] = 102
    assert not read(a, e)["accepted"].any()


def test_links_validate_identity_and_compare_normal_displacement():
    a, e = observations()
    z = read(a, e)
    z["xyz"] = np.zeros((len(z["frame"]), 3))
    class Camera:
        def project(self, core, frame, world):
            return dict(status=np.zeros(len(frame), int), uv=np.c_[403.5+frame, 310.+0*frame])
    err, relative = track_errors(SimpleNamespace(native=None), Camera(), z)
    assert len(err) == 19 and len(relative) == 16
    np.testing.assert_allclose(relative, -1., atol=.1)
    z["next_id"][0] += 1
    with pytest.raises(ValueError):
        track_errors(SimpleNamespace(native=None), Camera(), z)


def test_original_rows_and_tips_stay_aligned():
    a, e = observations()
    z = read(a, e)
    z.update(station=np.full(20, .5), xyz=np.zeros((20, 3)))
    shot = SimpleNamespace(c=SimpleNamespace(pts=z["pts"]), n=1, ranks=np.array([2, 1, 1, 1]),
         frame=np.array([0, 1, 2, 3]), pid=np.arange(4), pixel=np.ones((4, 2)),
         weight=np.array([1.5, 1., 1., .7]), a=dict(s=np.array([.1]), normal=np.array([[0., 1.]]),
             uv=np.ones((1, 2)), station=np.array([.1]), xyz=np.zeros((1, 3)), path=np.array([0]),
             frame=np.array([0]), gate_row=np.array([False]), fixed=np.array([True]),
             radius=np.array([0.]), duv=np.ones((1, 2))),
         tips=np.zeros((3, 13)), axis=np.array([0, 1, 0]))
    shot.tips[:, 8] = [36., 51., 5.]
    adjust_tips(shot)
    extend(shot, z)
    assert shot.n == 20 and shot.ranks[0] == 2 and shot.offsets[-1] == 48
    assert len(shot.a["normal"]) == 20 and shot.pid[-3:].tolist() == [1, 2, 3]
    np.testing.assert_allclose(shot.weight[[0, -3, -2, -1]], [1.5, 1/6, 1., .7])
    assert (shot.weight > 0).all()
    np.testing.assert_equal(shot.pixel[1:20], z["uv"][z["accepted"]])


def test_rank_normalised_huber_and_priors():
    class GPU:
        def evaluate_rows(self, ids):
            v = np.zeros((2, 11))
            v[:, -2:] = [[6., 20.], [3., 4.]]
            return dict(status=np.zeros(2, int), values=v)
    shot = SimpleNamespace(ranks=np.array([1, 2]), weight=np.array([1., .5]))
    er, cost, influence = measure(GPU(), shot, np.array([0, 1]), np.eye(2))
    np.testing.assert_allclose(er, [6., 5.])
    np.testing.assert_allclose(cost, [13.5, 3.125])
    np.testing.assert_allclose(influence, [.5, 1.])
    assert loss(6., 0.) == pytest.approx(18.)
    p = dict(indices=np.array([[0, 1, -1]]), coeffs=np.array([[-1., 1., 0.]]),
             targets=np.array([.5]), weights=np.array([2.]), huber_deltas=np.zeros(1))
    assert prior_cost(p, np.array([1., 3., 7.])) == pytest.approx(4.5)


def test_missing_rows_are_counted_for_all_arms():
    z = summary([np.array([[2., 11., 3., 12., 2.], [np.nan, 4., 2., 4., 2.]])])
    assert z["count"] == 2 and z["missing"] == 1 and z["edges"]["baseline"]["better"] == 1


def test_new_support_alarm_preserves_native_pts_and_separate_population():
    a, e = observations(4)
    z = read(a, e)
    n = int(z["accepted"].sum())
    scores = dict(track=np.tile([1., 12., 1., 11., .7], (n, 1)))
    w = dict(programme="fixture", shot="segment", tb=[1, 12800])
    tables = dict(extra_spikes=[], extra_runs=[], spikes=[], runs=[])
    report = {}
    extra_alerts(w, z, scores, [("side", "vertical")], tables, report)
    assert report["extra_baseline_spikes_vs_registered"] == 4
    assert report["extra_baseline_runs_vs_registered"] == 1
    assert report["extra_edges_spikes_vs_registered"] == report["extra_edges_runs_vs_registered"] == 0
    assert not tables["spikes"] and not tables["runs"]
    assert tables["extra_spikes"][0]["pts"] == 2**54+1
    assert tables["extra_runs"][0]["end"] == 2**54+1+3*256
    assert z["accepted"][tables["extra_spikes"][0]["track_index"]]
