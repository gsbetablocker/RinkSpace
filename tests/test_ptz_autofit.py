from pathlib import Path

import numpy as np
import pytest

from rinkspace.review.ptz_inputs import read
from rinkspace.session import ptz_autofit as auto, ptz_reconstruct as reconstruction


def test_no_compensation_by_other_material_or_another_native_exposure():
    alarm = ("ring_contour", "one", 10)
    other = ("ring_contour", "one", 11)
    lost = ("ice_offset", "two", 10)
    x = auto.compare_values(
        {alarm: (-18.0, 8.0), other: (0.0, 8.0), lost: (5.0, 4.0)},
        {alarm: (-6.0, 8.0), other: (10.0, 8.0), ("ice_offset", "three", 10): (0.0, 4.0)},
    )
    assert x["recovered"] == [alarm] and x["missing"] == [lost] and x["new"] == [other]
    assert x["regressions"][0]["address"] == list(other)


def test_tiny_three_frame_regression_survives_global_gain():
    n = 10000
    a = dict(frame=np.arange(n) % 100, family=np.zeros(n), path=np.arange(n) // 100)
    pts = np.arange(100) * 256 + 512
    u = np.full(n, 2.0)
    v = np.zeros(n)
    v[6:9] = 4.2
    items = auto.material_guard(a, u, v, pts)
    assert len(items) == 1 and items[0]["reason"] == "local"
    assert (items[0]["first_pts"], items[0]["last_pts"]) == (pts[6], pts[8])
    assert not auto.material_guard(a, u, np.zeros(n), pts)


def test_queue_preserves_silent_exposures_and_cuts():
    row = dict(
        programme="p",
        shot="a",
        first_pts=20,
        last_pts=40,
        peak_pts=30,
        material="m",
        reason="r",
        severity=2.0,
        level="check",
    )
    rows = [
        row,
        dict(row, first_pts=50, last_pts=50, peak_pts=50),
        dict(row, shot="b"),
        dict(row, first_pts=70, last_pts=70, peak_pts=70),
        dict(row, programme="other"),
        dict(row, level="weak"),
    ]
    w, q = auto.workload(rows, 10)
    assert w == dict(review_intervals=4, windows=5, review_exposures=11, coverage_windows=1)
    assert max(r["windows"] for r in q) == 2


def test_batch_settings_exclude_self_and_reuse_frozen_version():
    path = Path(__file__).parents[1] / "events" / "ankara_2026" / "ptz_batch.json"
    batch = read(path)
    assert batch["version"] == "lane4_side_1118" and len(batch["programmes"]) == 7
    assert next(iter(batch["programmes"])) == "nayeon_ko_sp"
    for name in batch["programmes"]:
        root, spec, scope = reconstruction.batch_inputs(path, batch, name)
        assert name != spec["mount_seed"] and name == root.name
        assert scope["geometry_binding"]["scene_parameters_active"] is False
        for shot in scope["shots"]:
            if shot["id"] in scope["required_shot_ids"]:
                assert shot.get("camera_assignment_human_confirmed") is True or shot.get("registry_verified")
    with pytest.raises(ValueError):
        reconstruction.batch_inputs(path, batch, "..")


@pytest.mark.parametrize("reverse", [False, True])
def test_cut_boundary_can_choose_an_existing_vote_only_with_supported_motion(reverse):
    from rinkspace.session.ptz_resection import consensus

    # A duplicated design wins 3:1 by count but is unreachable from the adjacent two exposures.
    idx = np.array([0, 9, 18, 18, 18, 18])
    x = np.c_[[0.90, 0.91, 0.92, -1.30, -1.30, -1.30], np.zeros(6), np.full(6, np.log(8000.0))]
    score = np.array([2.0, 2.0, 2.5, 1.1, 1.1, 1.1])
    if reverse:
        idx = 18 - idx
    end = int(idx[-1])
    t = np.arange(19)
    decisions = []
    y, _, _ = consensus(t, idx, x, score, np.full(18, 15.0), decisions=decisions)
    assert decisions == [end] and y[end, 0] == pytest.approx(0.92)
    for speed in (np.full(18, np.nan), np.full(18, 1000.0)):
        decisions.clear()
        y, _, _ = consensus(t, idx, x, score, speed, decisions=decisions)
        assert not decisions and y[end, 0] < 0


def test_reversal_keeps_exact_sector_and_missing_pairs():
    from rinkspace.review.ptz_signals import sector_pulses

    i = np.repeat(np.arange(3), 5)
    uv = np.tile([1450.0, 480.0], (15, 1))
    error = np.c_[np.repeat([0.65, -0.6, 0.6], 5), np.zeros(15)]
    r = sector_pulses(i, uv, error, 4)
    assert np.argwhere(r["reversal_alarm"]).tolist() == [[1, 4], [2, 4]]
    good = i != 1
    assert not sector_pulses(i[good], uv[good], error[good], 4)["reversal_alarm"].any()


@pytest.mark.parametrize("reverse", [False, True])
def test_endpoint_with_no_credible_vote_needs_a_chain_and_two_strong_clusters(reverse):
    from rinkspace.session.ptz_reconstruct import navigation_consensus

    index = np.repeat([0, 3, 6, 9], 2)
    votes = np.tile([0.0, 0.03, np.log(7200.0)], (len(index), 1))
    votes[:2, 0] = 1.3
    score = np.array([0.3, 0.25, 3.0, 3.0, 2.0, 3.0, 2.0, 2.0])
    travel = np.full(9, 5.0)
    if reverse:
        index = 9 - index

    def decision():
        return navigation_consensus(index, votes, score, travel)

    x, ids, y, chosen, failed = decision()
    assert failed == [index[0]] and not chosen
    assert index[0] not in ids and np.max(np.abs(x[:, 0])) < 1.0e-10
    travel[0 if not reverse else -1] = np.nan
    assert not decision()[-1]
    travel[:] = 5.0
    score[3] = 0.25
    assert not decision()[-1]
    score[3] = 3.0
    travel[:] = 2000.0
    assert not decision()[-1]
    travel[:] = 5.0
    votes[0, 0] = 0.0
    score[0] = 0.01
    assert not decision()[-1]


def test_supplement_with_a_held_pair_preserves_native_centres(monkeypatch, tmp_path):
    from scipy import sparse
    from rinkspace.session import ptz_resection

    pts = 12448 + np.arange(13) * 256
    x = np.c_[0.04 * np.arange(len(pts)), 0.031 * np.ones(len(pts)), np.log(6000.0) * np.ones(len(pts))]
    rig = np.zeros(43)
    rig[37] = 0.012
    c = ptz_resection.spline(pts, [1, 12800], rig, x)
    w = dict(out=tmp_path, solution=".")
    held = np.zeros(len(pts) - 1, bool)
    held[5] = True
    record = dict(visible=np.ones(len(held), bool))
    monkeypatch.setattr(auto, "supplement", lambda *a: ([("tips", dict(frame=[5]))], {}, {}))
    monkeypatch.setattr(auto.replay, "arrays", lambda *a: dict(station=[]))
    monkeypatch.setattr(auto, "shot_flow", lambda *a: (None, None, None))
    monkeypatch.setattr(auto.repair, "reconstruction_tracks", lambda *a: record)
    monkeypatch.setattr(auto.repair, "plateaus", lambda rec: held)
    monkeypatch.setattr(auto, "anchors", lambda *a: {})

    def drift(cam, coarse, f, rec, mask, **kwargs):
        assert cam.dt * 4 == coarse.dt and coarse is c
        assert np.array_equal(cam.time, c.time) and np.array_equal(cam.pts, c.pts)
        assert np.array_equal(mask, held)
        T = auto.repair.spline_basis
        assert np.max(abs(T(cam, c.time) @ cam.ctrl - T(c, c.time) @ c.ctrl)) < 1.0e-10
        mag = np.full_like(coarse.ctrl, 6000.0)
        g = np.arange(coarse.ctrl.size, dtype=float) * 0.1
        new, step = auto.repair.apply_drift(cam, coarse, (sparse.eye(g.size), g, mag), mask)
        expected = T(c, c.time) @ (c.ctrl + step / mag)
        assert np.max(abs(T(new, new.time) @ new.ctrl - expected)) < 1.0e-10
        return new, step

    monkeypatch.setattr(auto.repair, "drift", drift)
    monkeypatch.setattr(auto, "model_samples", lambda *a: dict(invalid=np.zeros(len(pts), bool)))
    monkeypatch.setattr(auto, "residuals", lambda *args, **kwargs: dict(s=[], normal=[], duv=[], err=[]))
    r = auto.solve_pixels(w, w, "s", None, None, c, dict(info=dict(ledger="hash")))
    assert r["decision"] == "candidate" and r["held_pts"] == [int(pts[5])]
