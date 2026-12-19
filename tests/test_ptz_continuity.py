"""Temporal decisions require measurable present pixels and cannot cross a mask or a cut."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_continuity as policy
from rinkspace.review.ptz_stripe_tracks import CENTRE as C, HALO as H, OFFSETS, window


def observation():
    shape = (1, 2*H+1, len(OFFSETS))
    signal = 203-17*np.exp(-((np.arange(49)-24.)/3.)**2)
    pixel = np.array([[510., 530.]])
    uv = np.broadcast_to(pixel[:, None, None], shape+(2,)).copy()
    uv[..., 0] += OFFSETS
    a = dict(positions=np.array([0]), safe=np.ones(shape, bool), inside=np.ones(shape, bool),
             live=np.ones(shape, bool), strong=np.ones(shape, bool), projected=np.ones(shape, bool),
             uv=uv, raw=np.broadcast_to(signal.astype(np.uint8), shape+(5, 49)).copy(),
             score=np.tile([0., 16., 5., 0., 0., 0.], shape+(1,)), color=np.tile([1., 0.], shape+(1,)))
    prior = dict(frame=np.array([8]), rival=np.array([9]), intersections=np.empty((0, 11)),
                 junction_distance=np.array([np.inf]), raw_shift=np.array([0.]),
                 ordered=np.array([False]), local_arc=np.array([False]))
    return a, prior, pixel


def decide(a, prior, xy):
    results = policy.track(a, xy)
    return policy.classify(a, results, prior, xy, np.array([False]))


def test_times_clip_at_cut_without_wraparound():
    grid = window(np.array([0, 5, 6]), 7)
    assert grid.shape == (3, 13)
    assert (grid[0, :H] == -1).all() and (grid[-1, H+1:] == -1).all()
    assert grid[:, H].tolist() == [0, 5, 6]


def test_disconnected_component_does_not_supply_future_support():
    ok = np.ones(13, bool)
    ok[7:10] = False
    assert not policy.sustained(policy.temporal_component(ok))
    ok[9] = True
    assert policy.sustained(policy.temporal_component(ok))
    ok[H] = False
    assert not policy.temporal_component(ok).any()


def test_gap_needs_repeated_stations_and_cannot_cross_mask():
    live = np.ones(73, bool)
    live[C+1:C+8] = False
    safe = np.ones_like(live)
    assert not policy.connected(live, safe, live)[C+8]
    assert policy.connected(live, safe, np.ones_like(live))[C+8]
    safe[C+3] = False
    assert not policy.connected(live, safe, np.ones_like(live))[C+8]


def test_repeated_measurements_resist_a_brightness_change():
    a, prior, pixel = observation()
    a["raw"][:, :H] -= 30
    r = decide(a, prior, pixel)
    assert r["verdict"][0] == "stripe" and r["both"][0]


def test_absent_current_centre_is_never_interpolated():
    a, prior, pixel = observation()
    a["live"][0, H, C] = False
    assert decide(a, prior, pixel)["verdict"][0] == "missing_centre"
    a["safe"][0, H, C] = False
    assert decide(a, prior, pixel)["verdict"][0] == "masked"


def test_near_junction_without_old_trace_stays_protected():
    a, prior, pixel = observation()
    prior["intersections"] = np.array([[8, 9, 4, 0, 600, 530, 510, 532, 2, 1, 1]], float)
    r = decide(a, prior, pixel)
    assert r["junction_distance"][0] == 2 and r["verdict"][0] == "near_junction"
    prior["intersections"][0, 8] = 0
    prior["intersections"][0, 4] = 536
    assert decide(a, prior, pixel)["verdict"][0] == "near_junction"


def test_a_masked_arm_is_not_an_out_of_frame_arm():
    a, prior, pixel = observation()
    a["live"][:, :, :C] = False
    a["safe"][:, :, :C] = False
    assert decide(a, prior, pixel)["verdict"][0] == "missing_arm"
    a["inside"][:, :, :C] = False
    r = decide(a, prior, pixel)
    assert r["edge"][0] and r["verdict"][0] == "stripe"
    a["projected"][:, :, :C] = False
    assert decide(a, prior, pixel)["verdict"][0] == "missing_arm"


def test_visible_short_arm_requires_full_arms_before_and_after():
    a, prior, pixel = observation()
    a["live"][:, H, :C-6] = False
    a["safe"][:, H, :C-6] = False
    r = decide(a, prior, pixel)
    assert r["bracket"][0] and r["verdict"][0] == "stripe"
    a["live"][:, :H, :C-6] = False
    a["safe"][:, :H, :C-6] = False
    assert decide(a, prior, pixel)["verdict"][0] == "missing_arm"


def test_repeated_neighbour_profile_with_opposite_polarity_is_rejected():
    a, prior, pixel = observation()
    a["raw"][:, H+1:] = 255-a["raw"][:, H+1:]
    assert decide(a, prior, pixel)["verdict"][0] == "weak_time_support"


def test_no_remote_evidence_near_centre():
    a, prior, pixel = observation()
    a["live"][:, :, abs(OFFSETS) > 30] = False
    assert decide(a, prior, pixel)["verdict"][0] == "short_current"


def test_reverse_colour_veto_even_with_old_order():
    a, prior, pixel = observation()
    a["color"][..., 1] = 5.
    prior["ordered"][0] = True
    assert decide(a, prior, pixel)["verdict"][0] == "colour_or_order"


def test_trial_preserves_previous_work_and_native_pixels():
    row = np.arange(4)
    uv = np.c_[row*70., row*0.+415.]
    uv[-1] = uv[0]+[3., 0.]
    shot = SimpleNamespace(n=4, weight=np.ones(4), pixel=uv.copy())
    e = dict(frame=np.ones(4, int), path=np.array([8, 8, 9, 9]), uv=uv.copy())
    u = dict(row=row, index=row, pts=row*0+57, action=np.array(["keep", "keep", "replace", "keep"], "U12"),
             locked=np.array([True, True, False, False]), scale=np.ones(4), weight=shot.weight.copy(),
             original=uv, proposed=uv.copy(), uv=uv.copy(), station=np.ones(4), duplicate_distance=np.zeros(4),
             reason=np.full(4, "stripe", "U28"), automatic_revision=np.array([False, False, True, False]),
             target=e["path"].copy())
    z = dict(ids=row[:2], row=row[:2], pts=u["pts"][:2], frame=e["frame"][:2], auto=np.ones(2, bool),
             rival=np.array([9, 9]), station=np.zeros(2), verdict=np.array(["stripe", "near_junction"]))
    r = policy.apply(shot, e, u, z)
    assert u["locked"][0] and not r["locked"][0] and r["locked"][1]
    assert r["prior_revision"][2] and r["automatic_revision"].tolist() == [True, False, False, False]
    assert np.array_equal(r["uv"], uv) and np.array_equal(r["target"], [9, 8, 9, 9])
    assert 0 < r["scale"][0] <= .05
    z["auto"][0] = False
    with pytest.raises(ValueError):
        policy.apply(shot, e, u, z)


def test_history_uses_all_targets_and_preserves_hidden_severe_rows(monkeypatch):
    from collections import defaultdict
    from pathlib import Path
    from rinkspace.review import ptz_continuity_report as review
    hit = dict(programme="p", shot="x", pts=10, candidate="trial", pid=4,
               evidence="supported", rule="absolute")
    item = dict(programme="p", shot="x", pts=10)
    frames = [dict(item, time="t", status="alert")]
    monkeypatch.setattr(review, "read_rows", lambda p: [hit] if p.name == "matched_alerts.csv" else frames)
    tab = defaultdict(list)
    tab["targets"].append(dict(item, severe_rows=0))
    tab["history"].extend([dict(item, severe=1, changed=0), dict(item, severe=0, changed=1)])
    all_stats, focus, rest = review.compare(tab, Path("."), {"p/x"})
    assert all_stats["dropped"] == focus["dropped"] == 1 and rest["dropped"] == 0
    assert tab["targets"][0]["status"] == "residual"
    assert tab["targets"][0]["all_severe"] == 1


def test_duplicate_centres_not_used_as_multiple_remote_votes():
    a, prior, pixel = observation()
    a.update(times=np.arange(13)[None, :], path=np.array([9]), s=np.zeros((1, 73)))
    z = policy.track(a, pixel)
    # Two nominations on the same grid. Keep two source references but just one set of distant samples.
    for key in ("times", "path", "s", "uv", "strong"):
        a[key] = np.repeat(a[key], 2, 0)
    a["positions"] = np.arange(2)
    z["tracks"] = np.repeat(z["tracks"], 2, 0)
    z["actual"] = np.repeat(z["actual"], 2, 0)
    z["action"] = np.array(["keep", "replace"])
    src = dict(arc_indices=np.empty(0, int), frame=np.array([], int), station=np.array([]),
               path=np.array([], int), strong=np.array([], bool), uv=np.empty((0, 2)), circle=3)
    src.update({k:np.arange(2) for k in ("origin_row", "source_packet", "source_row", "family", "admission_reason")})
    profiles = policy.compact(a, src, z)
    assert len(profiles["uv"]) == 26+z["actual"][0].sum()
    assert (z["codes"][26:] < 13).all()
    assert np.all(z["trace"][:, H, 1] >= 0)
