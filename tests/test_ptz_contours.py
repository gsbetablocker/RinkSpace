"""Native outer-boundary evidence and failure cases, with no event-specific coordinates."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_contour_policy as policy
from rinkspace.review.ptz_contours import targets
from rinkspace.review.ptz_contour_report import gap, highlights
from rinkspace.review.ptz_stripe_tracks import HALO


def trace(blue=False, centre=5):
    t = np.arange(-24, 25)-centre
    outside = np.clip(.5+t/5., 0., 1.)
    tone = 165.+16.*outside
    if not blue:
        tone += 16.*np.clip(-.5-(t+5)/5., 0., 1.)
    hue = 128.+(5.*(1.-outside) if blue else np.zeros_like(t))
    return np.rint(np.array([tone, tone, tone, hue, np.full_like(t, 128)])).astype(np.uint8)


def curved():
    size = 2*HALO+1
    frame = np.repeat(np.arange(size), 31)
    slot = np.tile(np.arange(31), size)
    x = slot*10.-150
    base = np.c_[x+500, 500.-x*x/1600.]
    normal = np.tile([0., 1.], (len(x), 1))
    profiles = np.full((len(x), 3, 5, 49), 150, np.uint8)
    profiles[:, 0] = trace()
    return dict(frame=frame, slot=slot, base=base, normal=normal, path=np.ones(len(x), int),
                safe=np.ones((len(x), 3), bool), area=np.zeros(len(x), bool), target=frame == HALO,
                profiles=profiles, station=(slot+.5)/31, xyz=np.zeros((len(x), 3)), pts=1001+128*np.arange(size))


def test_nomination_excludes_inner_rings_and_straight_closure():
    policy_spec = dict(houses=["ice.house"], filled=["ice.paint"])
    rows = [dict(frame="7", rival=str(i), alternative=key, trial_anchor="8")
            for i, key in enumerate(["ice.house:outer", "ice.house:middle", "ice.paint", "ice.goal_line"])]
    assert targets(rows+rows, policy_spec) == [(7, 0, "ice.house:outer"), (7, 2, "ice.paint")]
    assert not targets([dict(rows[0], trial_anchor="-7.999")], policy_spec)


@pytest.mark.parametrize("area", [False, True])
def test_read_rising_boundary_not_band_centre(area):
    x = trace(area)
    z = policy.transition(x[None], area)
    assert z["local"].item()
    assert abs(z["shift"].item()-5) < .25
    assert not policy.transition(np.full_like(x[None], 165), area)["local"].item()


def test_reject_blue_with_wrong_colour_or_reverse_polarity():
    x = trace(True)
    assert not policy.transition(x[None, :, ::-1], True)["local"].item()
    x[3:] = 128
    assert not policy.transition(x[None], True)["local"].item()


def test_reject_masked_tangent_and_window_limit():
    x = trace()
    x[2] = 180
    assert not policy.transition(x[None], False)["local"].item()
    assert not policy.transition(trace(centre=17)[None], False)["local"].item()


def test_arc_versus_free_line():
    a = curved()
    assert policy.detect(a, 0)["stable"][a["target"]].all()
    a["base"][:, 1] = 500.
    assert not policy.detect(a, 0)["arc"].any()


def test_occlusion_breaks_arc_support():
    a = curved()
    a["safe"][np.isin(a["slot"], [8, 16, 24])] = False
    assert not policy.detect(a, 0)["arc"].any()


@pytest.mark.parametrize("cut", ["centre", "before", "after", "unstable"])
def test_never_fill_missing_read_from_neighbours(cut):
    a = curved()
    if cut == "unstable":
        a["profiles"][a["target"], 0] = trace(centre=-4)
    else:
        cross = {"centre":a["target"], "before":a["frame"] < HALO, "after":a["frame"] > HALO}
        a["safe"][cross[cut]] = False
    assert not policy.detect(a, 0)["stable"][a["target"]].any()


def test_displaced_control_and_existing_measurement():
    a = curved()
    shot = SimpleNamespace(c=SimpleNamespace(pts=a["pts"]), frame=np.array([HALO]),
                           pixel=np.array([[500., 505.]]))
    z = policy.assess(shot, a)
    old = a["target"] & (a["slot"] == 15)
    assert z["observed"][old].all() and not z["accepted"][old].any()
    assert (z["duplicate_distance"][z["accepted"]] >= 10.).all()
    a["profiles"][:, 2] = trace()
    assert not policy.assess(shot, a)["accepted"].any()


def test_gap_requires_two_adjacent_bracketing_reads():
    z = dict(uv=np.array([[10., 8.], [20., 8.], [30., 8.]]), normal=np.tile([0., 1.], (3, 1)))
    assert gap([16., 4.], z, np.arange(3)) == 4.
    assert gap([16., 4.], z, np.array([0, 2])) is None
    assert gap([32., 4.], z, np.arange(3)) is None
    assert gap([16., 38.], z, np.arange(3)) is None


def test_failed_exposures_and_other_candidates_stay_in_episode():
    item = dict(programme="p", shot="a", contour="rim")
    base = dict(item, severe=1, episode="1", locked=1, alternative="rim")
    rows = [dict(base, image="a", pts=1024, gap=4.), dict(base, image="b", pts=1280, gap=None),
            dict(base, image="a", pts=1024, gap=None, alternative="stripe")]
    targets = [dict(item, image="a", trial=3., observed=2), dict(item, image="b", observed=0)]
    tables = dict(targets=targets, rows=rows, existing=[], episodes=[])
    highlights(tables, {"p/a"})
    assert targets[0]["paired"] == 1 and targets[1]["unpaired"] == 1
    assert all(v["example"] for v in targets)
    group, = tables["episodes"]
    assert group["severe"] == 3 and group["nominated"] == 2 and group["locked"] == 3
    assert group["exposures"] == 2 and group["paired_exposures"] == 1
    assert group["median_gap"] == 4. and group["inward_over_2px"] == 1
