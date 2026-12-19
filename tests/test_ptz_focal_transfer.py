"""Data identity and hard constraints for the zoom transfer experiment."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_focal_transfer as image
from rinkspace.session import ptz_focal_transfer as fit


@dataclass(frozen=True)
class Camera:
    rig: np.ndarray


def signals(n):
    repeated = np.repeat
    return dict(protected=repeated(True, n), fixed=repeated(False, n), tag=np.zeros(n, int),
                labels=np.array(["one", "two", "crease"]), names=np.array(["auto"]),
                old=np.zeros((n, 7, 4)), signal=np.ones((n, 7, 4)), near=repeated(2., n),
                check=repeated(2., n), signed=repeated(20., n), base_gap=repeated(20., n),
                competing=repeated(6., n), gap=repeated(1., n), floor=repeated(np.nan, n),
                deep=repeated(False, n), broad=repeated(True, n), path=np.zeros(n, int),
                xy=np.c_[np.arange(n)*20., np.full(n, 30.)], frame=np.zeros(n, int),
                previous=repeated("untouched", n), repeated=repeated(5., n))


def verdict(d):
    return image.classify(d, dict(tags=["auto"], crease="crease")).tolist()


def test_no_reassignment_by_projection_alone():
    d = signals(10)
    d["fixed"][0] = True
    d["protected"][1] = False
    d["signal"][2, 0] = 0.
    d["signal"][3, 1:3] = 0.
    d["signal"][4, 4:] = 0.
    d["check"][5] = 30.
    d["repeated"][6] = 3.5
    d["floor"][7] = 7.
    d["base_gap"][8] = 1.
    assert verdict(d) == ["retain", "control", "incomplete_profile", "incomplete_profile",
                          "incomplete_profile", "ambiguous_crossing", "duplicate", "board", "retain", "rebind"]


def test_no_guess_among_intersecting_markings():
    d = signals(4)
    d["broad"][:] = False
    d["competing"][0] = 2.2
    d["signal"][1, 5:] = 0.
    d["near"][2] = 4.
    assert verdict(d) == ["ambiguous_crossing"]*3+["rebind"]


def test_only_permitted_tag_can_change():
    d = signals(2)
    d["names"] = np.array(["manual"])
    d["deep"][:] = True
    assert verdict(d) == ["retain", "retain"]


def test_board_envelope_requires_consensus_in_same_exposure():
    d = signals(21)
    d["path"][:] = 2
    d["frame"][-1] = 1
    d["floor"][:19] = 5.
    assert verdict(d) == ["board"]*20+["rebind"]


def test_floor_declines_extrapolation_gaps_and_discontinuities():
    a = dict(frame=np.zeros(4, int), path=np.ones(4, int),
             uv=np.array([[0., 400.], [60., 406.], [200., 406.], [300., 455.]]))
    floor = image.reference_floor(a, np.zeros(4, int), np.array([[30., 400.], [120., 400.],
                                                                [220., 400.], [310., 400.]]), 1)
    np.testing.assert_allclose(floor, [3., np.nan, np.nan, np.nan], equal_nan=True)


def test_keep_prior_zero_precision_and_original_pixel_addresses():
    d = signals(3)
    d.update(index=np.arange(3), candidate=np.ones(3, int), candidate_s=np.full(3, .7),
             s=np.full(3, .5), source=np.arange(3))
    d["protected"][2] = False
    a = dict(uv=d["xy"].copy(), frame=d["frame"].copy(), path=d["path"].copy(), row=d["source"].copy(),
             protected=d["protected"], weight=np.ones(3), keep=np.ones(3, bool), fixed=d["fixed"])
    upstream = dict(reason=np.array(["off_ice"]), index=np.array([2]), locked=np.zeros(1, bool))
    r = np.array(["rebind", "retain", "control"])
    new, st, keep = image.active_packet(a, d["s"], d, r, upstream)
    np.testing.assert_array_equal(keep, [True, True, False])
    np.testing.assert_array_equal(new["path"], [1, 0])
    np.testing.assert_array_equal(st, [.7, .5])
    np.testing.assert_array_equal(a["path"], [0, 0, 0])
    np.testing.assert_array_equal(new["uv"], d["xy"][:2])
    d["fixed"][0] = True
    with pytest.raises(ValueError, match="fixed"):
        image.active_packet(a, d["s"], d, r, upstream)
    a["uv"][1, 0] += .5
    with pytest.raises(ValueError, match="stale"):
        image.active_packet(a, d["s"], d, r, upstream)


@pytest.mark.parametrize("mode", ["untied", "pivot", "lens", "both"])
def test_absolute_ties_do_not_confuse_metres_or_increment_priors(mode):
    jobs = [SimpleNamespace(v=SimpleNamespace(pg=pg), m=m, c=Camera(rig=np.arange(43.)*m))
            for pg,m in [("a", 55.), ("b", 60.)]]
    shared = (np.arange(10.), np.array([-12., 15., 2.]))
    cfg = dict(shared_sigma=[1.]*15, programme_sigma=[1.]*14, readout_seed_ms=10.)
    p, ref, precision = fit.system(jobs, cfg, mode)
    cams = [fit.origin(j, shared, mode) for j in jobs]
    assert len(ref) == len(precision) == 43
    assert np.array_equal(p[0][0], p[1][0])
    for group, tie in [(slice(1, 4), mode in ("pivot", "both")), (slice(7, None), mode in ("lens", "both"))]:
        assert np.array_equal(p[0][group], p[1][group]) == tie
    assert np.allclose(cams[0].rig[15:18]*55., cams[1].rig[15:18]*60.) == (mode in ("pivot", "both"))
    assert np.array_equal(cams[0].rig[fit.BROWN], cams[1].rig[fit.BROWN]) == (mode in ("lens", "both"))
    assert jobs[0].c.rig[15] == 825.


def test_verified_gradient_eligibility_and_deck_are_separate():
    names = np.array(["board.top", "board.top", "board.bottom", "ice.R3:outer"])
    np.testing.assert_array_equal(image.facet(names, np.array([[0., 1.], [.99, .1], [.2, .98], [.01, 1.]])),
                                  [1, 2, 3, 0])
    z = np.arange(42.)
    good = z <= 40.
    scale = image.emphasis(z, good, np.zeros(len(z), int), [3.])
    assert scale[0] == scale[-1] == 1.
    assert 1. < scale[35] <= 2.


def test_replay_aliases_only_replace_exact_column_prefixes():
    assert fit.rename([dict(shared_p95=5., pooled=6., fixed_p95=8., guarded_p95=10., fixedness=1)]) == [
        dict(prior_p95=5., adaptive=6., balanced_p95=8., matched_p95=10., fixedness=1)]


def test_checked_exterior_requires_same_side_and_frame():
    scans = [dict(pid=2, action="reread", valid=True, frame=0, y=20.),
             dict(pid=2, valid=True, frame=0, y=29.),
             dict(pid=2, valid=True, frame=1, y=10.),
             dict(pid=2, valid=False, frame=1, y=26.)]
    row = SimpleNamespace(name="current", pid=np.array([2, 3, 2]), j=np.array([0, 0, 1]), weight=np.ones(3))
    job = SimpleNamespace(c=SimpleNamespace(pts=[0, 256]), scans=scans, data=[row])
    result = fit.guard_exteriors(job)
    np.testing.assert_allclose(result.data[0].weight, [3., 1., 1.])
    np.testing.assert_allclose(row.weight, 1.)


def test_focal_bin_membership_never_depends_on_the_tested_cameras(monkeypatch):
    camera = SimpleNamespace(time=np.arange(3), pose=lambda *_:dict(fx=np.array([2999., 3000., 3500.])))
    d = SimpleNamespace(name="current", j=np.array([0, 1, 1, 2]), group=np.array([1, 1, 1, 2]))
    job = SimpleNamespace(c=camera, prior_camera=None, g=SimpleNamespace(core=None), data=[d])
    monkeypatch.setattr(fit.base, "residuals", lambda row,cams:np.ones((len(row.j), len(cams))))
    result = fit.by_zoom(job, dict.fromkeys(fit.MODES), dict(bands=[3000.]))
    assert set(result) == {(0, "rail"), (1, "rail"), (1, "print")}
    assert result[1, "rail"][0] == 1
    assert len(result[1, "rail"][1]) == 2


def test_per_shot_mode_shares_readout_and_uses_the_same_offset_prior():
    jobs = [SimpleNamespace(v=SimpleNamespace(pg="p", name=k)) for k in ("a", "b")]
    cfg = dict(shared_sigma=[1.]*15, programme_sigma=[1.5]*14, readout_seed_ms=10.)
    grouped, _, prior = fit.system(jobs, cfg, "balanced")
    separate, _, penalty = fit.system(jobs, cfg, "adaptive")
    np.testing.assert_array_equal(grouped[0], grouped[1])
    np.testing.assert_array_equal(separate[0][0], separate[1][0])
    np.testing.assert_array_equal(penalty[-14:], prior[-14:])
    np.testing.assert_array_equal(separate[0][:, :15], np.eye(15))
    assert np.all((separate[0][1:, 15:]*separate[1][1:, 15:]) == 0.)


def test_weighted_evidence_is_attached_once():
    row = SimpleNamespace(name="current", j=np.array([0, 2, 3]), weight=np.ones(3), uv=np.ones((3, 2)))
    hit = np.array([True, False, True])
    proof = SimpleNamespace(row=fit.subset(row, hit), keep=hit, scale=np.array([1.5, 1.2]))
    job = SimpleNamespace(data=[row])
    trial = fit.combine(job, {"a":proof})
    np.testing.assert_array_equal(trial.data[0].weight, [1.5, 1., 1.2])
    np.testing.assert_array_equal(row.weight, 1.)
    with pytest.raises(ValueError, match="duplicate"):
        fit.combine(job, {"a":proof, "b":proof})
    proof.row.j[0] += 1
    with pytest.raises(ValueError, match="shifted"):
        fit.combine(job, {"a":proof})
