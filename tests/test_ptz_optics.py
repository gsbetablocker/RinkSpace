"""Portable checks for physical camera interventions and paired reporting."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review.ptz_optics_limits import envelope, support
from rinkspace.review.ptz_optics_summary import compare_views, incidents
from rinkspace.session.ptz_optics import (CHART, PHYSICAL, OpticalShot, balance, verified)
from rinkspace.session.ptz_optics_fit import information, profile, responses


def rig():
    r = np.zeros(43)
    r[24] = 5000.
    r[26:31] = [965., 550., .01, 8., -7.]
    r[37:39] = [.012, np.log(4100.)]
    return r


def test_weights_conserve_one_frame_at_a_time_and_leave_other_materials_untouched():
    frames = np.repeat([0,1,2,3], 3)
    w = np.array([1., 10., 1.5, 4., 2., 1., .05, 5., 1., 1., 1., 2., .7])
    near = np.tile([True,False,False], 4)
    far = np.tile([False,True,False], 4)
    far[-2] = False
    new, mass, factor = balance(w, frames, near, far, 5)
    np.testing.assert_allclose(mass.sum(axis=1), (mass*factor**2).sum(axis=1))
    assert new[0] == 3.
    assert new[3] == pytest.approx(np.sqrt(10.))
    assert new[4] == pytest.approx(new[3])
    np.testing.assert_array_equal(new[6:], w[6:])
    np.testing.assert_array_equal(new[[2,5]], w[[2,5]])
    with pytest.raises(ValueError):
        balance(w, frames, near, near, 5)


def test_chart_moves_only_the_requested_group_and_preserves_normalization():
    @dataclass
    class Camera:
        rig: np.ndarray
    c = Camera(rig())
    shot = SimpleNamespace(cm=6000.)
    result = OpticalShot.moved(shot, c, np.arange(1.,13.))
    assert list(CHART) == [13,14,20,21,22,23,24,25,27,28,29,30]
    np.testing.assert_array_equal(PHYSICAL, [22,23,31,32,33,34,35,36,39,40,41,42])
    np.testing.assert_allclose((result.rig-c.rig)[PHYSICAL], [1/6000,2/6000,*range(3,13)])
    np.testing.assert_array_equal(np.delete(result.rig, PHYSICAL), np.delete(c.rig, PHYSICAL))
    np.testing.assert_array_equal(c.rig, rig())


def test_zoom_response_matches_brown_formula_with_wide_hinge_and_aspect():
    r = rig()
    logf = np.log([2000., 5000., 10000.])
    p, d = responses(r, logf)
    np.testing.assert_array_equal(p[1], 0.)
    assert not d[25:,:,6:].any()
    dx = np.linspace(.1, 1., 10)
    for j, t in enumerate(logf):
        z = t-np.log(r[24])
        fx, fy = np.exp(t+np.array([1,-1])*r[28]/2)
        x, y = (1919-r[26]-z*r[29])/fx, (1079-r[27]-z*r[30])/fy
        k1,k2,p1,p2 = np.r_[dx[0]+z*dx[1], dx[2]+z*dx[3], dx[4:6]]+max(r[38]-t,0.)**2*dx[6:]
        rr = x*x+y*y
        a = k1*rr+k2*rr**2
        uv = [fx*(x*a+2*p1*x*y+p2*(rr+2*x*x)), fy*(y*a+p1*(rr+2*y*y)+2*p2*x*y)]
        np.testing.assert_allclose(d[25*j+24]@dx, uv)


@pytest.mark.parametrize("do_p,do_l", [(False, False), (False, True), (True, False), (True, True)])
def test_factorial_blocks_and_linear_relaxation(do_p, do_l):
    r = rig()
    focal = np.array([1600., 15500.])
    a, b = responses(r, np.linspace(*np.log(focal), 65))
    g = np.arange(1., 13.)*500
    x = profile(np.eye(12), g, 300, a, b, do_p, do_l)
    assert bool(x[:2].any()) == do_p
    assert bool(x[2:].any()) == do_l
    assert np.max(abs(a@x[:2])) <= 8.00001
    assert np.linalg.norm(b@x[2:], axis=1).max() <= 8.00001
    scale, m, n = envelope(r, focal)
    sensitivity = scale*g
    assert abs(g@x) <= support(sensitivity[:2], m)+support(sensitivity[2:], n)+1.e-5


def test_no_wide_information_does_not_create_a_wide_change():
    r = rig()
    a, b = responses(r, np.log([5000.,7500.]))
    x = profile(np.eye(12), np.ones(12), 800, a, b, True, True)
    assert not x[8:].any()
    info = information(np.diag([1.,1.,1.]+[0.]*9), 2*np.eye(12))
    assert info["rank"] == 3
    np.testing.assert_allclose(info["retained_ptz_lens"], [.5,.5])


def test_paired_comparison_does_not_mix_programmes_and_counts_shots():
    rows = [dict(programme=p, shot=s, layer="inner", model="trial", mount=m, dx=x, dy=0., common=ok)
            for p,s,m,x,ok in [("a","1","a",1,True), ("a","1","a",1,True), ("a","2","a",7,True),
                               ("a","3","b",3,True), ("b","4","b",40,False)]]
    _, pairs = compare_views(rows)
    assert {r["programme"] for r in pairs} == {"a","all"}
    assert all(r["distance"] == 2 and r["equal_shot_distance"] == 1 for r in pairs)


def test_guard_unions_overlapping_hits_separately_for_each_reference():
    runs = [dict(programme="a", shot="s", model="lens", reference="baseline", first_index=i, n=6)
            for i in (1,3)]
    result = {r["reference"]:r for r in incidents(runs, []) if r["model"]=="lens"}
    assert result["baseline"]["frames"] == 8
    assert result["recovered"]["frames"] == 0


def test_resume_checks_the_recorded_hash(tmp_path):
    (tmp_path/"output").write_bytes(b"changed")
    assert not verified(tmp_path, {"output":"invalid"})
    assert not verified(tmp_path, {"missing":"invalid"})


def test_dashboard_keeps_unobserved_pairs_missing_and_escapes_labels(tmp_path):
    from rinkspace.review.ptz_optics_report import KEYS, MODELS
    from rinkspace.review.ptz_optics_summary import dashboard
    stats = {k:{p:[None]*len(MODELS) for p in ("p50","p95")} for k in KEYS}
    result = dict(counts=dict(shots=1, frames=10, rows=100), tables=dict(all=stats, near_sparse=stats),
                  stop={"cost_progress_stagnation_without_convergence":8}, outcomes=incidents([], []), pairs=[])
    row = dict(programme="A<B", shot="S", start_time="00:01.000", axis="left", hits=10,
               **{name:20. for name in MODELS})
    dashboard(tmp_path, result, [row], [dict(optimistic=15.)])
    html = (tmp_path/"index.html").read_text("utf8")
    assert "A&lt;B" in html and "—" in html and "None" not in html
    assert "8 次求解" in html and "15.00" in html
