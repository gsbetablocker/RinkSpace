"""Checks for the continuous, bounded physical profile experiment."""
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy import sparse

from rinkspace.session import ptz_rig_balance as rb


@dataclass(frozen=True)
class Camera:
    rig: np.ndarray
    time: np.ndarray
    ctrl: np.ndarray


def camera():
    rig = np.zeros(43)
    rig[37] = .015
    return Camera(rig, np.array([0., .02]), np.zeros((2, 3)))


def test_synthetic_probe_clock_isolated():
    c = camera()
    mid = np.array([.01])
    assert rb.probe_camera(c, mid, False).rig[37] == c.rig[37]
    p = rb.probe_camera(c, mid, True)
    assert p.rig[37] == 0. and p.time is mid
    assert c.rig[37] == .015 and len(c.time) == 2
    assert not np.shares_memory(c.rig, p.rig)


def test_recover_exact_controls_and_centimetres():
    job = NS(c=camera(), B=sparse.eye(6, format="csr")[:, :4], m=60.)
    d = np.linspace(-1., 2., rb.base.N)
    u = np.arange(4.)*.003
    trial = rb.base.moved(job.c, job.m, d, job.B, u)
    for actual, expected in zip(rb.state(job, trial), (d,u)):
        np.testing.assert_allclose(actual, expected, atol=1.e-12)
    with pytest.raises(ValueError, match="wrong control basis"):
        rb.state(job, replace(trial, ctrl=trial.ctrl+.002))


def test_one_readout_and_separate_shot_increments():
    jobs = [NS(v=NS(name=name), c=camera(), initial=(np.r_[-3., np.repeat(dx, 14)], np.zeros(3)))
            for dx, name in enumerate(("b", "a"))]
    cfg = dict(shared_sigma=[2.]*15, programme_sigma=[1.]*14, readout_seed_ms=15.)
    shared = np.r_[12., np.repeat(.25, 14)]
    maps, ref, _, offsets, x, _ = rb.start(jobs, cfg, shared)
    assert x[0] == 12. and ref[0] == 15.
    np.testing.assert_allclose(maps[1]@x-offsets[1], jobs[1].initial[0])
    with pytest.raises(ValueError, match="unmatched physical start"):
        rb.start(jobs, cfg, shared+1.)


def test_signed_profile_matches_dense_elimination(monkeypatch):
    # Two equations compete for the same control. Each material score must
    # include the profiled change in that control, with the correct sign.
    c = camera()
    B = sparse.eye(6, format="csr")[:, :1]
    data = [NS(name=k, j=np.array([i]), xyz=np.zeros((1, 3)), n=np.array([[1., 0.]]),
               uv=np.array([[u, 0.]]), weight=np.ones(1), g=None, fixed=np.array([False]))
            for i,(k,u) in enumerate([("archive", 2.), ("bands", -1.)])]
    a = np.array([1., 3.])
    d = np.array([2., 4.])

    def response(g, cam, j, xyz, n, m, basis):
        D = np.zeros((len(j), rb.base.N))
        D[:, 1] = d[j]
        return np.zeros_like(n), sparse.csr_matrix(a[j,None]), D

    monkeypatch.setattr(rb.base, "response", response)
    job = NS(c=c, B=B, m=1., data=data, anchor=sparse.eye(1), contours=[], aux=[])
    h,b,sol,pulls = rb.linearize(job, np.zeros(rb.base.N), np.zeros(1), "contour", detail=True)
    y = np.array([2., -1.])
    w = 1./np.hypot(1., y/3.)
    cross = a@(d*w)
    den = a@(a*w)+1.01
    expected = w*y*(d-a*cross/den)
    assert b[1] == pytest.approx(expected.sum())
    assert h[1,1] == pytest.approx(d@(w*d)-cross**2/den)
    assert sol[0,2] == pytest.approx(-cross/den)
    assert pulls["archive"][1] == pytest.approx(expected[0])
    assert pulls["bands"][1] == pytest.approx(expected[1])
    np.testing.assert_allclose(sum(pulls.values()), b)


def test_score_clusters_respect_pts_material_and_sign(monkeypatch):
    # Two independent materials, one timing boundary and a repeated observation.
    row = NS(j=np.array([0, 0, 1, 2]), pid=np.array([0, 1, 0, 0]), xyz=np.zeros((4, 3)),
             fixed=np.zeros(4, bool), weight=np.ones(4), n=np.tile([1.,0.], (4,1)),
             uv=np.tile([1.,0.], (4,1)), g=NS(paths={0:dict(label="a:1"),1:dict(label="b:1")}))
    job = NS(v=NS(w={"tb":[1, 12800]}), parent=NS(pts=np.array([37, 293, 2085], np.int64)),
             m=60., data=[row], B=None)
    monkeypatch.setattr(rb.base, "response", lambda *args:(
        np.zeros((4,2)), sparse.csr_matrix((4,1)), np.ones((4,rb.base.N))))
    def estimate():
        return rb.score_inflation(job, np.zeros((1,rb.base.N)), .16)
    k, blocks, n, ratios = estimate()
    assert blocks == 3 and n == 4 and k == pytest.approx(1.5)
    np.testing.assert_allclose(ratios, 1.5)
    row.uv[2,0] = -1.
    assert estimate()[0] == 1.


def test_replay_detects_changes_to_population_and_tail():
    r = dict(group="all", target="ice", n=2, shared_p95=1., shared_median=.5, pooled_p95=3.)
    row, = rb.rename([r])
    assert row["cluster_p95"] == 3.
    assert rb.comparison([row], [row], ("group","target")) == 1
    for change in (dict(n=3), dict(adaptive_median=.4), dict(adaptive_p95=1.001)):
        with pytest.raises(ValueError):
            rb.comparison([row], [dict(row, **change)], ("group","target"))


def test_physical_decomposition_partitions_all_columns():
    assert sorted(i for ix in rb.FAMILIES.values() for i in ix) == list(range(rb.base.N))


def test_print_and_rail_must_have_three_aligned_transitions():
    from rinkspace.review.ptz_rig_balance import paired_edges
    u = np.full((130, 70), 128, np.uint8)
    u[30:47] = 166
    u[80:] = 165
    assert paired_edges(u, [], 30, 32., 78.)[0] == "clip"
    reason, values = paired_edges(u, [], 30, 36., 78.)
    assert reason == "ok"
    np.testing.assert_allclose(values, [29.5, 46.5, 79.5], atol=.03)
    assert paired_edges(u, [(24,50,44,52)], 30, 36., 78.)[0] == "mask"
    assert paired_edges(u, None, 30, 32., 78.)[0] == "visibility"
    u[47:80] = 166
    assert paired_edges(u, [], 30, 36., 78.)[0] == "rising"


def test_profile_normalizes_per_shot_and_preserves_direction():
    from rinkspace.review.ptz_rig_balance import relative_profile
    a = [dict(name="a", station=u, working_mm=25.-30.*u) for u in (.2,.5,.8)]
    b = [dict(name="b", station=u, working_mm=27.-30.*u) for u in (.2,.5,.8)]
    np.testing.assert_allclose(relative_profile(a*12+b, "working"), [26.,-4.], atol=1.e-4)
    with pytest.raises(ValueError):
        relative_profile(a[:1], "working")


def test_gap_pairing_does_not_mix_clocks_or_shots():
    from rinkspace.review.ptz_rig_balance import paired, MODES
    def line(side, pts, name):
        values = {m+"_"+k:3.*side for m in MODES for k in ("gap","mm")}
        return dict(name=name, frame=pts//256, pts=pts, side=side, mount="test",
                    rail_gap=1., panel_gap=1., **values)
    batch = [line(s,t,k) for s,t,k in [(0,256,"a"), (1,512,"a"), (1,256,"b")]]
    assert not list(paired(batch*2, 1))
    end = line(1,256,"a")
    assert not list(paired(batch*2+[end], 1))
    row, = paired(batch*2+[end,end], 1)
    assert row["frame"] == 1 and row["working_gap"] == -3.


def test_shifted_contour_reprojects_at_original_column():
    from rinkspace.review.ptz_rig_balance import at_column
    class Field:
        core = None
        paths = {"k":{"kind":8}}

        def at(self, key, t):
            return np.c_[t,t*0.,t*0.], np.tile([1.,0.,0.], (len(t),1))

    class Projection:
        def project(self, core, j, xyz, jac):
            # Height moves x too, so keeping the original station gives a biased result.
            J = np.array([[50.,0.,10.],[0.,0.,-25.]])
            return dict(status=np.zeros(len(j)), uv=xyz@J.T, jacobian_xyz=np.tile(J, (len(j),1,1)))

    uv, dz, ok = at_column(Field(), Projection(), "k", np.array([.5]), np.array([0]),
                           np.array([25.]), 1., (0., 1., np.array([0.,100.])))
    assert ok[0]
    assert uv[0] == pytest.approx(-2.5*25./51.)
    assert dz[0] == pytest.approx(-.025*50./51.)
