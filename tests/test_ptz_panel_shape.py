"""Control the geometry, signs, missing-data handling and comparisons in panel review."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_panel_shape as read
from rinkspace.session import ptz_panel_shape as fit


def rectangular():
    return read.Plane(np.array([7.,.9]), np.array([[-5.,-.04],[.006,-.75]]))


def test_panel_vertices_and_inverted_axis_are_explicit():
    plane = rectangular()
    xy = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    vertices = plane.coords(xy)
    paths = {"print_instance/P::T."+suffix:dict(kind=8, vertices=vertices[ids])
             for suffix,ids in (("top_edge",[0,1]),("right_vertical",[1,2]),("left_vertical",[3,0]))}
    g = SimpleNamespace(paths=paths)
    found = read.Plane.create(g,"P")
    np.testing.assert_allclose(found.local(vertices),xy,atol=1.e-10)
    paths["print_instance/P::T.left_vertical"]["vertices"][0,0] += .03
    with pytest.raises(ValueError,match="rectangular"):
        read.Plane.create(g,"P")


def test_visibility_sample_never_bridges_missing_runs_or_reuses_exposures():
    visible = np.array([[1,0],[1,1],[0,1],[0,0],[1,0],[1,0],[1,1]],bool)
    np.testing.assert_array_equal(read.select(visible,2),[0,1,4,6])
    np.testing.assert_array_equal(read.select(visible,1),[0,1,2,4,5,6])


def test_separate_luma_and_chroma_transitions_with_opposite_polarities():
    t = np.arange(-32,33)
    raw = np.array([80+70*(t>=2),180-80*(t>=-2),100+60*(t>=1)],np.uint8)
    data = dict(raw=raw[None],safe=np.array([[True,True,False]]),
                chroma=np.stack([np.array([160-30*(t>=5),120+30*(t>=-5),160-30*(t>=2)])]*2,1)[None])
    pattern = ({"right":slice(0,1),"left":slice(1,3)},None,np.zeros(3,int),np.array([1,-1,-1]),None)
    y,cb = read.read_sections(data,pattern,np.full((1,3,3),.2),dict(seams_m={},silhouettes={}))
    np.testing.assert_allclose(y[0,:2],[1.5,-2.5],atol=.05)
    np.testing.assert_allclose(cb[0,:2],[4.5,-5.5],atol=.05)
    assert np.isnan(y[0,2]) and np.isnan(cb[0,2])


def test_rival_seam_and_competing_edge_do_not_register():
    x = np.arange(-32,33)
    p = 100-44*np.exp(-.5*(x/2.)**2)
    raw = np.stack([p,np.roll(p,9)+np.roll(p,-9)])
    y = read.peak(raw,np.ones(2,bool),np.zeros(2),20.,4.,3.,valley=True)
    assert abs(y[0]) < .1 and np.isnan(y[1])
    edge = np.where((x < -10) | ((x>0)&(x<=10)),70.,120.)
    assert np.isnan(read.peak(edge[None],np.ones(1,bool),np.ones(1),18.,1.,8.)[0])


def test_robust_panel_drift_keeps_direction_and_rejects_short_spans():
    t = np.linspace(.1,.9,17)
    pixel = 200.+150.*t
    offset = 3.+4.*t
    offset[6] += 5
    stats,live = read.statistics(pixel,t,offset,offset/.2,70.,9)
    assert 6 not in live and stats["n"]==16
    assert stats["slope"]==pytest.approx(4./150.*1000.)
    assert stats["full_mm"]==pytest.approx(20.)
    assert read.statistics(pixel*.5,t,offset,offset/.2,70.,9) is None


def test_surface_hypotheses_and_rigid_distances():
    plane = rectangular()
    xy = np.array([[0.,0.],[0.,1.],[.6,.5],[1.,0.],[1.,1.]])
    sz = plane.coords(xy)
    model = dict(bracket=[.1,.2],left=[-6.,-2.],right=[25.,30.],
                 height_mm=750.,rigid=[3.,1.,2.])
    for mode in ("uniform","local","taper","depth"):
        np.testing.assert_allclose(fit.movement(plane,sz,1.,model,mode)[2],0.,atol=1.e-10)
    q = fit.movement(plane,sz,1.,model,"local")
    np.testing.assert_allclose(q[[1,4],0]-q[[0,3],0],[-6.,25.])
    z = fit.movement(plane,sz,1.,model,"depth")
    np.testing.assert_allclose(z[[1,4],2]-z[[0,3],2],[-2.,30.])
    np.testing.assert_allclose(z[:,:2],0.)
    moved = sz-.001*fit.movement(plane,sz,1.,model,"rigid")[:,:2]
    for a in (sz,moved):
        assert np.linalg.norm(a[4]-a[0])==pytest.approx(np.linalg.norm(sz[4]-sz[0]))


def test_twin_matches_use_motion_and_scale_only_once():
    def record(panel,pts,speed,slope,pitch=.2):
        return dict(feature="right",panel=panel,pts=pts,name=panel,mount="low",fraction=.8,
                    span=110.,speed=speed,slope=slope,mm=1.,full_mm=.5*slope,pitch=pitch)
    rows = [record("A",1,4,3),record("A",2,3,7),record("B",3,3,42),
            record("B",4,-4,3),record("B",5,4,3,pitch=.3)]
    pairs = list(fit.matched(rows,dict(instance="A",twin="B",silhouettes={})))
    assert len(pairs)==1 and pairs[0]["pts"]==2 and pairs[0]["twin_pts"]==3


def test_simultaneous_requires_same_source_clock_and_panel():
    r = dict(panel="P",name="a",mount="side",pts=20,feature="left",mm=3.,slope=4.,full_mm=2.)
    s = dict(r,feature="right",slope=10.,full_mm=6.)
    assert not list(fit.simultaneous([r,dict(s,pts=21),dict(s,name="b"),dict(s,panel="Q")],[]))
    pair, = fit.simultaneous([r,s],[])
    assert pair["delta"]==6. and pair["mm"]==4.


def test_join_blue_step_requires_both_channels_and_visibility():
    from rinkspace.review import ptz_panel_join as join

    strips = np.full((25, 3, 65), 128, dtype="B")
    strips[:, 0, 36:] = 72
    assert np.isnan(join.blue_step(strips, True)[0])
    strips[:, 1, 36:] = 151
    assert np.isnan(join.blue_step(strips, False)[0])
    x, n = join.blue_step(strips, True)
    assert n == 25 and x == pytest.approx(3.5, abs=.05)
    strips[:, 1, 36:] = 128
    strips[:, 1, 26:] = 151
    assert np.isnan(join.blue_step(strips, True)[0])


def test_join_missing_white_and_continuous_slope_do_not_invent_breaks():
    from rinkspace.review import ptz_panel_join as join

    assert np.isnan(join.consensus(np.array([3., np.nan, 9.]), 2))
    x = np.arange(-24., 25.)
    assert join.step_change(x*.02, 0.) == pytest.approx(0., abs=1.e-10)
    assert join.step_change(x*.02-1.2*(x > 0), 0.) == pytest.approx(-1.2)
    assert np.isnan(join.step_change(x, np.nan))
    assert np.isnan(join.step_change(np.where(x < 0, np.nan, x), 0.))


def test_seam_comparison_uses_one_exposure_and_print_rotation():
    from rinkspace.review import ptz_panel_join as join

    sample = dict(name="s", pg="p", mount="q", pts=42, frame=4, speed=0., lower_cap_mm=24.)
    edges = [dict(name="s", pts=42, panel="P", feature="qr_right", full_mm=30.),
             dict(name="s", pts=43, panel="P", feature="qr_left", full_mm=43.)]
    matched, = join.matched([sample], edges, rectangular(), 1., 1., {"instance":"P"},
                            {"heights_m":[[], [.09, .10, .11]]})
    assert matched["equivalent_mm"] == pytest.approx(26.)
    assert matched["qr_right_delta"] == pytest.approx(4.) and "qr_left" not in matched


def test_qr_width_estimator_recovers_blur_and_opposing_displacements():
    from scipy.ndimage import uniform_filter1d
    from rinkspace.review import ptz_panel_join as join

    t = np.arange(-32., 33.)
    sharp = np.where(t < 0, 55., np.where(t < 6, 187., 98.+48.*np.cos(.7*t)))
    sharp = np.tile(sharp, (17, 1))
    target = uniform_filter1d(sharp, 13, axis=1, mode="nearest")*1.2+8.
    for dx in (-4, 5):
        move, width, score, valid = join.register_side(sharp, target, 1., dx)
        assert valid and width == 13 and score > .9999
        np.testing.assert_allclose(move, dx, atol=.1)
    assert not join.register_side(sharp, target*0., 1.)[-1]


def test_upright_contrast_has_one_vote_per_side_and_exposure():
    from rinkspace.session import ptz_panel_join as join

    row = SimpleNamespace(part=np.repeat(["qr_left", "qr_left", "qr_right", "bottom"], 4),
                          j=np.repeat([1, 2, 1, 1], 4), uv=np.c_[np.zeros(16), np.tile([1., 3., 4., 7.], 4)])
    A = join.incidence(row)
    assert A.shape == (3, 16)
    np.testing.assert_allclose(A@np.repeat([6., -11., 2., 42.], 4), 0., atol=1.e-12)
    np.testing.assert_allclose(A@row.uv[:, 1], 6.)


def test_join_qr_labels_follow_order_in_each_edition():
    from rinkspace.session import ptz_panel_join as join

    vertices = [[2., 2.], [1., 2.], [1., 1.], [2., 1.], [2., 2.]]
    name = "p::q.frame"
    g = SimpleNamespace(keys=[name], paths={name:dict(vertices=vertices, knots=np.linspace(0., 1., 5))})
    z, part = join.locations(g, np.zeros(4, int), np.arange(.125, 1., .25), {"frame":"f.frame"})
    assert list(part) == ["qr_top", "qr_right", "qr_bottom", "qr_left"]
    np.testing.assert_allclose(z[:, 0], [1.5, 1., 1.5, 2.])


def test_join_split_is_continuous_and_vanishes_at_half_height():
    from rinkspace.session import ptz_panel_join as join

    p = rectangular()
    coords = p.coords(np.array([[0., 1.], [.2, 1.], [1., 1.], [1., .5]]))
    a = join.offsets(p, coords, 1., dict(seams_m={"join":1.}), dict(seam="join", transition_half_m=.2))
    x = np.zeros(len(join.PARAMS))
    x[2:4] = [-10., 20.]
    np.testing.assert_allclose((a@x)[:, 0]*1000., [-5., 2.5, 10., 0.], atol=1.e-10)
    np.testing.assert_allclose((a@x)[:, 1:], 0.)


def test_joint_panel_elimination_equals_direct_system_without_double_counting():
    from scipy.sparse import csr_matrix
    from rinkspace.session import ptz_panel_join as join

    rng = np.random.default_rng(123)
    n = len(join.PARAMS)
    A, D = rng.normal(size=(20, 3)), rng.normal(size=(20, n))
    E, F = rng.normal(size=(9, 3)), rng.normal(size=(9, n))
    y, z = rng.normal(size=20), rng.normal(size=9)
    K = 2.*A.T@A+np.eye(3)
    block = join.eliminate(csr_matrix(K), [(csr_matrix(A), D, y, np.ones(20))], (csr_matrix(E), F, z), 1.)
    w = 1./np.hypot(1., z/2.)
    joint = np.block([[K, A.T@D], [D.T@A, D.T@D]])
    H = np.c_[E, F]
    direct = np.linalg.solve(joint+H.T@(H*w[:, None]), np.r_[np.zeros(3), D.T@y]+H.T@(w*z))
    scene = np.linalg.solve(block["Q"], block["rhs"])
    ctrl = block["response"]@np.r_[1., scene]
    np.testing.assert_allclose(np.r_[ctrl, scene], direct, atol=1.e-10)
