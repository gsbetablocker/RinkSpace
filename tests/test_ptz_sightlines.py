"""Source-only evidence and shared-camera fitting regressions."""

from types import SimpleNamespace

import numpy as np
from scipy import sparse

from rinkspace.review import ptz_sightlines as readout
from rinkspace.review import ptz_exposure_clock as clock
from rinkspace.session import ptz_sightlines as fit


def strips(n=30):
    sites = np.zeros((n, 12))
    sites[:, 4] = np.arange(n)*12
    sites[:, 8] = np.linspace(15., 26., n)
    sites[:, 9] = -55.
    planes = np.full((n, 2*readout.RADIUS+1, 3), 128., dtype="f")
    return sites, planes, np.arange(-readout.RADIUS, readout.RADIUS+1)


def test_faint_goal_requires_both_flanks_and_ice_pixel_scale():
    x, raw, u = strips()
    raw[:, :, 0] = 181. + u*.07 - 3.2*np.exp(-.5*((u-9.)/3.5)**2)
    use, shift, _, _ = readout.consensus(x, raw, readout.PAINT)
    assert use.sum() >= 25
    assert abs(np.median(shift[use])-9.) < 1.
    x[:, 9] = -3.
    assert readout.consensus(x, raw, readout.PAINT) is None
    x[:, 9] = -55.
    raw[:, :, 0] = 180.-4.*(u>5)
    assert readout.consensus(x, raw, readout.PAINT) is None


def test_near_lip_can_be_oblique_and_far_outside_the_old_search_band():
    x, raw, u = strips()
    x[:, 6:8] = [-.8, .6]
    raw[:, :, 0] = np.where(u>=-22, 136., 202.)
    raw[:, :, 1] += np.where(u>=-22, 8., 0.)
    use, shift, _, _ = readout.consensus(x, raw, readout.RAIL)
    assert use.all() and abs(np.median(shift)+22.5) < .6
    raw[:, :, 1] = 128.
    assert readout.consensus(x, raw, readout.RAIL) is None


def test_unilateral_visible_edge_cannot_vote_for_centre_or_invent_missing_frame(tmp_path):
    profiles = tmp_path/"profiles"
    profiles.mkdir()
    (tmp_path/"readings").mkdir()
    sites, raw, u = strips(64)
    theta = np.arange(len(sites))*np.pi/32.
    sites[:, 1:4] = [1, readout.LOGO, .5]
    sites[:, 6:8] = np.column_stack((np.cos(theta), np.sin(theta)))
    shift = 14.*np.cos(theta)
    inside = u[None, :] > shift[:, None]
    raw[:, :, 0] = np.where(inside, 120., 192.)
    raw[:, :, 2] += 10.*inside
    x = np.tile(sites, (6, 1))
    x[:, 0] = np.repeat(np.arange(6), len(sites))
    occluded = ((x[:, 0]>=3) & (x[:, 6]<0)) | (x[:, 0]==2)
    np.savez(profiles/"shot.npz", sites=x, yuv=np.tile(raw,(6,1,1)),
             blocked=occluded, pts=np.arange(6))
    readout.observations(tmp_path, "shot")
    with np.load(tmp_path/"readings"/"shot.npz") as result:
        assert not result["confirmed"].any()
        assert 2 not in result["scores"][:, 0]
    np.savez(profiles/"shot.npz", sites=x, yuv=np.tile(raw,(6,1,1)),
             blocked=np.zeros(len(x), bool), pts=np.arange(6))
    readout.observations(tmp_path, "shot")
    with np.load(tmp_path/"readings"/"shot.npz") as result:
        assert result["confirmed"].all() and result["confirmed"].size == 6
        np.testing.assert_allclose(result["scores"][:, 6], 14., atol=.6)


def test_schur_solution_matches_all_rows_in_one_system():
    rng = np.random.default_rng(19)
    A = sparse.csr_matrix(rng.normal(size=(50, 9)))
    R = rng.normal(size=(50, 4))
    target = rng.normal(size=50)
    w = rng.uniform(.01, 1., size=50)
    g = rng.normal(size=9)
    penalty = sparse.eye(9)*2.
    h, linear = fit.eliminate(A, R, w, target, penalty, g)
    step = np.linalg.solve(-h[:, 1:]+np.eye(4), h[:, 0])
    Y = np.c_[A.toarray(), R]
    full = np.linalg.solve(Y.T@(w[:, None]*Y)+np.diag([2.]*9+[1.]*4),
                           Y.T@(w*target)-np.r_[g, np.zeros(4)])
    np.testing.assert_allclose(np.r_[linear@np.r_[1.,step],step], full, atol=1.e-10)


def test_time_basis_row_clocks_and_joint_pan_tilt_zoom():
    base = SimpleNamespace(first=-.04, dt=.02, ctrl=np.zeros((12,3)))
    t = np.linspace(-.005, .143, 37)
    rng = np.random.default_rng(52)
    scale = rng.uniform(400., 5000., size=base.ctrl.shape)
    delta = rng.normal(size=base.ctrl.shape)
    J = rng.normal(size=(len(t),3))
    A = fit.design(base, scale, t, J)
    expected = (fit.curve.spline_basis(base,t)@(delta/scale)*J).sum(axis=1)
    np.testing.assert_allclose(A@delta.ravel(), expected, atol=1.e-12)


def test_image_steps_detect_double_interval_without_camera_input():
    xy = np.indices((8,6)).reshape(2,-1).T*[192.,128.]+[80.,100.]
    j = np.repeat(np.arange(13),len(xy))
    uv = np.tile(xy,(13,1))
    pairs = np.c_[uv,uv+np.where(j[:,None]==7,2.,1.)*[20.,1.]]
    v = fit.image_steps(j,pairs,14)
    hits = clock.classify(v,np.ones(13))
    np.testing.assert_array_equal(np.flatnonzero(hits.surge), [7])
    assert abs(hits.ratio[7]-2.)<1.e-6



def test_paired_edges_resolve_horizontal_motion_under_blur():
    from scipy.special import ndtr
    x = np.arange(1920.)
    y = np.arange(25)+95.
    im = np.tile(182.-70.*(ndtr((x-795.)/5.)-ndtr((x-878.)/5.)),(180,1)).astype(np.uint8)
    for nominal, side in ((813.,1),(896.,-1)):
        line = np.c_[np.full(25,nominal),y]
        hit = readout.upright_read(im,[],side,line)
        assert hit is not None and abs(hit[0]+18.) < .5
        assert readout.upright_read(im,[(770,80,920,140)],side,line) is None
        assert readout.upright_read(np.full_like(im,180),[],side,line) is None


def test_scale_adjustment_needs_two_distant_measured_prints_over_time():
    c = SimpleNamespace(pts=np.arange(90))
    a = dict(frame=np.repeat(np.arange(90),40),origin=np.full(3600,readout.LOGO),
             uv=np.full((3600,2),340.))
    r = np.zeros((4,10))
    r[:,0] = np.arange(4)
    r[:,[4,6,7,8]] = [1600.,-15.,42.,20.]
    assert not fit.panel_windows(a,c,r[:1]).any()
    active = fit.panel_windows(a,c,r)
    assert active[0] and not active[-1]
    r[:,4] = 610.
    assert not fit.panel_windows(a,c,r).any()


def test_ambiguous_bands_require_consistent_neighbours():
    m = np.zeros((6,23))
    m[:,0] = [0,2,3,4,5,6]
    m[:,1] = [1,1,1,1,2,1]
    m[:,2] = [0,4,4,4,4,1]
    m[:,3] = 19
    m[:,9] = 230.
    m[:,12] = [20.,21.,22.,-11.,21.,21.]
    q = fit.band_samples(m)
    np.testing.assert_array_equal(q[:,0],[0,2,3])
    assert q[0,-1]==1. and np.all(q[1:,-1]<1.)


def test_material_guard_preserves_clear_rows_and_freezes_unaffected_controls():
    a = dict(frame=np.zeros(8,int),origin=np.full(8,readout.RAIL),path=np.zeros(8,int),
             family=np.full(8,3),fixed=np.zeros(8,bool))
    mat = sparse.csr_matrix(np.tile([1.,0.],(8,1)))
    out = fit.protect_materials(sparse.eye(2),np.array([8.,-3.]),np.array([True,False]),mat,
                                np.zeros(8),np.zeros(8),a,np.array([False]))
    assert 0.<out[0]<4. and out[1]==0.



def test_depth_bracket_needs_both_stripes_and_no_extrapolation():
    lines = [(300., 3.), (505., -2.)]
    assert readout.between_stripes(lines[:1], 210., 417.) is None
    assert readout.between_stripes(lines, 210., 302.) is None
    assert readout.between_stripes(lines[::-1], 210., 403.) == (210., 403., .5, .5)


def test_dark_band_midpoint_in_blurred_bright_ice():
    from scipy.special import ndtr
    x = np.arange(-20., 21.)
    ink = ndtr((x+.75)/1.8)-ndtr((x-6.25)/1.8)
    profiles = np.tile(191.+.06*x-6.*ink, (28,1))
    profiles[:4] = np.nan
    hit = readout.stripe_centre(profiles)
    assert hit is not None and abs(hit[0]-2.75)<.15
    assert readout.stripe_centre(np.tile(187.+.04*x,(20,1))) is None
    assert readout.stripe_centre(profiles[:14]) is None


def test_depth_step_guards_near_threshold_materials_and_cut_support():
    rows = sparse.csr_matrix(np.tile([1.,0.,0.],(8,1)))
    delta = fit.bounded_contact_step(sparse.eye(3), np.array([3.,-2.,6.]), rows,
        np.full(8,-3.6),np.zeros(8,int),np.zeros(8,int),np.array([True,True,False]),
        np.ones(8,bool),sparse.csr_matrix([[0.,1.,0.]]))
    np.testing.assert_allclose(delta, [.33,-1.1,0.], atol=.0001)


def test_depth_step_keeps_individual_inliers_even_when_material_median_is_safe():
    # First bound limits x. Moving along x+y then activates the second bound.
    rows = sparse.csr_matrix([[1.,0.],[0.,1.]]+[[0.,0.]]*6)
    H = sparse.csr_matrix([[2.,1.],[1.,2.]])
    delta = fit.bounded_contact_step(H, np.array([4.,2.]), rows,
        np.array([-3.8,-3.6]+[.1]*6),np.zeros(8,int),np.zeros(8,int),
        np.ones(2,bool),np.ones(8,bool),None)
    np.testing.assert_allclose(delta, [.198,.398], atol=.0001)


def test_one_marginal_print_edge_constrains_only_its_own_spline_support():
    delta = fit.bounded_contact_step(sparse.eye(3),np.array([1.,-1.,.6]),
        sparse.csr_matrix((1,3)),np.zeros(1),np.zeros(1,int),np.zeros(1,int),
        np.ones(3,bool),np.ones(1,bool),sparse.eye(3,format="csr"),
        np.array([-3.92,3.91,0.]))
    np.testing.assert_allclose(delta, [.02,-.03,.6],atol=.0001)
