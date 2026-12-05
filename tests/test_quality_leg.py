import numpy as np
from importlib import import_module, util

MODULE = 'calibration.program_tracking.body_tracking.quality_leg'


def test_source_guard_blocks_any_exposure_in_a_material_track():
    assert util.find_spec(MODULE) is not None, 'need a source-isolated leg proposal'
    mod = import_module(MODULE)
    pts = np.arange(12) * 256
    reserved = mod.reserved_mask(pts, ['s01'] * len(pts), {'windows': [dict(shot='s01', protect_first_pts=768, protect_last_pts=1280)]})
    assert np.flatnonzero(reserved).tolist() == [3, 4, 5]
    assert mod.track_allowed(~reserved, [2, 4, 6, 7, 9], [1, 1, 2, 5, 2]).tolist() == [True, False, False, False, True]


def test_cubic_controls_leave_a_constant_correction_constant():
    mod = import_module(MODULE)
    assert hasattr(mod, 'spline_basis'), 'trajectory needs shared smooth control support'
    ix, wt = mod.spline_basis(np.arange(12, dtype=float)*.02, .08)
    np.testing.assert_allclose(wt.sum(1), 1)
    assert np.all(wt >= 0) and ix.shape == (12, 4)


def test_lateral_shell_mapping_preserves_an_edge_material_not_a_cuff_point():
    name = MODULE + '_evidence'
    assert util.find_spec(name) is not None, 'need bound exposed material'
    rng=np.random.default_rng(42); shell=rng.normal(size=(14,3)); f=.26
    ids,w = import_module(name).edge_map(shell, ((1-f)*shell[2]+f*shell[8])[None])
    np.testing.assert_allclose((shell[ids]*w[...,None]).sum(1),(1-f)*shell[2:3]+f*shell[8:9],atol=2e-6)


def test_review_reports_one_union_per_clock_with_resolved_and_new():
    name=MODULE+'_review'
    assert util.find_spec(name) is not None, 'need paired union denominators'
    old=np.array([[-.03,-.04],[0,0],[.004,-.01]])
    new=np.array([[-.01,0],[-.08,-.05],[.02,0]])
    assert import_module(name).union_counts(old,new,.02)==dict(before=1,after=1,new=1,resolved=1,n=3)


def test_cut_seed_levels_a_blade_without_anatomical_flip():
    name=MODULE+'_cut'
    assert util.find_spec(name) is not None, 'need a direction-changing source-driven cut fit'
    r=import_module(name).level_seed(np.array([[.4,.3,.5],[.4,.3,0.]]))
    out=(r@np.array([[.4,.3,.5],[.4,.3,0.]])[...,None])[...,0]
    np.testing.assert_allclose(out[:,2],0,atol=1e-12);assert np.all(out[:,:2]>0)
    np.testing.assert_allclose(r[1],np.eye(3),atol=1e-12)
