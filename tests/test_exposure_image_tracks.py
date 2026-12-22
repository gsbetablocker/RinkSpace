"""Image-space tracking invariants. No 3D solver, CUDA or event assets."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from calibration.program_tracking.body_tracking import exposure_image_tracks as a


def test_motion_cut_resets_association_and_missing_intervals():
    cut = np.array([1, 0, 1, 0, 0], bool)
    cost = np.array([[0, 8], [2, 1], [3, 0], [4, 1], [0, 1]])
    transition = np.broadcast_to([[0, 99], [99, 0]], (4, 2, 2))
    assert a.viterbi(cost, transition, cut).tolist() == [0, 0, 1, 1, 1]
    assert list(a.runs([False, True, True, True, False], cut)) == [(1, 1), (2, 3)]
    assert list(a.runs([True]*5, cut)) == [(0, 1), (2, 4)]


def test_duplicate_exposure_mapping_requires_matching_shot(monkeypatch):
    from calibration.program_tracking.body_tracking import exposure_body_review as review
    monkeypatch.setattr(review, 'motion_output_schedule', lambda track: ({8: 0, 10: 1}, [0, 40]))
    t = SimpleNamespace(exposure_frame=np.array([8, 8, 10]), shot=np.array(['a', 'a', 'b']))
    src = SimpleNamespace(t=t, frame=np.array([8, 10]), shot=np.array(['a', 'b']))
    assert a.review_schedule(src)[0].tolist() == [0, 0, 1]
    t.shot[1] = 'b'
    with pytest.raises(AssertionError):
        a.review_schedule(src)


def test_source_timestamp_uses_native_tick_units():
    assert a.timecode(577010, [1, 1000]) == '09:37.010'
    assert a.timecode(90270, [1, 90000]) == '00:01.003'


def test_center_identity_separates_occlusion_and_visible_foot():
    src = SimpleNamespace(n=1, height=np.array([480]), cut=np.ones(1,bool))
    xy = np.array([[[321,710],[323,708]]])
    st = dict(visibility=np.array([['', 'hidden']]), front=np.array([-1]),
              match=np.ones((1,2,3)), stance_hint=np.array([[True,False]]),
              target=xy, reads=np.full((1,2,2,2),np.nan), checked=np.full((1,2,2),np.nan))
    obs = dict(center=xy, strength=np.ones((1,2,8))*.8, counts=np.full((1,2),30))
    status = a.boot_status(src,st,obs,np.array([['','']]))
    assert status[0,0] in (1,2) and status[0,1]==3


def test_line_following_same_blade_must_not_count_for_both_feet():
    src = SimpleNamespace(height=np.array([540]))
    z = np.array([[[[2.,2.],[60.,6.]], [[5.,3.],[58.,8.]]]])
    status = np.array([[1,4]])
    shared = a.seam_conflicts(src,z,status,np.array([[.9,.7]]),
                              np.ones_like(status),z.mean(2))
    assert shared.item() and status.tolist()==[[0,4]]


def test_direction_keeps_order_around_isolated_reversal_and_resets_at_cut():
    src = SimpleNamespace(n=5, height=np.full(5,500.), cut=np.array([1,0,0,1,0],bool))
    st = dict(person=np.zeros((5,23,3)),spin=np.zeros((5,2),bool),flight=np.zeros(5,bool))
    obs = dict(ankle=np.zeros((5,2,2)),strength=np.full((5,2,8),.62))
    z = np.tile([[18.,96.],[99.,94.]],(5,2,1,1))
    z[[1,3,4]]=z[[1,3,4],:,::-1]
    marks=np.zeros((5,2),bool)
    marks[[0,2,3]]=True
    status=np.ones((5,2),int)
    changes,_=a.direction(src,st,obs,z,status,status,marks)
    assert changes[:,0].tolist()==[False,True,False,False,False]
    assert (z[:3,:,0,0]<z[:3,:,1,0]).all()
    assert (z[3:,:,0,0]>z[3:,:,1,0]).all()


def test_finite_support_recovers_segment_when_tip_and_tail_collapse():
    heat=np.zeros((6,96,96),np.float32)
    cv2.line(heat[5],(27,63),(69,63),.9,3)
    old=np.array([[55.,126.],[56.,126.]])
    z,stats=a.line_cloud(heat,np.array([96.,99.]),np.array([0.,0.]),94.,old,np.array([60.,81.]))
    assert stats[1]>15 and abs(z[0,1]-z[1,1])<1.
    assert 72<a.norm(z[1]-z[0])<95


def test_flow_cycle_and_occluded_points():
    im=np.random.default_rng(577).integers(0,255,(192,192),dtype=np.uint8)
    pts=np.array([[50.,80.],[89.,69.],[120.,118.],[0.,1.]])
    shift=np.array([2.,-3.])
    q,w=a.pair_flow(im,np.roll(im,(-3,2),axis=(0,1)),pts,pts+shift)
    np.testing.assert_allclose(q[:3],(pts+shift)[:3],atol=.24)
    assert w[:3].min()>.75 and w[3]==0


def test_oversized_patch_is_not_published_as_a_tiny_boot_outline():
    source=SimpleNamespace(height=np.array([100.]))
    polygons=np.array([[0,0],[40,0],[40,41],[0,41],[5,5],[20,5],[20,18],[5,18]],np.float32)
    ob=dict(counts=np.array([[4,4]]),outline=polygons)
    boot=np.ones((1,2))
    center=np.array([[[19,21],[10,11]]],np.float32)
    counts,vertices=a.qualified_outlines(source,ob,boot,center)
    assert counts.tolist()==[[0,4]]
    np.testing.assert_array_equal(vertices,polygons[4:])


def test_reacquisition_log_never_continues_across_cuts(tmp_path):
    import csv
    src=SimpleNamespace(frame=np.arange(4),pts=np.arange(4)*40,cut=np.array([1,0,1,0],bool),
                        height=np.full(4,500.),shot=['a','a','b','b'],n=4,
                        t=SimpleNamespace(time_base=(1,1000)))
    tr=dict(boot=np.array([[1,1],[0,3],[1,0],[1,2]]),center=np.zeros((4,2,2)),
            body=np.zeros((4,17,3)),steel=np.zeros((4,2),int),
            counts=np.zeros((4,2),int),flow_conflict=np.zeros((4,2),bool))
    a.export_reacquisitions(src,tr,tmp_path)
    with (tmp_path/'reacquisitions.csv').open(encoding='utf-8-sig') as fp:
        rows=list(csv.DictReader(fp))
    assert [(r['frame'],r['foot']) for r in rows]==[('3','R')]
    assert 'blade_unresolved' in rows[0]['risk']


def test_end_on_turn_preserves_the_turn_without_using_its_short_axis_as_an_anchor():
    src=SimpleNamespace(height=np.full(3,500.),cut=np.array([True,False,False]))
    z=np.zeros((3,2,2,2))
    z[:,:,1,0]=[[90.,90.],[36.,85.],[-27.,-75.]]
    before=z.copy()
    flagged=a.ambiguous_direction(src,z,np.ones((3,2),int),np.full((3,2),.5))
    assert flagged.tolist()==[[False,False],[True,False],[True,False]]
    np.testing.assert_array_equal(before,z)


def test_direction_check_breaks_at_cuts_and_respects_independent_reads():
    src=SimpleNamespace(height=np.full(3,500.),cut=np.array([True,True,False]))
    z=np.zeros((3,2,2,2))
    z[:,:,1,0]=[[30.,35.],[-30.,35.],[-30.,35.]]
    status=np.array([[1,1],[1,4],[0,1]])
    confidence=np.array([[.6,.6],[.6,.01],[.1,.01]])
    flagged=a.ambiguous_direction(src,z,status,confidence)
    assert flagged.tolist()==[[False,False],[False,False],[False,True]]
