import numpy as np
import pytest

from calibration.program_tracking.body_tracking import exposure_contact_review as cr


def views(motion):
    n = len(motion)
    return dict(frame=np.arange(n)+15, pts=np.arange(n)*40+500,
                motion_index=np.asarray(motion), phase=np.full(n, 'turn', 'U15'),
                phase_cn=np.full(n, '转向', 'U10'), phase_break=np.zeros(n, bool),
                role_hint=np.full((n, 2), -1, np.int8), **{
                    k:np.zeros((n,2),bool) for k in ('contact','knee','held','pick')})


def note(i, code='01', who='R'):
    return dict(frame_range=[15+i]*2, pts_range=[500+40*i]*2, action='cross',
                contact=code, load=who)


def solve(y, decisions=(), conflict=None):
    shape = y['role_hint'].shape
    cr.decode(y, np.zeros(shape) if conflict is None else conflict, np.ones(shape, bool), decisions)


def test_two_views_use_one_choice_even_if_source_time_moves_backwards():
    y = views([0, 1, 2, 1, 2, 3])
    y['role_hint'][:] = [1, 0]
    solve(y, [note(3)])
    np.testing.assert_array_equal(y['role_hint'][[1,3]], [[0,1],[0,1]])
    assert y['load_side'][1] == y['load_side'][3] == 'R'
    assert y['prior_role'][1,0] == 1


def test_conflicting_instructions_cannot_be_resolved_by_camera_order():
    y = views([0, 1, 1, 2])
    with pytest.raises(ValueError, match='Overlapping'):
        solve(y, [note(1),note(2,'10','L')])


def test_unknown_is_neither_a_lift_nor_a_ground_lock():
    y = views(range(7))
    y['role_hint'][:] = [0,1]
    solve(y, [note(3,'1?','L')])
    np.testing.assert_array_equal(y['role_hint'][3], [1,-1])
    assert y['load_side'][3] == 'L'


def test_clear_swing_changes_support_without_a_fitted_pose():
    y = views(range(12))
    evidence = np.zeros((12,2))
    evidence[:6,1] = 2.
    evidence[6:,0] = 2.
    solve(y, conflict=evidence)
    assert y['load_side'][3] == 'L'
    assert y['load_side'][9] == 'R'


def test_two_feet_can_touch_with_only_one_main_support():
    y = views(range(6))
    solve(y, [note(2, '11', 'L')])
    np.testing.assert_array_equal(y['role_hint'][2], [1,1])
    assert y['load_side'][2] == 'L'


def test_flight_boundaries_and_separate_knee_and_grasp_contacts():
    y = views(range(12))
    events = {'flights':[dict(takeoff_pts=[540,580], landing_pts=[700,740],
                              takeoff_foot='L', landing_foot='R')]}
    cr.set_flights(y, events)
    y['phase'][7] = 'knee_slide'
    y['knee'][7, 1] = True
    y['contact'][7, 0] = True
    y['held'][8, 0] = True
    solve(y)
    assert y['flight_bracket'].sum() == 2
    assert (y['role_hint'][2:6]==0).all()
    np.testing.assert_array_equal(y['role_hint'][7], [1,-1])
    np.testing.assert_array_equal(y['role_hint'][8], [0,1])


def test_partial_edge_does_not_create_endpoints_or_use_a_flat_patch():
    gray = np.zeros((25, 40), np.uint8)
    gray[:, :23] = 230
    edge = cr.boundary(gray, [16, 2, 32, 24], 1)
    assert np.all(np.abs(edge-23)<=2)
    with pytest.raises(ValueError, match='Indistinct'):
        cr.boundary(gray, [6, 2, 13, 24], 1)


def test_direction_review_reorders_without_creating_an_observation():
    y = views(range(3))
    y.update(motion_origin=np.ones((3,2),int), motion_ordered=np.ones((3,2),bool),
             motion_blade=np.tile([[5.,2.], [8.,3.]], (3,2,1,1)),
             direction_score=np.ones((3,2)), manual_check=np.zeros((3,2),bool))
    y['direction_score'][1,0] = .2
    raw = y['motion_blade'].copy()
    row = dict(note(1), foot='R', mode='toe_left')
    cr.resolve_order(y,[row,dict(note(2), foot='L', mode='unresolved')])
    np.testing.assert_array_equal(y['order_decision'], [[0,0],[1,3],[2,0]])
    np.testing.assert_array_equal(y['motion_ordered'], [[1,1],[0,1],[0,1]])
    np.testing.assert_array_equal(y['motion_blade'][1,1], raw[1,1,::-1])
    np.testing.assert_array_equal(y['motion_blade'][:,0], raw[:,0])
    y['motion_origin'][1,1] = 0
    with pytest.raises(ValueError, match='visible'):
        cr.resolve_order(y,[row])


def test_partial_boot_replaces_only_shared_foreground_samples():
    y = views([0])
    y.update(boot=np.array([[1,3]]), counts=np.array([[4,0]]),
             outline=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]),
             scans=np.array([[0,1,0,2,1],[0,1,1,2,1]]))
    cr.split_outlines(y, [dict(note(0), back='R', exterior=[1,0,1],
                               shared_box=[.5,-1,1.5,2])])
    np.testing.assert_array_equal(y['a2_boot'], [[1,3]])
    np.testing.assert_array_equal(y['boot'], [[2,2]])
    np.testing.assert_array_equal(y['counts'], [[2,2]])
    np.testing.assert_array_equal(y['outline'], [[0,1],[0,0],[2,0],[2,1]])


def test_support_change_invalidates_propagation_but_keeps_read_points():
    y = views(range(2))
    y.update(point_radius=np.full((2,2), 6.), read_radius=np.zeros((2,2)),
             support_point=np.ones((2,2,2)))
    y['role_hint'][:] = [[1,0],[-1,0]]
    y['read_radius'][1,1] = 6.
    cr.retire_inferred_points(y)
    np.testing.assert_array_equal(y['retired_point'], [[False,True],[True,False]])
    np.testing.assert_array_equal(y['point_radius'], [[6.,0.],[0.,6.]])
    assert np.isnan(y['support_point'][0,1]).all()
    assert np.isfinite(y['support_point'][1,1]).all()


def test_end_on_read_replaces_weak_line_and_rejects_doubling_up():
    y = views([0])
    y.update(motion_origin=np.array([[1,2]]), motion_ordered=np.ones((1,2),bool),
             motion_blade=np.ones((1,2,2,2)), merged=np.array([False]),
             point_radius=np.zeros((1,2)), read_radius=np.zeros((1,2)),
             support_point=np.zeros((1,2,2)), read_point=np.zeros((1,2,2)))
    row = dict(note(0),foot='R',xy=[50,42],radius=7)
    cr.review_points(y,[row])
    assert y['motion_origin'][0,1] == 0 and y['a2_motion_origin'][0,1] == 2
    assert np.isnan(y['motion_blade'][0,1]).all() and not y['motion_ordered'][0,1]
    np.testing.assert_array_equal(y['support_point'][0,1],row['xy'])
    with pytest.raises(ValueError, match='ambiguous'):
        cr.review_points(y,[dict(row,foot='L')])
