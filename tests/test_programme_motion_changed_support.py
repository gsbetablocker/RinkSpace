"""A changed composite trajectory must never be labelled wholly unchanged."""
import numpy as np
import pytest

from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, clamped_cubic_knots
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_metadata, evaluate_curve
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail


@pytest.fixture
def support(tmp_path, monkeypatch):
    monkeypatch.setenv('RINKSPACE_DATA_ROOT', str(tmp_path))
    from experiments.skate_video_v1.programme_motion_followup import changed_support
    return changed_support


def packet(*, axial=False, detail=None):
    knots = clamped_cubic_knots(np.arange(6.))
    n = len(knots)-4
    rotation = np.broadcast_to(np.eye(3), (n, 22, 3, 3)).copy()
    chart = np.broadcast_to([0., 0., 0., 1.], (n-1, 22, 4))
    roll = (BoneAxialRotation(np.array([[1, 4, 7]]), np.array([[[0., 1., 0.], [0., 1., 0.]]]),
                             np.zeros((n, 1, 2))) if axial else None)
    curve = AbsoluteMotionCurve(knots, np.zeros((n, 3)), rotation, chart, roll, detail)
    return dict(absolute_knots=knots, absolute_position_controls=curve.position_controls,
                absolute_rotation_controls=rotation, **curve_metadata(curve)), curve


def test_same_values_and_metadata_keep_an_empty_mask(support):
    before, _ = packet(axial=True)
    before.update(csk_seconds=np.array([0., 1.]), csk_affected=np.ones((2, 2)),
                  fitted_hand_pose_seconds=np.array([0., 1.]), fitted_hand_pose_rotvec=np.zeros((2, 2, 15, 3)))
    after = {key: value.copy() for key, value in before.items()}
    after['review_note'] = np.array('metadata only')
    after['fitted_hand_pose_provenance_json'] = np.array('{"source": "metadata only"}')
    assert not support(before, after, [.2, 2.3, 4.8]).any()


@pytest.mark.parametrize('field', ['absolute_position_controls', 'axial_bone_angle_controls'])
def test_base_and_axial_controls_keep_local_spline_support(support, field):
    before, curve = packet(axial=True)
    after = {key: value.copy() for key, value in before.items()}
    after[field][2] += .1
    times = np.linspace(.01, 4.99, 41)
    expected = curve.basis_sparse(times)[:, [2]].getnnz(axis=1) > 0
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(support(before, after, times), expected)


def test_detail_change_is_reported_even_with_identical_base_controls(support):
    zero = np.zeros((3, 1, 3))
    changed = zero.copy()
    changed[1, 0, 0] = .2
    before, a = packet(detail=JointRotationDetail([4], [0., 2.5, 5.], zero))
    after, b = packet(detail=JointRotationDetail([4], [0., 2.5, 5.], changed))
    times = np.array([.1, 1.5, 2.5, 3.5, 4.9])
    assert abs(evaluate_curve(a, times)['rotations'] - evaluate_curve(b, times)['rotations']).max() > .19
    assert support(before, after, times).all()


@pytest.mark.parametrize("coordinate", range(17))
def test_shared_shape_and_mount_controls_affect_the_whole_clock(support, coordinate):
    before, _ = packet()
    before["x"] = np.zeros(20)
    after = dict(before, x=before["x"].copy())
    after["x"][coordinate] = .001
    assert support(before, after, [.2, 2.3, 4.8]).all()
    after["x"] = before["x"].copy()
    after["x"][18] = .01
    assert not support(before, after, [.2, 2.3, 4.8]).any()


@pytest.mark.parametrize('field,value', [
    ('csk_pelvis_offset_m', np.array([[0., 0., 0.], [.01, 0., 0.], [0., 0., 0.]])),
    ('fitted_hand_pose_rotvec', np.full((2, 2, 15, 3), .1)),
    ('fitted_programme_body_scale', np.array(.9)),
    ('relative_skate_rotation_controls', np.broadcast_to(np.eye(3), (4, 2, 3, 3)).copy()),
])
def test_extra_layer_addition_removal_and_changes_are_conservative(support, field, value):
    before, _ = packet()
    after = dict(before, **{field: value})
    times = [.2, 2.3, 4.8]
    assert support(before, after, times).all()
    assert support(after, before, times).all()
    altered = dict(after, **{field: value+.01})
    assert support(after, altered, times).all()
    assert not support(after, dict(after), times).any()


def test_added_or_removed_axial_and_detail_layers_are_not_unchanged(support):
    plain, _ = packet()
    roll, _ = packet(axial=True)
    detail, _ = packet(detail=JointRotationDetail([4], [0., 5.], np.zeros((2, 1, 3))))
    for extra in (roll, detail):
        assert support(plain, extra, [.2, 4.8]).all()
        assert support(extra, plain, [.2, 4.8]).all()
