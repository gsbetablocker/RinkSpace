"""Spline-only continuation must not discard a fitted programme's other layers."""
from types import SimpleNamespace

import numpy as np
import pytest

from calibration.program_tracking.body_tracking.skate_checkpoint import validate_curve_only_checkpoint


@pytest.mark.parametrize('version', (1, 2, 3, 4))
def test_existing_absolute_curve_schemas_remain_supported(version):
    packet = {'state_schema_version': np.array(f'rinkspace.absolute_motion_v{version}'),
              'fitted_hand_pose_provenance_json': np.array('{"source": "historical metadata"}')}
    if version >= 3:
        packet.update(axial_bone_chains=np.array([[1, 4, 7]]), axial_bone_angle_controls=np.zeros((4, 1, 2)))
    if version >= 4:
        packet.update(detail_joints=np.array([4]), detail_vectors=np.zeros((2, 1, 3)))
    validate_curve_only_checkpoint(packet)


@pytest.mark.parametrize('field', ('csk_seconds', 'csk_pelvis_offset_m', 'fitted_hand_pose_rotvec',
                                 'fitted_programme_body_scale', 'fitted_upper_height_log', 'rigid_upper_shape'))
def test_unrepresented_motion_and_geometry_are_explicitly_rejected(field):
    with pytest.raises(ValueError, match='Composite programme checkpoint.*' + field):
        validate_curve_only_checkpoint({field: np.array(0.)})


@pytest.mark.parametrize('mode', ('resume', 'warm_start'))
def test_trajectory_start_rejects_composite_before_data_loading_or_output(tmp_path, monkeypatch, mode):
    from calibration.program_tracking.body_tracking import trajectory_backend
    checkpoint = tmp_path/'candidate.npz'
    np.savez(checkpoint, csk_seconds=np.array([0., 1.]))
    output = tmp_path/'attempt'
    def forbidden(*args, **kwargs):
        raise AssertionError('A rejected composite checkpoint must not load the model or start a solve')
    monkeypatch.setattr(trajectory_backend, 'load_reference', forbidden)
    with pytest.raises(ValueError, match='Composite programme checkpoint'):
        trajectory_backend.run(tmp_path, tmp_path/'prepared', output,
                               wall_seconds=1., max_accepted=1, **{mode: checkpoint})
    assert not output.exists()


def test_low_level_state_restore_also_refuses_missing_composite_layers():
    from calibration.program_tracking.body_tracking.skate_integration import state_from_packet
    with pytest.raises(ValueError, match='Composite programme checkpoint'):
        state_from_packet(SimpleNamespace(), dict(state_kind=np.array('absolute_motion_v1'),
                                                 csk_seconds=np.array([0., 1.])))


def test_blade_projection_rejects_composite_before_loading_case(tmp_path):
    from calibration.program_tracking.body_tracking.blade_projection import SavedBladeProjection
    with pytest.raises(ValueError, match='Composite programme checkpoint'):
        SavedBladeProjection(tmp_path, tmp_path/'missing_case', {'csk_seconds': np.array([0., 1.])})


def test_programme_blade_query_rejects_composite_before_loading_case(tmp_path):
    from calibration.program_tracking.body_tracking.programme_blade_trajectory import ProgrammeBladeTrajectory
    checkpoint = tmp_path/'candidate.npz'
    np.savez(checkpoint, csk_seconds=np.array([0., 1.]))
    with pytest.raises(ValueError, match='Composite programme checkpoint'):
        ProgrammeBladeTrajectory(tmp_path, tmp_path/'missing_prepared', tmp_path/'missing_source', checkpoint)

def test_zero_step_refuses_unknown_or_missing_frozen_fields():
    from calibration.program_tracking.body_tracking.composite_checkpoint import validate_composite
    with pytest.raises(ValueError,match='unknown=.*future_correction'):
        validate_composite({'future_correction': np.array(0.)})


@pytest.mark.parametrize('field',['csk_arm_quaternion','fitted_hand_pose_rotvec','multiplier','x'])
def test_zero_step_rejects_parameter_and_fixed_layer_changes(field):
    from calibration.program_tracking.body_tracking.composite_checkpoint import require_same_state
    with pytest.raises(ValueError,match=field):
        require_same_state({field: np.array([.4])}, {field:np.array([.5])})
