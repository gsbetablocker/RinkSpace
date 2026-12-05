"""Proposal and seed entry points cannot silently discard fitted state layers."""
from types import SimpleNamespace

import numpy as np
import pytest

from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, clamped_cubic_knots
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.sequence_skate_state import SequenceState
from calibration.program_tracking.body_tracking.skate_checkpoint import IDENTITY_FIELDS
from calibration.program_tracking.body_tracking.scoped_candidate import proposal_vector


def fixed_identity():
    result = {key: np.array('{}' if key.endswith('_json') else 'fixture') for key in IDENTITY_FIELDS}
    result.update(R_FB_initial=np.broadcast_to(np.eye(3), (2, 3, 3)).copy(),
                  t_FB_initial_solver=np.zeros((2, 3)))
    return result


def proposal_fixture(layer):
    knots = clamped_cubic_knots([0., 1., 2.])
    count = len(knots)-4
    rotations = np.broadcast_to(np.eye(3), (count, 22, 3, 3)).copy()
    chart = np.broadcast_to([0., 0., 0., 1.], (count-1, 22, 4)).copy()
    axial = BoneAxialRotation([[1, 4, 7]], [[[0., 1., 0.], [0., 1., 0.]]], np.zeros((count, 1, 2)))
    detail = JointRotationDetail([4], [0., 1., 2.], np.zeros((3, 1, 3)))
    curve = AbsoluteMotionCurve(knots, np.zeros((count, 3)), rotations, chart,
                                axial if layer == 'axial' else None, detail if layer == 'detail' else None)
    state = SequenceState(SimpleNamespace(absolute_curve=curve), (0., 2.))
    fixed = fixed_identity()
    problem = SimpleNamespace(reference=SimpleNamespace(fixed_checkpoint_identity=fixed),
                              body=SimpleNamespace(state=state), binding=SimpleNamespace(x=np.zeros(17)),
                              checkpoint_extra={'prepared_input_sha256': np.array('prepared')})
    x = np.zeros(17+state.size)
    packet = dict(state.packet(x[17:]), **fixed, x=x,
                  scoped_repair_parent_sha256=np.array('parent'), scoped_import_parent_sha256=np.array('parent'),
                  scoped_parent_parameter_vector=x.copy(), prepared_input_sha256=np.array('prepared'))
    return problem, packet


@pytest.mark.parametrize('same_chart', [False, True])
@pytest.mark.parametrize('layer,field', [('axial', 'axial_bone_angle_controls'), ('detail', 'detail_vectors')])
def test_proposal_rejects_changed_frozen_curve_layers(tmp_path, same_chart, layer, field):
    problem, packet = proposal_fixture(layer)
    path = tmp_path/'proposal.npz'
    np.savez(path, **packet)
    parent = packet['x'].copy() if same_chart else None
    np.testing.assert_array_equal(proposal_vector(problem, path, 'parent', parent), packet['x'])
    packet[field] = packet[field].copy()+.15
    np.savez(path, **packet)
    with pytest.raises(ValueError, match='Proposal changes fixed'):
        proposal_vector(problem, path, 'parent', parent)


def test_proposal_rejects_composite_before_reading_problem(tmp_path):
    path = tmp_path/'composite.npz'
    np.savez(path, csk_seconds=[0., 1.])
    with pytest.raises(ValueError, match='Composite programme checkpoint'):
        proposal_vector(SimpleNamespace(), path, 'parent')


def test_source_motion_rejects_composite_before_creating_output(tmp_path, monkeypatch):
    from calibration.program_tracking.body_tracking import source_motion_refit
    path, output = tmp_path/'composite.npz', tmp_path/'attempt'
    np.savez(path, csk_seconds=[0., 1.])
    def forbidden(*args, **kwargs):
        raise AssertionError('Rejected state must not load the reference or run a solver')
    monkeypatch.setattr(source_motion_refit, 'load_reference', forbidden)
    with pytest.raises(ValueError, match='Composite programme checkpoint'):
        source_motion_refit.run(SimpleNamespace(project=tmp_path, prepared=tmp_path/'missing',
                                                output=output, parameter=path))
    assert not output.exists()


def test_seed_rejects_composite_before_reading_or_copying_bundle(tmp_path):
    from calibration.program_tracking.body_tracking.programme_current_seed import prepare
    path, output = tmp_path/'composite.npz', tmp_path/'data/attempt'
    np.savez(path, fitted_hand_pose_rotvec=np.zeros((2, 2, 15, 3)))
    with pytest.raises(ValueError, match='Composite programme checkpoint'):
        prepare(tmp_path, tmp_path/'data', source=tmp_path/'missing', output=output, warm=path)
    assert not output.exists()
