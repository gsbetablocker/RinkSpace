"""Translation-only conversion and NPZ exports retain the full angular curve."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, clamped_cubic_knots, _exp
from calibration.program_tracking.body_tracking.absolute_motion_state import (
    AbsoluteMotionState, curve_metadata, curve_from_packet, curve_checkpoint_fields, evaluate_curve,
)
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.programme_continue import _with_position_controls


@pytest.mark.parametrize('version', (3, 4))
def test_converted_seed_and_final_motion_survive_npz_roundtrip(tmp_path, version):
    rng=np.random.default_rng(23011+version)
    knots=clamped_cubic_knots([0., .25, .6, 1.]);n=len(knots)-4
    rotation=_exp(rng.normal(0., .2, (n,22,3)))
    edges=rotation[:-1].swapaxes(-1,-2)@rotation[1:]
    chart=Rotation.from_matrix(edges.reshape(-1,3,3)).as_quat().reshape(n-1,22,4)
    axial=BoneAxialRotation(np.array([[1,4,7]]),np.array([[[0.,1.,0.],[0.,1.,0.]]]),rng.normal(0.,.3,(n,1,2)))
    detail=JointRotationDetail([4],[0.,.4,1.],rng.normal(0.,.1,(3,1,3))) if version==4 else None
    seed=AbsoluteMotionCurve(knots,rng.normal(0.,.1,(n,3)),rotation,chart,axial,detail)
    state=AbsoluteMotionState(SimpleNamespace(absolute_curve=seed),(0.,1.))
    packet=state.packet(rng.normal(0.,.01,state.size))
    final=curve_from_packet(packet)
    # The actual continuation conversion changes P controls about a fixed
    # reference and then by a depth field. Its angular component is untouched.
    origin=np.broadcast_to([1.,2.,3.],(n,3));depth=rng.normal(0.,.02,(n,3))
    expected=[]
    for curve in (seed,final):
        scaled=_with_position_controls(curve,origin+1.1*(curve.position_controls-origin))
        expected.append(_with_position_controls(scaled,scaled.position_controls+depth))
    packet.update(curve_metadata(expected[0]),absolute_seed_position_controls=expected[0].position_controls,
                  absolute_seed_rotation_controls=expected[0].rotation_controls,
                  absolute_position_controls=expected[1].position_controls,
                  absolute_rotation_controls=expected[1].rotation_controls,
                  unrelated_metadata=np.array('not part of the absolute curve schema'))
    exported=curve_checkpoint_fields(packet)
    assert 'unrelated_metadata' not in exported
    path=tmp_path/f'v{version}_converted.npz'
    np.savez_compressed(path,**exported)
    times=np.array([0.,.003,.173,.399,.501,.777,.997,1.])
    with np.load(path,allow_pickle=False) as saved:
        assert str(saved['state_schema_version'])==f'rinkspace.absolute_motion_v{version}'
        for is_seed,wanted,old in ((True,expected[0],seed),(False,expected[1],final)):
            restored=curve_from_packet(saved,seed=is_seed)
            for key in ('P','Q','local_R'):
                np.testing.assert_array_equal(evaluate_curve(restored,times)[key],evaluate_curve(wanted,times)[key])
            np.testing.assert_array_equal(evaluate_curve(restored,times)['rotations'],evaluate_curve(old,times)['rotations'])
            assert not np.allclose(evaluate_curve(restored,times)['P'],evaluate_curve(old,times)['P'])
