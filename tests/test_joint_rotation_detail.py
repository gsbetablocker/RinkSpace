import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, clamped_cubic_knots, _exp
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_metadata, curve_from_packet, evaluate_curve
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail


def test_joint_detail_precedes_axial_redistribution_in_both_evaluators():
    random = np.random.default_rng(2111)
    knots = clamped_cubic_knots([0., .32, .55, 1.])
    n = len(knots)-4
    rotations = _exp(random.normal(0., .2, (n, 4, 3)))
    edges = rotations[:-1].swapaxes(-1, -2) @ rotations[1:]
    chart = Rotation.from_matrix(edges.reshape(-1, 3, 3)).as_quat().reshape(n-1, 4, 4)
    position = random.normal(0., .1, (n, 3))
    t = np.array([0., .139, .51, .733, 1.])
    detail = JointRotationDetail(np.array([1, 2, 3]), t, random.normal(0., .07, (len(t), 3, 3)))
    axial = BoneAxialRotation(np.array([[1, 2, 3]]), np.array([[[0.,1.,0.],[.6,.8,0.]]]), random.normal(0., .22, (n,1,2)))
    full = AbsoluteMotionCurve(knots, position, rotations, chart, axial, detail)
    compact = AbsoluteMotionCurve(knots, position, rotations, chart, detail=detail)
    test = np.array([.096, .43, .759])
    native = curve_from_packet(dict(absolute_knots=knots, absolute_position_controls=position,
        absolute_rotation_controls=rotations, **curve_metadata(full)))
    result = evaluate_curve(native, test, with_blocks=True)
    np.testing.assert_allclose(result['rotations'], full.evaluate(test)['rotations'], atol=1e-12)
    def ankle(curve):
        r=evaluate_curve(curve,test)['rotations']
        thigh=r[:,0]@r[:,1]
        shank=thigh@r[:,2]
        return thigh@axial.axes[0,0]+shank@axial.axes[0,1], shank@r[:,3]
    for a,b in zip(ankle(compact),ankle(full)):
        np.testing.assert_allclose(a,b,atol=1e-12)
    for j in detail.joints:
        blocks=full.rotation_control_jacobian(test[1],j)
        for k,i in enumerate(result['control_indices'][1]):
            np.testing.assert_allclose(result['rotation_right_blocks'][1,k,j],blocks[i],atol=3e-8)


def test_joint_detail_rejects_ambiguous_time_or_joint_indices():
    with pytest.raises(ValueError):
        JointRotationDetail([1,1],[0.,1.],np.zeros((2,2,3)))
    with pytest.raises(ValueError):
        JointRotationDetail([1],[0.,0.],np.zeros((2,1,3)))
