import numpy as np
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,clamped_cubic_knots,_exp
from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve,curve_metadata,curve_from_packet
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation

def test_axial_distribution_preserves_foot_pose_and_analytic_blocks():
    rng=np.random.default_rng(443)
    knots=clamped_cubic_knots(np.linspace(0,1,7));n=len(knots)-4
    base=_exp(rng.normal(0,.2,(n,4,3)));pos=rng.normal(0,.1,(n,3))
    rel=base[:-1].transpose(0,1,3,2)@base[1:]
    chart=Rotation.from_matrix(rel.reshape(-1,3,3)).as_quat().reshape(n-1,4,4)
    old=AbsoluteMotionCurve(knots,pos,base,chart)
    axes=np.array([[[0.,1,0],[.6,.8,0]]])
    roll=BoneAxialRotation(np.array([[1,2,3]]),axes,rng.normal(0,.5,(n,1,2)))
    curve=AbsoluteMotionCurve(knots,pos,base,chart,roll)
    packet=dict(absolute_knots=knots,absolute_position_controls=pos,absolute_rotation_controls=base,**curve_metadata(curve))
    restored=curve_from_packet(packet);t=np.array([.116,.411,.683,.872])
    before=evaluate_curve(old,t)['rotations'];states=evaluate_curve(restored,t,with_blocks=True);after=states['rotations']
    for rot in [restored.evaluate(t)['rotations'],curve.evaluate(t)['rotations']]:
        np.testing.assert_allclose(rot,after,atol=1e-12)
    def pose(r):
        upper=r[:,0]@r[:,1];calf=upper@r[:,2]
        return upper@axes[0,0]+calf@axes[0,1],calf@r[:,3]
    for a,b in zip(pose(before),pose(after)):np.testing.assert_allclose(a,b,atol=1e-13)
    assert np.max(abs(after-before))>.01
    for joint in [1,2,3]:
        finite=restored.rotation_control_jacobian(t[1],joint)
        for i,c in enumerate(states['control_indices'][1]):
            np.testing.assert_allclose(states['rotation_right_blocks'][1,i,joint],finite[c],atol=2e-8)
