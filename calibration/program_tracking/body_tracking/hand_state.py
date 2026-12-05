"""Fixed hand curves on the original source clock; no extra optimization DOFs."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation,RotationSpline
SCHEMA='rinkspace.hand-local-R.v1'
MEAN='flat_hand_mean=True; actual local rotations; no additive mean'
META=('hand_pose_schema_version','hand_mean_convention','hand_pose_origin','hand_prior_sha256')

def validate_hand(value,n):
    a=np.asarray(value,dtype=float)
    if a.shape!=(n,2,15,3,3) or not np.isfinite(a).all():raise ValueError('Expected finite hand rotations (N,2,15,3,3)')
    if not np.allclose(a.swapaxes(-1,-2)@a,np.eye(3),atol=2e-6,rtol=0) or np.any(np.linalg.det(a)<.99999):raise ValueError('Hand rotations must be SO(3)')
    return a

def hand_curves(times,value):
    a=validate_hand(value,len(times)).reshape(len(times),30,3,3)
    return [RotationSpline(times,Rotation.from_matrix(a[:,j])) for j in range(30)]

def evaluate_hands(curves,t):
    return np.stack([c(t).as_matrix() for c in curves],axis=1).reshape(len(t),2,15,3,3)


class FittedFinger:
    """Compose the fixed hand orientation with its fitted cubic tangent in the local joint."""

    def __init__(self, seconds, base, knots, controls):
        self.base = RotationSpline(seconds, Rotation.from_rotvec(base))
        self.correction = BSpline(knots, controls, 3, extrapolate=False)

    def __call__(self, seconds):
        return self.base(seconds) * Rotation.from_rotvec(self.correction(seconds))


def fitted_hand_curves(packet, times):
    """Open both November's exposure rotations and a fitted spline with its original controls."""
    times = np.asarray(times)
    np.testing.assert_array_equal(packet['fitted_hand_pose_seconds'], times)
    shape = (len(times), 2, 15, 3)
    exposure = np.asarray(packet['fitted_hand_pose_rotvec'])
    if exposure.shape != shape or not np.isfinite(exposure).all():
        raise ValueError('Invalid fitted hand rotations on the source clock')
    names = ('fitted_hand_base_seconds', 'fitted_hand_base_rotvec', 'fitted_hand_delta_knots', 'fitted_hand_delta_controls')
    if not any(k in packet for k in names):
        return hand_curves(times, Rotation.from_rotvec(exposure.reshape(-1,3)).as_matrix().reshape(*shape[:-1],3,3))
    if not all(k in packet for k in names):
        raise ValueError('Incomplete fitted hand spline')
    seconds, base, knots, controls = (np.asarray(packet[k]) for k in names)
    if (seconds.ndim != 1 or len(seconds)<2 or base.shape != (len(seconds),2,15,3)
            or knots.ndim != 1 or len(knots)<8 or controls.shape != (len(knots)-4,2,15,3)
            or not all(np.isfinite(x).all() for x in (seconds,base,knots,controls))
            or np.any(np.diff(seconds)<=0) or np.any(np.diff(knots)<0)
            or knots[3]>times[0] or knots[-4]<times[-1]):
        raise ValueError('Invalid fitted hand spline or clock')
    curves = [FittedFinger(seconds, base[:,side,joint], knots, controls[:,side,joint])
              for side in range(2) for joint in range(15)]
    for first in range(0,len(times),512):
        block = slice(first,first+512)
        opened = evaluate_hands(curves,times[block]).reshape(-1,3,3)
        expected = Rotation.from_rotvec(exposure[block].reshape(-1,3)).as_matrix()
        if not np.allclose(opened,expected,rtol=0,atol=4.e-6):
            raise ValueError('Saved hand rotations differ from their fitted controls on the exposure clock')
    return curves

def prior_hand_fields(prior,target_times,origin_pts,prior_label,prior_sha):
    present=('left_hand_pose' in prior,'right_hand_pose' in prior)
    if not all(present):
        if any(present) or 'exmr' in prior_label.lower():raise ValueError('Explicit ExMR prior requires both 45D hand channels')
        return {}
    pts=np.asarray(prior['pts']);n=len(pts)
    raw=np.stack([np.asarray(prior[k]) for k in ('left_hand_pose','right_hand_pose')],axis=1)
    if raw.shape!=(n,2,45) or not np.isfinite(raw).all():raise ValueError('Expected actual left/right 45D axis angles')
    R=Rotation.from_rotvec(raw.reshape(-1,3)).as_matrix().reshape(n,2,15,3,3)
    curves=hand_curves((pts-origin_pts)/12800.,R)
    return dict(hand_local_R=evaluate_hands(curves,target_times),hand_prior_pts=pts.copy(),hand_prior_local_R=R,
        hand_pose_schema_version=np.array(SCHEMA),hand_mean_convention=np.array(MEAN),
        hand_pose_origin=np.array(prior_label),hand_prior_sha256=np.array(prior_sha))
