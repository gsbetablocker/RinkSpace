"""Left or right arm continuation at a fixed or moving hand contact.

The caller supplies the observed contact frame in world coordinates, the
reference kinematics, and the projected observations. The only independent
arm variables are three clavicle components, an elbow orbit and two rolls.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import diags, kron, block_diag
from scipy.sparse.linalg import spsolve

from . import exposure_arm_roll as roll
from .programme_world_motion import make_quat


def _length(v):
    return np.linalg.norm(v, axis=-1)


def _unit(v):
    return v/np.maximum(_length(v)[..., None], 1.e-12)


def _dot(a, b):
    return (a*b).sum(-1)


def _apply(a, x):
    return (a@x[..., None])[..., 0]


def _T(a):
    return a.swapaxes(-1, -2)


def _rot(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


def _rv(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*r.shape[:-2], 3)


def _align(a, b, x):
    cross = np.cross(a, b)
    v = np.cross(cross, x)
    return x+v+np.cross(cross, v)/np.maximum(1.+_dot(a, b)[..., None], 1.e-7)


def _swing(a, b, rot):
    return _T(_align(a[:, None], b[:, None], _T(rot)))


def _signed(a, b, c, d):
    return _dot(_unit(np.cross(d-c, b-a)), c-a)


def metrics(local, shaft, side):
    q = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(len(local), 4, 4)
    return roll.measures(q, shaft, side)


class ArmOrbit:
    def __init__(self, packet, joints, rotations, side=0):
        self.side = side
        self.ids = roll.CHAINS[side]
        root, a, b, c = self.ids
        self.axes = roll.axes(packet)[side]
        self.lengths = _length(np.diff(packet['rest'][self.ids], axis=0))
        self.anchor = joints[:, root]
        self.chest = rotations[:, int(packet['parents'][root])]
        self.collar = _rv(_T(self.chest)@rotations[:, root])
        self.shoulder, self.elbow, self.wrist = joints[:, a], joints[:, b], joints[:, c]
        self.upper, self.fore = rotations[:, a], rotations[:, b]
        self.axis = _unit(self.wrist-self.shoulder)
        self.bend = _unit(self.elbow-self.shoulder-
                          _dot(self.elbow-self.shoulder, self.axis)[:, None]*self.axis)
        if np.any(_length(self.bend) < .99):
            raise ValueError('A straight elbow has no reference orbit')

    def pose(self, controls, wrist, hand):
        """All six increments use degrees. Exactly close the two links."""
        x = controls*roll.RAD
        clavicle = _rot(self.collar+x[:, :3])
        gc = self.chest@clavicle
        length, humerus, forearm = self.lengths
        shoulder = self.anchor+gc@(self.axes[0]*length)
        axis = _unit(wrist-shoulder)
        bend = _apply(_rot(axis*x[:, 3:4]), _align(self.axis, axis, self.bend))
        span = _length(wrist-shoulder)
        center = (span**2+humerus**2-forearm**2)/(2*np.maximum(span, 1.e-9))
        # The residual drives infeasible search steps back inside reach.
        radius = np.sqrt(np.maximum(humerus**2-center**2, 1.e-12))
        elbow = shoulder+center[:, None]*axis+radius[:, None]*bend
        gh = (_swing(_unit(self.elbow-self.shoulder), _unit(elbow-shoulder), self.upper)
              @ _rot(self.axes[1]*x[:, 4:5]))
        gf = (_swing(_unit(self.wrist-self.elbow), _unit(wrist-elbow), self.fore)
              @ _rot(self.axes[2]*x[:, 5:6]))
        local = np.stack((clavicle, _T(gc)@gh, _T(gh)@gf, _T(gf)@hand), axis=1)
        return local, shoulder, elbow, span

    def validate(self, controls, wrist, hand):
        local, shoulder, elbow, span = self.pose(controls, wrist, hand)
        if (not np.isfinite(local).all() or
                np.max(abs(_length(elbow-shoulder)-self.lengths[1])) > 1.e-7 or
                np.max(abs(_length(wrist-elbow)-self.lengths[2])) > 1.e-7):
            raise ValueError('Arm orbit outside reach')
        return local


def solve(residual, seed, first, second, schedule):
    """Sparse damped Gauss-Newton. Frame terms may include many camera readings.

    Each row of residual is local to one time. Only the prior couples adjacent
    frames. Use a single line search for the entire trajectory at each step.
    """
    x = np.asarray(seed, dtype=float).copy()
    n, dim = x.shape
    if n < 3 or not np.isfinite(x).all():
        raise ValueError('Invalid arm orbit initialisation')
    d1 = diags([-1., 1.], [0, 1], shape=(n-1, n))
    d2 = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
    h = (kron(d1.T@d1, diags(1./np.square(first))) +
         kron(d2.T@d2, diags(1./np.square(second)))).tocsc()
    hist = []
    for strength in schedule:
        damping = .015
        for it in range(60):
            err = residual(x, strength)
            val = (err*err).sum()+x.ravel()@(h@x.ravel())
            jac = np.stack([(residual(x+row, strength)-err)/.001
                            for row in np.eye(dim)*.001], axis=-1)
            jtj = block_diag(_T(jac)@jac, format='csc')+h
            g = np.einsum('ijk,ij->ik', jac, err).ravel()+h@x.ravel()
            change = -spsolve(jtj+diags(damping*jtj.diagonal()+1.e-9), g).reshape(n, dim)
            change /= max(1., np.max(abs(change))/16.)
            for factor in (1., .5, .2, .08, .025, .005):
                trial = x+factor*change
                er = residual(trial, strength)
                v = (er*er).sum()+trial.ravel()@(h@trial.ravel())
                if v < val:
                    x = trial
                    damping = max(1.e-7, damping*.45)
                    break
            else:
                damping *= 8
                if damping > 1.e4:
                    break
                continue
            if val-v < 2.e-7*(1+val):
                break
        hist.append(dict(scale=strength, iterations=it+1, value=float(val)))
    return x, hist


def _ease(x):
    x = np.clip(x, 0., 1.)
    return x**3*(10+x*(-15+6*x))


def bake(motion, states, held, controls, wrist, hand, finger_pose, side, support,
         *, free_offset_m=None):
    """Encode a local reach, hold and release on the original motion clock.

    Interpolate the amount of correction during a release, preserving the
    original path of the wrist around the leg. Optional clearance corrections
    are in the support frame and limited to the free approach or release.
    Reference roll and lower-body tangent controls are inherited unchanged.
    """
    from .body_prior import SMPLX_MODEL
    p = motion.packet
    if motion.exposure_camera is None or 'arm_brace_states' in p:
        raise ValueError('Expected a layered packet without a second brace correction')
    if (np.any(np.diff(states) != 1) or states[0] < 1 or states[-1] >= len(motion.times)-1
            or held.shape != states.shape or held.dtype.kind != 'b' or held.sum() < 2
            or np.any(np.diff(np.flatnonzero(held)) != 1) or held[0] or held[-1]):
        raise ValueError('Expected a contiguous arm window with entry and exit')
    t = motion.times[states]
    if 'contact_curve_ns' in p:
        start, end = p['contact_curve_ns'][[0, -1]]
        if not (p['motion_state_ns'][states[-1]+1] < start or p['motion_state_ns'][states[0]-1] > end):
            raise ValueError('Cannot overwrite a previous contact interval')
    sample = motion(t)
    j, r = sample['joints'], sample['rotations']
    chain = ArmOrbit(p, j, r, side)
    arm = chain.ids
    fingers = 25+15*side+np.arange(15)
    bones = np.r_[arm, fingers]
    ii = np.flatnonzero(held)
    x = np.clip(np.arange(len(t))-ii[0], 0, len(ii)-1)
    gate = _ease(np.minimum((t-t[0])/(t[ii[0]]-t[0]), (t[-1]-t)/(t[-1]-t[ii[-1]])))
    body = r[:, support]
    delta_w = _apply(_T(body[held]), wrist-j[held, arm[-1]])
    delta_r = _rv(_T(body[held])@hand@_T(r[held, arm[-1]])@body[held])
    new_w = j[:, arm[-1]]+_apply(body, delta_w[x]*gate[:, None])
    if free_offset_m is not None:
        free_offset_m = np.asarray(free_offset_m, dtype=float)
        if (free_offset_m.shape != new_w.shape or not np.isfinite(free_offset_m).all()
                or free_offset_m[held].any() or free_offset_m[[0, -1]].any()):
            raise ValueError('Clearance offsets must vanish during contact and at both ends')
        new_w += _apply(body, free_offset_m)
    new_r = body@_rot(delta_r[x]*gate[:, None])@_T(body)@r[:, arm[-1]]
    local = chain.validate(controls[x]*gate[:, None], new_w, new_r)
    q0 = p['local_quaternion'][np.ix_(states, bones)]
    digits = Rotation.from_quat(q0[:, 4:].reshape(-1, 4)).as_matrix().reshape(len(t), 15, 3, 3)
    if finger_pose is not None:
        target = np.broadcast_to(finger_pose, digits[held].shape)
        delta_f = _rv(_T(digits[held])@target)
        digits = digits@_rot(delta_f[x]*gate[:, None, None])
    q = make_quat(np.concatenate([local, digits], axis=1))
    q *= np.where(np.sum(q[:1]*q0[:1], -1, keepdims=True) < 0, -1., 1.)
    if not np.allclose(q[[0,-1]], q0[[0,-1]], rtol=0., atol=1.e-8):
        raise ValueError('Unresolved arm winding at the window boundary')
    packet = p.copy()
    edited = p['local_quaternion'].copy()
    write = bones if finger_pose is not None else arm
    edited[np.ix_(states[1:-1], write)] = q[1:-1, :len(write)]
    packet['local_quaternion'] = edited
    # Limit pose-corrective spill to the moving arm and its shoulder.
    # In particular the opposite hand and both legs retain their own LBS.
    with np.load(SMPLX_MODEL, allow_pickle=False) as m:
        weights = m['weights']
    region = _ease((weights[:, bones].sum(1)-.002)/.35)
    fixed = np.r_[20+1-side, 25+15*(1-side)+np.arange(15)]
    region[weights[:, fixed].sum(1) > .60] = 0.
    packet.update(arm_brace_states=states, arm_brace_held=held,
                  arm_brace_reference=q0, arm_brace_joints=bones,
                  arm_brace_blend=region.astype(np.float32), arm_brace_controls_deg=controls,
                  arm_brace_wrist=wrist, arm_brace_palm_rotation=hand)
    if free_offset_m is not None:
        packet.update(arm_brace_free_offset_m=free_offset_m, arm_brace_support=np.array(support))
    return packet


def reference_motion(motion):
    from .programme_world_motion import ProgrammeMotion
    p = motion.packet
    q = p['local_quaternion'].copy()
    ix = p['arm_brace_states']
    bones = p['arm_brace_joints']
    if (p['arm_brace_reference'].shape != (len(ix), len(bones), 4) or
            np.any(np.diff(ix) != 1) or ix[0] <= 0 or ix[-1] >= len(q)-1):
        raise ValueError('Invalid brace reference')
    q[np.ix_(ix, bones)] = p['arm_brace_reference']
    ref = {k: v for k, v in p.items() if not k.startswith('arm_brace_')}
    ref['local_quaternion'] = q
    return ProgrammeMotion.from_exposures(motion.exposure_camera, ref)
