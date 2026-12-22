"""Redistribute clavicle, humerus and forearm roll with the hand rigid in world space.

All rotations are on outgoing *rest* axes. Input and output share the motion
clock. The editable variables are increments in radians, not absolute angles.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve

from .programme_world_motion import ProgrammeMotion

CHAINS = np.array([[13, 16, 18, 20], [14, 17, 19, 21]])
RAD = np.pi / 180.


def axes(packet):
    a = np.diff(packet['rest'][CHAINS], axis=1)
    lengths = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(lengths < 1.e-8) or not np.isfinite(lengths).all():
        raise ValueError('Invalid arm rest axes')
    return a / lengths


def _product(a, b):
    v, w = a[..., :3], a[..., 3:]
    x, y = b[..., :3], b[..., 3:]
    return np.concatenate((w*x+y*v+np.cross(v, x), w*y-(v*x).sum(-1, keepdims=True)), -1)


def transport(q, shaft, sweep):
    """Apply G_parent^-1 q G_child without changing the quaternion sheet."""
    half = sweep[..., None] * .5
    g = np.concatenate((np.sin(half)*shaft, np.cos(half)), axis=-1)
    out = q.copy()
    out[..., :3, :] = _product(q[..., :3, :], g)
    out[..., 1:, :] = _product(g*[-1., -1., -1., 1.], out[..., 1:, :])
    return out


def sample_basis(times, core, at):
    """One control per unique state, with C2 taper beyond the active interval."""
    if (core.shape != times.shape or core.dtype.kind != 'b' or core.sum() < 2
            or np.any(np.diff(np.flatnonzero(core)) != 1)):
        raise ValueError('Expected a contiguous core on the local clock')
    lo, hi = times[core][[0, -1]]
    if not times[0] < lo < hi < times[-1]:
        raise ValueError('Expected nonempty entry and exit ramps')
    x = np.clip(np.minimum((at-times[0])/(lo-times[0]), (times[-1]-at)/(times[-1]-hi)), 0, 1)
    gate = x**3*(10 + x*(-15 + 6*x))
    return CubicSpline(times, np.eye(len(times)), bc_type='clamped')(at)*gate[:, None]


def measures(q, shaft, side):
    """Local signed twist and the directional terms in the action refiner."""
    r = 1-2*side
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., 3:] < 0, -q, q)
    v, w = q[..., :3], q[..., 3]
    axial = np.sum(v[:, :3]*shaft, axis=-1)
    twist = 2*np.arctan2(axial, w[:, :3])/RAD
    angles = 2*np.arctan2(np.linalg.norm(v, axis=-1), w)/RAD
    col = v[:, 0]*(angles[:, 0]/np.maximum(np.linalg.norm(v[:, 0], axis=-1), 1.e-14))[:, None]
    x, y, z = np.moveaxis(v[:, 2:], -1, 0)
    a = 1-2*(y*y+z*z)
    b = 2*(x*y+z*w[:, 2:])
    c = 2*(x*z-y*w[:, 2:])
    wrist = 2*np.arctan2(r*x[:, 1], w[:, 3])/RAD
    return dict(twist=twist, collar=col, total=angles[:, 1:3], elbow_side=b[:, 0],
                bend=r*c[:, 0], elbow_forward=a[:, 0], wrist=wrist,
                alignment=a[:, 1], lateral=c[:, 1])


def solve_side(motion, states, core, side, initial, *, subdivisions=6, wrist_margin=0.):
    """Damped Gauss-Newton on the local spline. Keep the soft terms off the ramps' ends.

    wrist_margin allows inspecting a trade-off branch with more wrist roll.
    It does not change any reported angles or the reference thresholds.
    """
    t = motion.times[states]
    if not np.all(np.diff(states) == 1) or not np.allclose(np.diff(t), np.diff(t)[0], atol=1e-9, rtol=0):
        raise ValueError('Use a single continuous, evenly sampled shot')
    at = np.linspace(t[0], t[-1], (len(t)-1)*subdivisions+1)
    select = (at >= t[core][0]-1e-8) & (at <= t[core][-1]+1e-8)
    basis = sample_basis(t, core, at)
    gate = basis.sum(1)
    old = motion.rot(at)[:, CHAINS[side]]
    shaft = axes(motion.packet)[side]
    sign = 1-2*side
    n = len(t)
    # Regularise the actual applied angles, not joint positions that already match.
    smooth = np.vstack([np.diff(basis[::subdivisions], axis=0)/(7*RAD),
                        np.diff(basis[::subdivisions], n=2, axis=0)/(2.6*RAD),
                        np.diff(np.eye(n), axis=0)/(18*RAD), np.eye(n)/(185*RAD)])
    h = np.kron(smooth.T@smooth, np.eye(3))
    h *= subdivisions

    def residual(a, strength):
        m = measures(transport(old, shaft, a), shaft, side)
        col, tw = m['collar'], m['twist']
        z = col[:, 2]*sign
        pos = lambda v: np.maximum(v, 0.)
        # The project uses signed bend and matrix components, not Euler angles.
        limits = np.column_stack((
            pos(np.abs(tw[:, 1:])-[81.65, 71.6]) / .5,
            pos(np.abs(col[:, :2])-23.8)/.5, pos(z-37.8)/.5, pos(-15.8-z)/.5,
            pos(m['total']-[147.5, 137.5])/.6,
            pos(-m['bend']-.087)/.004, pos(-m['elbow_forward']-.855)/.01,
            pos(.39-m['alignment'])/.01, pos(abs(m['lateral'])-.533)/.003,
            pos(abs(m['wrist'])-41.75-wrist_margin)/.45))
        soft = np.column_stack((
            m['elbow_side']/.13, pos(-m['bend']-.06)/.04,
            m['lateral']/.54, m['wrist']/40., pos(abs(m['wrist'])-40.)/1.5,
            tw[:, 1:]/[115., 98.], tw[:, 0]/48.,
            pos(abs(col[:, :2])-23.)/2., pos(abs(m['lateral'])-.533)/.05,
            pos(abs(tw[:, 1:])-[82., 72.])/[8., 8.]))
        return np.column_stack((soft*gate[:, None], limits*(select*strength)[:, None]))

    x = np.asarray(initial, dtype=float).copy()
    if x.shape != (n, 3) or not np.isfinite(x).all():
        raise ValueError('Invalid arm roll initialisation')
    log = []
    for strength in (.3, 2., 12., 55.):
        damping = .001
        for it in range(100):
            a = basis@x
            err = residual(a, strength)
            oldval = (err*err).sum()+x.ravel()@h@x.ravel()
            jac = np.stack([(residual(a+d, strength)-err)/1.e-6
                            for d in np.eye(3)*1.e-6], -1)
            g = (basis.T@np.einsum('ijk,ij->ik', jac, err)).ravel()+h@x.ravel()
            jj = np.einsum('ijk,ijl->ikl', jac, jac)
            mat = h.copy()
            for i in range(3):
                for j in range(3):
                    mat[i::3, j::3] += basis.T@(basis*jj[:, i, j, None])
            step = solve(mat+np.diag(damping*np.diag(mat)), -g, assume_a='pos')
            step /= max(1., np.max(abs(step))/(10.*RAD))
            for fac in (1., .5, .25, .125, .0625, .015625):
                y = x+fac*step.reshape(n, 3)
                test = residual(basis@y, strength)
                val = (test*test).sum()+y.ravel()@h@y.ravel()
                if val < oldval:
                    x = y
                    damping = max(damping*.4, 1.e-9)
                    break
            else:
                damping *= 10
                if damping < 1.e5:
                    continue
                break
            if oldval-val < 1.e-9*(1+oldval):
                break
        log.append((strength, it+1, float(oldval)))
    return x, log


def make_packet(motion, states, core, ctrl, *, subdivisions=40):
    """Bake the transported arm bases into native states and subframe Hermite controls.

    Include an unchanged guard node at both ends since changing a quaternion
    also changes its neighbours' centred tangents. The delivered packet can
    be loaded without the solver, parent state file or auxiliary splines.
    """
    from .body_prior import SMPLX_MODEL
    from .programme_grasp import palm_skin

    p = motion.packet
    if motion.exposure_camera is None or any(k.startswith(('contact_curve_', 'arm_roll_')) for k in p):
        raise ValueError('Requires an unmodified exposure packet without another contact curve')
    states = np.asarray(states)
    t = motion.times[states]
    if (not np.all(np.diff(states) == 1) or states[0] < 2 or states[-1] >= len(motion.times)-2
            or ctrl.shape != (len(states), 2, 3)):
        raise ValueError('Invalid arm window or control shape')
    bones = CHAINS.ravel()
    shaft = axes(p)
    packet = p.copy()
    q = p['local_quaternion'].copy()

    def exact(at):
        # Preserve the magnitude of the unnormalised original Hermite lift.
        a = np.einsum('ij,jkl->ikl', sample_basis(t, core, at), ctrl)
        return transport(motion.rot(at)[:, CHAINS], shaft, a).reshape(-1, len(bones), 4)

    q[np.ix_(states[1:-1], bones)] = exact(t[1:-1])
    packet['local_quaternion'] = q
    native = ProgrammeMotion.from_exposures(motion.exposure_camera, packet)
    ns = p['motion_state_ns'][states[0]-1:states[-1]+2]
    step = np.diff(ns)
    if subdivisions < 1 or (step % subdivisions).any():
        raise ValueError('Subdivisions must land on integer nanoseconds')
    sub = ns[:-1, None]+(step//subdivisions)[:, None]*np.arange(subdivisions)
    clock = np.r_[sub.ravel(), ns[-1]]
    at = clock*1.e-9
    delta = exact(at)-native.rot(at)[:, bones]
    if abs(delta[::subdivisions]).max() > 1.e-8:
        raise ValueError('Quaternion lift changed at an exposure')
    delta[::subdivisions] = 0.
    # Five-point derivative of the difference. Both lifts have identical
    # support outside this window, and zero endpoint change in position and rate.
    eps = 1.e-6
    rate = ((exact(at-2*eps)-8*exact(at-eps)+8*exact(at+eps)-exact(at+2*eps))/(12*eps)
            - native.rot(at, 1)[:, bones])
    rate[[0, -1]] = 0.
    packet.update(contact_curve_ns=clock, contact_curve_joints=bones,
                  contact_curve_quat_delta=delta, contact_curve_quat_rate=rate,
                  contact_curve_root_delta=np.zeros((len(at), 3)),
                  contact_curve_root_rate=np.zeros((len(at), 3)))
    # Pose blend shapes can move the material contact even with the palm
    # transform locked. Keep a compact copy of the eight original local lifts.
    with np.load(SMPLX_MODEL, allow_pickle=False) as model:
        w = model['weights']
        template = model['v_template'] + model['shapedirs'][:, :, :10]@p['betas']
    palm = np.concatenate([palm_skin(template, p['rest'], s, w)[0] for s in range(2)])
    def ease(x):
        x = np.clip(x, 0, 1)
        return x**3*(10+x*(-15+6*x))
    hand = np.maximum(w[:, np.r_[20, 25:40]].sum(1), w[:, np.r_[21, 40:55]].sum(1))
    blend = ease((w[:, CHAINS[:, :3].ravel()].sum(1)-.02)/.56)*(1.-ease((hand-.03)/.57))
    blend[palm] = 0.
    packet.update(arm_roll_states=states, arm_roll_core=core, arm_roll_ctrl_rad=ctrl,
                  arm_roll_reference=p['local_quaternion'][np.ix_(states, bones)],
                  arm_roll_blend=blend.astype(np.float32), arm_roll_palm_vertices=palm)
    return packet


def reference_motion(motion):
    """Reconstruct the pre-transport skin from the self-contained arm packet."""
    p = motion.packet
    states = p['arm_roll_states']
    q = p['local_quaternion'].copy()
    if (not np.array_equal(p['contact_curve_joints'], CHAINS.ravel())
            or p['arm_roll_reference'].shape != (len(states), 8, 4)
            or np.any(np.diff(states) != 1) or states[0] < 1 or states[-1] >= len(q)-1
            or np.any(p['arm_roll_blend'][p['arm_roll_palm_vertices']] != 0)):
        raise ValueError('Invalid reference for arm surface')
    q[np.ix_(states, CHAINS.ravel())] = p['arm_roll_reference']
    ref = {k: v for k, v in p.items() if not k.startswith(('contact_curve_', 'arm_roll_'))}
    ref['local_quaternion'] = q
    return ProgrammeMotion.from_exposures(motion.exposure_camera, ref)
