"""Reconcile visible boot motion with length-preserving leg kinematics."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from .programme_leather_tracks import residuals
from .programme_world_fit import calibration
from .programme_world_ik import planted_leg
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices


def _source_steps(tracks, errors, side, size):
    # Estimate a shared screen displacement only from points on the same boot.
    mask = (tracks['side'] == side) & (tracks['step'] == 1)
    order = np.argsort(tracks['end'][mask], kind='stable')
    end = tracks['end'][mask][order]
    errors = errors[mask][order]
    observations = np.zeros((size, 2))
    confidence = np.zeros(size)
    for group in np.split(np.arange(len(end)), np.flatnonzero(np.diff(end)) + 1):
        if len(group) < 4:
            continue
        centre = np.median(errors[group], axis=0)
        spread = np.median(np.linalg.norm(errors[group] - centre, axis=1))
        agreement = min(1., len(group) / 9.) / (1. + (spread / 1.8) ** 2)
        i = end[group[0]]
        observations[i] = -centre
        confidence[i] = agreement
    return observations, confidence


def fit(reg, reference, motion_path, tracks_path, protected, shot_ranges):
    """Fit one-exposure source flow, reserving longer tracks for verification."""
    fn = ProgrammeMotion(motion_path)
    packet = dict(fn.packet)
    time = fn.times
    state = fn(time)
    local = quat_matrices(packet['local_quaternion'])
    tracks, errors = residuals(reg, reference, motion_path, tracks_path)
    _, _, _, camera = calibration(reg)
    scale = camera.info['metres_per_scene_unit']
    rest = packet['rest']
    summary = []
    for side in (0, 1):
        hip, knee, ankle = 1 + side, 4 + side, 7 + side
        steps, weight = _source_steps(tracks, errors, side, len(time))
        free = np.ones(len(time), dtype=bool)
        for lo, hi in protected:
            free &= ~((time >= lo) & (time <= hi))
        present = weight > .12
        free &= distance_transform_edt(~present) < 3
        ankle_move = np.zeros((len(time), 3))
        for lo, hi in shot_ranges:
            ids = np.flatnonzero((time >= lo) & (time <= hi))
            n = len(ids)
            if n < 4:
                continue
            permitted = free[ids].copy()
            permitted[:2] = permitted[-2:] = False
            # Anchor both sides of cuts, occlusions and protected intervals.
            gain = np.clip(distance_transform_edt(permitted) / 4., 0., 1.)
            difference = diags([-1., 1.], [0, 1], shape=(n - 1, n))
            curvature = diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n))
            w = weight[ids[1:]] * permitted[:-1] * permitted[1:]
            system = (diags(.17 + 2. * (1. - gain)) +
                      difference.T @ diags(w) @ difference +
                      .63 * curvature.T @ curvature)
            rhs = difference.T @ (w[:, None] * steps[ids[1:]])
            screen = spsolve(system.tocsc(), rhs)
            screen *= (gain * np.minimum(1., 4. / np.maximum(np.linalg.norm(screen, axis=1), 1.e-8)))[:, None]
            centre = state['skates'][ids, side, 4:5]
            _, jac = camera.with_jacobian(centre / scale, ids)
            # Elevation is weakly observed. Prefer a small horizontal move.
            freedom = np.array([1., 1., .3])
            projection = jac[:, 0] * freedom / scale
            move = (np.linalg.pinv(projection) @ screen[:, :, None])[:, :, 0] * freedom
            move *= np.minimum(1., .016 / np.maximum(np.linalg.norm(move, axis=1), 1.e-9))[:, None]
            ankle_move[ids] = move
        ids = np.flatnonzero(np.linalg.norm(ankle_move, axis=1) > .0003)
        if len(ids):
            H, K, A = planted_leg(local[ids], state['rotations'][ids], state['joints'][ids],
                                  rest, side, -ankle_move[ids])
            local[ids, hip], local[ids, knee], local[ids, ankle] = H, K, A
        summary.append(dict(side=side, adjusted_exposures=len(ids),
                            max_requested_translation_m=float(np.linalg.norm(ankle_move, axis=1).max())))
    packet['local_quaternion'] = make_quat(local)
    return packet, summary
