"""Refit articulated limbs to native multi-view observations and continuous motion."""
import json
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation, Slerp

from .action_clip_input import _sha256
from .programme_knee_support import knee_materials, observed_support, surface_z
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices


def untwist(matrices, turning):
    """A single spinning hip in a filmed glide can take a spurious long arc."""
    result = matrices.copy()
    for bone in (1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21):
        m = matrices[:, bone]
        step = np.degrees(Rotation.from_matrix(m[:-1].swapaxes(1, 2) @ m[1:]).magnitude())
        excessive = step > np.where(turning[:-1] | turning[1:], 95., 49.)
        bad = maximum_filter1d(np.r_[False, excessive] | np.r_[excessive, False], 7)
        bad[[0, -1]] = False
        if bad.any():
            keep = np.flatnonzero(~bad)
            result[bad, bone] = Slerp(keep, Rotation.from_matrix(m[keep]))(np.flatnonzero(bad)).as_matrix()
    return result


def fit(reg, out, path, pose_path, spin_path, events_path, materials_path, version, *, smooth_controls=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    def T(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    def robust(x, sigma):
        return torch.sqrt(1 + (x / sigma).square().sum(-1)) - 1

    doc, pts, shots, cam = calibration(reg)
    fn = ProgrammeMotion(path)
    packet = fn.packet
    np.testing.assert_array_equal(pts, packet['pts'])
    source = doc['source']['sha256']
    if str(packet['source_sha256']) != source or str(packet['camera_sha256']) != doc['camera']['sha256']:
        raise ValueError('Source or camera mismatch')
    with np.load(pose_path) as z, np.load(spin_path) as trace:
        for evidence in (z, trace):
            np.testing.assert_array_equal(pts, evidence['pts'])
            if str(evidence['source_sha256']) != source:
                raise ValueError('Different source for limb observations')
        if str(z['texture_sha256']) != _sha256(spin_path):
            raise ValueError('Named whole-body data used a different boot track')
        whole = np.nan_to_num(z['whole'])
        source_phase = z['phase'] if 'phase' in z else None
        tracked_uv, tracked_w = trace['uv'], trace['quality']
    events = json.loads(events_path.read_text(encoding='utf8'))
    material = json.loads(materials_path.read_text(encoding='utf8'))
    if any(d['source_sha256'] != source for d in (events, material)):
        raise ValueError('Different source for action or steel')
    steel = np.zeros((len(pts), 2, 5, 2))
    steel_w = np.zeros((len(pts), 2))
    for row in material['samples'] + material.get('reviewed_source', {}).get('additional', []) + material.get('full_fit', []):
        if row.get('role') == 'check':
            continue
        i = np.searchsorted(pts, row['pts'])
        if i >= len(pts) or pts[i] != row['pts'] or cam.shot_ids[i] != row['shot']:
            raise ValueError('Steel outside source exposure')
        side = ('left', 'right').index(row['foot'])
        steel[i, side] = np.linspace(row['segment'][0], row['segment'][-1], 5)
        steel_w[i, side] = 1

    seconds = fn.times
    rotating = np.zeros(len(pts), bool)
    flight = np.zeros(len(pts), bool)
    for row in events['rotations']:
        a, b = row['range']
        rotating |= (seconds >= a - .14) & (seconds <= b + .14)
    for row in events['flights']:
        flight |= (seconds >= row['takeoff'][0]) & (seconds <= row['landing'][1])
    knee_w = observed_support(seconds, events.get('knee_contacts', []))
    knees = [(k, T(v), T(w)) for k, v, w in knee_materials(packet['betas'], packet['rest'])]
    root = packet['pelvis_world_m']
    local = quat_matrices(packet['local_quaternion'])
    joints, _, boots, _ = evaluate_fk(root, local, packet, packet['mount_local_m'])
    nodes = np.concatenate((joints[:, :22], boots.reshape(len(pts), 12, 3)), axis=1)
    mount = T(packet['mount_local_m'])
    parents, rest = packet['parents'][:22], packet['rest']
    layers, order, previous = [], [0], [0]
    while previous:
        children = [i for i in range(1, 22) if parents[i] in previous]
        if children:
            layers.append(([previous.index(parents[i]) for i in children], children, T(rest[children] - rest[parents[children]])))
        order.extend(children)
        previous = children
    ordering = np.argsort(order)
    scale = cam.info['metres_per_scene_unit']
    body_ids = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
    body_weights = T([.65, .65, 1, 1, 1.6, 1.6, .5, .5, .9, .9, 1.2, 1.2])
    fitted, position = local.copy(), root.copy()
    with np.load(path.parent / (path.stem + '_phase.npz')) as z:
        phases = dict(z)
    if source_phase is not None:
        phases['phase'] = source_phase
    for shot in shots:
        ix = np.flatnonzero(cam.shot_ids == shot)
        with np.load(path.with_suffix('') / (shot + '.npz')) as z:
            np.testing.assert_array_equal(z['pts'], pts[ix])
            uv = T(np.concatenate((z['joint55_uv'][:, :22], z['skate6_uv'].reshape(len(ix), 12, 2)), axis=1))
        _, jac = cam.with_jacobian(nodes[ix] / scale, ix)
        J = T(jac / scale)
        readout = T(cam.readout_times(ix))[:, None] * (uv[:, :, 1] / 1079 - .5).clamp(-.5, .5)
        old = T(nodes[ix] - root[ix, None])
        seed = T(untwist(local[ix, :22], rotating[ix]))
        old_root = T(root[ix])
        active = T(np.clip(np.minimum(np.arange(len(ix)), np.arange(len(ix))[::-1]) / 5, 0, 1))
        target = T(whole[ix, 5:17, :2])
        quality = T(whole[ix, 5:17, 2] ** 2) * body_weights
        # If the detector assigns both hands to one visible wrist, preserve the
        # ambiguous limb separately with its existing source-conditioned prior.
        for side in (0, 1):
            close = (target[:, 4] - target[:, 5]).norm(dim=-1) < 12
            wrong = (target[:, 4 + side] - uv[:, 20 + side]).norm(dim=-1) > 1.5 * (target[:, 5 - side] - uv[:, 21 - side]).norm(dim=-1) + 16
            quality[:, 4 + side] *= torch.where(close & wrong, .12, 1.)
        shoe = T(whole[ix, 17:23].reshape(len(ix), 2, 3, 3))
        source_shoe = torch.stack((shoe[:, :, :2].mean(2), shoe[:, :, 2]), 2)
        track = T(tracked_uv[ix])
        tw = T(tracked_w[ix] ** 2)
        kw = T(knee_w[ix])
        rail, rail_w = T(steel[ix]), T(steel_w[ix])
        stance = T(np.clip((.10 - boots[ix, :, 3:, 2].min(2)) / .09, 0, 1) * ~flight[ix, None])
        native_z = T(boots[ix, :, 3:, 2].min(2))
        dz_floor = T(np.where(flight[ix], 0., 1.))
        elbow_prior = T([.21, .21, .21])
        if smooth_controls:
            from scipy.interpolate import BSpline
            from scipy.ndimage import gaussian_filter1d
            # Cubic controls span several exposures. An unobserved translation
            # along the viewing ray cannot switch branches on the next image.
            stride = 4
            u = np.arange(len(ix)) / stride
            knots = np.arange(-3, int(np.floor(u[-1])) + 5)
            basis = BSpline.design_matrix(u, knots, 3).tocsr()
            control_count = basis.shape[1]
            support_index = torch.as_tensor(basis.indices.reshape(-1, 4), device='cuda', dtype=torch.long)
            weights = T(basis.data.reshape(-1, 4))
            phase = phases['phase'][ix]
            unwrapped = np.zeros(len(ix))
            for block in np.split(np.flatnonzero(np.isfinite(phase)), np.flatnonzero(np.diff(np.flatnonzero(np.isfinite(phase))) > 1) + 1):
                if len(block) > 1:
                    unwrapped[block] = gaussian_filter1d(np.unwrap(phase[block]), 2., mode='nearest')
            inverse = T(Rotation.from_rotvec(np.c_[0*u, 0*u, -unwrapped]).as_matrix())
            # The second difference is used only within the same continuous
            # phase. Ignore rows straddling the edge of an annotated turn.
            phase_live = np.isfinite(phase)
            same = (phase_live[:-2] == phase_live[1:-1]) & (phase_live[1:-1] == phase_live[2:])
            same = T(same)
        else:
            control_count = len(ix)
        delta = torch.nn.Parameter(torch.zeros((control_count, 22, 3), device='cuda'))
        translation = torch.nn.Parameter(torch.zeros((control_count, 3), device='cuda'))
        opt = torch.optim.Adam([delta, translation], lr=.014)
        for it in range(201):
            if smooth_controls:
                d = (weights[:, :, None, None] * delta[support_index]).sum(1) * active[:, None, None]
                shift = (weights[:, :, None] * translation[support_index]).sum(1) * active[:, None]
            else:
                d = delta * active[:, None, None]
                shift = translation * active[:, None]
            rot = seed @ axis_angle_to_matrix(d)
            rr, xx = [rot[:, :1]], [shift[:, None]]
            for parent_idx, child, offset in layers:
                parent_r = rr[-1][:, parent_idx]
                xx.append(xx[-1][:, parent_idx] + (parent_r @ offset[:, :, None]).squeeze(-1))
                rr.append(parent_r @ rot[:, child])
            R = torch.cat(rr, 1)[:, ordering]
            j = torch.cat(xx, 1)[:, ordering]
            gear = j[:, [7, 8], None] + (R[:, [7, 8], None] @ mount[:, :, :, None]).squeeze(-1)
            xyz = torch.cat((j, gear.flatten(1, 2)), 1)
            mv = xyz - old
            row_delta = mv + readout[:, :, None] * torch.gradient(mv, spacing=.02, dim=0)[0]
            image = uv + (J @ row_delta[..., None]).squeeze(-1)
            gear_uv = image[:, 22:].reshape(-1, 2, 6, 2)
            loss = 3.8 * (quality * robust(image[:, body_ids] - target, 4.5)).mean()
            loss += 2.6 * (source_shoe[..., 2].square() * robust(gear_uv[:, :, 1:3] - source_shoe[..., :2], 4.)).mean()
            loss += 5.0 * (tw * robust(gear_uv[:, :, :3].mean(2) - track, 3.)).sum() / tw.sum().clamp_min(len(ix) * .18)
            old_gear = uv[:, 22:].reshape(-1, 2, 6, 2)
            loss += .42 * robust(gear_uv[:, :, 3:] - old_gear[:, :, 3:], 4.5).mean()
            if rail_w.any():
                seg = gear_uv[:, :, 4:] - gear_uv[:, :, 3:5]
                diff = rail[:, :, :, None] - gear_uv[:, :, None, 3:5]
                frac = ((diff * seg[:, :, None]).sum(-1) / seg.square().sum(-1)[:, :, None].clamp_min(.01)).clamp(0, 1)
                residual = (diff - frac[..., None] * seg[:, :, None]).square().sum(-1).amin(-1)
                loss += .55 * (rail_w[:, :, None] * (torch.sqrt(1 + residual / 3**2) - 1)).sum() / (5 * rail_w.sum())
            # Angular acceleration in local frames does not penalize sustained world spin.
            steps = rot[:-1].transpose(-1, -2) @ rot[1:]
            loss += .75 * torch.diff(steps, dim=0).square().sum((-1, -2)).mean() / .044**2
            loss += .24 * (steps[:, 1:] - torch.eye(3, device='cuda')).square().sum((-1, -2)).mean() / .12**2
            if smooth_controls:
                # Follow motion in the rotating body frame as well as on the
                # image. Adjacent source exposures constrain viewing-ray depth.
                rel = xyz[:, [4,5,7,8,18,19,20,21,25,27,31,33]] - shift[:, None]
                corot = (inverse[:, None] @ rel[..., None]).squeeze(-1)
                acc = torch.diff(corot, n=2, dim=0).square().sum(-1) * same[:, None]
                loss += 1.0 * acc.mean() / .010**2
                loss += .20 * acc.flatten().topk(max(1, acc.numel() // 25)).values.mean() / .020**2
                correction = (inverse[:, None] @ mv[:, [7,8,20,21,25,27,31,33], :, None]).squeeze(-1)
                loss += .65 * (torch.diff(correction, n=2, dim=0).square().sum(-1) * same[:, None]).mean() / .009**2
            loss += .18 * robust(mv[:, body_ids], .065).mean() + .24 * robust(shift, .026).mean()
            loss += .55 * d.square().sum(-1).mean() / .31**2 + .5 * d[:, 0].square().mean() / .12**2
            loss += .35 * torch.diff(shift, n=2, dim=0).square().sum(-1).mean() / .003**2
            loss += .15 * (d[:, 18:20] / elbow_prior).square().mean()
            posed_z = gear[:, :, 3:, 2].amin(2) + old_root[:, 2:3]
            loss += 1.6 * (stance * ((posed_z - native_z.clamp(min=-.01, max=.035)) / .019).square()).mean()
            loss += 2.1 * (dz_floor[:, None] * torch.relu(-posed_z - .006).square()).mean() / .017**2
            for side in (0, 1):
                use = kw[:, side] > 0
                if use.any():
                    h = surface_z(j[use] + old_root[use, None], R[use], knees[side])
                    loss += .7 * (kw[use, side] * (torch.sqrt(1 + (h / .015).square()) - 1)).mean()
            knee = rot[:, 4:6]
            bend = torch.atan2(knee[:, :, 2, 1], knee[:, :, 1, 1])
            loss += .55 * torch.relu(-bend - .025).square().mean() / .075**2
            loss += .5 * torch.relu(.985 - knee[:, :, 0, 0]).square().mean() / .045**2
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it in (90, 147, 180):
                opt.param_groups[0]['lr'] *= .46
        if not torch.isfinite(loss):
            raise ValueError('Non-finite native fit at ' + shot)
        fitted[ix, :22] = rot.detach().cpu().numpy()
        position[ix] += shift.detach().cpu().numpy()
        log(out, 'native_limb_fit', shot=shot, frames=len(ix), loss=float(loss.detach()))
    dest = path.parent / (version + '.npz')
    write_packet(dest, **dict(packet, local_quaternion=make_quat(fitted), pelvis_world_m=position,
        native_pose_sha256=_sha256(pose_path), native_boot_tracks_sha256=_sha256(spin_path),
        limb_parent_sha256=_sha256(path), limb_events_sha256=_sha256(events_path), limb_steel_sha256=_sha256(materials_path),
        source_time_spline_controls=smooth_controls))
    write_packet(path.parent / (version + '_phase.npz'), **phases)
    log(out, 'native_limb_fit_complete', path=str(dest), sha256=_sha256(dest))
    return dest
