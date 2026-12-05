"""Fit a filmed fingertip brush and kneel with the posed SMPL-X surface."""
import json

import numpy as np
from scipy.interpolate import BSpline
from scipy.interpolate import PchipInterpolator

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices, with_local_quaternions


def materials(packet, hand, knee, feature='fingertips',*,whole_leg=False):
    """Select the hand surface, distal pads and skin over the flexed knee."""
    with np.load(SMPLX_MODEL) as body:
        shaped = body['v_template'] + body['shapedirs'][:, :, :10] @ packet['betas']
        weights = body['weights']
        wrist = 20 + hand
        first = 25 + 15 * hand
        finger = weights[:, first:first + 15]
        hand_offset = shaped - packet['rest'][wrist]
        radius = np.linalg.norm(hand_offset, axis=1)
        if feature not in ('fingertips', 'palm_heel'):
            raise ValueError('Unknown filmed hand surface')
        hand_ids = np.flatnonzero((weights[:, wrist] + finger.sum(1) > .92) &
                                  (radius > (.014 if feature == 'palm_heel' else .045)))
        if feature == 'palm_heel':
            metacarpals = first + np.arange(0, 12, 3)
            direction = packet['rest'][metacarpals].mean(0) - packet['rest'][wrist]
            along = hand_offset[hand_ids] @ (direction / np.linalg.norm(direction))
            distal = (along >= .014) & (along <= .035) & (radius[hand_ids] < .051)
        else:
            distal = finger[hand_ids, 2::3].sum(1) > .55
        offset = shaped - packet['rest'][4 + knee]
        knee_ids = np.flatnonzero((np.linalg.norm(offset, axis=1) < .12) & (abs(offset[:, 1]) < .075) &
                                  (weights[:, 1 + knee] + weights[:, 4 + knee] > .8))
        if whole_leg:
            knee_ids=np.flatnonzero(weights[:,1+knee]+weights[:,4+knee]>.5)
        if not distal.any() or not len(knee_ids):
            raise ValueError('Missing shaped contact material')
        ids = np.r_[hand_ids, knee_ids]
        return shaped[ids], weights[ids], body['posedirs'][ids].reshape(-1, 486).T.copy(), len(hand_ids), np.flatnonzero(distal)


def surface(state, packet, material):
    shaped, weights, pose_dirs, _, _ = material
    joints, rotations = state['joints'], state['rotations']
    local = rotations[:, packet['parents'][1:]].swapaxes(-1, -2) @ rotations[:, 1:]
    pose = (local - np.eye(3)).reshape(len(joints), -1)
    posed = shaped + (pose @ pose_dirs).reshape(len(joints), -1, 3)
    shift = joints - (rotations @ packet['rest'][:, :, None])[..., 0]
    blend = (weights @ rotations.reshape(len(joints), 55, 9)).reshape(len(joints), -1, 3, 3)
    return (blend @ posed[..., None])[..., 0] + weights @ shift


def inputs(reg, path, reads):
    record, pts, _, camera = calibration(reg)
    motion = ProgrammeMotion(path)
    doc = json.loads(reads.read_text(encoding='utf8'))
    np.testing.assert_array_equal(pts, motion.packet['pts'])
    np.testing.assert_array_equal(doc['time_base'], motion.packet['time_base'])
    if (doc['source_sha256'] != record['source']['sha256'] or str(motion.packet['source_sha256']) != doc['source_sha256']
            or str(motion.packet['camera_sha256']) != record['camera']['sha256']):
        raise ValueError('Contact reads belong to another motion, film or camera')
    times = motion.times
    knee_range = doc.get('knee_on_ice_s',doc['hand_on_ice_s'])
    first = min(doc['hand_on_ice_s'][0], knee_range[0]) - .32
    last = max(doc['hand_on_ice_s'][1], knee_range[1]) + .32
    ix = np.flatnonzero((times >= first) & (times <= last))
    if not len(ix) or not np.all(camera.shot_ids[ix] == doc['shot']):
        raise ValueError('Contact crosses a cut')
    for row in doc['rows']:
        if row['pts'] not in pts[ix] or row['role'] not in ('fit', 'check'):
            raise ValueError('Unknown fingertip exposure')
    h = ('left', 'right').index(doc['hand'])
    k = ('left', 'right').index(doc.get('knee',doc['hand']))
    return motion, camera, doc, ix, h, k


def material_transport(packet, material, bones, local, base_local, base_j, base_r, rest, T):
    """Precompute the exact skinning tensors for a fitted subset of joints."""
    import torch
    shaped, weights, directions = material[:3]
    old_feature = (local[:, 1:] - np.eye(3)).reshape(len(local), -1)
    posed_base = T(shaped + (old_feature @ directions).reshape(len(local), -1, 3))
    columns = (9 * (np.array(bones)[:, None] - 1) + np.arange(9)).ravel()
    directions = T(directions[columns])
    influenced = np.flatnonzero(weights.max(0) > 0)
    influences = T(weights[:, influenced])
    drivers = []
    for joint in influenced:
        while joint and joint not in bones:
            joint = int(packet['parents'][joint])
        drivers.append(joint)
    def moved_skin(positions, rotations, locals_out):
        # Transport each descendant by its nearest changed ancestor. Blend all
        # material weights and the pose-corrective directions of every changed joint.
        driver_r = torch.stack([rotations.get(b, base_r[:, b]) for b in drivers], dim=1)
        transform = driver_r @ base_r[:, drivers].transpose(-1, -2)
        driver_j = torch.stack([positions.get(b, base_j[:, b]) for b in drivers], dim=1)
        joint_r = transform @ base_r[:, influenced]
        joint_j = driver_j + (transform @ (base_j[:, influenced] - base_j[:, drivers])[..., None])[..., 0]
        offset = joint_j - (joint_r @ rest[influenced, :, None])[..., 0]
        feature = (torch.stack([locals_out[b] for b in bones], 1) - base_local[:, bones]).flatten(1)
        posed = posed_base + (feature @ directions).reshape_as(posed_base)
        blended = (influences @ joint_r.flatten(2)).reshape(len(local), -1, 3, 3)
        return (blended @ posed[..., None])[..., 0] + influences @ offset
    return moved_skin


def fit(reg, out, path, reads, version, *, keep_leg=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    def tensor(array):
        return torch.as_tensor(array, device='cuda', dtype=torch.float32)

    motion, cam, doc, ix, h, k = inputs(reg, path, reads)
    p, t = motion.packet, motion.times[ix]
    material = materials(p, h, k, doc.get('contact_feature', 'fingertips'))
    hand_count, pads = material[-2:]
    loc = quat_matrices(p['local_quaternion'])
    state = motion(t)
    skin = surface(state, p, material)
    old_r, old_j = state['rotations'], state['joints']
    leg = [1 + k, 4 + k, 7 + k]
    arm = [13 + h, 16 + h, 18 + h, 20 + h]
    kneeling = 'knee_on_ice_s' in doc
    bones = leg + arm if kneeling and not keep_leg else arm
    hip, knee, ankle = leg
    clavicle, shoulder, elbow, wrist = arm
    rest = tensor(p['rest'])
    base_local = tensor(loc[ix])
    base_j, base_r = tensor(old_j), tensor(old_r)
    moved_skin = material_transport(p, material, bones, loc[ix], base_local, base_j, base_r, rest, tensor)
    def observed(key):
        a, b = doc[key]
        return tensor(ease((t - a + .04) / .04) * ease((b + .04 - t) / .04))
    hand_weight = observed('hand_on_ice_s')
    knee_weight = observed('knee_on_ice_s') if kneeling else 0.
    rows = [r for r in doc['rows'] if r['role'] == 'fit']
    observed_idx = np.searchsorted(p['pts'][ix], [r['pts'] for r in rows])
    samples = np.arange(observed_idx[0], observed_idx[-1] + 1)
    mark = 'palm_heel_uv' if doc.get('contact_feature') == 'palm_heel' else 'under_fingers_uv'
    target = tensor(PchipInterpolator(observed_idx, [r[mark] for r in rows])(samples))
    image_weight = tensor(np.where(np.isin(samples, observed_idx), 1., .35))
    scale = cam.info['metres_per_scene_unit']
    sample_xyz = skin[samples][:, pads]
    patch_uv, jac = cam.with_jacobian(sample_xyz / scale, ix[samples])
    readout = cam.readout_times(ix[samples])[:, None] * np.clip(patch_uv[:, :, 1] / 1079 - .5, -.5, .5)
    sample_uv, sample_J, sample_old = tensor(patch_uv), tensor(jac / scale), tensor(sample_xyz)
    joints_before = old_j[:, [knee, ankle, shoulder, elbow, wrist]]
    _, joint_J = cam.with_jacobian(joints_before / scale, ix)
    joint_J = tensor(joint_J / scale)
    u = np.arange(len(t)) / 2.5
    basis = BSpline.design_matrix(u, np.arange(-3, int(u[-1]) + 5), 3).toarray()
    basis *= ease(np.minimum(t - t[0], t[-1] - t) / .16)[:, None]
    B = tensor(basis)
    control = torch.nn.Parameter(tensor(np.zeros((B.shape[1], len(bones) * 3))))
    opt = torch.optim.Adam([control], lr=.022)
    joint_sigmas = tensor([7., 3.5, 6., 6., 5.])
    bend_axis = tensor([1., 0., 0.])
    row_dt = tensor(readout)[..., None]
    source_j = tensor(joints_before)
    fixed_mass = 'mass_plane_position_m' in p
    if fixed_mass:
        # The player keeps the prescribed centre of mass fixed when a hand
        # moves. Apply that same root displacement in both image and ice losses.
        mass_ids = p['mass_ids']
        centres = old_j[:, mass_ids] + (old_r[:, mass_ids] @ p['mass_offsets'][:, :, None])[..., 0]
        driven_mass = []
        for bone in bones:
            descendants = []
            for index, joint in enumerate(mass_ids):
                while joint and joint not in bones:
                    joint = int(p['parents'][joint])
                if joint == bone:
                    descendants.append(index)
            if descendants:
                weights = p['mass_fraction'][descendants]
                lever = np.sum((centres[:, descendants] - old_j[:, bone, None]) * weights[None, :, None], axis=1)
                driven_mass.append((bone, float(weights.sum()), tensor(lever)))
        rail = state['skates'][:, :, 3:, 2].min(axis=(1, 2))
        planted = tensor(ease((.016 - np.abs(rail)) / .012))
    for epoch in range(480):
        delta = (B @ control).reshape(len(t), len(bones), 3)
        locals_out, positions, rotations = {}, {}, {}
        for i, bone in enumerate(bones):
            parent = int(p['parents'][bone])
            parent_r = rotations.get(parent, base_r[:, parent])
            parent_j = positions.get(parent, base_j[:, parent])
            positions[bone] = parent_j + parent_r @ (rest[bone] - rest[parent])
            if bone == ankle:
                # Preserve the steel orientation measured on the native image.
                locals_out[bone] = parent_r.transpose(1, 2) @ base_r[:, bone]
            else:
                turn = delta[:, i] * bend_axis if bone == knee else delta[:, i]
                locals_out[bone] = base_local[:, bone] @ axis_angle_to_matrix(turn)
            rotations[bone] = parent_r @ locals_out[bone]
        xyz = moved_skin(positions, rotations, locals_out)
        root_delta = torch.zeros_like(base_j[:, 0])
        if fixed_mass:
            for bone, weight, lever in driven_mass:
                turn = rotations[bone] @ base_r[:, bone].transpose(1, 2)
                root_delta = root_delta + weight * (base_j[:, bone] - positions[bone]) + lever - (turn @ lever[..., None])[..., 0]
            xyz = xyz + root_delta[:, None]
        hand_xyz, knee_xyz = xyz[:, :hand_count], xyz[:, hand_count:]
        hand_z = hand_xyz[:, :, 2].amin(1)
        knee_z = knee_xyz[:, :, 2].amin(1)
        loss = (hand_weight * (hand_z / .0014).square() + knee_weight * (knee_z / .0015).square()).mean()
        loss += (hand_z.clamp_max(0).square() + knee_z.clamp_max(0).square()).mean() / .0016**2
        speed = torch.gradient(hand_xyz[:, pads], spacing=float(np.median(np.diff(t))), dim=0)[0]
        moved = hand_xyz[samples][:, pads] - sample_old + row_dt * speed[samples]
        uv = sample_uv + (sample_J @ moved[..., None])[..., 0]
        projected = ((uv - target[:, None]) / 3.0).square().sum(-1)
        loss += 3.0 * (image_weight * (projected + (hand_xyz[samples][:, pads, 2] / .004).square()).amin(1)).mean()
        dj = torch.stack([positions.get(b,base_j[:,b]) for b in (knee, ankle, shoulder, elbow, wrist)], dim=1) + root_delta[:,None] - source_j
        if fixed_mass:
            loss += (planted * (root_delta[:, 2] / .0014).square()).mean()
        loss += ((joint_J @ dj[..., None])[..., 0].square().sum(-1) / joint_sigmas.square()).mean()
        loss += .6 * (dj[:, 1] / .018).square().mean() + .25 * (delta / .2).square().mean()
        loss += (torch.diff(delta, n=2, dim=0) / .011).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch in (210, 320, 390):
            opt.param_groups[0]['lr'] *= .4
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite ice brush fit')
    quat=p['local_quaternion'].copy()
    for bone, rotation in locals_out.items():
        quat[ix,bone]=make_quat(rotation.detach().cpu().numpy())
    dest = path.parent / (version + '.npz')
    hashes = list(np.atleast_1d(p.get('ice_brush_source_hashes',p.get('ice_brush_reads_sha256',[]))).astype(str))
    hashes = list(dict.fromkeys([*hashes,_sha256(reads)]))
    revised=with_local_quaternions(p,quat,ice_brush_parent_sha256=_sha256(path),
                                   ice_brush_reads_sha256=_sha256(reads),ice_brush_source_hashes=hashes)
    if 'mass_plane_position_m' in p:
        from .programme_mass_height import synchronize_native_root
        synchronize_native_root(revised)
        unchanged=np.ones(len(quat),bool)
        unchanged[max(0,ix[0]-1):ix[-1]+2]=False
        revised['pelvis_world_m'][unchanged]=p['pelvis_world_m'][unchanged]
        revised['pelvis_velocity_offset_m_s'][unchanged]=p['pelvis_velocity_offset_m_s'][unchanged]
    write_packet(dest,**revised)
    with np.load(path.parent / (path.stem + '_phase.npz')) as phase:
        write_packet(path.parent / (version + '_phase.npz'), **dict(phase))
    log(out, 'filmed_hand_knee_brush', path=str(dest), sha256=_sha256(dest), exposures=len(ix))
    return dest


def review(reg, path, reads, *, filename='ice_brush_review.json'):
    motion, cam, doc, ix, h, k = inputs(reg, path, reads)
    p, t = motion.packet, motion.times[ix]
    feature = doc.get('contact_feature', 'fingertips')
    mat = materials(p, h, k, feature)
    count, pads = mat[-2:]
    # Test the same continuously evaluable motion at native and quarter exposures.
    sub = np.linspace(t[0], t[-1], 4 * (len(t) - 1) + 1)
    xyz = surface(motion(sub), p, mat)
    hz, kz = xyz[:, :count, 2].min(1), xyz[:, count:, 2].min(1)
    rows = []
    for row in doc['rows']:
        i = np.searchsorted(p['pts'][ix], row['pts'])
        points = xyz[None, i * 4, pads]
        scale = cam.info['metres_per_scene_unit']
        uv = cam.project(points / scale, ix[i:i + 1])
        dt = cam.readout_times(ix[i:i + 1])[:, None] * np.clip(uv[:, :, 1] / 1079 - .5, -.5, .5)
        velocity = (xyz[i * 4 + 1, pads] - xyz[i * 4 - 1, pads]) / (sub[i * 4 + 1] - sub[i * 4 - 1])
        uv = cam.project((points + dt[..., None] * velocity) / scale, ix[i:i + 1])[0]
        mark = 'palm_heel_uv' if feature == 'palm_heel' else 'under_fingers_uv'
        error = np.linalg.norm(uv - row[mark], axis=1)
        # Only compare visible tip marks to distal skin close to the hand's ice-facing surface.
        near = points[0, :, 2] <= hz[4 * i] + .012
        error_key = 'nearest_lower_palm_heel_px' if feature == 'palm_heel' else 'nearest_lower_pad_px'
        rows.append(dict(row, **{error_key: float(error[near].min()) if near.any() else None},
                         hand_height_m=float(hz[4 * i])))
    def contact(z, key):
        a, b = doc[key]
        inside = (sub >= a - 1e-9) & (sub <= b + 1e-9)
        return dict(samples=int(inside.sum()), minimum_m=float(z[inside].min()),
                    maximum_m=float(z[inside].max()), median_abs_m=float(np.median(abs(z[inside]))),
                    full_window_minimum_m=float(z.min()))
    report = dict(parameter_sha256=_sha256(path), source_sha256=doc['source_sha256'], reads_sha256=_sha256(reads),
                  camera_sha256=str(p['camera_sha256']),source_readings=reads.name,
                  contact_feature=feature, hand=contact(hz, 'hand_on_ice_s'), rows=rows)
    if 'knee_on_ice_s' in doc:
        report['knee'] = contact(kz, 'knee_on_ice_s')
    dest = path.with_suffix('') / filename
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding='utf8')
    return report
