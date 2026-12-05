"""Refine filmed ice contacts using the posed skin, both rigid skates and the saved COM."""
import json
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import ConvexHull

from rinkspace.viewer3d.data import CachedSequence, ResultCatalog

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_mass_height import synchronize_native_root
from .programme_seed import write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices, with_local_quaternions


def lowest_surface_samples(mesh, labels):
    """Keep the lowest posed skin samples of each limb at each exposure."""
    groups = ((1, 4), (2, 5), (7, 10), (8, 11), (16, 18), (17, 19), (20,), (21,))
    frames = len(mesh.vertices)
    points = np.empty((frames, len(groups), 8, 3), dtype=np.float32)
    owners = np.empty(points.shape[:-1], dtype=np.int64)
    for group, joints in enumerate(groups):
        vertices = np.flatnonzero(np.isin(labels, joints))
        for start in range(0, frames, 96):
            stop = min(start + 96, frames)
            skin = np.asarray(mesh.vertices[start:stop])[:, vertices]
            low = np.argpartition(skin[:, :, 2], 7, axis=1)[:, :8]
            points[start:stop, group] = np.take_along_axis(skin, low[:, :, None], axis=1)
            owners[start:stop, group] = labels[vertices[low]]
    return points, owners


def fit(reg, path, destination, events, contacts, *, interval=None, ice_band_m=None,
        finishing_slide=None):
    """Adjust local joints continuously inside affected intervals at fixed mass trajectory."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    record, pts, _, camera = calibration(reg)
    model = ProgrammeMotion(path)
    packet = model.packet
    np.testing.assert_array_equal(pts, packet['pts'])
    if 'mass_plane_position_m' not in packet or 'mass_height_pts' not in packet:
        raise ValueError('A fitted whole-body mass trajectory is required')
    event_doc, contact_doc = [json.loads(f.read_text(encoding='utf8')) for f in (events, contacts)]
    for doc in (event_doc, contact_doc):
        if doc['source_sha256'] != record['source']['sha256']:
            raise ValueError('Ice contact readings belong to another film')
        if 'time_base' in doc:
            np.testing.assert_array_equal(doc['time_base'], packet['time_base'])
    if str(packet['camera_sha256']) != record['camera']['sha256']:
        raise ValueError('Camera and motion disagree')
    catalog = ResultCatalog(reg.parents[4], config=path.with_suffix('')/'player'/'viewer3d.json')
    mesh = CachedSequence.from_variant(catalog, catalog.variants[0])
    if mesh.meta['variant']['parameter_sha256'] != _sha256(path):
        raise ValueError('Ice witnesses belong to another mesh')
    with np.load(SMPLX_MODEL) as body:
        labels = skin_assignment(SimpleNamespace(weights=body['weights']))
    skin, owners = lowest_surface_samples(mesh, labels)
    gear = packet['skate_mesh_local_m']
    hull_ids = np.unique(np.concatenate([ConvexHull(foot).vertices for foot in gear]))
    hull = np.concatenate([gear[:, hull_ids], packet['mount_local_m'][:, 3:]], axis=1)
    times = model.times
    state = model(times)
    ankle_ids = [7, 8]
    feet = state['joints'][:, ankle_ids, None] + np.einsum(
        'nsij,svj->nsvi', state['rotations'][:, ankle_ids], hull)
    old_heights = np.column_stack((skin[..., 2].min(2), feet[..., 2].min(2)))
    wanted = np.zeros_like(old_heights, dtype=bool)
    for row in contact_doc['knee_contacts']:
        a, b = row['range']
        wanted[:, int(row['side'] == 'right')] |= (a <= times) & (times <= b)
    for row in event_doc.get('palm_support', []):
        a, b = row['range']
        wanted[:, 6 + int(row['side'] == 'right')] |= (a <= times) & (times <= b)
    if finishing_slide is not None:
        finish=json.loads(finishing_slide.read_text(encoding='utf8'))
        if finish['source_sha256']!=str(packet['source_sha256']):
            raise ValueError('The finishing contact belongs to another original')
        np.testing.assert_array_equal(finish['time_base'],packet['time_base'])
        for group,side,field in [(0,'contact_knee','knee_contact_from_s'),(6,'low_hand','palm_contact_from_s')]:
            wanted[:,group+int(finish[side]=='right')] |= (times>=finish[field])&(times<=finish['range'][1])
    for jump in contact_doc.get('jumps', []):
        for row in jump['ground']:
            a, b = row['range']
            wanted[:, 8 + int(row['side'] == 'right')] |= (a <= times) & (times <= b)
    # A near miss within the image/depth uncertainty has no force attached to it.
    # Photographed contacts and physically substantial incursions activate local edits.
    problem = (old_heights < -.013) | (wanted & (old_heights > .032))
    if ice_band_m is not None:
        if not np.isfinite(ice_band_m) or ice_band_m <= 0:
            raise ValueError('The contact uncertainty must be positive')
        problem = (old_heights < -ice_band_m) | (wanted & (old_heights > max(.032,ice_band_m)))
    if interval is not None:
        lo,hi=interval
        if not times[0]<=lo<hi<=times[-1]:
            raise ValueError('Ice contact interval is outside the native clock')
        problem &= ((times>=lo)&(times<=hi))[:,None]
    envelope = gaussian_filter1d(maximum_filter1d(problem.astype(float), 19, axis=0), 3., axis=0)
    alive = envelope.max(axis=1) > .001
    rows = np.flatnonzero(alive)
    spans = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1) if rows.size else []
    parents = packet['parents']
    controlled = [1, 2, 4, 5, 7, 8, 13, 14, 16, 17, 18, 19, 20, 21]
    rest = packet['rest']
    offsets = rest - rest[parents]
    mass_ids = packet['mass_ids']
    rotations = packet['local_quaternion'].copy()
    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device='cuda')
    def rotate(matrix, vector):
        return (matrix @ vector.unsqueeze(-1)).squeeze(-1)
    def robust(value):
        return torch.sqrt(1 + value.square()) - 1
    foot_hull = tensor(hull)
    mass_offsets, mass_fractions = tensor(packet['mass_offsets']), tensor(packet['mass_fraction'])
    limb_groups = ((0,2,8),(1,3,9),(4,6),(5,7))
    sides = [0,1,0,1,0,1,2,3,2,3,2,3,2,3]
    for ix in spans:
        local = quat_matrices(rotations[ix])
        old = state['joints'][ix, :22]
        original = tensor(old)
        base = tensor(local[:, :22])
        frames = np.arange(len(ix))[:, None, None]
        assigned = owners[ix]
        anchor = np.einsum('...ji,...j->...i', state['rotations'][ix][frames, assigned],
                           skin[ix] - state['joints'][ix][frames, assigned])
        anchor = tensor(anchor)
        assigned = torch.as_tensor(assigned, device='cuda')
        frames = torch.as_tensor(frames, device='cuda')
        old_mass = tensor(state['com'][ix])
        gate = tensor(np.stack([envelope[ix][:, g].max(1) for g in limb_groups], axis=1)[:, sides])
        original_uv, image_jac = camera.with_jacobian(old / camera.info['metres_per_scene_unit'], ix)
        jac = tensor(image_jac / camera.info['metres_per_scene_unit'])
        photo_weight = tensor(np.isfinite(original_uv).all(2))[:, :, None]
        contact = tensor(wanted[ix])
        active = tensor(envelope[ix])
        old_gear = tensor(feet[ix])
        variable = torch.nn.Parameter(tensor(np.zeros((len(ix), len(controlled), 3))))
        optimizer = torch.optim.Adam([variable], lr=.024)
        old_z = tensor(old_heights[ix])
        prior = tensor(offsets[:22])
        for epoch in range(145):
            angles = gate[:, :, None] * variable
            edited = base[:, controlled] @ axis_angle_to_matrix(angles)
            changed = dict(zip(controlled, edited.unbind(1)))
            pos, orient = [original[:, 0]], [base[:, 0]]
            for joint in range(1, 22):
                parent = parents[joint]
                pos.append(pos[parent] + rotate(orient[parent], prior[joint]))
                orient.append(orient[parent] @ changed.get(joint, base[:, joint]))
            pos = torch.stack(pos, 1)
            orient = torch.stack(orient, 1)
            mass = ((pos[:, mass_ids] + rotate(orient[:, mass_ids], mass_offsets))
                    * mass_fractions[None, :, None]).sum(1)
            pos = pos + (old_mass - mass)[:, None]
            moved = pos[frames, assigned] + rotate(orient[frames, assigned], anchor)
            steel = pos[:, ankle_ids, None] + rotate(orient[:, ankle_ids, None], foot_hull)
            height = torch.cat([moved[..., 2].amin(2), steel[..., 2].amin(2)], axis=1)
            depth = torch.relu(-(.002 if ice_band_m is None else ice_band_m) - height)
            loss = 5 * (active * (depth / .010).square()).sum() / active.sum().clamp_min(1)
            loss += .34 * (depth.amax() / .010).square()
            contact_miss = torch.relu(height - (.013 if ice_band_m is None else ice_band_m))
            loss += 2 * (contact * (contact_miss / .015).square()).sum() / contact.sum().clamp_min(1)
            # Starting a correction on one side must not free the other support.
            supporting = (old_z[:, 8:].abs() < .025) & (old_z[:, 8:] >= -.013)
            loss += .8 * (supporting * (torch.relu((height[:, 8:] - old_z[:, 8:]).abs() - .01) / .015).square()).mean()
            joint_delta = pos - original
            gear_delta = steel - old_gear
            uv_change = rotate(jac, joint_delta)
            gear_pixels = rotate(jac[:, ankle_ids, None], gear_delta)
            loss += .58 * robust(photo_weight * uv_change / 3.8).mean()
            if finishing_slide is not None:
                # A nearby camera can turn a small lift through the ice into
                # a large displacement from the photographed glove. Keep the
                # visible wrist, knee and blade on their existing image paths.
                body_pixels=uv_change[:,[4,5,18,19,20,21]].norm(dim=-1)
                skate_pixels=gear_pixels.norm(dim=-1).flatten(1)
                departure=torch.cat((body_pixels,skate_pixels),1).amax(1)
                extra=(departure-5).relu()
                loss+=1.1*(extra/3).square().mean()+.42*(extra.amax()/3).square()
            loss += .75 * robust(gear_pixels / 3.6).mean() + .18 * robust(gear_delta / .035).mean()
            loss += .25 * robust(joint_delta / .037).mean() + .35 * robust(angles / .25).mean()
            # Knees flex about their local lateral axis. Retain freedom at the ankles.
            loss += .75 * robust(angles[:, 2:4, 1:] / .055).mean()
            if len(ix) >= 3:
                loss += .85 * robust(torch.diff(joint_delta, n=2, dim=0) / .0028).mean()
                loss += .80 * robust(torch.diff(gear_delta, n=2, dim=0) / .0028).mean()
                loss += .48 * robust(torch.diff(angles, n=2, dim=0) / .012).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch in (72, 112):
                optimizer.param_groups[0]['lr'] *= .42
        rotations[np.ix_(ix, controlled)] = make_quat(edited.detach().cpu().double().numpy())
    fitted = with_local_quaternions(packet, rotations)
    synchronize_native_root(fitted)
    fitted['surface_ice_parent_sha256'] = _sha256(path)
    fitted['surface_ice_observations_sha256'] = np.asarray([_sha256(events), _sha256(contacts)])
    if finishing_slide is not None:
        fitted['surface_finishing_slide_sha256']=_sha256(finishing_slide)
    write_packet(destination, **fitted)
    with np.load(path.with_stem(path.stem + '_phase')) as phase:
        write_packet(destination.with_stem(destination.stem + '_phase'), **dict(phase))
    return destination
