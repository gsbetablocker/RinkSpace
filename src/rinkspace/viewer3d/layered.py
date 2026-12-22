"""Publish a layered programme to the native full-body player (body_cuda).

The video catalogue indexes distinct *native* PTS. A second catalogue indexes
the continuous motion, including correctly solved samples through switch gaps.
The latter never substitutes motion timestamps for source video timestamps.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np

from rinkspace import ptz_storage
from rinkspace.rink_optics import project_optical
from rinkspace.storage import configured_data_root
from .data import digest, load_npz, programme_body_presentation


def _read(path):
    return path.read_text(encoding='utf8')


def _checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Binding changed: {path}')
    return path


def clock_samples(camera, domain, gap_step_ns=10_000_000, *, motion_window=None):
    """Keep all native frames or one sample per capture time plus solved gap samples."""
    axis = camera.motion_axis()
    if motion_window is not None and domain != 'motion':
        raise ValueError('Presentation windows apply only to motion playback')
    if domain == 'source':
        # Highest contribution for frame metadata only. Keep all layers for projection.
        order = np.argsort(-camera.weight, kind='stable')
        _, sel = np.unique(camera.frame[order], return_index=True)
        rows = order[sel]
        times = camera.motion_ns[rows]
        pts, tb = camera.pts[rows], camera.time_base
        state = axis.row_to_state[rows]
    elif domain == 'motion':
        from calibration.program_tracking.body_tracking.exposure_body_fit import primary
        period = round(1e9 * camera.motion_rate[1] / camera.motion_rate[0])
        if gap_step_ns <= 0:
            raise ValueError('Positive substep required')
        extra = [t for a, b in zip(axis.time_ns, axis.time_ns[1:]) if b-a > period
                 for t in range(int(a + gap_step_ns), int(b), gap_step_ns)]
        times = np.sort(np.r_[axis.time_ns, np.asarray(extra, np.int64)])
        state = np.full(len(times), -1, np.int64)
        state[np.searchsorted(times, axis.time_ns)] = np.arange(len(axis.time_ns))
        if motion_window is not None:
            # A reconstructed lead-in has no fitted state or native image row.
            # Keep all original state indices, including those after a switch gap.
            origin, join, last, step = (motion_window[k] for k in (
                'origin_ns', 'first_fitted_ns', 'last_fitted_ns', 'lead_step_ns'))
            if (not all(type(v) is int for v in (origin, join, last, step))
                    or not origin <= join < last or step <= 0
                    or join not in axis.time_ns or last not in axis.time_ns
                    or (join-origin) % step):
                raise ValueError('Invalid motion playback window or fitted endpoints')
            keep = (times >= join) & (times <= last)
            lead = np.arange(origin, join, step, dtype=np.int64)
            times = np.concatenate((lead, times[keep]))
            state = np.concatenate((np.full(len(lead), -1, np.int64), state[keep]))
        rows = primary(camera)[state]
        pts, tb = times, np.array([1, 1_000_000_000])
    else:
        raise ValueError('Unknown playback domain')
    gaps = state < 0
    return dict(pts=pts, time_base=tb, motion_ns=times, motion_state=state,
                source_pts=np.where(gaps, -1, camera.pts[rows]), source_time_base=camera.time_base,
                source_frame=np.where(gaps, -1, camera.frame[rows]),
                source_shot=np.where(gaps, '', camera.shot[rows]),
                source_row=np.where(gaps, -1, rows), delay_ms=np.where(gaps, 0, camera.delay_ms[rows]))


def _rink(folder, reg, lock_path, data):
    from calibration.program_tracking.body_tracking.programme_world_player import dump, write_packet
    from rinkspace.rink_bundle import board_surface
    from rinkspace.rink_optics import LipProfile

    lock = json.loads(_read(lock_path))
    if lock['sha256'] != reg['scene_sha256']:
        raise ValueError('Mismatched scene geometry')
    geo = json.loads(_read(_checked(lock_path.parent / lock['geometry'], lock['sha256'])))
    asset = data / lock['data_relative'] / 'contours.json'
    rings = json.loads(_read(_checked(asset, lock['assets_sha256'][asset.name])))['rings']
    ice, board = geo['ice'], geo['boards']
    half = np.array([ice['length_m'], ice['width_m']]) / 2
    radius = ice['radius_m']
    xyz, cuts = [], []

    def add(key, kind, points):
        start = len(xyz)
        xyz.extend(points)
        cuts.append(dict(id=key, kind=kind, begin=start, end=len(xyz)))

    length = ice['length_m']
    shape = (ice['width_m'], radius)
    perimeter = 2*(length + ice['width_m'] - 4*radius) + 2*np.pi*radius
    stations = np.linspace(0., perimeter, int(np.ceil(perimeter/.12))+1)
    bottom = board_surface(stations, 0., shape, length)
    offset = board['top_outward_m']
    if 'upper_profile' in board:
        profile = board['upper_profile']
        lip = LipProfile(profile['knots_x_outward_m'], profile['side_y'])
        offset += lip.offset(*bottom[:, :2].T)
    top = board_surface(stations, board['height_m'], shape, length, offset=offset)
    add('board/continuous/bottom', 'board', bottom)
    add('board/continuous/top', 'board', top)
    for name, outlines in rings.items():
        for i, pts in enumerate(outlines):
            xy = np.asarray(pts, float)[:, :2]
            add(f'ink/{name}/{i}', 'installed_artwork_polyline', np.c_[np.vstack((xy, xy[0])), np.zeros(len(xy)+1)])
    write_packet(folder/'review_scene.npz', xyz=np.asarray(xyz))
    dump(folder/'review_scene.json', dict(cuts=cuts, geometry_value_sha256=lock['sha256']))
    write_packet(folder/'camera_snapshot.npz', board=np.r_[half, radius, board['height_m']],
                 camera_sha256=reg['sha256'])


def _assessed_layers(camera, score_path):
    """Use the actual fitted slot assignments, including reviewed side changes."""
    axis = camera.motion_axis()
    with np.load(score_path, allow_pickle=False) as score:
        np.testing.assert_array_equal(score['motion_ns'], axis.time_ns)
        np.testing.assert_array_equal(score['layer_state'], axis.row_to_state)
        layers = {}
        for name in ('frame', 'pts', 'shot'):
            layers[name] = score['layer_'+name]
            np.testing.assert_array_equal(layers[name], getattr(camera, name))
        layers['whole'] = score['obs']
        prediction = score['prediction'][:, :17]
    n = len(camera.pts)
    if layers['whole'].shape != (n,17,3) or prediction.shape != (n,17,2):
        raise ValueError('Inconsistent assessed layer dimensions')
    return layers, prediction


def _projections(camera, state, packet, ledger, ledger_digest, clock, *, prediction=None):
    """Project the fit's actual body landmarks and both steel edges in sensor space."""
    from calibration.program_tracking.body_tracking.exposure_body_fit import coco_xyz
    J, R = state['joints'], state['rotations']
    coco = coco_xyz(packet, J, R)
    blade = packet['skate_edge_local_m']
    row = camera.motion_axis().row_to_state
    native = clock['source_row']
    for field in ('frame', 'pts', 'shot'):
        np.testing.assert_array_equal(ledger[field], getattr(camera, field))
    obs = ledger['whole'][:, :17]
    uv = np.empty((len(row), 17, 2))
    rails = np.empty((len(row), *blade.shape[:-1], 2), np.float32)
    for i, (k, q) in enumerate(zip(row, camera.c)):
        xyz = J[k, 7:9, None, None] + np.einsum('fij,fbcj->fbci', R[k, 7:9], blade)
        projected = project_optical(q, np.vstack((coco[k], xyz.reshape(-1, 3))))
        uv[i] = projected[:17]
        rails[i] = projected[17:].reshape(rails[i].shape)
    extra = np.setdiff1d(np.arange(len(row)), native)
    if prediction is not None:
        np.testing.assert_allclose(uv, prediction, rtol=0., atol=.001,
                                   err_msg='Score and rendered motion differ on the frozen camera')
    valid = np.isfinite(obs).all(-1) & (obs[..., 2] > 0)
    return dict(source_pts=clock['pts'], source_uv_native=obs[native, :, :2],
                source_observation_objective_use=valid[native],
                source_body_model_joint_ids=np.broadcast_to(np.arange(17), (len(native), 17)),
                source_observation_ledger_sha256=ledger_digest, COCO_uv=uv[native], blade_uv=rails[native],
                other_frame=np.searchsorted(clock['pts'], camera.pts[extra]), other_uv=obs[extra, :, :2],
                other_use=valid[extra], other_COCO=uv[extra], other_blade=rails[extra],
                other_shot=camera.shot[extra], other_weight=camera.weight[extra],
                source_q16=camera.c[native], other_q16=camera.c[extra])


def _fullbody(folder, packet, state, parameter_sha, unknown, clock, overlay):
    from calibration.program_tracking.body_tracking.programme_world_player import equipment, write_packet
    from calibration.program_tracking.body_tracking.rebuild_body_geometry import CompactBody
    J, R = state['joints'], state['rotations']
    n = len(J)
    P, Q = J[:, 0], R[:, 0]
    G = P.copy()
    G[:, 2] = 0.
    local = R.copy()
    local[:, 1:] = R[:, packet['parents'][1:]].swapaxes(-1, -2) @ R[:, 1:]
    hand = local[:, 25:].reshape(n, 2, 15, 3, 3)
    shape = CompactBody(folder/'compact_smplx.npz', packet['betas'], 1.)
    points, skeletal = [], []
    for start in range(0, n, 48):
        sl = slice(start, start+48)
        co, joints, _ = shape.forward_rotations(local[sl, 1:22], hand_local_R=hand[sl])
        compact = P[sl, None]+joints@Q[sl].swapaxes(1,2)
        np.testing.assert_allclose(compact, J[sl, :22], rtol=0., atol=2.e-5)
        skeletal.extend(compact)
        points.extend(P[sl, None]+co@Q[sl].swapaxes(1,2))
    gear = J[:, 7:9, None]+np.einsum('nfij,fkj->nfki', R[:, 7:9], equipment(packet))
    mesh = {name:packet[name] for name in ('skate_mesh_local_m','skate_mesh_faces','skate_mesh_regions',
                                          'skate_mesh_parts','skate_cavity_local_m','skate_cavity_faces',
                                          'skate_edge_local_m')}
    for k in ('lining_vertex','lining_local_m','lining_side','lining_mix',
              'lining_cuff_contact','skate_upper_rings','skate_lip_index','shoe_mount_basis'):
        if k in packet:
            mesh[k] = packet[k]
    from calibration.program_tracking.body_tracking.programme_skate_assembly import upper_motion_fields
    moving = upper_motion_fields(packet,len(packet['motion_state_ns']))
    if moving:
        coeff = moving['skate_upper_coefficients']
        x = packet['motion_state_ns']
        y = clock['motion_ns']
        if len(x)<2 or np.any(np.diff(x)<=0) or y.min()<x[0] or y.max()>x[-1]:
            raise ValueError('Invalid upper motion timestamps')
        # Source time repeats and can reverse across the cut. Scatter these
        # after interpolation on the strictly increasing motion clock.
        values = np.stack([np.interp(y-x[0],x-x[0],c) for c in coeff.reshape(len(x),-1).T],1)
        moving['skate_upper_coefficients'] = values.reshape(len(y),*coeff.shape[1:]).astype('f')
        mesh.update(moving)
    result = folder/'player_motion.npz'
    # Contact solves store the complete local finger rotations in the fitted
    # motion. An older, optional label describes their origin, not their values.
    hand_origin = packet.get('hand_fit_origin', packet.get('hand_pose_origin'))
    if hand_origin is None:
        hand_origin = ('Stored finger rotations with fitted grasp intervals'
                       if 'grasp_motion_json' in packet else 'Stored local finger rotations')
    write_packet(result, **mesh, **overlay, pts=clock['pts'], P_world_mid=P, Q_world_mid=Q, G_world_mid=G,
                 local_R_mid=local[:, 1:22], hand_local_R_mid=hand, hand_pose_origin=str(hand_origin),
                 native22_world_mid=skeletal, COCO_world_mid=points, gear_world_mid=gear, boot_world_mid=gear[:, :, :14],
                 blade_world_mid=gear[:, :, 14:], com_world_mid=state['com'], blade_material_world_mid=state['skates'][:, :, 3:],
                 source_lower_body_inferred=unknown, window_mask=np.ones(n, bool), body_length_ratio=1.,
                 metres_per_scene_unit=1., solver_metres_per_scene_unit=1., parameter_sha256=parameter_sha,
                 source_sha256=packet['source_sha256'], camera_sha256=packet['camera_sha256'],
                 skate_upper_binding='saved_coefficients' if moving else 'rigid_registered_ankle',
                 skate_ankle_rotation=R[:, 7:9].astype('f'),
                 skate_ankle_origin=J[:, 7:9].astype('f'))
    return result


def check_layered(catalog, variant, sequence):
    """Verify a published clock, camera binding and decoded pixels without creating a window."""
    from rinkspace.exposure_camera import ExposureCamera
    from .source import SourceVideo, read_body_overlay, body_overlay_primitives

    domain = catalog.config['clock_domain']
    path = _checked(Path(catalog.config['clock_camera']), catalog.config['camera_sha256'])
    camera = ExposureCamera.load(path)
    window = catalog.config.get('motion_window')
    expected = clock_samples(camera, domain, motion_window=window)
    for key, value in expected.items():
        np.testing.assert_array_equal(catalog.packet[key], value, err_msg=key)
    if (not np.isfinite(catalog.packet['motion_velocity']).all() or
            catalog.packet['motion_velocity'].shape != (len(catalog.pts),3)):
        raise ValueError('Invalid saved motion derivative')
    geometry = catalog.scene_geometry()
    if not np.isfinite(geometry['xyz']).all() or geometry['top'].shape != geometry['bottom'].shape:
        raise ValueError('Invalid layered rink geometry')
    stats = dict(clock=domain, motion_states=len(camera.motion_axis().time_ns),
                 motion_only_samples=int(np.sum(expected['source_row'] < 0)),
                 surface_vertices=sequence.vertices.shape[1])
    if window is not None:
        lead = expected['motion_ns'] < window['first_fitted_ns']
        with np.load(catalog.result_path(variant), allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['presentation_inferred'], lead)
            if not saved['source_lower_body_inferred'][lead].all():
                raise ValueError('Unmarked inferred lead-in')
        stats.update(presentation_inferred=int(lead.sum()),
                     retained_fitted_states=int((expected['motion_state'] >= 0).sum()))
    if domain == 'motion':
        return stats
    overlay = read_body_overlay(catalog.result_path(variant), catalog.pts)
    source_rows = expected['source_row']
    secondary = np.setdiff1d(np.arange(len(camera.pts)), source_rows)
    np.testing.assert_array_equal(overlay['source_q16'], camera.c[source_rows])
    np.testing.assert_array_equal(overlay['other_q16'], camera.c[secondary])
    np.testing.assert_array_equal(catalog.pts[overlay['other_frame']], camera.pts[secondary])
    np.testing.assert_array_equal(overlay['other_shot'], camera.shot[secondary])
    # Spot-check both sides of the largest delays as well as the whole dissolve.
    delay_change = np.flatnonzero(np.diff(expected['delay_ms'])) + 1
    probe = np.unique(np.r_[0, delay_change-1, delay_change, overlay['other_frame'], len(catalog.pts)-1])
    state = sequence.state
    decoder = SourceVideo(catalog.source_video, catalog.time_base)
    try:
        for index in probe:
            decoder.read(int(catalog.pts[index]))
            lines = body_overlay_primitives(overlay,index,show_model=True)
            count = sum(item['evidence_kind']=='model_edge_projection' for item in lines)
            if count != 4*(1+np.count_nonzero(overlay['other_frame']==index)):
                raise ValueError('Missing blade projections')
            rails = state['skate_ankle_origin'][index,:,None,None] + np.einsum(
                'fij,fbcj->fbci', state['skate_ankle_rotation'][index], state['skate_edge_local_m'])
            uv = project_optical(camera.c[source_rows[index]], rails.reshape(-1,3))
            np.testing.assert_allclose(overlay['blade_uv'][index].reshape(-1,2), uv, rtol=0., atol=.01)
    finally:
        decoder.close()
    return dict(stats, source_layers=len(camera.pts), secondary_layers=len(secondary), decoded_samples=len(probe),
                repeated_frames=int(np.sum(np.diff(expected['motion_ns'])==0)),
                backwards_cuts=int(np.sum(np.diff(expected['motion_ns'])<0)))


def publish(registration, parameter=None, *, layer_path=None, score_path=None, register=True):
    """Bind or replace one programme, keeping versioned caches and other registrations."""
    from calibration.program_tracking.body_tracking.exposure_body_fit import frozen_camera
    from calibration.program_tracking.body_tracking.programme_world_player import (
        dump, setup_compact, SMPLX_MODEL, ProgrammeMotion, write_packet,
    )
    registration = Path(registration).resolve()
    event = registration.parents[2]
    data = configured_data_root(event.parents[1])
    doc = json.loads(_read(registration))
    if doc['schema'] != 'rinkspace.layered_programme_motion.v1':
        raise ValueError('Expected layered body registration')
    lock_path = _checked(registration.parent/doc['camera_lock'], doc['camera_lock_sha256'])
    reg, camera = frozen_camera(lock_path)
    if reg['programme_id'] != doc['programme'] or reg['event_id'] != event.name:
        raise ValueError('Event or programme mismatch')
    root = data/'events'/event.name
    artifact = doc['artifacts'][0]
    path = Path(parameter).resolve() if parameter else _checked(data/artifact['path'], artifact['sha256'])
    parameter_sha = digest(path)
    packet = load_npz(path)
    if (str(packet['lock_sha256']) != doc['camera_lock_sha256'] or
            str(packet['camera_sha256']) != reg['sha256'] or str(packet['source_sha256']) != reg['source_sha256']):
        raise ValueError('Body and frozen camera mismatch')
    if score_path is None and layer_path is None:
        score = next((f for f in doc['artifacts'] if f['path'].endswith('_score.npz')), None)
        if parameter_sha == artifact['sha256'] and score is not None:
            score_path = _checked(data/score['path'], score['sha256'])
    prediction = None
    if score_path is not None:
        if layer_path is not None:
            raise ValueError('Select either the assessed observation rows or a raw layer ledger')
        layers, prediction = _assessed_layers(camera, score_path)
        ledger_digest = digest(score_path)
    else:
        if layer_path is None:
            if 'observation_layers' in doc:
                ledger = doc['observation_layers']
            else:
                ledger = next(f for f in doc['inputs'] if f['path'].endswith('/landing_layers.npz'))
            layer_path = _checked(data/ledger['path'], ledger['sha256'])
        layers = load_npz(layer_path)
        ledger_digest = digest(layer_path)
        if str(layers['camera_sha256']) != reg['sha256'] or str(layers['source_sha256']) != reg['source_sha256']:
            raise ValueError('Landmark and camera mismatch')
    motion = ProgrammeMotion.from_exposures(camera, packet)
    base = path.parent/path.stem/parameter_sha[:12]
    first = base/'player'
    first.mkdir(parents=True, exist_ok=True)
    ptz_storage.ensure_compressed_dir(base)
    cwd = Path.cwd()
    try:
        setup_compact(first, packet)
    finally:
        os.chdir(cwd)
    # The lock binds the surveyed scene even for numeric camera revisions
    # whose registration only carries the geometry path.
    basis = lock_path.parent / json.loads(_read(lock_path))['basis']
    _rink(first, reg, basis, data)
    entry = dict(parameter=path.relative_to(root).as_posix(), sha256=parameter_sha)
    for domain in ('source','motion'):
        print('Publishing', domain, flush=True)
        src = domain == 'source'
        folder = first if src else base/'player_motion'
        if not src:
            folder.mkdir(parents=True, exist_ok=True)
            for filename in ('compact_smplx.npz','review_scene.npz','review_scene.json','camera_snapshot.npz'):
                ptz_storage.link_or_copy(first/filename, folder/filename, replace=True)
        clock = clock_samples(camera, domain)
        times = clock['motion_ns'] * 1.e-9
        if src:
            # Evaluate once on the sorted capture axis, then scatter back to source order.
            saved = motion(motion.times)
            overlay = _projections(camera, saved, packet, layers, ledger_digest, clock, prediction=prediction)
            state = {k:saved[k][clock['motion_state']] for k in ('joints','rotations','skates','com')}
            velocity = motion.com_position_velocity(motion.times)[1][clock['motion_state']]
        else:
            overlay = {}
            state = motion(times)
            velocity = motion.com_position_velocity(times)[1]
        ankles = layers['whole'][clock['source_row'], 15:17, 2]
        unknown = (clock['source_row'] < 0) | (~np.isfinite(ankles).all(1)) | (ankles.min(1) < .4)
        result = _fullbody(folder, packet, state, parameter_sha, unknown, clock, overlay)
        pts, shots = clock['pts'], clock['source_shot']
        write_packet(folder/'input.npz', **clock, shared_betas=packet['betas'], body_scale=1.,
                     metres_per_scene_unit=1., source_identity_suspect=np.zeros(len(pts), bool),
                     motion_velocity=velocity)
        nav = dict(schema='rinkspace.viewer-source-navigation.v1', time_base=clock['time_base'].tolist(),
                   cuts=[], events=[])
        if src:
            for i in np.flatnonzero(shots[1:] != shots[:-1])+1:
                nav['cuts'].append(dict(previous_pts=int(pts[i-1]), pts=int(pts[i]), label=str(shots[i])))
        is_jump = packet['event_kind'][np.maximum(0,clock['motion_state'])] == 'flight'
        for lo, hi in np.flatnonzero(np.diff(np.r_[False, is_jump, False])).reshape(-1,2):
            nav['events'].append(dict(start_pts=int(pts[lo]), end_pts=int(pts[hi-1]), label='腾空'))
        dump(folder/'navigation.json',nav)
        session = '_'.join((reg['event_id'],doc['programme'],domain))
        mode = '原片' if src else '动作'
        variant = dict(id='body_skates', kind='fullbody', label=reg['skater']+' · '+mode+'时钟', version_label=path.stem,
                       result=str(result), parameter=str(path), parameter_sha256=parameter_sha,
                       result_sha256=digest(result), required_saved_diagnostics=['com_world_mid','blade_material_world_mid'])
        config = dict(**programme_body_presentation(), source_run=str(folder), shot=session, session_id=session,
                      event=reg['event_id'], programme=doc['programme'], scene_label=reg['event_id']+' · '+str(reg['version']),
                      body_scope_label='全节目连续人体与双鞋刀。低置信段和遮挡部位含推断，手指采用联动先验。',
                      source_identity_field='source_identity_suspect', source_navigation=str(folder/'navigation.json'),
                      model_asset=str(SMPLX_MODEL), display_metres_per_scene_unit=1., rink_up_y=-1,
                      clock_camera=str(registration.parent/reg['timeline']), camera_sha256=reg['sha256'],
                      clock_domain=domain, default_variant=variant['id'], variants=[variant], initial_source_pts=int(pts[0]))
        if src:
            config.update(source_video=str(data/reg['source']), source_body_observations_default=True,
                          source_review_model_body_default=True)
        config_path = folder/'viewer3d.json'
        dump(config_path, config)
        entry['replay_config' if src else 'motion_replay_config'] = config_path.relative_to(root).as_posix()
        print(config_path, len(pts), flush=True)
    if not register:
        return entry
    index = event/'body_fit_continuation.json'
    schema = 'rinkspace.body-fit-continuation.v1'
    index_doc = json.loads(_read(index)) if index.is_file() else dict(schema=schema, programmes={})
    if index_doc['schema'] != schema:
        raise ValueError('Unsupported continuation index')
    for candidate in (index, index.with_suffix('.pending.json')):
        if len(str(candidate).encode('utf-16-le')) >= 520 or len(candidate.name.encode('utf-16-le')) > 510:
            raise ValueError('Overlong index path')
    index_doc['programmes'][doc['programme']] = entry
    dump(index,index_doc)
    try:
        from rinkspace.review.body_storage import Programme, retire_interrupted_previews, retire_preview_meshes
        binding = registration.parent
        if binding.parent.name == 'programmes' and binding.parents[2].name == 'events':
            scope = Programme.from_binding(binding, data=data)
            retire_interrupted_previews(scope)
            retire_preview_meshes(scope, apply=True)
    except (OSError, ValueError):
        pass
    return entry


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('registration', type=Path)
    parser.add_argument('--parameter', type=Path)
    parser.add_argument('--layers', type=Path)
    parser.add_argument('--score', type=Path)
    parser.add_argument('--preview', action='store_true', help='Build both clocks without changing the current programme')
    args = parser.parse_args()
    publish(args.registration, args.parameter, layer_path=args.layers, score_path=args.score,
            register=not args.preview)
