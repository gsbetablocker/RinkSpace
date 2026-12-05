"""Read-only evaluation of locked original-pixel pairs; not a fitting objective."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np


def native_read(kind, value, crop, scale, endpoint):
    """Undo display-only crop/ruler transport; spelling out the sole chord matters."""
    if isinstance(value, str):
        return {'status': 'missing', 'reason': value}
    if isinstance(value, dict):
        x, y, u, v = value['box']
        if kind != 'sole' or not (0 <= x < u < 1920 and 0 <= y < v < 1080):
            raise ValueError('Invalid native lower-shoe uncertainty box')
        return {'status': 'box', 'uvxy_bounds': value['box']}
    x, y, u, v = crop
    panel_origin = [40 + endpoint * (u - x + 42), 44]
    pts = np.asarray(value[:-1], float).reshape(-1, 2) / scale - panel_origin + [x, y]
    if (len(pts) != (2 if kind == 'sole' else 1) or not (pts >= [x, y]).all()
            or not (pts < [u, v]).all() or not 0 < value[-1] < 100):
        raise ValueError('Invalid photographic ruler read')
    result = dict(status='point', uv=pts.mean(0).tolist(), radius_px=float(value[-1]))
    if kind == 'sole':
        result['outline_ends_uv'] = pts.tolist()
    return result


def checked_bytes(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('SHA-256 mismatch: ' + str(path))
    return raw


def image_proxies(uv):
    if uv.ndim != 3 or uv.shape[1:] != (67, 2) or not np.isfinite(uv).all():
        raise ValueError('Invalid native pixel projection')
    gear = uv[:, 55:].reshape(-1, 2, 6, 2)
    return dict(wrist=uv[:, [20, 21]], knee=uv[:, [4, 5]], sole=gear[:, :, 1:3].mean(2))


def bounds(read):
    if read['status'] == 'box':
        return np.asarray(read['uvxy_bounds'], float).reshape(2, 2)
    point, radius = np.asarray(read['uv']), read['radius_px']
    return np.array([point - radius, point + radius])


def box_distance(uv, interval):
    return float(np.linalg.norm(uv - np.clip(uv, *interval)))


def position(read, pred):
    row = dict(status=read['status'], model_uv=pred.tolist())
    if read['status'] == 'point':
        err = float(np.linalg.norm(pred - read['uv']))
        row.update(source_uv=read['uv'], radius_px=read['radius_px'], error_px=err,
                   excess_px=max(0., err - read['radius_px']))
    elif read['status'] == 'box':
        row.update(uvxy_bounds=read['uvxy_bounds'], excess_px=box_distance(pred, bounds(read)))
    elif read['status'] == 'missing':
        row['reason'] = read['reason']
    else:
        raise ValueError('Unrecognized source reading')
    return row


def displacement(reads, pred):
    a, b = reads
    delta = pred[1] - pred[0]
    row = dict(model_delta=delta.tolist())
    if any(v['status'] == 'missing' for v in reads):
        row.update(status='missing', missing_reasons=[v.get('reason') for v in reads])
    elif all(v['status'] == 'point' for v in reads):
        target = np.subtract(b['uv'], a['uv']); r = a['radius_px'] + b['radius_px']
        error = float(np.linalg.norm(delta - target))
        row.update(status='point', source_delta=target.tolist(), error_px=error,
                   radius_px=r, excess_px=max(0., error-r))
    else:
        interval = bounds(b) - bounds(a)[::-1]
        row.update(status='box', delta_bounds=interval.ravel().tolist(), excess_px=box_distance(delta, interval))
    return row


SIDES = ('left', 'right')


def association(tracks, uv):
    # Never reassign at the second endpoint to make the measured motion look better.
    anchor = next((i for i in (0, 1) if any(t['reads'][i]['status'] != 'missing' for t in tracks)), 0)
    options = []
    for perm in itertools.permutations(range(2), len(tracks)):
        if any(t['side'] not in ('unknown', SIDES[s]) for t, s in zip(tracks, perm)):
            continue
        cost = 0.
        for t, s in zip(tracks, perm):
            r = position(t['reads'][anchor], uv[anchor, s]); cost += r.get('error_px', r.get('excess_px', 0.))
        options.append((cost, perm))
    if not options:
        raise ValueError('Inconsistent bilateral source identity')
    options.sort()
    return options[0][1], anchor, len(options) > 1 and np.isclose(options[0][0], options[1][0], rtol=0, atol=1e-8)


def summaries(rows):
    groups = {}
    for r in rows:
        for group in ('all', 'kind/' + r['kind'], 'shot/' + r['shot'] + '/' + r['kind'],
                      'identity/' + ('anonymous' if r['source_side'] == 'unknown' else 'named') + '/' + r['kind']):
            groups.setdefault(group, []).append(r)
    out = {}
    for group, items in groups.items():
        summary: dict[str, Any] = {'counts': {s:sum(r['status'] == s for r in items) for s in ('point','box','missing')}}
        for status, key in [('point','error_px'), ('point','excess_px'), ('box','excess_px')]:
            eligible = [r for r in items if r['status'] == status]
            if not eligible:
                continue
            vals = [r[key] for r in eligible]; worst = eligible[int(np.argmax(vals))]
            summary[f'{status}_{key}'] = dict(n=len(vals), median=float(np.median(vals)),
                p90=float(np.percentile(vals,90)), max=max(vals), positive=sum(v > 0 for v in vals),
                worst={k:worst[k] for k in ('shot','pts','track','source_side')})
        out[group] = summary
    return out


def score(windows, projected) -> dict[str, Any]:
    positions, pairs = [], []
    for w in windows:
        pts, shot = w['read_pts'], w['shot']
        if len(pts) != 2 or not all(type(p) is int for p in pts) or pts[0] >= pts[1]:
            raise ValueError('Expected increasing integer-PTS pair')
        for kind in dict.fromkeys(t['kind'] for t in w['tracks']):
            ts = [t for t in w['tracks'] if t['kind'] == kind]; uv = projected[shot][kind]
            if uv.shape != (2, 2, 2) or not np.isfinite(uv).all():
                raise ValueError('Missing model endpoint; cannot discard a held-out frame')
            order, anchor, tie = association(ts, uv)
            for t, side in zip(ts, order):
                meta = dict(shot=shot, track=t['id'], kind=kind, source_side=t['side'], model_side=SIDES[side],
                            assignment_anchor_pts=pts[anchor], ambiguous_assignment_tie=bool(tie))
                pred = uv[:,side]; reads = t['reads']
                positions.extend(dict(meta, pts=p, **position(r, v)) for p,r,v in zip(pts,reads,pred))
                pairs.append(dict(meta, pts=pts, **displacement(reads, pred)))
    sp, sd = summaries(positions), summaries(pairs)
    return dict(denominators=dict(positions=sp['all']['counts'],pairs=sd['all']['counts']),
                position_summary=sp, displacement_summary=sd, positions=positions, pairs=pairs)


def frame_indices(pts, shots, windows):
    flattened = [p for w in windows for p in w['read_pts']]
    expected_shots = [w['shot'] for w in windows for _ in w['read_pts']]
    if (not all(type(p) is int for p in flattened) or len(flattened) != len(set(flattened))
            or len({w['shot'] for w in windows}) != len(windows)):
        raise ValueError('Integer unique native endpoints and distinct shots required')
    ids = np.searchsorted(pts, flattened)
    if (np.any(ids >= len(pts)) or not np.array_equal(pts[ids], flattened)
            or not np.array_equal(shots[ids], expected_shots)):
        raise ValueError('Missing native exposure or cross-shot pair')
    return ids


def project(packet, registration, obs):
    # Use the same finite sensor-row readout as the public world-motion exporter.
    from .programme_world_fit import calibration
    from .programme_world_motion import ProgrammeMotion
    from .rebuild_exposure_body import moving_projection

    rec, pts, _, camera = calibration(registration)
    if (str(packet['source_sha256']) != rec['source']['sha256'] or obs['source_sha256'] != rec['source']['sha256']
            or str(packet['camera_sha256']) != rec['camera']['sha256']
            or not np.array_equal(packet['time_base'], obs['time_base'])
            or not np.array_equal(packet['time_base'], camera.info['source_time_base'])
            or not np.array_equal(packet['pts'], pts)):
        raise ValueError('Parameter / camera / footage / exposure binding differs')
    ids = frame_indices(pts, camera.shot_ids, obs['windows'])
    motion = ProgrammeMotion(packet)
    t, tau = motion.times[ids], camera.readout_times(ids)
    nodes = []
    for offset in (-.5, 0., .5):
        s = motion(np.clip(t + tau * offset, motion.times[0], motion.times[-1]))
        nodes.append(np.concatenate((s['joints'], s['skates'].reshape(len(t), 12, 3)), axis=1))
    world = np.stack(nodes, axis=1) / camera.info['metres_per_scene_unit']
    proxies = image_proxies(moving_projection(camera, world, ids)['uv'])
    return {w['shot']:{k:v[2*i:2*i+2] for k,v in proxies.items()} for i,w in enumerate(obs['windows'])}


def evaluate(reads, reads_sha256, npz, parameter_sha256, registration):
    obs = json.loads(checked_bytes(reads, reads_sha256))
    if obs.get('schema') != 'rinkspace.frozen_visual_pairs.v1' or obs['image_size'] != [1920,1080]:
        raise ValueError('Not the frozen native-pixel dataset')
    root = Path(reads).parent
    for kind, digest in obs['provenance_sha256'].items():
        checked_bytes(root / ('frozen_' + kind + '.json'), digest)
    # Hash precisely the bytes replayed, even if another process replaces the NPZ.
    with np.load(BytesIO(checked_bytes(npz, parameter_sha256)), allow_pickle=False) as z:
        packet = dict(z)
    projections = project(packet, Path(registration).resolve(), obs)
    result = score(obs['windows'], projections)
    expected = obs['coverage']
    if (result['denominators']['positions'] != expected['position_slots'] or
            result['denominators']['pairs'] != expected['pair_slots']):
        raise ValueError('Mismatched frozen denominators')
    return dict(schema='rinkspace.frozen_image_score.v1', parameter_path=str(npz), parameter_sha256=parameter_sha256,
                observations_sha256=reads_sha256, scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_sha256=obs['source_sha256'], camera_sha256=str(packet['camera_sha256']),
                registration_sha256=hashlib.sha256(Path(registration).read_bytes()).hexdigest(),
                time_base=obs['time_base'], role=obs['role'], measurement=obs['material'],
                scoring=obs['scoring'], coverage=obs['coverage'], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reads', 'reads-sha256', 'npz', 'sha256', 'registration'):
        parser.add_argument('--' + arg, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.reads, args.reads_sha256, args.npz, args.sha256, args.registration),
                     allow_nan=False, ensure_ascii=True))


if __name__ == '__main__':
    main()
