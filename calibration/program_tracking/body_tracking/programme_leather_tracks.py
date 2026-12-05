"""Track the same exposed leather surface through an actual camera turn."""
import numpy as np

from .action_clip_input import _official_frames, _sha256
from .programme_runner_tracking import feature_pairs, foot_patch, image_inputs
from .programme_seed import write_packet
from .programme_partial_boot import shell_projection
from .programme_world_player import dump, equipment
from .programme_world_review import distribution
from rinkspace.viewer3d.data import shell_triangles


def front_material(points, vertices, distance, faces):
    """Intersect screen rays with the nearest visible triangle of the shell."""
    tri = vertices[faces]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    delta = points[:, None] - tri[None, :, 0]
    denom = np.where(abs(area) > 1., area, 1.)
    u = (delta[:, :, 0] * b[:, 1] - delta[:, :, 1] * b[:, 0]) / denom
    v = (a[:, 0] * delta[:, :, 1] - a[:, 1] * delta[:, :, 0]) / denom
    bary = np.stack((1. - u - v, u, v), axis=-1)
    forward = (distance[faces] > 0).all(axis=1)
    visible = (bary.min(axis=2) >= -1.e-5) & (abs(area) > 1.) & forward
    reciprocal = bary / np.where(forward[:, None], distance[faces], 1.)[None]
    depth = 1. / np.maximum(reciprocal.sum(axis=2), 1.e-12)
    closest = np.argmin(np.where(visible, depth, np.inf), axis=1)
    k = np.arange(len(points))
    return closest, reciprocal[k, closest] * depth[k, closest, None], visible.any(axis=1)


def project_material(vertices, distances, barycentric):
    # Perspective weights carry the same physical point through a rotating foot.
    image_weight = barycentric * distances
    image_weight /= image_weight.sum(axis=1, keepdims=True)
    return np.einsum('nk,nkd->nd', image_weight, vertices)


def measure(reg, out, path, lags=(1, 2)):
    binding, pts, _, _, shell, uv, distance = shell_projection(reg, path, with_depth=True)
    clocks, skates, marks, shot = image_inputs(out, path.with_suffix(''))
    np.testing.assert_array_equal(pts, clocks)
    if not lags or any(not isinstance(lag, int) or lag < 1 for lag in lags) or len(set(lags)) != len(lags):
        raise ValueError('Invalid material exposure steps')
    faces = np.stack([shell_triangles(foot) for foot in shell])
    rows = []
    recent = []
    for i, (stamp, image) in enumerate(_official_frames(binding['source']['path'], pts)):
        if stamp != pts[i]:raise ValueError('Source exposure mismatch')
        current = [foot_patch(image, marks[i, s], skates[i, s], marks[i, 1-s]) for s in (0, 1)]
        for lag in lags:
            if i < lag or shot[i-lag] != shot[i]:continue
            for s in (0, 1):
                pair = feature_pairs(recent[-lag][s], current[s])
                if pair is None:continue
                x, y = pair
                face, weights, valid = front_material(x, uv[i-lag, s], distance[i-lag, s], faces[s])
                ix = faces[s][face]
                local = np.einsum('nk,nkd->nd', weights, shell[s, ix])
                # The visible lower leather ends below the covered cuff. Normalize
                # in the fitted boot, so the same selection applies across sizes.
                sole, collar = shell[s, :, 1].min(), shell[s, :, 1].max()
                valid &= local[:, 1] < sole + .53 * (collar - sole)
                candidates = np.flatnonzero(valid & (distance[i, s, ix] > 0).all(axis=1))
                if not len(candidates):
                    continue
                triangles = ix[candidates]
                next_xy = project_material(uv[i, s, triangles], distance[i, s, triangles], weights[candidates])
                next_face, _, visible = front_material(next_xy, uv[i, s], distance[i, s], faces[s])
                for k in candidates[visible & (face[candidates] == next_face)]:
                    rows.append((i, lag, s, ix[k], weights[k], x[k], y[k]))
        recent = (recent + [current])[-max(lags):]
    if not rows:raise ValueError('No visible leather tracked in the source film')
    end, step, side, tri, bary, x, y = map(np.asarray, zip(*rows))
    destination = path.with_suffix('') / 'leather_material_tracks.npz'
    write_packet(destination, pts=pts, end=end, step=step, side=side, tri=tri, bary=bary,
                 x=x, y=y, source_sha256=binding['source']['sha256'], camera_sha256=binding['camera']['sha256'],
                 parameter_sha256=_sha256(path))
    return destination


def residuals(reg, reference, candidate, evidence):
    # Keep the originally tracked material fixed relative to the six rigid
    # skate nodes when the anatomical ankle origin is re-seated inside the boot.
    with np.load(reference) as packet, np.load(candidate) as fitted:
        mount_delta = fitted['mount_local_m'] - packet['mount_local_m']
        shift = mount_delta[:, :1]
        if not np.allclose(mount_delta, shift, atol=1.e-9, rtol=0):
            raise ValueError('Native material tracks need the same rigid skate geometry')
        shell = equipment(packet)[:, :14] + shift
    record, pts, _, _, _, uv, distance = shell_projection(reg, candidate, with_depth=True, material_shell=shell)
    with np.load(evidence) as data:
        if (str(data['source_sha256']) != record['source']['sha256'] or
            str(data['camera_sha256']) != record['camera']['sha256'] or
            str(data['parameter_sha256']) != _sha256(reference)):
            raise ValueError('Mismatched material observations')
        np.testing.assert_array_equal(pts, data['pts'])
        tracks = dict(data)
    end, side, tri = tracks['end'], tracks['side'], tracks['tri']
    def at(ids):
        indices = (ids[:, None], side[:, None], tri)
        return project_material(uv[indices], distance[indices], tracks['bary'])
    return tracks, at(end) - at(end-tracks['step']) - (tracks['y'] - tracks['x'])


def review(reg, reference, candidate, evidence):
    evidence_hash = _sha256(evidence)
    reference_hash = _sha256(reference)
    with np.load(candidate) as packet:
        if (str(packet['leather_tracks_sha256']) != evidence_hash or
            str(packet['leather_reference_sha256']) != reference_hash):
            raise ValueError('The trajectory belongs to a different leather track fit')
    result = dict(parameter_sha256=_sha256(candidate), reference_sha256=reference_hash,
                  evidence=str(evidence), evidence_sha256=evidence_hash)
    for name, path in [('before', reference), ('after', candidate)]:
        tracks, residual = residuals(reg, reference, path, evidence)
        lengths = np.linalg.norm(residual, axis=1)
        result['source_sha256'] = str(tracks['source_sha256'])
        result[name] = {}
        for lag in np.unique(tracks['step']):
            selected = tracks['step'] == lag
            for side, label in enumerate(('left', 'right')):
                foot = selected & (tracks['side'] == side)
                sample = lengths[foot]
                result[name][f'{label}_{lag}_exposures'] = dict(
                    **distribution(sample), above_6px=int((sample > 6).sum()),
                    exposure_pairs=len(np.unique(tracks['end'][foot])))
    dump(candidate.with_suffix('') / 'leather_material_review.json', result)
    return result
