"""Soft ice support for visible kneeling on the native programme clock."""
import numpy as np

from .body_prior import SMPLX_MODEL


def support_materials(betas, rest, *, palms=False):
    """Skin the paired knee or palm surfaces using the shaped subject's skin weights."""
    with np.load(SMPLX_MODEL) as model:
        vertices = model['v_template'] + np.einsum('vck,k->vc', model['shapedirs'][:, :, :10], betas)
        weights = model['weights']
    result = []
    for side, (hip, knee) in enumerate(((1, 4), (2, 5))):
        if palms:
            wrist = 20 + side
            fingers = 25 + 15 * side + np.arange(0, 15, 3)
            half_palm = .5 * (rest[wrist] + rest[fingers].mean(axis=0))
            region = np.linalg.norm(vertices - half_palm, axis=1) < .073
            region &= weights[:, np.r_[wrist, fingers]].sum(axis=1) > .8
        else:
            offset = vertices - rest[knee]
            region = (np.linalg.norm(offset, axis=1) < .12) & (abs(offset[:, 1]) < .075)
            region &= weights[:, hip] + weights[:, knee] > .8
        if not region.any():
            raise ValueError('No skinned vertices around the requested support surface')
        local_weights = weights[region]
        indices = np.flatnonzero(local_weights.max(axis=0) > 1.e-5)
        w = local_weights[:, indices]
        w = w / w.sum(axis=1, keepdims=True)
        result.append((indices, vertices[region, None] - rest[indices], w))
    return result


def knee_materials(betas, rest):
    return support_materials(betas, rest)


def surface_z(joints, rotations, material):
    indices, offset, weights = material
    rotated_z = (rotations[:, None, indices, 2, :] * offset).sum(axis=-1)
    z = ((joints[:, None, indices, 2] + rotated_z) * weights).sum(axis=-1)
    return z.amin(axis=1) if hasattr(z, 'amin') else z.min(axis=1)


def observed_support(seconds, contacts):
    weight = np.zeros((len(seconds), 2))
    for row in contacts:
        side = ('left', 'right').index(row['side'])
        first, last = row['range']
        if not seconds[0] <= first <= last <= seconds[-1]:
            raise ValueError('Support outside the source clock')
        # The listed exposures have support. Fade its influence at the transitions.
        ramp = np.clip(np.minimum(seconds - first, last - seconds) / .06 + 1, 0, 1)
        weight[:, side] = np.maximum(weight[:, side], ramp)
    return weight


def root_support(joints, rotations, materials, weight):
    heights = np.zeros_like(weight)
    for side, material in enumerate(materials):
        active = weight[:, side] > 0
        if active.any():
            heights[active, side] = surface_z(joints[active], rotations[active], material)
    return heights, weight
