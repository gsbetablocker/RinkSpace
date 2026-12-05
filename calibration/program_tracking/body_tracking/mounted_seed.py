"""Use an existing continuous pose to initialize the programme's mounted SMPL-X rig."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from rinkspace.viewer3d.prepare import FullSurface
from .body_prior import SMPLX_MODEL
from .continuous_skate_mount import ContinuousSkateMount
from .footwear_geometry import INITIAL
from .programme_world_motion import quat_matrices
from .skate_binding import SkateBinding


def _mount_from_material(binding, packet):
    """Align real outsole ends and running surface to the athlete's previous material."""
    gear = binding.packet()
    sole = gear['upper'][:len(gear['xs'])*6].reshape(-1,6,3)
    edges = gear['edges'].mean(0)
    reference = np.stack((sole[-1,:2].mean(0), sole[0,:2].mean(0),
                          edges[0], edges[len(edges)//2], edges[-1]))
    transforms = np.tile(np.eye(4), (2,1,1))
    for foot, old in enumerate(packet['mount_local_m']):
        rail = packet['skate_edge_local_m'][foot].mean(0)
        target = np.stack((old[1],old[2],rail[0],rail[len(rail)//2],rail[-1]))
        rotation, _ = Rotation.align_vectors(target-target.mean(0), reference-reference.mean(0))
        transforms[foot,:3,:3] = rotation.as_matrix()
        transforms[foot,:3,3] = target.mean(0)-rotation.apply(reference.mean(0))
    return transforms


class _SeedReference:
    def at(self, elapsed):
        # Read the original high-frequency intervals, including corrections between exposures.
        t = np.atleast_1d(elapsed)
        clock = np.clip(t+self.seed.times[0], self.seed.times[0], self.seed.times[-1])
        rotations = quat_matrices(self.seed.rot(clock))
        root = self.seed.xyz(clock)
        body = rotations[:,:22]
        state = dict(P=root, rotations=body)
        # Unobserved controls leave the seed curve bitwise intact. Observed foot targets
        # run the same reachable two-link IK and relative ankle mount as the original rig.
        for mount in (self.continuous_skate_mount, *self.foot_refinements):
            active = np.logical_or.reduce([np.interp(t, mount.sec, w)>0 for w in mount.affected.T])
            if active.any():
                changed = mount.apply(t[active], {k:v[active] for k,v in state.items()}, [1,2,4,5,7,8])
                state = {k:v.copy() for k,v in state.items()}
                for k in state:
                    state[k][active] = changed[k]
        return dict(P=state['P'], Q=state['rotations'][:,0], local_R=state['rotations'][:,1:],
                    hand_local_R=rotations[:,25:].reshape(-1,2,15,3,3), face_local_R=rotations[:,22:25],
                    skate_relative_R=np.broadcast_to(np.eye(3),(len(t),2,3,3)))


def mounted_reference(seed, compact_root, rig):
    packet = seed.packet
    betas = packet['betas'].copy()
    with np.load(SMPLX_MODEL,allow_pickle=False) as z:
        shaped = z['v_template'] + z['shapedirs'][:,:,:len(betas)] @ betas
        rest = z['J_regressor'] @ shaped
    neutral = rest[1:]-rest[0]
    fitted = packet['rest'][1:]-packet['rest'][0]
    scale = np.sum(neutral*fitted)/np.sum(neutral*neutral)
    np.testing.assert_allclose(neutral*scale, fitted, atol=2e-5,rtol=0)
    ref = _SeedReference()
    ref.seed = seed
    ref.compact_root = Path(compact_root).resolve()
    ref.p = dict(pts=packet['pts'], time_base=packet['time_base'], shared_betas=betas,
                 source_sha256=packet['source_sha256'], camera_sha256=packet['camera_sha256'],
                 body_scale=scale)
    surface = FullSurface(SimpleNamespace(root=Path(compact_root),packet=ref.p,model_path=SMPLX_MODEL))
    ref.body = surface.body
    np.testing.assert_allclose((ref.body.J-ref.body.J[0])*scale,packet['rest']-packet['rest'][0],
                               atol=2e-5,rtol=0)
    ref.geometry = INITIAL.copy()
    binding = SkateBinding(ref,surface,{'length_export_ratio':1.})
    ref.binding = binding
    # The common last starts with this athlete's anatomy and sole length. Original
    # material and multi-view evidence can independently refine all hardware parameters.
    length = float(packet['skate_dimensions_m'][0])
    dimensions = dict(sole_length_m=length)
    dimensions.update(rig.get('dimensions',{}))
    binding.base_parameters = replace(binding.base_parameters,**dimensions)
    binding.base_parameters.validate()
    binding._parameter_key = binding._packet = None
    binding.fixed_upper_height_log = float(rig.get('upper_height_log',0.))
    upper = np.asarray(rig.get('rigid_upper_shape_m',np.zeros((2,3))),float)
    if upper.shape!=(2,3) or not np.isfinite(upper).all():
        raise ValueError('Expected a fixed finite three-component shoe shape per foot')
    binding.rigid_upper_shape = upper
    transforms = np.asarray(rig['T_FB_m'],float) if 'T_FB_m' in rig else _mount_from_material(binding,packet)
    if transforms.shape!=(2,4,4) or not np.isfinite(transforms).all():
        raise ValueError('Expected two finite shoe-to-ankle transforms in metres')
    np.testing.assert_allclose(transforms[:,3],[[0,0,0,1]]*2,rtol=0,atol=1e-8)
    rot = transforms[:,:3,:3]
    np.testing.assert_allclose(rot.transpose(0,2,1)@rot,np.tile(np.eye(3),(2,1,1)),atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(rot), np.ones(2),atol=1e-7)
    binding.R0, binding.t0 = rot.copy(),transforms[:,:3,3].copy()

    clock = seed.times-seed.times[0]
    sample = seed(seed.times[[0,-1]])
    ankle = sample['joints'][:,[7,8]]
    orient = sample['rotations'][:,[7,8]]
    origin = ankle+np.einsum('nfij,fj->nfi',orient,binding.t0)
    bones = np.stack([packet['rest'][b]-packet['rest'][a] for b,a in
                      (([1,2],[0,0]),([4,5],[1,2]),([7,8],[4,5]))])
    vectors = sample['joints'][:,[4,5]]-sample['joints'][:,[1,2]]
    baseline = dict(csk_seconds=clock[[0,-1]],csk_bones=bones,csk_mount=rot,
                    csk_anchor=-np.einsum('fji,fj->fi',rot,binding.t0),csk_ratio=1.,
                    csk_affected=np.zeros((2,2)),csk_pole=vectors/np.linalg.norm(vectors,axis=2,keepdims=True),
                    csk_sample_times=np.tile(clock[[0,-1],None],(1,2)),
                    csk_origin=origin,csk_rotation=orient@rot)
    def make_mount(targets):
        if targets is None:
            return ContinuousSkateMount(baseline)
        layer = baseline.copy()
        for key in ('seconds','affected','pole','sample_times','origin','rotation'):
            layer['csk_'+key] = np.asarray(targets[key],float)
        if layer['csk_seconds'][0]!=0 or abs(layer['csk_seconds'][-1]-clock[-1])>1e-7:
            raise ValueError('Foot controls must cover the same programme clock')
        weights = layer['csk_affected']
        if (weights.shape!=(len(layer['csk_seconds']),2) or not np.isfinite(weights).all()
                or (weights<0).any() or (weights>1).any()):
            raise ValueError('Expected two finite foot weights in [0,1] at each control time')
        return ContinuousSkateMount(layer)
    ref.continuous_skate_mount = make_mount(rig.get('foot_targets'))
    ref.foot_refinements = tuple(make_mount(t) for t in rig.get('foot_refinements', ()))
    return ref
