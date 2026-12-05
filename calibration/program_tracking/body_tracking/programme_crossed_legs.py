"""Resolve intersecting legs along the source camera rays on the native clock."""
import numpy as np
from scipy.ndimage import maximum_filter1d

from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat


def sections(packet):
    with np.load(SMPLX_MODEL) as model:
        vertices = model['v_template'] + model['shapedirs'][:, :, :10] @ packet['betas']
        weights = model['weights']
    rings = []
    for side in (0, 1):
        side_rows = []
        for bone, child, fractions in ((1+side, 4+side, (.23,.37,.51,.65,.79,.93)),
                                       (4+side, 7+side, (.11,.26,.41,.56,.71,.86,.98))):
            axis = packet['rest'][child] - packet['rest'][bone]
            offset = vertices - packet['rest'][bone]
            fraction = offset @ axis / (axis @ axis)
            radial = np.linalg.norm(offset - fraction[:, None]*axis, axis=1)
            for u in fractions:
                use = (np.abs(fraction-u) < .055) & (radial < .18)
                use &= weights[:, [1+side,4+side,7+side]].sum(1) > .55
                ids = np.flatnonzero(use)
                if len(ids) < 5:
                    raise ValueError('Missing SMPL-X material around limb')
                side_rows.append((bone, child, ids))
        rings.append(side_rows)
    return rings


def fit(reg, out, path, version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(v):
        return torch.as_tensor(v, device='cuda', dtype=torch.float32)
    motion = ProgrammeMotion(path)
    packet = motion.packet
    record, pts, _, camera = calibration(reg)
    np.testing.assert_array_equal(pts, packet['pts'])
    if record['source']['sha256'] != str(packet['source_sha256']) or record['camera']['sha256'] != str(packet['camera_sha256']):
        raise ValueError('Unexpected calibrated source')
    cat = ResultCatalog(reg.parents[4], config=path.with_suffix('')/'player'/'viewer3d.json')
    if cat.variants[0]['parameter_sha256'] != _sha256(path):
        raise ValueError('Mismatched native surface')
    seq = CachedSequence.from_variant(cat, cat.variants[0])
    severity = np.zeros(len(pts))
    with np.load(path.with_suffix('')/'surface_interior.npz') as z:
        if str(z['parameter_sha256']) != _sha256(path):
            raise ValueError('Unbound intersection witnesses')
        left = [1, 3, 10, 12]
        right = [2, 4, 11, 13]
        a,b = z['part'].T
        legs = (np.isin(a,left)&np.isin(b,right))|(np.isin(a,right)&np.isin(b,left))
        np.maximum.at(severity, z['frames'][legs], -z['gap'][legs])
    bad = np.flatnonzero(severity > .019)
    if not len(bad):
        return path
    groups = np.split(bad, np.flatnonzero((np.diff(bad)>20) | (camera.shot_ids[bad[1:]]!=camera.shot_ids[bad[:-1]]))+1)
    rings = sections(packet)
    local = quat_matrices(packet['local_quaternion'])
    result = local.copy()
    summary = []
    scale = camera.info['metres_per_scene_unit']
    for core in groups:
        ix = np.arange(max(0,core[0]-12), min(len(pts),core[-1]+13))
        ix = ix[camera.shot_ids[ix] == camera.shot_ids[core[0]]]
        n = len(ix)
        t = motion.times[ix]
        state = motion(t)
        j,r = state['joints'],state['rotations']
        skin = seq.vertices[ix].astype(float)
        offsets,radii = [],[]
        for side in rings:
            centres,extent = [],[]
            for bone,child,ids in side:
                cloud = skin[:,ids]
                centre = cloud.mean(1)
                centres.append((r[:,bone].transpose(0,2,1) @ (centre-j[:,bone])[...,None])[...,0])
                axis = j[:,child]-j[:,bone]
                axis /= np.linalg.norm(axis,axis=1,keepdims=True)
                diff = cloud-centre[:,None]
                tangent = diff - (diff*axis[:,None]).sum(-1,keepdims=True)*axis[:,None]
                extent.append(np.percentile(np.linalg.norm(tangent,axis=-1),52,axis=1))
            offsets.append(np.stack(centres,1))
            radii.append(np.stack(extent,1))
        offsets = T(np.stack(offsets,1))
        radius = T(np.stack(radii,1))
        size = radius[:,0,:,None]+radius[:,1,None,:]
        # Add the sole and ends of each steel to the opposite shank tests.
        gear = state['skates'][:,:, [0,1,2,3,4,5]]
        feet_rel = T(gear-j[:,[7,8],None])
        source = np.stack([j[:,[4,5]],j[:,[7,8]]],2)
        _,jac = camera.with_jacobian(source.reshape(n,4,3)/scale,ix)
        J = T(jac.reshape(n,2,2,2,3)/scale)
        fade = T(ease(np.minimum(ix-ix[0],ix[-1]-ix)/10))[:,None,None]
        strength = T(np.clip(maximum_filter1d(severity[ix],7)/.028,0,1))
        ht = gear[:,:,-3:,2].min(2)
        grounded = T(np.exp(-.5*(ht/.045)**2))
        hp = T(j[:,[1,2]])
        femur = T(packet['rest'][[4,5]]-packet['rest'][[1,2]])
        tibia = T(packet['rest'][[7,8]]-packet['rest'][[4,5]])
        th0,kn0 = T(r[:,[1,2]]), T(local[ix][:,[4,5]])
        limb = T(source)
        # Explore both front/back orders when the original outlines overlap.
        ray = j[:,[4,5]] - scale*camera.midpoint['centre'][ix,None]
        ray /= np.linalg.norm(ray,axis=-1,keepdims=True)
        axis = np.cross(j[:,[7,8]]-j[:,[1,2]],ray)
        axis /= np.linalg.norm(axis,axis=2,keepdims=True).clip(.01)
        axis = (r[:,[1,2]].swapaxes(-1,-2)@axis[...,None])[...,0]*np.array([1,-1])[None,:,None]
        init = np.zeros((3,n,2,4))
        init[1,:,:,:3] = .24*axis
        init[2,:,:,:3] = -.24*axis
        control = torch.nn.Parameter(T(init))
        opt = torch.optim.Adam([control],lr=.019)
        hinge = T([1.,0.,0.])
        for epoch in range(230):
            d = control*fade
            thigh = th0 @ axis_angle_to_matrix(d[...,:3])
            knee_local = kn0 @ axis_angle_to_matrix(d[...,3:]*hinge)
            shin = thigh @ knee_local
            knee = hp+(thigh@femur[...,None])[...,0]
            ankle = knee+(shin@tibia[...,None])[...,0]
            def points(rot,base,offset):
                return base[...,None,:]+(rot[...,None,:,:]@offset[...,None])[...,0]
            centres = torch.cat((points(thigh,hp,offsets[:,:,:6]),points(shin,knee,offsets[:,:,6:])),dim=-2)
            dist = torch.cdist(centres[:,:,0],centres[:,:,1])
            overlap = torch.relu(size-dist-.001)
            feet = ankle[:,:,:,None]+feet_rel
            hits = [overlap.flatten(2)]
            for side in (0,1):
                dist = torch.cdist(feet[:,:,side],centres[:,:,1-side])
                shell = T([.050,.045,.036,.009,.009,.009])[:,None]
                hits.append(torch.relu(shell+radius[:,None,1-side,:]-dist).flatten(2))
            depth = torch.cat(hits,2)
            move = torch.stack((knee,ankle),dim=3)-limb
            photo = (J@move[...,None])[...,0]
            loss = 1.6*(photo/4.0).square().mean((2,3,4))
            loss += .8*(move[:,:,:,1,:]/.085).square().mean((2,3))
            loss += 1.8*(grounded*(move[:,:,:,1,2]/.009).square()).mean(2)
            loss += strength*(4*(depth.amax(2)/.009).square()+2*(depth/.012).square().mean(2))
            loss += .38*(d/.27).square().mean((2,3))
            bend = torch.atan2(knee_local[...,2,1],knee_local[...,1,1])
            loss += (torch.relu(-.012-bend)/.025).square().mean(2)+(torch.relu(bend-2.73)/.04).square().mean(2)
            total = loss.mean(1) + (torch.diff(d,n=2,dim=1)/.019).square().mean((1,2,3))
            total += .45*(torch.diff(d,dim=1)/.044).square().mean((1,2,3))
            opt.zero_grad()
            total.sum().backward()
            opt.step()
            if epoch in (115,180):
                opt.param_groups[0]['lr']*=.36
        chosen = int(total.argmin())
        if not torch.isfinite(total).all():
            raise ValueError('Nonfinite crossed leg candidate')
        th = thigh[chosen].detach().cpu().numpy()
        kn = knee_local[chosen].detach().cpu().numpy()
        result[np.ix_(ix,[1,2])] = r[:,:1].swapaxes(-1,-2)@th
        result[np.ix_(ix,[4,5])] = kn
        result[np.ix_(ix,[7,8])] = (th@kn).swapaxes(-1,-2)@r[:,[7,8]]
        summary.append(dict(pts=[int(pts[core[0]]),int(pts[core[-1]])],order_seed=chosen,
                            max_shoe_translation_m=float(move[chosen,:,:,1].norm(dim=-1).max().detach()),
                            max_joint_projection_shift_px=float(photo[chosen].norm(dim=-1).max().detach())))
    dest = path.with_name(version+'.npz')
    write_packet(dest, **dict(packet,local_quaternion=make_quat(result),crossed_legs_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'crossed_leg_depth_orders',sha256=_sha256(dest),ranges=summary)
    return dest
