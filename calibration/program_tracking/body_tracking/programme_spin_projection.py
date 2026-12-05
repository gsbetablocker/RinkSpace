"""Refit one photographed spin on the native source clock with a mass- and ice-constrained skeleton."""
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d

from .action_clip_input import _sha256
from .programme_film_articulation import face_points, facial_material
from .programme_held_pose import ease
from .programme_mass_height import synchronize_native_root
from .programme_photo_motion import BODY_IDS, _part_guard
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices, transport_contact_signs
from .programme_world_player import equipment
from .rebuild_exposure_body import moving_projection


def materials(state, packet, face_material):
    face = face_points(state, packet, face_material)
    boot = state['joints'][:, [7, 8], None] + np.einsum(
        'nfij,fkj->nfki', state['rotations'][:, [7, 8]], equipment(packet)[:, :14])
    return np.concatenate((state['joints'][:, BODY_IDS], face, state['skates'].reshape(-1, 12, 3),
                           boot.mean(2)), axis=1)


def source_projection(camera, model, ids, face_material):
    seconds = model.times[ids]
    scale = camera.info['metres_per_scene_unit']
    tau = camera.readout_times(ids)
    values = [materials(model(seconds + offset * tau), model.packet, face_material)
              for offset in (-.5, 0, .5)]
    uv = moving_projection(camera, np.stack(values, 1) / scale, ids)['uv']
    return uv, values[1]


def rotating_seed(world, local, phase, gain, jac, rail, weights, parents, t, catch_start):
    """Resolve the depth branch of the support skate from signed blade spans over multiple turns."""
    around = Rotation.from_rotvec(np.column_stack((np.zeros((len(phase), 2)),phase))).as_matrix()
    body_frame = around[:,None].swapaxes(-1,-2) @ world[:,:22]
    smooth = gaussian_filter1d(body_frame, 10, axis=0, mode='nearest')
    def representative(mask):
        left, _, right = np.linalg.svd(np.mean(body_frame[mask],axis=0))
        left[:,:,-1] *= np.linalg.det(left@right)[:,None]
        return left@right
    flat = representative((gain>.98)&(t<catch_start-.65))
    caught = representative((gain>.98)&(t>catch_start+.5))
    arc = Rotation.from_matrix(flat.swapaxes(-1,-2)@caught).as_rotvec()
    blend = ease((t-catch_start+.65)/1.12)
    centre = flat @ Rotation.from_rotvec((blend[:,None,None]*arc).reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
    # Project a local average around a full-turn reference. This keeps SVD
    # away from the half-turn singularity when several axial estimates disagree.
    smooth = .65*centre+.35*smooth
    u, _, vt = np.linalg.svd(smooth)
    u[:,:,:,-1] *= np.linalg.det(u@vt)[:,:,None]
    target = around[:,None] @ (u@vt)
    # A single spin cannot lose a turn when the blade points into the lens.
    # Fit the yaw in the common rotating frame to all visible signed spans.
    angles = np.arange(360)*np.pi/180
    directions = np.column_stack((np.cos(angles),np.sin(angles),np.zeros(len(angles))))
    tangent = np.einsum('nij,kj->nki',around,directions)
    pred = np.einsum('nij,nkj->nki',jac,tangent)*.274
    cost = np.sqrt(1+((pred-(rail[:,1]-rail[:,0])[:,None])/6)**2).sum(-1)
    beta = angles[np.argmin((weights[:,None]*cost).sum(0))]
    forward = np.einsum('nij,j->ni',around,[np.cos(beta),np.sin(beta),0.])
    up = np.tile([0.,0.,1.],(len(phase),1))
    target[:,8] = np.stack((np.cross(up,forward),up,forward),axis=-1)
    internal = target.copy()
    internal[:,1:] = target[:,parents[1:22]].swapaxes(-1,-2)@target[:,1:]
    diff = Rotation.from_matrix((local[:,:22].swapaxes(-1,-2)@internal).reshape(-1,3,3)).as_rotvec()
    return local[:,:22]@Rotation.from_rotvec((gain[:,None,None]*diff.reshape(-1,22,3)).reshape(-1,3)).as_matrix().reshape(-1,22,3,3), around


def fit(reg, out, path, destination, measurements, evidence, trace, iterations=1700, *, warm_start=False, entry_measurements=None, native_traces=None, boot_outline=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    def T(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    def I(x):
        return torch.as_tensor(x, dtype=torch.long, device='cuda')

    def mv(matrix, vector):
        return (matrix @ vector[..., None])[..., 0]

    def mean_cost(error, weights, sigma):
        robust = torch.sqrt(1 + (error / sigma).square().sum(-1)) - 1
        return (weights * robust).sum() / weights.sum().clamp_min(1.)

    record, clock, _, camera = calibration(reg)
    model = ProgrammeMotion(path)
    p = dict(model.packet)
    cfg = json.loads(measurements.read_text(encoding='utf8'))
    source = record['source']['sha256']
    with np.load(evidence) as photo_file, np.load(trace) as steel_file:
        if any(str(s) != source for s in (photo_file['source_sha256'], steel_file['source_sha256'],
                                           cfg['source_sha256'], p['source_sha256'])):
            raise ValueError('Photographic inputs belong to different sources')
        ids = np.flatnonzero((model.times >= cfg['window_s'][0]) & (model.times <= cfg['window_s'][1]))
        pts = clock[ids]
        np.testing.assert_array_equal(pts, steel_file['pts'])
        np.testing.assert_array_equal(clock, photo_file['pts'])
        photo = photo_file['photo'][ids]
        rail = steel_file['rail']
        rail_quality = steel_file['quality']
    # Subject-corrected detector probabilities and the original heatmap scores
    # have different native confidence scales. Read the replacement clock.
    from .programme_subject_evidence import load as subject_evidence
    corrected = subject_evidence(p, out, clock, camera.shot_ids)
    is_probability = np.isin(pts, corrected['pts']) if corrected is not None else np.zeros(len(pts), bool)
    if np.any(is_probability) and np.nanmax(photo[is_probability,:23,2]) > 1.05:
        raise ValueError('Unexpected confidence scale in subject-corrected observations')
    t = model.times[ids]
    trained = np.ones(len(t))
    for stamp in cfg['final_check_s']:
        trained[np.abs(t-stamp)<=cfg['final_margin_s']+1.e-7]=0
    face_material = facial_material(p)
    reference, xyz = source_projection(camera, model, ids, face_material)
    scale = camera.info['metres_per_scene_unit']
    _, jac = camera.with_jacobian(xyz / scale, ids)
    U, J = T(reference), T(jac / scale)
    s = model(t)
    j, r = s['joints'], s['rotations']
    origin = j[:, :1]
    old_local = quat_matrices(p['local_quaternion'][ids])
    phase_file = out / cfg['spin_clock']
    with np.load(phase_file) as ph:
        np.testing.assert_array_equal(ph['pts'], clock)
        if str(ph['source_sha256']) != source:raise ValueError('Wrong spin phase source')
        spin_phase = ph['phase'][ids]
    common = np.isfinite(spin_phase)
    spin_phase = np.interp(t, t[common],spin_phase[common])
    a,b = cfg['spin_axis_s']
    spin_gain = ease((t-a+.2)/.48)*ease((b+.20-t)/.48)
    base_np,axis = rotating_seed(r,old_local,spin_phase,spin_gain,jac[:,29]/scale,rail,
                                 rail_quality*trained*spin_gain,p['parents'],t,cfg['catch_s'][0])
    base = T(old_local[:,:22] if warm_start else base_np)
    turn = T(axis.transpose(0,2,1))
    steady = T(spin_gain)
    a,b = cfg['catch_s']
    grip_weight = T(ease((t-a)/.13)*ease((b-t)/.14))
    # In the documented one-foot hold the catch foot is above the support foot.
    # The photograph detector can exchange the two limb identities.
    flip = (spin_gain>.5)&(photo[:,15,1]>photo[:,16,1]+70)
    left_indices = [13,15,17,18,19]
    right_indices = [14,16,20,21,22]
    if np.any(flip):
        tmp=photo[flip].copy()
        photo[np.ix_(flip,left_indices)] = tmp[:,right_indices]
        photo[np.ix_(flip,right_indices)] = tmp[:,left_indices]
    face_local = T(np.einsum('nki,nji->nkj', xyz[:, 12:19]-j[:, 15, None],
                             r[:, 15].swapaxes(1, 2)))
    mass_bones = I(p['mass_ids'])
    weight = T(p['mass_fraction'])
    mass_off = T(p['mass_offsets'])
    mass = T(s['com']-origin[:, 0])
    gear = T(p['mount_local_m'])
    shell = T(equipment(p))
    face_guard = _part_guard(p, j-origin, r, T, I)
    old = T(j[:, :22]-origin)
    relative_xyz = T(xyz-origin)
    parents = p['parents'][:22]
    depth = np.zeros(22, int)
    for k in range(1, len(depth)):
        depth[k] = depth[parents[k]] + 1
    levels = [np.flatnonzero(depth == n) for n in range(depth.max()+1)]
    inverse = I(np.argsort(np.concatenate(levels)))
    blocks = [(I(children), I(np.searchsorted(levels[k], parents[children])),
               T(p['rest'][children]-p['rest'][parents[children]]))
              for k, children in enumerate(levels[1:])]
    # Guard the optical fit at the window ends. Position, tangent and acceleration
    # of the correction go to zero before rejoining the surrounding programme.
    gain = T(ease((t-t[0])/cfg['taper_s'])*ease((t[-1]-t)/cfg['taper_s']))[:, None, None]
    entry=None
    if entry_measurements is not None:
        from scipy.interpolate import PchipInterpolator
        entry=json.loads(entry_measurements.read_text(encoding='utf8'))
        if entry['source_sha256']!=source:raise ValueError('Wrong catch entry source')
        sample=entry['samples']
        points=np.array([r['source_s'] for r in sample])
        activation=np.zeros(len(t))
        for stamp in points:
            activation=np.maximum(activation,ease((.19-np.abs(t-stamp))/.11))
        gain=gain*T(activation[:,None,None])
        a,b=entry['grip_in_s'];c,d=entry['grip_out_s']
        grip_gate=T(ease((t-a)/(b-a))*ease((d-t)/(d-c)))
        src_index=np.searchsorted(pts,[r['pts'] for r in sample])
        anchor_uv=np.array([r['centre'] for r in sample])
        continuous=reference[:,31].copy()
        observed=np.zeros(len(t))
        for group in np.split(np.arange(len(points)),np.flatnonzero(np.diff(points)>.21)+1):
            if len(group)<2:continue
            near=(t>=points[group[0]])&(t<=points[group[-1]])
            correction=anchor_uv[group]-reference[src_index[group],31]
            continuous[near]+=PchipInterpolator(points[group],correction,axis=0)(t[near])
            observed[near]=1
        ci=I(src_index);target_centre=T(anchor_uv)
        grip_samples=[r for r in sample if 'grasp' in r]
        gi=I(np.searchsorted(pts,[r['pts'] for r in grip_samples]))
        target_grip=T([r['grasp'] for r in grip_samples])
        track=T(continuous);visible=T(observed)
    if native_traces is not None:
        flow_file, lower_file = native_traces
        with np.load(flow_file) as flow, np.load(lower_file) as lower:
            for data in (flow,lower):
                np.testing.assert_array_equal(pts,data['pts'])
                if str(data['source_sha256'])!=source:
                    raise ValueError('Native tracks belong to another programme')
            if str(flow['reads_sha256'])!=_sha256(measurements):
                raise ValueError('Native tracks use different source marks')
            flow_uv=T(flow['uv'][:,:2])
            flow_w=T(flow['weight'][:,:2])
            lower_uv=T(lower['uv'])
            lower_w=T(lower['weight'])
        # The newly tracked boot is free; photo evidence is weak during the
        # rapid fold into the catch. Preserve the individually read entry there.
        if entry_measurements is not None:
            raise ValueError('Apply bidirectional tracks after the catch entry fit')
        if 'spin_entry_photographs_sha256' not in p:
            raise ValueError('Missing native catch entry fit')
        protect=ease((78.32-t)/.20)+ease((t-79.78)/.20)
        gain=gain*T(protect[:,None,None])
    matte_shape=None
    joint_gain=1.
    if boot_outline is not None:
        with np.load(boot_outline) as outline:
            np.testing.assert_array_equal(outline['pts'],pts)
            if str(outline['source_sha256'])!=source or str(outline['reference_sha256'])!=_sha256(path):
                raise ValueError('Free boot mask and starting motion differ')
            matte_uv=T(outline['uv'])
            matte_w=T(outline['weight'])
            if 'corners' in outline:
                matte_shape=T(outline['corners'])
                # At the catch entry the photographed leather is visible on
                # both sides of the folding knee, even when pose detections swap.
                gain=T(ease((t-t[0])/cfg['taper_s'])*ease((t[-1]-t)/cfg['taper_s']))[:,None,None]
        # The right hand follows the raised left skate in the catch. The
        # supporting leg and torso retain the parent solve.
        movable=np.zeros(22)
        movable[[1,4,7,17,19,21]]=1.
        joint_gain=T(movable[None,:,None])
        active_mask=gaussian_filter1d(matte_w.detach().cpu().numpy()**.45,1.65)
        gain=gain*T(active_mask[:,None,None])
    delta = torch.nn.Parameter(torch.zeros_like(base[..., 0]))
    def posed():
        pad = torch.cat((delta[:1],delta,delta[-1:]))
        edit = (pad[:-2]+2*pad[1:-1]+pad[2:])*.25*gain*joint_gain
        local = base @ axis_angle_to_matrix(edit)
        rot = [local[:, :1]]
        pos = [torch.zeros_like(old[:, :1])]
        for child, parent, rel in blocks:
            parent_rot = rot[-1][:, parent]
            pos.append(pos[-1][:, parent]+mv(parent_rot, rel))
            rot.append(parent_rot @ local[:, child])
        rot = torch.cat(rot, 1)[:, inverse]
        pos = torch.cat(pos, 1)[:, inverse]
        centre = ((pos[:, mass_bones]+mv(rot[:, mass_bones], mass_off))*weight[None, :, None]).sum(1)
        plane_shift = torch.cat((bx@shift,torch.zeros_like(mass[:,2:])),1)
        pos = pos+(mass-centre+plane_shift)[:, None]
        ankle = pos[:, [7, 8], None]
        ankle_rot = rot[:, [7, 8], None]
        skate = ankle+mv(ankle_rot, gear)
        boot = ankle+mv(ankle_rot, shell)
        face = pos[:, 15, None]+mv(rot[:, 15, None], face_local)
        points = torch.cat((pos[:, BODY_IDS], face, skate.flatten(1, 2), boot[:, :, :14].mean(2)), 1)
        change = points-relative_xyz
        pixels = U+mv(J,change)
        # Project the raised leather and steel together; a centred boot can still
        # be upside down. Nearby points on the same boot share the local camera derivative.
        delta_shell = boot[:,0]-relative_xyz[:,31,None]
        shell_uv = U[:,31,None]+mv(J[:,31,None],delta_shell)
        return pixels, pos, rot, local, boot, shell_uv
    def observed(values, origin_uv, tolerance):
        target = values[..., :2]
        conf = np.nan_to_num(values[..., 2])
        distance = np.linalg.norm(target-origin_uv,axis=-1)
        score = np.where(is_probability[:,None], (conf-.28)/.57, (conf-1.15)/2.2)
        w = np.clip(score, 0, 1)**1.5 / (1+(distance/tolerance)**6)
        return T(np.nan_to_num(target)), T(np.nan_to_num(w)*trained[:,None])

    face, fw = observed(photo[:, :5], reference[:, 12:17], 135)
    body, bw = observed(photo[:, 5:17], reference[:, :12], 105)
    foot = photo[:,17:23].reshape(len(t),2,3,3)
    foot = np.stack((foot[:,:,:2].mean(2),foot[:,:,2]),2).reshape(len(t),4,3)
    shoe, sw = observed(foot,reference[:,[20,21,26,27]],110)
    supported = (t >= cfg['support_s'][0]) & (t <= cfg['support_s'][1])
    rail_obs = T(rail)
    rw = T(rail_quality*trained*supported)
    hand = [15]*3+[20]*15+[21]*15
    extra_pos = T(np.einsum('nbji,nbj->nbi',r[:,hand],j[:,22:]-j[:,hand]))
    extra_rot = T(r[:,hand].swapaxes(-1,-2)@r[:,22:])
    from .programme_runner_film import plane_basis
    axes_cfg = cfg['spin_axis_s']
    B,D,A=plane_basis(t,[[axes_cfg[0],axes_cfg[1]+.45]],[],.043)
    bx,ax=T(B),T(A)
    shift=torch.nn.Parameter(T(np.zeros((B.shape[1],2))),requires_grad=entry is None and boot_outline is None)
    repeated=out.parent/cfg['repeated_material']
    with np.load(repeated) as z:
        np.testing.assert_array_equal(z['pts'],pts)
        if str(z['source_sha256'])!=source or str(z['reads_sha256'])!=_sha256(measurements):
            raise ValueError('Wrong filmed material registration')
        transferred=T(z['target'])
        quality=T(z['quality']*trained[:,None])
    orbit_file=out.parent/cfg['observed_orbit']
    with np.load(orbit_file) as z:
        np.testing.assert_array_equal(z['pts'],pts)
        if str(z['source_sha256'])!=source or str(z['reads_sha256'])!=_sha256(measurements):
            raise ValueError('Wrong raised-boot orbit')
        orbit_uv=T(z['uv'])
        orbit_w=T(z['weight']*trained[:,None])
    a,b=cfg['flat_extension_s']
    flat_leg=T(ease((t-a+.10)/.22)*ease((b+.10-t)/.22))
    close_i=I(np.searchsorted(pts,[q['pts'] for q in cfg['dense_free']]))
    close_boot=T([q['centre'] for q in cfg['dense_free']])
    close_grip=T([q['grasp'] for q in cfg['dense_free']])
    interp_file=out.parent/cfg['interpolated_photo']
    with np.load(interp_file) as z:
        np.testing.assert_array_equal(z['pts'],pts)
        np.testing.assert_array_equal(z['photographic_exposure'],trained.astype(bool))
        if str(z['source_sha256'])!=source or str(z['reads_sha256'])!=_sha256(measurements):
            raise ValueError('Wrong source clock for interpolated photograph marks')
        interpolated=T(z['uv'])
        iw=T(z['weight'])
    ix_photo=I([*range(17),20,21,26,27,28,30,31])
    # These are estimates from other exposures, not observations of the held frame.
    temporal_weight=T((1+3*(1-trained))[:,None])*iw
    from .programme_interior_repair import skin_points
    skin_ref=path.with_suffix('')/'surface_interior.npz'
    mesh_rows=[]
    if warm_start:
        with np.load(skin_ref) as zs:
            if str(zs['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong contact mesh')
            keep=(zs['frames']>=ids[0])&(zs['frames']<=ids[-1])
            frames=zs['frames'][keep]-ids[0]
            material=zs['material'][keep]
            bary=zs['barycentric'][keep]
            ref_normal=T(zs['normal'][keep])
            ref_j=I(zs['joint'][keep,1])
        if len(frames):
            skin_eval=skin_points(p,old_local,frames,material,bary,T,I)
            mesh_rows=I(frames)
    extra_local=T(old_local[:,22:])
    zroot = T(origin[:,0,2])
    old_gear = origin[:,0,None,None,2]+(j[:,[7,8],None]-origin[:,:,None]+
               np.einsum('nfij,fkj->nfki',r[:,[7,8]],equipment(p)))[:,:,:,2]
    old_bottom = T(old_gear[:,:,14:].min(2))
    contact = T(np.clip((.015-old_gear[:,:,14:].min(2))/.012,0,1))
    manual = {}
    for part in ('cranium','right_steel','left_boot','left_extent','left_fragment','grasp_material'):
        rows = [q for q in cfg['observations'] if q['part']==part and q['role']=='fit']
        if rows:
            manual[part]=(I(np.searchsorted(pts,[q['pts'] for q in rows])),T([q['uv'] for q in rows]))
    opt = torch.optim.Adam([delta,shift],lr=.009)
    start = time.perf_counter()
    for it in range(iterations):
        pix,pos,rot,local,boot,shell_uv=posed()
        bc=mean_cost(pix[:,:12]-body,bw,5.)
        fc=mean_cost(pix[:,12:17]-face,fw,4.5)
        fc+=.65*mean_cost((pix[:,12:17]-pix[:,:2].mean(1)[:,None])-
                          (face-body[:,:2].mean(1)[:,None]),fw*bw[:,:2].mean(1)[:,None],5.)
        sc=mean_cost(pix[:,[20,21,26,27]]-shoe,sw,4.5)
        rc=mean_cost(pix[:,[28,30]]-rail_obs,rw[:,None].expand(-1,2),3.7)
        dst = rot[:,hand]
        hands = pos[:,hand]+mv(dst,extra_pos)
        palm = hands[:,[18,21,27]].mean(1)
        # Downstream SMPL-X joints 40–54 belong to the right hand. Couple the
        # finger pads to an interior point of the real rail, allowing them to
        # slide along it during the transition to and from the catch.
        fingers=hands[:,[20,23,26,29,32]]
        strip=boot[:,0,14:31]
        d2=(fingers[:,:,None]-strip[:,None]).square().sum(-1)
        reach=torch.sqrt(d2.amin((1,2)).clamp_min(1.e-12))
        grasp=((torch.relu(reach-.014)/.017).square()*grip_weight).mean()
        palm_distance=(palm[:,None]-strip).norm(dim=-1).amin(1)
        grasp+=.30*((torch.relu(palm_distance-.045)/.023).square()*grip_weight).mean()
        grip_uv=U[:,31]+mv(J[:,31],palm-relative_xyz[:,31])
        entry_cost=pix.new_zeros(())
        if entry is not None:
            entry_cost=8.*mean_cost(pix[ci,31]-target_centre,torch.ones_like(target_centre[:,0]),3.3)
            entry_cost+=7.*mean_cost(pix[:,31]-track,visible,3.8)
            entry_cost+=4.*mean_cost(grip_uv[gi]-target_grip,torch.ones_like(target_grip[:,0]),4.)
            entry_cost+=1.6*(torch.relu(reach-.013).square()/.016**2*grip_gate).mean()
        edges=torch.stack((shell_uv.amin(1),shell_uv.amax(1)),1)
        steady_rot=turn[:,None]@rot
        canon_step=steady_rot[:-1].transpose(-1,-2)@steady_rot[1:]
        fixed=(canon_step-torch.eye(3,device='cuda')).square().sum((-1,-2))
        # The foot rotates with the skater through end-on views. Allow small
        # rocker and articulated changes against the measured phase.
        turn_cost=(fixed[:,[7,8]]*steady[1:,None]).mean()/(2*.085**2)
        turn_cost+=.40*(fixed[:,[0,1,2,3,4,5,6,9,12,15]]*steady[1:,None]).mean()/(2*.092**2)
        transfer=mean_cost(edges-transferred[:,:2],quality[:,:1].expand(-1,2),5.0)
        chord=pix[:,24]-pix[:,22]
        prop=((transferred[:,2:4]-pix[:,22,None])*chord[:,None]).sum(-1)/chord.square().sum(1)[:,None].clamp_min(1)
        on_steel=pix[:,22,None]+prop.clamp(0,1)[:,:,None]*chord[:,None]
        transfer+=mean_cost(on_steel-transferred[:,2:4],quality[:,1:2].expand(-1,2),4.2)
        transfer+=.70*mean_cost(grip_uv-transferred[:,4],quality[:,2],5.)
        orbit_cost=mean_cost(pix[:,31]-orbit_uv[:,0],orbit_w[:,0],5.)
        orbit_cost+=mean_cost(grip_uv-orbit_uv[:,1],orbit_w[:,1]*grip_weight,5.)
        signed=mean_cost(pix[close_i,31]-close_boot,torch.ones_like(close_boot[:,0]),4.5)
        signed+=mean_cost(grip_uv[close_i]-close_grip,torch.ones_like(close_grip[:,0]),5.5)
        thigh=torch.nn.functional.normalize(pos[:,[4,5]]-pos[:,[1,2]],dim=-1)
        shin=torch.nn.functional.normalize(pos[:,[7,8]]-pos[:,[4,5]],dim=-1)
        bend=(thigh-shin).norm(dim=-1)
        posture=(torch.relu(bend[:,0]-.23).square()/.070**2*flat_leg).mean()
        posture+=(torch.relu(bend[:,1]-.37).square()/.10**2*steady).mean()
        mass_cost=.5*((ax@shift)/1.65).square().mean()+.22*(shift/.11).square().mean()
        named=0.
        for part,(fi,goal) in manual.items():
            if part=='cranium':
                value=.75*pix[fi,15:17].mean(1,keepdim=True)+.25*pix[fi,18:19]
            elif part=='right_steel':
                value=pix[fi][:,[28,30]]
            elif part=='left_extent':
                # Blur and the flexible collar broaden the apparent boundary.
                named+=1.8*mean_cost(edges[fi]-goal,torch.ones_like(goal[...,0]),5.5)
                continue
            elif part=='left_fragment':
                segment=pix[fi,24]-pix[fi,22]
                fraction=((goal-pix[fi,22,None])*segment[:,None]).sum(-1)/segment.square().sum(1)[:,None].clamp_min(1.)
                closest=pix[fi,22,None]+fraction.clamp(0,1)[:,:,None]*segment[:,None]
                named+=2.3*mean_cost(closest-goal,torch.ones_like(goal[...,0]),3.8)
                continue
            elif part=='grasp_material':
                value=grip_uv[fi,None]
            else:
                value=pix[fi,31:32]
            named+=mean_cost(value-goal,torch.ones_like(goal[...,0]),4.)
        low=boot[:,:,14:,2].amin(2)+zroot[:,None]
        air=boot[:,:,:14,2].amin(2)+zroot[:,None]
        physical=(((low-old_bottom)*contact/.0016).square()).mean()
        worst=(low-old_bottom).abs()*contact
        physical+=.72*(torch.topk(worst.flatten(),max(3,len(t)//30)).values/.0016).square().mean()
        physical+=((torch.relu(-.0013-torch.minimum(low,air))/.0016).square()).mean()
        step=local[:-1].transpose(-1,-2)@local[1:]
        angular=(step[1:]-step[:-1]).square().sum((-1,-2))
        world=rot[:,[7,8,15]]
        spin=world[:-1].transpose(-1,-2)@world[1:]
        smooth=(angular/(2*.026**2)).mean()+.48*((spin[1:]-spin[:-1]).square().sum((-1,-2))/(2*.048**2)).mean()
        smooth+=.4*((delta[2:]+delta[:-2]-2*delta[1:-1])/.035).square().mean()
        dst=rot[:,hand]
        g=face_guard(torch.cat((pos,pos[:,hand]+mv(dst,extra_pos)),1),
                     torch.cat((rot,dst@extra_rot),1))
        witness=pix.new_zeros(())
        if len(mesh_rows):
            full_pos=torch.cat((pos,hands),1)
            full_rot=torch.cat((rot,dst@extra_rot),1)
            pv=skin_eval(full_pos,full_rot,torch.cat((local,extra_local),1))
            normal=mv(full_rot[mesh_rows,ref_j],ref_normal)
            gap=((pv[:,0]-pv[:,1])*normal).sum(1)
            miss=torch.relu(.003-gap)
            witness=(miss/.0055).square().mean()+.5*(torch.topk(miss,min(30,len(miss))).values/.009).square().mean()
        interpolation=mean_cost(pix[:,ix_photo]-interpolated,temporal_weight,4.4)
        prior=.22*(delta/.45).square().mean()+.10*((pos-old)/.057).square().mean()
        loss=3.6*bc+2.9*fc+2.5*sc+3.6*rc+1.10*named+1.50*physical+smooth+.34*g+prior+1.95*turn_cost+2.4*grasp+3.2*transfer+2.8*orbit_cost+1.4*signed+2.0*posture+mass_cost+3.1*interpolation+1.05*witness+entry_cost
        if native_traces is not None:
            centre=.75*pix[:,15:17].mean(1)+.25*pix[:,18]
            head_track=mean_cost(centre-flow_uv[:,0],flow_w[:,0]**2,5.)
            boot_track=mean_cost(pix[:,31]-flow_uv[:,1],flow_w[:,1],3.5)
            runner_track=mean_cost(pix[:,[28,30]]-lower_uv,lower_w[:,None].expand(-1,2),3.7)
            # Local photographic correction around an already resolved pose.
            # The skin and the plane trajectory limit unobserved depth changes.
            pose_prior=((pos-old)/.021).square().mean()+.8*(delta/.14).square().mean()
            loss=(1.3*head_track+6.5*boot_track+5.7*runner_track+1.4*named+
                  .55*bc+.42*fc+.42*sc+.45*grasp+.45*signed+.35*posture+
                  2.2*physical+1.1*smooth+.55*g+pose_prior+.6*turn_cost+
                  3.2*witness+1.5*mass_cost+.25*interpolation)
        if boot_outline is not None:
            border_fit=mean_cost(pix[:,31]-matte_uv,matte_w**1.4,2.6)
            if matte_shape is not None:
                leather_uv=shell_uv[:,:14]
                shape_cost=mean_cost((leather_uv-leather_uv.mean(1,keepdim=True))-
                            (matte_shape-matte_shape.mean(1,keepdim=True)),matte_w[:,None].expand(-1,14),2.9)
                border_fit+=.80*shape_cost
            parent_wrist=mean_cost(pix[:,5]-U[:,5],1.-.8*grip_weight,7.)
            pose_prior=((pos-old)/.023).square().mean()+.6*(delta/.13).square().mean()
            early=T(ease((t-78.72)/.20))
            hold_cost=((torch.relu(reach-.018)/.020).square()*early*steady).mean()
            loss=(10.*border_fit+1.3*parent_wrist+.75*named+.48*signed+.55*hold_cost+
                  2.*grasp+.7*posture+3.5*physical+1.6*smooth+pose_prior+
                  2.*witness+.60*turn_cost+.25*g)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it in (int(iterations*.67),int(iterations*.86)):
            opt.param_groups[0]['lr']*=.37
        if it in (0,49,149,299,iterations-1):
            log(out,'first_spin_photographic_fit',version=destination.stem,iteration=it,
                frames=len(t),device='cuda',elapsed_s=time.perf_counter()-start,
                terms={k:float(v.detach()) for k,v in dict(body=bc,face=fc,boots=sc,runner=rc,
                       ice=physical,skin=g,spin=turn_cost,catch=grasp,transfer=transfer,plane=mass_cost,manual=named,temporal=smooth,total=loss).items()})
    with torch.no_grad():
        _,_,_,local,_,_=posed()
        edited=Rotation.from_matrix(local.cpu().numpy().reshape(-1,3,3)).as_quat().reshape(len(t),22,4)
    edit_rows=np.flatnonzero(gain.detach().cpu().numpy().ravel()>1.e-9)
    active=ids[edit_rows]
    q=p['local_quaternion'].copy()
    sign=np.sign((q[active,:22]*edited[edit_rows]).sum(2,keepdims=True))
    q[active,:22]=edited[edit_rows]*sign
    # Preserve quaternion continuity across complete turns. q and -q encode
    # the same pose, while their interpolants differ at a sign discontinuity.
    phase_sign=np.where((q[1:]*q[:-1]).sum(2)<0,-1.,1.)
    q[1:]*=np.cumprod(phase_sign,axis=0)[:,:,None]
    previous_quaternion=p['local_quaternion']
    p['local_quaternion']=q
    transport_contact_signs(p,previous_quaternion)
    fitted=shift.detach().cpu().numpy().astype(float)
    for key, basis in [('mass_plane_position_m', B), ('mass_plane_velocity_m_s', D)]:
        p[key]=p[key].copy()
        p[key][ids]+=basis@fitted
    original_root=p['pelvis_world_m'].copy()
    original_tangent=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p)
    outside=np.ones(len(clock),bool)
    outside[ids]=False
    p['pelvis_world_m'][outside]=original_root[outside]
    p['pelvis_velocity_offset_m_s'][outside]=original_tangent[outside]
    p.update(spin_interpolated_photo_sha256=_sha256(interp_file),spin_projection_parent_sha256=p.get('spin_projection_parent_sha256',_sha256(path)),spin_projection_start_sha256=_sha256(path),spin_projection_reads_sha256=_sha256(measurements),
             spin_projection_phase_sha256=_sha256(phase_file),spin_projection_rail_sha256=_sha256(trace),spin_projection_photo_sha256=_sha256(evidence))
    if boot_outline is not None:p['spin_native_free_boot_mask_sha256']=_sha256(boot_outline)
    if native_traces is not None:
        p['spin_bidirectional_tracks_sha256']=_sha256(flow_file)
        p['spin_lower_stripe_sha256']=_sha256(lower_file)
    if entry_measurements is not None:p['spin_entry_photographs_sha256']=_sha256(entry_measurements)
    write_packet(destination,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(destination.with_name(destination.stem+'_phase.npz'),**dict(phase))
    log(out,'first_spin_fit_saved',path=str(destination),sha256=_sha256(destination))
