"""Refine both rigid skates against photographed boot material and named source readings."""
import json

import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import linear_sum_assignment

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat


def fit(reg, out, path, mask_path, track_path, pose_path, support_path, read_files, version, *, coupled=False, jump_plants=None, source_windows=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(v):
        return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    record,pts,shots,cam=calibration(reg)
    fn=ProgrammeMotion(path)
    p=fn.packet
    source=record['source']['sha256']
    with np.load(mask_path) as mask,np.load(track_path) as tr,np.load(pose_path) as body:
        for item in (p,mask,tr,body):
            np.testing.assert_array_equal(item['pts'],pts)
            if str(item['source_sha256'])!=source:
                raise ValueError('Shoe measurements use another original')
        if str(mask['holds_sha256'])!=_sha256(support_path) or str(mask['texture_sha256'])!=_sha256(track_path):
            raise ValueError('Boot masks rely on different spin contacts or source patches')
        texture,tq=tr['uv'],tr['quality']
        masks,boxes,qm=mask['mask_bits'],mask['roi'],mask['quality'].copy()
        whole=body['whole']
    holds=json.loads(support_path.read_text(encoding='utf8'))
    if holds['source_sha256']!=source or str(p['camera_sha256'])!=record['camera']['sha256']:
        raise ValueError('Incorrect spin holds or calibration')
    uv=[]
    for shot in shots:
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:
            np.testing.assert_array_equal(z['pts'],pts[cam.shot_ids==shot])
            uv.extend(z['skate6_uv'][:,:,:3].mean(2))
    uv=np.asarray(uv)
    labels={}
    steel={}
    for file in read_files:
        doc=json.loads(file.read_text(encoding='utf8'))
        if doc['source_sha256']!=source or doc.get('role')=='check':
            raise ValueError('Cannot fit a different film or a reserved read set')
        for row in doc.get('free_boot_pixels',{}).get('rows',[]):
            if row['role']=='fit':
                labels[(row['pts'],('left','right').index(row['foot']))]=row['boot_centre_uv']
        for row in doc.get('samples',[]):
            if not row.get('boot_centres') or row.get('role')=='check':
                continue
            i=np.searchsorted(pts,row['pts'])
            if pts[i]!=row['pts'] or cam.shot_ids[i]!=row['shot']:
                raise ValueError('Boot on another exposure')
            obs=np.asarray(row['boot_centres'])
            if 'feet' in row:
                pairs=enumerate([('left','right').index(f) for f in row['feet']])
            else:
                pairs=zip(*linear_sum_assignment(np.linalg.norm(obs[:,None]-uv[i],axis=-1)))
            for v,f in pairs:
                labels[(row['pts'],f)]=obs[v]
        for row in doc.get('segments',[]):
            if row['role']=='fit':
                steel[(row['pts'],('left','right').index(row['foot']))]=np.linspace(*row['segment'],5)
    t=fn.times
    jump_active=np.zeros(len(t),bool)
    air=np.zeros(len(t))
    planted=np.zeros((len(t),2))
    if jump_plants is not None:
        if not coupled:
            raise ValueError('Filmed plants require a coupled body and rigid boot fit')
        plants=json.loads(jump_plants.read_text(encoding='utf8'))
        if plants['source_sha256']!=source:
            raise ValueError('Jump plants use another film')
        np.testing.assert_array_equal(plants['time_base'],p['time_base'])
        for event in plants['jumps']:
            leave,land=event['ground']
            first,last=leave['range'][0],land['range'][1]
            jump_active|=(t>=first-.34)&(t<=last+.34)
            air=np.maximum(air,ease((t-leave['range'][1])/.035)*ease((land['range'][0]-t)/.035))
            for contact in event['ground']:
                a,b=contact['range']
                s=('left','right').index(contact['side'])
                if not np.all(cam.shot_ids[(t>=a)&(t<=b)]==event['shot']):
                    raise ValueError('Contact spans a camera change')
                planted[:,s]=np.maximum(planted[:,s],ease((t-a+.035)/.035)*ease((b+.035-t)/.035))
        for row in plants['samples']:
            if row['role']!='fit':
                continue
            i=np.searchsorted(pts,row['pts'])
            if pts[i]!=row['pts'] or cam.shot_ids[i]!=row['shot']:
                raise ValueError('Wrong native plant exposure')
            key=(row['pts'],('left','right').index(row['foot']))
            labels[key]=row['centre']
            if 'steel' in row:
                steel[key]=np.linspace(*row['steel'],5)
    stance=np.full(len(t),-1)
    for hold in holds['spin_holds']:
        a,b=hold['range']
        stance[(t>=a)&(t<=b)]=('left','right').index(hold['support'])
    known=np.zeros((len(t),2))
    marks=np.zeros((len(t),2,2))
    for (stamp,f),xy in labels.items():
        i=np.searchsorted(pts,stamp)
        if pts[i]!=stamp:
            raise ValueError('Non-native boot read')
        known[i,f]=1
        marks[i,f]=xy
    photo=np.zeros_like(uv)
    span=np.zeros_like(uv)
    body_extent=np.maximum(90.,np.maximum(np.ptp(whole[:,:17,0],axis=1),np.ptp(whole[:,:17,1],axis=1)))
    foot_size=np.maximum(24.,.115*body_extent)
    for i,f in zip(*np.where(qm>.22)):
        binary=np.unpackbits(masks[i,f],axis=1)
        n,_,stats,centres=cv2.connectedComponentsWithStats(binary)
        if n<=1:
            qm[i,f]=0
            continue
        largest=1+stats[1:,4].argmax()
        frac=stats[largest,4]/binary.sum()
        photo[i,f]=boxes[i,f,:2]+(centres[largest]+.5)*boxes[i,f,2]/64-.5
        span[i,f]=stats[largest,2:4]*boxes[i,f,2]/64
        qm[i,f]*=frac
    support_i=np.flatnonzero(stance>=0)
    for i in support_i:
        s=stance[i]
        if qm[i,1-s]>.2 and photo[i,1-s,1]>uv[i,s,1]-.065*body_extent[i]:
            qm[i,1-s]=0
    qm*=np.exp(-.5*(np.linalg.norm(photo-uv,axis=-1)/(foot_size[:,None]*.78))**4)
    # A point track is a material patch on a rotating boot. Admit full weight
    # only when the observed image mask agrees that it is still on that object.
    agreement=np.linalg.norm(photo-texture,axis=-1)/foot_size[:,None]
    wt=tq*np.where(qm>.26,np.exp(-.5*(agreement/.50)**2),.47)
    wt*=np.exp(-.5*(np.linalg.norm(texture-uv,axis=-1)/(foot_size[:,None]*.85))**4)
    active=jump_active if jump_plants is not None else (stance>=0)|known.any(1)
    if source_windows is not None:
        selected=np.zeros(len(t),bool)
        for a,b in source_windows:
            selected|=(t>=a)&(t<=b)
        active=selected & ((stance>=0)|known.any(1))
    active_ix=np.flatnonzero(active)
    groups=np.split(active_ix,np.flatnonzero((np.diff(active_ix)>19)|(cam.shot_ids[active_ix[1:]]!=cam.shot_ids[active_ix[:-1]]))+1)
    space=cam.info['metres_per_scene_unit']
    local=quat_matrices(p['local_quaternion'])
    result=local.copy()
    root=p['pelvis_world_m'].copy()
    details=[]
    for g in groups:
        ix=np.arange(max(0,g[0]-10),min(len(t),g[-1]+11))
        ix=ix[cam.shot_ids[ix]==cam.shot_ids[g[0]]]
        if not len(ix) or (coupled and jump_plants is None and source_windows is None and not np.any(stance[ix]>=0)):
            continue
        n=len(ix)
        state=fn(t[ix])
        j,R=state['joints'],state['rotations']
        old=state['skates'][:,:,:3].mean(2)
        _,J=cam.with_jacobian(old/space,ix)
        jac=T(J/space)
        row=T(cam.readout_times(ix)[:,None]*np.clip(uv[ix,:,1]/1079-.5,-.5,.5))[:,:,None]
        _,K=cam.with_jacobian(j[:,[4,5]]/space,ix)
        K=T(K/space)
        h0=T(j[:,[1,2]])
        thigh0=T(R[:,[1,2]])
        knee0=T(local[ix][:,[4,5]])
        femur=T(p['rest'][[4,5]]-p['rest'][[1,2]])
        tibia=T(p['rest'][[7,8]]-p['rest'][[4,5]])
        foot0=T(j[:,[7,8]])
        proj0=T(uv[ix])
        manual=T(marks[ix]);manual_w=T(known[ix])
        pixel=T(photo[ix]);mask_w=T(np.clip((qm[ix]-.23)/.47,0,1)**2*(stance[ix]>=0)[:,None])
        patch=T(texture[ix]);patch_w=T(wt[ix]**2*(stance[ix]>=0)[:,None])
        u=np.arange(n)/2.2
        B=BSpline.design_matrix(u,np.arange(-3,int(u[-1])+5),3).toarray()
        B*=ease(np.minimum(ix-ix[0],ix[-1]-ix)/8)[:,None]
        B=T(B)
        degrees=7 if coupled else 4
        d0=torch.nn.Parameter(T(np.zeros((B.shape[1],2*degrees))))
        parameters=[d0]
        if coupled:
            from .programme_world_player import equipment
            ru=np.arange(n)/8.
            smooth=BSpline.design_matrix(ru,np.arange(-3,int(ru[-1])+5),3).toarray()
            RB=T(smooth*ease(np.minimum(ix-ix[0],ix[-1]-ix)/9)[:,None])
            root_control=torch.nn.Parameter(T(np.zeros((RB.shape[1],3))))
            parameters.append(root_control)
            nodes=np.concatenate([equipment(p)[:,:14],p['mount_local_m']],axis=1)
            shell=T(nodes)
            origin=state['joints'][:,[7,8],None]+np.einsum('nsij,skj->nski',R[:,[7,8]],nodes)
            image,der=cam.with_jacobian(origin.reshape(n,-1,3)/space,ix)
            base_skin=T(origin)
            base_uv=T(image.reshape(n,2,-1,2))
            shell_J=T(der.reshape(n,2,-1,2,3)/space)
            ankle0=T(R[:,[7,8]])
            skin_row=T(cam.readout_times(ix)[:,None,None]*np.clip(image.reshape(n,2,-1,2)[:,:,:,1]/1079-.5,-.5,.5))[...,None]
            body_ids=[0,3,15,16,17,18,19,20,21]
            _,dj=cam.with_jacobian(j[:,body_ids]/space,ix)
            upper_J=T(dj/space)
            measured_span=T(span[ix])
            line_i,line_f,line_xy=[],[],[]
            for (stamp,f),v in steel.items():
                k=np.searchsorted(pts[ix],stamp)
                if k<n and pts[ix[k]]==stamp:
                    line_i.append(k);line_f.append(f);line_xy.append(v)
            if line_i:
                line_xy=T(np.stack(line_xy))
            confirmed=T(np.stack([stance[ix]==s for s in (0,1)],1))
            if jump_plants is not None or source_windows is not None:
                mass_ids=p['mass_ids']
                leg=np.isin(mass_ids,[1,2,4,5,7,8,10,11])
                ids=mass_ids[leg]
                driver=np.where(ids==10,7,np.where(ids==11,8,ids))
                driver_order=np.searchsorted([1,2,4,5,7,8],driver)
                mass=T(p['mass_fraction'][leg])
                centre=j[:,ids]+(R[:,ids]@p['mass_offsets'][leg,:,None])[...,0]
                lever=T((R[:,driver].swapaxes(-1,-2)@(centre-j[:,driver])[...,None])[...,0])
                old_centre=T(centre)
            if jump_plants is not None:
                confirmed=T(planted[ix])
                air_w=T(air[ix])
                # Translating an airborne parabola, or changing its horizontal
                # velocity, does not change its acceleration. Retain the measured
                # flight curvature while letting the contacts locate it in depth.
                clock=T(t[ix]-t[ix].mean())
                affine=torch.stack((torch.ones_like(clock),clock),1)
                solve_affine=torch.linalg.pinv(air_w[:,None]*affine)
        opt=torch.optim.Adam(parameters,lr=.025)
        z0=state['skates'][:,:,3:,2].min(2)
        floor=np.exp(-.5*(z0/.048)**2)
        for s in (0,1):
            floor[stance[ix]==s,s]=1
        floor=T(floor)
        if jump_plants is not None:
            floor=floor*(1-confirmed)
        hinge=T([1.,0.,0.])
        old_k=T(j[:,[4,5]])
        def err(x,s):
            return torch.sqrt(1+(x/s).square().sum(-1))-1
        for epoch in range(300):
            d=(B@d0).reshape(n,2,degrees)
            thigh=thigh0@axis_angle_to_matrix(d[:,:,:3])
            kr=knee0@axis_angle_to_matrix(d[:,:,3:4]*hinge)
            shin=thigh@kr
            root_move=RB@root_control if coupled else 0.
            knee=h0+(root_move[:,None] if coupled else 0.)+(thigh@femur[:,:,None])[...,0]
            ankle=knee+(shin@tibia[:,:,None])[...,0]
            move=ankle-foot0
            delta=jac@(move+row*torch.gradient(move,spacing=.02,dim=0)[0])[...,None]
            proj=proj0+delta[...,0]
            if coupled:
                ankle_rotation=ankle0@axis_angle_to_matrix(d[:,:,4:])
                actual=ankle[:,:,None]+(ankle_rotation[:,:,None]@shell[...,None])[...,0]
                disp=actual-base_skin
                image=base_uv+(shell_J@(disp+skin_row*torch.gradient(disp,spacing=.02,dim=0)[0])[...,None])[...,0]
                proj=image[:,:,14:17].mean(2)
            loss=14*(manual_w*err(proj-manual,2.8)).sum()/manual_w.sum().clamp_min(5)
            loss+=2.7*(mask_w*err(proj-pixel,4.2)).mean()+1.15*(patch_w*err(proj-patch,5.)).mean()
            loss+=.42*err(proj-proj0,7.).mean()+.62*err((K@(knee-old_k)[...,None])[...,0],6.).mean()
            loss+=.54*(move/.074).square().mean()+2.0*(floor*(move[:,:,2]/.010).square()).mean()
            if coupled:
                shape=image[:,:,:14]
                loss+=.70*(mask_w*err(shape.amax(2)-shape.amin(2)-measured_span,6.)).mean()
                height=actual[:,:,-3:,2].amin(2)
                if jump_plants is not None or source_windows is not None:
                    positions=torch.cat([h0+root_move[:,None],knee,ankle],1)[:,driver_order]
                    rotations=torch.cat([thigh,shin,ankle_rotation],1)[:,driver_order]
                    com=root_move+((positions+(rotations@lever[...,None])[...,0]-old_centre-root_move[:,None])*mass[None,:,None]).sum(1)
                if jump_plants is not None:
                    loss+=4.0*(confirmed*(height/.0018).square()).sum()/confirmed.sum().clamp_min(1)
                    loss+=(height.clamp_max(0)/.003).square().mean()
                    trend=affine@(solve_affine@(air_w[:,None]*com))
                    loss+=2.2*(air_w[:,None]*((com-trend)/.0026).square()).mean()
                    rail_move=image[:,:,-3:]-base_uv[:,:,-3:]
                    loss+=2.0*(confirmed[:,:,None]*err(rail_move,2.6)).sum()/(3*confirmed.sum().clamp_min(1))
                    loss+=.8*(confirmed*err(proj-proj0,4.)).sum()/confirmed.sum().clamp_min(1)
                else:
                    loss+=2.8*(confirmed*(height/.0028).square()).mean()
                if source_windows is not None:
                    shell_low=actual[:,:,:14,2].amin(2)
                    loss+=3*((.0015-shell_low).clamp_min(0)/.0014).square().mean()
                    loss+=3*((.0008-height).clamp_min(0)/.0015).square().mean()
                    loss+=.9*(torch.diff(com,n=2,dim=0)/.00065).square().mean()
                loss+=.85*((upper_J@root_move[:,None,:,None])[...,0]/4.).square().mean()
                loss+=.35*(root_move/.18).square().mean()+.9*(torch.diff(root_move,n=2,dim=0)/.0018).square().mean()
                if line_i:
                    rail=image[line_i,line_f,-3:];vector=rail[:,1:]-rail[:,:-1]
                    ray=line_xy[:,:,None]-rail[:,None,:-1]
                    alpha=((ray*vector[:,None]).sum(-1)/vector.square().sum(-1)[:,None].clamp_min(.01)).clamp(0,1)
                    distance=(ray-alpha[...,None]*vector[:,None]).square().sum(-1).amin(-1)
                    loss+=2.1*(torch.sqrt(1+distance/2.8**2)-1).mean()
            loss+=.33*(d/.18).square().mean()+.70*(torch.diff(d,n=2,dim=0)/.016).square().mean()
            loss+=.8*(torch.diff(move,n=2,dim=0)/.0075).square().mean()
            theta=torch.atan2(kr[:,:,2,1],kr[:,:,1,1])
            loss+=2*((-.02-theta).clamp_min(0)/.023).square().mean()
            loss+=2*((theta-2.72).clamp_min(0)/.04).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if epoch in (145,230):
                opt.param_groups[0]['lr']*=.4
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite boot material fit')
        th=thigh.detach().cpu().numpy()
        kn=kr.detach().cpu().numpy()
        result[np.ix_(ix,[1,2])]=R[:,:1].transpose(0,1,3,2)@th
        result[np.ix_(ix,[4,5])]=kn
        ar=ankle_rotation.detach().cpu().numpy() if coupled else R[:,[7,8]]
        result[np.ix_(ix,[7,8])]=(th@kn).swapaxes(-1,-2)@ar
        if coupled:
            root[ix]+=root_move.detach().cpu().numpy()
        details.append(dict(source_s=[float(t[g[0]]),float(t[g[-1]])],manual=int(manual_w.sum()),
                            mask_proposals=int((mask_w>.25).sum())))
    dest=path.with_name(version+'.npz')
    output=dict(p,local_quaternion=make_quat(result),pelvis_world_m=root)
    if jump_plants is not None:
        output.update(jump_plant_parent_sha256=_sha256(path),jump_plant_reads_sha256=_sha256(jump_plants))
    else:
        output.update(filmed_boot_parent_sha256=_sha256(path),filmed_boot_masks_sha256=_sha256(mask_path),
                      filmed_boot_read_hashes=[_sha256(f) for f in read_files])
    write_packet(dest,**output)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'source_boot_material_fit',sha256=_sha256(dest),ranges=details)
    return dest


# Measurements are native pixels. Approximate landmarks behind a hem have larger
# scales than directly visible material. A cropped view is never a size datum.
PROFILE_NAMES = ('tail', 'post_rear', 'post_front', 'pick', 'heel', 'arch', 'toe',
                 'seat_rear', 'seat_front', 'sole_toe', 'instep', 'fore_min', 'fore_max')
ASSEMBLY_FIELDS = ('sole_length_mm', 'sole_width_mm', 'front_mount_height_mm', 'rear_mount_height_mm',
                   'heel_block_height_mm', 'runner_rear_extension_mm', 'toe_head_length_mm',
                   'runner_front_inset_mm', 'rear_post_pct', 'front_post_pct', 'blade_web_height_mm',
                   'upper_rise_mm')


def filmed_parameters(g):
    """Use the same metric parameters for source measurements and mesh construction."""
    from .skate_template import SkateParameters
    return SkateParameters.from_registration(g)


def filmed_material(p, rise):
    """Points in the mounted boot frame, prior to the subject's left/right ankle binding."""
    from .skate_template import profile_height

    l, w = p.sole_length_m, p.sole_width_m
    a, b = p.rear_mount_height_m, p.front_mount_height_m
    tip, end, tail = p.toe_head_length_m, l-p.runner_front_inset_m, -p.runner_rear_extension_m
    xr, xf = l*p.rear_post_upper_fraction, l*p.front_post_upper_fraction
    ht, hr, hf, he = profile_height([tail, xr, xf, end], p)
    web = p.blade_web_height_m
    # The observed bright/dark corner is between the outer tooth and its root.
    # Keeping this distinct from the foremost solid vertex avoids identifying
    # the extreme of the glare with a fixed toe-tooth point.
    return np.array([
        [tail, 0, ht+.5*web], [xr, 0, .5*(hr+web+a-p.plate_thickness_m)],
        [xf, 0, .5*(hf+web+b-p.plate_thickness_m)], [end+.87*tip, 0, he+.73*tip+.21*web],
        [0, 0, a+.004], [.30*l, 0, a+p.heel_block_height_m], [l, 0, b+p.sole_thickness_m+.06*rise],
        [xr, 0, a], [xf, 0, b], [.97*l, 0, b], [xf, 0, b+p.sole_thickness_m+.39*rise],
        [.69*l, -.49*w, b+p.sole_thickness_m+.17*rise],
        [.69*l, .49*w, b+p.sole_thickness_m+.17*rise],
    ])


def web_samples(p, fractions):
    """Signed-distance stations are ordered by arc domain, never by old ankle coordinates."""
    from .skate_template import profile_height
    x = -p.runner_rear_extension_m + np.asarray(fractions) * (
        p.sole_length_m-p.runner_front_inset_m+p.runner_rear_extension_m)
    return np.stack([x, x*0., profile_height(x, p)+.5*p.blade_web_height_m], axis=-1)


def rebind_steel(steel, packet, g):
    """Transfer only the material sampling rule. Observed UV, normals and weights are immutable."""
    p = filmed_parameters(g)
    x = np.asarray(steel['blade_x_m'])
    # The original locations must be specified before this packet is reused.
    fractions = np.asarray(steel['web_fraction'])
    if x.shape != fractions.shape or (fractions < 0).any() or (fractions > 1).any():
        raise ValueError('Bad web fraction table')
    xyz = web_samples(p, fractions)
    local = (xyz - packet['shoe_anchor_local_m'][:, None]) @ packet['shoe_mount_basis'].transpose(0, 2, 1)
    return dict(steel, local_m=np.broadcast_to(local, steel['local_m'].shape), blade_x_m=xyz[:, 0])


def read_filmed_material(track, records):
    grouped = {}
    for reading in records:
        i = track.rows_at(int(reading['pts']))
        i = i[(track.shot[i] == reading['shot']) & (track.frame[i] == int(reading['frame']))]
        if len(i) != 1 or reading['foot'] not in ('L', 'R'):
            raise ValueError('Incorrect material binding')
        key = (int(i[0]), 'LR'.index(reading['foot']))
        marks = grouped.setdefault(key, np.zeros((len(PROFILE_NAMES), 3)))
        loc = PROFILE_NAMES.index(reading['material'])
        if marks[loc, 2] != 0:
            raise ValueError('Duplicate material mark')
        marks[loc] = [float(reading[k]) for k in ('u', 'v', 'weight')]
    row, side = np.asarray(list(grouped)).T
    return row, side, np.stack(list(grouped.values()))


def fit_filmed_assembly(track, packet, records, steel, *, reweight=None, web_read=None,
                        enforce_mount=False, collar_reads=None):
    """Calibrate one shared assembly, profiling out per-view orientation and position.

    For each exposure the 5 nuisance variables are across-view displacement,
    displacement along the ground sight line, and a local roll, pitch and yaw.
    The sole is seated by the lower envelope of BOTH edges and the teeth.
    No skater poses, source ticks, or camera parameters are updated here.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from .skate_template import profile_height

    row, side, marks = read_filmed_material(track, records)
    motion = ProgrammeMotion.from_exposures(track, packet)
    idx = motion.motion_axis.row_to_state[row]
    state = motion(motion.times[idx])
    N = len(row)
    a = np.arange(N)
    A = state['rotations'][a, side+7]
    R0 = A @ packet['shoe_mount_basis'][side]
    origin = state['joints'][a, side+7] - (R0 @ packet['shoe_anchor_local_m'][side, :, None])[..., 0]
    q = track.c[row]
    Q = Rotation.from_rotvec(q[:, 3:6]).as_matrix()
    along = origin - q[:, :3]
    along[:, 2] = 0.
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    across = np.cross([0., 0., 1.], along)
    scale = q[:, 6]/np.linalg.norm(origin-q[:, :3], axis=1)
    sig_mm = np.array([[4.7, 3.3], [5.0, 5.0], [5.0, 5.0], [5.2, 5.1], [8., 7.], [12., 9.],
                       [5.8, 9.], [7., 4.6], [6., 4.5], [6., 5.5], [16., 12.], [5., 9.], [5., 9.]])
    sig = np.hypot(scale[:, None, None]*.001*sig_mm[None], 1.05)
    y, w = marks[..., :2], np.sqrt(marks[..., 2:3])
    uv0, normal, strength = (steel[key][row, side] for key in ('uv', 'normal', 'weight'))
    directions = (y[:, -1] - y[:, -2])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1.)
    if collar_reads:
        # Estimate the height of the visible leather edge. Its horizontal
        # position is not stable during flexion.
        collar = np.zeros((N, 3))
        lookup = {(int(track.pts[i]), int(track.frame[i]), 'LR'[k]): j
                  for j,(i,k) in enumerate(zip(row,side))}
        for c in collar_reads:
            i = lookup[c['pts'],c['frame'],c['foot']]
            collar[i] = c['u'], c['v'], c['weight']
        toward = np.sign(((q[:,:3]-origin)*R0[:,:,1]).sum(-1))
    sw = np.ones(N) if reweight is None else np.asarray(reweight)
    size = float(packet['auto_length_m']*1000)
    prior = np.array([size, packet['skate_dimensions_m'][1]*1000, 46., 46., 21., 20., 16., 7., 14., 70., 12., 145.])
    sd = np.array([10., 7., 8., 8., 6., 10., 7., 5., 3., 4., 2., 13.])
    if web_read is not None:
        prior[10], sd[10] = web_read
        sd[10] = max(float(sd[10]), 1.e-6)
    lower = np.array([size-18., 68., 34., 34., 11., 6., 6., 1., 6., 65., 8., 115.])
    upper = np.array([size+23., 112., 63., 63., 38., 39., 31., min(.075*(size-18.), 15.), 22., 81., 16., 180.])
    if enforce_mount:
        # Leave room for the entire lower face of the nose post even at
        # the smallest admissible length. The inset guard alone allows
        # the post to run off the steel. Use exactly the mesh's rise curve.
        from .skate_template import SkateParameters
        upper[7] = min(upper[7], lower[0]*(1.-SkateParameters().front_nose_post_lower_fraction-.035))
    K = len(prior)
    dof = 5
    def shape(x):
        val = prior + sd*x[:K]
        if web_read is not None and web_read[1] == 0:
            val[10] = prior[10]
        return val

    def proj(world):
        P = (world - q[:, None, :3]) @ Q.transpose(0, 2, 1)
        C = q[:, None]
        x, y = (P[..., :2]/P[..., 2:]).transpose(2, 0, 1)
        r = x*x+y*y
        m = 1 + r*(C[..., 7]+r*(C[..., 8]+r*C[..., 11]))
        u = x*m + 2*C[..., 12]*x*y + C[..., 13]*(r+2*x*x)
        v = y*m + C[..., 12]*(r+2*y*y) + 2*C[..., 13]*x*y
        return np.stack([u+C[..., 15]*v, (1+C[..., 14])*v], -1) * C[..., 6:7]+C[..., 9:11]

    def model(x):
        g = dict(zip(ASSEMBLY_FIELDS, shape(x)))
        p = filmed_parameters(g)
        xyz = filmed_material(p, g['upper_rise_mm']*.001)
        if enforce_mount:
            fraction = p.front_post_upper_fraction
            height = np.interp(fraction, [.62, .76, .90], [.50, .29, .21])
            xyz[10, 2] += (height-.39)*g['upper_rise_mm']*.001
        web = web_samples(p, steel['web_fraction'])
        stations = np.linspace(-p.runner_rear_extension_m, p.sole_length_m - p.runner_front_inset_m, 81)
        h = profile_height(stations, p)
        tip = np.array([.007, .014, .020])*p.toe_head_length_m/.024
        heights = np.array([.003, .009, .014])*p.toe_head_length_m/.024
        xedge, zedge = np.r_[stations, stations[-1]+tip], np.r_[h, h[-1]+heights]
        nuisance = x[K:].reshape(N, dof)
        dx = nuisance * np.array([.022, .104, .14, .042, .18])
        R = R0 @ Rotation.from_rotvec(dx[:, 2:]).as_matrix()
        O = origin + across*dx[:, :1] + along*dx[:, 1:2]
        O[:, 2] = (np.abs(R[:, 2, 1])*.5*p.blade_width_m -
                   (R[:, 2, :1]*xedge+R[:, 2, 2:]*zedge).min(axis=1))
        # For end-on reads only the measured transverse width is interpreted.
        pred = proj(O[:, None] + np.vstack([xyz, web]) @ R.transpose(0, 2, 1))
        uv, web_uv = pred[:, :len(PROFILE_NAMES)], pred[:, len(PROFILE_NAMES):]
        diff = (uv-y)
        span = ((uv[:, -1] - uv[:, -2])*directions).sum(-1)
        diff[:, -2:] = 0
        diff[:, -1, 0] = abs(span) - np.linalg.norm(y[:, -1]-y[:, -2], axis=-1)
        line = ((web_uv-uv0)*normal).sum(-1)
        if collar_reads:
            rim = np.c_[np.full(N,.27*p.sole_length_m),toward*.38*p.sole_width_m,
                        np.full(N,p.rear_mount_height_m+p.heel_block_height_m+
                                p.sole_thickness_m+.99*g['upper_rise_mm']*.001)]
            point = proj(O[:,None]+rim[:,None]@R.transpose(0,2,1))[:,0]
            axis_uv = uv[:,3]-uv[:,0]
            perp = np.stack([-axis_uv[:,1],axis_uv[:,0]],axis=1)
            perp /= np.maximum(1.,np.linalg.norm(perp,axis=1,keepdims=True))
            gap = ((point-collar[:,:2])*perp).sum(1)*np.sqrt(collar[:,2])/np.hypot(1.4,.009*scale)
            line = np.c_[line,gap]
        return diff, line, O, R, uv

    def err(x):
        diff, line, O, R, uv = model(x)
        measurement = np.c_[(diff*w/sig).reshape(N, -1),
                            line[:,:strength.shape[1]]*np.sqrt(strength)/1.65,
                            line[:,strength.shape[1]:]] * sw[:, None]
        pars = shape(x)
        # Cauchy-like downweighting of reflected and motion-broadened edges.
        robust = measurement*np.sqrt(2/(np.sqrt(1+(measurement/1.65)**2)+1))
        prior_r = np.r_[x[:K], (pars[2]-pars[3])/3.5]
        return np.r_[prior_r, np.c_[robust, x[K:].reshape(N, dof)].ravel()]

    def blocks(x):
        # Independent views have disjoint local blocks. Five perturbations
        # differentiate all their poses regardless of the number of views.
        h = 1.e-5
        r0 = err(x)
        J = np.empty((len(r0), K+dof))
        for k in range(K+dof):
            dx = x.copy()
            if k < K:
                dx[k] += h
            else:
                dx[k::dof] += h
            J[:, k] = (err(dx)-r0)/h
        return J

    from scipy.sparse import csr_matrix
    def jac(x):
        J = blocks(x)
        width = (len(J)-K-1)//N
        cols = np.tile(np.arange(K+dof, dtype=np.int32), (len(J), 1))
        cols[K+1:, K:] += np.repeat(dof*a, width)[:, None].astype('i')
        return csr_matrix((J.ravel(), cols.ravel(), np.arange(0, J.size+1, K+dof)),
                          shape=(len(J), len(x)))

    res = least_squares(err, np.zeros(K+N*dof), jac=jac, max_nfev=55, ftol=1.e-7, tr_options={"atol":1.e-7,"btol":1.e-7},
                         bounds=(np.r_[(lower-prior)/sd, np.full(N*dof, -4.)],
                                 np.r_[(upper-prior)/sd, np.full(N*dof, 4.)]))
    x = res.x
    d, line, O, R, uv = model(x)
    spec = dict(zip(ASSEMBLY_FIELDS, shape(x).tolist()))
    B = blocks(x)
    J = B[K+1:].reshape(N, -1, K+dof)
    Js, Jv = J[:, :, :K], J[:, :, K:]
    V = Jv.transpose(0, 2, 1)
    projected = Js-Jv @ np.linalg.solve(V @ Jv, V @ Js)
    normal_s = B[:, :K].T @ B[:, :K] - Js.reshape(-1,K).T @ (Js-projected).reshape(-1,K)
    uncertainty = sd*np.sqrt(np.diagonal(np.linalg.pinv(normal_s)))
    if web_read is not None and web_read[1] == 0:
        uncertainty[10] = 0.
    details = dict(row=row, side=side, marks=marks, labels=PROFILE_NAMES,
                   error_px=d, steel_error_px=line[:,:strength.shape[1]], origin=O, rotation=R, prediction=uv,
                   standardized_nuisance=x[K:].reshape(N, dof), assembly_values=shape(x),
                   standardized_prior=x[:K], sensitivity=uncertainty, cost=np.array(res.cost))
    if collar_reads:
        details.update(collar_uv_weight=collar, collar_normalized=line[:,-1])
    return spec, details



def optical_batch(q, xyz):
    """Q16 projection with paired camera/object rows on the physical branch."""
    from scipy.spatial.transform import Rotation
    q = np.asarray(q)
    R = Rotation.from_rotvec(q[:, 3:6]).as_matrix()
    p = (xyz-q[:, None, :3]) @ R.transpose(0, 2, 1)
    if np.any(p[..., 2] <= 0):
        raise ValueError("Points behind calibrated camera")
    C = q[:, None]
    x, y = (p[..., :2]/p[..., 2:]).transpose(2, 0, 1)
    r = x*x+y*y
    m = 1+r*(C[..., 7]+r*(C[..., 8]+r*C[..., 11]))
    u = x*m+2*C[..., 12]*x*y+C[..., 13]*(r+2*x*x)
    v = y*m+C[..., 12]*(r+2*y*y)+2*C[..., 13]*x*y
    return np.stack([u+C[..., 15]*v, (1+C[..., 14])*v], -1)*C[..., 6:7]+C[..., 9:11]


def scan_filmed_material(track, packet, frames, records, steel, *, workers=4):
    """Match locally visible boot features in the original exposure, not in a rendering.

    The previous solution supplies the search transform, not a target. Positions
    are re-read at each exposure. Keep the response, ambiguity and border failures
    even when the normal/contrast tests reject a proposed correspondence.
    """
    from concurrent.futures import ThreadPoolExecutor

    motion = ProgrammeMotion.from_exposures(track, packet)
    state = motion(motion.times)
    samples = motion.motion_axis.sample_rows
    rows, feet = np.repeat(samples, 2), np.tile([0, 1], len(samples))
    st = motion.motion_axis.row_to_state[rows]
    A = state['rotations'][st, feet+7]
    R = A @ packet['shoe_mount_basis'][feet]
    O = state['joints'][st, feet+7] - (R @ packet['shoe_anchor_local_m'][feet, :, None])[..., 0]
    # Take the local image axis from the foreshortened steel. Treat its normal
    # separately so even a tilted boot has comparable image templates.
    cam = track.c[rows]
    pins = O[:, None]+np.array([[0., 0, 0], [.20, 0, 0], [0., 0, .10]]) @ R.transpose(0, 2, 1)
    uv = optical_batch(cam, pins)
    rays = O+.10*R[..., 0]-cam[:, :3]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    look = (rays[:, None] @ R)[:, 0]
    u = (uv[:, 1]-uv[:, 0])/200.
    v = np.stack([-u[:, 1], u[:, 0]], -1)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= np.sum(v*(uv[:, 2]-uv[:, 0]), -1, keepdims=True)*.01
    M = np.stack([u, v], axis=1)
    # Millimetres define only the raster sampling step. A match may move
    # anywhere in the search strip. No penalty for a change in apparent span.
    steel_support = (steel['weight'][rows, feet] > .05).sum(-1)
    imidx = track.frame[rows] - track.frame.min()
    inside = np.all((uv > [2, 2]) & (uv < np.array(frames.shape[1:3][::-1])-[3, 3]), axis=(1, 2))
    valid = ((abs(look[:, 0]) < .76) & (abs(look[:, 2]) < .69) &
             (np.linalg.norm(u, axis=1) > .165) & (np.linalg.norm(v, axis=1) > .135) &
             inside & ((steel_support >= 2) | (np.linalg.norm(u, axis=1) > .265)))
    seed_r, seed_k, mark = read_filmed_material(track, records)
    index = {(int(row), int(k)): i for i, (row, k) in enumerate(zip(rows, feet))}
    seeds = [(index[int(row), int(k)], m) for row, k, m in zip(seed_r, seed_k, mark)
             if (int(row), int(k)) in index and m[:11, 2].max() > .60]
    labels = ('tail', 'post_rear', 'post_front', 'pick', 'heel', 'toe', 'seat_front', 'arch')
    # MM centres, half template width/height and half search width/height.
    boxes = [(-18, 12, 35, 20, 67, 26), (28, 26, 33, 25, 65, 28),
             (151, 24, 34, 26, 63, 28), (231, 21, 35, 26, 64, 30),
             (0, 49, 41, 37, 56, 45), (223, 64, 41, 38, 55, 39),
             (149, 45, 36, 35, 58, 38), (71, 68, 44, 36, 59, 41)]
    def warp(i, offset, nx, ny):
        T = np.c_[2.*M[i].T, offset]
        a = cv2.warpAffine(frames[imidx[i]], T, (nx, ny),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        grey = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype('f')
        return grey

    templates = []
    for label, (_, _, dx, dy, _, _) in zip(labels, boxes):
        patches = []
        for i, m in seeds:
            x, y, w = m[PROFILE_NAMES.index(label)]
            if w == 0:
                continue
            view = warp(i, np.array([x, y])-[dx, dy] @ M[i], dx+1, dy+1)
            if view.std() > 6:
                patches.append((i, view))
        templates.append(patches)

    def search(i):
        out = np.zeros((len(boxes), 10))
        # One rectification per frame, including room for the free searches.
        full = warp(i, uv[i, 0]+[-128, -58] @ M[i], 246, 122)
        for j, (x, y, dx, dy, wx, wy) in enumerate(boxes):
            x0, y0 = (x-wx-dx+128)//2, (y-wy-dy+58)//2
            patch = full[y0:y0+wy+dy+1, x0:x0+wx+dx+1]
            if patch.std() < 3:
                continue
            votes = []
            for ref, tpl in templates[j]:
                if i == ref:
                    continue
                r = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
                votes.append(r)
            if len(votes) < 3:
                continue
            votes = np.asarray(votes)
            top = np.partition(votes, -3, axis=0)[-3:]
            agreement = .65*top.mean(0)+.35*np.maximum(votes, 0.).mean(0)
            yy, xx = np.unravel_index(agreement.argmax(), agreement.shape)
            best = agreement[yy, xx]
            region = patch[yy:yy+dy+1, xx:xx+dx+1]
            contrast = float(region.std())
            bound = min(yy, xx, agreement.shape[0]-yy-1, agreement.shape[1]-xx-1)
            # Approximate quadratic localization independently in each direction.
            def shift(ray, k):
                if not (0 < k < len(ray)-1):
                    return 0.
                return .5*(ray[k+1]-ray[k-1])/max(2*ray[k]-ray[k+1]-ray[k-1], 1.e-5)
            sx, sy = shift(agreement[yy], xx), shift(agreement[:, xx], yy)
            offset = np.array([2*(x0+xx+sx)-128+dx, 2*(y0+yy+sy)-58+dy])
            loc = uv[i, 0]+offset @ M[i]
            near = np.s_[max(yy-5, 0):yy+6, max(xx-8, 0):xx+9]
            consensus = np.mean(votes[(slice(None),) + near].max(axis=(1, 2)) > votes.max(axis=(1, 2))-.004)
            agreement[near] = -1.
            margin = best-agreement.max()
            out[j] = [*loc, best, margin, contrast, bound, consensus, *offset, float(top[:, yy, xx].mean())]
        return out

    pick = np.flatnonzero(valid)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = np.array(list(pool.map(search, pick)))
    return dict(row=rows[pick], side=feet[pick], labels=np.array(labels),
                state=st[pick], frame=track.frame[rows[pick]], pts=track.pts[rows[pick]],
                shot=track.shot[rows[pick]], local_view=look[pick], mm_to_sensor=M[pick],
                steel_count=steel_support[pick], raw=scores, search_origin=uv[pick, 0],
                fields=np.array(['u','v','response','gap','contrast','margin','consensus',
                                 'search_x_mm','search_y_mm','top3_response']),
                all_row=rows, all_side=feet, selected=valid, template_rows=seed_r, template_side=seed_k)



def consolidate_filmed_scans(scans, lowest, *, hand=None):
    """Select one coherent material hypothesis per view from multiple template banks.

    A specular reflection can reverse the contrast under a runner. Keep the
    banks independent while searching. Pool only complete hypotheses, so that
    the toe from one boot and the heel from another cannot create a spurious
    length. Preserve which templates voted and which hypothesis was chosen.
    Repeated reference frames must not become additional calibration views.
    """
    if not scans:
        raise ValueError("Expected at least one material search")
    first = scans[0]
    fixed = ("frame", "row", "side", "pts", "shot", "state", "labels", "fields",
             "local_view", "mm_to_sensor", "search_origin", "steel_count")
    decisions = []
    banks = []
    for bank, scan in enumerate(scans):
        for key in fixed:
            if bank and not np.array_equal(scan[key], first[key]):
                raise ValueError("Template searches disagree on " + key)
        admitted = screen_filmed_material(scan, lowest, hand=hand)
        # Size evidence must have both ends and a grounded side view.
        # For the remaining profiles prefer coherent sharp points.
        w = admitted["weight"]
        q = .70*w.sum(1) + .30*(w > 0).sum(1)
        score = np.where(admitted["calibrate"], 16., 0.) + 8.*admitted["useful"] + q
        score -= admitted["impossible"].astype(float)
        decisions.append(score)
        banks.append(np.full_like(scan["template_rows"], bank))
    winner = np.argmax(np.stack(decisions), axis=0)
    combined = dict(first, raw=np.stack([s["raw"] for s in scans])[winner, np.arange(len(winner))],
                    bank_id=winner, bank_scores=np.stack(decisions), template_bank=np.concatenate(banks))
    for key in ("template_rows", "template_side"):
        combined[key] = np.concatenate([s[key] for s in scans])
    return combined, screen_filmed_material(combined, lowest, hand=hand)


def screen_filmed_material(scan, lowest, *, hand=None):
    """Per-read image and correspondence gates, plus a stricter side-view size subset.

    Report the raw vote for rejected matches. Fore/aft reversals, a pick on the
    next foot, and ambiguous doubled images must not become length readings.
    """
    v = scan['raw']
    ix = dict(zip(scan['labels'], range(len(scan['labels']))))
    x = v[..., 7]
    def ramp(v, lo, width):
        return np.clip((v-lo)/width, 0, 1)

    quality = (ramp(v[..., 2], .49, .23)*ramp(v[..., 3], .006, .1)*
               ramp(v[..., 4], 5, 17)*ramp(v[..., 5], .5, 4)*ramp(v[..., 6], .13, .46))
    w = quality.copy()
    low = w < .12
    w[low] = 0
    # A strong material consensus requires at least two other, spatially
    # distinct readings and a coherent ordering. Invalid votes are retained.
    tail, toe = ix['tail'], ix['pick']
    span = x[:, toe] - x[:, tail]
    long = np.maximum(span, 1)
    rear, front = ix['post_rear'], ix['post_front']
    phi = (x-x[:, tail, None])/long[:, None]
    extremes = (w[:, tail] > 0) & (w[:, toe] > 0)
    impossible = extremes & ((span < 140) | (span > 348) |
                              (abs(v[:, tail, 8]-v[:, toe, 8]) > 40))
    band = {'post_rear': (.06, .33), 'post_front': (.50, .82), 'toe': (.75, 1.18),
            'heel': (-.07, .28), 'seat_front': (.48, .83), 'arch': (.19, .60)}
    conflict = np.zeros_like(w, bool)
    for label, (a, b) in band.items():
        j = ix[label]
        conflict[:, j] = extremes & ((phi[:, j] < a) | (phi[:, j] > b))
    w[conflict] = 0
    post_gap = x[:, front] - x[:, rear]
    posts = (w[:, rear] > 0) & (w[:, front] > 0)
    impossible |= posts & ((post_gap < 60) | (post_gap > 180))
    impossible |= extremes & posts & (np.abs(post_gap/long-.5) > .115)
    perspective = abs(scan['local_view'])
    # Keep near end-on views for contour/normal observations, not axial point matches.
    useful = ((~impossible) & (perspective[:, 0] < .67) & (perspective[:, 2] < .59) &
              (scan['steel_count'] >= 3) & ((w > 0).sum(1) >= 3) &
              (extremes | posts | (((w[:, rear]+w[:, tail]) > 0) &
                                   ((w[:, front]+w[:, toe]) > 0))))
    w[~useful] = 0
    # A side profile with a grounded blade supplies a metric scale.
    z = lowest[scan['state'], scan['side'], 2]
    cal = (useful & extremes & (perspective[:, 0] < .36) & (perspective[:, 2] < .42)
           & (scan['steel_count'] >= 5) & (np.abs(z) < .009) & ((w > 0).sum(1) >= 4))
    if hand is not None:
        source_rows = set(zip(hand[0], hand[1]))
        repeated = np.array([(r, k) in source_rows for r, k in zip(scan['row'], scan['side'])])
        cal &= ~repeated
        w[repeated] = 0
    return dict(weight=w, image_quality=quality, conflict=conflict,
                impossible=impossible, useful=useful, calibrate=cal)


def material_records(scan, screened, mask, *, scale=1.):
    for i, j in np.argwhere((screened['weight'] > 0) & mask[:, None]):
        yield dict(frame=int(scan['frame'][i]), pts=int(scan['pts'][i]), shot=str(scan['shot'][i]),
                   foot='LR'[scan['side'][i]], material=str(scan['labels'][j]),
                   u=float(scan['raw'][i, j, 0]), v=float(scan['raw'][i, j, 1]),
                   weight=float(screened['weight'][i, j]*scale), source='appearance_match')



def measure_web_depth(scan, steel, frames, lowest, first_frame, *, gauge=.0038):
    """Estimate web depth from a transverse stack, marginalizing optical blur.

    Use the middle free span between posts. This is an effective silhouette
    reading with an assumed transverse gauge; the hollow is not observed.
    """
    from scipy.optimize import least_squares
    from scipy.special import ndtr

    r, k = scan["row"], scan["side"]
    tilt = scan["local_view"]
    M = scan["mm_to_sensor"]
    sub = np.arange(-29, 30, dtype=float)
    stations = np.arange(2, 5)
    if "web_fraction" in steel:
        # The dense mounted runner pass can have 19 stations per view.
        # Use the same span between the posts regardless of sampling density.
        frac = np.asarray(steel["web_fraction"])
        if frac.ndim != 1 or len(frac) != steel["weight"].shape[2]:
            raise ValueError("Incorrect steel station fractions")
        stations = np.flatnonzero((frac >= .30) & (frac <= .61))
        if len(stations) < 2:
            raise ValueError("Missing steel stations between posts")
    sel = np.flatnonzero((np.abs(lowest[scan["state"], k, 2]) < .009) &
                         (np.abs(tilt[:, 0]) < .35) & (np.abs(tilt[:, 2]) < .41) &
                         (scan["steel_count"] >= 5))
    prof = []
    for h in sel:
        feet = steel["uv"][r[h], k[h], stations]
        pts = feet[:, None]+sub[None, :, None]*M[h, 1]
        raw = frames[int(scan["frame"][h])-first_frame]
        values = cv2.remap(raw, pts.astype('f'), None, cv2.INTER_LINEAR).astype(float).mean(-1)
        ok = steel["weight"][r[h], k[h], stations] > .05
        prof.append(np.median(values[ok], axis=0) if ok.sum() >= 2 else np.zeros_like(sub))
    P = np.array(prof)
    sides = np.stack([P[:, 6:14].mean(1), P[:, -14:-6].mean(1)])
    contrast = sides.min(0) - P[:, 27:32].mean(1)
    Y = (sides.mean(0)[:, None]-P)/np.maximum(sides.mean(0)-P[:, 27:32].mean(1), 1)[:, None]
    credible = ((contrast > 21) & (Y[:, 10:13].mean(1) < .37) & (Y[:, -13:-10].mean(1) < .37))
    scale = np.linalg.norm(M[sel, 1], axis=1)

    def line(x):
        a, b, peak, delta, height, sigma = x
        return a+b*sub+peak*(ndtr((sub+.5*height-delta)/sigma)-ndtr((sub-.5*height-delta)/sigma))

    def fit_group(test):
        n = int(test.sum())
        if n < 8:
            return dict(n=n)
        y = np.median(Y[test], axis=0)
        res = least_squares(lambda x: (line(x)-y)[8:-8], [0., 0., 1., 0., 12., 3.8],
                            bounds=([-.4, -.019, .55, -4., 5., 1.], [.4, .019, 1.56, 4., 23., 10.]),
                            loss="soft_l1", f_scale=.1)
        v = tilt[sel[test]]
        correction = np.median(np.abs(v[:, 2])/np.maximum(abs(v[:, 1]), .3))*gauge*1000.
        return dict(n=n, projected_mm=float(res.x[-2]), gauge_contribution_mm=float(correction),
                    centerline_web_height_mm=float(res.x[-2]-correction),
                    blur_sigma_mm=float(res.x[-1]), profile_rmse=float(np.mean(res.fun**2)**.5))

    groups = dict(all=fit_group(credible), sharp=fit_group(credible & (scale >= .40)),
                  lower_sampling=fit_group(credible & (scale < .31)),
                  strong_contrast=fit_group(credible & (contrast >= 90)))
    return groups, dict(scan_index=sel, profile=P, sub_mm=sub, contrast=contrast,
                        valid=credible, scale_px_mm=scale)



def register_anatomical_mount(packet, g):
    """Estimate a six-axis mount per shaped ankle in the measured, shared last.

    The hidden ankle is not an image point. Fit the neutral plantar surface,
    toe/heel centres and ankle section to the cavity. Pitch follows the heel
    stack; the blade attitude cannot vary independently of this assembly.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from .body_prior import SMPLX_MODEL
    from .coupled_bundle_builder import build_whole_skate_from_rig
    from .exposure_body_fit import fit_boot_lining, attach_skate_mass

    rig = build_whole_skate_from_rig(packet['betas'], packet['rest'], g)
    with np.load(SMPLX_MODEL, allow_pickle=False) as src:
        shaped = src['v_template'] + src['shapedirs'][:, :, :10] @ packet['betas']
        owners = src['weights'].argmax(1)

    old_b = rig['shoe_mount_basis'].copy()
    old_a = rig['shoe_anchor_local_m'].copy()
    rings = rig['skate_upper_rings']
    p = filmed_parameters(g)
    dims = p.sole_length_m*1000., p.sole_width_m*1000.
    new_a, new_b, last, neutral, fits = [], [], [], [], []
    for f in (0, 1):
        foot = np.isin(owners, [7+f, 10+f])
        local = (shaped[foot]-packet['rest'][7+f]) @ old_b[f]*1000.
        plantar = local[local[:, 2] < -22.]
        low, high = np.percentile(plantar[:, 0], [.25, 99.75])
        rear = plantar[plantar[:, 0] < low+.27*(high-low)]
        front = plantar[plantar[:, 0] > low+.58*(high-low)]
        ankle = local[np.abs(local[:, 2]) < 16.]
        floor = (rig['skate_cavity_local_m'][f, :rings*6] @ old_b[f] + old_a[f]).reshape(rings, 6, 3)*1000
        def center(x):
            return np.mean(np.percentile(x, [2., 98.]))
        def delta(x):
            return Rotation.from_rotvec(x[3:]*.01).as_matrix()
        def loss(x):
            xp = plantar @ delta(x) + x[:3]
            xl, xh = np.percentile(xp[:, 0], [.25, 99.75])
            res = [(xl-4.)/2.5, (xh-dims[0]+4.)/2.5]
            for band in (rear, front):
                xx, yy, zz = (band @ delta(x) + x[:3]).T
                under = np.interp(xx, floor[:, 0, 0], floor[:, 0, 2])
                res += [center(yy)/2.6, (np.percentile(zz-under, 2)-1.2)/1.55]
            collar = ankle @ delta(x) + x[:3]
            return np.r_[res, center(collar[:, 1])/5., (center(collar[:, 0])-.255*dims[0])/10.,
                         x[3]/6., (x[4]+10.)/8., x[5]/5.,
                         np.percentile(np.minimum(xp[:, 2]-np.interp(xp[:, 0], floor[:, 0, 0],
                                                                      floor[:, 0, 2]), 0.), 1)/3.]
        start = np.r_[old_a[f]*1000., 0., -10., 0.]
        res = least_squares(loss, start, bounds=([30.,-38.,85.,-14.,-32.,-16.],
                                                 [95.,38.,170.,14.,6.,16.]), x_scale='jac', max_nfev=90)
        new_b.append(old_b[f] @ delta(res.x))
        new_a.append(res.x[:3]*.001)
        fits.append(res.fun)
        last.append(res.x)
        neutral.append([low, high, center(rear[:, 1]), center(front[:, 1])])
    new_b, new_a = np.array(new_b), np.array(new_a)
    for key in ('skate_mesh_local_m', 'skate_edge_local_m', 'mount_local_m', 'boot_shell_local_m',
                'skate_cavity_local_m', 'blade_pts_local_m'):
        v = rig[key]
        # All six material nodes, both edges, cavities and collision geometry
        # use one and the same SE(3) binding. No rotation of a runner alone.
        shoe = v.reshape(2, -1, 3) @ old_b + old_a[:, None]
        rig[key] = ((shoe-new_a[:, None]) @ new_b.transpose(0, 2, 1)).reshape(v.shape).astype(v.dtype)
    rig.update(shoe_mount_basis=new_b, shoe_anchor_local_m=new_a,
               mount_anatomy_mm=np.asarray(neutral), mount_residual=np.asarray(fits),
               mount_fit_mm_crad=np.asarray(last), assembly_registration_json=np.array(json.dumps(g, sort_keys=True)))
    return attach_skate_mass(fit_boot_lining(dict(packet, **rig)))


def reseat_filmed_boot(track, packet, new):
    """Reseat the same motion on a new registered pair, preserving the old contact depth seed."""
    from .programme_anatomical_boot import reseat
    from .exposure_body_fit import minima
    from scipy.spatial import ConvexHull

    motion = ProgrammeMotion.from_exposures(track, packet)
    state = motion(motion.times)
    J, R = state['joints'], state['rotations']
    A = R[:, 7:9] @ packet['shoe_mount_basis']
    center = J[:, 7:9] + (A @ (np.array([.5*packet['skate_dimensions_m'][0], 0, 0]) -
                                  packet['shoe_anchor_local_m'])[..., None])[..., 0]
    new_R = A @ new['shoe_mount_basis'].transpose(0, 2, 1)
    new_offset = new['shoe_anchor_local_m'] - [.5*new['skate_dimensions_m'][0], 0., 0.]
    targets = center + (A @ new_offset[..., None])[..., 0]
    old_clearance = minima(packet, state)[0][:, :, 2]
    for f in (0, 1):
        mesh = new['skate_mesh_local_m'][f]
        m = mesh[ConvexHull(mesh).vertices]
        zmin = targets[:, f, 2] + (new_R[:, f, 2] @ m.T).min(1)
        contact = np.clip((.06-old_clearance[:, f])/.04, 0., 1.)
        targets[:, f, 2] += contact*(old_clearance[:, f]-zmin)
    local = quat_matrices(packet['local_quaternion'])
    root, local = reseat(packet['pelvis_world_m'], local, new, targets, new_R)
    result = {k: v for k, v in new.items() if not k.startswith('stance_ik_curve_') and
              k not in ('pelvis_velocity_offset_m_s', 'clearance_shift_m', 'support_reach_shift_m',
                        'material_trust', 'stance_registration', 'leg_update_fraction', 'clearance_pending_states')}
    result.update(local_quaternion=make_quat(local), pelvis_world_m=root,
                  reseat_root_m=root-packet['pelvis_world_m'])
    return result



def projected_material_rows(track, packet, records, g):
    """Rigid points and sensor uncertainty of physically named landmarks for joint fitting."""
    p = filmed_parameters(g)
    rise = packet['skate_dimensions_m'][2]
    row, side, marks = read_filmed_material(track, records)
    i, j = np.where(marks[..., 2] > 0)
    # End-on transverse spans constrain width, not the absolute centre of a hidden toe.
    sel = j < PROFILE_NAMES.index('fore_min')
    i, j = i[sel], j[sel]
    xyz = filmed_material(p, rise)[j]
    R, center = packet['shoe_mount_basis'][side[i]], packet['shoe_anchor_local_m'][side[i]]
    local = ((xyz-center)[:, None] @ R.transpose(0, 2, 1))[:, 0]
    uv = marks[i, j, :2]
    w = np.repeat(marks[i, j, 2:3], 2, axis=1)*track.weight[row[i], None]
    std = np.array([[1.9, 2.2], [2., 2.5], [2., 2.5], [2.1, 2.5], [3.5, 4.],
                    [4., 4.], [2.6, 4.5], [2.6, 3.], [2.8, 2.8], [3., 3.], [5., 5.]])
    return row[i], side[i], local, uv, w, std[j]


def stationary_edge_sweep(track, frames, source_pts, endpoints, first_frame, *, rows=36):
    """Effective horizontal exposure from a fixed high-contrast vertical edge.

    Track the material across a full pan, including stops and reversals. Fit
    the 10--90 edge width against the native optical velocity. Intercepts
    absorb optical blur and monitor/letter edge softness. The result is a
    photographic spread estimate, not a correction to the motion clock.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from rinkspace.rink_optics import project_optical,plane_rays
    from .exposure_body_fit import primary
    axis = track.motion_axis()
    ref, = track.rows_at(source_pts)
    use = primary(track)
    use = use[track.shot[use]==track.shot[ref]]
    t = axis.seconds[axis.row_to_state[use]]
    x = np.linspace(*np.asarray(endpoints,dtype=float),rows)
    a = track.c[ref]
    # Only the viewing direction is required for an in-place pan. Residual
    # parallax is removed by measuring each transition again in the source.
    aligned = a.copy()
    aligned[:6] = 0.
    xy = plane_rays(aligned,x,z=1.)
    ray = np.c_[xy,np.ones(rows)]@Rotation.from_rotvec(a[3:6]).as_matrix()
    world = ray/np.linalg.norm(ray,axis=1,keepdims=True)*32.+a[:3]
    uv = np.stack([project_optical(q,world) for q in track.c[use]])
    speed = np.gradient(uv[:,:,0],t,axis=0,edge_order=2)
    data = []
    for i,r in enumerate(use):
        h,w = frames[0].shape[:2]
        if not np.all(np.isfinite(uv[i])):
            continue
        u,v = np.rint(uv[i]).astype(int).T
        valid = (u>37)&(u<w-37)&(v>1)&(v<h-1)
        if valid.sum()<rows//2:
            continue
        frame = frames[int(track.frame[r]-first_frame)]
        sample = frame[v[valid,None],u[valid,None]+np.arange(-35,36)]
        luma = sample @ [.114,.587,.299]
        left = np.median(luma[:,:9],axis=1)
        right = np.median(luma[:,-9:],axis=1)
        steep = right-left
        profile = (luma-left[:,None])/np.where(abs(steep)<1.,1.,steep)[:,None]
        good = ((abs(steep)>85)&(profile[:,:8].std(1)<.052)&(profile[:,-8:].std(1)<.052)
                &(profile[:,1:].min(1)>-.15)&(profile[:,:-1].max(1)<1.15))
        def crossing(a):
            low,hi = profile[:,:-1],profile[:,1:]
            where = (low<a)&(hi>=a)
            ix = np.argmax(where,axis=1)
            j = np.arange(len(ix))
            return ix+(a-low[j,ix])/(hi[j,ix]-low[j,ix]).clip(.001),where.sum(1)
        centre,d = crossing(.50)
        first,e = crossing(.10)
        last,f = crossing(.90)
        good &= (d==1)&(e==1)&(f==1)&(abs(centre-35)<17)&(last>first+1.5)
        if good.sum()>=max(4,rows//5):
            spread = (last-first)[good]
            data.append([int(track.frame[r]),int(track.pts[r]),int(good.sum()),
                         np.median(speed[i,valid][good]),np.median(spread),
                         np.median(np.abs(spread-np.median(spread)))])
    data = np.asarray(data)
    if len(data)<8 or np.ptp(abs(data[:,3]))<350.:
        raise ValueError('Insufficient stationary edge and pan speed range')
    def solve(mask):
        x,y = data[mask,3:5].T
        def residual(b):
            return np.hypot(b[0],.0008*x*b[1])-y
        z=least_squares(residual,[4.,8.],loss='soft_l1',f_scale=.45,bounds=([0.,0.],[30.,50.]))
        return [*z.x,float(np.median(abs(z.fun)))]
    return data,solve(slice(None))


def rim_schur(fixed, local, group, delta, scale, weight, *, iters=7,
              prior=None, mean=None, radius=2.5):
    """Robust shared shape update with independent nuisance motion per view.

    The local columns include their one-sigma scales. Each little pose block
    is eliminated before updating the common physical parameters. Every
    input row has a positive robust weight for finite offsets.
    """
    shared = fixed.shape[1]
    m = local.shape[1]
    if len(delta)==0 or m==0 or np.min(scale)<=0 or np.min(weight)<0:
        raise ValueError('Invalid normal offsets')
    _, key = np.unique(group,return_inverse=True)
    ix = np.argsort(key,kind='stable')
    begin = np.flatnonzero(np.r_[True,np.diff(key[ix])!=0])
    group = key[ix]
    X = np.column_stack([fixed,local,delta])[ix].astype(float)
    y = np.asarray(delta)[ix]
    s = np.broadcast_to(scale,y.shape)[ix]
    w = np.broadcast_to(weight,y.shape)[ix]/s**2
    H0 = np.eye(shared) if prior is None else np.asarray(prior)
    h0 = np.zeros(shared) if mean is None else H0 @ mean
    design = np.zeros(shared)
    changes = np.zeros((len(begin),m))
    err = y
    # Each view is kept as a contiguous group. Limit scratch storage for
    # long sequences by streaming the repeated normal-equation products.
    for _ in range(iters):
        wr = w/np.sqrt(1+(err/(radius*s))**2)
        H,h = H0.copy(),h0.copy()
        blocks = []
        chunk = max(1,1200000//(m+shared)**2)
        for start in range(0,len(begin),chunk):
            end = min(start+chunk,len(begin))
            b = begin[start]
            e = begin[end] if end<len(begin) else len(X)
            z = X[b:e]
            if m+shared>14:
                # Let BLAS do the rank-k updates without expanding n x m x m.
                bounds = np.r_[begin[start:end],e]
                A = np.stack([X[l:r].T @ (wr[l:r,None]*X[l:r])
                              for l,r in zip(bounds,bounds[1:])])
            else:
                A = np.add.reduceat(z[:,:,None]*(wr[b:e,None]*z)[:,None,:],
                                     begin[start:end]-b,axis=0)
            a = np.r_[0:shared,-1]
            P = A[:,shared:-1,shared:-1]+np.eye(m)
            Q = A[:,shared:-1][:,:,a]
            T = np.linalg.solve(P,Q)
            C = A[:,a][:,:,a]-Q.transpose(0,2,1) @ T
            update = C.sum(0)
            H += update[:shared,:shared]
            h += update[:shared,-1]
            blocks.append(T)
        design = np.linalg.solve(H,h)
        changes = np.vstack(blocks) @ np.r_[-design,1.]
        err = y-X[:,:shared]@design-np.einsum('ni,ni->n',X[:,shared:-1],changes[group])
    return design,changes,err[np.argsort(ix)],H


def projection_normal_jacobian(camera, point, normal):
    """Directional derivative of the full q16 projection, in px/m."""
    deriv = []
    eps = 1.e-5
    for k in range(0,len(point),50000):
        ix = slice(k,k+50000)
        shift = point[ix,None]+np.vstack([np.eye(3),-np.eye(3)])*eps
        uv = optical_batch(camera[ix],shift)
        deriv.append(np.einsum('nij,nj->ni',uv[:,:3]-uv[:,3:],normal[ix])/(2.*eps))
    return np.vstack(deriv)


def filmed_cuff_rims(track, packet, data, *, quality=.25):
    """Profile the leather independently of steel and sole dimensions.

    All samples are native image profiles. Use the fixed outsole, posts
    and steel to register each observation, including those with an
    uncertain upper due to the fabric, hand occlusion or the leg itself.
    """
    from .programme_skate_assembly import unmounted_geometry
    motion = ProgrammeMotion.from_exposures(track,packet)
    for k in ('camera_sha256','source_sha256','assembly_sha256'):
        if str(packet[k])!=str(data[k]):
            raise ValueError('Unexpected physical profile binding')
    g = json.loads(str(packet['assembly_registration_json']))
    base = filmed_parameters(g)
    initial = np.array([g['upper_rise_mm'],g.get('cuff_front_mm',0.)-g.get('cuff_rear_mm',0.),
                        g.get('cuff_width_mm',0.)])
    units = np.array([12.,7.,8.])
    def shape(u):
        rise,shift,width = u*.001
        return unmounted_geometry(base,rise,(shift,1.+width/base.sole_width_m))[6]
    geom = shape(initial)
    mounted = packet['skate_mesh_local_m'] @ packet['shoe_mount_basis']+packet['shoe_anchor_local_m'][:,None]
    np.testing.assert_allclose(mounted,np.stack([geom,geom]),rtol=0.,atol=2.e-6)
    # Vertex IDs in the visibility raster are concatenated body, L, R.
    # The most distal vertex need not actually form a rim.
    from .body_prior import SMPLX_MODEL
    with np.load(SMPLX_MODEL) as model:
        n = len(model['v_template'])
    derivatives = np.stack([(shape(initial+d*.3)-shape(initial-d*.3))/.6
                            for d in np.eye(len(initial))*units],axis=2)
    sel = np.flatnonzero(np.isin(data['joint'],[7,8])&(data['quality']>quality))
    row = data['row'][sel]
    for key in ('frame','pts','shot'):
        np.testing.assert_array_equal(getattr(track,key)[row],data[key][sel])
    i = motion.motion_axis.row_to_state[row]
    np.testing.assert_array_equal(motion.motion_axis.time_ns[i],data['motion_ns'][sel])
    k = data['joint'][sel]-7
    fraction = data['fraction'][sel,None].astype(float)
    v0,v1 = [data[v][sel]-n-len(geom)*k for v in ('v0','v1')]
    if min(v0.min(),v1.min())<0 or max(v0.max(),v1.max())>=len(geom):
        raise ValueError('Mixing a body edge into a boot rim')
    xyz = geom[v0]+fraction*(geom[v1]-geom[v0])
    dxyz = derivatives[v0]+fraction[:,:,None]*(derivatives[v1]-derivatives[v0])
    state = motion(motion.times)
    rot = state['rotations'][i,7+k] @ packet['shoe_mount_basis'][k]
    world = state['joints'][i,7+k]+(rot @ (xyz-packet['shoe_anchor_local_m'][k])[:,:,None])[:,:,0]
    cam = track.c[row]
    n = data['normal'][sel]
    du = projection_normal_jacobian(cam,world,n)
    sj = np.einsum('ni,nij->nj',du,rot)
    gain = np.einsum('ni,nij->nj',sj,dxyz)
    pivot = xyz-np.array([.112,0.,.042])
    local = np.column_stack([sj*[.005,.007,.004], np.cross(pivot,sj)*[.07,.036,.053]])
    q = data['quality'][sel]**2*np.minimum(data['length_px'][sel]/2.,1.)
    q *= track.weight[row]
    upper = data['material_name'][data['material'][sel]]=='upper'
    sigma = np.where(upper,2.5,1.95)
    target = data['offset_px'][sel]
    groups = 2*row+k
    out = dict(origin_mm=initial.tolist(),variables=['rise','cuff_front_minus_rear','cuff_width'],
               n=int(len(row)),upper_n=int(upper.sum()),states=int(len(np.unique(i))))
    def adjust(label,weights,free=1.):
        step,change,e,h = rim_schur(gain,local*free,groups,target,sigma,q*weights)
        work = (weights>0)&upper
        out[label] = dict(result_mm=(initial+units*step).tolist(),n=int(work.sum()),
                          upper_px=np.percentile(abs(target[work]),[50,95]).tolist(),
                          delta_px=np.percentile(abs((target-gain@step)[work]),[50,95]).tolist(),
                          profiled_px=np.percentile(abs(e[work]),[50,95]).tolist())
    adjust('all',np.ones_like(q))
    adjust('fixed_pose',np.ones_like(q),0.)
    for side in (0,1):
        adjust('more_'+'LR'[side],np.where(k==side,1.,.15))
    adjust('long_lens',np.clip((cam[:,6]/np.linalg.norm(cam[:,:3]-world,axis=1)-120.)/170.,.1,1.))
    adjust('strong_profiles',np.clip((q-.15)/.33,.05,1.))
    return out


def landmark_offset_mm(options, record):
    """Mode-dependent photo feature offsets. Nominal solid geometry is immutable."""
    key = record['point']
    group = options.get('by_group', {}).get(record['group'], {})
    return group.get(key, options.get('close_read_mm', {}).get(key, [0., 0., 0.]))


def hardware_marks(track, packet, records, options):
    """Register direct points and unknown stations along the finite blade web.

    Two marks on the same chord can have different closest arc parameters.
    Their frame, sensor time and optical row stay fixed throughout refinement.
    """
    import json
    rows = {(int(f), int(p), str(s)): i for i, (f, p, s) in
            enumerate(zip(track.frame, track.pts, track.shot))}
    if len(rows) != len(track.frame) or len(records) != options.get('count', len(records)):
        raise ValueError('Ambiguous camera rows or incomplete hardware review')
    par = filmed_parameters(json.loads(str(packet['assembly_registration_json'])))
    points = filmed_material(par, packet['skate_dimensions_m'][2])
    points[6] += np.asarray(options['toe_patch_mm'])*.001
    rail = web_samples(par, np.linspace(0., 1., 21))
    ids = {'U': 0, 'P': 1, 'F': 2, 'B': 3, 'H': 4, 'T': 6}
    out = []
    for rec in records:
        i = rows[int(rec['frame']), int(rec['pts']), rec['shot']]
        if track.exposure_frame[i] != int(rec['exposure_frame']):
            raise ValueError('Hardware source exposure mismatch')
        key = rec['landmark']
        line = key in ('M', 'N')
        side = 'LR'.index(rec['side'])
        if len(rec['side']) != 1:
            raise ValueError('Hardware requires a single anatomical side')
        p = rail if line else np.broadcast_to(points[ids[key]], rail.shape)
        x = (p-packet['shoe_anchor_local_m'][side]) @ packet['shoe_mount_basis'][side].T
        out.append((i, side, line, x, [float(rec['u']), float(rec['v'])], float(rec['sigma_px'])))
    data = dict(zip(('row','foot','line','xyz','uv','sigma'), map(np.asarray, zip(*out))))
    if (not np.isfinite(data['uv']).all() or not np.isfinite(data['sigma']).all()
            or np.any(data['sigma'] <= 0)):
        raise ValueError('Invalid hardware measurement')
    return data


def nearest_web_projection(pred, uv):
    """Project a pixel onto the closest segment, including both finite end caps."""
    a = pred[:, :-1]
    v = pred[:, 1:] - a
    t = ((uv[:, None]-a)*v).sum(2) / np.maximum((v*v).sum(2), 1.e-12)
    xy = a + v*np.clip(t, 0., 1.)[..., None]
    i = np.argmin(((xy-uv[:, None])**2).sum(2), axis=1)
    return xy[np.arange(len(i)), i]


def check_filmed_projection(track, packet, score, cfg, marks, hardware, web=None):
    """Return source-row residuals separately for points and finite runner curves.

    Vary the rigid model between calls but retain the identical pixel evidence.
    An older nominal rig must supply its actual assembly_registration_json.
    All pixels refer to the uncropped source raster. A reviewed web is a
    directional profile measurement, not a second 2-D point correspondence.
    """
    import json
    for raw,key in [('frame','layer_frame'),('pts','layer_pts'),('shot','layer_shot')]:
        np.testing.assert_array_equal(getattr(track,raw),score[key])
    np.testing.assert_array_equal(track.motion_axis().time_ns,score['motion_ns'])
    rows = {(int(f), int(p), str(s)): i for i,(f,p,s) in
            enumerate(zip(track.frame,track.pts,track.shot))}
    if len(rows)!=len(track.frame) or len(marks)!=cfg['material_reads']['count']:
        raise ValueError('Ambiguous source layer or incomplete material rows')
    shape = filmed_parameters(json.loads(str(packet['assembly_registration_json'])))
    cap = filmed_material(shape,packet['skate_dimensions_m'][2])
    state = score['layer_state']
    np.testing.assert_array_equal(track.motion_axis().row_to_state,state)
    def pixels(row,side,x):
        i = state[row]
        Q = score['shoe_R'][i,side].transpose(0,2,1)
        P = score['shoe_t'][i,side,None,:]
        return optical_batch(track.c[row],P+x@Q)
    def result(r,k,uv,xy,sig,line):
        e = xy-uv
        if (not np.isfinite(e).all() or np.any(sig<=0.) or
                not np.isfinite(sig).all()):
            raise ValueError('Invalid projection or reading')
        return dict(row=r,foot=k,uv=uv,pred=xy,sigma=sig,
                    finite_curve=line,difference=e,error=np.linalg.norm(e,axis=-1))
    series = []
    for v in marks:
        r = rows[int(v['frame']),int(v['pts']),v['shot']]
        if track.exposure_frame[r]!=int(v['exposure_frame']):
            raise ValueError('Material exposure mismatch')
        x = cap[PROFILE_NAMES.index(v['point'])]+np.asarray(
            landmark_offset_mm(cfg['visual_landmarks'],v))*.001
        series.append((r,'LR'.index(v['side']),x,[float(v['u']),float(v['v'])],
                       float(v['sigma_px'])))
    r,k,x,uv,sig = map(np.asarray,zip(*series))
    first = result(r,k,uv,pixels(r,k,x[:,None])[:,0],sig,np.zeros(len(r),bool))
    hw = hardware_marks(track,packet,hardware,cfg['hardware_review'])
    r,k = hw['row'],hw['foot']
    i = state[r]
    xyz = (score['joint'][i,k+7,None,:]+
           hw['xyz']@score['rotation'][i,k+7].transpose(0,2,1))
    xy = nearest_web_projection(optical_batch(track.c[r],xyz),hw['uv'])
    second = result(r,k,hw['uv'],xy,hw['sigma'],hw['line'])
    out = dict(material=first,hardware=second)
    if web is not None:
        r,k = web['row'],web['foot']
        for key in ('frame','pts','shot'):
            np.testing.assert_array_equal(getattr(track,key)[r],web[key])
        np.testing.assert_array_equal(score['motion_ns'][state[r]],web['motion_ns'])
        x = web_samples(shape,web['frac'])
        xy = pixels(r,k,x)
        e = ((xy-web['uv'])*web['normal']).sum(-1)
        out['profiles'] = dict(row=r,foot=k,signed=e,weight=web['accepted_weight'])
    return out


def shank_station(packet, height_mm=30.):
    """Neutral cross-section centre, in the axes of each lower leg.

    The regressed ankle pivot can be medial to the visible shaft. This
    station is an image landmark only. It does not alter the physical seat.
    """
    from .body_prior import SMPLX_MODEL
    with np.load(SMPLX_MODEL,allow_pickle=False) as sm:
        skin = sm['v_template']+sm['shapedirs'][:,:,:10]@packet['betas']
        owner = sm['weights'].argmax(1)
        faces = sm['f']
    edges = np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),1),axis=0)
    offsets = []
    for h in range(2):
        p = (skin-packet['rest'][7+h])*1000.
        q = edges[np.isin(owner[edges],[4+h,7+h]).all(1)]
        a,b = p[q[:,0]],p[q[:,1]]
        ids = (a[:,1]>height_mm)!=(b[:,1]>height_mm)
        if ids.sum()<6:
            raise ValueError('Missing closed lower leg section')
        t = ((height_mm-a[ids,1])/(b[ids,1]-a[ids,1]))[:,None]
        cut = a[ids]+t*(b[ids]-a[ids])
        offsets.append((cut.min(0)+cut.max(0))*.5)
    return np.asarray(offsets)


def locate_ankle_measurements(track, packet, score):
    """Estimate where ankle detections fall relative to the anatomical pivot.

    Bilaterally shared elevation, anterior shift and outward shift with
    slight priors on the two skin-section centres. Sensor evidence stays
    in the original pixel arrays. No per-camera or per-frame correction.
    """
    from scipy.optimize import least_squares
    axis = track.motion_axis()
    np.testing.assert_array_equal(score['motion_ns'],axis.time_ns)
    np.testing.assert_array_equal(score['layer_pts'],track.pts)
    np.testing.assert_array_equal(score['layer_frame'],track.frame)
    np.testing.assert_array_equal(score['layer_shot'],track.shot)
    confidence = score['obs'][:,:,2]
    slots = score['key_association']
    ok = np.isin(slots,[15,16]) & np.isfinite(score['obs']).all(-1) & (confidence>0)
    r,col = np.where(ok)
    h = slots[r,col]-15
    if len(np.unique(h))<2:
        raise ValueError('Missing bilateral lower-leg views')
    i = axis.row_to_state[r]
    q = track.c[r]
    pos = score['joint'][i,h+7]
    rot = score['rotation'][i,h+4]
    target = score['obs'][r,col,:2]
    scale = q[:,6] / np.maximum(.01,np.linalg.norm(pos-q[:,:3],axis=1))
    w = confidence[r,col]*np.sqrt(track.weight[r])
    neutral = shank_station(packet)
    mirror = np.asarray([[1.,1.,1.],[-1.,1.,1.]])
    def predict(offset):
        p = pos+(rot@(offset[h,:,None]*.001))[...,0]
        return optical_batch(q,p[:,None])[:,0]
    def cost(x):
        dx = predict(neutral+x*mirror)-target
        steady = np.sqrt(3.**2+(.014*scale)**2)
        return np.r_[(dx*(w/steady)[:,None]).ravel(),x/[4.,7.,6.]]
    fit = least_squares(cost,np.zeros(3),bounds=([-8.,-20.,-12.],[8.,20.,12.]),
                        loss='soft_l1',f_scale=.9)
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError('Failed to locate lower-leg measurement')
    station = neutral+fit.x*mirror
    return dict(row=r,slot=col,foot=h,target=target,weight=w,neutral_mm=neutral,
                shift_mm=fit.x,station_mm=station,pivot_uv=predict(np.zeros_like(neutral)),
                neutral_uv=predict(neutral),station_uv=predict(station))
