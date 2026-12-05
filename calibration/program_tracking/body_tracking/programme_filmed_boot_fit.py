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
