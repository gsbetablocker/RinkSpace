"""Remove unsupported world-space impulses while retaining native blade observations."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk


def fit(reg,out,path,evidence,events,version,*,iterations=330,retain_visible_rail=False,
        source_foot_files=(),pivot_file=None,native_steps=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(v):return torch.as_tensor(v,dtype=torch.float32,device='cuda')
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);f=fn.packet;times=fn.times;n=len(times)
    p=f['pelvis_world_m'];mat=quat_matrices(f['local_quaternion']);rest=f['rest'];parents=f['parents'][:22];mount=f['mount_local_m']
    native,gr,sk,com=evaluate_fk(p,mat,f,mount);tips=[27,30,33,36,39,42,45,48,51,54];wrists=np.repeat([20,21],5)
    world=np.concatenate((native[:,:22],sk.reshape(n,12,3),native[:,tips]),1)
    relative=world-p[:,None];scale=cam.info['metres_per_scene_unit']
    uv0=[];source=[];rois=[]
    for shot in shots:
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:uv0.append(np.concatenate((z['joint55_uv'][:,:22],z['skate6_uv'].reshape(-1,12,2),z['joint55_uv'][:,tips]),1))
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:source.append(np.nan_to_num(z['whole']))
        with np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as z:rois.append(z['roi'][:,2])
    uv0=np.concatenate(uv0);raw=np.concatenate(source);size=np.concatenate(rois);uv=T(uv0)
    visible=((uv0>[2,2])&(uv0<[1917,1077])).all(2);inside=T(visible.astype(float))
    toe=T(mount);tips_local=T(np.einsum('ntji,ntj->nti',gr[:,wrists],native[:,tips]-native[:,wrists]))
    _,jac=cam.with_jacobian(world/scale,np.arange(n));J=T(jac/scale);time_row=T(cam.readout_times(np.arange(n))[:,None]*np.clip(uv0[:,:,1]/1079-.5,-.5,.5))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:ph=dict(z)
    event=json.loads(events.read_text(encoding='utf8'));rate=np.zeros(n-1)
    air=[]
    for motion in event['rotations']:
        a,b=motion['range'];i=np.flatnonzero((times>=a)&(times<=b)&np.isfinite(ph['phase']))
        if len(i)<3:continue
        ids=np.arange(max(0,i[0]-5),min(n-1,i[-1]+5))
        rate[ids]=np.interp(ids+.5,i,np.gradient(np.unwrap(ph['phase'][i])))*np.clip(np.minimum(ids-i[0]+5,i[-1]+5-ids)/5,0,1)
    for e in event['flights']:air.extend(np.flatnonzero((times>=e['takeoff'][1])&(times<=e['landing'][0])))
    yaw=np.r_[0,np.cumsum(rate)];remove=Rotation.from_rotvec(np.c_[0*yaw,0*yaw,-yaw]).as_matrix()
    rot=T(remove);matrix=T(mat[:,:22]);old=T(relative)
    idx=[4,5,7,8,15,16,17,18,19,20,21,*range(22,44)]
    local_ref=np.einsum('nij,nkj->nki',remove,relative[:,idx])
    old_acc=np.diff(local_ref,n=2,axis=0)
    trend=T(gaussian_filter1d(old_acc,3.0,axis=0,mode='nearest'))
    root_acc=np.diff(p,n=2,axis=0);root_trend=T(gaussian_filter1d(root_acc,3.0,axis=0,mode='nearest'))
    # Acceleration changes measured in the skater's turning frame. A sustained
    # fast spin has low cost even when its world-frame centripetal term is large.
    ang_sigma=T(np.array([.042]*22));weights=T(np.array([1.2]*4+[.6]*7+[1.35]*12+[.65]*10))
    railfile=out/'subject_review/named_steel_flow.npz'
    with np.load(railfile) as z:
        line=T(z['curve']);sure=T(z['quality']);np.testing.assert_array_equal(pts,z['pts'])
    with np.load(evidence.with_suffix('')/'source_motion.npz') as z:
        mapids=np.r_[z['joint_ids'],np.arange(22,34)];dis=T(z['motion']);quality=z['weight'].copy()
    initial_uv=[]
    for shot in shots:
        with np.load(evidence.with_suffix('')/(shot+'.npz')) as z:initial_uv.append(np.concatenate((z['joint55_uv'][:,:22],z['skate6_uv'].reshape(-1,12,2)),1))
    quality*=np.exp(-.5*(np.linalg.norm(uv0[:,mapids]-np.concatenate(initial_uv)[:,mapids],axis=2)/(9+size[:,None]*.012))**2)
    flow_w=T(quality)
    with np.load(evidence.with_suffix('')/'support_templates.npz') as z:support=T(z['uv']);sw=T(z['quality'])
    if retain_visible_rail:
        # A source-aligned rail has strong information across its length even
        # when the toe/heel endpoint is poorly resolved along its tangent.
        steel0=uv[:,22:34].reshape(n,2,6,2)[:,:,3:]
        direction=steel0[:,:,2]-steel0[:,:,0]
        extension=direction.norm(dim=-1)
        tangent=direction/extension.clamp_min(.2)[:,:,None]
        normal=torch.stack((-tangent[:,:,1],tangent[:,:,0]),dim=-1)
        rail_visible=inside[:,22:34].reshape(n,2,6)[:,:,3:].amin(2)
        resolved=(extension/18.).clamp(max=1)*rail_visible
    if source_foot_files:
        # Texture tracks seeded on an identified free boot survive the rapid
        # reversal of projected direction at each side-on view of a camel.
        # A generic track on the ice or the other foot can also be stationary.
        with np.load(out/'subject_review/spin_point_tracks.npz') as z:
            if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong spin film')
            np.testing.assert_array_equal(z['pts'],pts)
            shoe_xy=z['uv'].copy();shoe_weight=z['quality'].copy()**2
        for source_file in (events,*source_foot_files):
            record=json.loads(source_file.read_text(encoding='utf8'))
            if record['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong boot mark source')
            marks=record.get('rows',[])+record.get('free_boot_pixels',{}).get('rows',[])
            data=[(r['pts'],int(r['foot']=='right'),r['boot_centre_uv']) for r in marks if r.get('role')!='check']
            for e in record.get('actions',[]):
                for row in e['rows']:
                    if row.get('role')=='check':continue
                    data.extend((row['pts'],f,row['uv'][k]) for f,k in enumerate(('left_boot','right_boot')) if k in row['uv'])
            for stamp,foot,xy in data:
                i=np.searchsorted(pts,stamp)
                if pts[i]!=stamp:raise ValueError('Missing original boot exposure')
                shoe_xy[i,foot]=xy;shoe_weight[i,foot]=4.
        identified=T(shoe_xy);shoe_weight=T(shoe_weight)
        from .programme_source_motion import support_identity
        from .programme_visible_rocker import support_episodes
        episodes=support_episodes(json.loads(pivot_file.read_text(encoding='utf8')),event)
        tracked=support_identity(raw.copy(),pts,size,episodes)
        toe_read=np.stack((tracked[:,17:19].mean(1),tracked[:,20:22].mean(1)),1)
        heel=tracked[:,[19,22]];observed=np.stack((toe_read[:,:,:2],heel[:,:,:2]),2)
        confidence=np.clip((np.minimum(toe_read[:,:,2],heel[:,:,2])-2.8)/1.7,0,1)
        separated=np.linalg.norm(observed[:,0].mean(1)-observed[:,1].mean(1),axis=1)
        confidence*=np.clip((separated/(size*.075+4)-.5),0,1)[:,None]
        oldtips=uv0[:,22:34].reshape(n,2,6,2)[:,:,1:3]
        distance=np.linalg.norm(observed.mean(2)-oldtips.mean(2),axis=2)
        confidence*=np.exp(-.5*(distance/(15+size[:,None]*.09))**2)
        inframe=((observed>[2,2])&(observed<[1917,1077])).all((2,3))
        tip_conf=T(confidence*inframe);tip_uv=T(observed)
    if native_steps:
        ids_step=[4,5,18,19,20,21,7,8,23,24,29,30]
        with np.load(evidence.with_suffix('')/'landmark_step_fit.npz') as z:
            np.testing.assert_array_equal(z['pts'],pts)
            if int(z['span'])!=1 or str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong native step')
            step=z['motion'];original_centres=z['uv'];credible=z['weight'].copy()
        distance=np.linalg.norm(original_centres-uv0[:,ids_step],axis=2)
        credible*=np.exp(-.5*(distance/(7+size[:,None]*.050))**2)
        physical=uv0[:,[23,29]]
        for side in (0,1):
            channel=slice(8+2*side,10+2*side)
            centre=original_centres[:,channel].mean(1)
            other=np.linalg.norm(physical[:,1-side]-centre,axis=1);same=np.linalg.norm(physical[:,side]-centre,axis=1)
            credible[:,channel]*=np.clip((other-same+22)/24,.0,1.)[:,None]
        step_weight=T(credible);step_target=T(step)
        slow_weight=T(credible*np.exp(-.5*(np.linalg.norm(step,axis=2)/2.2)**2))
        preserved=T(np.isfinite(ph['phase']).astype(float))
    measured=raw[:,[7,8,9,10],:2].copy();confidence=np.clip((raw[:,[7,8,9,10],2]-2.)/2.5,0,1)
    for s in (0,1):
        extra=raw[:,91+21*s,:2];diff=np.linalg.norm(extra-measured[:,2+s],axis=1)
        confidence[:,2+s]*=np.exp(-.5*(diff/(4+size*.02))**2)*np.clip((raw[:,91+21*s,2]-1.8)/2,0,1)
        measured[:,2+s]=.72*measured[:,2+s]+.28*extra
    confidence*=((measured>[2,2])&(measured<[1917,1077])).all(2)
    confidence*=np.exp(-.5*(np.linalg.norm(measured-uv0[:,18:22],axis=2)/(size[:,None]*.05+15))**2)
    raw_w=T(confidence);raw_target=T(measured);sigma=T([4.2]*22+[2.2]*12+[4.6]*10)
    levels=[[0]]
    while levels[-1]:levels.append([k for k in range(1,22) if parents[k] in levels[-1]])
    layers=[(ch,[pr.index(parents[k]) for k in ch],T(rest[ch]-rest[parents[ch]])) for pr,ch in zip(levels,levels[1:]) if ch]
    order=np.argsort(np.concatenate(levels[:-1]));mask=np.ones((22,3));mask[[4,5],1:]=0;mask[[10,11]]=0;mask=T(mask)
    angle0=T(np.arctan2(mat[:,[4,5],2,1],mat[:,[4,5],1,1]))
    root=T(p);dp=torch.nn.Parameter(T(np.zeros((n,3))));delta=torch.nn.Parameter(T(np.zeros((n,22,3))))
    opt=torch.optim.Adam([{'params':[dp],'lr':.0018},{'params':[delta],'lr':.0075}])
    mass=T(f['mass_fraction']);offset=T(f['mass_offsets']);mass_ids=f['mass_ids'];com0=T(com-p)
    for it in range(iterations):
        local=matrix@axis_angle_to_matrix(delta*mask);rr=[local[:,:1]];xyz=[dp[:,None]]
        for cur,ind,bone in layers:
            pa=rr[-1][:,ind];xyz.append(xyz[-1][:,ind]+(pa@bone[:,:,None]).squeeze(-1));rr.append(pa@local[:,cur])
        j=torch.cat(xyz,1)[:,order];r=torch.cat(rr,1)[:,order]
        skate=j[:,[7,8],None]+(r[:,[7,8],None]@toe[:,:,:,None]).squeeze(-1)
        hand=j[:,wrists]+(r[:,wrists]@tips_local[:,:,:,None]).squeeze(-1)
        nodes=torch.cat((j,skate.flatten(1,2),hand),1);d=nodes-old
        v=torch.cat((d[1:2]-d[:1],.5*(d[2:]-d[:-2]),d[-1:]-d[-2:-1]))/.02
        image=uv+(J@(d+time_row[:,:,None]*v)[:,:,:,None]).squeeze(-1)
        if native_steps:
            change=image[:,ids_step]
            pair=change[1:]-change[:-1]-step_target[1:]
            residual=pair.norm(dim=2)
            loss_step=8.5*(step_weight[1:]*(torch.sqrt(1+(residual/1.55)**2)-1)).sum()/step_weight.sum().clamp_min(1)
            loss_step+=3.7*(slow_weight[1:]*(torch.sqrt(1+(residual/1.15)**2)-1)).sum()/slow_weight.sum().clamp_min(1)
            kept=(image[:,22:34]-uv[:,22:34]).norm(dim=2)
            loss_step+=4*(preserved[:,None]*(torch.sqrt(1+(kept/2.4)**2)-1)).mean()
        err=(image-uv).norm(dim=2);loss=1.15*(inside*(torch.sqrt(1+(err/sigma)**2)-1)).mean()
        if native_steps:loss+=loss_step
        loss+=.29*(inside*torch.relu(err-sigma*1.25)/sigma).amax(1).square().mean()
        local_pos=(rot[:,None]@(nodes[:,idx]-dp[:,None])[:,:,:,None]).squeeze(-1)
        acceleration=torch.diff(local_pos,n=2,dim=0);impulse=acceleration-trend
        mag=impulse.norm(dim=2);jerk=torch.diff(impulse,dim=0).norm(dim=2)
        loss+=(weights*(mag/.0048).square()).mean()+.78*(weights*(jerk/.0033).square()).mean()
        peak=torch.relu(mag-.009).amax(1)
        loss+=.75*(peak/.008).square().mean()+.32*(torch.topk(peak,70).values/.016).square().mean()
        accel=torch.diff(root+dp,n=2,dim=0)
        loss+=(accel-root_trend).square().sum(1).mean()/.0019**2+.48*dp.square().sum(1).mean()/.013**2
        da=local[1:]@local[:-1].transpose(-1,-2)
        loss+=.42*(torch.diff(da,dim=0).square().sum((-1,-2))/(2*ang_sigma**2)).mean()
        loss+=.64*delta.square().sum(-1).mean()/.14**2
        de=(image[1:,mapids]-image[:-1,mapids]-dis[1:]).square().sum(2)
        loss+=2.8*(flow_w[1:]*(torch.sqrt(1+de/2.0**2)-1)).sum()/flow_w.sum()
        steel=image[:,22:34].reshape(n,2,6,2)[:,:,3:];seg=steel[:,:,1:]-steel[:,:,:-1]
        if retain_visible_rail:
            rail_change=steel-steel0
            across=(rail_change*normal[:,:,None]).sum(-1)
            along=(rail_change*tangent[:,:,None]).sum(-1)
            loss+=4.0*(resolved[:,:,None]*(torch.sqrt(1+(across/1.3).square())-1)).mean()
            loss+=1.5*(rail_visible[:,:,None]*(torch.sqrt(1+(along/2.4).square())-1)).mean()
            # Retain the projection of close-up landmarks through a cut or a
            # grasp. The depth degree of freedom remains available to the fit.
            loss+=.78*(inside*(torch.sqrt(1+(err/3.).square())-1)).mean()
        if source_foot_files:
            foot=image[:,22:34].reshape(n,2,6,2)
            centre_err=(foot[:,:,:3].mean(2)-identified).norm(dim=2)
            loss+=8.5*(shoe_weight*(torch.sqrt(1+(centre_err/3.2).square())-1)).sum()/shoe_weight.sum().clamp_min(1)
            toe_err=(foot[:,:,1:3]-tip_uv).norm(dim=3)
            loss+=2.9*(tip_conf[:,:,None]*(torch.sqrt(1+(toe_err/5.0).square())-1)).sum()/(2*tip_conf.sum().clamp_min(1))
        diff=line[:,:,:,None]-steel[:,:,None,:2];u=((diff*seg[:,:,None]).sum(-1)/seg.square().sum(-1)[:,:,None].clamp_min(.01)).clamp(0,1)
        error=(diff-u[:,:,:,:,None]*seg[:,:,None]).square().sum(-1).amin(3)
        loss+=1.9*(sure[:,:,None]*(torch.sqrt(1+error/2.**2)-1)).sum()/(5*sure.sum())
        loss+=1.4*(sw*(torch.sqrt(1+(steel[:,:,1]-support).square().sum(-1)/4.5**2)-1)).sum()/sw.sum()
        dr=(image[:,18:22]-raw_target).square().sum(-1);loss+=.90*(raw_w*(torch.sqrt(1+dr/4.8**2)-1)).sum()/raw_w.sum()
        centre=(mass[None,:,None]*(j[:,mass_ids]+(r[:,mass_ids]@offset[:,:,None]).squeeze(-1))).sum(1)
        loss+=(centre[air]-com0[air]).square().sum(1).mean()/.0026**2
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():delta[:,[4,5],0]=torch.minimum(torch.maximum(delta[:,[4,5],0],.001-angle0),2.9-angle0)
        if it in (135,220,285):
            for group in opt.param_groups:group['lr']*=.45
    mat[:,:22]=(matrix@axis_angle_to_matrix(delta*mask)).detach().cpu().numpy()
    if not np.isfinite(mat).all():raise ValueError('Nonfinite material motion')
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(f,pelvis_world_m=p+dp.detach().cpu().numpy(),local_quaternion=make_quat(mat)))
    write_packet(path.parent/(version+'_phase.npz'),**ph)
    log(out,'source_world_impulses',frames=n,path=str(dest),sha256=_sha256(dest));return dest
