"""Refine the whole articulated chain between source observations in a turning frame."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_seed import write_packet,log
from .programme_world_motion import ProgrammeMotion,quat_matrices,evaluate_fk,make_quat
from .programme_world_fit import calibration
from .programme_world_stability import glide,glide_cost,momentum_cost


def fit(reg,out,path,events,version,*,holds=None,skate_observations=(),free_sources=(),fixed_ranges=()):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);packet=fn.packet
    n=len(pts);frames=np.arange(n);time=fn.times;scale=cam.info['metres_per_scene_unit']
    data=json.loads(events.read_text(encoding='utf8'))
    if data['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong programme observations')
    if holds is not None:
        markers=json.loads(holds.read_text(encoding='utf8'))
        if markers['source_sha256']!=data['source_sha256']:raise ValueError('Wrong spinning subject')
        data['spin_holds']=markers['spin_holds']
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    rates=np.zeros(n-1)
    for event in data['rotations']:
        a,b=event['range'];idx=np.flatnonzero((time>=a)&(time<=b)&np.isfinite(phases['phase']))
        if len(idx)<3:continue
        rate=np.gradient(np.unwrap(phases['phase'][idx]))
        joint=np.arange(max(0,idx[0]-8),min(n-1,idx[-1]+9))
        w=np.clip(np.minimum(joint-idx[0]+8,idx[-1]+8-joint)/8,0,1)
        rates[joint]=np.interp(joint+.5,idx,rate)*w
    angle=np.r_[0,np.cumsum(rates)]
    def T(arr):return torch.as_tensor(arr,device='cuda',dtype=torch.float32)
    turn=T(Rotation.from_rotvec(np.c_[0*angle,0*angle,-angle]).as_matrix())
    p=packet['pelvis_world_m'];mat=quat_matrices(packet['local_quaternion']);mount=packet['mount_local_m']
    j,R,g,com=evaluate_fk(p,mat,packet,mount)
    hand_ids=[27,30,33,36,39,42,45,48,51,54];wrists=np.repeat([20,21],5)
    tips=np.einsum('ntji,ntj->nti',R[:,wrists],j[:,hand_ids]-j[:,wrists])
    node=np.concatenate((j[:,:22],g.reshape(n,12,3),j[:,hand_ids]),1)
    uv=[]
    for shot in shots:
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:
            uv.append(np.concatenate((z['joint55_uv'][:,:22],z['skate6_uv'].reshape(-1,12,2),z['joint55_uv'][:,hand_ids]),1))
    uv=T(np.concatenate(uv));_,J=cam.with_jacobian(node/scale,frames);J=T(J/scale)
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts)
        if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong blade readings')
        rail=T(np.nan_to_num(z['curve']));read=T(np.nan_to_num(z['quality']))
    free_reads=[]
    for file in free_sources:
        spec=json.loads(file.read_text(encoding='utf8'))
        if spec['source_sha256']!=data['source_sha256']:raise ValueError('Raised boot belongs to another film')
        free_reads.extend(r for r in spec['free_boot_pixels']['rows'] if r['role']=='fit')
    if free_reads:
        sampled=np.searchsorted(pts,[r['pts'] for r in free_reads])
        np.testing.assert_array_equal(pts[sampled],[r['pts'] for r in free_reads])
        feet=np.asarray([int(r['foot']=='right') for r in free_reads])
        observed_boot=T([r['boot_centre_uv'] for r in free_reads])
        nearby=np.zeros((n,2))
        for frame,foot in zip(sampled,feet):
            nearby[:,foot]=np.maximum(nearby[:,foot],np.exp(-.5*((time-time[frame])/.18)**2))
        nearby=T(nearby)
    turns=T(mat[:,:22]);tips=T(tips);mount=T(mount);parents=packet['parents'][:22];rest=packet['rest']
    layer=[[0]]
    while layer[-1]:layer.append([i for i in range(1,22) if parents[i] in layer[-1]])
    layers=[(a,[b.index(parents[k]) for k in a],T(rest[a]-rest[parents[a]])) for b,a in zip(layer,layer[1:]) if a]
    order=np.argsort(np.concatenate(layer[:-1]));p0=T(p);reference=T(node-p[:,None])
    mass_ids=packet['mass_ids'];mass=T(packet['mass_fraction']);offset=T(packet['mass_offsets']);inertia=T(packet['mass_inertia'])
    air=[np.flatnonzero((time>=e['takeoff'][1])&(time<=e['landing'][0])) for e in data['flights']]
    ia=np.concatenate(air);mass_ref=T(com-p)
    wgl,at,_=glide(g,p,time,data)
    wgl,at=T(wgl),T(at);touch=T(np.exp(-.5*(np.abs(g[:,:,3:,2].min(2))/.055)**2))
    low=T(g[:,:,3:,2].min(2));exposure=T(cam.readout_times(frames));row=(uv[:,:,1]/1079-.5).clamp(-.5,.5)
    from .programme_pivot_motion import ease
    from .programme_skate_transport import observed_skates
    pos=T(np.zeros((n,1,3)));mask=np.ones((n,22,3));mask[:,[0,10,11]]=0;mask[:,[4,5],1:]=0
    known=observed_skates(time,skate_observations,data['source_sha256'])
    for side in (0,1):
        mask[:,[1+side,4+side,7+side]]*=1-known[:,side,None,None]
    for start,end in fixed_ranges:
        mask*=ease(np.maximum(start-time,time-end)/.18)[:,None,None]
    mask=T(mask);delta=torch.nn.Parameter(T(np.zeros((n,22,3))));optim=torch.optim.Adam([delta],lr=.012)
    bend0=T(np.arctan2(mat[:,[4,5],2,1],mat[:,[4,5],1,1]))
    active=[4,5,7,8,18,19,20,21,25,27,31,33]
    sigma=T([3.5]*22+[1.85]*12+[4.5]*10)
    hold=np.zeros((n,2))
    for event in data['spin_holds']:
        a,b=event['range'];side=int(event['support']=='left')
        hold[:,side]=np.maximum(hold[:,side],np.clip(np.minimum(time-a,b-time)/.22,0,1))
    hold=T(hold);gear_scale=(.048,.065,.092)
    with np.load(path.with_suffix('')/'surface_interior.npz') as contacts:
        if str(contacts['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong surface check')
        keep=contacts['gap']<-.007
        surface_frames,frame_lookup=np.unique(contacts['frames'][keep],return_inverse=True)
        index=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.long)
        from .programme_interior_repair import skin_points
        skin_at=skin_points(packet,mat[surface_frames],frame_lookup,contacts['material'][keep],contacts['barycentric'][keep],T,index) if keep.any() else None
        surf_bone=index(contacts['joint'][keep,1]);normals=T(contacts['normal'][keep]);pair_row=index(frame_lookup)
    ancestors=np.r_[[15]*3,[20]*15,[21]*15]
    before=R[surface_frames][:,ancestors].transpose(0,1,3,2)
    attached=T((before@(j[surface_frames,22:]-j[surface_frames][:,ancestors])[:,:,:,None]).squeeze(-1))
    orientation=T(before@R[surface_frames,22:]);fixed=T(mat[surface_frames,22:])
    for it in range(180):
        local=turns@axis_angle_to_matrix(delta*mask);coords=[pos];rot=[local[:,:1]]
        for child,idx,off in layers:
            parent=rot[-1][:,idx];coords.append(coords[-1][:,idx]+(parent@off[:,:,None]).squeeze(-1))
            rot.append(parent@local[:,child])
        nodes=torch.cat(coords,1)[:,order];world=torch.cat(rot,1)[:,order]
        gear=nodes[:,[7,8],None]+(world[:,[7,8],None]@mount[:,:,:,None]).squeeze(-1)
        finger=nodes[:,wrists]+(world[:,wrists]@tips[:,:,:,None]).squeeze(-1)
        all_nodes=torch.cat((nodes,gear.flatten(1,2),finger),1);diff=all_nodes-reference
        speed=torch.cat((diff[1:2]-diff[:1],.5*(diff[2:]-diff[:-2]),diff[-1:]-diff[-2:-1]))/.02
        du=(J@(diff+speed*(row*exposure[:,None])[:,:,None])[:,:,:,None]).squeeze(-1)
        photo=(du/sigma[None,:,None]).square().sum(2)
        loss=photo.mean()+.5*photo.amax(1).mean()
        if free_reads:
            boot_change=du[:,22:34].reshape(n,2,6,2)[:,:,:3].mean(2)
            boot=(uv+du)[:,22:34].reshape(n,2,6,2)[:,:,:3].mean(2)
            loss+=2.2*(nearby*(boot_change/1.8).square().sum(2)).sum()/nearby.sum()
            loss+=2.4*(torch.sqrt(1+((boot[sampled,feet]-observed_boot)/4.).square().sum(1))-1).mean()
        # Airborne blades cross several pixels during a single sensor readout.
        # Preserve each observed material node throughout these rapid spins.
        loss+=.85*du[ia,22:34].square().sum(2).mean()/1.45**2
        pred=(uv+du)[:,22:34].reshape(n,2,6,2)[:,:,3:]
        segment=pred[:,:,1:]-pred[:,:,:-1]
        d=rail[:,:,:,None]-pred[:,:,None,:-1]
        u=((d*segment[:,:,None]).sum(-1)/segment.square().sum(-1)[:,:,None].clamp_min(.1)).clamp(0,1)
        dist=(d-u[:,:,:,:,None]*segment[:,:,None]).square().sum(-1).amin(3)
        loss+=1.3*(read[:,:,None]*(torch.sqrt(1+dist/4)-1)).sum()/(5*read.sum()).clamp_min(1)
        moving=(turn[:,None]@all_nodes[:,active,:,None]).squeeze(-1)
        d2=torch.diff(moving,n=2,dim=0);d3=torch.diff(d2,dim=0)
        loss+=d2.square().sum(-1).mean()/.012**2+d3.square().sum(-1).mean()/.007**2
        large=torch.relu(d2.norm(dim=-1)-.032).square().amax(1)
        loss+=.55*large.mean()/.012**2+.15*torch.topk(large,64).values.mean()/.023**2
        for side in (0,1):
            free=torch.cat((gear[:,side,[0,3,5]],nodes[:,[4+side,7+side]]),1)-gear[:,1-side,4:5]
            co=(turn[:,None]@free[:,:,:,None]).squeeze(-1)
            for stride,slack in zip((4,8,12),gear_scale):
                w=torch.minimum(hold[stride:,side],hold[:-stride,side])
                excursion=(co[stride:]-co[:-stride]).norm(dim=2)
                loss+=.42*(w[:,None]*torch.relu(excursion-slack).square()).sum()/(5*w.sum().clamp_min(1)*.032**2)
        relative=local[1:,1:]@local[:-1,1:].transpose(-1,-2)
        loss+=torch.diff(relative,dim=0).square().sum((-1,-2)).mean()/(2*.095**2)
        loss+=.8*delta.square().sum(2).mean()/.16**2
        loss+=.4*diff.square().sum(-1).mean()/.040**2
        loss+=.65*glide_cost(gear+p0[:,None,None],wgl,at,.02)
        h=gear[:,:,3:,2].amin(2)+p0[:,None,2]
        loss+=(touch*torch.relu((h-low).abs()-.010).square()).mean()/.011**2
        centre=(mass[None,:,None]*(nodes[:,mass_ids]+(world[:,mass_ids]@offset[:,:,None]).squeeze(-1))).sum(1)
        loss+=(centre[ia]-mass_ref[ia]).square().sum(1).mean()/.005**2
        loss+=.28*momentum_cost(nodes,world,mass_ids,offset,mass,inertia,air)
        if skin_at is not None:
            sf=surface_frames
            rp=world[sf][:,ancestors]
            skel=torch.cat((nodes[sf],nodes[sf][:,ancestors]+(rp@attached[:,:,:,None]).squeeze(-1)),1)
            orient=torch.cat((world[sf],rp@orientation),1)
            pair=skin_at(skel,orient,torch.cat((local[sf],fixed),1))
            normal=(orient[pair_row,surf_bone]@normals[:,:,None]).squeeze(-1)
            intrusion=torch.relu(.004-((pair[:,0]-pair[:,1])*normal).sum(1))
            loss+=.40*intrusion.square().mean()/.008**2+.25*torch.topk(intrusion,min(18,len(intrusion))).values.square().mean()/.010**2
        optim.zero_grad();loss.backward();optim.step()
        with torch.no_grad():
            delta[:,[4,5],0]=torch.maximum(torch.minimum(delta[:,[4,5],0],2.90-bend0),.001-bend0)
        if it in (75,127,160):
            for gr in optim.param_groups:gr['lr']*=.5
    result=mat.copy();result[:,:22]=(turns@axis_angle_to_matrix(delta*mask)).detach().cpu().numpy()
    dest=path.parent/(version+'.npz')
    update=make_quat(result)
    update=np.where((update*packet['local_quaternion']).sum(2,keepdims=True)<0,-update,update)
    write_packet(dest,**dict(packet,local_quaternion=update,pose_dynamics_parent_sha256=_sha256(path)))
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    log(out,'whole_articulated_motion_refit',frames=n,path=str(dest),sha256=_sha256(dest))
    return dest
