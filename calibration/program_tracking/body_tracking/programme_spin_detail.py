"""Fit original raised boot centres and short visible steel strokes in moving-camera shots."""
import numpy as np
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_rail_refinement import end_pose
from .programme_world_motion import ProgrammeMotion,evaluate_fk,make_quat,quat_matrices
from .programme_world_fit import calibration
from .programme_world_ik import unit
from .programme_seed import log,write_packet


def projected_angle_start(uv,observed,weight,curve,quality):
    angles=np.linspace(-np.pi,np.pi,73,endpoint=False);c=np.cos(angles);s=np.sin(angles)
    rotation=np.stack((c,-s,s,c),axis=1).reshape(-1,2,2)
    origin=uv[:,:3].mean(1);loc=uv[:,3:]-origin[:,None]
    lines=np.einsum('gij,nkj->ngki',rotation,loc)+np.where(weight[:,None]>.09,observed,origin)[:,None,None]
    delta=curve[:,:,None,None]-lines[:,None,:,:2];v=np.diff(lines,axis=2)
    coef=np.clip((v[:,None]*delta).sum(-1)/(v[:,None]**2).sum(-1).clip(.01),0,1)
    separation=np.linalg.norm(delta-v[:,None]*coef[:,:,:,:,None],axis=-1).min(3).mean(1)
    cost=quality[:,None]*(np.sqrt(1+(separation/5.)**2)-1)+.22*angles[None]**2
    stationary=3.5*np.angle(np.exp(1j*(angles[:,None]-angles[None])))**2
    score=cost[0];store=[]
    for row in cost[1:]:
        m=score[:,None]+stationary;store.append(m.argmin(0));score=m.min(0)+row
    k=score.argmin();seq=[angles[k]]
    for old in reversed(store):k=old[k];seq.append(angles[k])
    return gaussian_filter1d(np.unwrap(seq[::-1]),1.1)


def refine(reg,out,path,extra,version,tracked=False):
    import torch
    import json
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_knee_transport import adjust
    from .programme_world_fit import source_inputs
    rec,clock,names,cam=calibration(reg);fn=ProgrammeMotion(path);detail=path.with_suffix('')
    packet=fn.packet;p=packet['pelvis_world_m'];local=quat_matrices(packet['local_quaternion'])
    state=evaluate_fk(p,local,packet,packet['mount_local_m']);final=local.copy();scale=cam.info['metres_per_scene_unit']
    with np.load(out/'subject_review/spin_shoe_flow.npz') as shoes,np.load(out/'subject_review/spin_steel_flow.npz') as steel:
        for s,key in ((shoes,'evidence_sha256'),(steel,'material_sha256')):
            if str(s[key])!=_sha256(extra) or str(s['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong source detail')
            np.testing.assert_array_equal(s['pts'],clock)
        free,fw=shoes['uv'],shoes['quality'];rail,rw=steel['curve'],steel['quality']
    with np.load(out/'subject_review/free_boot_flow.npz') as old,np.load(out/'subject_review/named_steel_flow.npz') as named:
        take=old['quality']>fw;free[take]=old['uv'][take];fw[take]=old['quality'][take]
        take=named['quality']>rw;rail[take]=named['curve'][take];rw[take]=named['quality'][take]
    if tracked:
        with np.load(out/'subject_review/spin_point_tracks.npz') as z:
            if str(z['material_sha256'])!=_sha256(extra):raise ValueError('Tracked source changed')
            np.testing.assert_array_equal(z['pts'],clock)
            take=z['quality']>fw;free[take]=z['uv'][take];fw[take]=z['quality'][take]
            take=z['line_quality']>rw;rail[take]=z['curve'][take];rw[take]=z['line_quality'][take]
        episodes=json.loads((reg.parent/'body_events_1123.json').read_text(encoding='utf8'))['spin_holds']
        with np.load(path.parent/(path.stem+'_phase.npz')) as z:phase=z['phase']
    native=[]
    for shot in names:
        with np.load(detail/(shot+'.npz')) as z:native.append(z['skate6_uv'])
    native=np.concatenate(native);n=len(p);positions=state[0];corrected_frames=np.zeros(n,bool)
    def T(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    for side in (0,1):
        ankle=positions[:,7+side];gear=state[2][:,side]
        # Work on continuous local windows. Native shot changes break image motion,
        # even though the delivered articulated motion spans the entire timeline.
        extra_shoe=np.load(out/'subject_review/spin_shoe_flow.npz')['quality'][:,side]
        extra_line=np.load(out/'subject_review/spin_steel_flow.npz')['quality'][:,side]
        active=gaussian_filter1d(maximum_filter1d(np.maximum(extra_shoe,extra_line)>.06,size=13).astype(float),2.3,truncate=3)
        hold=np.zeros(n)
        if tracked:
            for e in episodes:
                if side==(1 if e['support']=='left' else 0):
                    aa,bb=e['range']
                    hold=np.maximum(hold,np.clip(np.minimum(fn.times-aa+.12,bb+.12-fn.times)/.12,0,1))
            active=np.maximum(active,hold)
        steps=np.flatnonzero((np.diff(np.r_[False,active>0,False]).astype(bool)))
        dpos=np.zeros_like(ankle);drot=np.zeros_like(ankle)
        for a,b in zip(steps[::2],steps[1::2]):
            for ids in np.split(np.arange(a,b),np.flatnonzero(cam.shot_ids[a+1:b]!=cam.shot_ids[a:b-1])+1):
                if len(ids)<4:continue
                angle=projected_angle_start(native[ids,side],free[ids,side],fw[ids,side],rail[ids,side],rw[ids,side])
                ray=unit(ankle[ids]-cam.midpoint['centre'][ids]*scale)
                ref,J=cam.with_jacobian(gear[ids]/scale,ids);J/=scale
                # Determine the projected rotation sign from this precise camera.
                relative=gear[ids]-ankle[ids,None]
                du=(J[:,5]@np.cross(ray,relative[:,5]-relative[:,3])[:,:,None]).squeeze(-1)
                u=native[ids,side,5]-native[ids,side,3];sign=np.sign(u[:,0]*du[:,1]-u[:,1]*du[:,0])
                initial=ray*angle[:,None]*sign[:,None]
                old_c=native[ids,side,:3].mean(1)
                target=free[ids,side];w=fw[ids,side]
                offset=np.zeros((len(ids),2));take=w>.06
                if take.any():
                    for k in range(2):offset[:,k]=np.interp(ids,ids[take],(target-old_c)[take,k])
                    taper=gaussian_filter1d(maximum_filter1d(take.astype(float),13),2.)
                    offset*=taper[:,None]
                first=np.einsum('nij,nj->ni',np.linalg.pinv(J[:,:3].mean(1)),offset)
                trans=torch.nn.Parameter(T(first));rvec=torch.nn.Parameter(T(initial))
                world=T(relative);jac=T(J);base=T(native[ids,side]);view=T(ray);taper=T(active[ids])
                point=T(target);confidence=T(w);line=T(rail[ids,side]);line_weight=T(rw[ids,side])
                line_axis=line[:,-1]-line[:,0];length=line_axis.norm(dim=1).clamp_min(1)
                line_axis/=length[:,None];normal=torch.stack((-line_axis[:,1],line_axis[:,0]),1)
                pelvis=T(state[1][ids,0].transpose(0,2,1));opt=torch.optim.Adam([{'params':[trans],'lr':.006},{'params':[rvec],'lr':.046}])
                if tracked:
                    yaw=np.nan_to_num(phase[ids])
                    spin_frame=T(Rotation.from_rotvec(np.stack((0*yaw,0*yaw,-yaw),1)).as_matrix())
                    in_spin=T(hold[ids]);anchor=T(ankle[ids]-p[ids])
                    reach=T(positions[ids,1+side]-ankle[ids])
                    femur_length=np.linalg.norm(packet['rest'][4+side]-packet['rest'][1+side])
                    shin_length=np.linalg.norm(packet['rest'][7+side]-packet['rest'][4+side])
                    limit=femur_length+shin_length
                    nsteps=265
                else:nsteps=175
                for iteration in range(nsteps):
                    r=axis_angle_to_matrix(rvec*taper[:,None])
                    moved=(r[:,None]@world[:,:,:,None]).squeeze(-1)+trans[:,None]*taper[:,None,None]-world
                    u=base+(jac@moved[:,:,:,None]).squeeze(-1)
                    centre=u[:,:3].mean(1);diff=centre-point
                    shoe=(confidence*(torch.sqrt(1+diff.square().sum(1)/3.**2)-1)).mean()
                    lower=u[:,3:];edge=lower[:,1:]-lower[:,:2]
                    delta=line[:,:,None]-lower[:,None,:2]
                    t=((delta*edge[:,None]).sum(-1)/edge.square().sum(-1)[:,None].clamp_min(.01)).clamp(0,1)
                    sep=(delta-t[:,:,:,None]*edge[:,None]).square().sum(-1).amin(2)
                    pixel=(torch.sqrt(1+sep/2.5**2)-1).mean(1)
                    blade=lower[:,2]-lower[:,0]
                    # A short end-on steel reading fixes position. A broad visible
                    # side segment also fixes axis direction without assigning an edge.
                    ang=(blade*normal).sum(1).abs()/blade.norm(dim=1).clamp_min(2.)
                    extent=torch.minimum(length,blade.norm(dim=1)).clamp(max=70.)
                    orient=(torch.sqrt(1+(ang*extent/4.5).square())-1)
                    rail_loss=(line_weight*(pixel+.75*orient)).mean()
                    ray_depth=(trans*view).sum(1)
                    prior=(trans.square().sum(1)/.32**2+ray_depth.square()/.085**2+
                           .45*(rvec.square().sum(1)/1.7**2)).mean()
                    model_centre=(centre-base[:,:3].mean(1)).square().sum(1)
                    # Between direct reads, preserve continuity in the rotating
                    # athlete's frame. A world-axis filter drags the caught boot
                    # behind the hands on every rotation.
                    changed=torch.cat(((pelvis@(trans*taper[:,None])[:,:,None]).squeeze(-1),
                             .13*(pelvis@(rvec*taper[:,None])[:,:,None]).squeeze(-1)),1)
                    speed=torch.diff(changed,dim=0);accel=torch.diff(speed,dim=0)
                    motion=(speed.square().sum(1).mean()/.080**2+accel.square().sum(1).mean()/.022**2)
                    loss=6*shoe+6*rail_loss+prior+motion+(.07*(1-confidence)*model_centre/20.**2).mean()
                    if tracked:
                        # Absolute six-point trajectories in a frame rotating about
                        # the vertical axis. Steady catch and camel poses supply
                        # the depth that one end-on exposure cannot observe.
                        absolute=world+moved+anchor[:,None]
                        co=(spin_frame[:,None]@absolute[:,:,:,None]).squeeze(-1)
                        dv=torch.diff(co,dim=0);dd=torch.diff(dv,dim=0)
                        s0=torch.minimum(in_spin[1:],in_spin[:-1]);s1=torch.minimum(s0[1:],s0[:-1])
                        excess=(trans*taper[:,None]-reach).norm(dim=1)-limit+.0005
                        # This is the reachable ankle sphere of this exact athlete.
                        loss+=((torch.relu(excess)/.003).square()).mean()
                        loss+=(s0*dv.square().sum(2).mean(1)/.033**2).mean()
                        loss+=(s1*dd.square().sum(2).mean(1)/.008**2).mean()
                        # Relative depth is inexpensive on this single view. Regularise
                        # unobserved axial motion across adjacent revolutions.
                        quick=absolute[2:]-2*absolute[1:-1]+absolute[:-2]
                        depth_change=(quick*view[1:-1,None]).sum(2)
                        loss+=.18*(depth_change/.026).square().mean()
                    opt.zero_grad();loss.backward();opt.step()
                    if iteration in (int(.5*nsteps),int(.81*nsteps)):
                        for group in opt.param_groups:group['lr']*=.45
                dpos[ids]=trans.detach().cpu().numpy()*active[ids,None];drot[ids]=.14*rvec.detach().cpu().numpy()*active[ids,None]
                corrected_frames[ids]=True
        use=active>0
        changes=end_pose(fn,p,state,side,dpos,drot,cam)
        for bone,new in zip((1+side,4+side,7+side),changes):final[use,bone]=new[use]
    corrected=adjust(p,final,packet,packet['mount_local_m'],cam,source_inputs(out,names,clock,reassociate=True))
    final[corrected_frames]=corrected[corrected_frames]
    result=path.parent/(version+'.npz')
    write_packet(result,**dict(packet,local_quaternion=make_quat(final)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'source_spin_detail',frames=int(corrected_frames.sum()),path=str(result),sha256=_sha256(result))
    return result
