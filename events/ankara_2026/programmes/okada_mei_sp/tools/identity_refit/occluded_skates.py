"""Reconstruct each partly hidden skate from its own visible material and both ends of the crossing."""
import json
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,Slerp
from runner_image_review import WORK,OBS,ROOT,write,digest
from fit_single_motion import LEG,bind,prepared,save
from runner_leg_contact import leg_geometry,solve_leg,unit
from runner_shell_bounds import shell_vertices
from visible_skate_input import material_tracks,READINGS
from joint_source_objective import Objective,tensor as T,matrix,qexp
from query_single_motion import ProgrammeMotion
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_metadata
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from motion_overlay import moving_projection


BASE=WORK/'skating_motion'
OUT=WORK/'visible_parts'


def batched(n,max_size=96):
    return np.array_split(np.arange(n),(n+max_size-1)//max_size)


def obscured(uv,a,b,radius):
    edge=b-a
    delta=uv-a[:,:,None]
    h=np.clip((delta*edge[:,:,None]).sum(-1)/np.maximum(1.,(edge*edge).sum(-1)[:,:,None]),0,1)
    return np.linalg.norm(delta-h[...,None]*edge[:,:,None],axis=-1)<radius[:,:,None]


def fit(ref,cam,mode):
    fn=BladeTrajectory(BASE/'trajectory.npz')
    pts=mode['pts'];t=pts/12800.;n=len(t);ratio=fn.ratio
    gear=ref.binding.packet()
    rr=gear['upper'][:len(gear['xs'])*6].reshape(-1,6,3)
    sole=rr[[-1,0],:2].mean(1)
    tips=next(g['points'] for g in gear['template']['contact_point_groups'] if g['id']=='tooth_tips')
    pick=np.asarray(tips)[np.argmax(np.asarray(tips)[:,0])]
    line=gear['edges'].mean(0)[::4]
    shell,_=shell_vertices(gear)
    sh=ref.binding.deform(shell,ref.binding.rigid_upper_shape[None])[0]
    cuff=ref.binding.deform(gear['upper'][np.unique(gear['collar'])],ref.binding.rigid_upper_shape[None])[0].mean(1)
    local=np.stack([np.vstack([cuff[f],sole[0],pick,line[0],line,sole[1],sh[f]]) for f in range(2)])
    row_uv=[];mids=[];origins=[];boots=[];knees=[];hips=[];ankles=[];shins=[];knee_uv=[]
    for ii in batched(n,64):
        clock=np.clip(t[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5),t[0],t[-1])
        s=fn(clock.ravel());R=s['boot_rotation'];O=s['origin_m']
        world=O[:,:,None]+np.einsum('nfij,fvj->nfvi',R,local*ratio)
        (hip,knee,ankle),(_,shin,_)=leg_geometry(fn,clock.ravel())
        nodes=np.concatenate([world,knee[:,:,None],ankle[:,:,None]],axis=2)
        uv=moving_projection(cam,(nodes/ratio).reshape(len(ii),5,-1,3),ii)['uv'].reshape(len(ii),2,-1,2)
        row_uv.append(uv[:,:,:-2]);knee_uv.append(uv[:,:,-2:])
        for array,value in [(mids,world),(origins,O),(boots,R),(knees,knee),(hips,hip),(ankles,ankle),(shins,shin)]:array.append(value[2::5])
    uv,world,O,R,knee,hip,ankle,shin,legpx=map(np.concatenate,(row_uv,mids,origins,boots,knees,hips,ankles,shins,knee_uv))
    centre=cam.midpoint['centre'][:,None]*cam.scale*ratio
    view=cam.midpoint['rotation'][:,2,:]
    depth=((ankle-centre)*view[:,None]).sum(-1)
    rear=depth>depth[:,::-1]
    manual_a=(t>=46.87)&(t<=47.56)
    manual_b=(t>=187.12)&(t<=187.86)
    manual=manual_a|manual_b
    rear[manual]=[True,False]
    radius=np.abs(cam.midpoint['fx'][:,None]*.042/np.maximum(.5,depth))
    other=uv[:,::-1]
    covers=obscured(uv,legpx[:,::-1,0],legpx[:,::-1,1],radius)
    heel=4+len(line)
    covers|=obscured(uv,other[:,:,1],other[:,:,heel],radius*.92)
    covers|=obscured(uv,other[:,:,0],other[:,:,heel],radius*.75)
    covers &=rear[:,:,None]
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        partial=z['partial_boundary'];overlap=z['source_pair_overlap'];shots=z['shot_ids']
    hit=rear&((covers[:,:,:heel+1].mean(-1)>.09)|((overlap[:,None]>.14)&partial))
    hit[manual,0]=True
    active=np.zeros((n,2))
    for shot in np.unique(shots):
        k=shots==shot
        active[k]=gaussian_filter1d(maximum_filter1d(hit[k].astype(float),size=7,axis=0),2,axis=0)
    active[manual,0]=1.
    # Interpolate an anatomical ankle orientation from clean frames in the same
    # camera shot. The leg keeps following the athlete through turns and cuts.
    relative=shin.swapaxes(-1,-2)@R
    guide=relative.copy()
    for shot in np.unique(shots):
        for f in range(2):
            good=(shots==shot)&~hit[:,f]
            ids=np.flatnonzero((shots==shot)&hit[:,f])
            if good.sum()>=2 and len(ids):
                s=Slerp(t[good],Rotation.from_matrix(relative[good,f]))
                guide[ids,f]=s(np.clip(t[ids],t[good].min(),t[good].max())).as_matrix()
    hand,hw,direct=material_tracks(pts)
    with np.load(WORK/'source_steel.npz') as z:steel=z['uv']
    with np.load(ROOT/'original_boot_envelopes.npz') as z:raw=z['contour'][:,:,::5];usable=z['usable_points'][:,:,::5]
    with np.load(ROOT/'skater_motion_source_sides.npz') as z:associate=z['assigned']
    shellpx=np.zeros_like(raw);shellw=np.zeros(raw.shape[:-1])
    for donor in range(2):
        for f in range(2):
            use=associate[:,donor]==f
            shellpx[use,f]=raw[use,donor];shellw[use,f]=usable[use,donor]
    auto=np.concatenate([steel,shellpx],2)
    obsc=obscured(auto,legpx[:,::-1,0],legpx[:,::-1,1],radius)|obscured(auto,other[:,:,1],other[:,:,heel],radius)
    good=np.isfinite(auto).all(-1)&~(obsc&rear[:,:,None])
    count=steel.shape[2]
    shellw*=good[:,:,count:];sw=good[:,:,:count].astype(float)
    shellw[manual,0]=0;sw[manual,0]=0
    class Project:
        proj=Objective.proj
    pr=Project();pr.cam=cam;pr.camera=T(cam.midpoint['values'])
    def project(v):
        return pr.proj(v.flatten(1,2)/ratio,slice(None)).reshape(*v.shape[:-1],2)
    corr=T(uv)-project(T(world))
    baseline=T(R);ank=T(ankle);hk=T(hip);gshin=T(shin)
    static=T(local*ratio);anchor=T(fn.ankle_in_shoe*ratio)
    chain=T(np.linalg.norm(knee-hip,axis=-1)+np.linalg.norm(ankle-knee,axis=-1))
    metal=np.vstack([group['points'] for group in gear['template']['contact_point_groups'] if group['semantic'] in ('runner','toe_pick')])
    from scipy.spatial import ConvexHull
    guard=T(metal[ConvexHull(metal).vertices]*ratio)
    on=T(mode['conditional_foot']);mask=T(active)
    target=T(hand);weight=T(hw);raw=T(np.nan_to_num(steel));sw=T(sw)
    shellpx=T(np.nan_to_num(shellpx));shellw=T(shellw)
    vis=T(~covers);guide=T(guide);oldrel=T(relative)
    manualT=T(manual);fg=T(rear);vv=T(view)
    window=T(np.stack([manual,np.zeros(n,bool)],1))
    pos=torch.nn.Parameter(torch.zeros((n,2,3),device='cuda'))
    angle=torch.nn.Parameter(torch.zeros_like(pos))
    optimizer=torch.optim.Adam([pos,angle],lr=.029)
    def loss(x,w,s=5):
        return ((2*s*s*(torch.sqrt(1+x.square()/s**2)-1))*w).sum()/w.sum().clamp_min(1)
    def point_dist(p,poly,valid):
        v=poly.diff(dim=2);da=p[:,:,:,None]-poly[:,:,None,:-1]
        a=((da*v[:,:,None]).sum(-1)/v.square().sum(-1)[:,:,None].clamp_min(1.e-5)).clamp(0,1)
        err=(da-a[...,None]*v[:,:,None]).square().sum(-1)
        penalty=(1-valid[:,:,:-1]*valid[:,:,1:])*1.e5
        return (err+penalty[:,:,None]).min(-1).values.clamp_min(1.e-8).sqrt()
    history=[]
    for it in range(181):
        optimizer.zero_grad()
        dr=angle*mask[...,None];delta=.10*pos*mask[...,None]
        rr=baseline@matrix(qexp(dr));A=ank+delta
        origin=A-(rr@anchor[...,None]).squeeze(-1)
        low=origin[:,:,2]+(rr[:,:,2]@guard.T).amin(-1)
        adjust=(on*(-low)+(1-on)*(-low).clamp_min(0))*mask
        zadd=torch.stack([adjust*0,adjust*0,adjust],-1)
        origin=origin+zadd;A=A+zadd
        nodes=origin[:,:,None]+(rr[:,:,None]@static[...,None]).squeeze(-1)
        pix=project(nodes)+corr
        linepx=pix[:,:,4:heel]
        pp=pix[:,0,:4]
        anchor_loss=loss((pp-target[:,:4]).norm(dim=-1),weight[:,:4]*T([.28,1.2,1.8,1.3]),4)
        v=linepx[:,0,1:]-linepx[:,0,:-1];o=target[:,4:,None]-linepx[:,0,None,:-1]
        h=((o*v[:,None]).sum(-1)/v.square().sum(-1)[:,None].clamp_min(1.e-5)).clamp(0,1)
        sq=(o-h[...,None]*v[:,None]).square().sum(-1)
        d=sq.min(-1).values.clamp_min(1.e-8).sqrt()
        trace_loss=loss(d,weight[:,4:],3)
        idx=sq.argmin(-1)[:,0];tangent=v[torch.arange(n,device='cuda'),idx]
        tangent=torch.nn.functional.normalize(tangent,dim=-1)
        tangent_source=torch.nn.functional.normalize(target[:,5]-target[:,4],dim=-1)
        orient=loss((tangent-tangent_source).norm(dim=-1)*60,weight[:,4:].amin(1),5)
        visible_line=vis[:,:,4:heel]
        eligible=(visible_line[:,:,:-1]*visible_line[:,:,1:]).any(2)
        line_err=point_dist(raw,linepx,visible_line)
        sw_now=sw*mask[:,:,None]*eligible[:,:,None]
        # Suppress points on the other skate even when the automatic trace
        # continues along the occluding shin or reappears on another runner.
        if it==0:
            sw_valid=(line_err.detach()<torch.maximum(T(radius)[:,:,None]*1.5,T(7.)))
            shell_valid=(torch.cdist(shellpx,pix[:,:,heel+1:]).amin(-1).detach()<torch.maximum(T(radius)[:,:,None]*1.35,T(7.)))
        native_line=loss(line_err,sw_now*sw_valid,4)
        ds=torch.cdist(shellpx,pix[:,:,heel+1:])+(1-vis[:,:,None,heel+1:])*1.e3
        native_shell=loss(ds.amin(-1),shellw*shell_valid*mask[:,:,None]*vis[:,:,heel+1:].any(-1)[:,:,None],5)
        rel=gshin.transpose(-1,-2)@rr
        rank=((A[:,0]-A[:,1])*vv).sum(-1)
        behind=loss((.055-rank).clamp_min(0)*150,manualT,4)
        reach=(A-hk).norm(dim=-1)-chain
        bound=loss(reach.clamp_min(0)*1000,mask,4)
        gw=mask*(1-window*.89)
        prior=((rel-guide).square().sum((-1,-2))*gw).sum()/gw.sum().clamp_min(1)
        # Smooth changes in the shin frame and the actual relative orientation.
        smooth=(dr.diff(n=2,dim=0).square().sum(-1)*mask[1:-1]).sum()/mask.sum()
        angular=((rel[2:]-2*rel[1:-1]+rel[:-2]).square().sum((-1,-2))*mask[1:-1]).sum()/mask.sum()
        dp=(A-ank);movement=(dp.diff(n=2,dim=0).square().sum(-1)*mask[1:-1]).sum()/mask.sum()
        reg=((dr.square().sum(-1)*3+dp.square().sum(-1)*1700)*mask*(1-.95*window)).sum()/mask.sum()
        total=3*anchor_loss+2*trace_loss+1.4*orient+native_line+.65*native_shell+15*prior+bound+behind+100*smooth+55*angular+2.e4*movement+reg
        if it%45==0:
            history.append([it]+[float(x.detach()) for x in (anchor_loss,trace_loss,orient,native_line,native_shell,bound)])
            print('visible material',history[-1],flush=True)
        if it<180:
            total.backward();optimizer.step()
            if it in (102,148):optimizer.param_groups[0]['lr']*=.45
    np.savez_compressed(OUT/'visible_observations.npz',pts=pts,material_uv=hand,weight=hw,source_anchor=direct,
                        blocked_material=covers,affected=hit,activity=active,manual_left_rear=manual,upper_shell_count=sh.shape[1])
    return dr.detach().cpu().numpy(),(A-ank).detach().cpu().numpy(),history


def articulated(ref,q,mode,rotvec,displacement):
    b=BladeTrajectory(BASE/'trajectory.npz');t=mode['pts']/12800.
    rot=CubicSpline(t,rotvec,axis=0,bc_type='natural')
    move=CubicSpline(t,displacement,axis=0,bc_type='natural')
    times=q.detail.seconds.copy();v=q.detail.vectors.copy()
    clock=np.clip(times+b.source_origin,t[0],t[-1])
    axis=authored_bases(ref.body.J)[:2,:,0]
    def update():
        k=np.r_[0,LEG]
        b.curve=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls[:,k],q.edge_reference_quaternion[:,k],
                                    detail=JointRotationDetail(np.arange(1,7),times,v))
    for ii in batched(len(clock),512):
        u=clock[ii];s=b(u);_,(_,_,ga)=leg_geometry(b,u)
        c=ga.swapaxes(-1,-2)@s['boot_rotation']
        old=Rotation.from_rotvec(v[ii,4:].reshape(-1,3)).as_matrix().reshape(c.shape)
        relative=Rotation.from_rotvec(rot(u).reshape(-1,3)).as_matrix().reshape(c.shape)
        v[ii,4:]=Rotation.from_matrix((old@c@relative@c.swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(len(ii),2,3)
    update()
    for ii in batched(len(clock),512):
        u=clock[ii];s=b(u);dh=move(u)
        ix=np.minimum(np.searchsorted(t,u,'right')-1,len(t)-1);j=np.minimum(ix+1,len(t)-1)
        on=mode['conditional_foot'][ix]&mode['conditional_foot'][j]
        at_native=np.isclose(u,t[ix],atol=1.e-9,rtol=0)
        on[at_native]=mode['conditional_foot'][ix[at_native]]
        target=np.where(on,0,np.maximum(0,s['lowest_steel_m'][:,:,2]+dh[:,:,2]))
        dh[:,:,2]=0
        (h,k,a),_=leg_geometry(b,u);ax=unit(a-h);pole=unit(k-h-ax*((k-h)*ax).sum(-1,keepdims=True))
        add=solve_leg(b,u,target,np.ones(len(ii),bool),dh,axis,bend_pole=pole,full_reach=True)[0]
        v[ii]=(Rotation.from_rotvec(v[ii].reshape(-1,3))*Rotation.from_rotvec(add.reshape(-1,3))).as_rotvec().reshape(len(ii),6,3)
    return AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,JointRotationDetail(LEG,times,v))


def penetrating_times(ref,q,mode):
    from calibration.program_tracking.body_tracking.skate_physics import batch_features
    b=BladeTrajectory(BASE/'trajectory.npz');k=np.r_[0,LEG]
    b.curve=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls[:,k],q.edge_reference_quaternion[:,k],
                                detail=JointRotationDetail(np.arange(1,7),q.detail.seconds,q.detail.vectors))
    grid=np.arange(round(b.domain[0]*1600),round(b.domain[1]*1600)+1)/1600
    shell=ref.binding.deform(ref.binding.packet()['upper'],ref.binding.rigid_upper_shape[None])[0]
    bad=[]
    for ii in batched(len(grid),512):
        s=b(grid[ii]);R=s['boot_rotation'];O=s['origin_m']
        low=batch_features(ref.binding,R,O/b.ratio)['height'].min(-1)
        up=O[:,:,2]+np.einsum('nfj,fvj->nfv',R[:,:,2],shell).min(-1)*b.ratio
        bad.extend(grid[ii][(np.minimum(low,up)<-.000045).any(1)])
    return np.asarray(bad)-b.source_origin


def main():
    from fit_single_motion import contact_projection
    from refine_programme_motion import ice
    OUT.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,BASE/'source.json',BASE/'candidate.npz')
    with np.load(BASE/'modes.npz') as z:mode=dict(z)
    import hashlib
    key=hashlib.sha256((digest(BASE/'candidate.npz')+digest(__file__)+digest(__file__.replace('occluded_skates.py','visible_skate_input.py'))).encode()).hexdigest()[:12]
    checkpoint=OUT/f'fit_{key}.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as z:rv,dp,hist=z['rotation'],z['delta'],z['history']
    else:
        rv,dp,hist=fit(ref,cam,mode)
        np.savez_compressed(checkpoint,rotation=rv,delta=dp,history=hist)
    q=articulated(ref,ref.absolute_curve,mode,rv,dp)
    report=json.loads((BASE/'fit_summary.json').read_text(encoding='utf8'))
    checks=[]
    for step in range(4):
        bad=penetrating_times(ref,q,mode)
        if step and not len(bad):break
        if len(bad):
            knots=np.unique(np.r_[q.detail.seconds,bad])
            knots=knots[np.r_[True,np.diff(knots)>1.e-9]]
            q=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,
                                  JointRotationDetail(LEG,knots,q.detail._spline(knots)))
        q=contact_projection(ref,q,mode,report['joint']['stature_ratio'],preserve_bend=True)
        q,levels=ice(ref,q,mode,smooth_planes=False,check_solids=True)
        checks.append(dict(added_solid_times=len(bad),ice=levels))
        print('solid clearance',step,len(bad),flush=True)
    report.update(occlusion_parent=digest(BASE/'candidate.npz'),visible_parts_objective=np.asarray(hist).tolist(),
                  visible_part_anchors='visible_skate_input.py READINGS',clearance_iterations=checks)
    doc['single_programme_joint_trajectory']=report
    write(OUT/'source.json',doc)
    save(OUT,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(BASE/'trajectory.npz') as z:compact=dict(z)
    compact.update(position=q.position_controls,detail_vectors=q.detail.vectors,detail_seconds=q.detail.seconds,candidate_sha256=digest(OUT/'candidate.npz'))
    np.savez_compressed(OUT/'trajectory.npz',**compact)
    np.savez_compressed(OUT/'modes.npz',**mode)
    write(OUT/'fit_summary.json',report)


if __name__=='__main__':main()
