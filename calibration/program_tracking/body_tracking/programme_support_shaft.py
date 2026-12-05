"""Recover the support knee plane through a filmed turn with both skate poses fixed."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_ik import unit
from .programme_world_motion import ProgrammeMotion,make_quat


def section_x(hip,knee,ankle,y):
    other=np.where((y>=knee[...,1])[...,None],ankle,hip)
    dy=other[...,1]-knee[...,1]
    fraction=np.clip((y-knee[...,1])/np.where(abs(dy)>.01,dy,1.),0,1)
    return knee[...,0]+fraction*(other[...,0]-knee[...,0])


def balance_sit_spine(reg,out,path,reads,version):
    """Share axial rotation along the spine with the photographed chest and hips fixed."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_motion import quat_matrices
    doc,clock,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    spec=json.loads(reads.read_text(encoding='utf8'))
    np.testing.assert_array_equal(p['pts'],clock)
    if (str(p['pelvis_shaft_reads_sha256'])!=_sha256(reads) or
            doc['source']['sha256']!=spec['source_sha256']):raise ValueError('Wrong sit-spin source')
    result=p['local_quaternion'].copy();bones=[3,6,9];logs=[]
    for hold in spec['holds']:
        if not hold.get('resolved_free_sweep'):continue
        lo,hi=hold['range'];ii=np.flatnonzero((fn.times>=lo-.14)&(fn.times<=hi+.14))
        if not np.all(cam.shot_ids[ii]==hold['shot']):raise ValueError('Spine interval crosses a cut')
        local=torch.from_numpy(quat_matrices(result[ii][:,bones])).double()
        axes=torch.from_numpy(unit(np.diff(p['rest'][bones],axis=0))).double()
        gain=torch.from_numpy(ease(np.minimum(fn.times[ii]-fn.times[ii[0]],fn.times[ii[-1]]-fn.times[ii])/.14))
        angle=torch.nn.Parameter(torch.zeros((len(ii),2),dtype=torch.float64))
        opt=torch.optim.Adam([angle],lr=.028)
        def redistributed():
            twist=axis_angle_to_matrix((gain[:,None]*angle)[:,:,None]*axes)
            a,b=twist.unbind(1);l,m,h=local.unbind(1)
            return torch.stack((l@a,a.transpose(1,2)@m@b,b.transpose(1,2)@h),1)
        for epoch in range(180):
            shoulder_chain=redistributed()
            error=(shoulder_chain-torch.eye(3)).square().sum((-2,-1))
            step=shoulder_chain[:-1].transpose(-1,-2)@shoulder_chain[1:]
            loss=.60*error.mean()+.30*error.square().mean()+.35*(gain[:,None]*angle).square().mean()
            loss+=.18*(step-torch.eye(3)).square().mean()/.095**2
            loss+=.42*torch.diff(step,dim=0).square().mean()/.05**2
            opt.zero_grad();loss.backward();opt.step()
            if epoch in (100,145):opt.param_groups[0]['lr']*=.4
        new=make_quat(redistributed().detach().numpy());old=result[np.ix_(ii,bones)]
        result[np.ix_(ii,bones)]=np.where((old*new).sum(-1,keepdims=True)<0,-new,new)
        logs.append([int(clock[ii[0]]),int(clock[ii[-1]])])
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.with_name(version+'.npz');write_packet(dest,**dict(p,local_quaternion=result))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'sit_spine_distribution',reference=_sha256(path),source_reads=_sha256(reads),result=_sha256(dest),source_pts=logs)
    return dest


def fit(reg,out,path,reads,version,*,previous_reads=None):
    doc,pts,_,cam=calibration(reg);notes=json.loads(reads.read_text(encoding='utf8'))
    fn=ProgrammeMotion(path);p=fn.packet
    if notes['source_sha256']!=doc['source']['sha256'] or notes['time_base']!=p['time_base'].tolist():
        raise ValueError('Support sections belong to a different source')
    result=p['local_quaternion'].copy();scale=cam.info['metres_per_scene_unit']
    angles=np.linspace(-np.pi,np.pi,145,endpoint=False)
    angles-=angles[np.argmin(abs(angles))]
    holds=notes['holds']
    if previous_reads is not None:
        previous=json.loads(previous_reads.read_text(encoding='utf8'))
        if (previous['source_sha256']!=notes['source_sha256'] or previous['time_base']!=notes['time_base']
            or str(p['support_shaft_reads_sha256'])!=_sha256(previous_reads)
            or holds[:len(previous['holds'])]!=previous['holds']):
            raise ValueError('Previous photographed support sections differ from the fitted trajectory')
        holds=holds[len(previous['holds']):]
    for hold in holds:
        lo,hi=hold['range'];ix=np.flatnonzero((fn.times>=lo)&(fn.times<=hi));t=fn.times[ix]
        if not np.all(cam.shot_ids[ix]==hold['shot']):raise ValueError('Support range crosses a cut')
        foot=int(hold['side']=='right');a,k,b=1+foot,4+foot,7+foot
        state=fn(t);j=state['joints'];r=state['rotations']
        axis=unit(j[:,b]-j[:,a])
        turn=Rotation.from_rotvec((axis[:,None]*angles[None,:,None]).reshape(-1,3)).as_matrix().reshape(len(ix),-1,3,3)
        thigh=r[:,0,None].transpose(0,1,3,2)@turn@r[:,a,None]
        ankle=(turn@r[:,k,None]).transpose(0,1,3,2)@r[:,b,None]
        def quats(m):
            return Rotation.from_matrix(m.reshape(-1,3,3)).as_quat().reshape(len(ix),-1,4)
        qa,qh=quats(ankle),quats(thigh)
        angle=2*np.arccos(abs(qa[...,3]).clip(0,1))
        axial=qh[:,:,:3]@unit(p['rest'][k]-p['rest'][a])
        cost=(np.maximum(angle-1.05,0)/.20)**2+5*axial**2+.03*angles**2
        shift=(turn@(j[:,k]-j[:,a])[:,None,:,None]).squeeze(-1)
        uv=cam.project((j[:,a,None]+shift)/scale,ix)
        tips=cam.project(j[:,[a,b]]/scale,ix)
        fitrows=[s for s in hold['rows'] if s['role']=='fit']
        native=[s['pts'] for s in fitrows];sections=np.array([s['sections'] for s in fitrows])
        for section in sections.transpose(1,0,2):
            y,left,right=[np.interp(pts[ix],native,v)[:,None] for v in section.T]
            x=section_x(tips[:,0,None],uv,tips[:,1,None],y)
            cost+=((x-(left+right)/2)/10.)**2+(np.maximum(np.maximum(left-x,x-right),0)/3.5)**2
        # A matching world skate can hide a full inward rotation of the tibia.
        # Prefer a continuous orientation in the athlete's frame during the turn.
        penalty=(np.angle(np.exp(1j*(angles[:,None]-angles[None,:])))/.39)**2
        value=cost[0]+80*angles**2;back=[]
        for i in range(1,len(t)):
            transition=penalty+30*(1-abs(qa[i-1]@qa[i].T).clip(0,1))
            transition+=16*(1-abs(qh[i-1]@qh[i].T).clip(0,1))
            v=value[:,None]+transition;back.append(v.argmin(0));value=cost[i]+v.min(0)
        choice=[int(np.argmin(value+80*angles**2))]
        for prev in reversed(back):choice.append(prev[choice[-1]])
        phase=gaussian_filter1d(np.unwrap(angles[choice[::-1]]),1.05,mode='nearest')
        phase*=ease((t-t[0])/.1);end=2*np.pi*np.round(phase[-1]/(2*np.pi))
        phase=end+(phase-end)*ease((t[-1]-t)/.1)
        correction=Rotation.from_rotvec(axis*phase[:,None]).as_matrix()
        for bone,local in [(a,r[:,0].transpose(0,2,1)@correction@r[:,a]),
                           (b,(correction@r[:,k]).transpose(0,2,1)@r[:,b])]:
            q=make_quat(local);original=result[ix,bone]
            result[ix,bone]=np.where((q*original).sum(1,keepdims=True)<0,-q,q)
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=result,support_shaft_reads_sha256=_sha256(reads)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'filmed_support_leg_plane',source=_sha256(path),observations=_sha256(reads),path=str(dest),sha256=_sha256(dest))
    return dest


def refine_free_pass(reg,out,path,reads,version,window,*,surface_reference,leather_trace=None,pivot_at_spine=False):
    """Refit the sweeping free knee and leather together while the opposite skate supports."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.interpolate import PchipInterpolator
    from .programme_world_motion import quat_matrices,evaluate_fk
    rec,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    data=json.loads(reads.read_text(encoding='utf8'))
    if data['source_sha256']!=rec['source']['sha256'] or _sha256(reads)!=str(p['pelvis_shaft_reads_sha256']):
        raise ValueError('Wrong rotating free-leg observations')
    lo,hi=window
    hold,=[h for h in data['holds'] if h['range'][0]<=lo and h['range'][1]>=hi]
    free=int(hold['side']=='left');hip,knee,ankle=1+free,4+free,7+free
    support=2-free
    ids=np.flatnonzero((fn.times>=lo-.14)&(fn.times<=hi+.14));t=fn.times[ids]
    rows=sorted(hold['rows']+hold.get('free_boot_track',[]),key=lambda v:v['pts'])
    leather={}
    if leather_trace is not None:
        trace=json.loads(leather_trace.read_text(encoding='utf8'))
        if trace['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong leather photographs')
        name=('left','right')[free]+'_boot'
        leather={row['pts']:row['uv'][name] for action in trace['actions'] if action['form']=='sit_turn'
                 for row in action['rows'] if name in row['uv']}
    state=fn(t);j=state['joints'];r=state['rotations'];boot=state['skates'][:,free]
    with np.load(path.with_suffix('')/(hold['shot']+'.npz')) as z:
        ix=np.searchsorted(z['pts'],pts[ids]);np.testing.assert_array_equal(z['pts'][ix],pts[ids])
        native=np.stack((z['joint55_uv'][ix,knee],z['skate6_uv'][ix,free,:3].transpose(0,2,1)@[.12,.44,.44]),1)
        if pivot_at_spine:
            native=np.concatenate((native,z['joint55_uv'][ix][:,[support+3,0,15]]),axis=1)
            free_hip_uv=z['joint55_uv'][ix,hip]
    def T(x):return torch.as_tensor(x,dtype=torch.float64,device='cuda')
    def mv(mat,v):return (mat@v[...,None]).squeeze(-1)
    taper=T(ease((t-lo+.12)/.12)*ease((hi+.12-t)/.12))
    folded=quat_matrices(p['local_quaternion'][ids,knee])
    lower=T(folded);thigh=T(r[:,hip]);rest=p['rest']
    arm1=T(rest[knee]-rest[hip]);arm2=T(rest[ankle]-rest[knee])
    old_thigh=T(j[:,knee]-j[:,hip]);old_shin=T(j[:,ankle]-j[:,knee])
    centres=np.stack((j[:,knee],boot[:,:3].transpose(0,2,1)@[.12,.44,.44]),1)
    features=('free_knee','free_boot')
    if pivot_at_spine:
        centres=np.concatenate((centres,j[:,[support+3,0,15]]),axis=1)
        features+=('support_knee','pelvis','head')
    scale=cam.info['metres_per_scene_unit']
    _,jac=cam.with_jacobian(centres/scale,ids);jac=T(jac/scale)
    row_delay=T(cam.readout_times(ids)[:,None]*np.clip(native[:,:,1]/1079-.5,-.5,.5))
    image=T(native);goal=native.copy();confidence=np.zeros(native.shape[:2])
    for k,feature in enumerate(features):
        obs=[v for v in rows if feature in v and v['role']=='fit' and t[0]<=v['pts']/12800<=t[-1]]
        if len(obs)<2:raise ValueError('Missing free-leg material through pass')
        locations={v['pts']:v[feature] for v in obs}
        if feature=='free_boot':
            locations.update({k:v for k,v in leather.items() if t[0]<=k/12800<=t[-1]})
        stamps=sorted(locations);clock=np.array(stamps)/12800;xy=np.array([locations[v] for v in stamps])
        inside=(t>=clock.min())&(t<=clock.max())
        goal[inside,k]=PchipInterpolator(clock,xy)(t[inside])
        confidence[inside,k]=np.exp(-.5*(np.abs(t[inside,None]-clock).min(1)/.034)**2)
    goal=T(goal);seen=T(confidence)*taper[:,None]
    # The photographed boot rotations are retained in both legs.
    ini_flex=T(np.arctan2(folded[:,2,1],folded[:,1,1]))
    a=torch.nn.Parameter(T(np.zeros((len(ids),13 if pivot_at_spine else 7))));optimizer=torch.optim.Adam([a],lr=.014)
    pivot=3 if pivot_at_spine else support
    lateral=T(j[:,hip]-j[:,pivot]);body_arm=T(j[:,3]-j[:,pivot])
    root_arm=T(j[:,0]-j[:,pivot]);base_R=T(r[:,0])
    if pivot_at_spine:
        support_arm=T(j[:,support]-j[:,pivot]);support_span=T(j[:,support+6]-j[:,support])
        leg_a=np.linalg.norm(rest[support+3]-rest[support]);leg_b=np.linalg.norm(rest[support+6]-rest[support+3])
        limit=leg_a+leg_b;old_bend=T(j[:,support+3]-j[:,support])
        _,hip_jac=cam.with_jacobian(j[:,hip:hip+1]/scale,ids)
        hip_jac=T(hip_jac[:,0]/scale);hip_image=T(free_hip_uv)
        head_arm=T(j[:,15]-j[:,3])
        projected_length=T(np.linalg.norm(rest[knee]-rest[hip])*np.linalg.svd(hip_jac.cpu().numpy(),compute_uv=False)[:,0])
    _,body_jac=cam.with_jacobian(j[:,3:4]/scale,ids);body_jac=T(body_jac[:,0]/scale)
    sr=ProgrammeMotion(surface_reference)
    np.testing.assert_allclose(sr(t)['joints'],j,atol=1.e-7,rtol=0)
    contacts=[]
    with np.load(surface_reference.with_suffix('')/'surface_interior.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(surface_reference):raise ValueError('Stale actual skin witness')
        ii=z['frames'];parts=z['joint'];use=(ii>=ids[0])&(ii<=ids[-1])&np.isin(parts,[hip,knee,ankle]).any(1)
        if use.any():
            fi=ii[use]-ids[0];bn=parts[use];offs=z['offset'][use]
            orig=j[fi[:,None],bn]+(r[fi[:,None],bn]@offs[:,:,:,None]).squeeze(-1)
            normal=(r[fi,bn[:,1]]@z['normal'][use,:,None]).squeeze(-1)
            contacts=(fi,bn,T(offs),T(orig),T(normal))
    for step in range(300):
        change=taper[:,None]*a
        swivel=base_R@axis_angle_to_matrix(change[:,4:7])@base_R.transpose(1,2)
        dh=mv(swivel,lateral)-lateral
        ds=mv(swivel,body_arm)-body_arm
        if pivot_at_spine:
            planar=torch.cat((.20*change[:,8:10],0.*change[:,:1]),dim=1)
            dh=dh+planar;ds=ds+planar
        upper=thigh@axis_angle_to_matrix(change[:,:3])
        bend=axis_angle_to_matrix(change[:,3:4]*T([1.,0.,0.]))
        shin=upper@lower@bend
        dk=dh+mv(upper,arm1.expand(len(t),3))-old_thigh
        da=dk+mv(shin,arm2.expand(len(t),3))-old_shin
        move=torch.stack((dk,da),1)
        if pivot_at_spine:
            shift=mv(swivel,support_arm)-support_arm+planar
            reach=support_span-shift
            distance=reach.norm(dim=1).clamp_min(.001);axis=reach/distance[:,None]
            along=(leg_a**2+distance**2-leg_b**2)/(2*distance)
            pole=old_bend-shift
            pole=torch.nn.functional.normalize(pole-axis*(pole*axis).sum(1,keepdim=True),dim=1)
            pole=mv(axis_angle_to_matrix(axis*change[:,7:8]),pole)
            knee_pos=shift+axis*along[:,None]+pole*((leg_a**2-along.square()).clamp_min(1e-8).sqrt())[:,None]
            root_shift=mv(swivel,root_arm)-root_arm+planar
            torso=base_R@axis_angle_to_matrix(change[:,10:13])@base_R.transpose(1,2)
            head_shift=planar+mv(torso,head_arm)-head_arm
            move=torch.cat((move,torch.stack((knee_pos-old_bend,root_shift,head_shift),1)),1)
        vel=torch.gradient(move,spacing=(.02,),dim=(0,))[0]
        projected=image+mv(jac,move+vel*row_delay[:,:,None])
        error=(projected-goal).square().sum(2)
        loss=(seen*(torch.sqrt(1+error/16)-1)).sum()/seen.sum()
        loss+=(.035 if pivot_at_spine else .15)*(mv(body_jac,ds)/4.).square().mean()+.05*(ds/.014).square().mean()
        if pivot_at_spine:
            # Both hips can move under a photographed torso. A bent support
            # leg absorbs the movement while its skate keeps its world pose.
            loss+=.05*(shift/.045).square().mean()+2.*(torch.relu(reach.norm(dim=1)-limit+.002)/.004).square().mean()
            loss+=.65*(seen*error/6.**2).sum()/seen.sum()
            # A knee outside the thigh's projected reach cannot be recovered
            # by bending the knee harder. Move the hip under the torso.
            required=(hip_image+mv(hip_jac,dh)-goal[:,0]).norm(dim=1)
            loss+=3*(seen[:,0]*(torch.relu(required-projected_length+2.)/3.).square()).sum()/seen[:,0].sum().clamp_min(1.)
            loss+=1.8*(seen[:,:2]*error[:,:2]/5.**2).sum()/seen[:,:2].sum()
            ankle_local=shin.transpose(1,2)@T(r[:,ankle])
            cosine=((ankle_local.diagonal(dim1=1,dim2=2).sum(1)-1)*.5).clamp(-1.,1.)
            loss+=3*(torch.relu(-.30-cosine)/.12).square().mean()
        loss+=.11*(change.square().mean()/.16**2+torch.diff(change,n=2,dim=0).square().mean()/.045**2)
        loss+=.11*torch.diff(move,n=2,dim=0).square().sum(2).mean()/.004**2
        loss+=.36*(torch.relu(-ini_flex-change[:,3]).square()/.015**2).mean()
        if len(contacts):
            fi,bn,offset,orig,normal=contacts
            pos=orig.clone()
            for joint,rotation,delta in ((hip,upper,dh),(knee,shin,dk),(ankle,T(r[:,ankle]),da)):
                for side in (0,1):
                    sel=bn[:,side]==joint;f=fi[sel]
                    pos[sel,side]=T(j[f,joint])+delta[f]+mv(rotation[f],offset[sel,side])
            delta=((pos[:,0]-pos[:,1]-orig[:,0]+orig[:,1])*normal).sum(1)
            loss+=.7*(torch.relu(-delta-.001).square()/.003**2).mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step in (155,240):optimizer.param_groups[0]['lr']*=.35
    q=p['local_quaternion'].copy()
    upper=upper.detach().cpu().numpy();shin=shin.detach().cpu().numpy()
    new_pelvis=(swivel@base_R).detach().cpu().numpy()
    inv=new_pelvis.transpose(0,2,1)
    chest=torso.detach().cpu().numpy()@r[:,3] if pivot_at_spine else r[:,3]
    local=np.stack((new_pelvis,inv@r[:,support],inv@chest,inv@upper,upper.transpose(0,2,1)@shin,shin.transpose(0,2,1)@r[:,ankle]),1)
    active=ids[taper.cpu().numpy()>0]
    slots=np.ix_(active,[0,support,3,hip,knee,ankle]);old=q[slots];new=make_quat(local[active-ids[0]])
    q[slots]=np.where(np.sum(new*old,axis=-1,keepdims=True)<0,-new,new)
    root=p['pelvis_world_m'].copy()
    root[ids]+=(mv(swivel,root_arm)-root_arm).detach().cpu().numpy()
    if pivot_at_spine:
        from .programme_world_ik import basis,swing,unit
        knee_s,ankle_s=support+3,support+6
        translation=planar.detach().cpu().numpy();root[ids]+=translation
        hip_s=j[:,pivot]+(swivel.detach().cpu().numpy()@(j[:,support]-j[:,pivot])[:,:,None]).squeeze(-1)+translation
        direction=j[:,ankle_s]-hip_s;length=np.linalg.norm(direction,axis=1)
        axis=unit(direction);thigh=j[:,knee_s]-j[:,support];calf=j[:,ankle_s]-j[:,knee_s]
        l1=np.linalg.norm(thigh,axis=1);l2=np.linalg.norm(calf,axis=1)
        if np.any((length>=l1+l2)|(length<=abs(l1-l2))):raise ValueError('Supporting ankle exceeds leg reach')
        along=(l1*l1+length*length-l2*l2)/(2*length)
        pole=j[:,knee_s]-hip_s
        pole=unit(pole-axis*np.sum(pole*axis,axis=1,keepdims=True))
        pole=Rotation.from_rotvec(axis*change[:,7:8].detach().cpu().numpy()).apply(pole)
        middle=hip_s+axis*along[:,None]+pole*np.sqrt(np.maximum(0,l1*l1-along*along))[:,None]
        first=middle-hip_s;second=j[:,ankle_s]-middle
        up=basis(first,second)@basis(thigh,calf).transpose(0,2,1)@r[:,support]
        # Rotate the shank around the existing bend axis to preserve the hinge.
        turn=up@r[:,support].transpose(0,2,1)
        low=swing((turn@calf[:,:,None]).squeeze(-1),second)@turn@r[:,knee_s]
        rotations=np.stack((inv@up,up.transpose(0,2,1)@low,low.transpose(0,2,1)@r[:,ankle_s]),1)
        slots=np.ix_(active,[support,knee_s,ankle_s])
        rot=make_quat(rotations[active-ids[0]]);prior=q[slots]
        q[slots]=np.where(np.sum(rot*prior,axis=-1,keepdims=True)<0,-rot,rot)
    _,_,_,com=evaluate_fk(root[ids],quat_matrices(q[ids]),p,p['mount_local_m'])
    root[ids,2]+=state['com'][:,2]-com[:,2]
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=q))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'free_leg_sweep_pass',parent=_sha256(path),parameter_sha256=_sha256(dest),window=window)
    return dest


def align_free_boot_below_knee(reg,out,path,reads,version,window):
    """Fit the lower boot to the film while retaining the recovered free-knee path."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import least_squares
    from .programme_world_motion import quat_matrices
    rec,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    lo,hi=window;notes=json.loads(reads.read_text(encoding='utf8'))
    if notes['source_sha256']!=rec['source']['sha256'] or _sha256(reads)!=str(p['pelvis_shaft_reads_sha256']):
        raise ValueError('Wrong source observations for the sweeping boot')
    hold,=[v for v in notes['holds'] if v['range'][0]<=lo and hi<=v['range'][1]]
    free=int(hold['side']=='left');hip,knee,ankle=1+free,4+free,7+free
    idx=np.flatnonzero((fn.times>=lo-.11)&(fn.times<=hi+.11));t=fn.times[idx]
    st=fn(t);j=st['joints'];r=st['rotations'];gear=st['skates'][:,free]
    with np.load(path.with_suffix('')/(hold['shot']+'.npz')) as z:
        ix=np.searchsorted(z['pts'],pts[idx]);np.testing.assert_array_equal(z['pts'][ix],pts[idx])
        uv=z['skate6_uv'][ix,free,:3].transpose(0,2,1)@[.12,.44,.44]
    marks={row['pts']:row['free_boot'] for row in hold['rows']+hold.get('free_boot_track',[])
           if row['role']=='fit' and 'free_boot' in row and lo-.10<=row['pts']/12800<=hi+.10}
    times=sorted(marks);knots=np.array(times)/12800
    if len(times)<4:raise ValueError('Insufficient lower-leather exposures for the turn')
    target=CubicSpline(knots,[marks[k] for k in times],bc_type='natural')(t.clip(knots[0],knots[-1]))
    w=ease((t-lo+.09)/.09)*ease((hi+.09-t)/.09)
    confidence=w*((knots[0]-1e-8<=t)&(t<=knots[-1]+1e-8))
    scale=cam.info['metres_per_scene_unit']
    centre=gear[:,:3].transpose(0,2,1)@[.12,.44,.44]
    _,jac=cam.with_jacobian(centre[:,None]/scale,idx);jac=jac[:,0]/scale
    timing=cam.readout_times(idx)*(uv[:,1]/1079-.5).clip(-.5,.5)
    thigh=unit(j[:,knee]-j[:,hip]);shin=j[:,ankle]-j[:,knee]
    knee_local=quat_matrices(p['local_quaternion'][idx,knee])
    flex=np.arctan2(knee_local[:,2,1],knee_local[:,1,1])
    def pose(x):
        a=x.reshape(-1,2)*w[:,None]
        swivel=Rotation.from_rotvec(thigh*a[:,:1]).as_matrix()
        hinge=Rotation.from_rotvec(a[:,1:2]*[1.,0.,0.]).as_matrix()
        up=swivel@r[:,hip];down=up@knee_local@hinge
        delta=((down@r[:,knee].transpose(0,2,1))@shin[:,:,None]).squeeze(-1)-shin
        return a,up,down,delta
    def objective(x):
        a,up,down,delta=pose(x)
        screen=uv+(jac@(delta+timing[:,None]*np.gradient(delta,t,axis=0))[:,:,None]).squeeze(-1)
        ankle_angle=Rotation.from_matrix(down.transpose(0,2,1)@r[:,ankle]).magnitude()
        return np.concatenate((((screen-target)*confidence[:,None]/2.8).ravel(),
               (a/[.28,.37]).ravel(),(np.diff(a,n=2,axis=0)/.045).ravel(),
               (np.diff(delta,n=2,axis=0)/.004).ravel(), np.maximum(0,-flex-a[:,1])/.01,
               np.maximum(0,ankle_angle-np.deg2rad(110.))/.045))
    sol=least_squares(objective,np.zeros(len(t)*2),bounds=(-.65,.65),loss='soft_l1',max_nfev=60)
    _,up,down,_=pose(sol.x)
    mats=np.stack((r[:,0].transpose(0,2,1)@up,up.transpose(0,2,1)@down,down.transpose(0,2,1)@r[:,ankle]),1)
    use=np.flatnonzero(w>0);slots=np.ix_(idx[use],[hip,knee,ankle]);q=p['local_quaternion'].copy()
    fresh=make_quat(mats[use]);q[slots]=np.where((q[slots]*fresh).sum(2,keepdims=True)<0,-fresh,fresh)
    dest=path.with_name(version+'.npz');write_packet(dest,**dict(p,local_quaternion=q))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'align_free_boot_below_knee',path=str(dest),parent=_sha256(path),window=window,reads=_sha256(reads))
    return dest


def review(reference,candidate,reads):
    from .programme_world_player import dump
    notes=json.loads(reads.read_text(encoding='utf8'))
    stats=[]
    for hold in notes['holds']:
        side=int(hold['side']=='right');a,k,b=1+side,4+side,7+side
        row=dict(side=hold['side'],range=hold['range'])
        for name,path in [('before',reference),('after',candidate)]:
            fn=ProgrammeMotion(path)
            digest_field='pelvis_shaft_reads_sha256' if 'pelvis' in hold['rows'][0] else 'support_shaft_reads_sha256'
            if (str(fn.packet['source_sha256'])!=notes['source_sha256']
                    or (name=='after' and str(fn.packet[digest_field])!=_sha256(reads))):
                raise ValueError('Wrong support shaft registration')
            ix=(fn.times>=hold['range'][0])&(fn.times<=hold['range'][1]);err=[]
            body={key:[] for key in ('pelvis','head','free_knee','free_boot','support_knee')}
            with np.load(path.with_suffix('')/(hold['shot']+'.npz')) as z:
                for s in hold['rows']+hold.get('free_boot_track',[]):
                    if s['role']!='check':continue
                    i=np.searchsorted(z['pts'],s['pts'])
                    if z['pts'][i]!=s['pts']:raise ValueError('Missing source exposure')
                    uv=z['joint55_uv'][i]
                    for key,joint in [('pelvis',0),('head',15),('free_knee',5-side),('support_knee',4+side)]:
                        if key in s:body[key].append(float(np.linalg.norm(uv[joint]-s[key])))
                    if 'free_boot' in s:
                        boot=z['skate6_uv'][i,1-side,:3]
                        centre=.12*boot[0]+.44*(boot[1]+boot[2])
                        body['free_boot'].append(float(np.linalg.norm(centre-s['free_boot'])))
                    for y,left,right in s.get('sections',[]):
                        err.append(abs(section_x(uv[a],uv[k],uv[b],y)-(left+right)/2))
            angle=np.degrees(Rotation.from_quat(fn.packet['local_quaternion'][ix,b]).magnitude())
            row[name]=dict(section_count=len(err),median_px=float(np.median(err)) if err else None,
                           max_px=float(max(err)) if err else None,
                           max_ankle_deg=float(angle.max()),over_135=int((angle>135).sum()))
            for key,dist in body.items():
                if dist:row[name][key+'_px']=dict(n=len(dist),median=float(np.median(dist)),maximum=max(dist))
        stats.append(row)
    report=dict(source_sha256=notes['source_sha256'],reads_sha256=_sha256(reads),parameter_sha256=_sha256(candidate),
                reference_sha256=_sha256(reference),holds=stats)
    file='pelvis_shaft_review.json' if 'pelvis' in notes['holds'][0]['rows'][0] else 'support_shaft_review.json'
    dump(candidate.with_suffix('')/file,report)
    return report


def fit_pelvis(reg,out,path,reads,version,*,previous_reads=None,refine_last=False,witness_paths=()):
    """Fit the filmed pelvis and support; allow the observed free skate to follow its own track."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix,matrix_to_quaternion,quaternion_to_matrix
    doc,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    notes=json.loads(reads.read_text(encoding='utf8'))
    if notes['source_sha256']!=doc['source']['sha256'] or notes['time_base']!=p['time_base'].tolist():
        raise ValueError('Different film or clock for rotating pelvis')
    result=p['local_quaternion'].copy();root=p['pelvis_world_m'].copy()
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float64)
    def normalized(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-10)
    def cross(x,y):return torch.linalg.cross(x,y,dim=-1)
    def apply(R,x):return (R@x[...,None]).squeeze(-1)
    def frame(direction,plane):
        direction=normalized(direction)
        return torch.stack((direction,normalized(cross(plane,direction)),plane),-1)
    stats=[]
    holds=notes['holds']
    if previous_reads is not None:
        previous=json.loads(previous_reads.read_text(encoding='utf8'))
        prefix=previous['holds'][:-1] if refine_last else previous['holds']
        if (previous['source_sha256']!=notes['source_sha256'] or previous['time_base']!=notes['time_base']
            or str(p['pelvis_shaft_reads_sha256'])!=_sha256(previous_reads) or holds[:len(prefix)]!=prefix):
            raise ValueError('Rotating pelvis source sections differ from the previous fit')
        holds=holds[len(prefix):]
        if refine_last and (not holds or any(holds[0][key]!=previous['holds'][-1][key] for key in ('shot','side','range'))):
            raise ValueError('Refinement targets a different support interval')
    for hold in holds:
        lo,hi=hold['range'];ii=np.flatnonzero((fn.times>=lo)&(fn.times<=hi));t=fn.times[ii];n=len(t)
        if not np.all(cam.shot_ids[ii]==hold['shot']):raise ValueError('Split hold across camera cut')
        state=fn(t);j=T(state['joints']);r=T(state['rotations'])
        side=int(hold['side']=='right');legs=[1,2];knees=[4,5];ankles=[7,8]
        scale=cam.info['metres_per_scene_unit'];dt=float(np.median(np.diff(t)))
        native_uv,native_jac=cam.with_jacobian(state['joints']/scale,ii)
        K=T(native_jac/scale);uv0=T(native_uv)
        readout=T((np.clip(native_uv[:,:,1]/1079.-.5,-.5,.5)*cam.readout_times(ii)[:,None])[:,:,None])
        upper=j[:,knees]-j[:,legs];lower=j[:,ankles]-j[:,knees]
        length1=upper.norm(dim=-1);length2=lower.norm(dim=-1)
        old_axis=normalized(j[:,ankles]-j[:,legs]);plane0=normalized(cross(upper,lower))
        guide=normalized(upper-old_axis*(upper*old_axis).sum(-1,keepdim=True))
        upper_frame=frame(upper,plane0);lower_frame=frame(lower,plane0)
        barriers=[]
        for other in witness_paths:
            with np.load(other.with_suffix('')/'surface_interior.npz') as z:
                if str(z['parameter_sha256'])!=_sha256(other):raise ValueError('Stale posed surface witnesses')
                chosen=(z['frames']>=ii[0])&(z['frames']<=ii[-1])&(z['gap']<-.009)
                if not chosen.any():continue
                ref=ProgrammeMotion(other)
                np.testing.assert_array_equal(ref.packet['pts'],pts)
                np.testing.assert_array_equal(ref.packet['source_sha256'],p['source_sha256'])
                fi=z['frames'][chosen]-ii[0];bn=z['joint'][chosen]
                barriers.append((fi,bn,T(z['offset'][chosen]),T(z['normal'][chosen])))
        mass_ids=p['mass_ids'];mass=T(p['mass_fraction']);offset=T(p['mass_offsets'])
        old_com=T(state['com']);old_c=old_com-old_com[:1]
        gate=T(ease(np.minimum(t-t[0],t[-1]-t)/.15))
        has_free=any('free_boot' in row for row in hold['rows'])
        smooth_sit=hold.get('resolved_free_sweep',False)
        if smooth_sit:
            knots=np.arange(-3,n+4,2)
            basis=np.exp(-.5*((np.arange(n)[:,None]-knots)/1.55)**2)
            basis=T(basis/basis.sum(1,keepdims=True))
        optvar=torch.nn.Parameter(T(np.zeros((len(knots) if smooth_sit else n,14 if has_free else 11))))
        opt=torch.optim.Adam([optvar],lr=.041)
        rows=[o for o in hold['rows'] if o['role']=='fit']
        ix=np.searchsorted(pts[ii],[o['pts'] for o in rows])
        section_ids=[];section_values=[]
        for i,o in zip(ix,rows):
            for section in o['sections']:
                section_ids.append(i);section_values.append(section)
        sections=T(section_values)
        head=[o for o in rows if 'head' in o];hx=np.searchsorted(pts[ii],[o['pts'] for o in head])
        free=1-side
        gear=state['skates'][:,free,:3]
        boot0=.12*gear[:,0]+.44*(gear[:,1]+gear[:,2])
        boot_uv,boot_jac=cam.with_jacobian(boot0[:,None]/scale,ii)
        boot_uv=T(boot_uv[:,0]);boot_jac=T(boot_jac[:,0]/scale)
        if hold.get('free_boot_track'):
            from .rebuild_exposure_body import moving_projection
            tau=cam.readout_times(ii)
            exposures=np.stack([fn(t+tau*k)['skates'][:,free,:3] for k in (-.5,0.,.5)],1)
            native_boot=T(moving_projection(cam,exposures/scale,ii)['uv'])
            _,gear_jac=cam.with_jacobian(gear/scale,ii)
            gear_jac=T(gear_jac/scale)
            gear_time=T(tau)[:,None]*(native_boot[:,:,1]/1079.-.5).clamp(-.5,.5)
        def samples(field):
            selected=[o for o in rows if field in o]
            if field=='free_boot':
                selected+= [o for o in hold.get('free_boot_track',[]) if o['role']=='fit']
                selected.sort(key=lambda o:o['pts'])
            return np.searchsorted(pts[ii],[o['pts'] for o in selected]),T([o[field] for o in selected])
        boot_ix,boots=samples('free_boot');knee_ix,free_knees=samples('free_knee')
        support_ix,support_knees=samples('support_knee')
        if hold.get('low_sit') and len(boot_ix)>=4:
            from scipy.interpolate import Akima1DInterpolator
            sweep_ix=np.arange(boot_ix[0],boot_ix[-1]+1)
            sweep_boot=T(Akima1DInterpolator(t[boot_ix],boots.cpu().numpy(),axis=0)(t[sweep_ix]))
        if hold.get('low_sit') and len(support_ix)>=2:
            knee_span=np.arange(support_ix[0],support_ix[-1]+1)
            knee_trace=T(np.column_stack([np.interp(t[knee_span],t[support_ix],v) for v in support_knees.cpu().numpy().T]))
        stamps=np.array([o['pts'] for o in rows]);observed=np.array([o['pelvis'] for o in rows])
        pelvis_trace=T(np.column_stack([np.interp(pts[ii],stamps,v) for v in observed.T]))
        observed_period=T(ease((pts[ii]-stamps[0])/512)*ease((stamps[-1]-pts[ii])/512))
        upper_ids=[u for u in range(3,55) if u not in [4,5,7,8,10,11]]
        midpoint=fn((t[:-1]+t[1:])*.5)
        ref_boot=T(midpoint['skates']);ref_com=T(midpoint['com'])
        native_q=T(p['local_quaternion'][ii,:22][:,:,[3,0,1,2]])
        if smooth_sit:
            joint_ids=[0,1,2,3,4,5,7,8]
            source_step=torch.diff(native_q[:,joint_ids],dim=0).norm(dim=2)
            free_bend=torch.acos((normalized(upper[:,free])*normalized(lower[:,free])).sum(1).clamp(-1.+1.e-7,1.-1.e-7))
            minimum_bend=(free_bend-.14).clamp_min(.04)
            free_reach=(length1[:,free].square()+length2[:,free].square()+
                        2*length1[:,free]*length2[:,free]*minimum_bend.cos()).sqrt()
        parent=p['parents'];levels=[[1,2,3],[4,5,6],[7,8,9],[10,11,12,13,14],[15,16,17],[18,19],[20,21]]
        rest=T(p['rest'][:22])
        def between(jj,rr):
            ids=[0,1,2,3,4,5,7,8]
            local=rr[:,parent[ids[1:]]].transpose(-1,-2)@rr[:,ids[1:]]
            selected=matrix_to_quaternion(torch.cat((rr[:,:1],local),1))
            selected=torch.where((selected*native_q[:,ids]).sum(-1,keepdim=True)<0,-selected,selected)
            qs=native_q.clone();qs[:,ids]=selected
            tangent=torch.gradient(qs,spacing=(dt,),dim=(0,))[0]
            tangent=tangent-qs*(qs*tangent).sum(-1,keepdim=True)
            mid=.5*(qs[:-1]+qs[1:])+dt*.125*(tangent[:-1]-tangent[1:])
            rot=quaternion_to_matrix(mid)
            root_t=jj[:,0];vel=torch.gradient(root_t,spacing=(dt,),dim=(0,))[0]
            positions=[None]*22;rotations=[None]*22
            positions[0]=.5*(root_t[:-1]+root_t[1:])+dt*.125*(vel[:-1]-vel[1:]);rotations[0]=rot[:,0]
            for level in levels:
                pp=parent[level];pr=torch.stack([rotations[b] for b in pp],1)
                pos=torch.stack([positions[b] for b in pp],1)+apply(pr,rest[level]-rest[pp]);world=pr@rot[:,level]
                for k,b in enumerate(level):positions[b]=pos[:,k];rotations[b]=world[:,k]
            jmid=torch.stack(positions,1);Rmid=torch.stack(rotations,1)
            gmid=jmid[:,ankles,None]+apply(Rmid[:,ankles,None],T(p['mount_local_m']))
            cmid=((jmid[:,mass_ids]+apply(Rmid[:,mass_ids],offset))*mass[None,:,None]).sum(1)
            return gmid,cmid,selected
        def pose():
            par=torch.tanh(basis@optvar if smooth_sit else optvar)*gate[:,None]
            rot=r[:,0]@axis_angle_to_matrix(par[:,:3]*(.85 if hold.get('low_sit') else .55))
            torso_turn=axis_angle_to_matrix(par[:,3:6]*.20)
            origin=j[:,3]+par[:,6:9]*(.20 if has_free else .105)-apply(rot,T(p['rest'][3]-p['rest'][0]))
            hips=origin[:,None]+apply(rot[:,None],T(p['rest'][legs]-p['rest'][0]))
            target=j[:,ankles].clone()
            if has_free:target[:,free]=target[:,free]+.19*par[:,11:14]
            # Limit the common pelvis translation to the intersection of the
            # two leg reach volumes. This retains the measured boot positions.
            for _ in range(6):
                for foot in (0,1):
                    back=hips[:,foot]-target[:,foot]
                    limit=free_reach if smooth_sit and foot==free else length1[:,foot]+length2[:,foot]
                    excess=torch.relu(back.norm(dim=1)-limit+1.e-8)
                    shift=normalized(back)*excess[:,None]
                    origin=origin-shift;hips=hips-shift[:,None]
            axis=normalized(target-hips);reach=(target-hips).norm(dim=-1)
            along=(length1.square()-length2.square()+reach.square())/(2*reach)
            radius=torch.sqrt(torch.clamp(length1.square()-along.square(),min=1.e-12))
            bend=normalized(guide-axis*(guide*axis).sum(-1,keepdim=True))
            swivel=par[:,9:11]*(1.55 if hold.get('low_sit') else .87)
            bend=bend*swivel.cos()[...,None]+cross(axis,bend)*swivel.sin()[...,None]
            newk=hips+axis*along[...,None]+bend*radius[...,None]
            up=newk-hips;down=target-newk
            plane=normalized(cross(bend,axis)) if smooth_sit else normalized(cross(up,down))
            thigh=frame(up,plane)@upper_frame.transpose(-1,-2)@r[:,legs]
            shin=frame(down,plane)@lower_frame.transpose(-1,-2)@r[:,knees]
            # The lumbar orientation remains independent of pelvic tilt.
            s1=origin+apply(rot,T(p['rest'][3]-p['rest'][0]))
            jj=j.clone();rr=r.clone()
            jj[:,0]=origin;rr[:,0]=rot
            jj[:,legs]=hips;jj[:,knees]=newk;rr[:,legs]=thigh;rr[:,knees]=shin
            jj[:,ankles]=target;jj[:,[10,11]]=j[:,[10,11]]+target-j[:,ankles]
            jj[:,upper_ids]=s1[:,None]+apply(torso_turn[:,None],j[:,upper_ids]-j[:,3,None])
            rr[:,upper_ids]=torso_turn[:,None]@r[:,upper_ids]
            diff=jj-j;uv=uv0+apply(K,diff+torch.gradient(diff,spacing=(dt,),dim=(0,))[0]*readout)
            com=((jj[:,mass_ids]+apply(rr[:,mass_ids],offset))*mass[None,:,None]).sum(1)
            return par,jj,rr,uv,com,reach
        for epoch in range(250):
            par,jj,rr,uv,com,reach=pose();k=uv[section_ids,4+side];ank=uv[section_ids,7+side];hip=uv[section_ids,1+side]
            def robust(x):return (torch.sqrt(1+x.square())-1).mean()
            loss=0.
            if barriers:
                # Keep the photographed knee route as the two thighs pass.
                # The free boot can change depth along its camera ray.
                for fi,bones,off,norm in barriers:
                    axes=rr[fi[:,None],bones]
                    pts3=jj[fi[:,None],bones]+apply(axes,off)
                    signed=((pts3[:,0]-pts3[:,1])*apply(axes[:,1],norm)).sum(1)
                    intrusion=torch.relu(-.009-signed)/.014
                    loss+=6.*intrusion.square().mean()+2.*intrusion.square().amax()
                keep=[4,5,7+side,15,18,20]
                loss+=.85*((uv[:,keep]-uv0[:,keep])/7.).square().mean()
                loss+=.35*(torch.relu((uv[:,keep]-uv0[:,keep]).norm(dim=2)-9.)/7.).square().amax()
            if len(sections):
                y,left,right=sections.unbind(1);other=torch.where((y>=k[:,1])[:,None],ank,hip);dy=other[:,1]-k[:,1]
                x=k[:,0]+((y-k[:,1])/torch.where(abs(dy)>.01,dy,1.)).clamp(0,1)*(other[:,0]-k[:,0])
                loss+=(len(sections)/len(rows))*(3*robust((x-(left+right)/2)/6.)+1.8*robust(torch.relu(torch.maximum(left-x,x-right))/3.))
            if len(support_ix):loss+=3.5*robust((uv[support_ix,4+side]-support_knees)/8.)
            pelvis_error=uv[ix,0]-T([o['pelvis'] for o in rows])
            loss+=2.4*robust(pelvis_error/14.)+.65*(pelvis_error/19.).square().mean()
            if head:loss+=1.4*robust((uv[hx,15]-T([o['head'] for o in head]))/15.)
            if hold.get('low_sit'):
                # The support knee passes under the skater as she turns. Its
                # photographed side and the head position constrain the pelvis
                # independently of the lower-leather track.
                loss+=2.0*(torch.relu(pelvis_error.abs()-9.)/8.).square().mean()
                if head:
                    head_error=uv[hx,15]-T([o['head'] for o in head])
                    loss+=1.8*(torch.relu(head_error.abs()-5.)/7.).square().mean()
                if len(support_ix):
                    knee_error=uv[support_ix,4+side]-support_knees
                    loss+=2.5*(torch.relu(knee_error.abs()-5.)/6.).square().mean()
                if len(support_ix)>=2:
                    loss+=3.2*((uv[knee_span,4+side]-knee_trace)/6.).square().mean()
            free_move=jj[:,7+free]-j[:,7+free]
            if has_free:
                loss+=2.6*(observed_period[:,None]*((uv[:,0]-pelvis_trace)/13.).square()).mean()
                bv=boot_uv+apply(boot_jac,free_move)
                if hold.get('free_boot_track'):
                    velocity=torch.gradient(free_move,spacing=(dt,),dim=0)[0]
                    delta=free_move[:,None]+velocity[:,None]*gear_time[:,:,None]
                    visible=native_boot+apply(gear_jac,delta)
                    bv=.12*visible[:,0]+.44*(visible[:,1]+visible[:,2])
                loss+=3.8*robust((bv[boot_ix]-boots)/7.)+.65*((bv[boot_ix]-boots)/16.).square().mean()
                if hold.get('low_sit'):
                    loss+=4.*((bv[boot_ix]-boots)/5.).square().mean()
                    if len(boot_ix)>=4:
                        loss+=2.5*((bv[sweep_ix]-sweep_boot)/5.).square().mean()
                if len(knee_ix):loss+=2.8*robust((uv[knee_ix,4+free]-free_knees)/10.)
                if hold.get('grasp')=='free_boot':
                    # The high boot stays in the skater's hands during the catch.
                    wrists=jj[:,[20,21]]-j[:,[20,21]]
                    nearest=(j[:,[20,21]]-j[:,7+free,None]).norm(dim=2).argmin(1)
                    loss+=.8*((free_move-wrists[torch.arange(n,device='cuda'),nearest])/.038).square().mean()
            delta=com-old_com
            motion_weight=.32 if hold.get('low_sit') else 1.
            loss+=motion_weight*(.36*(delta/.026).square().mean()+.7*(torch.diff(delta,n=2,dim=0)/.00055).square().mean())
            gmid,cmid,qs=between(jj,rr)
            if smooth_sit:
                # During the side-on sweep the filmed free leg extends before
                # folding on exit. Moving the ankle along the camera ray can
                # otherwise conceal a deeply bent knee on the same boot pixels.
                v=normalized(jj[:,4+free]-jj[:,1+free]);w=normalized(jj[:,7+free]-jj[:,4+free])
                bend=torch.acos((v*w).sum(1).clamp(-1.+1.e-7,1.-1.e-7))
                loss+=5.0*(torch.relu((bend-free_bend).abs()-.14)/.09).square().mean()
                step_q=torch.diff(qs,dim=0)
                excess=torch.relu(step_q.norm(dim=2)-source_step-.025)
                loss+=6.*(excess/.032).square().mean()+1.2*(excess/.032).square().amax()
                loss+=4.*(torch.diff(step_q,dim=0)/.042).square().mean()
            mid_boot=ref_boot.clone()
            if has_free:
                speed=torch.gradient(free_move,spacing=(dt,),dim=(0,))[0]
                shift=.5*(free_move[:-1]+free_move[1:])+dt*.125*(speed[:-1]-speed[1:])
                mid_boot[:,free]=mid_boot[:,free]+shift[:,None]
            loss+=2.*((gmid-mid_boot)/.0018).square().mean()
            mid_delta=cmid-ref_com
            dense=torch.cat((torch.stack((delta[:-1],mid_delta),1).flatten(0,1),delta[-1:]))
            loss+=motion_weight*.6*(torch.diff(dense,n=2,dim=0)/.00023).square().mean()
            loss+=.40*(torch.diff(qs,n=2,dim=0)/.032).square().mean()
            az=torch.diff(old_c[:,2]+delta[:,2],n=2)/dt**2
            loss+=.5*torch.relu(-9.80665-az).square().mean()
            loss+=.18*par.square().mean()+1.5*(torch.diff(par,n=2,dim=0)/.077).square().mean()
            # Straight support is visible throughout both rotations. The free knee
            # remains unconstrained apart from its photographed catch and endpoints.
            length=length1[:,side]+length2[:,side]
            if not hold.get('low_sit'):
                loss+=.9*(gate*torch.relu(length-reach[:,side]-.024).square()).mean()/.028**2
            rel=rr[:,knees].transpose(-1,-2)@rr[:,ankles]
            cos=(rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2
            loss+=4*(gate*torch.relu(.34-cos[:,side]).square()).mean()
            opt.zero_grad();loss.backward();opt.step()
            if epoch in (125,181,220):opt.param_groups[0]['lr']*=.48
        _,jj,rr,_,_,_=pose();rot=rr.detach().cpu().numpy();xyz=jj.detach().cpu().numpy()
        ids=[0,1,2,3,4,5,7,8]
        for bone in ids:
            local=rot[:,bone] if bone==0 else rot[:,p['parents'][bone]].transpose(0,2,1)@rot[:,bone]
            qq=make_quat(local);old=result[ii,bone]
            result[ii,bone]=np.where((qq*old).sum(1,keepdims=True)<0,-qq,qq)
        root[ii]=xyz[:,0]
        stats.append([float(t[0]),float(t[-1])])
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=result,pelvis_world_m=root,pelvis_shaft_reads_sha256=_sha256(reads)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'source_pelvis_support_leg',reference=_sha256(path),observations=_sha256(reads),windows=stats,
        path=str(dest),sha256=_sha256(dest))
    return dest
