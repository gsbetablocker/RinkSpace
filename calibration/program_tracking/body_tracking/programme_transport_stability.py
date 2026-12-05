"""Transport leg bending planes on the athlete's pelvis; retain both observed skate poses."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,median_filter
from scipy.spatial.transform import Rotation
from .programme_world_ik import unit,swing,basis
from .programme_knee_transport import twist_blend
from .programme_world_motion import evaluate_fk,make_quat,quat_matrices,ProgrammeMotion
from .programme_seed import write_packet,log
from .action_clip_input import _sha256


def transported(v):
    v=unit(v);step=swing(v[:-1],v[1:])
    ref=np.empty_like(v);ref[0]=unit(np.cross(v[0],np.eye(3)[np.argmin(abs(v[0]))]))
    for i,m in enumerate(step):ref[i+1]=m@ref[i]
    ref=unit(ref-v*(v*ref).sum(1)[:,None])
    return np.stack((v,ref,np.cross(v,ref)),2)


def repair(p,mat,packet,*,anatomy_only=False):
    origin,global_r,shoes,_=evaluate_fk(p,mat,packet,packet['mount_local_m'])
    result=mat.copy();rest=packet['rest'];parent=global_r[:,0];inv=parent.transpose(0,2,1)
    grid=np.linspace(-np.pi,np.pi,117,endpoint=False)
    step=np.angle(np.exp(1j*(grid[:,None]-grid[None])))
    trans=5.5*step**2+16*np.maximum(abs(step)-.24,0)**2
    for side in (0,1):
        hi,kn,an=1+side,4+side,7+side
        first=rest[kn]-rest[hi];second=rest[an]-rest[kn]
        thigh=(inv@(origin[:,kn]-origin[:,hi])[:,:,None]).squeeze(-1)
        end=(inv@(origin[:,an]-origin[:,hi])[:,:,None]).squeeze(-1)
        target=unit(end);length=np.linalg.norm(end,axis=1)
        l1,l2=np.linalg.norm(first),np.linalg.norm(second)
        f,s=unit(first),unit(second)
        dot=(length**2-l1*l1-l2*l2)/(2*l1*l2)
        c=f[1]*s[1]+f[2]*s[2];ss=-f[1]*s[2]+f[2]*s[1]
        bend=(np.arctan2(ss,c)+np.arccos(np.clip((dot-f[0]*s[0])/np.hypot(c,ss),-1,1))).clip(.001,2.91)
        hinge=Rotation.from_rotvec(np.stack((bend,0*bend,0*bend),1)).as_matrix()
        bent=first+hinge@second
        base=transported(target)@transported(bent).transpose(0,2,1)
        q=Rotation.from_matrix(mat[:,hi]@base.transpose(0,2,1)).as_quat()
        angle=2*np.arctan2((q[:,:3]*target).sum(1),q[:,3])
        ref=base@first;ref-=target*(ref*target).sum(1)[:,None]
        oldpole=thigh-target*(thigh*target).sum(1)[:,None]
        phi=np.arctan2((target*np.cross(ref,oldpole)).sum(1),(ref*oldpole).sum(1))
        lever=np.linalg.norm(oldpole,axis=1)
        turns=np.linalg.norm(Rotation.from_matrix(mat[1:,hi]@mat[:-1,hi].transpose(0,2,1)).as_rotvec(),axis=1)
        delta=np.linalg.norm(Rotation.from_matrix(mat[1:,an]@mat[:-1,an].transpose(0,2,1)).as_rotvec(),axis=1)
        flag=(np.r_[turns,0]>.43)|(np.r_[0,turns]>.43)|(np.r_[delta,0]>.65)|(np.r_[0,delta]>.65)
        flex=np.arctan2(mat[:,kn,2,1],mat[:,kn,1,1])
        anatomy=(flex<-.06)|(flex>2.9)|(mat[:,kn,0,0]<np.cos(.46))
        flag=anatomy if anatomy_only else flag|anatomy
        if not flag.any():continue
        strength=gaussian_filter1d(maximum_filter1d(flag.astype(float),15),2.4,mode='nearest',truncate=3)
        old_conf=1-.96*maximum_filter1d(flag.astype(float),5)
        position_cost=(lever[:,None]/.042)**2*(1-np.cos(grid[None]-phi[:,None]))
        cost=old_conf[:,None]*(1-np.cos(grid[None]-angle[:,None]))+position_cost
        best=cost[0];back=np.empty((len(p),len(grid)),np.int16)
        for i in range(1,len(p)):
            a=best[:,None]+trans;back[i]=a.argmin(0);best=cost[i]+a.min(0)
        seq=np.empty(len(p),int);seq[-1]=best.argmin()
        for i in range(len(p)-1,0,-1):seq[i-1]=back[i,seq[i]]
        phase=gaussian_filter1d(np.unwrap(grid[seq]),1.45,mode='nearest')
        goal=Rotation.from_rotvec(target*phase[:,None]).as_matrix()@base
        direction=np.angle(np.exp(1j*(phase-phi)))*strength
        rotated=Rotation.from_rotvec(target*direction[:,None]).as_matrix()
        thigh=(rotated@thigh[:,:,None]).squeeze(-1);shin=end-thigh
        femur0=swing(mat[:,hi]@first,thigh)@mat[:,hi]
        femur1=swing(goal@first,thigh)@goal
        femur=twist_blend(femur0,femur1,f,strength)
        old_shin=inv@global_r[:,kn]
        tibia0=swing(old_shin@second,shin)@old_shin
        tibia1=femur1@hinge;tibia1=swing(tibia1@second,shin)@tibia1
        tibia=twist_blend(tibia0,tibia1,s,strength)
        active=strength>0
        result[active,hi]=femur[active]
        result[active,kn]=(femur.transpose(0,2,1)@tibia)[active]
        result[active,an]=(tibia.transpose(0,2,1)@inv@global_r[:,an])[active]
    error=np.max(abs(evaluate_fk(p,result,packet,packet['mount_local_m'])[2]-shoes))
    if error>2e-7:raise ValueError('Transport lost a registered shoe')
    return result


def fit(out,path,version):
    fn=ProgrammeMotion(path);packet=fn.packet;mat=quat_matrices(packet['local_quaternion'])
    fixed=repair(packet['pelvis_world_m'],mat,packet)
    # A distal joint can twist back and forth even when its parent and endpoints
    # travel smoothly. Retain the low frequency intentional movement.
    for i in [18,19,20,21,22,*range(25,55)]:
        q=make_quat(mat[:,i])
        angle=2*np.arccos(abs((q[1:]*q[:-1]).sum(1)).clip(0,1))
        high=((np.r_[angle,0]>.45)|(np.r_[0,angle]>.45)).astype(float)
        influence=gaussian_filter1d(maximum_filter1d(high,5),1.4,truncate=3)
        ref=gaussian_filter1d(q,1.55,axis=0,mode='nearest');ref=unit(ref)
        fixed[:,i]=quat_matrices(unit(q*(1-influence[:,None])+ref*influence[:,None]))
    result=path.parent/(version+'.npz')
    write_packet(result,**dict(packet,local_quaternion=make_quat(fixed)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'joint_transport_stability',frames=len(fn.times),path=str(result),sha256=_sha256(result))
    return result


def fit_upper_native(reg,out,path,version,*,contact_guides=()):
    """Refit upper-body impulses in the rotating frame with native limb evidence."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_fit import calibration
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    oldq=p['local_quaternion'];mat=quat_matrices(oldq);root=p['pelvis_world_m']
    j,r,_,_=evaluate_fk(root,mat,p,p['mount_local_m']);body=[15,16,17,18,19,20,21]
    body_frame=np.einsum('nji,nkj->nki',r[:,0],j[:,body]-root[:,None])
    jerk=np.linalg.norm(np.diff(body_frame,n=3,axis=0),axis=2).max(1)
    rink_jerk=np.linalg.norm(np.diff(j[:,body],n=3,axis=0),axis=2).max(1)
    impulses=np.pad(np.minimum(jerk,rink_jerk),(2,1))
    w=gaussian_filter1d(maximum_filter1d(np.clip((impulses-.085)/.080,0,1),13),2.2,truncate=3)
    w[:3]=0;w[-3:]=0;ix=np.flatnonzero(w>.0001)
    if not len(ix):raise ValueError('No upper-body impulses in this trajectory')
    photo=[];predicted=[]
    for shot in shots:
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:
            if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Limb landmarks use a different source')
            photo.append(z['whole'][:,5:11])
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:predicted.append(z['joint55_uv'][:,body])
    photo=np.nan_to_num(np.concatenate(photo)[ix]);uv=np.concatenate(predicted)[ix]
    size=np.maximum(25,np.linalg.norm(uv[:,1]-uv[:,2],axis=1))
    distance=np.linalg.norm(photo[:,:,:2]-uv[:,1:],axis=2)
    trust=np.clip((photo[:,:,2]-1.5)/2.0,0,1)/(1+(distance/(12+.44*size[:,None]))**4)
    n=len(ix);scale=cam.info['metres_per_scene_unit']
    _,jac=cam.with_jacobian(j[ix][:,body]/scale,ix)
    bones=[3,6,9,12,13,14,15,16,17,18,19,20,21];parent=p['parents']
    def T(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
    def I(a):return torch.as_tensor(a,dtype=torch.long,device='cuda')
    reference=oldq[:,bones]
    avg=gaussian_filter1d(reference,1.65,axis=0,mode='nearest');avg/=np.linalg.norm(avg,axis=-1,keepdims=True)
    seed=unit(reference+w[:,None,None]*(avg-reference))
    local=T(quat_matrices(seed[ix]));delta=torch.nn.Parameter(T(np.zeros((n,len(bones),3))))
    gain=T(w[ix]);base=T(j[ix][:,body]);base_rot=T(r[ix,0]);base_root=T(root[ix]);rest=T(p['rest'])
    target=T(photo[:,:,:2]);trust=T(trust);old_uv=T(uv);der=T(jac/scale)
    valid2=T(np.diff(ix,2)==0)*T(ix[2:]-ix[:-2]==2);valid3=T(ix[3:]-ix[:-3]==3)
    full=T(mat[ix][:,bones]);opt=torch.optim.Adam([delta],lr=.017)
    witnesses=[]
    for guide in contact_guides:
        with np.load(guide.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(guide):raise ValueError('Different surface pose')
            ff=z['frames'];take=np.isin(ff,ix)&(z['gap']<-.009)
            ff=ff[take];bone=z['joint'][take];off=z['offset'][take];normal=z['normal'][take]
        if not len(ff):continue
        # Associate a finger witness with its wrist; a leg or a skate remains
        # tied to its fixed joint. All offsets are in the same rigid frame.
        master=bone.copy();master[(bone>=25)&(bone<40)]=20;master[bone>=40]=21
        master[(bone>=22)&(bone<=24)]=15
        rel=r[ff[:,None],master].transpose(0,1,3,2)@r[ff[:,None],bone]
        off=(rel@off[:,:,:,None]).squeeze(-1)+(r[ff[:,None],master].transpose(0,1,3,2)@(j[ff[:,None],bone]-j[ff[:,None],master])[:,:,:,None]).squeeze(-1)
        normal=(rel[:,1]@normal[:,:,None]).squeeze(-1)
        for shift in (-2,0,2):
            fidx=ff+shift;take=np.isin(fidx,ix);fidx=fidx[take]
            if not len(fidx):continue
            m=master[take];arm=off[take];nrm=normal[take]
            baseline=(r[fidx[:,None],m]@arm[:,:,:,None]).squeeze(-1)+j[fidx[:,None],m]
            sep=(baseline[:,0]-baseline[:,1]);safe=(sep*(r[fidx,m[:,1]]@nrm[:,:,None]).squeeze(-1)).sum(1)
            # A closed-surface nearest face can change across a deep overlap;
            # use the known clear reference side if its normal is reversed.
            invert=safe<-.031;nrm[invert]*=-1;safe[invert]*=-1
            required=np.clip(safe-.002,-.016,.012)
            witnesses.append((I(np.searchsorted(ix,fidx)),I(m),T(arm),T(nrm),T(required),2.0 if shift==0 else .5))
    static_pos=T(j[ix]);static_rot=T(r[ix])
    def forward():
        rot=local@axis_angle_to_matrix(delta*gain[:,None,None])
        pos={0:base_root};world={0:base_rot}
        for k,b in enumerate(bones):
            par=parent[b];pos[b]=pos[par]+world[par]@(rest[b]-rest[par])
            world[b]=world[par]@rot[:,k]
        return rot,torch.stack([pos[b] for b in body],1),pos,world
    for step in range(190):
        rot,points,pos,world=forward()
        co=(base_rot.transpose(1,2)[:,None]@(points-base_root[:,None])[:,:,:,None]).squeeze(-1)
        now=old_uv+(der@(points-base)[:,:,:,None]).squeeze(-1)
        e=((now[:,1:]-target)/4.8).square().sum(2)
        loss=(trust*(torch.sqrt(1+e)-1)).sum()/trust.sum().clamp_min(1)
        ref=(now-old_uv).square().sum(2)/5.2**2
        loss+=.57*((1-.7*gain[:,None])*(torch.sqrt(1+ref)-1)).mean()
        loss+=.20*((points-base).square().sum(2)/.06**2).mean()
        loss+=.15*(rot-full).square().mean()/.13**2
        acc=torch.diff(co,n=2,dim=0).square().sum(-1)
        impulse=torch.diff(co,n=3,dim=0).square().sum(-1)
        loss+=.8*(valid2[:,None]*acc).mean()/.018**2
        loss+=2.6*(valid3[:,None]*impulse).mean()/.012**2
        angular=torch.diff(rot,n=2,dim=0).square().sum((-1,-2))
        loss+=.5*(valid2[:,None]*angular).mean()/.11**2
        if witnesses:
            xyz=torch.stack([pos.get(b,static_pos[:,b]) for b in range(22)],1)
            axes=torch.stack([world.get(b,static_rot[:,b]) for b in range(22)],1)
            for fi,bi,arm,nrm,need,witness_weight in witnesses:
                surf=xyz[fi[:,None],bi]+(axes[fi[:,None],bi]@arm[:,:,:,None]).squeeze(-1)
                sep=((surf[:,0]-surf[:,1])*(axes[fi,bi[:,1]]@nrm[:,:,None]).squeeze(-1)).sum(1)
                short=torch.relu(need-sep).square()/.009**2
                loss+=witness_weight*(1.6*short.mean()+.55*short.amax())/len(witnesses)
        opt.zero_grad();loss.backward();opt.step()
        if step in (85,133,169):opt.param_groups[0]['lr']*=.42
    with torch.no_grad():result,_,_,_=forward()
    quat=make_quat(result.cpu().numpy());q=oldq.copy();previous=oldq[np.ix_(ix,bones)]
    q[np.ix_(ix,bones)]=np.where((quat*previous).sum(-1,keepdims=True)<0,-quat,quat)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(p,local_quaternion=q))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'upper_source_impulses',parent=_sha256(path),frames=len(ix),path=str(dest),sha256=_sha256(dest))
    return dest
